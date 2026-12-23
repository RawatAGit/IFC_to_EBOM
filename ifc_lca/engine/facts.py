"""v5 facts (plan WP3): name-free numbers about an executed result.

Every fact says what was measured. The closer and the revision agent read these;
the hand-over contract reuses the same comparisons. Lists the closer must answer
(outliers, not-comparable claims, excluded members with a shape) are given in full
as ``checks`` with stable ids (WP4.2, D1).
"""

from __future__ import annotations

import math
import statistics
from collections import Counter, defaultdict
from typing import Any

from ifc_lca.core.physics.quantities import numeric_value
from ifc_lca.engine.evidence_core import STRUCT_HAS_REPRESENTATION, ClassEvidence
from ifc_lca.engine.executor import contradiction_ratio

from ifc_lca.engine.contracts import NodeRule
from ifc_lca.engine.rules import Execution
from ifc_lca.engine.evidence import MESH_STATUS_OPEN, Linked, observed

GEOM_BY_UNIT = {"m3": "geom:volume_m3", "m": "geom:principal_length_m", "m2": "geom:surface_area_m2"}
GEOM_VOLUME = "geom:volume_m3"
MAX_PHYSICAL_DENSITY = 22_600.0  # kg/m3: denser than any material (H6)
OUTLIER_FACTOR = 2.0
OUTLIER_MIN_ROWS = 5
SURFACE_TOLERANCE = 0.02


# What the numbers of a comparison entry are (night 10-09: a closer read the ratio 0.5 of
# "bill = total surface / 2" as "total surface = 0.5 m2" and reviewed 1,734 correct floors).
STATS_OF = {
    "same_measure": "per body: bill / linked reading (1 = agree); not a quantity",
    "relation": "per body: linked reading / its expected value from the bill (1 = agree); not a quantity",
    "mesh": "per body: bill / the measured shape value named in label (1 = agree); not a quantity",
    "density": "per body: implied density in kg/m3 (mass / volume)",
}


# IFC measure type -> the dimension of the bill unit (schema facts, no names)
MEASURE_DIMENSION = {"IfcMassMeasure": "mass", "IfcVolumeMeasure": "volume", "IfcAreaMeasure": "area",
                     "IfcLengthMeasure": "length", "IfcPositiveLengthMeasure": "length",
                     "IfcNonNegativeLengthMeasure": "length", "IfcCountMeasure": "count"}
COUNT_KINDS = {"IfcInteger", "IfcCountMeasure", "integer"}
UNIT_DIMENSION_OF = {"count": "count", "m": "length", "m2": "area", "m3": "volume", "kg": "mass"}
UNUSED_READING_CHECK = ("another reading of the billed quantity on the same member, not used by the rule, differs "
                        "from the bill by more than 2x on these members (a varying ratio: not a unit scale). It may "
                        "measure a bigger body (a group or assembly total: billing once covers part of it) or a "
                        "smaller one (one piece of a group the bill already totals). Say which, with evidence.")


def unused_same_dimension_readings(ev: ClassEvidence, done: list[dict]) -> list[dict[str, Any]]:
    """Night 10-09: per-member bills against every typed reading of the same dimension on the
    member that the rule does not read (one rebar class billed one bar's weight while the
    member also stated the group total, 2.5x more, and no fact said so). Ratios bill/reading;
    a constant ratio (p90/p10 < 1.05) is a unit scale or a copy, reported but not a check."""
    unit = done[0]["unit"]
    dim = UNIT_DIMENSION_OF.get(unit)
    used = {i.split(":", 1)[1] for r in done for i in r["rung_inputs"]}
    used |= {i.split(":", 1)[1] for r in done for link in r["linked"] for i in link.get("inputs", [])}
    counts = [fid for fid, kinds in ev.measure_kinds.items() if kinds & COUNT_KINDS]
    out = []
    for fid, kinds in ev.measure_kinds.items():
        if fid in used or fid.startswith("geom:") or dim not in {MEASURE_DIMENSION.get(k) for k in kinds}:
            continue
        pairs = []
        for r in done:
            y = numeric_value(ev.value(fid, r["member"]))
            if y and y > 0 and r["quantity"] > 0:
                pairs.append((r["member"], r["quantity"] / y, r["quantity"], y))
        if len(pairs) < 3:
            continue
        ratios = sorted(x for _m, x, _b, _y in pairs)
        st = _stats(ratios)
        lo, hi = ratios[len(ratios) // 10], ratios[(9 * (len(ratios) - 1)) // 10]  # raw: _stats rounds
        beyond = sorted(m for m, x, _b, _y in pairs if gross(x))
        entry = {"feature_id": fid, "n": len(pairs), "median_bill_over_reading": st["median"],
                 "p10": st["p10"], "p90": st["p90"], "n_beyond_2x": len(beyond),
                 "constant_ratio": lo > 0 and hi / lo < 1.05}
        if beyond:
            entry["members_beyond_2x"] = beyond
            far = [(m, b, y) for m, x, b, y in pairs if gross(x)]
            for cfid in counts:  # bigger = bill x N (or smaller = bill / N), N a count on the member
                hit = 0
                for m, b, y in far:
                    n = numeric_value(ev.value(cfid, m))
                    if n and n > 1 and (math.isclose(b * n, y, rel_tol=0.01) or math.isclose(y * n, b, rel_tol=0.01)):
                        hit += 1
                if hit >= 0.9 * len(far):
                    entry["count_explained_by"] = cfid
                    break
        if entry["n_beyond_2x"] or entry["constant_ratio"]:
            out.append(entry)
    return out


MULTIPLICITY_MEANING = (
    "another reading of this body equals bill x a count stated on the member (count > 1), so the bill "
    "is one piece of a group of that many. 'carrying_whole_group' counts members that share their "
    "(bill, count, reading, identity) with fewer other members than the count: they cannot be one "
    "piece each, so each such entity stands for the whole group and billing one piece covers part of it.")
CALIBRATION_MEANING = (
    "per numeric feature: its value divided by the member's measured shape (volume m3, principal length "
    "m, total surface m2) as [p10, median, p90, n members with both]. A ratio that remains the same "
    "across members says what the feature measures and in which unit (1 = the same quantity in SI, 1000 = "
    "millimetres, about 0.5 of the total surface = one face of a thin body, a constant density-like "
    "number = a mass computed from the volume); a ratio that varies is not that shape quantity.")
THICKNESS_MEANING = "per body: volume / one-face area in metres (the thickness the bill implies)"
CALIBRATION_SHAPES = (("volume", "geom:volume_m3"), ("length", "geom:principal_length_m"),
                      ("surface", "geom:surface_area_m2"))


def calibration(ev: ClassEvidence, min_members: int = 3) -> dict[str, Any]:
    """Night 10-10 P1: before any rule, what each numeric feature is against the measured shape."""
    shapes = {name: {m: x for m in ev.members for x in [numeric_value(ev.value(key, m))] if x and x > 0}
              for name, key in CALIBRATION_SHAPES}
    out = []
    for fid in sorted(ev.measure_kinds):
        if fid.startswith(("geom:", "struct:")):
            continue
        col = ev.values.get(fid, {})
        vals = {m: x for m, v in col.items() for x in [numeric_value(v)] if x and x > 0}
        if len(vals) < min_members:
            continue
        entry: dict[str, Any] = {"fact_id": f"calibration:{fid}", "n_positive": len(vals)}
        for name, shape in shapes.items():
            ratios = sorted(x / shape[m] for m, x in vals.items() if m in shape)
            if len(ratios) >= min_members:
                st = _stats(ratios)
                entry[f"per_{name}"] = [float(f"{st['p10']:.4g}"), float(f"{st['median']:.4g}"),
                                        float(f"{st['p90']:.4g}"), len(ratios)]
        if len(entry) > 2:
            out.append(entry)
    return {"meaning": CALIBRATION_MEANING, "features": out}


# IFC measure type -> the project unit that declares its unit (schema facts)
UNIT_TYPE_OF_MEASURE = {"IfcMassMeasure": "MASSUNIT", "IfcLengthMeasure": "LENGTHUNIT",
                        "IfcPositiveLengthMeasure": "LENGTHUNIT", "IfcNonNegativeLengthMeasure": "LENGTHUNIT",
                        "IfcAreaMeasure": "AREAUNIT", "IfcVolumeMeasure": "VOLUMEUNIT"}
DIMENSION_OF_UNIT_TYPE = {"MASSUNIT": "mass", "LENGTHUNIT": "length", "AREAUNIT": "area", "VOLUMEUNIT": "volume"}


def declared_scale(ev: ClassEvidence, fid: str, dimension: str) -> float | None:
    """The factor to SI that the model declares for a feature: its IFC measure type's project
    unit. None when the feature has no (single) declared unit of that dimension."""
    scales = set()
    for k in ev.measure_kinds.get(fid) or ():
        unit_type = UNIT_TYPE_OF_MEASURE.get(k)
        if unit_type and DIMENSION_OF_UNIT_TYPE[unit_type] == dimension:
            scale = (ev.project_units.get(unit_type) or {}).get("scale_to_canonical")
            if scale:
                scales.add(float(scale))
    return scales.pop() if len(scales) == 1 else None


def scale_contradictions(ev: ClassEvidence, lk: Linked, q) -> list[dict[str, Any]]:
    """Inputs read with a si_scale other than the unit the model declares for the feature
    (night 10-10: a stated kg mass read as tonnes, x1000, on bill and check alike)."""
    out = []
    for i in q.inputs:
        if i.scope == "row" or i.feature_id.startswith("geom:"):
            continue
        evs = [ev] if i.scope == "self" else [e for e in lk.by_class.values() if i.feature_id in e.measure_kinds]
        for e in evs[:1]:
            want = declared_scale(e, i.feature_id, i.dimension)
            if want is not None and not math.isclose(i.si_scale, want, rel_tol=1e-6):
                out.append({"feature_id": i.feature_id, "si_scale": i.si_scale, "declared_scale": want})
    return out


def _is_count(x: float | None) -> bool:
    return x is not None and x > 1 and abs(x - round(x)) < 1e-6


def group_multiplicity(ev: ClassEvidence, done: list[dict], spec) -> dict[str, Any] | None:
    """Night 10-09 rebar (D1 hole): a relation 'reading = bill x n' proves arithmetic, not which
    number is the entity's. Counting decides it: if fewer members share a (bill, n, reading,
    identity) signature than n, an entity cannot be one of n pieces; it is the group."""
    unit = done[0]["unit"]
    dim = UNIT_DIMENSION_OF.get(unit)
    counts = {fid for fid, kinds in ev.measure_kinds.items() if kinds & COUNT_KINDS}
    for q in (spec.linked if spec else []):
        for i in (q.relation.inputs if q.relation else []):
            if i.dimension == "count" and i.scope == "self":
                counts.add(i.feature_id)
    if not counts:
        return None
    bill_inputs = {i.split(":", 1)[1] for r in done for i in r["rung_inputs"]}
    sources: list[tuple[str, Any]] = []
    for j in range(len(done[0]["linked"])):
        if done[0]["linked"][j]["unit"] == unit:
            sources.append((done[0]["linked"][j]["label"], lambda r, j=j: r["linked"][j]["value"]))
    for fid, kinds in ev.measure_kinds.items():
        if fid not in bill_inputs and not fid.startswith("geom:") and dim in {MEASURE_DIMENSION.get(k) for k in kinds}:
            sources.append((fid, lambda r, fid=fid: numeric_value(ev.value(fid, r["member"]))))
    best = None
    for label, get in sources:
        for cfid in sorted(counts):
            hits = []
            for r in done:
                y, n = get(r), numeric_value(ev.value(cfid, r["member"]))
                if y and _is_count(n) and math.isclose(r["quantity"] * n, y, rel_tol=0.01):
                    hits.append((r, n, y))
            if len(hits) >= 3 and (best is None or len(hits) > len(best[2])):
                best = (label, cfid, hits)
    if best is None:
        return None
    label, cfid, hits = best
    share: Counter = Counter()
    key_of = {}
    for r, n, y in hits:
        key = (f"{r['quantity']:.6g}", f"{n:g}", f"{y:.6g}", tuple(sorted((r.get("identity") or {}).items())))
        key_of[id(r)] = key
        share[key] += 1
    proven = [(r, n, y) for r, n, y in hits if share[key_of[id(r)]] < n]
    return {
        "reading": label, "count_feature": cfid, "meaning": MULTIPLICITY_MEANING,
        "members_where_reading_is_bill_x_count": len({r["member"] for r, _n, _y in hits}),
        "carrying_whole_group": len({r["member"] for r, _n, _y in proven}),
        "examples": [{"member": r["member"], "bill": r["quantity"], "count": n, "reading": y,
                      "members_sharing": share[key_of[id(r)]]} for r, n, y in (proven or hits)[:4]],
        "_rows": [r for r, _n, _y in hits], "_proven": bool(proven),
    }


def implied_thickness(ev: ClassEvidence, lk: Linked, done: list[dict]) -> list[dict[str, Any]]:
    """Night 10-10: volume / one-face area per body (a 100 mm build-up billed as a 0.6 mm sheet
    material shows as 0.1 m). m3 bills: bill / a linked m2 reading of the body, or bill / half the
    measured total surface. m2 bills: a linked m3 reading / bill, or the measured volume / bill.
    Each billed row also carries its first value to the hand-over."""
    unit = done[0]["unit"]
    if unit not in ("m3", "m2"):
        return []
    other = "m2" if unit == "m3" else "m3"
    series: dict[str, list[float]] = defaultdict(list)
    for r in done:
        values = []
        for link in r["linked"]:
            if link["level"] == "body" and link["unit"] == other and link["value"]:
                volume, area = (r["quantity"], link["value"]) if unit == "m3" else (link["value"], r["quantity"])
                values.append((link["label"], volume / area))
        surface, volume = body_mesh(ev, lk, r, "geom:surface_area_m2"), body_mesh(ev, lk, r, GEOM_VOLUME)
        if unit == "m3" and surface:
            values.append(("bill / half the measured total surface", r["quantity"] / (surface / 2)))
        if unit == "m2" and volume:
            values.append(("measured volume / bill", volume / r["quantity"]))
        for label, t in values:
            series[label].append(t)
        if values:
            r["implied_thickness_m"] = round(values[0][1], 6)
    return [{"from": label, "stats_of": THICKNESS_MEANING,
             **{k: v for k, v in (_stats(xs) or {}).items() if k != "sum"}} for label, xs in series.items()]


def _stats(values) -> dict[str, Any] | None:
    xs = sorted(v for v in values if v is not None and math.isfinite(v))
    if not xs:
        return None

    def q(f):
        p = f * (len(xs) - 1)
        lo = int(p)
        hi = min(lo + 1, len(xs) - 1)
        return xs[lo] + (xs[hi] - xs[lo]) * (p - lo)

    return {k: round(v, 6) for k, v in
            {"n": len(xs), "min": xs[0], "p10": q(0.1), "median": q(0.5), "p90": q(0.9), "max": xs[-1],
             "sum": sum(xs)}.items()}


def gross(ratio: float, factor: float | None = None) -> bool:
    f = factor or contradiction_ratio()
    return ratio > f or ratio < 1 / f


def body_mesh(ev: ClassEvidence, lk: Linked, row: dict, key: str) -> float | None:
    """The body's own measured shape: the member (whole-member rows) or the child."""
    if row["for_each"] == "member":
        return numeric_value(ev.value(key, row["member"]))
    if row["for_each"] == "child":
        return numeric_value(lk.value(row["body"], key))
    return None


def _body_mesh_status(ev: ClassEvidence, lk: Linked, row: dict) -> str | None:
    if row.get("for_each") == "child" and row.get("body"):
        return lk.value(row["body"], "geom:mesh_status").display_value
    return ev.value("geom:mesh_status", row["member"]).display_value


def billed(ex: Execution) -> list[dict]:
    return [r for r in ex.rows if r["status"] == "billed"]


def member_row_sums(ex: Execution) -> dict[tuple, float]:
    sums: dict[tuple, float] = defaultdict(float)
    for r in billed(ex):
        sums[(r["member"], r["rule_id"], r["row_id"])] += r["quantity"]
    return sums


def comparisons(ev: ClassEvidence, lk: Linked, ex: Execution) -> None:
    """Annotate each billed row with ``checks``: the bill against every other reading of
    the same body. kind: same_measure (comparable, same unit), relation (D1:
    comparable=false, linked vs the expected value from the bill), density (kg vs m3),
    mesh (the body's measured shape in the bill's unit)."""
    sums = member_row_sums(ex)
    for r in billed(ex):
        checks = []
        for j, link in enumerate(r["linked"]):
            if not link["value"]:
                continue
            base = sums[(r["member"], r["rule_id"], r["row_id"])] if link["level"] == "member" else r["quantity"]
            same_inputs = bool(link["inputs"]) and set(link["inputs"]) <= set(r["rung_inputs"])
            entry = dict(ref=f"linked[{j}]", label=link["label"], level=link["level"], identical=same_inputs)
            if link["unit"] == r["unit"] and link["comparable"]:
                checks.append({**entry, "kind": "same_measure", "ratio": base / link["value"],
                               "base": base, "other": link["value"]})
            elif not link["comparable"] and link.get("expected"):
                checks.append({**entry, "kind": "relation", "ratio": link["value"] / link["expected"]})
            if {link["unit"], r["unit"]} == {"kg", "m3"}:
                mass, vol = (base, link["value"]) if r["unit"] == "kg" else (link["value"], base)
                checks.append({**entry, "kind": "density", "ratio": mass / vol})
        for unit, key in GEOM_BY_UNIT.items():
            g = body_mesh(ev, lk, r, key)
            if not g:
                continue
            identical = f"self:{key}" in r["rung_inputs"] or f"child:{key}" in r["rung_inputs"]
            if unit == r["unit"]:
                checks.append(dict(ref="mesh", label=key, level="body", identical=identical,
                                   kind="mesh", ratio=r["quantity"] / g))
            if unit == "m3" and r["unit"] == "kg":
                checks.append(dict(ref="mesh", label=key, level="body", identical=False,
                                   kind="density", ratio=r["quantity"] / g))
        r["checks"] = checks


def _outliers(pairs: list[tuple[str, float]]) -> dict[str, Any]:
    xs = sorted(x for _m, x in pairs if x and x > 0)
    if len(xs) < OUTLIER_MIN_ROWS:
        return {}
    med = statistics.median(xs)
    out = sorted(((m, x) for m, x in pairs if x and x > 0 and gross(x / med, OUTLIER_FACTOR)),
                 key=lambda t: -abs(math.log(t[1] / med)))
    return {"row_median": round(med, 6), "members": [m for m, _x in out],
            "ratios": [round(x, 6) for _m, x in out]}


def _outliers_by_material(pairs: list[tuple[str, float]], material_of: dict[str, str | None]) -> dict[str, Any]:
    """Density belongs to a material: outliers against the median of the same material text."""
    by: dict[str | None, list[tuple[str, float]]] = defaultdict(list)
    for m, x in pairs:
        by[material_of.get(m)].append((m, x))
    members, ratios, medians = [], [], {}
    for material, group in by.items():
        out = _outliers(group)
        if out.get("members"):
            medians[str(material)[:80]] = out["row_median"]
            members += out["members"]
            ratios += out["ratios"]
    return {"median_by_material": medians, "members": members, "ratios": ratios} if members else {}


def _minority_lists(counter_members: dict[str, list[str]]) -> dict[str, Any]:
    """Counts of each group and the full member lists of every group but the largest."""
    if not counter_members:
        return {}
    largest = max(counter_members, key=lambda k: len(counter_members[k]))
    return {"counts": {k: len(v) for k, v in counter_members.items()},
            "members_except_largest": {k: sorted(v) for k, v in counter_members.items() if k != largest}}


def no_body_evidence(ev: ClassEvidence, member: str) -> bool:
    """No shape representation and no positive typed numeric reading (C2, WP3.1)."""
    if STRUCT_HAS_REPRESENTATION not in ev.values:
        return False
    if ev.value(STRUCT_HAS_REPRESENTATION, member).display_value != "no":
        return False
    return not any((numeric_value(ev.value(fid, member)) or 0) > 0 for fid in ev.measure_kinds)


def identifier_features(ev: ClassEvidence) -> list[str]:
    """Text features whose values are (almost) one per member: found by counting only."""
    n = len(ev.members)
    out = []
    for fid in ev.feature_ids:
        if fid.startswith(("geom:", "struct:", "material:")):
            continue
        vs = [v for v in ev.values.get(fid, {}).values() if observed(v)]
        if len(vs) < max(4, 0.9 * n):
            continue
        if not all(isinstance(v.value, dict) and v.value.get("kind") in ("str", "text") for v in vs[:50]):
            continue
        if len({v.display_value for v in vs}) >= 0.9 * len(vs):
            out.append(fid)
    return out


def shared_identifiers(ev: ClassEvidence, members) -> dict[str, Any]:
    """WP3.2 / WP1.9 twins: members sharing a value of a normally-unique feature, with
    their bills, measured shapes and whether each has a representation."""
    out = {}
    members = list(members)
    for fid in identifier_features(ev):
        groups: dict[str, list[str]] = defaultdict(list)
        for m in members:
            v = ev.value(fid, m)
            if observed(v):
                groups[v.display_value].append(m)
        shared = {k: ms for k, ms in groups.items() if len(ms) >= 2}
        if shared:
            out[fid] = {"values_shared": len(shared), "members": sorted(m for ms in shared.values() for m in ms),
                        "examples": [{"value": k[:60], "members": ms[:4],
                                      "volume_m3": [numeric_value(ev.value(GEOM_VOLUME, m)) for m in ms[:4]],
                                      "representation": [ev.value(STRUCT_HAS_REPRESENTATION, m).display_value
                                                         for m in ms[:4]]}
                                     for k, ms in list(shared.items())[:4]]}
    return out


def _decimals(value) -> int | None:
    text = str(getattr(value, "display_value", "") or "")
    if not text or text == "ABSENT":
        return None
    try:
        float(text.replace(",", "."))
    except ValueError:
        return None
    return len(text.split(".")[1]) if "." in text else 0


def rounded_copies(ev: ClassEvidence, feature_id: str, members: list[str]) -> list[dict[str, Any]]:
    """WP1.9: numeric features that are the billed feature rounded to fewer decimals
    (equal within half a unit of their last digit on >= 90 % of members)."""
    base = {m: numeric_value(ev.value(feature_id, m)) for m in members}
    base = {m: x for m, x in base.items() if x is not None}
    if len(base) < 3:
        return []
    out = []
    for fid in ev.measure_kinds:
        if fid == feature_id:
            continue
        hits, coarser, zeros, n = 0, 0, 0, 0
        for m, x in base.items():
            v = ev.value(fid, m)
            y = numeric_value(v)
            d = _decimals(v)
            if y is None or d is None:
                continue
            n += 1
            if abs(y - x) <= 0.5 * 10 ** -d + 1e-12:
                hits += 1
                coarser += y != x
                zeros += y == 0 and x > 0
        if n >= 3 and hits >= 0.9 * n and coarser:
            out.append({"feature_id": fid, "equal_after_rounding": hits, "of": n,
                        "differs_by_rounding": coarser, "reads_zero_where_billed_positive": zeros})
    return out


def facts(ev: ClassEvidence, lk: Linked, ex: Execution, rules: list[NodeRule],
          multi_readings: list | None = None, calibration_facts: dict | None = None) -> dict[str, Any]:
    comparisons(ev, lk, ex)
    members = list(ev.members)
    F: dict[str, Any] = {"n_members": len(members)}
    in_rules: dict[str, list[str]] = defaultdict(list)
    for rid, pop in ex.rule_members.items():
        for m in pop:
            in_rules[m].append(rid)
    F["rules_not_executable"] = ex.errors
    F["members_in_no_rule"] = sorted(m for m in members if m not in in_rules)
    multi = Counter(tuple(sorted(v)) for v in in_rules.values() if len(v) > 1)
    F["members_in_several_rules"] = [{"rules": list(k), "n": n} for k, n in multi.most_common(10)]
    checks: list[dict[str, Any]] = []
    rule_by_id = {r.rule_id: r for r in rules}
    by_row: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for r in ex.rows:
        by_row[(r["rule_id"], r["row_id"])].append(r)
    row_facts = []
    for (rid, rowid), rs in sorted(by_row.items()):
        row_facts.append(_row_facts(ev, lk, rid, rowid, rs, rule_by_id.get(rid), checks))
    F["rows"] = row_facts
    F.update(_class_facts(ev, lk, ex, rules, in_rules, checks))
    if multi_readings:
        F["features_stated_several_times"] = multi_readings
    if calibration_facts:
        F["calibration"] = calibration_facts
    F["checks"] = checks
    return F


def _row_facts(ev, lk, rid, rowid, rs, rule, checks) -> dict[str, Any]:
    done = [r for r in rs if r["status"] == "billed"]
    unit = rs[0].get("unit")
    f: dict[str, Any] = {
        "rule_id": rid, "row_id": rowid, "for_each": rs[0].get("for_each"), "measures": rs[0].get("measures"),
        "members": len({r["member"] for r in rs}), "bodies": sum(1 for r in rs if r.get("body")),
        "billed": len(done), "unit": unit,
        "billed_sum": round(sum(r["quantity"] for r in done), 6) if done else 0,
        "billed_stats": _stats([r["quantity"] for r in done]),
        "unbilled_reasons": dict(Counter(";".join(r.get("misses") or [r.get("detail", "")])
                                         for r in rs if r["status"] != "billed").most_common(6)),
        "materials": dict(Counter(str(r.get("material"))[:80] for r in done).most_common(6)),
        "missing_material": sum(1 for r in done if not r.get("material")),
    }
    rungs: dict[str, list[str]] = defaultdict(list)
    for r in done:
        rungs[str(r["rung_label"])].append(r["member"])
    f["rungs"] = _minority_lists(rungs)  # WP3.5
    reading = Counter(r.get("reading_status") for r in rs if r.get("reading_status"))
    if reading:
        f["reading_status"] = dict(reading)
    # comparisons: stats, totals, full outlier lists (WP3.4/3.6/3.10)
    material_of = {r["member"]: r.get("material") for r in done}
    groups: dict[tuple, list[tuple[str, float, dict]]] = defaultdict(list)
    seen_member_level: set[tuple] = set()
    for r in done:
        for c in r.get("checks", []):
            key = (c["kind"], c["ref"], c["label"])
            if c["level"] == "member":  # one value per member, however many bodies it has
                if (key, r["member"]) in seen_member_level:
                    continue
                seen_member_level.add((key, r["member"]))
            groups[key].append((r["member"], c["ratio"], c))
    comps = []
    for (kind, ref, label), items in sorted(groups.items()):
        ratios = [x for _m, x, _c in items]
        identical = all(c["identical"] for _m, _x, c in items)
        stats = {k: v for k, v in (_stats(ratios) or {}).items() if k != "sum"}  # a sum of ratios means nothing
        entry: dict[str, Any] = {"fact_id": f"{rid}/{rowid}:{kind}:{ref}:{label}", "kind": kind, "reading": ref,
                                 "label": label, "stats_of": STATS_OF[kind], **stats}
        notes = []
        if identical:
            notes.append("same number, not evidence: the bill reads the same inputs")
        elif kind == "density" and len(ratios) >= 3 and _stats(ratios)["p10"] > 0 and \
                _stats(ratios)["p90"] / _stats(ratios)["p10"] < 1.001:
            notes.append("derived, not evidence: mass / volume is the same constant on every member")
        if kind in ("same_measure", "relation", "mesh"):
            entry["n_beyond_2x"] = sum(1 for x in ratios if gross(x))
        if kind == "density":
            entry["n_above_max_physical_density"] = sum(1 for x in ratios if x > MAX_PHYSICAL_DENSITY)
        if kind == "mesh" and label == "geom:surface_area_m2":
            same = sum(1 for x in ratios if abs(x - 1) <= SURFACE_TOLERANCE)
            entry["bill_is_the_total_surface_of_the_shape"] = same  # WP3.7
            notes.append("geom:surface_area_m2 is the TOTAL surface of the shape (all faces)")
        if kind == "relation":
            notes.append("a relation that holds shows the arithmetic, not which number is the body's (not citable)")
        if notes:
            entry["note"] = "; ".join(notes)
        entry["citable"] = kind != "relation" and not identical and not any("not evidence" in n for n in notes)
        if kind == "same_measure":  # WP3.6: where the mass of the total sits (a member counted once)
            pairs = {(m, "member" if c["level"] == "member" else f"body{r_i}"): (c["base"], c["other"])
                     for r_i, (m, _x, c) in enumerate(items)}
            other_total = sum(o for _b, o in pairs.values())
            if other_total:
                entry["total_bill / total_linked"] = round(sum(b for b, _o in pairs.values()) / other_total, 6)
        if not identical:
            out = _outliers([(m, x) for m, x, _c in items]) if kind != "density" else \
                _outliers_by_material([(m, x) for m, x, _c in items], material_of)
            if out.get("members"):
                entry["outliers_vs_row_median"] = len(out["members"])
                check_id = f"{rid}/{rowid}:{ref}:{kind}:outliers"
                checks.append({"check_id": check_id, "kind": "ratio_outlier", "rule_id": rid, "row_id": rowid,
                               "label": label, "comparison": kind, **out})
                entry["check_id"] = check_id
        comps.append(entry)
    if comps:
        f["comparisons"] = comps
    if not any(c.get("citable") for c in comps) and done:
        f["single_witness"] = {"fact_id": f"{rid}/{rowid}:single_witness",
                               "meaning": "no independent second reading checks this row's numbers"}
    families = Counter(f"{str(r.get('material'))[:60]} -> {r.get('material_family')}" for r in done)
    if len({r.get("material_family") for r in done}) > 1 or (rule is not None and any(
            s.family_by_material for s in rule.rows if s.row_id == rowid)):
        f["family_by_material_text"] = dict(families.most_common(8))
    thick = implied_thickness(ev, lk, done) if done else []
    if thick:
        f["implied_thickness_m"] = [{"fact_id": f"{rid}/{rowid}:thickness:{t['from']}", **t} for t in thick]
    partial = [r for r in done if r.get("solid_fraction") is not None]
    if partial:
        f["partial_fill"] = {"solid_fraction": partial[0]["solid_fraction"], "bodies": len(partial),
                             "outline_m3_sum": round(sum(r["outline_m3"] for r in partial), 6),
                             "billed_m3_sum": round(sum(r["quantity"] for r in partial), 6)}
    spec_ = next((s for s in rule.rows if s.row_id == rowid), None) if rule is not None else None
    if spec_ is not None:
        found = {f"bill[{i}]": scale_contradictions(ev, lk, q) for i, q in enumerate(spec_.bill)}
        found |= {f"linked[{j}]": scale_contradictions(ev, lk, q) for j, q in enumerate(spec_.linked)}
        found = {k: v for k, v in found.items() if v}
        if found:
            f["scale_differs_from_declared_unit"] = found
            for r in done:
                if f"bill[{r['rung']}]" in found:
                    r["scale_contradiction"] = found[f"bill[{r['rung']}]"]
    if rule is not None:
        spec = next((s for s in rule.rows if s.row_id == rowid), None)
        for j, q in enumerate(spec.linked if spec else []):
            if not q.comparable:
                ms = sorted({r["member"] for r in done if r["linked"][j]["value"]})
                checks.append({"check_id": f"{rid}/{rowid}:linked[{j}]:not_comparable", "kind": "not_comparable",
                               "rule_id": rid, "row_id": rowid, "label": q.label or q.expression,
                               "reason": q.reason, "relation": q.relation.expression if q.relation else None,
                               "members": ms})
    # open meshes (WP3.11), same value on different shapes (WP3.3), rounded copies (WP1.9)
    open_ms = sorted({r["member"] for r in rs if _body_mesh_status(ev, lk, r) == MESH_STATUS_OPEN})
    if open_ms:
        f["members_with_open_mesh_no_volume"] = {
            "n": len(open_ms), "members": open_ms,
            "n_bodies": sum(1 for r in rs if _body_mesh_status(ev, lk, r) == MESH_STATUS_OPEN)}
    if rs[0].get("for_each") == "member" and done:
        spec = next((s for s in rule.rows if s.row_id == rowid), None) if rule is not None else None
        mult = group_multiplicity(ev, done, spec)
        if mult:
            if mult.pop("_proven"):
                for r in mult["_rows"]:
                    r["group_piece"] = True
            mult.pop("_rows")
            f["group_multiplicity"] = {"fact_id": f"{rid}/{rowid}:group_multiplicity", **mult}
        for u in unused_same_dimension_readings(ev, done):
            u = {"fact_id": f"{rid}/{rowid}:unused:{u['feature_id']}", **u}
            f.setdefault("unused_readings_of_the_billed_quantity", []).append(u)
            if u.get("members_beyond_2x") and not u.get("constant_ratio"):
                checks.append({"check_id": f"{rid}/{rowid}:unused:{u['feature_id']}", "kind": "unused_reading_disagrees",
                               "rule_id": rid, "row_id": rowid, "label": u["feature_id"],
                               "what": UNUSED_READING_CHECK, "count_explained_by": u.get("count_explained_by"),
                               "median_bill_over_reading": u["median_bill_over_reading"],
                               "members": u["members_beyond_2x"]})
        by_value: dict[str, list[str]] = defaultdict(list)
        for r in done:
            by_value[f"{r['quantity']:.6g}"].append(r["member"])
        differ = []
        for value, ms in by_value.items():
            vols = [v for m in ms for v in [numeric_value(ev.value(GEOM_VOLUME, m))] if v]
            if len(ms) >= 2 and len(vols) >= 2 and max(vols) / min(vols) > OUTLIER_FACTOR:
                differ.append({"bill": float(value), "members": sorted(ms), "volume_m3_min": min(vols),
                               "volume_m3_max": max(vols)})
        if differ:
            f["same_bill_on_shapes_that_differ"] = differ
        for fid in sorted({i.split(":", 1)[1] for r in done for i in r["rung_inputs"] if i.startswith("self:")}):
            copies = rounded_copies(ev, fid, [r["member"] for r in done])
            if copies:
                f.setdefault("rounded_copies_of_billed_feature", {})[fid] = copies
    # parent value vs the sum of its children (WP3.9)
    if rs[0].get("for_each") == "child" and done:
        per_member: dict[str, float] = defaultdict(float)
        for r in done:
            per_member[r["member"]] += r["quantity"]
        gkey = GEOM_BY_UNIT.get(unit or "")
        if gkey:
            ratios = [(m, s / g) for m, s in per_member.items() for g in [numeric_value(ev.value(gkey, m))] if g]
            if ratios:
                f["sum_of_children / member_shape"] = _stats([x for _m, x in ratios])
    return f


def _class_facts(ev, lk, ex, rules, in_rules, checks) -> dict[str, Any]:
    F: dict[str, Any] = {}
    done = billed(ex)
    per_member: dict[str, list[dict]] = defaultdict(list)
    for r in done:
        per_member[r["member"]].append(r)
    whole_multi, whole_and_parts = Counter(), Counter()
    for m, rs in per_member.items():
        whole = [r for r in rs if r["for_each"] == "member"]
        parts = [r for r in rs if r["for_each"] != "member"]
        if any(n > 1 for n in Counter(r["body_label"] for r in whole).values()):
            whole_multi[" + ".join(sorted(f"{r['rule_id']}/{r['row_id']}" for r in whole))] += 1
        if whole and parts:
            whole_and_parts[" + ".join(sorted({f"{r['rule_id']}/{r['row_id']}" for r in rs}))] += 1
    F["member_body_billed_several_times"] = dict(whole_multi.most_common(8))
    F["member_billed_whole_and_in_parts"] = dict(whole_and_parts.most_common(8))
    bodies = Counter(r["body"] for r in done if r["for_each"] == "child")
    F["child_body_billed_by_several_rows"] = sum(1 for n in bodies.values() if n > 1)
    units = defaultdict(Counter)
    for r in done:
        if r.get("material"):
            units[str(r["material"])[:80]][r["unit"]] += 1
    F["same_material_text_billed_in_several_units"] = {k: dict(v) for k, v in units.items() if len(v) > 1}
    by_ident: dict[tuple, set] = defaultdict(set)
    for r in done:
        if r.get("identity"):
            by_ident[tuple(sorted(r["identity"].items()))].add(r["unit"])
    mixed = [{"identity": dict(k), "units": sorted(v)} for k, v in by_ident.items() if len(v) > 1]
    F["identity_billed_in_several_units"] = {"n": len(mixed), "examples": mixed[:8]}
    F["members_in_rules_without_billed_row"] = sorted(
        m for m in in_rules if m not in per_member and m not in ex.excluded)
    nb = sorted(m for m in per_member if no_body_evidence(ev, m))
    F["billed_members_with_no_body_evidence"] = {
        "members": nb, "definition": "billed, yet no shape representation and no positive typed number"}
    shared = shared_identifiers(ev, per_member)
    if shared:
        F["members_sharing_an_instance_identifier"] = shared
    covered = {r["body"] for r in ex.rows if r.get("body")}
    ruled = [m for m in in_rules if m not in ex.excluded]
    uncovered = sorted({c for m in ruled for c in lk.children_of.get(m, []) if c not in covered})
    F["children_of_ruled_members_without_a_row"] = {"n": len(uncovered), "children": uncovered}
    for rule in rules:
        if not rule.no_body:
            continue
        shaped = sorted(m for m in ex.rule_members.get(rule.rule_id, [])
                        if numeric_value(ev.value(GEOM_VOLUME, m)))
        if shaped:
            checks.append({"check_id": f"{rule.rule_id}:excluded_with_shape", "kind": "excluded_with_shape",
                           "rule_id": rule.rule_id, "row_id": None, "reason": rule.reason, "members": shaped})
            F.setdefault("excluded_shapes", []).append({
                "fact_id": f"{rule.rule_id}:excluded_shape_volumes", "rule_id": rule.rule_id, "n": len(shaped),
                "volume_m3": {k: float(f"{v:.4g}") for k, v in zip(
                    ("min", "median", "max", "sum"),
                    (lambda xs: (xs[0], xs[len(xs) // 2], xs[-1], sum(xs)))(
                        sorted(numeric_value(ev.value(GEOM_VOLUME, m)) for m in shaped)))}})
    exc = list(ex.excluded)
    F["excluded"] = {
        "n": len(exc),
        "with_closed_mesh_volume": sum(1 for m in exc if numeric_value(ev.value(GEOM_VOLUME, m))),
        "with_representation": sum(1 for m in exc if ev.value(STRUCT_HAS_REPRESENTATION, m).display_value == "yes"),
        "also_billed_by_another_rule": sum(1 for m in exc if m in per_member),
    }
    F["structure"] = {
        "members_with_parent": len(lk.parent_of),
        "parent_classes": dict(Counter(lk.token_class[p] for p in lk.all_parents())),
        "members_with_children": len(lk.children_of),
        "child_classes": dict(Counter(lk.token_class[c] for c in lk.all_children())),
        "related_load_errors": lk.load_errors,
    }
    return F


def citable_facts(F: dict[str, Any], *, any_comparison: bool = False) -> dict[str, str | None]:
    """fact_id -> the rule it belongs to (None = class-level) for every fact a closer may cite
    for a hand_over: independent comparisons, implied thickness, multiplicity, unused readings
    and single-witness markers. Relations and 'not evidence' comparisons are not citable for a
    hand_over; ``any_comparison`` admits them (an answer to a check may rest on a relation)."""
    out: dict[str, str | None] = {}
    for row in F.get("rows", []):
        rid = row["rule_id"]
        for c in row.get("comparisons", []):
            if c.get("citable") or any_comparison:
                out[c["fact_id"]] = rid
        for t in row.get("implied_thickness_m", []):
            out[t["fact_id"]] = rid
        for key in ("group_multiplicity", "single_witness"):
            if row.get(key):
                out[row[key]["fact_id"]] = rid
        for u in row.get("unused_readings_of_the_billed_quantity", []):
            out[u["fact_id"]] = rid
    for x in F.get("excluded_shapes", []):
        out[x["fact_id"]] = x["rule_id"]
    return out
