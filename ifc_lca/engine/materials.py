"""Agent-declared constituent quantities, properties, mass and grouping."""

from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
import json
import math
import re
from ifc_lca.engine.contracts_core import PropertiesBatch
from ifc_lca.engine.executor import REASON_CLASS, contradiction_ratio, token_key, _pct

NUMBERS = ("density_kg_m3", "areal_mass_kg_m2", "linear_mass_kg_m", "solid_fraction")
QUANTITIES = {
    "area": "net_area_m2",
    "volume": "volume_m3",
    "length": "length_m",
    "count": "count",
    "mass": "mass_kg",
}


def resolved_constituents(member):
    comp = member.get("composition")
    if comp is None or comp["unresolved"] or comp["unread"]:
        return []
    return comp["constituents"]


def volume_factor(volume_is, sf):
    """The scout states what a volume measures, so
    Python never combines two agents' assumptions. A solid fraction applies to
    a drawn outline only; with no stated basis a fraction other than 1 has no
    meaning here (None = this volume route cannot give a mass)."""
    if volume_is == "net_material":
        return 1
    if volume_is == "drawn_outline" or sf is None or sf == 1:
        return 1 if sf is None else sf
    return None


def same_scope_density(member, key):
    return [ratio for ratio, volume_is in scope_densities(member, key)]


def scope_densities(member, key):
    bodies = [
        b
        for b in member["bodies"]
        if b["value_si"] is not None
        and (b["billed"] or b["posture"] == "linked")
        and (not any((f.startswith("scope_not_in_composition:") for f in b["flags"])))
    ]
    ratios = []
    for scope in ("whole", key):
        mass = [
            b["value_si"]
            for b in bodies
            if token_key(b["scope"]) == scope and b["dimension"] == "mass"
        ]
        volume = [
            b for b in bodies if token_key(b["scope"]) == scope and b["dimension"] == "volume"
        ]
        if len(mass) == len(volume) == 1:
            ratios.append((mass[0] / volume[0]["value_si"], volume[0].get("volume_is")))
    return ratios


def collect_properties_requests(members, ev=None):
    buckets = defaultdict(list)
    for member in members:
        for c in resolved_constituents(member):
            buckets[token_key(c["token"])].append((member, c))
    ordered = sorted(buckets, key=lambda k: (-len({m["member"] for m, c in buckets[k]}), k))
    requests = {}
    for i, key in enumerate(ordered, 1):
        pairs = buckets[key]
        spellings = Counter((c["token"] for m, c in pairs))
        fields, examples, seen, dimensions, densities = (
            defaultdict(list),
            {},
            Counter(),
            set(),
            [],
        )
        unique_members = {m["member"]: m for m, c in pairs}
        for m, c in pairs:
            for f, v in c["values"].items():
                if isinstance(v, (int, float)) and (not isinstance(v, bool)):
                    fields[f].append(v)
            if m["identity"] is not None:
                identity = m["identity"]["key"]
                examples[json.dumps(identity)] = identity
            dimensions.update((b["dimension"] for b in m["bodies"] if b["billed"]))
            comp = m["composition"]
            if ev is not None:
                for f in comp.get("feature_ids", []):
                    value = ev.value(f, m["member"])
                    if value.state in ("observed", "multi"):
                        seen[f, value.display_value] += 1
        for m in unique_members.values():
            if len(resolved_constituents(m)) == 1:
                densities.extend(same_scope_density(m, key))
        densities.sort()
        ranked = sorted(spellings, key=lambda s: (-spellings[s], s))
        requests[key] = dict(
            token_id=f"t{i:04}",
            token=ranked[0],
            spellings=ranked[:10],
            seen_in=[dict(feature_id=f, value=v) for (f, v), n in seen.most_common(3)],
            fields={f: dict(min=min(v), max=max(v), n=len(v)) for f, v in fields.items()},
            identity_examples=list(examples.values())[:3],
            bill_dimensions=sorted(dimensions),
            implied_density=dict(
                n=len(densities),
                p10=_pct(densities, 0.1),
                median=_pct(densities, 0.5),
                p90=_pct(densities, 0.9),
            )
            if densities
            else None,
            members=len(unique_members),
        )
    return requests


def property_errors(item):
    errors = []
    if re.fullmatch("[A-Z][A-Z0-9_]*", item.family) is None:
        errors.append("invalid_family")
    for name in NUMBERS:
        v = getattr(item, name)
        if v is not None and (
            not math.isfinite(v) or v <= 0 or (name == "solid_fraction" and v > 1)
        ):
            errors.append("invalid_" + name)
    if item.basis == "unknown" and any((getattr(item, n) is not None for n in NUMBERS)):
        errors.append("unknown_with_numbers")
    return errors


def resolve_properties(requests, properties_fn):
    """Validate independent batches; retry invalid items once, never invent missing answers."""
    results = {
        k: dict(request=r, answer=None, status="missing", reasons=["properties_missing"])
        for k, r in requests.items()
    }
    by_id = {r["token_id"]: k for k, r in requests.items()}
    diagnostics = []

    def consume(batch, note=None):
        try:
            # Keep implied density for D1 on the host, never for the agent to copy.
            sent = [{k: v for k, v in r.items() if k != "implied_density"} for r in batch]
            response = properties_fn(tokens=sent, note=note)
            response = PropertiesBatch.model_validate(response)
        except Exception as exc:
            diagnostics.append("properties_failed:" + type(exc).__name__)
            return []
        counts = Counter((a.token_id for a in response.items))
        requested = {r["token_id"] for r in batch}
        retry = []
        for item in response.items:
            if item.token_id not in requested or counts[item.token_id] != 1:
                diagnostics.append("unknown_or_duplicate_id:" + item.token_id)
                continue
            key = by_id[item.token_id]
            errors = property_errors(item)
            results[key].update(
                answer=None if errors else item.model_dump(),
                status="invalid" if errors else "ok",
                reasons=errors + ["properties_missing"] if errors else [],
            )
            if errors:
                retry.append(results[key]["request"])
        return retry

    def process(batch):
        retry = consume(batch)
        if retry:
            note = "\n".join(
                (
                    r["token_id"] + ": " + "; ".join(results[by_id[r["token_id"]]]["reasons"])
                    for r in retry
                )
            )
            consume(retry, note)

    values = list(requests.values())
    with ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(process, [values[i : i + 25] for i in range(0, len(values), 25)]))
    return (results, diagnostics)


def _thickness(ev, comp, c):
    name = comp.get("layer_thickness_field")
    if name is None:
        return (None, None)
    scale = comp.get("layer_thickness_si_scale")
    if comp["source"] == "material_graph":
        scale = ev.project_units.get("LENGTHUNIT", {}).get("scale_to_canonical")
        if scale is None:
            return (None, "layer_unit_unknown")
    value = c["values"].get(name)
    if (
        scale is None
        or not isinstance(value, (int, float))
        or isinstance(value, bool)
        or (value <= 0)
    ):
        return (None, "layer_thickness_missing")
    return (value * scale, None)


def _row_quantity(row, member, constituents, c, ev):
    comp = member["composition"]
    key = row["token_key"]
    bills = [b for b in member["bodies"] if b["billed"]]
    part = next((b for b in bills if token_key(b["scope"]) == key), None)
    whole = next((b for b in bills if token_key(b["scope"]) == "whole"), None)
    thickness, error = _thickness(ev, comp, c)
    row["thickness_mm"] = thickness * 1000 if thickness is not None else None
    fraction = c["values"].get(comp.get("fraction_field"))
    row["fraction"] = fraction
    if error == "layer_unit_unknown":
        row["reasons"].append(error)
    if part is not None or (whole is not None and len(constituents) == 1):
        body = part if part is not None else whole
        row[QUANTITIES[body["dimension"]]] = body["value_si"]
        row["volume_is"] = body.get("volume_is") if body["dimension"] == "volume" else None
        row["basis"] = "scope_bill" if part is not None else "whole_single_constituent"
        return
    if whole is None:
        row["reasons"].append("no_bill_for_constituent")
        return
    if comp.get("layer_thickness_field") is not None and whole["dimension"] in ("area", "volume"):
        sizes = [_thickness(ev, comp, x)[0] for x in constituents]
        if whole["dimension"] == "area" and thickness is not None:
            row.update(
                net_area_m2=whole["value_si"],
                volume_m3=whole["value_si"] * thickness,
                volume_is="drawn_outline",  # area x layer thickness is the layer's envelope
                basis="area_x_layer_thickness",
            )
            return
        if whole["dimension"] == "volume" and all((t is not None for t in sizes)):
            row.update(
                volume_m3=whole["value_si"] * thickness / sum(sizes),
                basis="volume_by_layer_share",
                volume_is=whole.get("volume_is"),
            )
            return
        if error != "layer_unit_unknown":
            row["reasons"].append("layer_thickness_missing")
        return
    if comp.get("fraction_field") is not None and whole["dimension"] == "volume":
        if (
            isinstance(fraction, (int, float))
            and (not isinstance(fraction, bool))
            and (0 < fraction <= 1)
        ):
            row.update(
                volume_m3=whole["value_si"] * fraction,
                basis="volume_x_fraction",
                volume_is=whole.get("volume_is"),
            )
        else:
            row["reasons"].append("fraction_missing")
        return
    row["reasons"].append("constituent_quantity_undetermined")


def computed_mass(row):
    for quantity, factor in (
        ("volume_m3", "density_kg_m3"),
        ("net_area_m2", "areal_mass_kg_m2"),
        ("length_m", "linear_mass_kg_m"),
    ):
        if row[quantity] is not None and row[factor] is not None:
            share = 1
            if quantity == "volume_m3":
                share = volume_factor(row["volume_is"], row["solid_fraction"])
                if share is None:
                    row["reasons"].append("volume_basis_unstated")
                    continue
            return row[quantity] * row[factor] * share
    return row["mass_kg"] if row["mass_kg"] is not None else _linked_mass(row)


def _linked_mass(row):
    """No own route (e.g. a length bill and no linear mass): the agent's linked readings
    of the same body give the mass, a stated mass before linked quantity x property.
    Campaign 2026-10-09: rebar billed by length carried a correct linked group mass
    (120.75 t vs 120.69 t) that never reached EPD. Readings that differ give no mass and
    a review reason: Python never picks between agent answers."""
    linked = [q for q in row["linked_quantities"].values() if q["value_si"] is not None]
    found = [(q["value_si"], "linked_mass") for q in linked if q["dimension"] == "mass"]
    for dimension, _field, factor in _MASS_ROUTES:
        if found or row[factor] is None:
            continue  # a stated mass first; else the first route with a reading
        for q in (q for q in linked if q["dimension"] == dimension):
            share = 1
            if dimension == "volume":
                share = volume_factor(q.get("volume_is"), row["solid_fraction"])
            if share is not None:
                found.append((q["value_si"] * row[factor] * share, "linked_" + dimension))
    found = [(v, basis) for v, basis in found if v > 0]
    if not found:
        return None
    if any(not math.isclose(v, found[0][0], rel_tol=1e-9) for v, _basis in found):
        row["reasons"].append("linked_mass_ambiguous")
        return None
    row["mass_basis"] = found[0][1]
    return found[0][0]


def _material_row(member, c, index, ev, properties):
    key = token_key(c["token"])
    row = dict(
        member=member["member"],
        group_id=None,
        constituent_index=index,
        token=c["token"],
        token_key=key,
        material_en=None,
        family=None,
        identity_resolved=None,
        basis=None,
        thickness_mm=None,
        fraction=None,
        net_area_m2=None,
        volume_m3=None,
        volume_is=None,
        length_m=None,
        count=None,
        mass_kg=None,
        mass_basis=None,
        properties_basis=None,
        linked_quantities={},
        reasons=[],
    )
    row.update(dict.fromkeys(NUMBERS))
    constituents = resolved_constituents(member)
    _row_quantity(row, member, constituents, c, ev)
    for b in member["bodies"]:
        scope = token_key(b["scope"])
        if b["posture"] == "linked" and (
            scope == key or (scope == "whole" and len(constituents) == 1)
        ):
            row["linked_quantities"][b["qid"]] = dict(
                dimension=b["dimension"], value_si=b["value_si"], volume_is=b.get("volume_is")
            )
    if properties is None:
        row["reasons"].append("properties_not_requested")
        return row
    prop = properties.get(key)
    if prop is None or prop["status"] != "ok":
        row["reasons"].append("properties_missing")
        return row
    answer = prop["answer"]
    row.update({f: answer[f] for f in (*NUMBERS, "material_en", "family", "identity_resolved")})
    row["properties_basis"] = answer["basis"]
    if not answer["identity_resolved"]:
        row["reasons"].append("constituent_identity_unresolved")
    mass = computed_mass(row)
    if mass is None:
        row["reasons"].append("mass_not_computed")
    row["mass_kg"] = mass
    return row


_MASS_ROUTES = (
    ("volume", "volume_m3", "density_kg_m3"),
    ("area", "net_area_m2", "areal_mass_kg_m2"),
    ("length", "length_m", "linear_mass_kg_m"),
)


def _mass_routes(member, row, ratio):
    # D3 (live P3, 2026-10-08): a solid fraction for a drawn outline was applied
    # to a net mesh volume, so steel mass came out 6.5x low. Every mass route
    # the row allows (its own quantity or a same-scope linked one) must agree.
    sf = row["solid_fraction"]
    for dimension, field, factor in _MASS_ROUTES:
        own = [(row[field], row["volume_is"])] if row[field] is not None else []
        linked = [
            (q["value_si"], q.get("volume_is"))
            for q in row["linked_quantities"].values()
            if q["dimension"] == dimension
        ]
        for amount, basis in (own or linked) if row[factor] is not None else []:
            share = volume_factor(basis, sf) if dimension == "volume" else 1
            if share is None:
                continue  # unstated volume basis: this route gives no mass (6.4)
            other = amount * row[factor] * share
            if (
                amount > 0
                and row["mass_kg"]
                and not row["mass_kg"] / ratio <= other <= row["mass_kg"] * ratio
            ):
                member["checks"].setdefault("D3", []).append(
                    dict(row_mass=row["mass_kg"], route=dimension, other_mass=other)
                )
                member["reasons"].append("mass_routes_disagree")


def _stated_decimals(value):
    return max(-Decimal(repr(float(value))).as_tuple().exponent, 0)


def _fraction_sum_check(member, rows):
    # I4 (M05). Guard-generality: 1. names nothing; 2. one body's volume is conserved, so the
    # fractions of its parts sum to 1; 3. true on every model; 4. flags and keeps the values.
    # Slack: half a unit of the finest stated digit for each of the n-1 independent shares
    # (the last share is the remainder), so 0.333 x 3 passes and 0.7 + 0.2 does not.
    if not rows or any(r["basis"] != "volume_x_fraction" for r in rows):
        return
    fractions = [r["fraction"] for r in rows]
    unit = 10 ** -max(_stated_decimals(f) for f in fractions)
    slack = 1e-6 + 0.5 * unit * (len(fractions) - 1)
    if abs(sum(fractions) - 1) > slack:
        member["checks"].setdefault("I4", []).append(dict(sum=sum(fractions), slack=slack))
        member["reasons"].append("fraction_sum_mismatch")
        for row in rows:
            row["reasons"].append("fraction_sum_mismatch")


def _checks(member, rows):
    ratio = contradiction_ratio()
    _fraction_sum_check(member, rows)
    for row in rows:
        _mass_routes(member, row, ratio)
    if len(rows) == 1 and rows[0]["density_kg_m3"] is not None:
        for value, basis in scope_densities(member, rows[0]["token_key"]):
            share = volume_factor(basis, rows[0]["solid_fraction"])
            if share is None:
                continue
            stated = rows[0]["density_kg_m3"] * share
            member["checks"].setdefault("D1", []).append(
                dict(implied_density=value, agent_density=stated)
            )
            if not value / ratio <= stated <= value * ratio:
                member["reasons"].append("density_contradicted")
    whole_mass = [
        b["value_si"]
        for b in member["bodies"]
        if token_key(b["scope"]) == "whole"
        and b["dimension"] == "mass"
        and (b["value_si"] is not None)
        and (b["billed"] or b["posture"] == "linked")
    ]
    if rows and all((r["mass_kg"] is not None for r in rows)):
        summed = sum((r["mass_kg"] for r in rows))
        for value in whole_mass:
            member["checks"].setdefault("D2", []).append(dict(row_mass=summed, whole_mass=value))
            if not value / ratio <= summed <= value * ratio:
                member["reasons"].append("mass_contradicted")


def composition_signature(member):
    if not resolved_constituents(member):
        return None
    return json.dumps(
        [
            [token_key(c["token"]), sorted(c["values"].items())]
            for c in resolved_constituents(member)
        ],
        sort_keys=True,
        ensure_ascii=False,
    )


def _body_totals(members, linked=False):
    totals = defaultdict(float)
    for m in members:
        for b in m["bodies"]:
            if b["value_si"] is not None and (
                b["posture"] == "linked"
                and not any(f.startswith("scope_not_in_composition:") for f in b["flags"])
                if linked
                else b["billed"]
            ):
                totals[token_key(b["scope"]), b["dimension"], b["qid"]] += b["value_si"]
    return [
        dict(scope=s, dimension=d, qid=q, total_si=v) for (s, d, q), v in sorted(totals.items())
    ]


def _material_totals(rows):
    buckets = defaultdict(list)
    for row in rows:
        buckets[row["token_key"]].append(row)
    result = []
    for key, values in sorted(buckets.items()):
        result.append(
            dict(
                token_key=key,
                family=values[0]["family"],
                material_en=values[0]["material_en"],
                area_m2=sum((r["net_area_m2"] for r in values if r["net_area_m2"] is not None)),
                **{
                    f: sum((r[f] for r in values if r[f] is not None))
                    for f in ("volume_m3", "length_m", "count", "mass_kg")
                },
                n_rows=len(values),
                n_rows_with_mass=sum((r["mass_kg"] is not None for r in values)),
            )
        )
    return result


def build_groups(members, material_rows):
    buckets, by_member = (defaultdict(list), defaultdict(list))
    for row in material_rows:
        by_member[row["member"]].append(row)
    for m in members:
        key = [
            (m["identity"] or {}).get("key"),
            composition_signature(m),
            sorted(
                (
                    (token_key(b["scope"]), b["dimension"], b["qid"])
                    for b in m["bodies"]
                    if b["billed"]
                )
            ),
            m["status"],
        ]
        buckets[json.dumps(key, ensure_ascii=False)].append(m)
    groups = []
    for i, key in enumerate(sorted(buckets, key=lambda k: (-len(buckets[k]), k)), 1):
        values, gid = (buckets[key], f"g{i:04}")
        rows = []
        for m in values:
            m["group_id"] = gid
            for row in by_member[m["member"]]:
                row["group_id"] = gid
                rows.append(row)
        identity, composition, bills, status = json.loads(key)
        groups.append(
            dict(
                group_id=gid,
                n_members=len(values),
                status=status,
                identity_key=identity,
                composition=json.loads(composition) if composition is not None else None,
                billed=_body_totals(values),
                linked=_body_totals(values, True),
                materials=_material_totals(rows),
                reasons=dict(Counter((r for m in values for r in m["reasons"]))),
                sample_members=[m["member"] for m in values[:10]],
            )
        )
    return groups


def enrich_result(ev, result, properties=None):
    rows = []
    for member in result["members"]:
        local = [
            _material_row(member, c, i, ev, properties)
            for i, c in enumerate(resolved_constituents(member))
            if member["status"] != "excluded"
        ]
        rows.extend(local)
        for row in local:
            member["reasons"].extend(
                (r for r in row["reasons"] if REASON_CLASS[r.split(":")[0]] == "review")
            )
        _checks(member, local)
        member["reasons"] = list(dict.fromkeys(member["reasons"]))
        if member["status"] != "excluded":
            billed = any((b["billed"] for b in member["bodies"]))
            review = any((REASON_CLASS[r.split(":")[0]] == "review" for r in member["reasons"]))
            member["status"] = ("billed_flagged" if review else "complete") if billed else "review"
    groups = build_groups(result["members"], rows)
    review = list(result["review_groups"])
    codes = sorted(
        {
            r
            for m in result["members"]
            for r in m["reasons"]
            if REASON_CLASS[r.split(":")[0]] == "review"
        }
    )
    for code in codes:
        matched = [m for m in result["members"] if code in m["reasons"]]
        review.append(
            dict(
                kind="reason",
                code=code,
                n_members=len(matched),
                sample_members=[m["member"] for m in matched[:10]],
                group_ids=list(dict.fromkeys((m["group_id"] for m in matched)))[:20],
            )
        )
    review.sort(
        key=lambda g: (
            ("exclusion", "caution", "reason").index(g["kind"]),
            -g.get("n_members", g.get("n_matched", 0)),
        )
    )
    family_totals = defaultdict(list)
    for row in rows:
        family_totals[row["family"]].append(row)
    result.update(
        material_rows=rows,
        groups=groups,
        review_groups=review,
        status_counts=dict(Counter((m["status"] for m in result["members"]))),
        needs_counts={
            need: dict(Counter((m["needs"].get(need, "not_requested") for m in result["members"])))
            for need in ("identity", "composition", "quantity")
        },
        n_groups=len(groups),
        properties_counts=dict(Counter((p["status"] for p in (properties or {}).values()))),
        material_totals={str(f): _material_totals(rs) for f, rs in family_totals.items()},
    )
    return result
