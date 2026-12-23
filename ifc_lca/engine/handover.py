"""The fixed hand-over contract (plan WP5) and the open-problem list (WP7).

Applied after the closer; the only fixed rules of the engine. Each is universal
(conservation, one bill per body, physics), names no material, class or vendor, and
sends to review; none decides a meaning.

H0  zero or negative is never billed.
H1  every member is billed, reviewed or excluded; unbilled parts are reviewed.
H2  one bill per (member, body_label); whole xor parts; a child body billed once.
H3  material text is present. H3b: a material family is stated (not empty, not UNKNOWN);
    without one the unit policy (H8) cannot apply.
H4  the bill vs a comparable same-unit reading, or a not-comparable reading vs the
    value its relation expects (D1), more than 2x apart -> review.
H4b the bill vs the body's own closed-mesh volume more than 2x apart -> review.
H5a an element and its same-class ancestor/descendant are never both in main.
H5b a billed member with no body evidence -> review.
H5c an excluded member with a closed shape -> review unless the closer accepted it.
H6  implied density (mass / volume of the same body) above 22,600 kg/m3 -> review.
H7  another reading of the body = bill x a stated count, and counting shows an entity
    stands for its whole group (fewer members share its signature than the count): the
    bill covers one piece of the group -> review.
H8  a family the unit table prices by mass or one-face area, billed in another unit with
    no reading of the same body to convert from -> review.
H9  the scout's solid_fraction scaled an outline volume (an estimate) -> review.
H10 the billed number is read at a scale other than the unit the model declares for the
    feature (its IFC measure type's project unit) -> review.
The closer's hand_over of a billing rule must cite facts by fact_id (not relations); an
accept answer must cite a fact of the facts (relations allowed). Uncited ones are not
decisions (closer_no_fact_cited / unanswered). A no_body rule needs no citation. A row
whose only citation is its single_witness marker is handed over flagged single_witness.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any

from ifc_lca.engine.evidence_core import ClassEvidence
from ifc_lca.engine.executor import members_matching

from ifc_lca.engine.contracts import FAMILY_UNKNOWN, CloserReport
from ifc_lca.engine.rules import Execution
from ifc_lca.engine.evidence import Linked
from ifc_lca.engine.facts import GEOM_VOLUME, MAX_PHYSICAL_DENSITY, gross, no_body_evidence
from ifc_lca.engine.unit_policy import apply_unit_policy
from ifc_lca.core.physics.quantities import numeric_value

CONTRACT_PREFIXES = ("H0", "H1", "H2", "H3", "H4", "H5", "H6", "H7", "H8", "H9")  # H10 starts with H1
PRICED_BY = ("kg", "m2")  # H8


def _row_codes(r: dict, ev: ClassEvidence) -> list[str]:
    codes = []
    if not r.get("material"):
        codes.append("H3_no_material_text")
    if (r.get("material_family") or FAMILY_UNKNOWN) == FAMILY_UNKNOWN:
        codes.append("H3b_no_material_family")
    for c in r.get("checks", []):
        if c["identical"]:
            continue  # the same number read twice is not a second reading
        if c["kind"] in ("same_measure", "relation") and gross(c["ratio"]):
            codes.append(f"H4_gross_contradiction:{c['ref']}")
        if c["kind"] == "mesh" and c["label"] == GEOM_VOLUME and gross(c["ratio"]):
            codes.append("H4b_bill_vs_closed_mesh_volume")
        if c["kind"] == "density" and c["ratio"] > MAX_PHYSICAL_DENSITY:
            codes.append(f"H6_impossible_density:{c['ref']}")
    if no_body_evidence(ev, r["member"]):
        codes.append("H5b_no_body_evidence")
    if r.get("group_piece"):
        codes.append("H7_bill_is_one_piece_of_a_group")
    if r.get("solid_fraction") is not None:
        codes.append("H9_partial_fill_estimate")
    if r.get("scale_contradiction"):
        codes.append("H10_scale_differs_from_declared_unit")
    return list(dict.fromkeys(codes))


def _h8_code(r: dict, unit_table: dict) -> str | None:
    """H8 on one billed row: its family is priced by mass or one-face area and the unit
    policy finds no same-body reading to convert the bill to that unit."""
    policy = unit_table.get(r.get("material_family") or "")
    if not policy or policy["unit"] not in PRICED_BY:
        return None
    entry = _entry(r, {})
    apply_unit_policy(entry, unit_table)
    if any(f.startswith("unit_policy_not_met") for f in entry["flags"]):
        return f"H8_no_conversion_to_priced_unit:{policy['unit']}"
    return None


def contract_codes(ev: ClassEvidence, lk: Linked, ex: Execution,
                   unit_table: dict | None = None) -> dict[str, Any]:
    """The fixed codes before any closer decision: per billed row (index into ex.rows),
    per member (no billed row), and the unbilled parts. Needs facts.comparisons first.
    With ``unit_table``, H8 is a fixed code too, so a revision sees it (rerun 10-10: H8
    was applied only after the closer, so no scout could fix a unit it never heard of)."""
    per_member: dict[str, list[int]] = defaultdict(list)
    for i, r in enumerate(ex.rows):
        per_member[r["member"]].append(i)
    row_codes: dict[int, list[str]] = {}
    member_codes: dict[str, list[str]] = {}
    child_bills = Counter(r["body"] for r in ex.rows if r["status"] == "billed" and r["for_each"] == "child")
    for m in ev.members:
        idx = per_member.get(m, [])
        done = [i for i in idx if ex.rows[i]["status"] == "billed"]
        if not done:
            if m not in ex.excluded:
                member_codes[m] = ["H1_no_billed_row"]
            for i in idx:
                row_codes[i] = ["H1_part_unbilled"]
            continue
        shared = []
        whole = [ex.rows[i] for i in done if ex.rows[i]["for_each"] == "member"]
        if any(n > 1 for n in Counter(r["body_label"] for r in whole).values()):
            shared.append("H2_same_body_billed_twice")
        if whole and len(whole) < len(done):
            shared.append("H2_whole_and_parts")
        if m in ex.excluded:
            shared.append("H1_excluded_and_billed")
        for i in idx:
            r = ex.rows[i]
            if r["status"] != "billed":
                row_codes[i] = ["H1_part_unbilled"]
                continue
            assert r["quantity"] > 0, "H0: the executor never bills zero or negative"
            codes = shared + _row_codes(r, ev)
            if r["for_each"] == "child" and child_bills[r["body"]] > 1:
                codes.append("H2_child_billed_twice")
            h8 = _h8_code(r, unit_table) if unit_table else None
            if h8:
                codes.append(h8)
            row_codes[i] = codes
    return {"rows": row_codes, "members": member_codes}


def _decisions(report: CloserReport | None):
    by_key: dict[tuple[str, str | None], list] = defaultdict(list)
    for d in (report.decisions if report else []):
        by_key[(d.rule_id, d.row_id)].append(d)
    return by_key


def cited(ids: list[str], citable: dict[str, str | None] | None, rule_id: str | None) -> list[str]:
    """The cited ids a closer may rest on: citable, and of this rule or class-level."""
    if citable is None:
        return list(ids)
    return [i for i in ids if i in citable and (rule_id is None or citable[i] in (None, rule_id))]


def _closer_codes(ev: ClassEvidence, r: dict, by_key, subset_cache, citable=None) -> list[str]:
    """WP1.7: the most restrictive of the rule-level and row-level decisions wins."""
    ds = by_key.get((r["rule_id"], r["row_id"]), []) + by_key.get((r["rule_id"], None), [])
    if not ds:
        return ["closer_no_decision"]
    codes = []
    for d in ds:
        if d.decision == "review":
            codes.append("closer_review:" + d.reason[:100])
            continue
        if citable is not None and not cited(d.facts_cited, citable, d.rule_id):
            codes.append("closer_no_fact_cited")
        if r["member"] in d.review_members:
            codes.append("closer_member_review:" + d.reason[:100])
        if d.review_where:
            key = id(d)
            if key not in subset_cache:
                subset_cache[key] = set().union(*[set(members_matching(ev, g)) for g in d.review_where])
            if r["member"] in subset_cache[key]:
                codes.append("closer_member_review:" + d.reason[:100])
    return codes


def check_answers(checks: list[dict], report: CloserReport | None,
                  citable: dict[str, str | None] | None = None) -> dict[str, dict[str, str]]:
    """WP4.2: per check, member -> 'accept' | 'review' | 'unanswered'. Members the closer
    did not answer stay 'unanswered' (Python counts them; they go to review). With
    ``citable``, an accept that cites no fact is no answer."""
    answers = defaultdict(list)
    for a in (report.answers if report else []):
        answers[a.check_id].append(a)
    out = {}
    for c in checks:
        state = {m: "unanswered" for m in c["members"]}
        for a in answers.get(c["check_id"], []):
            if a.verdict == "accept" and citable is not None and not cited(a.facts_cited, citable, None):
                continue
            for m in (a.members or c["members"]):
                if m in state and state[m] != "review":
                    state[m] = a.verdict
        out[c["check_id"]] = state
    return out


def _entry(r: dict, node_of: dict[str, str]) -> dict[str, Any]:
    entry = {k: r.get(k) for k in ("member", "rule_id", "row_id", "body", "child", "for_each", "body_label",
                                   "material", "material_family", "unit", "quantity", "rung_label", "measures",
                                   "identity")}
    for k in ("implied_thickness_m", "solid_fraction", "outline_m3"):  # travel to the EPD step
        if r.get(k) is not None:
            entry[k] = r[k]
    entry["node_id"] = node_of.get(r["rule_id"])
    entry["other_readings"] = [  # WP2.7: every other reading travels with the bill
        {"label": link["label"], "unit": link["unit"], "value": link["value"], "level": link["level"],
         "comparable": link["comparable"]}
        for link in r.get("linked", []) if link.get("value")]
    entry["flags"] = []
    return entry


def _single_witness_only(r: dict, by_key, citable) -> bool:
    ds = [d for d in by_key.get((r["rule_id"], r["row_id"]), []) + by_key.get((r["rule_id"], None), [])
          if d.decision == "hand_over"]
    ids = [i for d in ds for i in cited(d.facts_cited, citable, d.rule_id)]
    return bool(ids) and all(i.endswith(":single_witness") for i in ids)


def handover(ev: ClassEvidence, lk: Linked, ex: Execution, report: CloserReport | None, checks: list[dict],
             unit_table: dict, node_of: dict[str, str] | None = None,
             citable: dict[str, str | None] | None = None,
             answer_citable: dict[str, str | None] | None = None) -> dict[str, Any]:
    """One ledger: main, review, excluded (written once). Needs facts.comparisons first.
    ``citable`` (facts.citable_facts) enforces fact citations; None = not enforced (replays
    of closers written before citations existed)."""
    node_of = node_of or {}
    fixed = contract_codes(ev, lk, ex, unit_table)
    by_key = _decisions(report)
    answered = check_answers(checks, report, answer_citable if answer_citable is not None else citable)
    check_by_row: dict[tuple, list[str]] = defaultdict(list)
    for c in checks:
        if c["kind"] in ("ratio_outlier", "not_comparable", "unused_reading_disagrees"):
            check_by_row[(c["rule_id"], c["row_id"])].append(c["check_id"])
    subset_cache: dict = {}
    main, review, excluded = [], [], []
    for m, codes in fixed["members"].items():
        review.append({"member": m, "codes": codes, "node_id": None})
    for i, r in enumerate(ex.rows):
        codes = list(fixed["rows"].get(i, []))
        entry = _entry(r, node_of)
        if r["status"] == "billed":
            codes += _closer_codes(ev, r, by_key, subset_cache, citable)
            for cid in check_by_row.get((r["rule_id"], r["row_id"]), []):
                state = answered[cid].get(r["member"])
                if state in ("unanswered", "review"):
                    codes.append(f"closer_{state}:{cid}")
        else:
            entry["detail"] = r.get("misses") or r.get("detail")
        if r["status"] == "billed":
            apply_unit_policy(entry, unit_table)  # H8 itself is a fixed code (contract_codes)
            if citable is not None and _single_witness_only(r, by_key, citable):
                entry["flags"].append("single_witness")
        codes = list(dict.fromkeys(codes))
        (review if codes else main).append({**entry, "codes": codes})
    # excluded members: every rule no_body, accepted at rule level, no H5c
    for m, rule_ids in ex.excluded.items():
        if m in fixed["members"] or any(e["member"] == m for e in main) or any(
                e["member"] == m and e.get("rule_id") for e in review):
            continue
        codes = []
        for rid in rule_ids:
            ds = by_key.get((rid, None), [])
            if not ds or any(d.decision != "hand_over" for d in ds):
                codes.append(f"closer_exclusion_not_accepted:{rid}")
            elif any(m in d.review_members for d in ds):
                codes.append(f"closer_member_review:{rid}")
            state = answered.get(f"{rid}:excluded_with_shape", {}).get(m)
            if state is not None and state != "accept":
                codes.append(f"H5c_excluded_with_shape:{state}")
        if codes:
            review.append({"member": m, "codes": codes, "rules": rule_ids, "node_id": node_of.get(rule_ids[0])})
        else:
            excluded.append({"member": m, "rules": rule_ids, "node_id": node_of.get(rule_ids[0])})
    _ancestor_descendant(lk, main, review)
    return {"main": main, "review": review, "excluded": excluded}


def _ancestor_descendant(lk: Linked, main: list, review: list) -> None:
    """H5a: within the class, an element and its ancestor/descendant are never both in main."""
    in_main = {e["member"] for e in main}
    clash = set()
    for m in in_main:
        hits = lk.descendants(m) & in_main
        if hits:
            clash |= hits | {m}
    if not clash:
        return
    keep = []
    for e in main:
        if e["member"] in clash:
            review.append({**e, "codes": ["H5a_ancestor_and_descendant_both_billed"]})
        else:
            keep.append(e)
    main[:] = keep


def ledger_summary(led: dict) -> dict[str, Any]:
    units: dict[str, float] = defaultdict(float)
    for r in led["main"]:
        units[r["unit"]] += r["quantity"]
    rev_units: dict[str, float] = defaultdict(float)
    for r in led["review"]:
        if r.get("quantity"):
            rev_units[r["unit"]] += r["quantity"]
    return {
        "main_rows": len(led["main"]), "main_members": len({r["member"] for r in led["main"]}),
        "main_totals": {k: round(v, 6) for k, v in sorted(units.items())},
        "review_rows": len(led["review"]), "review_members": len({r["member"] for r in led["review"]}),
        "review_codes": dict(Counter(c.split(":")[0] for r in led["review"] for c in r["codes"])),
        "review_quantity_totals": {k: round(v, 6) for k, v in sorted(rev_units.items())},
        "excluded_members": len(led["excluded"]),
    }


def open_problems(ex: Execution, F: dict[str, Any], node_rules: dict[str, list[str]],
                  node_members: dict[str, set[str]], fixed: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """WP7 (D3): per node, what a revision must look at. Empty = no revision call."""
    out: dict[str, dict[str, Any]] = {}
    # a body billed by rules of different nodes (night 10-09: a parent node billed its child
    # stairs through the parent while the remainder node billed the same stairs as members;
    # each revision saw only a contract count, never the other rule)
    node_of_rule = {rid: n for n, rids in node_rules.items() for rid in rids}
    rules_of_body: dict[str, set[str]] = defaultdict(set)
    for r in ex.rows:
        if r["status"] == "billed" and r["rule_id"] in node_of_rule:
            rules_of_body[r["body"]].add(r["rule_id"])
    for node_id, rule_ids in node_rules.items():
        members = node_members.get(node_id, set())
        covered = {m for rid in rule_ids if rid not in ex.errors for m in ex.rule_members.get(rid, [])}
        problems: dict[str, Any] = {}
        uncovered = sorted(members - covered)
        if uncovered:
            problems["members_in_no_executable_rule"] = {"n": len(uncovered), "members": uncovered[:50]}
        errors = {rid: ex.errors[rid] for rid in rule_ids if rid in ex.errors}
        if errors:
            problems["rule_errors"] = errors
        hits = Counter()
        by_row: dict[str, Counter] = defaultdict(Counter)
        for i, codes in fixed["rows"].items():
            if ex.rows[i]["rule_id"] in rule_ids:
                found = [c.split(":")[0] for c in codes if c.startswith(CONTRACT_PREFIXES)]
                hits.update(found)
                by_row[f"{ex.rows[i]['rule_id']}/{ex.rows[i]['row_id']}"].update(found)
        hits.update(c for m, cs in fixed["members"].items() if m in members for c in cs)
        if hits:
            problems["contract_hits"] = dict(hits)
        rows_hit = {k: dict(v) for k, v in sorted(by_row.items()) if v}
        if rows_hit:  # which rule/row each hit is on (the revision fixes rows, not counts)
            problems["contract_hits_by_row"] = rows_hit
        mine = set(rule_ids)
        elsewhere: dict[str, list[str]] = defaultdict(list)
        for body, rids in rules_of_body.items():
            if rids & mine:
                for other in sorted(rids - mine):
                    if node_of_rule[other] != node_id:
                        elsewhere[other].append(body)
        if elsewhere:
            problems["bodies_also_billed_by_another_node"] = {
                other: {"node_id": node_of_rule[other], "n_bodies": len(bodies), "examples": sorted(bodies)[:10]}
                for other, bodies in sorted(elsewhere.items())}
        outliers = [c for c in F.get("checks", []) if c["rule_id"] in rule_ids and c["kind"] == "ratio_outlier"]
        if outliers:
            problems["outlier_lists"] = [{"check_id": c["check_id"], "n": len(c["members"])} for c in outliers]
        if problems:
            out[node_id] = problems
    return out


def member_status(led: dict) -> dict[str, str]:
    """complete: at least one row in main; excluded; review otherwise."""
    status = {e["member"]: "excluded" for e in led["excluded"]}
    for e in led["review"]:
        status.setdefault(e["member"], "review")
    for e in led["main"]:
        status[e["member"]] = "complete"
    return status


def quantity_of(value) -> float | None:  # re-export for callers that format facts
    return numeric_value(value)
