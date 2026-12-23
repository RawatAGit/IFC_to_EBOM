"""v5 engine: rule checks, populations and execution.

Python here only (a) checks that a rule CAN be executed (ids exist, expressions
compile, units match dimensions), (b) resolves populations (a rule never leaves its
node, WP1.1) and (c) executes rules exactly as written. It never rewrites, merges,
drops or picks between agent rules.
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Any, Callable

from ifc_lca.core.physics.ast_sandbox import FormulaError, SafeFormulaEvaluator
from ifc_lca.core.physics.quantities import numeric_value
from ifc_lca.engine.evidence_core import ClassEvidence
from ifc_lca.engine.executor import (
    compile_formula,
    flatten_material_graph,
    match_condition,
    members_matching,
    read_values,
)
from ifc_lca.engine.derivation import BASIS_DIMENSIONS, DimensionError, _expression_dimension

from ifc_lca.engine.contracts import (
    BILL_ROLE,
    UNIT_DIMENSION,
    Condition,
    Node,
    NodeRule,
    Quantity,
    Ref,
    Relation,
    RowSpec,
)
from ifc_lca.engine.evidence import Linked, observed

MATERIAL_GRAPH_FEATURE = "material:signature"  # the schema's material assignment graph
FAMILY_RE = re.compile(r"[A-Z][A-Z0-9_]*")
_EVAL = SafeFormulaEvaluator()
_ABSENT_TEXT = "ABSENT"


# --------------------------------------------------------------------------
# Populations
# --------------------------------------------------------------------------
def _conditions_members(ev: ClassEvidence, groups: list[list[Condition]]) -> set[str]:
    out: set[str] = set()
    for g in groups:
        out |= set(members_matching(ev, g))
    return out


def node_populations(ev: ClassEvidence, nodes: list[Node]) -> dict[str, set[str]]:
    """Members per node; a population_remainder node takes the members no other node takes."""
    pops: dict[str, set[str]] = {}
    for n in nodes:
        if n.population_remainder:
            continue
        pops[n.node_id] = set(ev.members) if n.population_all_members else _conditions_members(ev, n.population_any_of)
    taken = set().union(*pops.values()) if pops else set()
    for n in nodes:
        if n.population_remainder:
            pops[n.node_id] = set(ev.members) - taken
    return pops


def plan_errors(ev: ClassEvidence, nodes: list[Node]) -> list[str]:
    errs = []
    if sum(n.population_remainder for n in nodes) > 1:
        errs.append("population_remainder may be set on at most one node")
    ids = [n.node_id for n in nodes]
    if len(ids) != len(set(ids)):
        errs.append("node_id values must be unique")
    for n in nodes:
        modes = int(n.population_all_members) + int(bool(n.population_any_of)) + int(n.population_remainder)
        if modes != 1:
            errs.append(f"{n.node_id}: give exactly one of population_all_members=true, population_any_of, "
                        "population_remainder=true")
        for g in n.population_any_of:
            for c in g:
                if c.feature_id not in ev.values:
                    errs.append(f"{n.node_id}: population condition on unknown feature {c.feature_id}")
    return errs


def plan_facts(ev: ClassEvidence, nodes: list[Node]) -> dict[str, Any]:
    """check_plan: members per node, overlaps, uncovered, errors (facts only)."""
    errs = plan_errors(ev, nodes)
    pops = node_populations(ev, nodes)
    ids = list(pops)
    shared = [f"{a} and {b} share {len(pops[a] & pops[b])} members"
              for i, a in enumerate(ids) for b in ids[i + 1:] if pops[a] & pops[b]]
    covered = set().union(*pops.values()) if pops else set()
    empty = [f"node {k} has no members" for k, v in pops.items() if not v]
    return {
        "members_in_class": len(ev.members),
        "members_per_node": {k: len(v) for k, v in pops.items()},
        "members_in_two_nodes": shared,
        "members_in_no_node": len(set(ev.members) - covered),
        "empty_nodes": empty,
        "errors": errs,
    }


def plan_problems(facts: dict[str, Any]) -> list[str]:
    return (facts["errors"] + facts["members_in_two_nodes"] + facts["empty_nodes"]
            + ([f"{facts['members_in_no_node']} members in no node"] if facts["members_in_no_node"] else []))


def rule_population(ev: ClassEvidence, rule: NodeRule, node_members: set[str]) -> list[str]:
    """WP1.1: 'all members' of a rule is all of its node; conditions never leave the node."""
    if rule.population_all_members:
        return sorted(node_members)
    return sorted(_conditions_members(ev, rule.population_any_of) & node_members)


def rule_reach_outside(ev: ClassEvidence, rule: NodeRule, node_members: set[str]) -> int:
    if rule.population_all_members:
        return 0
    return len(_conditions_members(ev, rule.population_any_of) - node_members)


# --------------------------------------------------------------------------
# Rule checks: can the rule be executed? (schema only, located errors)
# --------------------------------------------------------------------------
def _ref_errors(r: Ref, where: str, spec: RowSpec | None, ev: ClassEvidence, lk: Linked) -> list[str]:
    errs = []
    child_feats = lk.feature_ids(lk.all_children())
    parent_feats = lk.feature_ids(lk.all_parents())
    if r.scope == "self" and r.feature_id not in ev.values:
        errs.append(f"{where}: input {r.role}: unknown own feature {r.feature_id}")
    if r.scope in ("child", "children_sum") and r.feature_id not in child_feats:
        errs.append(f"{where}: input {r.role}: no child element has feature {r.feature_id}")
    if r.scope == "parent" and r.feature_id not in parent_feats:
        errs.append(f"{where}: input {r.role}: no parent element has feature {r.feature_id}")
    if r.scope == "child" and (spec is None or spec.for_each != "child"):
        errs.append(f"{where}: input {r.role}: scope child needs for_each=child")
    if r.scope == "row" and (spec is None or spec.for_each not in ("reading", "material_layer")):
        errs.append(f"{where}: input {r.role}: scope row needs for_each=reading or material_layer")
    if r.scope == "row" and spec is not None and spec.for_each == "reading" and r.feature_id not in {f.name for f in spec.fields}:
        errs.append(f"{where}: input {r.role}: reading has no field {r.feature_id}")
    if not (r.si_scale > 0):
        errs.append(f"{where}: input {r.role}: si_scale must be > 0")
    if r.role == BILL_ROLE:
        errs.append(f"{where}: input name '{BILL_ROLE}' is reserved")
    return errs


def _expression_errors(expression: str, roles: dict[str, Any], want_dimension: str, where: str) -> list[str]:
    try:
        compiled = compile_formula(_EVAL, expression)
    except FormulaError as exc:
        return [f"{where}: expression does not compile: {exc}"]
    free = set(compiled.free_names)
    if free - set(roles):
        return [f"{where}: expression uses undeclared names {sorted(free - set(roles))}"]
    try:
        dim = _expression_dimension(expression, roles)
    except DimensionError as exc:
        return [f"{where}: dimension: {exc}"]
    want = BASIS_DIMENSIONS[want_dimension]
    if dim != want:
        return [f"{where}: expression gives {dim.display()} but needs {want.display()} ({want_dimension})"]
    return []


def quantity_errors(q: Quantity, where: str, spec: RowSpec | None, ev, lk, *, linked: bool,
                    bill_unit: str | None = None) -> list[str]:
    errs = []
    for r in q.inputs:
        errs += _ref_errors(r, where, spec, ev, lk)
    roles = {**{i.role: BASIS_DIMENSIONS[i.dimension] for i in q.inputs},
             **{c.role: BASIS_DIMENSIONS[c.dimension] for c in q.constants}}
    errs += _expression_errors(q.expression, roles, UNIT_DIMENSION[q.unit], where)
    if not linked:
        if q.level != "body" or not q.comparable or q.reason or q.relation is not None:
            errs.append(f"{where}: level/comparable/reason/relation apply to linked readings only")
        return errs
    if q.level == "member" and any(i.scope in ("child", "row") for i in q.inputs):
        errs.append(f"{where}: a member-level reading reads the member, its parent or its summed children only")
    same_unit = bill_unit is not None and q.unit == bill_unit
    if q.comparable and q.relation is not None:
        errs.append(f"{where}: relation is for comparable=false readings only")
    if not q.comparable:
        if not q.reason.strip():
            errs.append(f"{where}: comparable=false needs a reason (why it is another quantity of the body)")
        if q.relation is None and same_unit:
            errs.append(f"{where}: comparable=false needs a relation: the expected value of this reading "
                        f"computed from '{BILL_ROLE}' (e.g. '2 * {BILL_ROLE}'), so the program can check it")
    if q.relation is not None and bill_unit is not None:
        errs += relation_errors(q.relation, q.unit, bill_unit, f"{where}/relation", spec, ev, lk)
    return errs


def relation_errors(rel: Relation, linked_unit: str, bill_unit: str, where: str, spec, ev, lk) -> list[str]:
    errs = []
    for r in rel.inputs:
        errs += _ref_errors(r, where, spec, ev, lk)
    roles = {BILL_ROLE: BASIS_DIMENSIONS[UNIT_DIMENSION[bill_unit]],
             **{i.role: BASIS_DIMENSIONS[i.dimension] for i in rel.inputs},
             **{c.role: BASIS_DIMENSIONS[c.dimension] for c in rel.constants}}
    try:
        free = set(compile_formula(_EVAL, rel.expression).free_names)
    except FormulaError as exc:
        return errs + [f"{where}: expression does not compile: {exc}"]
    if BILL_ROLE not in free:
        errs.append(f"{where}: a relation computes the expected reading from '{BILL_ROLE}'")
    return errs + _expression_errors(rel.expression, roles, UNIT_DIMENSION[linked_unit], where)


def rule_errors(rule: NodeRule, ev: ClassEvidence, lk: Linked) -> list[str]:
    errs = []
    if rule.population_all_members == bool(rule.population_any_of):
        errs.append(f"{rule.rule_id}: give population_all_members=true OR population_any_of, not both/neither")
    for g in rule.population_any_of:
        for c in g:
            if c.feature_id not in ev.values:
                errs.append(f"{rule.rule_id}: population condition on unknown feature {c.feature_id}")
    for f in rule.identity_features:
        if f not in ev.values:
            errs.append(f"{rule.rule_id}: identity feature unknown {f}")
    if rule.no_body and rule.rows:
        errs.append(f"{rule.rule_id}: no_body rule cannot have rows")
    if rule.no_body and not rule.reason.strip():
        errs.append(f"{rule.rule_id}: a no_body rule needs a reason")
    if not rule.no_body and not rule.rows:
        errs.append(f"{rule.rule_id}: rule has no rows and is not no_body")
    for rid, n in Counter(s.row_id for s in rule.rows).items():
        if n > 1:
            errs.append(f"{rule.rule_id}: row_id {rid} used {n} times")
    for s in rule.rows:
        where = f"{rule.rule_id}/{s.row_id}"
        if not s.bill:
            errs.append(f"{where}: bill needs at least one alternative")
        if s.for_each == "reading":
            if not s.reading_feature or s.reading_feature not in ev.values:
                errs.append(f"{where}: reading_feature missing or unknown")
            if not s.fields:
                errs.append(f"{where}: a reading needs fields")
        if s.material.source == "self" and s.material.value not in ev.values:
            errs.append(f"{where}: material feature unknown {s.material.value}")
        if s.material.source == "literal" and not s.material.value:
            errs.append(f"{where}: literal material needs a value")
        if s.material.source == "row_token" and s.for_each not in ("reading", "material_layer"):
            errs.append(f"{where}: material row_token needs for_each=reading or material_layer")
        if s.material.source == "child" and s.for_each != "child":
            errs.append(f"{where}: material from child needs for_each=child")
        if s.material_family and not FAMILY_RE.fullmatch(s.material_family):
            errs.append(f"{where}: material_family must be capitals, digits and underscores")
        for fo in s.family_by_material:
            if not FAMILY_RE.fullmatch(fo.family):
                errs.append(f"{where}: family_by_material {fo.material_text!r}: family must be capitals, digits "
                            "and underscores")
        texts = Counter(fo.material_text for fo in s.family_by_material)
        errs += [f"{where}: family_by_material lists {t!r} {n} times" for t, n in texts.items() if n > 1]
        if s.solid_fraction is not None:
            if not 0 < s.solid_fraction < 1:
                errs.append(f"{where}: solid_fraction must be between 0 and 1 (exclusive)")
            if s.bill and s.bill[0].unit != "m3":
                errs.append(f"{where}: solid_fraction applies to m3 bills only")
            if not s.solid_fraction_basis.strip():
                errs.append(f"{where}: solid_fraction needs solid_fraction_basis (the evidence)")
        if s.body_label and s.for_each != "member":
            errs.append(f"{where}: body_label applies to for_each=member rows only")
        units = {q.unit for q in s.bill}
        if len(units) > 1:
            errs.append(f"{where}: bill alternatives must share one unit, got {sorted(units)}")
        bill_unit = s.bill[0].unit if len(units) == 1 else None
        for i, q in enumerate(s.bill):
            errs += quantity_errors(q, f"{where}/bill[{i}]", s, ev, lk, linked=False)
        for i, q in enumerate(s.linked):
            errs += quantity_errors(q, f"{where}/linked[{i}]", s, ev, lk, linked=True, bill_unit=bill_unit)
        child_feats = lk.feature_ids(lk.all_children())
        for c in s.child_where:
            if c.feature_id not in child_feats:
                errs.append(f"{where}: child_where on feature no child has: {c.feature_id}")
    return errs


# --------------------------------------------------------------------------
# Execution
# --------------------------------------------------------------------------
def _child_matches(lk: Linked, child: str, conds: list[Condition]) -> bool:
    ev = lk.by_class.get(lk.token_class.get(child, ""))
    if ev is None:
        return not conds
    return all(match_condition(ev, child, c) for c in conds)


def _input_value(r: Ref, ev, lk, member, child, row_values) -> float | None:
    if r.scope == "self":
        x = numeric_value(ev.value(r.feature_id, member))
    elif r.scope == "parent":
        x = None
        for p in lk.parent_of.get(member, []):
            x = numeric_value(lk.value(p, r.feature_id))
            if x is not None:
                break
    elif r.scope == "children_sum":
        xs = [numeric_value(lk.value(c, r.feature_id)) for c in lk.children_of.get(member, [])
              if _child_matches(lk, c, r.child_where)]
        xs = [x for x in xs if x is not None]
        x = sum(xs) if xs else None
    elif r.scope == "child":
        x = numeric_value(lk.value(child, r.feature_id)) if child else None
    else:  # row
        raw = (row_values or {}).get(r.feature_id)
        try:
            x = float(raw) if raw is not None and not isinstance(raw, bool) else None
        except (TypeError, ValueError):
            x = None
    return None if x is None else x * r.si_scale


def _evaluate(expression: str, inputs: list[Ref], constants, binding: dict[str, float], ev, lk,
              member, child, row_values) -> tuple[float | None, str]:
    binding = {**binding, **{c.role: float(c.value) for c in constants}}
    for r in inputs:
        x = _input_value(r, ev, lk, member, child, row_values)
        if x is None:
            return None, f"missing:{r.role}"
        binding[r.role] = x
    try:
        v = _EVAL.evaluate(compile_formula(_EVAL, expression), binding)
    except FormulaError as exc:
        return None, f"error:{str(exc)[:60]}"
    if not math.isfinite(v):
        return None, "non_finite"
    if v <= 0:
        return None, "non_positive"  # H0: zero or negative is never billed
    return v, "ok"


def eval_quantity(q: Quantity, ev, lk, member, child=None, row_values=None) -> tuple[float | None, str]:
    return _evaluate(q.expression, q.inputs, q.constants, {}, ev, lk, member, child, row_values)


def eval_relation(rel: Relation, bill: float, ev, lk, member, child=None, row_values=None):
    return _evaluate(rel.expression, rel.inputs, rel.constants, {BILL_ROLE: bill}, ev, lk, member, child, row_values)


def material_layers(ev: ClassEvidence, member: str) -> list[dict[str, Any]]:
    value = ev.value(MATERIAL_GRAPH_FEATURE, member)
    if not observed(value):
        return []
    payload = value.value
    if isinstance(payload, dict):
        sig = payload.get("structured")
    elif isinstance(payload, list):
        sig = [p.get("structured") for p in payload if isinstance(p, dict)]
    else:
        return []
    return flatten_material_graph(sig, ev.length_unit_label())


def _graph_names(ev: ClassEvidence, member: str) -> str | None:
    """WP2.6: the material graph gives the material names, not its raw JSON."""
    names = [layer["token"] for layer in material_layers(ev, member) if layer.get("token")]
    return " + ".join(dict.fromkeys(names)) if names else None


def material_text(spec: RowSpec, ev, lk, member, child, token) -> str | None:
    m = spec.material
    if m.source == "literal":
        return m.value
    if m.source == "row_token":
        return token
    if m.source == "self":
        if m.value == MATERIAL_GRAPH_FEATURE:
            return _graph_names(ev, member)
        v = ev.value(m.value, member)
        return v.display_value if observed(v) else None
    if m.source == "child":
        if not child:
            return None
        cev = lk.by_class.get(lk.token_class.get(child, ""))
        if m.value == MATERIAL_GRAPH_FEATURE and cev is not None:
            return _graph_names(cev, child)
        v = lk.value(child, m.value)
        return v.display_value if observed(v) else None
    for p in lk.parent_of.get(member, []):  # parent
        v = lk.value(p, m.value)
        if observed(v):
            return v.display_value
    return None


def row_family(spec: RowSpec, material: str | None) -> str | None:
    """The family of one body: the row's map for its material text, else the row default."""
    for fo in spec.family_by_material:
        if material is not None and fo.material_text == material:
            return fo.family
    return spec.material_family or None


def _input_ids(q: Quantity) -> list[str]:
    return sorted({f"{i.scope}:{i.feature_id}" for i in q.inputs})


@dataclass
class Execution:
    rows: list[dict[str, Any]]
    excluded: dict[str, list[str]]  # member -> no_body rule ids
    rule_members: dict[str, list[str]]
    errors: dict[str, list[str]]
    readings: dict[str, Any]
    rule_node: dict[str, str] = field(default_factory=dict)


def _read(spec, ev, pop, reader_fn, readings_store, max_distinct_reads):
    distinct = sorted({ev.value(spec.reading_feature, m).display_value for m in pop
                       if observed(ev.value(spec.reading_feature, m))})
    if max_distinct_reads is not None:
        distinct = distinct[:max_distinct_reads]
    key = json.dumps([spec.reading_feature, spec.reading_guide, [f.model_dump() for f in spec.fields],
                      [e.model_dump() for e in spec.examples]], sort_keys=True, ensure_ascii=False)
    cache = readings_store.setdefault(key, {})
    todo = [v for v in distinct if v not in cache]
    if todo and reader_fn is not None:
        items = [{"value_id": f"v{i + 1}", "value": v} for i, v in enumerate(todo)]
        outs = read_values(reader_fn, guide=spec.reading_guide or "", fields=spec.fields,
                           examples=spec.examples, items=items)
        for v, o in outs.items():
            cache[v] = {"constituents": o.constituents, "status": o.status, "reasons": o.reasons}
    return cache


def _bodies(spec, ev, lk, m, read_out):
    """(body id, child, row values, token, extra) of one member; or an 'unread' marker."""
    if spec.for_each == "member":
        return [(m, None, None, None, {})], None
    if spec.for_each == "child":
        return [(c, c, None, None, {}) for c in lk.children_of.get(m, []) if _child_matches(lk, c, spec.child_where)], None
    if spec.for_each == "material_layer":
        return [(f"{m}#layer{i}", None, layer["values"], layer["token"], {})
                for i, layer in enumerate(material_layers(ev, m))], None
    v = ev.value(spec.reading_feature, m)
    rec = read_out.get(v.display_value) if observed(v) else None
    if rec is None:
        return [], "value not read" if observed(v) else "no value"
    if not rec["constituents"]:
        return [], "; ".join(rec["reasons"])[:120] or "reader gave no constituents"
    extra = {"reading_status": rec["status"], "reading_reasons": rec["reasons"][:3]}
    return [(f"{m}#read{i}", None, c["values"], c["token"], extra) for i, c in enumerate(rec["constituents"])], None


def execute(ev: ClassEvidence, lk: Linked, rules: list[NodeRule], rule_nodes: dict[str, set[str]],
            reader_fn: Callable | None, readings_store: dict, *, max_distinct_reads: int | None = None) -> Execution:
    """Execute every rule on its node's members. ``rule_nodes``: rule_id -> its node's members."""
    rows: list[dict[str, Any]] = []
    excluded: dict[str, list[str]] = defaultdict(list)
    rule_members: dict[str, list[str]] = {}
    errors: dict[str, list[str]] = {}
    for rule in rules:
        node_members = rule_nodes.get(rule.rule_id, set())
        errs = rule_errors(rule, ev, lk)
        pop = rule_population(ev, rule, node_members) if not any("population" in e for e in errs) else []
        rule_members[rule.rule_id] = pop
        if errs:
            errors[rule.rule_id] = errs
            continue  # not executable as written: its members get no rows from it (a fact)
        if rule.no_body:
            for m in pop:
                excluded[m].append(rule.rule_id)
            continue
        identity = {m: {f: ev.value(f, m).display_value for f in rule.identity_features} for m in pop}
        for spec in rule.rows:
            read_out = _read(spec, ev, pop, reader_fn, readings_store, max_distinct_reads) if spec.for_each == "reading" else {}
            for m in pop:
                bodies, unread = _bodies(spec, ev, lk, m, read_out)
                if unread is not None:
                    rows.append(dict(member=m, rule_id=rule.rule_id, row_id=spec.row_id, body=None,
                                     for_each=spec.for_each, unit=spec.bill[0].unit, status="unread",
                                     detail=unread, quantity=None, linked=[], identity=identity[m]))
                    continue
                spec_rows = []
                for body, child, row_values, token, extra in bodies:
                    billed, rung, label, inputs, misses = None, None, None, [], []
                    for i, q in enumerate(spec.bill):
                        v, why = eval_quantity(q, ev, lk, m, child, row_values)
                        if v is not None:
                            billed, rung, label, inputs = v, i, q.label or q.expression, _input_ids(q)
                            break
                        misses.append(why)
                    extra_row: dict[str, Any] = {}
                    linked = []
                    if billed is not None and spec.solid_fraction is not None:
                        outline = billed
                        billed = outline * spec.solid_fraction
                        extra_row = {"solid_fraction": spec.solid_fraction, "outline_m3": outline,
                                     "solid_fraction_basis": spec.solid_fraction_basis}
                        linked.append(dict(label="outline the bill was taken from", unit="m3", value=outline,
                                           why="ok", level="body", comparable=False,
                                           reason="outline or zone; the bill is outline x solid_fraction",
                                           has_relation=False, inputs=[], expected=None, expected_why=None))
                    for q in spec.linked:
                        v, why = eval_quantity(q, ev, lk, m, child, row_values)
                        linked.append(dict(label=q.label or q.expression, unit=q.unit, value=v, why=why,
                                           level=q.level, comparable=q.comparable, reason=q.reason,
                                           has_relation=q.relation is not None, inputs=_input_ids(q),
                                           expected=None, expected_why=None))
                    mtext = material_text(spec, ev, lk, m, child, token)
                    spec_rows.append((dict(
                        member=m, rule_id=rule.rule_id, row_id=spec.row_id, body=body, child=child,
                        for_each=spec.for_each, body_label=spec.body_label, measures=spec.measures,
                        material=mtext, material_family=row_family(spec, mtext),
                        unit=spec.bill[0].unit, quantity=billed, rung=rung, rung_label=label,
                        rung_inputs=inputs, status="billed" if billed is not None else "unbilled",
                        misses=misses if billed is None else [], linked=linked, identity=identity[m], **extra,
                        **extra_row,
                    ), child, row_values))
                _relations(spec, spec_rows, ev, lk, m)
                rows.extend(r for r, _c, _v in spec_rows)
    return Execution(rows, dict(excluded), rule_members, errors, readings_store)


def _relations(spec: RowSpec, spec_rows, ev, lk, member) -> None:
    """D1: the expected value of each comparable=false reading, from the bill. A member-level
    reading's bill is the sum of the member's billed bodies of this row."""
    total = sum(r["quantity"] for r, _c, _v in spec_rows if r["quantity"] is not None)
    for j, q in enumerate(spec.linked):
        if q.relation is None:
            continue
        for r, child, row_values in spec_rows:
            bill = total if q.level == "member" else r["quantity"]
            if not bill:
                continue
            v, why = eval_relation(q.relation, bill, ev, lk, member, child, row_values)
            r["linked"][j].update(expected=v, expected_why=why)
