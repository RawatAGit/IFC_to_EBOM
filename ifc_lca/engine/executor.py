"""Recipe validation, member matching, and structural execution (spec §8).

Python does only what is structurally certain: conditions, ladders,
zero-never-billed, disagreement flags, and review routing. Nothing here
interprets a value semantically.
"""

from __future__ import annotations
import json
import math
import os
import statistics
import warnings
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Sequence
from ifc_lca.base.models import FeatureValue
from ifc_lca.core.physics.ast_sandbox import FormulaError, SafeFormulaEvaluator
from ifc_lca.core.physics.quantities import numeric_value
from ifc_lca.engine.contracts_core import (
    Caution,
    CompositionRecipe,
    Condition,
    ExclusionRecipe,
    IdentityRecipe,
    Input,
    QuantityRecipe,
    ReadBatch,
    ReadConstituent,
    ReadExample,
    ReadField,
    ScoutReport,
    Source,
)
from ifc_lca.engine.evidence_core import STRUCT_CHILDREN, STRUCT_HAS_REPRESENTATION, STRUCT_PARENTS, ClassEvidence
from ifc_lca.engine.derivation import BASIS_DIMENSIONS, DimensionError, _expression_dimension
from ifc_lca.engine.source_guards import typed_source_errors

CONTRADICTION_RATIO_DEFAULT = 2.0
_GEOM_DIMENSION: dict[str, str] = {
    "geom:volume_m3": "volume",
    "geom:surface_area_m2": "area",
    "geom:principal_length_m": "length",
}
_DIMENSION_GEOM: dict[str, str] = {v: k for k, v in _GEOM_DIMENSION.items()}
_RUNG_ORDER = {"stated": 0, "derived": 1, "mesh": 2}
_ABSENT = FeatureValue(state="absent", value=None, display_value="ABSENT")
ReaderFn = Callable[..., ReadBatch]


def contradiction_ratio() -> float:
    try:
        return float(os.environ.get("EVIDENCE_CONTRADICTION_RATIO", "2.0"))
    except ValueError:
        return CONTRADICTION_RATIO_DEFAULT


# Conditions and sources (one implementation shared with the tools)
def match_condition(ev: ClassEvidence, member: str, condition: Condition) -> bool:
    value = ev.value(condition.feature_id, member)
    if condition.op == "present":
        return value.state in ("observed", "multi")
    if condition.op == "absent":
        return value.state not in ("observed", "multi")
    if value.state not in ("observed", "multi"):
        return False
    display = value.display_value
    if condition.op == "equals":
        return isinstance(condition.value, str) and display == condition.value
    if condition.op == "in":
        return isinstance(condition.value, list) and display in condition.value
    if condition.op == "contains":
        return isinstance(condition.value, str) and condition.value.lower() in display.lower()
    return False


def members_matching(ev: ClassEvidence, conditions: Sequence[Condition]) -> list[str]:
    return [
        member
        for member in ev.members
        if all((match_condition(ev, member, condition) for condition in conditions))
    ]


def _compile_source(
    source: Source, evaluator: SafeFormulaEvaluator, cache: dict[int, Any]
) -> tuple[Any | None, str | None]:
    if source.kind != "derived":
        return (None, None)
    cached = cache.get(id(source))
    if cached is not None:
        return (cached, None)
    try:
        compiled = compile_formula(evaluator, source.expression or "")
    except FormulaError as exc:
        return (None, f"expression rejected: {exc}")
    cache[id(source)] = compiled
    return (compiled, None)


def evaluate_source(
    ev: ClassEvidence,
    source: Source,
    member: str,
    evaluator: SafeFormulaEvaluator,
    compiled_cache: dict[int, Any] | None = None,
) -> tuple[float | None, str | None]:
    """SI value of one source for one member, or (None, failure reason)."""
    cache = compiled_cache if compiled_cache is not None else {}
    if source.kind == "each":
        return (1.0, None)
    if source.kind == "stated":
        if source.si_scale is None:
            return (None, "stated source needs si_scale finite and > 0")
        number = numeric_value(ev.value(source.feature_id or "", member))
        if number is None:
            return (None, "missing")
        return (number * source.si_scale, None)
    if source.kind == "mesh":
        number = numeric_value(ev.value(source.feature_id or "", member))
        if number is None:
            return (None, "missing")
        return (number, None)
    compiled, error = _compile_source(source, evaluator, cache)
    if error or compiled is None:
        return (None, error or "not compiled")
    binding: dict[str, float] = {}
    for constant in source.constants:
        binding[constant.role] = float(constant.value)
    for item in source.inputs:
        number = numeric_value(ev.value(item.feature_id, member))
        if number is None:
            return (None, f"missing_input:{item.role}")
        binding[item.role] = number * item.si_scale
    try:
        result = evaluator.evaluate(compiled, binding)
    except FormulaError as exc:
        return (None, f"formula_error: {exc}")
    return (result, None)


# Recipe validation (spec §8.1)
def _condition_errors(condition: Condition) -> list[str]:
    errors: list[str] = []
    op, value = (condition.op, condition.value)
    if op == "equals" and (not isinstance(value, str)):
        errors.append(f"condition {condition.feature_id}: equals needs a str value")
    if op == "in" and (
        not (isinstance(value, list) and all((isinstance(item, str) for item in value)))
    ):
        errors.append(f"condition {condition.feature_id}: in needs a list[str] value")
    if op == "contains" and (not isinstance(value, str)):
        errors.append(f"condition {condition.feature_id}: contains needs a str value")
    if op in ("present", "absent") and value is not None:
        errors.append(f"condition {condition.feature_id}: {op} takes no value")
    return errors


def _source_errors(source: Source, dimension: str, ev: ClassEvidence) -> list[str]:
    # Kind/field shapes are checked once by the contract, not again here.
    errors = []
    if source.feature_id is not None and source.feature_id not in ev.values:
        errors.append(f"unknown feature {source.feature_id}")
    elif source.kind == "stated":
        errors.extend(typed_source_errors(ev, source.feature_id, dimension, source.si_scale))
    if source.kind != "derived":
        return errors
    try:
        compile_formula(SafeFormulaEvaluator(), source.expression)
    except FormulaError as exc:
        return errors + [f"expression rejected: {exc}"]
    for item in source.inputs:
        if item.feature_id not in ev.values:
            errors.append(f"unknown input feature {item.feature_id}")
        if not (math.isfinite(item.si_scale) and item.si_scale > 0):
            errors.append(f"input {item.role}: si_scale must be finite and > 0")
        elif item.feature_id in ev.values:
            errors.extend(typed_source_errors(ev, item.feature_id, item.dimension, item.si_scale))
    declared = {i.role: BASIS_DIMENSIONS[i.dimension] for i in source.inputs}
    declared.update({c.role: BASIS_DIMENSIONS[c.dimension] for c in source.constants})
    try:
        computed = _expression_dimension(source.expression, declared)
    except DimensionError as exc:
        return errors + [f"dimension error: {exc}"]
    if computed != BASIS_DIMENSIONS[dimension]:
        errors.append(f"expression dimension {computed.display()} != target {dimension}")
    return errors


def _observed_values(ev: ClassEvidence, feature_id: str) -> set[str]:
    return {
        value.display_value
        for value in ev.values.get(feature_id, {}).values()
        if value.state in ("observed", "multi")
    }


def compile_formula(evaluator, expression):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SyntaxWarning)
        return evaluator.compile(expression)


def token_key(token: str) -> str:
    return " ".join(token.casefold().split())


def _recipe_items(reports):
    for report in reports:
        for kind, name in (
            ("identity", "identity"),
            ("composition", "composition"),
            ("quantity", "quantity"),
            ("exclusion", "exclusions"),
            ("caution", "cautions"),
        ):
            for recipe in getattr(report, name):
                rid = recipe.caution_id if kind == "caution" else recipe.recipe_id
                yield (report.mission_id + "/" + rid, kind, recipe)


def _composition_errors(ev, recipe):
    problems = []
    for fid in recipe.feature_ids:
        if fid not in ev.feature_ids:
            problems.append(f"unknown feature {fid}")
    if recipe.source in ("text", "material_graph") and len(recipe.feature_ids) != 1:
        problems.append(f"{recipe.source} composition needs exactly one feature")
    if recipe.source == "features" and (not recipe.feature_ids):
        problems.append("features composition needs at least one feature")
    if recipe.source == "identity_is_material" and recipe.feature_ids:
        problems.append("identity_is_material composition needs no features")
    if recipe.source == "text":
        if not recipe.reading_guide:
            problems.append("text composition needs a reading_guide")
        if not recipe.fields:
            problems.append("text composition needs at least one field")
        if not 2 <= len(recipe.examples) <= 5:
            problems.append("text composition needs 2..5 examples")
        elif len(recipe.feature_ids) == 1:
            real = _observed_values(ev, recipe.feature_ids[0])
            if any((example.value not in real for example in recipe.examples)):
                problems.append("example value is not a real display value of the feature")
        if len({f.name for f in recipe.fields}) != len(recipe.fields):
            problems.append("duplicate field names")
    total = recipe.total_check
    if total:
        if total.feature_id not in ev.feature_ids:
            problems.append(f"unknown total_check feature {total.feature_id}")
        if not all((math.isfinite(x) and x > 0 for x in (total.si_scale, total.field_si_scale))):
            problems.append("total_check scales must be finite and > 0")
        # Summing a field that repeats the stated total on every constituent
        # yields n x total, so the check may only sum the thickness field.
        if recipe.layer_thickness_field is not None and total.field != recipe.layer_thickness_field:
            problems.append(
                "total_check_field_must_be_layer_thickness:"
                f"{total.field}:{recipe.layer_thickness_field}"
            )
    problems.extend(_layer_errors(recipe))
    return problems


def _layer_errors(recipe):
    errors = []
    fields = {f.name for f in recipe.fields} if recipe.source == "text" else set()
    for name, value in (
        ("thickness", recipe.layer_thickness_field),
        ("fraction", recipe.fraction_field),
    ):
        if value is not None and (
            not (
                recipe.source == "text"
                and value in fields
                or (recipe.source == "material_graph" and value == name)
            )
        ):
            errors.append("layer_field_invalid:" + name)
    scale = recipe.layer_thickness_si_scale
    if recipe.source == "text" and recipe.layer_thickness_field is not None:
        if scale is None or not math.isfinite(scale) or scale <= 0:
            errors.append("layer_field_invalid:scale_required")
    elif scale is not None:
        errors.append("layer_field_invalid:scale_must_be_null")
    return errors


def _quantity_errors(ev, recipe):
    problems = []
    if not 1 <= len(recipe.rungs) <= 4:
        problems.append("quantity recipe needs 1..4 rungs")
    # V4: linked rungs get the same class-aware checks as billed rungs.
    for source in recipe.rungs + recipe.cross_checks:
        problems.extend(_source_errors(source, recipe.dimension, ev))
    return problems


def _base_errors(ev, kind, recipe, need):
    problems = []
    expected = {
        "identity": "identity",
        "composition": "composition",
        "quantity": "quantity",
        "exclusion": "structure",
    }
    if kind != "caution" and need is not None and (expected[kind] != need):
        problems.append(f"recipe_kind_not_in_mission_need:{kind}:{need}")
    for condition in recipe.applies_to:
        if condition.feature_id not in ev.feature_ids:
            problems.append(f"unknown condition feature {condition.feature_id}")
        problems.extend(_condition_errors(condition))
    if kind == "identity":
        if not 1 <= len(recipe.key_features) <= 4:
            problems.append("identity recipe needs 1..4 key_features")
        problems.extend(
            (f"unknown feature {f}" for f in recipe.key_features if f not in ev.feature_ids)
        )
    elif kind == "composition":
        problems.extend(_composition_errors(ev, recipe))
    elif kind == "quantity":
        problems.extend(_quantity_errors(ev, recipe))
    else:
        if not recipe.applies_to and (not recipe.all_members):
            problems.append("empty_conditions_without_all_members")
        if kind == "caution":
            problems.extend(
                (f"unknown_feature:{f}" for f in recipe.about_features if f not in ev.feature_ids)
            )
    return problems


def _validate_groups(ev, recipe):
    accepted, errors, used = ([], [], set())
    matched = members_matching(ev, recipe.applies_to)
    for i, group in enumerate(recipe.value_groups):
        problems = []
        if group.feature_id not in recipe.key_features:
            problems.append("feature_not_key")
        if len(set(group.values)) < 2:
            problems.append("fewer_than_two_values")
        observed = {
            ev.value(group.feature_id, m).display_value
            for m in matched
            if ev.value(group.feature_id, m).state in ("observed", "multi")
        }
        for value in group.values:
            if value not in observed:
                problems.append("value_not_observed:" + value)
            if (group.feature_id, value) in used:
                problems.append("value_in_two_groups:" + value)
        if not group.label.strip():
            problems.append("empty_label")
        if problems:
            errors.extend((f"value_group_invalid:{i}:{p}" for p in problems))
        else:
            accepted.append(group)
            used.update(((group.feature_id, v) for v in group.values))
    return (accepted, errors)


def scope_reports(reports, missions):
    """AND the agent's conditions with its mission; never infer a population."""
    scoped = []
    for report in reports:
        copy = report.model_copy(deep=True)
        mission = (missions or {}).get(report.mission_id)
        if mission is not None:
            for qid, kind, recipe in _recipe_items([copy]):
                recipe.applies_to.extend(mission.population_conditions)
        scoped.append(copy)
    return scoped


def validate_recipes(ev, reports, needs=None, missions=None):
    """qid:kind -> errors. Optional needs map preserves standalone validation."""
    reports = scope_reports(reports, missions)
    items = list(_recipe_items(reports))
    errors = {
        qid + ":" + k: _base_errors(ev, k, r, (needs or {}).get(qid.split("/")[0]))
        for qid, k, r in items
    }
    valid_kinds = {qid: k for qid, k, r in items if not errors[qid + ":" + k]}
    for qid, kind, recipe in items:
        if kind == "identity":
            _groups, partial = _validate_groups(ev, recipe)
            errors[qid + ":" + kind].extend(partial)
        if kind not in ("identity", "composition"):
            continue
        for target in recipe.yields_to:
            reason = (
                "self"
                if target == qid
                else "unknown"
                if target not in valid_kinds
                else "other_kind"
                if valid_kinds[target] != kind
                else None
            )
            if reason:
                errors[qid + ":" + kind].append(f"yields_to_invalid:{target}:{reason}")
    for qid, kind, recipe in items:
        if kind == "quantity" and recipe.dimension == "volume" and recipe.volume_is is None:
            errors[qid + ":" + kind].append(
                "volume_is_missing: state volume_is 'net_material' (the number measures the "
                "material itself) or 'drawn_outline' (the drawn envelope, which may include voids)"
            )
    for key, problems in _own_overlap_errors(ev, items).items():
        errors[key].extend(problems)
    for qid, kind, recipe in items:
        matched = members_matching(ev, recipe.applies_to) if kind == "identity" else []
        keys = {tuple(identity_key(ev, recipe, m)[0]) for m in matched}
        if len(matched) > 1 and len(keys) == len(matched):
            # Seen on replay of old runs: a facet keyed on element ids made
            # every member its own group. Reported; the scout decides.
            errors[qid + ":" + kind].append(
                f"key_unique_per_member: the key differs on each of the {len(matched)} members "
                "it covers, so it groups nothing. Identity names what product a member is; drop "
                "features that identify single elements unless every member really differs"
            )
    for report in reports:
        errors.update(report._compatibility_errors)
    return errors


def _own_overlap_errors(ev, items):
    """One mission's composition recipes may not cover
    the same member unless exactly one of the two yields to the other."""
    errors = defaultdict(list)
    own = [(qid, r) for qid, kind, r in items if kind == "composition"]
    populations = {qid: set(members_matching(ev, r.applies_to)) for qid, r in own}
    for i, (a, ra) in enumerate(own):
        for b, rb in own[i + 1 :]:
            n = len(populations[a] & populations[b])
            if a.split("/")[0] != b.split("/")[0] or not n:
                continue
            if (b in ra.yields_to) != (a in rb.yields_to):
                continue
            for qid, other in ((a, b), (b, a)):
                errors[qid + ":composition"].append(
                    f"overlaps_own_recipe:{other}: both cover {n} members; merge them into one "
                    "recipe, narrow applies_to so they share no member, or put the other's id in "
                    "yields_to of the one that should give way (only one of the two)"
                )
    return errors


# Reported to the scout at hand-over; the executor still applies the recipe
# (an overlap becomes a per-member conflict, an unstated volume basis stops K1).
NON_FATAL_ERRORS = (
    "value_group_invalid:",
    "yields_to_invalid:",
    "overlaps_own_recipe:",
    "volume_is_missing:",
    "key_unique_per_member:",
    "si_scale_differs_from_project_unit:",
)


def _validated_set(ev, reports, needs, missions=None):
    reports = scope_reports(reports, missions)
    errors = validate_recipes(ev, reports, needs)
    valid = defaultdict(list)
    valid_kinds = {}
    for qid, kind, recipe in _recipe_items(reports):
        fatal = [e for e in errors[qid + ":" + kind] if not e.startswith(NON_FATAL_ERRORS)]
        if fatal:
            continue
        copy = recipe.model_copy(deep=True)
        if kind == "identity":
            copy.value_groups = _validate_groups(ev, recipe)[0]
        valid[kind].append((qid, copy))
        valid_kinds[qid] = kind
    for kind in ("identity", "composition"):
        for qid, recipe in valid[kind]:
            recipe.yields_to = [
                t for t in recipe.yields_to if t != qid and valid_kinds.get(t) == kind
            ]
    return (valid, errors)


# Material-graph flattening (spec §8.4)
def _attribute_number(node: dict[str, Any], name: str) -> float | None:
    for attribute in node.get("attributes") or []:
        if attribute.get("attribute_name") == name:
            number = attribute.get("numeric_value")
            if isinstance(number, (int, float)) and (not isinstance(number, bool)):
                return float(number)
            text = attribute.get("value_text")
            if isinstance(text, str):
                try:
                    return float(text.strip().replace(",", "."))
                except ValueError:
                    return None
    return None


def flatten_material_graph(signature: Any, length_unit: str | None) -> list[dict[str, Any]]:
    """Depth-first flatten one material assignment graph into constituents.

    Only IFC schema entity and attribute names are used here: schema, not
    semantics.
    """
    constituents: list[dict[str, Any]] = []

    def visit(node: Any, nearest_special: tuple[str, Any] | None) -> None:
        if not isinstance(node, dict) or node.get("cycle_reference"):
            return
        ifc_class = str(node.get("ifc_class") or "")
        next_special = nearest_special
        if ifc_class == "IfcMaterialLayer":
            next_special = ("layer", _attribute_number(node, "LayerThickness"))
        elif ifc_class == "IfcMaterialConstituent":
            next_special = ("fraction", _attribute_number(node, "Fraction"))
        elif ifc_class == "IfcMaterialProfile":
            next_special = ("profile", node.get("name") or "")
        if ifc_class == "IfcMaterial":
            entry: dict[str, Any] = {"token": str(node.get("name") or ""), "values": {}}
            if nearest_special is not None:
                kind, payload = nearest_special
                if kind == "layer":
                    entry["values"]["thickness"] = payload
                    if length_unit:
                        entry["values"]["thickness_unit"] = length_unit
                elif kind == "fraction":
                    entry["values"]["fraction"] = payload
                elif kind == "profile":
                    entry["values"]["profile"] = payload
            constituents.append(entry)
        for edge in node.get("edges") or []:
            visit(edge.get("target"), next_special)

    graphs = signature if isinstance(signature, list) else [signature]
    for graph in graphs:
        visit(graph, None)
    return constituents


# Reader verification and batching (spec §8.4)
def verify_constituents(
    value: str, constituents: Sequence[ReadConstituent], fields: Sequence[ReadField]
) -> list[str]:
    reasons: list[str] = []
    field_names = {f.name for f in fields}
    for constituent in constituents:
        if constituent.token.lower() not in value.lower():
            reasons.append(f"token {constituent.token[:40]!r} is not written in the value")
        for key, number in constituent.values.items():
            if key not in field_names:
                reasons.append(f"unknown field {key!r}")
                continue
            if number is None or isinstance(number, str):
                continue
            if not any(
                (
                    math.isclose(number, seen, rel_tol=1e-09, abs_tol=1e-12)
                    for seen in written_numbers(value)
                )
            ):
                reasons.append(f"number {number!r} for field {key} is not written in the value")
    return reasons


@dataclass
class TextReadOutcome:
    constituents: list[dict[str, Any]]
    note: str | None
    reasons: list[str]
    status: str  # ok | rejected | unread
    reasked: bool = False


def _pack_batches(
    items: list[dict[str, str]], *, max_values: int = 40, max_chars: int = 6000
) -> list[list[dict[str, str]]]:
    batches: list[list[dict[str, str]]] = []
    current: list[dict[str, str]] = []
    used = 0
    for item in items:
        item_chars = len(json.dumps(item, ensure_ascii=False))
        if current and (len(current) >= max_values or used + item_chars > max_chars):
            batches.append(current)
            current, used = ([], 0)
        current.append(item)
        used += item_chars
    if current:
        batches.append(current)
    return batches


def _read_outcome(reading, value, fields):
    if reading is None or not reading.constituents:
        return TextReadOutcome([], getattr(reading, "note", None), ["not answered"], "unread")
    reasons = verify_constituents(value, reading.constituents, fields)
    return TextReadOutcome(
        [{"token": c.token, "values": dict(c.values)} for c in reading.constituents],
        reading.note,
        reasons,
        "rejected" if reasons else "ok",
    )


def read_values(reader_fn, *, guide, fields, examples, items, readings_store=None, store_key=None):
    outcomes = {}

    def consume(batch, note=None, reasked=False):
        try:
            result = reader_fn(
                guide=guide, fields=fields, examples=examples, items=batch, note=note
            )
            answered = {r.value_id: r for r in result.readings}
            for item in batch:
                outcome = _read_outcome(answered.get(item["value_id"]), item["value"], fields)
                outcome.reasked = reasked
                outcomes[item["value"]] = outcome
        except Exception as exc:  # noqa: BLE001 - a reader outage is unread, not a crash
            for item in batch:
                outcomes[item["value"]] = TextReadOutcome(
                    [], None, [f"reader_failed:{type(exc).__name__}"], "unread", reasked
                )

    batches = _pack_batches(items, max_values=getattr(reader_fn, "batch_size", 40))
    if batches:
        consume(batches[0])
        with ThreadPoolExecutor(max_workers=8) as pool:
            list(pool.map(consume, batches[1:]))
    failed = [
        item
        for item in items
        if outcomes[item["value"]].status != "ok"
        and (not any((r.startswith("reader_failed:") for r in outcomes[item["value"]].reasons)))
    ]
    if failed:
        note = "Structural checks failed:\n" + "\n".join(
            (i["value_id"] + ": " + "; ".join(outcomes[i["value"]].reasons) for i in failed)
        )
        consume(failed, note, True)
    if readings_store is not None and store_key is not None:
        readings_store[store_key] = {i["value"]: vars(outcomes[i["value"]]) for i in items}
    return outcomes


def _positive_typed_numeric(value: FeatureValue) -> bool:
    """Same numeric test as ``not_billable_member_report``.

    A typed numeric observation only: text that merely parses as a number
    is not a quantity. Mirrored here so the experiment does not build the
    production pipeline's ClassContext.
    """
    if value.state not in ("observed", "multi"):
        return False
    payloads = value.value if isinstance(value.value, list) else [value.value]
    for payload in payloads:
        if not isinstance(payload, dict):
            continue
        numeric = payload.get("numeric")
        if isinstance(numeric, (int, float)) and (not isinstance(numeric, bool)) and (numeric > 0):
            return True
    return False


def _member_has_positive_quantity(ev: ClassEvidence, member: str) -> bool:
    return any(
        (_positive_typed_numeric(ev.value(feature_id, member)) for feature_id in ev.feature_ids)
    )


def _cross_check_flags(
    ev: ClassEvidence,
    member: str,
    recipe: QuantityRecipe,
    body_row: dict[str, Any],
    evaluator: SafeFormulaEvaluator,
    compiled: dict[int, Any],
    ratio_limit: float,
) -> list[str]:
    """Base-spec cross-check and unbilled mesh comparison. Bill bodies only."""
    billed = body_row.get("value_si")
    if billed is None:
        return []
    checks: list[tuple[str, float]] = []
    for check in recipe.cross_checks:
        value, _error = evaluate_source(ev, check, member, evaluator, compiled)
        if value is not None and math.isfinite(value) and (value > 0):
            checks.append((f"{check.kind}:{check.feature_id or check.expression}", value))
    geom_key = _DIMENSION_GEOM.get(recipe.dimension)
    billed_mesh = (
        body_row["rung_kind"] == "mesh"
        and recipe.rungs
        and (recipe.rungs[body_row["rung_index"] or 0].feature_id == geom_key)
    )
    if geom_key and (not billed_mesh):
        mesh_value, _ = evaluate_source(
            ev, Source(kind="mesh", feature_id=geom_key), member, evaluator, compiled
        )
        if mesh_value is not None and math.isfinite(mesh_value) and (mesh_value > 0):
            checks.append((f"mesh:{geom_key}", mesh_value))
    flags: list[str] = []
    for label, check_value in checks:
        ratio = billed / check_value if check_value else float("inf")
        if not 1 / ratio_limit <= ratio <= ratio_limit:
            flags.append(f"reading_disagrees:{label}")
    return flags


def _execute_composition(
    ev: ClassEvidence,
    member: str,
    recipe: CompositionRecipe,
    identity_recipe: IdentityRecipe | None,
    text_readings: dict[str, TextReadOutcome],
    *,
    length_unit: str | None,
) -> dict[str, Any]:
    entry: dict[str, Any] = {
        "recipe_id": recipe.recipe_id,
        "reasons": [],
        "source": recipe.source,
        "constituents": [],
        "unresolved": False,
        "unread": False,
        "unread_value": None,
        "total_mismatch": False,
    }
    if recipe.source == "identity_is_material":
        if identity_recipe is None:
            entry["unresolved"] = True
            return entry
        token = "|".join(
            (ev.value(fid, member).display_value for fid in identity_recipe.key_features)
        )
        entry["constituents"] = [{"token": token, "values": {}}]
    elif recipe.source == "features":
        constituents = []
        for feature_id in recipe.feature_ids:
            value = ev.value(feature_id, member)
            if value.state in ("observed", "multi"):
                constituents.append({"token": value.display_value, "values": {}})
            else:
                entry["reasons"].append("composition_input_missing:" + feature_id)
        if not constituents:
            entry["unresolved"] = True
            return entry
        entry["constituents"] = constituents
    elif recipe.source == "material_graph":
        value = ev.value(recipe.feature_ids[0], member)
        signature = None
        if value.state in ("observed", "multi"):
            payload = value.value
            if isinstance(payload, dict):
                signature = payload.get("structured")
            elif isinstance(payload, list):
                signature = [item.get("structured") for item in payload if isinstance(item, dict)]
        if signature is None:
            entry["unresolved"] = True
            return entry
        entry["constituents"] = flatten_material_graph(signature, length_unit)
        if not entry["constituents"]:
            entry["unresolved"] = True
            return entry
    elif recipe.source == "text":
        value = ev.value(recipe.feature_ids[0], member)
        if value.state not in ("observed", "multi"):
            entry["unresolved"] = True
            return entry
        outcome = text_readings.get(value.display_value)
        if outcome is None or outcome.status != "ok":
            entry["unread"] = True
            entry["unread_value"] = value.display_value
            if outcome is not None:
                entry["reasons"] = list(outcome.reasons)
            return entry
        entry["constituents"] = outcome.constituents
    _check_total(ev, member, recipe, entry)
    return entry


def _evaluate_quantity_body(
    ev: ClassEvidence,
    member: str,
    mission_id: str,
    recipe: QuantityRecipe,
    evaluator: SafeFormulaEvaluator,
    compiled: dict[int, Any],
    ratio_limit: float,
    *,
    with_checks: bool = True,
) -> dict[str, Any]:
    body_row: dict[str, Any] = {
        "qid": mission_id + "/" + recipe.recipe_id,
        "body": recipe.body,
        "scope": recipe.scope,
        "posture": recipe.posture,
        "dimension": recipe.dimension,
        "volume_is": recipe.volume_is,
        "value_si": None,
        "rung_index": None,
        "rung_kind": None,
        "flags": [],
        "billed": False,
        "rung_errors": {},
    }
    for index, rung in enumerate(recipe.rungs):
        value, error = evaluate_source(ev, rung, member, evaluator, compiled)
        if value is not None and math.isfinite(value) and (value > 0):
            body_row.update({"value_si": value, "rung_index": index, "rung_kind": rung.kind})
            break
        body_row["rung_errors"][rung.kind] = error or "non_positive"
    if with_checks and body_row["value_si"] is not None and (recipe.posture == "bill"):
        body_row["flags"].extend(
            _cross_check_flags(ev, member, recipe, body_row, evaluator, compiled, ratio_limit)
        )
    return body_row


TOTAL_ROUNDING_TOLERANCE_FIELD_UNITS = 0.5


def _check_total(ev, member, recipe, entry):
    check = recipe.total_check
    if check is None or not entry["constituents"]:
        return
    total = numeric_value(ev.value(check.feature_id, member))
    if total is None or total <= 0:
        entry["reasons"].append("total_not_stated")
        return
    values = [c["values"].get(check.field) for c in entry["constituents"]]
    if any((not isinstance(v, (int, float)) or isinstance(v, bool) for v in values)):
        entry["reasons"].append("total_incomplete")
        return
    summed = sum(values) * check.field_si_scale
    total *= check.si_scale
    entry.update(total_sum=summed, total_value=total)
    if abs(summed - total) > TOTAL_ROUNDING_TOLERANCE_FIELD_UNITS * check.field_si_scale:
        entry["total_mismatch"] = True
        entry["reasons"].append("total_mismatch")


REASON_CLASS = dict.fromkeys(
    "no_recipe conflicting_recipes composition_unspecified composition_unresolved composition_unread composition_input_missing total_mismatch total_incomplete no_positive_quantity scope_not_in_composition double_bill whole_and_part_billed linked_without_bill reading_disagrees exclusion_contradicted layer_thickness_missing layer_unit_unknown fraction_missing constituent_quantity_undetermined no_bill_for_constituent constituent_identity_unresolved properties_missing density_contradicted mass_contradicted mass_routes_disagree volume_basis_unstated bill_without_body fraction_sum_mismatch linked_mass_ambiguous".split(),
    "review",
)
REASON_CLASS.update(
    dict.fromkeys(
        (
            "reader_failed",
            "total_not_stated",
            "linked_missing",
            "properties_not_requested",
            "mass_not_computed",
            # evidence_v5 hand-over flags (plan QTO_V5 WP6): the row remains billed
            "unit_policy_not_met",
            "unit_converted_from",
            "no_mass_path",
        ),
        "info",
    )
)


def no_physical_body(ev, member):
    return ev.value(STRUCT_HAS_REPRESENTATION, member).display_value == "no" and (
        not _member_has_positive_quantity(ev, member)
    )


@dataclass
class MemberRow:
    member: str
    status: str = "review"
    reasons: list = field(default_factory=list)
    identity: dict | None = None
    composition: dict | None = None
    bodies: list = field(default_factory=list)
    excluded: dict | None = None
    identity_candidates: list = field(default_factory=list)
    composition_candidates: list = field(default_factory=list)
    cautions: list = field(default_factory=list)
    needs: dict = field(default_factory=dict)
    group_id: str | None = None
    checks: dict = field(default_factory=dict)

    def to_line(self):
        return vars(self).copy()


def _assign_status(row):
    if row.status == "excluded":
        return
    for body in row.bodies:
        row.reasons.extend(body["flags"])
    row.reasons = list(dict.fromkeys(row.reasons))
    review = any((REASON_CLASS[r.split(":")[0]] == "review" for r in row.reasons))
    billed = any((b["billed"] for b in row.bodies))
    row.status = ("billed_flagged" if review else "complete") if billed else "review"


def _resolve(row, matched, kind, requested=True):
    original = {qid for qid, r in matched}
    survivors = [(qid, r) for qid, r in matched if not set(r.yields_to) & original]
    if not original:
        row.needs[kind] = "no_recipe" if requested else "not_requested"
        if requested:
            row.reasons.append("no_recipe:" + kind)
        elif row.identity is not None:
            row.reasons.append("composition_unspecified")
        return None
    if len(survivors) != 1:
        row.needs[kind] = "conflict"
        setattr(row, kind + "_candidates", [qid for qid, r in matched])
        row.reasons.append("conflicting_recipes:" + kind)
        return None
    row.needs[kind] = "ok"
    return survivors[0]


def identity_key(ev, recipe, member):
    raw = [ev.value(f, member).display_value for f in recipe.key_features]
    key = [
        next((g.label for g in recipe.value_groups if g.feature_id == f and v in g.values), v)
        for f, v in zip(recipe.key_features, raw)
    ]
    return key, raw


def identity_facets(matched):
    """Identity recipes are facets of one identity, not
    rival answers. Every match that does not yield to another match takes part,
    in qid order; Python chooses nothing. Returns (facets, combined recipe)."""
    original = {qid for qid, r in matched}
    facets = sorted(
        ((q, r) for q, r in matched if not set(r.yields_to) & original), key=lambda x: x[0]
    )
    if len(facets) < 2:
        return facets, facets[0][1] if facets else None
    combined = IdentityRecipe.model_construct(
        recipe_id="+".join(q for q, r in facets),
        applies_to=[],
        key_features=list(dict.fromkeys(f for q, r in facets for f in r.key_features)),
        value_groups=[],
        yields_to=[],
    )
    return facets, combined


def _apply_identity(ev, row, matched, stats):
    facets, combined = identity_facets(matched)
    if not facets:
        # No recipe, or every match yields to another (a cycle): nothing to combine.
        return _resolve(row, matched, "identity")
    row.identity = dict(qids=[q for q, r in facets], key=[], raw_key=[], facets=[])
    for qid, recipe in facets:
        key, raw = identity_key(ev, recipe, row.member)
        row.identity["facets"].append(dict(qid=qid, key=key, raw_key=raw))
        row.identity["key"] += key
        row.identity["raw_key"] += raw
        stats[qid]["resolved"] += 1
    row.needs["identity"] = "ok"
    return combined


def _apply_composition(ev, row, matched, identity, readings, stats, requested):
    selected = _resolve(row, matched, "composition", requested)
    if selected is None:
        return
    qid, recipe = selected
    entry = _execute_composition(
        ev, row.member, recipe, identity, readings.get(qid, {}), length_unit=ev.length_unit_label()
    )
    entry["qid"] = qid
    entry["feature_ids"] = list(recipe.feature_ids)
    entry.pop("recipe_id", None)
    entry["layer_thickness_field"] = recipe.layer_thickness_field
    entry["layer_thickness_si_scale"] = recipe.layer_thickness_si_scale
    entry["fraction_field"] = recipe.fraction_field
    row.composition = entry
    row.reasons.extend((r for r in entry.get("reasons", []) if r.split(":")[0] in REASON_CLASS))
    for state in ("unresolved", "unread"):
        if entry[state]:
            row.needs["composition"] = state
            row.reasons.append(f"composition_{state}:" + qid)
    if not entry["unresolved"] and (not entry["unread"]):
        stats[qid]["resolved"] += 1


def _matching(ev, member, items):
    return [
        (qid, r) for qid, r in items if all((match_condition(ev, member, c) for c in r.applies_to))
    ]


def _apply_exclusions(ev, row, matched):
    if not matched:
        return
    if no_physical_body(ev, row.member):
        row.status = "excluded"
        row.excluded = {"qids": [qid for qid, r in matched], "reason": "no_physical_body"}
    else:
        row.reasons.extend(("exclusion_contradicted:" + qid for qid, r in matched))


def _bill_quantities(ev, row, matched, evaluator, cache):
    bodies = [
        _evaluate_quantity_body(
            ev,
            row.member,
            qid.split("/")[0],
            r,
            evaluator,
            cache,
            contradiction_ratio(),
            with_checks=False,
        )
        for qid, r in matched
    ]
    tokens = {token_key(c["token"]) for c in (row.composition or {}).get("constituents", [])}
    by_scope = defaultdict(list)
    for body in bodies:
        scope = token_key(body["scope"])
        if scope != "whole" and scope not in tokens:
            body["flags"].append("scope_not_in_composition:" + body["qid"])
        elif body["posture"] == "bill" and body["value_si"] is not None:
            by_scope[scope].append(body)
    for scope, group in by_scope.items():
        if len(group) > 1:
            for b in group:
                b["flags"].append("double_bill:" + scope)
                b["double_bill_qids"] = [x["qid"] for x in group]
        else:
            group[0]["billed"] = True
    if any((b["billed"] and token_key(b["scope"]) == "whole" for b in bodies)):
        for b in bodies:
            if b["billed"] and token_key(b["scope"]) != "whole":
                b["billed"] = False
                b["flags"].append("whole_and_part_billed")
    billed_scopes = {token_key(b["scope"]) for b in bodies if b["billed"]}
    for b, (qid, recipe) in zip(bodies, matched):
        if b["posture"] == "linked" and (
            not any((f.startswith("scope_not_in_composition:") for f in b["flags"]))
        ):
            if token_key(b["scope"]) not in billed_scopes:
                b["flags"].append("linked_without_bill:" + token_key(b["scope"]))
        if b["billed"]:
            b["flags"].extend(
                _cross_check_flags(
                    ev, row.member, recipe, b, evaluator, cache, contradiction_ratio()
                )
            )
        if b["value_si"] is None:
            row.reasons.append(
                ("linked_missing:" if b["posture"] == "linked" else "no_positive_quantity:") + qid
            )
        if b["billed"] and no_physical_body(ev, row.member):
            b["billed"] = False
            b["flags"].append("bill_without_body")
    bills = [b for b in bodies if b["posture"] == "bill"]
    row.needs["quantity"] = (
        "ok"
        if any((b["billed"] for b in bills))
        else "no_recipe"
        if not bills
        else "blocked"
        if all((b["value_si"] is not None and b["flags"] for b in bills))
        else "no_value"
    )
    if not matched:
        row.reasons.append("no_recipe:quantity")
    row.bodies = bodies


def _text_readings(ev, valid, reader_fn, store):
    result = {}
    if reader_fn is None:
        return result
    for qid, recipe in valid["composition"]:
        if recipe.source != "text":
            continue
        distinct = list(
            dict.fromkeys(
                (
                    ev.value(recipe.feature_ids[0], m).display_value
                    for m in members_matching(ev, recipe.applies_to)
                    if ev.value(recipe.feature_ids[0], m).state in ("observed", "multi")
                )
            )
        )
        result[qid] = read_values(
            reader_fn,
            guide=recipe.reading_guide,
            fields=recipe.fields,
            examples=recipe.examples,
            items=[{"value_id": f"v{i + 1}", "value": v} for i, v in enumerate(distinct)],
            readings_store=store,
            store_key=qid + ":" + recipe.feature_ids[0],
        )
    return result


def _recipe_stats(ev, valid):
    stats = {}
    for kind, items in valid.items():
        for qid, recipe in items:
            matched = members_matching(ev, recipe.applies_to)
            stats[qid] = dict(
                qid=qid,
                mission_id=qid.split("/")[0],
                kind=kind,
                matched=len(matched),
                resolved=0,
                failures={},
                samples=[],
                rungs={},
                overlaps=[],
            )
    for kind in ("composition",):  # identity recipes combine
        items = valid[kind]
        populations = {qid: set(members_matching(ev, r.applies_to)) for qid, r in items}
        for i, (qid, recipe) in enumerate(items):
            for other, r in items[i + 1 :]:
                common = populations[qid] & populations[other]
                if not common:
                    continue
                samples = [m for m in ev.members if m in common][:5]
                for a, b, target in ((qid, other, r), (other, qid, recipe)):
                    stats[a]["overlaps"].append(
                        dict(
                            other_qid=b,
                            other_kind=kind,
                            other_source=getattr(target, "source", None),
                            other_feature_ids=getattr(
                                target, "feature_ids", getattr(target, "key_features", [])
                            ),
                            other_applies_to=[c.model_dump() for c in target.applies_to],
                            n_members=len(common),
                            sample_members=samples,
                        )
                    )
    return stats


def _finish_stats(ev, rows, stats, valid, readings):
    recipes = {qid: recipe for items in valid.values() for qid, recipe in items}
    for row in rows:
        failures = defaultdict(set)
        for body in row.bodies:
            slot = stats[body["qid"]]
            failures[body["qid"]].update(body["flags"])
            if body["value_si"] is not None:
                slot["resolved"] += 1
                rung = slot["rungs"].setdefault(
                    body["rung_kind"], {"billed": 0, "carried": 0, "values": []}
                )
                if body["billed"]:
                    rung["billed"] += 1
                    rung["values"].append(body["value_si"])
                elif body["posture"] == "linked" and (
                    not any((f.startswith("scope_not_in_composition:") for f in body["flags"]))
                ):
                    rung["carried"] += 1
                    rung["values"].append(body["value_si"])
        for reason in row.reasons:
            qids = [q for q in stats if reason.endswith(":" + q)]
            for qid in qids:
                failures[qid].add(reason)
        for kind in ("identity", "composition"):
            for qid in getattr(row, kind + "_candidates"):
                failures[qid].add("conflicting_recipes:" + kind)
        if row.composition:
            failures[row.composition["qid"]].update(row.composition.get("reasons", []))
        for qid, reasons in failures.items():
            slot, recipe = stats[qid], recipes[qid]
            features = getattr(recipe, "feature_ids", getattr(recipe, "key_features", []))
            if isinstance(recipe, QuantityRecipe):
                features = list(
                    dict.fromkeys(
                        f
                        for s in recipe.rungs
                        for f in ([s.feature_id] if s.feature_id else [])
                        + [i.feature_id for i in s.inputs]
                    )
                )
            for reason in reasons:
                slot["failures"][reason] = slot["failures"].get(reason, 0) + 1
                if len(slot["samples"]) < 8:
                    slot["samples"].append(
                        {
                            "member": row.member,
                            "reason": reason,
                            "inputs": {f: ev.value(f, row.member).display_value for f in features},
                        }
                    )
    for qid, outcomes in readings.items():
        stats[qid]["composition"] = dict(
            counts=dict(Counter(o.status for o in outcomes.values())),
            rejected=[
                dict(value=v, reasons=o.reasons)
                for v, o in outcomes.items()
                if o.status == "rejected"
            ][:5],
        )
    for slot in stats.values():
        for rung in slot["rungs"].values():
            values = rung.pop("values")
            rung.update(
                sum=sum(values) if values else None,
                p10=_pct(sorted(values), 0.1) if values else None,
                median=_pct(sorted(values), 0.5) if values else None,
                p90=_pct(sorted(values), 0.9) if values else None,
            )


def _mission_reports(ev, reports, needs, valid, errors, missions=None):
    """Coverage within each declared mission, including empty recipe reports."""
    populations = {
        qid: set(members_matching(ev, recipe.applies_to))
        for items in valid.values()
        for qid, recipe in items
    }
    result = []
    for report in reports:
        mid, need = report.mission_id, needs[report.mission_id]
        own = [populations[qid] for qid in populations if qid.startswith(mid + "/")]
        mission = (missions or {}).get(mid)
        population = (
            set(members_matching(ev, mission.population_conditions))
            if mission
            else set().union(*own)
        )
        items = valid.get("exclusion" if need == "structure" else need, [])
        covered = set().union(
            *(populations[qid] for qid, recipe in items if qid.startswith(mid + "/"))
        )
        other = set().union(
            *(populations[qid] for qid, recipe in items if not qid.startswith(mid + "/"))
        )
        left = [m for m in ev.members if m in population - covered]
        conflicts = [m for m in ev.members if m in population & other]
        result.append(
            dict(
                mission_id=mid,
                need=need,
                population_size=len(population),
                left_without_recipe=len(left),
                left_without_recipe_examples=left[:10],
                matched_by_other_mission=len(conflicts),
                matched_by_other_mission_examples=conflicts[:10],
                rejected_recipes=[
                    dict(key=k, errors=v)
                    for k, v in errors.items()
                    if k.startswith(mid + "/") and v
                ],
            )
        )
    return result


def _note_groups(ev, rows, valid):
    groups = []
    for kind in ("exclusion", "caution"):
        for qid, recipe in valid[kind]:
            matched = members_matching(ev, recipe.applies_to)
            if kind == "caution":
                groups.append(
                    dict(
                        kind=kind,
                        qid=qid,
                        text=recipe.text,
                        about_features=recipe.about_features,
                        n_matched=len(matched),
                        sample_members=matched[:10],
                    )
                )
            else:
                excluded = [m for m in matched if no_physical_body(ev, m)]
                excluded_set = set(excluded)
                contradicted = [m for m in matched if m not in excluded_set]
                groups.append(
                    dict(
                        kind=kind,
                        qid=qid,
                        explanation=recipe.explanation,
                        n_matched=len(matched),
                        n_excluded=len(excluded),
                        n_contradicted=len(contradicted),
                        sample_excluded=excluded[:10],
                        sample_contradicted=contradicted[:10],
                    )
                )
    return groups


def _totals(rows):
    totals, linked, histogram = (defaultdict(float), defaultdict(float), Counter())
    for row in rows:
        histogram[str(sum((b["billed"] for b in row.bodies)))] += 1
        for b in row.bodies:
            if b["value_si"] is None:
                continue
            if b["billed"]:
                totals[b["dimension"]] += b["value_si"]
            elif b["posture"] == "linked" and (
                not any((f.startswith("scope_not_in_composition:") for f in b["flags"]))
            ):
                linked[b["dimension"]] += b["value_si"]
    return (dict(totals), dict(linked), dict(histogram))


def apply_recipes(
    ev, reports, *, reader_fn=None, evaluator=None, readings_store=None, missions=None
):
    evaluator = evaluator or SafeFormulaEvaluator()
    needs = {report.mission_id: need for need, report in reports}
    wrapped = [r for need, r in reports]
    valid, errors = _validated_set(ev, wrapped, needs, missions)
    readings = _text_readings(ev, valid, reader_fn, readings_store)
    stats, rows, cache = (_recipe_stats(ev, valid), [], {})
    for member in ev.members:
        row = MemberRow(
            member,
            needs=dict(
                identity="no_recipe",
                composition="no_recipe" if valid["composition"] else "not_requested",
                quantity="no_recipe",
            ),
        )
        matches = {kind: _matching(ev, member, items) for kind, items in valid.items()}
        row.cautions = [qid for qid, r in matches.get("caution", [])]
        _apply_exclusions(ev, row, matches.get("exclusion", []))
        if row.status != "excluded":
            identity = _apply_identity(ev, row, matches.get("identity", []), stats)
            _apply_composition(
                ev,
                row,
                matches.get("composition", []),
                identity,
                readings,
                stats,
                bool(valid["composition"]),
            )
            _bill_quantities(ev, row, matches.get("quantity", []), evaluator, cache)
            _assign_status(row)
        rows.append(row)
    _finish_stats(ev, rows, stats, valid, readings)
    billed, linked, histogram = _totals(rows)
    mission_reports = _mission_reports(ev, wrapped, needs, valid, errors, missions)
    _population_metadata(rows, stats, wrapped, missions)
    reason_counts = Counter((r.split(":")[0] for row in rows for r in row.reasons))
    return dict(
        members=[r.to_line() for r in rows],
        status_counts=dict(Counter((r.status for r in rows))),
        review_groups=_note_groups(ev, rows, valid),
        billed_totals=billed,
        linked_totals=linked,
        billed_bodies_per_member=histogram,
        rule_touches=dict(reason_counts),
        recipe_stats=stats,
        mission_reports=mission_reports,
        validation_errors={k: v for k, v in errors.items() if v},
    )


def _population_metadata(rows, stats, reports, missions):
    conditions = {}
    for qid, kind, recipe in _recipe_items(reports):
        mission = (missions or {}).get(qid.split("/")[0])
        conditions[qid] = dict(
            applies_to=[c.model_dump() for c in recipe.applies_to],
            population_conditions=[c.model_dump() for c in mission.population_conditions]
            if mission
            else [],
        )
        if qid in stats:
            stats[qid].update(conditions[qid])
    for row in rows:
        facets = (row.identity or {}).get("facets", [])
        for entry in (*facets, row.composition, *row.bodies):
            if entry is not None:
                entry.update(conditions[entry["qid"]])


def _pct(ordered: list[float], fraction: float) -> float:
    if not ordered:
        return 0.0
    if len(ordered) == 1:
        return ordered[0]
    position = fraction * (len(ordered) - 1)
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    weight = position - lower
    return ordered[lower] * (1 - weight) + ordered[upper] * weight


def uncovered_populations(plan, ev):
    return {
        need: len(
            set(ev.members)
            - set().union(
                *(
                    set(members_matching(ev, m.population_conditions))
                    for m in plan.missions
                    if m.need == need
                )
            )
        )
        for need in ("identity", "composition", "quantity", "structure")
    }


def written_numbers(fragment: str) -> list[float]:
    """Numbers written in a fragment: maximal runs of digits and separators."""
    numbers: list[float] = []
    run = ""
    for ch in fragment + " ":
        if ch.isdigit() or (ch in ".," and run):
            run += ch
            continue
        token = run.rstrip(".,")
        run = ""
        if not token:
            continue
        for candidate in {token.replace(",", "."), token.replace(",", "")}:
            try:
                numbers.append(float(candidate))
            except ValueError:
                pass
    return numbers
