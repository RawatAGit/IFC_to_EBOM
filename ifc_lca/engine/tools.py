"""Read-only investigation tools for scouts (spec §6), with trace and budgets.

Every call is traced (query_id), bounded (<= 6,000 characters, paged,
clipped, never silently), and budget-refused with a finalize-now message.
The Condition semantics are shared with the executor (one implementation).
"""

from __future__ import annotations
import json
import math
import random
import threading
import time
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Callable, Literal, Sequence
from ifc_lca.base.duckdb_engine import connect_four_tables
from ifc_lca.base.models import FeatureValue
from ifc_lca.core.physics.ast_sandbox import FormulaError, SafeFormulaEvaluator
from ifc_lca.core.physics.quantities import numeric_value
from ifc_lca.engine.contracts_core import (
    Condition,
    Constant,
    Input,
    ReadBatch,
    ReadExample,
    ReadField,
    Source,
    SourceShape,
    Mission,
    IdentityRecipe,
    CompositionRecipe,
    QuantityRecipe,
    ExclusionRecipe,
    Caution,
    ScoutReport,
)
from ifc_lca.engine.evidence_core import ClassEvidence
from ifc_lca.engine.executor import (
    ReaderFn,
    evaluate_source,
    flatten_material_graph,
    match_condition,
    members_matching,
    verify_constituents,
    validate_recipes,
    scope_reports,
    no_physical_body,
    token_key,
    _recipe_items,
    _evaluate_quantity_body,
    _execute_composition,
    _validated_set,
    _matching,
    identity_facets,
    contradiction_ratio,
)
from ifc_lca.engine.sql_trace import ToolTrace, _SQL_OK, _SQL_WRITE

_ABSENT = FeatureValue(state="absent", value=None, display_value="ABSENT")
_MAX_RESULT_CHARS = 6000
_VALUE_CLIP = 300
_MAX_SQL_ROWS = 50
_MAX_ROWS_MEMBERS = 20
_MAX_ROWS_FEATURES = 12


@dataclass
class RunBudget:
    """Per-scout-run tool budget (modeled on the scouts' ToolBudget)."""

    tool_calls_limit: int
    raw_sql_limit: int
    cancelled: bool = False
    tool_calls_used: int = 0
    raw_sql_calls_used: int = 0
    refused: int = 0
    tool_counts: Counter = field(default_factory=Counter)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def consume(self, tool: str) -> dict[str, Any] | None:
        with self._lock:
            if tool == "sql" and self.raw_sql_calls_used >= self.raw_sql_limit:
                self.refused += 1
                return {
                    "error": "budget_exhausted",
                    "message": "Return your report now with what you have.",
                    "detail": "sql sub-budget spent",
                }
            if self.tool_calls_used >= self.tool_calls_limit:
                self.refused += 1
                return {
                    "error": "budget_exhausted",
                    "message": "Return your report now with what you have.",
                }
            self.tool_counts[tool] += 1
            self.tool_calls_used += 1
            if tool == "sql":
                self.raw_sql_calls_used += 1
            return None

    def stats(self) -> dict[str, Any]:
        with self._lock:
            return {
                "tool_calls_used": self.tool_calls_used,
                "tool_calls_limit": self.tool_calls_limit,
                "tool_counts": dict(self.tool_counts),
                "raw_sql_calls_used": self.raw_sql_calls_used,
                "raw_sql_limit": self.raw_sql_limit,
                "refused": self.refused,
            }


@dataclass
class ToolContext:
    evidence: ClassEvidence
    tracer: ToolTrace
    role: str
    budget: RunBudget
    reader_fn: ReaderFn | None = None
    mission: Mission | None = None
    missions: dict = field(default_factory=dict)
    registry: Any = None
    validation_asks: int = 0
    validation_errors: dict = field(default_factory=dict)
    retry_feedback: list = field(default_factory=list)


def _clip(text: Any, cap: int = _VALUE_CLIP) -> dict[str, Any]:
    raw = str(text)
    return {"value": raw[:cap], "clipped": True} if len(raw) > cap else {"value": raw}


def _lists_of(payload: Any, path: str = "") -> list[tuple[str, list]]:
    found: list[tuple[str, list]] = []
    if isinstance(payload, list):
        found.append((path, payload))
        for index, item in enumerate(payload):
            found.extend(_lists_of(item, f"{path}[{index}]"))
    elif isinstance(payload, dict):
        for key, value in payload.items():
            found.extend(_lists_of(value, f"{path}.{key}" if path else str(key)))
    return found


def _bound_result(payload: Any) -> Any:
    """Trim the largest lists at list boundaries until the result fits."""
    raw = json.dumps(payload, ensure_ascii=False, default=str)
    if len(raw) <= _MAX_RESULT_CHARS:
        return payload
    trimmed: dict[str, int] = {}
    work = payload
    for _ in range(24):
        lists = [entry for entry in _lists_of(work) if len(entry[1]) > 1]
        if not lists:
            break
        path, biggest = max(lists, key=lambda entry: len(json.dumps(entry[1], default=str)))
        keep = max(1, len(biggest) // 2)
        trimmed[path] = len(biggest)
        biggest[:] = biggest[:keep]
        raw = json.dumps(work, ensure_ascii=False, default=str)
        if len(raw) <= _MAX_RESULT_CHARS:
            break
    if isinstance(work, dict):
        work = {**work, "truncated": True, "trimmed_lists": trimmed}
        raw = json.dumps(work, ensure_ascii=False, default=str)
        if len(raw) > _MAX_RESULT_CHARS:
            return {"truncated": True, "preview": raw[: _MAX_RESULT_CHARS - 60]}
    return work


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


class EvidenceToolkit:
    """One evidence view; every method returns a bounded, traced payload."""

    # -- plumbing ----------------------------------------------------------

    def __init__(self, context: ToolContext):
        self.ctx = context

    def _call(self, tool: str, arguments: dict[str, Any], fn) -> dict[str, Any]:
        if self.ctx.budget.cancelled:
            return {"error": "cancelled"}
        query_id = self.ctx.tracer.next_id()
        started = time.perf_counter()
        refusal = self.ctx.budget.consume(tool)
        if refusal is not None:
            self.ctx.tracer.record(
                {
                    "query_id": query_id,
                    "role": self.ctx.role,
                    "tool": tool,
                    "arguments": arguments,
                    "result": refusal,
                    "elapsed_ms": 0,
                    "budget_refusal": True,
                }
            )
            return {"query_id": query_id, **refusal}
        try:
            result = fn()
        except Exception as exc:  # noqa: BLE001 - surfaced to the agent, traced
            result = {"error": f"{type(exc).__name__}: {exc}"[:400]}
        payload = _bound_result(result)
        self.ctx.tracer.record(
            {
                "query_id": query_id,
                "role": self.ctx.role,
                "tool": tool,
                "arguments": arguments,
                "result": payload,
                "elapsed_ms": int(round(1000 * (time.perf_counter() - started))),
            }
        )
        if isinstance(payload, dict):
            return {"query_id": query_id, **payload}
        return {"query_id": query_id, "result": payload}

    def _known_feature(self, feature_id: str) -> str | None:
        if feature_id not in self.ctx.evidence.values:
            return f"unknown feature {feature_id}"
        return None

    def _where(self, where: Sequence[Condition] | None) -> list[Condition]:
        return list(where or [])

    def handed_in(self):
        if self.ctx.registry is None:
            return []
        with self.ctx.registry.lock:
            return [
                r
                for mid, r in self.ctx.registry.reports.items()
                if mid != self.ctx.mission.mission_id
            ]

    def check_recipe(
        self,
        kind: Literal["identity", "composition", "quantity", "exclusion", "caution"],
        recipe: dict,
    ) -> dict:
        """Validate and dry-run one recipe inside this mission, without a reader call."""
        return self._call(
            "check_recipe", dict(kind=kind, recipe=recipe), lambda: self._check_recipe(kind, recipe)
        )

    def _check_recipe(self, kind, payload):
        if self.ctx.mission is None:
            return dict(valid=False, errors=["no mission context"])
        models = dict(
            identity=IdentityRecipe,
            composition=CompositionRecipe,
            quantity=QuantityRecipe,
            exclusion=ExclusionRecipe,
            caution=Caution,
        )
        try:
            recipe = models[kind].model_validate(payload)
        except ValueError as exc:
            return dict(valid=False, errors=[str(exc)])
        mid = self.ctx.mission.mission_id
        report = ScoutReport(
            mission_id=mid,
            findings="",
            **{dict(exclusion="exclusions", caution="cautions").get(kind, kind): [recipe]},
        )
        reports = [report, *self.handed_in()]
        needs = {m: v.need for m, v in self.ctx.missions.items()}
        needs[mid] = self.ctx.mission.need
        errors = validate_recipes(self.ctx.evidence, reports, needs, self.ctx.missions)
        own_errors = [e for q, es in errors.items() if q.startswith(mid + "/") for e in es]
        scoped = next(_recipe_items(scope_reports([report], self.ctx.missions)))[2]
        matched = members_matching(self.ctx.evidence, scoped.applies_to)
        dry = dict(n_matched=len(matched), sample_members=matched[:5])
        dry.update(self._dry_recipe(kind, scoped, matched, reports, needs))
        overlaps = self._check_overlaps(kind, scoped, set(matched))
        effects = [
            f"matches {len(matched)} members of {len(self.ctx.evidence.members)} in the class"
        ]
        if kind == "quantity":
            effects.append(
                f"{scoped.posture} candidate: resolves {len(matched) - dry['n_unresolved']} members by {scoped.dimension}; {dry['n_bill_without_body']} have no body (no representation, no positive quantity)"
            )
        if kind == "exclusion":
            effects.append(
                f"excludes {dry['n_verified']} verified no-body members; {dry['n_contradicted']} contradict the exclusion"
            )
        return dict(
            valid=not own_errors, errors=own_errors, dry_run=dry, overlaps=overlaps, effect=effects
        )

    def _dry_recipe(self, kind, recipe, matched, reports, needs):
        ev = self.ctx.evidence
        if kind == "quantity":
            evaluator, cache = SafeFormulaEvaluator(), {}
            rows = [
                _evaluate_quantity_body(
                    ev,
                    m,
                    self.ctx.mission.mission_id,
                    recipe,
                    evaluator,
                    cache,
                    contradiction_ratio(),
                )
                for m in matched
            ]
            rungs = {}
            for name in dict.fromkeys(s.kind for s in recipe.rungs):
                values = sorted(r["value_si"] for r in rows if r["rung_kind"] == name)
                rungs[name] = dict(
                    resolved=len(values),
                    sum=sum(values) if values else None,
                    p10=_pct(values, 0.1) if values else None,
                    median=_pct(values, 0.5) if values else None,
                    p90=_pct(values, 0.9) if values else None,
                )
            return dict(
                rungs=rungs,
                n_unresolved=sum(r["value_si"] is None for r in rows),
                n_bill_without_body=sum(
                    recipe.posture == "bill"
                    and r["value_si"] is not None
                    and no_physical_body(ev, m)
                    for m, r in zip(matched, rows)
                ),
                reading_disagrees=sum(bool(r["flags"]) for r in rows),
            )
        if kind == "exclusion":
            n = sum(no_physical_body(ev, m) for m in matched)
            return dict(n_verified=n, n_contradicted=len(matched) - n)
        if kind == "identity":
            keys = Counter(self._identity_key(recipe, m) for m in matched)
            return dict(
                n_distinct_keys=len(keys),
                top_keys=[dict(key=k, n=n) for k, n in keys.most_common(10)],
            )
        if kind == "composition":
            if recipe.source == "text":
                return dict(reading="use try_reading")
            valid, _ = _validated_set(ev, reports, needs, self.ctx.missions)
            entries = []
            for m in matched:
                identity = identity_facets(_matching(ev, m, valid["identity"]))[1]
                entries.append(
                    _execute_composition(
                        ev,
                        m,
                        recipe,
                        identity,
                        {},
                        length_unit=ev.length_unit_label(),
                    )
                )
            return dict(
                constituent_counts=dict(Counter(len(e["constituents"]) for e in entries)),
                sample_compositions=entries[:3],
            )
        return {}

    def _identity_key(self, recipe, member):
        # Only agent-written value groups alter an exact key.
        ev = self.ctx.evidence
        return tuple(
            next(
                (
                    g.label
                    for g in recipe.value_groups
                    if g.feature_id == f and ev.value(f, member).display_value in g.values
                ),
                ev.value(f, member).display_value,
            )
            for f in recipe.key_features
        )

    def _check_overlaps(self, kind, recipe, matched):
        ev, overlaps = self.ctx.evidence, []
        for qid, other_kind, other in _recipe_items(
            scope_reports(self.handed_in(), self.ctx.missions)
        ):
            applies = kind == "composition" and other_kind == kind  # identity facets combine
            applies |= (
                kind == "quantity"
                and recipe.posture == "bill"
                and other_kind == "quantity"
                and other.posture == "bill"
                and token_key(recipe.scope) == token_key(other.scope)
            )
            applies |= kind == "exclusion" and other_kind == "quantity" and other.posture == "bill"
            if not applies:
                continue
            common = matched & set(members_matching(ev, other.applies_to))
            if other_kind == "quantity":
                common = {
                    m
                    for m in common
                    if _evaluate_quantity_body(
                        ev,
                        m,
                        qid.split("/")[0],
                        other,
                        SafeFormulaEvaluator(),
                        {},
                        contradiction_ratio(),
                    )["value_si"]
                    is not None
                    and not no_physical_body(ev, m)
                }
            if common:
                row = dict(other_qid=qid, n_members=len(common))
                if other_kind == "quantity":
                    row["scope"] = other.scope
                overlaps.append(row)
        return overlaps

    # -- tools ---------------------------------------------------------------

    def values(
        self,
        feature_id: str,
        where: Sequence[Condition] | None = None,
        offset: int = 0,
        limit: int = 50,
        contains: str | None = None,
    ) -> dict[str, Any]:
        offset_i, limit_i = (max(0, int(offset)), max(1, min(int(limit), 200)))

        def _run() -> dict[str, Any]:
            if error := self._known_feature(feature_id):
                return {"error": error}
            matched = members_matching(self.ctx.evidence, self._where(where))
            counts: Counter[str] = Counter()
            values = self.ctx.evidence.values[feature_id]
            for member in matched:
                value = values.get(member, _ABSENT)
                if value.state in ("observed", "multi"):
                    counts[value.display_value] += 1
            ranked = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
            if contains:
                ranked = [kv for kv in ranked if contains.lower() in kv[0].lower()]
            page = ranked[offset_i : offset_i + limit_i]
            return {
                "feature_id": feature_id,
                "total_distinct": len(ranked),
                "n_members_matched": len(matched),
                "offset": offset_i,
                "limit": limit_i,
                "has_more": offset_i + limit_i < len(ranked),
                "values": [{**_clip(display), "n": count} for display, count in page],
            }

        return self._call(
            "values",
            {
                "feature_id": feature_id,
                "where": [w.model_dump() for w in self._where(where)],
                "offset": offset_i,
                "limit": limit_i,
                "contains": contains,
            },
            _run,
        )

    def numbers(self, feature_id: str, where: Sequence[Condition] | None = None) -> dict[str, Any]:

        def _run() -> dict[str, Any]:
            if error := self._known_feature(feature_id):
                return {"error": error}
            ev = self.ctx.evidence
            matched = members_matching(ev, self._where(where))
            values = ev.values[feature_id]
            numbers = [
                number
                for member in matched
                for number in [numeric_value(values.get(member, _ABSENT))]
                if number is not None
            ]
            ordered = sorted(numbers)
            kinds = sorted(ev.measure_kinds.get(feature_id, set()))
            unit: dict[str, Any] | None = None
            if kinds:
                from ifc_lca.engine.measures import schema_kind_hint

                for kind in kinds:
                    hint = schema_kind_hint(kind)
                    if hint:
                        entry = ev.project_units.get(f"{hint.upper()}UNIT")
                        if entry:
                            unit = {
                                "unit_type": f"{hint.upper()}UNIT",
                                "name": entry.get("name"),
                                "prefix": entry.get("prefix"),
                            }
                            break
            return {
                "feature_id": feature_id,
                "n_members_matched": len(matched),
                "n_numeric": len(numbers),
                "n_missing": len(matched) - len(numbers),
                "n_zero": sum((1 for n in numbers if n == 0)),
                "n_negative": sum((1 for n in numbers if n < 0)),
                "min": ordered[0] if ordered else None,
                "p10": _pct(ordered, 0.1) if ordered else None,
                "median": _pct(ordered, 0.5) if ordered else None,
                "p90": _pct(ordered, 0.9) if ordered else None,
                "max": ordered[-1] if ordered else None,
                "sum": sum(ordered) if ordered else None,
                "declared_value_types": kinds,
                "project_unit": unit,
            }

        return self._call(
            "numbers",
            {"feature_id": feature_id, "where": [w.model_dump() for w in self._where(where)]},
            _run,
        )

    def rows(
        self,
        feature_ids: Sequence[str],
        where: Sequence[Condition] | None = None,
        limit: int = 10,
        seed: int = 0,
    ) -> dict[str, Any]:
        wanted = list(feature_ids)[:_MAX_ROWS_FEATURES]
        cap = max(1, min(int(limit), _MAX_ROWS_MEMBERS))

        def _run() -> dict[str, Any]:
            for feature_id in wanted:
                if error := self._known_feature(feature_id):
                    return {"error": error}
            ev = self.ctx.evidence
            matched = members_matching(ev, self._where(where))
            sampled = matched if len(matched) <= cap else random.Random(seed).sample(matched, cap)
            return {
                "n_members_matched": len(matched),
                "seed": seed,
                "rows": [
                    {
                        "member": member,
                        "values": {
                            feature_id: _clip(ev.value(feature_id, member).display_value)["value"]
                            for feature_id in wanted
                        },
                    }
                    for member in sampled
                ],
            }

        return self._call(
            "rows",
            {
                "feature_ids": wanted,
                "where": [w.model_dump() for w in self._where(where)],
                "limit": cap,
                "seed": seed,
            },
            _run,
        )

    def crosstab(
        self,
        feature_a: str,
        feature_b: str,
        where: Sequence[Condition] | None = None,
        limit: int = 30,
    ) -> dict[str, Any]:
        cap = max(1, min(int(limit), 100))

        def _run() -> dict[str, Any]:
            for feature_id in (feature_a, feature_b):
                if error := self._known_feature(feature_id):
                    return {"error": error}
            ev = self.ctx.evidence
            matched = members_matching(ev, self._where(where))
            values_a = ev.values[feature_a]
            values_b = ev.values[feature_b]
            pairs: Counter[tuple[str, str]] = Counter()
            for member in matched:
                a = values_a.get(member, _ABSENT)
                b = values_b.get(member, _ABSENT)
                if a.state in ("observed", "multi") and b.state in ("observed", "multi"):
                    pairs[a.display_value, b.display_value] += 1
            top = sorted(pairs.items(), key=lambda kv: (-kv[1], kv[0]))[:cap]
            return {
                "feature_a": feature_a,
                "feature_b": feature_b,
                "n_members_matched": len(matched),
                "total_pairs": sum(pairs.values()),
                "n_distinct_pairs": len(pairs),
                "pairs": [
                    {"a": _clip(a)["value"], "b": _clip(b)["value"], "n": n} for (a, b), n in top
                ],
            }

        return self._call(
            "crosstab",
            {
                "feature_a": feature_a,
                "feature_b": feature_b,
                "where": [w.model_dump() for w in self._where(where)],
                "limit": cap,
            },
            _run,
        )

    def _evaluate(self, expression, inputs, constants, where):
        ev = self.ctx.evidence
        evaluator = SafeFormulaEvaluator()
        try:
            from ifc_lca.engine.executor import compile_formula

            compiled = compile_formula(evaluator, expression)
        except FormulaError as exc:
            return {"error": f"expression rejected: {exc}"}
        roles = {i.role for i in inputs} | {c.role for c in constants}
        free = set(compiled.free_names)
        if free - roles:
            return {"error": f"expression names undeclared roles {sorted(free - roles)}"}
        if roles - free:
            return {"error": f"declared roles unused in expression {sorted(roles - free)}"}
        from ifc_lca.engine.derivation import BASIS_DIMENSIONS, DimensionError, _expression_dimension

        declared = {
            **{i.role: BASIS_DIMENSIONS[i.dimension] for i in inputs},
            **{c.role: BASIS_DIMENSIONS[c.dimension] for c in constants},
        }
        dimension_error = None
        dimension = None
        try:
            dimension = _expression_dimension(expression, declared).display()
        except DimensionError as exc:
            dimension_error = str(exc)
        return self._formula_results(
            inputs, constants, where, evaluator, compiled, dimension, dimension_error
        )

    def _formula_results(
        self, inputs, constants, where, evaluator, compiled, dimension, dimension_error
    ):
        ev = self.ctx.evidence
        matched = members_matching(ev, self._where(where))
        results: list[float] = []
        n_missing_input = 0
        n_non_positive = 0
        n_error = 0
        samples: list[dict[str, Any]] = []
        for member in matched:
            binding: dict[str, float] = {c.role: float(c.value) for c in constants}
            raw: dict[str, float | None] = {}
            missing = False
            for item in inputs:
                number = numeric_value(ev.value(item.feature_id, member))
                raw[item.role] = number
                if number is None:
                    missing = True
                    continue
                binding[item.role] = number * item.si_scale
            if missing:
                n_missing_input += 1
                continue
            try:
                value = evaluator.evaluate(compiled, binding)
            except FormulaError:
                n_error += 1
                continue
            if not (math.isfinite(value) and value > 0):
                n_non_positive += 1
                continue
            results.append(value)
            if len(samples) < 5:
                scaled = {
                    item.role: None if raw[item.role] is None else raw[item.role] * item.si_scale
                    for item in inputs
                }
                samples.append({"member": member, "inputs": scaled, "result": value})
        ordered = sorted(results)
        return {
            "n_matched": len(matched),
            "n_evaluated": len(results),
            "n_missing_input": n_missing_input,
            "n_non_positive": n_non_positive,
            "n_error": n_error,
            "p10": _pct(ordered, 0.1) if ordered else None,
            "median": _pct(ordered, 0.5) if ordered else None,
            "p90": _pct(ordered, 0.9) if ordered else None,
            "sum": sum(ordered) if ordered else None,
            "dimension": dimension,
            "dimension_error": dimension_error,
            "samples": samples,
        }

    def evaluate(
        self,
        expression: str,
        inputs: Sequence[Input],
        constants: Sequence[Constant] | None = None,
        where: Sequence[Condition] | None = None,
    ) -> dict[str, Any]:
        constants = list(constants or [])

        return self._call(
            "evaluate",
            {
                "expression": expression,
                "inputs": [i.model_dump() for i in inputs],
                "constants": [c.model_dump() for c in constants],
                "where": [w.model_dump() for w in self._where(where)],
            },
            lambda: self._evaluate(expression, inputs, constants, where),
        )

    def compare(
        self, a: SourceShape, b: SourceShape, where: Sequence[Condition] | None = None
    ) -> dict[str, Any]:

        def _run() -> dict[str, Any]:
            result = _compare(a, b)
            problems = {name: _handover_error(s) for name, s in (("a", a), ("b", b))}
            if any(problems.values()):
                result["not_valid_in_a_recipe"] = {k: v for k, v in problems.items() if v}
            return result

        def _compare(a, b) -> dict[str, Any]:
            ev = self.ctx.evidence
            evaluator = SafeFormulaEvaluator()
            matched = members_matching(ev, self._where(where))
            both: list[tuple[str, float, float]] = []
            only_a = only_b = 0
            for member in matched:
                value_a, _ = evaluate_source(ev, a, member, evaluator)
                value_b, _ = evaluate_source(ev, b, member, evaluator)
                positive_a = value_a is not None and value_a > 0
                positive_b = value_b is not None and value_b > 0
                if positive_a and positive_b:
                    both.append((member, value_a, value_b))
                elif positive_a:
                    only_a += 1
                elif positive_b:
                    only_b += 1
            ratios = sorted((va / vb for _m, va, vb in both))
            extremes = sorted(both, key=lambda row: abs(row[1] / row[2] - 1.0), reverse=True)[:5]
            return {
                "n_members_matched": len(matched),
                "n_both": len(both),
                "n_only_a": only_a,
                "n_only_b": only_b,
                "p10": _pct(ratios, 0.1) if ratios else None,
                "median": _pct(ratios, 0.5) if ratios else None,
                "p90": _pct(ratios, 0.9) if ratios else None,
                "n_outside_0_5_to_2": sum((1 for r in ratios if not 0.5 <= r <= 2.0)),
                "extremes": [
                    {"member": m, "a": va, "b": vb, "ratio": va / vb} for m, va, vb in extremes
                ],
            }

        return self._call(
            "compare",
            {
                "a": a.model_dump(),
                "b": b.model_dump(),
                "where": [w.model_dump() for w in self._where(where)],
            },
            _run,
        )

    def _related_properties(self, connection, token_list):
        if not token_list:
            return {}, {}
        rows = connection.execute(
            f"""
                    SELECT e.entity_token, e.ifc_class, e.name, p.name, prop.name,
                           nominal.value_text, nominal.numeric_value
                    FROM elements e
                    JOIN relationships rel
                      ON rel.target_step_id = e.step_id
                     AND rel.source_ifc_class = 'IfcRelDefinesByProperties'
                     AND rel.attribute_name = 'RelatedObjects'
                    JOIN relationships de
                      ON de.source_step_id = rel.source_step_id
                      AND de.attribute_name = 'RelatingPropertyDefinition'
                      AND de.target_ifc_class = 'IfcPropertySet'
                    JOIN elements p ON p.step_id = de.target_step_id
                    JOIN relationships pe
                      ON pe.source_step_id = p.step_id
                      AND pe.attribute_name = 'HasProperties'
                      AND pe.target_ifc_class = 'IfcPropertySingleValue'
                    JOIN elements prop ON prop.step_id = pe.target_step_id
                    LEFT JOIN attributes nominal
                      ON nominal.step_id = prop.step_id
                     AND nominal.attribute_name = 'NominalValue'
                     AND nominal.attribute_ordinal IS NULL
                    WHERE e.entity_token IN (
                      SELECT unnest(?::VARCHAR[])
                    )
                    """,
            [token_list],
        ).fetchall()
        props: dict[str, dict[str, str]] = {token: {} for token in token_list}
        classes: dict[str, tuple[str, str | None]] = {}
        for token, ifc_class, name, _pset, _prop, text, _num in rows:
            classes[str(token)] = (str(ifc_class), name)
        name_rows = connection.execute(
            "SELECT entity_token, ifc_class, name FROM elements WHERE entity_token IN (SELECT unnest(?::VARCHAR[]))",
            [token_list],
        ).fetchall()
        for token, ifc_class, name in name_rows:
            classes[str(token)] = (str(ifc_class), name)
        for token, _ifc_class, _name, pset, prop, text, _num in rows:
            slot = props[str(token)]
            if len(slot) < 25:
                slot[f"{pset}/{prop}"] = str(text) if text is not None else "null"
        return props, classes

    def _related_entities(self, member, cap):
        ev = self.ctx.evidence
        if member not in ev.members:
            return {"error": f"unknown member {member}"}
        connection = connect_four_tables(ev.database, read_only=True)
        try:
            edge_rows = connection.execute(
                """
                    SELECT parent.target_entity_token, parent.target_ifc_class,
                           child.target_entity_token, child.target_ifc_class
                    FROM relationships parent
                    JOIN relationships child
                      ON child.source_step_id = parent.source_step_id
                     AND child.source_ifc_class = parent.source_ifc_class
                    WHERE parent.source_ifc_class IN ('IfcRelAggregates', 'IfcRelNests')
                      AND parent.attribute_name = 'RelatingObject'
                      AND child.attribute_name = 'RelatedObjects'
                      AND (parent.target_entity_token = ? OR child.target_entity_token = ?)
                    """,
                [member, member],
            ).fetchall()
            tokens: set[str] = set()
            direction: dict[str, str] = {}
            for parent_token, parent_class, child_token, _child_class in edge_rows:
                if child_token == member and parent_token:
                    tokens.add(str(parent_token))
                    direction[str(parent_token)] = "parent"
                elif parent_token == member and child_token:
                    tokens.add(str(child_token))
                    direction[str(child_token)] = "child"
            token_list = sorted(tokens)[: 2 * cap]
            entities: list[dict[str, Any]] = []
            props, classes = self._related_properties(connection, token_list)
            for token in token_list:
                ifc_class, name = classes.get(token, ("<missing>", None))
                entities.append(
                    {
                        "token": token,
                        "ifc_class": ifc_class,
                        "name": name,
                        "direction": direction.get(token),
                        "properties": props.get(token, {}),
                    }
                )
        finally:
            connection.close()
        return {"member": member, "related": entities}

    def related(
        self, member: str | None = None, where: Sequence[Condition] | None = None, limit: int = 5
    ) -> dict[str, Any]:
        cap = max(1, min(int(limit), 20))

        def _counts() -> dict[str, Any]:
            ev = self.ctx.evidence
            matched = members_matching(ev, self._where(where))
            parents: Counter[str] = Counter()
            children: Counter[str] = Counter()
            for m in matched:
                for cls in ev.data.parent_classes_by_member.get(m, ()):
                    parents[cls] += 1
                for cls in ev.data.child_classes_by_member.get(m, ()):
                    children[cls] += 1
            return {
                "n_members_matched": len(matched),
                "parents": dict(sorted(parents.items())),
                "children": dict(sorted(children.items())),
            }

        if member is None:
            return self._call(
                "related",
                {
                    "member": None,
                    "where": [w.model_dump() for w in self._where(where)],
                    "limit": cap,
                },
                _counts,
            )
        return self._call(
            "related", {"member": member, "limit": cap}, lambda: self._related_entities(member, cap)
        )

    def material(self, member: str) -> dict[str, Any]:

        def _run() -> dict[str, Any]:
            ev = self.ctx.evidence
            if member not in ev.members:
                return {"error": f"unknown member {member}"}
            value = ev.value("material:signature", member)
            if value.state not in ("observed", "multi"):
                return {"error": "no material assignment for this member"}
            payload = value.value
            signature = None
            if isinstance(payload, dict):
                signature = payload.get("structured")
            elif isinstance(payload, list):
                signature = [item.get("structured") for item in payload if isinstance(item, dict)]
            constituents = flatten_material_graph(signature, ev.length_unit_label())
            raw = json.dumps(signature, ensure_ascii=False, default=str)
            return {
                "member": member,
                "constituents": constituents,
                "raw_graph": raw[:3000] + "…" if len(raw) > 3000 else raw,
                "raw_graph_clipped": len(raw) > 3000,
            }

        return self._call("material", {"member": member}, _run)

    def try_reading(
        self,
        feature_id: str,
        values: Sequence[str],
        reading_guide: str,
        fields: Sequence[ReadField],
        examples: Sequence[ReadExample],
    ) -> dict[str, Any]:
        chosen = list(values)[:5]

        def _run() -> dict[str, Any]:
            if error := self._known_feature(feature_id):
                return {"error": error}
            if self.ctx.reader_fn is None:
                return {"error": "no reader available"}
            if not chosen:
                return {"error": "no values given"}
            real = {
                value.display_value
                for value in self.ctx.evidence.values.get(feature_id, {}).values()
                if value.state in ("observed", "multi")
            }
            unknown = [value for value in chosen if value not in real]
            if unknown:
                return {
                    "error": "values must be real display values of the feature",
                    "not_real": unknown[:3],
                }
            items = [{"value_id": f"v{i + 1}", "value": value} for i, value in enumerate(chosen)]
            try:
                batch: ReadBatch = self.ctx.reader_fn(
                    guide=reading_guide,
                    fields=list(fields),
                    examples=list(examples),
                    items=items,
                    note=None,
                )
            except Exception as exc:  # noqa: BLE001 - tool boundary, same as other tool errors
                return {"error": f"reader_failed:{type(exc).__name__}"}
            answered = {reading.value_id: reading for reading in batch.readings}
            report = []
            for item in items:
                reading = answered.get(item["value_id"])
                if reading is None:
                    report.append({"value": item["value"], "error": "not answered"})
                    continue
                reasons = verify_constituents(item["value"], reading.constituents, list(fields))
                report.append(
                    {
                        "value": item["value"],
                        "constituents": [
                            {"token": c.token, "values": dict(c.values)}
                            for c in reading.constituents
                        ],
                        "note": reading.note,
                        "verification": {"ok": True}
                        if not reasons
                        else {"ok": False, "reasons": reasons},
                    }
                )
            return {"feature_id": feature_id, "readings": report}

        return self._call(
            "try_reading",
            {
                "feature_id": feature_id,
                "values": chosen,
                "reading_guide": reading_guide,
                "fields": [f.model_dump() for f in fields],
                "examples": [e.model_dump() for e in examples],
            },
            _run,
        )

    def sql(self, query: str) -> dict[str, Any]:
        statement = query.strip().rstrip(";")

        def _run() -> dict[str, Any]:
            if not statement:
                return {"error": "empty_sql"}
            if not _SQL_OK.match(statement) or _SQL_WRITE.search(statement):
                return {
                    "error": "sql_not_readonly",
                    "detail": "only read-only SELECT/WITH/SHOW/DESCRIBE/EXPLAIN/PRAGMA are allowed",
                }
            connection = connect_four_tables(self.ctx.evidence.database, read_only=True)
            try:
                cursor = connection.execute(statement)
                columns = [col[0] for col in cursor.description or []]
                fetched = cursor.fetchmany(_MAX_SQL_ROWS + 1)
                rows = fetched[:_MAX_SQL_ROWS]
                return {
                    "columns": columns,
                    "n_rows": len(rows),
                    "truncated": len(fetched) > _MAX_SQL_ROWS,
                    "rows": [list(row) for row in rows],
                }
            finally:
                connection.close()

        return self._call("sql", {"query": statement}, _run)


def _handover_error(source: SourceShape) -> str | None:
    try:
        Source.model_validate(source.model_dump())
    except ValueError as exc:
        errors = getattr(exc, "errors", None)
        return "; ".join(e["msg"] for e in errors()) if errors else str(exc)
    return None


def attach_tools(agent, toolkit: EvidenceToolkit) -> None:
    """Attach bound methods directly; pydantic-ai copies context into sync tools."""
    for name in (
        "values",
        "numbers",
        "rows",
        "crosstab",
        "evaluate",
        "compare",
        "related",
        "material",
        "try_reading",
        "sql",
        "check_recipe",
    ):
        # Live P3 (2026-10-08): one retry let two malformed calls end a scout.
        agent.tool_plain(getattr(toolkit, name), retries=3)
