"""Deterministic membership, numeric coercion, and per-member formula eval."""

from __future__ import annotations

import json
import math
import re
import statistics
from typing import Any, Iterable, Sequence

from ifc_lca.base.models import FeatureData, FeatureValue
from ifc_lca.core.models.blueprint import ComponentSpecification, PartitionBranch, StrategyBlueprint
from ifc_lca.core.physics.ast_sandbox import FormulaError, SafeFormulaEvaluator

__all__ = [
    "BranchOverlapError",
    "assign_members_to_branches",
    "branch_matches_member",
    "evaluate_component_on_members",
    "member_variable_rows",
    "merge_values",
    "numeric_value",
]

_ABSENT = FeatureValue(state="absent", value=None, display_value="ABSENT")
_NUMERIC_TEXT_RE = re.compile(r"[+-]?\d+(?:\.\d+)?")


class BranchOverlapError(ValueError):
    """A member matched multiple PartitionBranch predicates.

    Branch overlap must never be resolved by "first match wins": the
    blueprint is rejected before any quantity is evaluated.
    """


def merge_values(
    data: FeatureData,
    overlay: dict[str, dict[str, FeatureValue]],
) -> dict[str, dict[str, FeatureValue]]:
    merged = {fid: dict(members) for fid, members in data.values.items()}
    for feature_id, members in overlay.items():
        slot = merged.setdefault(feature_id, {})
        slot.update(members)
    return merged


def _observed_payload(value: FeatureValue) -> dict[str, Any] | None:
    if value.state != "observed":
        return None
    payload = value.value
    return payload if isinstance(payload, dict) else None


def numeric_value(value: FeatureValue) -> float | None:
    """Numeric coercion of one feature value (factual parse, no semantics)."""
    payload = _observed_payload(value)
    if payload is None:
        return None
    numeric = payload.get("numeric")
    if isinstance(numeric, bool):
        return None
    if isinstance(numeric, (int, float)):
        return float(numeric)
    text = payload.get("text")
    if isinstance(text, str):
        candidate = text.strip().replace(",", ".")
        if _NUMERIC_TEXT_RE.fullmatch(candidate):
            return float(candidate)
    return None


# ``<alias>__present`` is 1.0 when the member carries the feature at all
# (numeric or not) and None otherwise: a count of hosts measured by
# presence evaluates per member like any other variable.
PRESENT_SUFFIX = "__present"


def member_variable_rows(
    data: FeatureData,
    alias_map: dict[str, str],
    overlay: dict[str, dict[str, FeatureValue]] | None = None,
    *,
    presence_aliases: Iterable[str] = (),
) -> dict[str, dict[str, float | None]]:
    merged = merge_values(data, overlay or {})
    presence = set(presence_aliases)
    rows: dict[str, dict[str, float | None]] = {}
    for member in data.members:
        row: dict[str, float | None] = {}
        for feature_id, alias in alias_map.items():
            value = merged.get(feature_id, {}).get(member, _ABSENT)
            row[alias] = numeric_value(value)
            if alias in presence:
                row[alias + PRESENT_SUFFIX] = 1.0 if value.state in ("observed", "multi") else None
        rows[member] = row
    return rows


def _match_tokens(value: FeatureValue) -> set[str]:
    tokens: set[str] = set()
    if value.display_value:
        tokens.add(value.display_value)
        tokens.add(value.display_value.strip())
    numeric = numeric_value(value)
    if numeric is not None:
        tokens.add(str(numeric))
        if numeric == int(numeric):
            tokens.add(str(int(numeric)))
    payload = value.value if isinstance(value.value, dict) else None
    if payload:
        text = payload.get("text")
        if isinstance(text, str) and text:
            tokens.add(text)
            tokens.add(text.strip())
        structured = payload.get("structured")
        if structured is not None:
            tokens.add(json.dumps(structured, ensure_ascii=False, sort_keys=True))
    return {t for t in tokens if t}


def branch_matches_member(
    branch: PartitionBranch,
    data: FeatureData,
    member: str,
    overlay: dict[str, dict[str, FeatureValue]] | None = None,
) -> bool:
    merged = merge_values(data, overlay or {})
    value = merged.get(branch.predicate_feature_id, {}).get(member, _ABSENT)
    tokens = _match_tokens(value)
    wanted = set(branch.match_values)
    return bool(tokens & wanted)


def assign_members_to_branches(
    blueprint: StrategyBlueprint,
    data: FeatureData,
    overlay: dict[str, dict[str, FeatureValue]] | None = None,
) -> dict[str, Any]:
    """Deterministic membership facts. No silent resolution of overlap."""
    members = list(data.members)
    assigned: dict[str, list[str]] = {b.branch_id: [] for b in blueprint.branches}
    unmatched: list[str] = []
    overlaps: dict[str, list[str]] = {}
    for member in members:
        hits = [
            branch.branch_id
            for branch in blueprint.branches
            if branch_matches_member(branch, data, member, overlay)
        ]
        if not hits:
            unmatched.append(member)
        elif len(hits) > 1:
            overlaps[member] = hits
        else:
            assigned[hits[0]].append(member)
    return {
        "assigned": assigned,
        "unmatched": unmatched,
        "overlaps": overlaps,
        "n_multi_match": len(overlaps),
        "n_members": len(members),
    }


def evaluate_component_on_members(
    component: ComponentSpecification,
    members: Sequence[str],
    rows: dict[str, dict[str, float | None]],
    evaluator: SafeFormulaEvaluator,
    *,
    branch_id: str | None,
) -> dict[str, Any]:
    try:
        compiled = evaluator.compile(component.qto_formula)
        needed = set(compiled.free_names)
    except FormulaError as exc:
        return {
            "component_name": component.component_name,
            "branch_id": branch_id,
            "error": f"formula rejected by sandbox: {exc}",
        }
    values: list[float] = []
    per_member: dict[str, float] = {}
    missing_counts: dict[str, int] = {}
    formula_errors = 0
    non_positive = 0
    first_error: str | None = None
    unresolved: dict[str, dict[str, Any]] = {}
    for member in members:
        row = rows.get(member, {})
        bound: dict[str, float | None] = {name: row.get(name) for name in needed}
        missing_here = [name for name in needed if bound[name] is None]
        if needed and all(bound[name] is None for name in needed):
            for name in needed:
                missing_counts[name] = missing_counts.get(name, 0) + 1
            unresolved[member] = {
                "reason": "missing_source",
                "variables": sorted(needed),
            }
            continue
        try:
            value = evaluator.evaluate(compiled, bound)
        except FormulaError as exc:
            message = str(exc)
            if missing_here:
                for name in missing_here:
                    missing_counts[name] = missing_counts.get(name, 0) + 1
                unresolved[member] = {
                    "reason": "missing_variable",
                    "variables": missing_here,
                }
            elif message.startswith("formula did not yield a number"):
                # every source present but none positive: the guarded
                # ladder fell through to None — same gap as a zero reading
                non_positive += 1
                unresolved[member] = {"reason": "non_positive_quantity", "value": None}
            else:
                formula_errors += 1
                first_error = first_error or message
                unresolved[member] = {"reason": "formula_error", "error": message[:200]}
            continue
        if not math.isfinite(value) or value <= 0:
            # Neither a stated value, a derivation nor the mesh measured a
            # body here: unresolved for human review, never billed as 0.
            unresolved[member] = {"reason": "non_positive_quantity", "value": value}
            non_positive += 1
            continue
        values.append(value)
        per_member[member] = value
    n_unresolved = len(members) - len(values)
    entry: dict[str, Any] = {
        "component_name": component.component_name,
        "branch_id": branch_id,
        "target_declared_unit": component.target_declared_unit,
        "billing_posture": component.billing_posture,
        "linked_to": component.linked_to,
        "upstream_rationale": component.upstream_rationale,
        "body": component.body,
        "qto_formula": component.qto_formula,
        "n_members": len(members),
        "n_evaluated": len(values),
        "n_unresolved_members": n_unresolved,
        "n_skipped_missing_variable": max(0, n_unresolved - formula_errors - non_positive),
        "n_non_positive": non_positive,
        "missing_variable_counts": dict(sorted(missing_counts.items())),
        "n_formula_errors": formula_errors,
        "unresolved_example_members": sorted(unresolved)[:5],
        "per_member": per_member,
    }
    if first_error:
        entry["first_formula_error"] = first_error
    if values:
        raw_total = math.fsum(values)
        entry.update(
            {
                "total": round(raw_total, 6),
                "raw_total": raw_total,
                "mean": round(statistics.fmean(values), 6),
                "min": round(min(values), 6),
                "max": round(max(values), 6),
                "n_negative": sum(1 for v in values if v < 0),
            }
        )
    return entry


# Private aliases used by the pre-modularization call sites.
_merge_values = merge_values
_member_variable_rows = member_variable_rows
_evaluate_component_on_members = evaluate_component_on_members
