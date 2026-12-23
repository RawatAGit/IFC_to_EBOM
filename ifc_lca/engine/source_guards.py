"""Hand-over guards for a stated source or a derived input (M04; plan 01 I1-I3).

Guard-generality note (all four answers, one line each):
1. Names no material, class, vendor or project; it reads IFC measure types and units.
2. Follows from the IFC schema (each value is typed) and our own si_scale contract.
3. Fires on any typed model; untyped values are never judged.
4. Rejects back to the scout with the remedy, or only notices; it decides no meaning.
"""

from __future__ import annotations
import math
from typing import Any
from ifc_lca.base.duckdb_engine import schema_kind_hint
from ifc_lca.engine.measures import _dimension_disagreement, scale_problem

# The unit notice is non-fatal (executor.NON_FATAL_ERRORS): exports are known to lie.
PROJECT_UNIT_NOTICE = "si_scale_differs_from_project_unit:"
_UNIT_DIMENSIONS = ("length", "area", "volume", "mass")


def project_unit_notice(ev: Any, feature_id: str, dimension: str, si_scale: float) -> str | None:
    """A typed value is in the project unit (IFC); a different si_scale deserves a second look."""
    if dimension not in _UNIT_DIMENSIONS:
        return None
    for kind in sorted(ev.measure_kinds.get(feature_id, ())):
        hint = schema_kind_hint(kind)
        if not hint or hint.lower() != dimension:
            continue
        unit = ev.project_units.get(f"{hint}UNIT") or {}
        expected = unit.get("scale_to_canonical")
        if expected and not math.isclose(si_scale, expected, rel_tol=1e-9):
            return (
                f"{PROJECT_UNIT_NOTICE}{feature_id}: its values are typed {kind}, which the "
                f"IFC states in the project {dimension} unit ({unit.get('prefix') or ''}"
                f"{unit.get('name')}, factor {expected:g} to SI), but si_scale is "
                f"{si_scale:g}; keep it only if the column is known to use another unit"
            )
    return None


def typed_source_errors(ev: Any, feature_id: str, dimension: str, si_scale: float) -> list[str]:
    """Measure-type contradiction, si_scale band, then the project-unit notice."""
    errors: list[str] = []
    kinds = ev.measure_kinds.get(feature_id, set())
    if reason := _dimension_disagreement(dimension, kinds):
        errors.append(
            f"measure_type_contradicts_dimension:{feature_id}: {reason}; bind a feature "
            f"that measures {dimension}, derive it from ones that do, or drop this rung"
        )
    # A missing or non-positive si_scale is reported once by the source contract.
    if not (math.isfinite(si_scale) and si_scale > 0):
        return errors
    if problem := scale_problem(feature_id, si_scale):
        errors.append(f"si_scale_out_of_band:{feature_id}: {problem}")
    elif notice := project_unit_notice(ev, feature_id, dimension, si_scale):
        errors.append(notice)
    return errors
