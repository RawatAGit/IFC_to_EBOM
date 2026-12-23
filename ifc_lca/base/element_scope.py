"""IFC element inclusion policy for LCA extraction.

The pipeline should scan broadly across physical ``IfcElement`` instances, then
exclude only IFC objects that represent voids or non-physical placeholders.
Higher-level material and element classification happens later.
"""

from __future__ import annotations

from collections import Counter
from typing import Any, Iterable


NON_LCA_EXCLUDED_IFC_CLASSES: dict[str, str] = {
    "IfcOpeningElement": "void_or_opening_subtraction",
    "IfcOpeningStandardCase": "void_or_opening_subtraction",
    "IfcVoidingFeature": "void_or_opening_subtraction",
    "IfcVirtualElement": "virtual_non_physical_placeholder",
}

NON_LCA_EXCLUDED_IFC_SUPERTYPES: dict[str, str] = {
    "IfcFeatureElementSubtraction": "void_or_feature_subtraction",
}


def ifc_class_name(element: Any) -> str:
    try:
        return str(element.is_a())
    except Exception:
        return type(element).__name__


def _is_a(element: Any, ifc_class: str) -> bool:
    try:
        return bool(element.is_a(ifc_class))
    except Exception:
        return ifc_class_name(element) == ifc_class


def lca_exclusion_reason(element: Any) -> str | None:
    """Return a reason when an IFC element must not become an LCA item."""
    class_name = ifc_class_name(element)
    exact_reason = NON_LCA_EXCLUDED_IFC_CLASSES.get(class_name)
    if exact_reason:
        return exact_reason

    for ifc_supertype, reason in NON_LCA_EXCLUDED_IFC_SUPERTYPES.items():
        if _is_a(element, ifc_supertype):
            return reason
    return None


def is_lca_physical_ifc_element(element: Any) -> bool:
    return _is_a(element, "IfcElement") and lca_exclusion_reason(element) is None


def iter_lca_physical_ifc_elements(model: Any) -> Iterable[Any]:
    """Yield all physical IFC elements for LCA, excluding void/non-physical items."""
    try:
        elements = model.by_type("IfcElement")
    except Exception:
        elements = []

    for element in elements:
        if is_lca_physical_ifc_element(element):
            yield element


def summarize_ifc_element_scope(model: Any) -> dict[str, Any]:
    """Count included/excluded ``IfcElement`` classes for traceability."""
    included_counts: Counter[str] = Counter()
    excluded_counts: Counter[str] = Counter()
    excluded_reasons: Counter[str] = Counter()

    try:
        elements = model.by_type("IfcElement")
    except Exception:
        elements = []

    for element in elements:
        class_name = ifc_class_name(element)
        reason = lca_exclusion_reason(element)
        if reason:
            excluded_counts[class_name] += 1
            excluded_reasons[reason] += 1
        else:
            included_counts[class_name] += 1

    included_total = sum(included_counts.values())
    excluded_total = sum(excluded_counts.values())
    return {
        "included_total": included_total,
        "excluded_total": excluded_total,
        "total_ifc_elements": included_total + excluded_total,
        "included_counts": dict(sorted(included_counts.items())),
        "excluded_counts": dict(sorted(excluded_counts.items())),
        "excluded_reasons": dict(sorted(excluded_reasons.items())),
    }
