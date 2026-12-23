"""LCA element-scope policy for the trial4 DuckDB substrate.

Deterministically removes IFC classes that are NOT material-bearing before the
partition agent ever sees them. This is a scope definition, not a heuristic:
the IFC schema itself defines these classes as non-material (subtractions from
a host, abstract containers, or virtual placeholders), so the exclusion is
building-independent and stable.

Why a deterministic filter (not a model judgment):
    The partition agent's `subject_kind` enum has no value for "carries no
    material", so any non-material element forced into the partition is
    mis-labelled `material_component` and flows into the EPD path as phantom
    mass. This is how thousands of IfcOpeningElement voids became phantom
    concrete. The model already reasons about these correctly (its
    rationale says "these are voids"), but the schema gives it no way to act
    on that reasoning. Filtering up front removes the non-judgment work from
    the agent's plate and lets it spend its effort on actual material
    classification.

What is excluded (canonical, per IFC spec):
    IfcOpeningElement / IfcOpeningStandardCase / IfcVoidingFeature
        "void_or_opening_subtraction" — represent holes carved out of a host.
        The host's NET volume already excludes the opening, so counting the
        opening again double-counts the void as phantom material.
    IfcVirtualElement
        "virtual_non_physical_placeholder" — helper geometry, no physical reality.

Attribute-level exclusion (class + PredefinedType):
    IfcElementAssembly with PredefinedType=REINFORCEMENT_UNIT
        "rebar_cage_reinforcement_unit" — Tekla models each cast unit's rebar
        cage as an IfcElementAssembly whose children are IfcReinforcingBar.
        Only the cage wrapper is excluded: it carries no material of its own.
        Its child IfcReinforcingBar elements stay in the database and are
        billed by the rebar scout, so billing the cage as well double-counts
        the rebar. In one model this single convention produced 16,906 t CO2e
        of phantom steel (86% of the AI total).

Scope is intentionally minimal and conservative: only classes whose non-material
status is a permanent, format-defined truth are excluded. Everything else
(including IfcSpace, IfcBuildingElementProxy, etc.) is left for the agent.
"""
from __future__ import annotations

from collections import Counter
from typing import Any

import duckdb

# Exact IFC classes excluded from LCA material accounting. Per IFC spec these
# represent absence of material (subtraction features) or non-physical helpers.
NON_MATERIAL_IFC_CLASSES: dict[str, str] = {
    "IfcOpeningElement": "void_or_opening_subtraction",
    "IfcOpeningStandardCase": "void_or_opening_subtraction",
    "IfcVoidingFeature": "void_or_opening_subtraction",
    "IfcVirtualElement": "virtual_non_physical_placeholder",
}

# Abstract supertype whose entire subtype tree is non-material. Catches any
# future/exotic opening-like class that happens to inherit from it.
NON_MATERIAL_IFC_SUPERTYPES: dict[str, str] = {
    "IfcFeatureElementSubtraction": "void_or_feature_subtraction",
}

# Attribute-level exclusions: (ifc_class, PredefinedType value, reason).
# These are elements whose CLASS is material-bearing in general, but whose
# PredefinedType marks them as a wrapper of other elements rather than an
# independently billable object. The excluded element is the cage wrapper; its
# child IfcReinforcingBar elements stay and are billed by the rebar scout, so
# billing the cage as well would double-count the rebar (see module docstring).
PREDEFINED_TYPE_EXCLUSIONS: tuple[tuple[str, str, str], ...] = (
    ("IfcElementAssembly", "REINFORCEMENT_UNIT", "rebar_cage_reinforcement_unit"),
)

# Lookup: "Class.PredefinedType" -> reason, for provenance accounting.
_PREDEFINED_TYPE_REASON: dict[str, str] = {
    f"{cls}.{pdt}": reason for cls, pdt, reason in PREDEFINED_TYPE_EXCLUSIONS
}


def excluded_reason_for_class(ifc_class: str) -> str | None:
    """Return the exclusion reason for a class, or None if it is in-scope.

    Note: this only checks the exact class name. Supertype-based exclusion
    requires the live ifcopenshell object (is_a) and is applied separately at
    SQLite-export time; DuckDB-side filtering works on stored class names only.
    """
    return NON_MATERIAL_IFC_CLASSES.get(ifc_class)


def apply_lca_scope_filter(
    connection: duckdb.DuckDBPyConnection,
) -> dict[str, Any]:
    """Drop non-material elements and their attributes/relationships from the DB.

    Removes two categories:

    1. Class-based: elements whose ifc_class is in NON_MATERIAL_IFC_CLASSES.
    2. Attribute-based: elements matching a (class, PredefinedType) pair in
       PREDEFINED_TYPE_EXCLUSIONS (e.g. IfcElementAssembly REINFORCEMENT_UNIT
       rebar cage wrappers — their child bars stay and are billed).

    For both, cascades to:
      - attributes rows owned by excluded elements (step_id FK)
      - relationship rows whose source OR target references those elements

    Records provenance in the metadata table so the filter is auditable:
      - ``lca_scope_excluded_counts``             : "{class: count}" (class-based)
      - ``lca_scope_excluded_predefined_types``   : "{Class.Type: count}" (attr-based)
      - ``lca_scope_excluded_reasons``            : "{reason: count}" (merged)

    Returns a dict with the same counts for the caller's log/return value.
    Does NOT raise if nothing matches (idempotent on an already-filtered DB).
    """
    class_counts = _apply_class_filter(connection)
    pdt_counts = _apply_predefined_type_filter(connection)

    # Merge per-reason counts across both categories.
    reason_counts = Counter()
    for cls, count in class_counts.items():
        reason = NON_MATERIAL_IFC_CLASSES.get(cls)
        if reason:
            reason_counts[reason] += count
    for key, count in pdt_counts.items():
        reason = _PREDEFINED_TYPE_REASON.get(key)
        if reason:
            reason_counts[reason] += count

    _record_scope_metadata(connection, class_counts, pdt_counts, reason_counts)

    return {
        "excluded_elements": int(sum(class_counts.values()) + sum(pdt_counts.values())),
        "excluded_by_class": dict(class_counts),
        "excluded_by_predefined_type": dict(pdt_counts),
        "excluded_by_reason": dict(reason_counts),
    }


def _apply_class_filter(connection: duckdb.DuckDBPyConnection) -> Counter:
    """Remove NON_MATERIAL_IFC_CLASSES elements. Returns per-class counts."""
    excluded_classes = list(NON_MATERIAL_IFC_CLASSES)
    class_list_sql = ", ".join(f"'{c}'" for c in excluded_classes)

    # Per-class count (for provenance) computed from the still-present rows.
    class_counts = Counter(
        row[0]
        for row in connection.execute(
            f"SELECT ifc_class FROM elements WHERE ifc_class IN ({class_list_sql})"
        ).fetchall()
    )
    if not class_counts:
        return class_counts

    # Cascade delete: attributes owned by excluded elements.
    connection.execute(
        "DELETE FROM attributes WHERE step_id IN ("
        "SELECT step_id FROM elements WHERE ifc_class IN ("
        f"{class_list_sql})"
        ")"
    )
    # Cascade delete: relationships referencing excluded elements at either end.
    connection.execute(
        "DELETE FROM relationships WHERE source_step_id IN ("
        "SELECT step_id FROM elements WHERE ifc_class IN ("
        f"{class_list_sql})"
        ") OR target_step_id IN ("
        "SELECT step_id FROM elements WHERE ifc_class IN ("
        f"{class_list_sql})"
        ")"
    )
    # Finally drop the elements themselves.
    connection.execute(
        f"DELETE FROM elements WHERE ifc_class IN ({class_list_sql})"
    )
    return class_counts


def _apply_predefined_type_filter(connection: duckdb.DuckDBPyConnection) -> dict[str, int]:
    """Remove elements matching PREDEFINED_TYPE_EXCLUSIONS. Returns per-key counts.

    Each rule is (ifc_class, predefined_type, reason). An element matches when
    it has the class AND an attribute row ``attribute_name='PredefinedType'``
    with ``value_text == predefined_type``.
    """
    pdt_counts: dict[str, int] = {}
    for ifc_class, pdt_value, _reason in PREDEFINED_TYPE_EXCLUSIONS:
        key = f"{ifc_class}.{pdt_value}"
        # Find matching step_ids. DISTINCT because an element may (rarely) have
        # duplicate PredefinedType attribute rows; we count the element once.
        match_sql = (
            "SELECT DISTINCT e.step_id FROM elements e "
            "JOIN attributes a ON a.step_id = e.step_id "
            "AND a.attribute_name = 'PredefinedType' "
            "AND a.value_text = ? "
            "WHERE e.ifc_class = ?"
        )
        step_ids = [row[0] for row in connection.execute(match_sql, [pdt_value, ifc_class]).fetchall()]
        if not step_ids:
            continue
        pdt_counts[key] = len(step_ids)

        # Build an IN-list of step_ids for the cascade deletes.
        id_list_sql = ", ".join(str(int(s)) for s in step_ids)
        connection.execute(f"DELETE FROM attributes WHERE step_id IN ({id_list_sql})")
        connection.execute(
            f"DELETE FROM relationships WHERE source_step_id IN ({id_list_sql}) "
            f"OR target_step_id IN ({id_list_sql})"
        )
        connection.execute(f"DELETE FROM elements WHERE step_id IN ({id_list_sql})")
    return pdt_counts


def _record_scope_metadata(
    connection: duckdb.DuckDBPyConnection,
    class_counts: Counter,
    pdt_counts: dict[str, int],
    reason_counts: Counter,
) -> None:
    """Write the scope-filter provenance into the metadata table.

    Stored as deterministic JSON strings so a reader can json.loads them back.
    """
    import json

    connection.execute(
        "DELETE FROM metadata WHERE key IN (?, ?, ?)",
        [
            "lca_scope_excluded_counts",
            "lca_scope_excluded_predefined_types",
            "lca_scope_excluded_reasons",
        ],
    )
    connection.execute(
        "INSERT INTO metadata VALUES (?, ?), (?, ?), (?, ?)",
        [
            "lca_scope_excluded_counts",
            json.dumps(dict(class_counts), sort_keys=True),
            "lca_scope_excluded_predefined_types",
            json.dumps(dict(pdt_counts), sort_keys=True),
            "lca_scope_excluded_reasons",
            json.dumps(dict(reason_counts), sort_keys=True),
        ],
    )
