"""ClassEvidence builder and the deterministic class overview (spec §4)."""

from __future__ import annotations
import json
import statistics
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from ifc_lca.base.extraction import build_feature_data, build_feature_data_for_members
from ifc_lca.base.geometry_store import load_geometry
from ifc_lca.base.models import FeatureData, FeatureValue
from ifc_lca.core.physics.quantities import merge_values, numeric_value
from ifc_lca.engine.measures import feature_measure_kinds

STRUCT_PARENTS = "struct:parent_classes"
STRUCT_CHILDREN = "struct:child_classes"
STRUCT_HAS_REPRESENTATION = "struct:has_representation"
GEOM_MESH_STATUS = "geom:mesh_status"
_SOURCE_KIND_PREFIXES: tuple[tuple[str, str], ...] = (
    ("type_pset:", "type_pset"),
    ("type_qto:", "type_qto"),
    ("pset:", "pset"),
    ("qto:", "qto"),
    ("attr:", "attr"),
    ("type:", "type"),
    ("material:", "material"),
    ("geom:", "geom"),
    ("struct:", "struct"),
)
_ABSENT = FeatureValue(state="absent", value=None, display_value="ABSENT")


def _observed(value: FeatureValue) -> bool:
    return value.state in ("observed", "multi")


def _pseudo_value(display: str) -> FeatureValue:
    return FeatureValue(
        state="observed",
        value={"kind": "text", "text": display, "numeric": None, "bool": None},
        display_value=display,
    )


@dataclass
class ClassEvidence:
    """One class's feature matrix + geometry overlay + structure pseudo-features."""

    building: str
    ifc_class: str
    database: Path
    data: FeatureData
    values: dict[str, dict[str, FeatureValue]]
    feature_ids: tuple[str, ...]
    geometry_status: str
    geometry_provenance: dict[str, Any]
    project_units: dict[str, dict[str, Any]]
    measure_kinds: dict[str, set[str]] = field(default_factory=dict)
    # Members left out of this evidence because another stage bills them (I6).
    exempt_member_count: int = 0

    @property
    def members(self) -> tuple[str, ...]:
        return self.data.members

    def value(self, feature_id: str, member: str) -> FeatureValue:
        return self.values.get(feature_id, {}).get(member, _ABSENT)

    def source_kind(self, feature_id: str) -> str:
        for prefix, kind in _SOURCE_KIND_PREFIXES:
            if feature_id.startswith(prefix):
                return kind
        return "attr"

    def length_unit_label(self) -> str | None:
        entry = self.project_units.get("LENGTHUNIT") or {}
        name = entry.get("name")
        prefix = entry.get("prefix")
        if name is None:
            return None
        return f"{prefix or ''}{name}".upper()


def _representation_members(database: Path, members: tuple[str, ...]) -> set[str]:
    """Members with a Representation relationship row (schema fact only)."""
    from ifc_lca.base.duckdb_engine import connect_four_tables

    with_representation: set[str] = set()
    connection = connect_four_tables(database, read_only=True)
    try:
        rows = connection.execute(
            """
            SELECT DISTINCT e.entity_token
            FROM elements e
            JOIN relationships r
              ON r.source_step_id = e.step_id
             AND r.attribute_name = 'Representation'
            WHERE e.entity_token IN (SELECT unnest(?::VARCHAR[]))
            """,
            [list(members)],
        ).fetchall()
        with_representation = {str(row[0]) for row in rows}
    finally:
        connection.close()
    return with_representation


def class_member_tokens(database: Path, ifc_class: str) -> tuple[str, ...]:
    from ifc_lca.base.duckdb_engine import connect_four_tables, list_class_members

    connection = connect_four_tables(database, read_only=True)
    try:
        return list_class_members(connection, ifc_class)
    finally:
        connection.close()


def build_class_evidence(
    database: Path, ifc_class: str, building: str, members: tuple[str, ...] | None = None
) -> ClassEvidence:
    """``members`` limits the evidence to those tokens of the class (I6: the rest are exempt)."""
    exempt_count = 0
    if members is None:
        data = build_feature_data(database, ifc_class)
    else:
        class_members = class_member_tokens(database, ifc_class)
        if not set(members) <= set(class_members):
            raise ValueError("members must all belong to " + ifc_class)
        exempt_count = len(class_members) - len(set(members))
        data = build_feature_data_for_members(database, members, ifc_class)
    geometry = load_geometry(database, ifc_class)
    merged = merge_values(data, geometry.overlay)
    if members is not None:  # the overlay covers the whole class; exempt members never enter
        kept = set(data.members)
        merged = {f: {m: v for m, v in by.items() if m in kept} for f, by in merged.items()}
        merged = {fid: by for fid, by in merged.items() if by}
    for member in data.members:
        parents = data.parent_classes_by_member.get(member) or ()
        if parents:
            merged.setdefault(STRUCT_PARENTS, {})[member] = _pseudo_value("|".join(sorted(parents)))
        children = data.child_classes_by_member.get(member) or ()
        if children:
            merged.setdefault(STRUCT_CHILDREN, {})[member] = _pseudo_value(
                "|".join(sorted(children))
            )
    has_representation = _representation_members(database, data.members)
    volumes = merged.get("geom:volume_m3", {})
    for member in data.members:
        merged.setdefault(STRUCT_HAS_REPRESENTATION, {})[member] = _pseudo_value(
            "yes" if member in has_representation else "no"
        )
        merged.setdefault(GEOM_MESH_STATUS, {})[member] = _pseudo_value(
            "mesh" if numeric_value(volumes.get(member, _ABSENT)) is not None else "no_mesh"
        )
    feature_ids = tuple(sorted(merged))
    return ClassEvidence(
        building=building,
        ifc_class=ifc_class,
        database=database,
        data=data,
        values=merged,
        feature_ids=feature_ids,
        geometry_status=str(geometry.provenance.get("class_status", "unknown")),
        geometry_provenance=geometry.provenance,
        project_units=data.project_units,
        measure_kinds=feature_measure_kinds(data),
        exempt_member_count=exempt_count,
    )


# Class overview: facts only, deterministic, bounded (spec §4.2)
def _percentile(sorted_values: list[float], fraction: float) -> float:
    if not sorted_values:
        return 0.0
    if len(sorted_values) == 1:
        return sorted_values[0]
    position = fraction * (len(sorted_values) - 1)
    lower = int(position)
    upper = min(lower + 1, len(sorted_values) - 1)
    weight = position - lower
    return sorted_values[lower] * (1 - weight) + sorted_values[upper] * weight


def _numeric_stats(
    values: dict[str, FeatureValue], members: tuple[str, ...]
) -> dict[str, Any] | None:
    numbers = [
        number
        for member in members
        for number in [numeric_value(values.get(member, _ABSENT))]
        if number is not None
    ]
    if not numbers:
        return None
    ordered = sorted(numbers)
    return {
        "n": len(numbers),
        "n_zero": sum((1 for value in numbers if value == 0)),
        "n_negative": sum((1 for value in numbers if value < 0)),
        "min": ordered[0],
        "p10": _percentile(ordered, 0.1),
        "median": _percentile(ordered, 0.5),
        "p90": _percentile(ordered, 0.9),
        "max": ordered[-1],
        "sum": sum(ordered),
    }


def _feature_rows(ev: ClassEvidence, *, top_k: int, clip: int) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for feature_id in ev.feature_ids:
        values = ev.values.get(feature_id, {})
        counts: Counter[str] = Counter()
        present = 0
        for member in ev.members:
            value = values.get(member, _ABSENT)
            if _observed(value):
                present += 1
                counts[value.display_value] += 1
        row: dict[str, Any] = {
            "feature_id": feature_id,
            "source_kind": ev.source_kind(feature_id),
            "present": present,
            "distinct": len(counts),
        }
        top_values = []
        for display, count in counts.most_common(top_k):
            clipped = len(display) > clip
            top_values.append(
                {"value": display[:clip], "n": count, **({"clipped": True} if clipped else {})}
            )
        row["top_values"] = top_values
        numeric = _numeric_stats(values, ev.members)
        if numeric is not None:
            row["numeric"] = numeric
        kinds = ev.measure_kinds.get(feature_id)
        if kinds:
            row["declared_value_types"] = sorted(kinds)
        rows.append(row)
    return rows


def _structure_summary(ev: ClassEvidence) -> dict[str, Any]:

    def _combo_counts(feature_id: str) -> dict[str, int]:
        counts: Counter[str] = Counter()
        values = ev.values.get(feature_id, {})
        for member in ev.members:
            value = values.get(member, _ABSENT)
            if _observed(value):
                counts[value.display_value] += 1
        return dict(sorted(counts.items()))

    return {
        "parent_class_combinations": _combo_counts(STRUCT_PARENTS),
        "child_class_combinations": _combo_counts(STRUCT_CHILDREN),
        "has_representation": _combo_counts(STRUCT_HAS_REPRESENTATION),
        "mesh_status": _combo_counts(GEOM_MESH_STATUS),
    }


def build_overview(ev: ClassEvidence) -> dict[str, Any]:

    def _assemble(top_k: int, clip: int) -> dict[str, Any]:
        return {
            "ifc_class": ev.ifc_class,
            "building": ev.building,
            "n_members": len(ev.members),
            "geometry_class_status": ev.geometry_status,
            "project_units": {
                unit_type: {"name": entry.get("name"), "prefix": entry.get("prefix")}
                for unit_type, entry in sorted(ev.project_units.items())
            },
            "structure": _structure_summary(ev),
            "features": _feature_rows(ev, top_k=top_k, clip=clip),
        }

    overview = _assemble(top_k=8, clip=300)
    if len(json.dumps(overview, ensure_ascii=False)) > 120000:
        overview = _assemble(top_k=5, clip=150)
    return overview
