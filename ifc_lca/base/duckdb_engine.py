"""Four-table DuckDB connection, identity check, and fast SQL dossiers.

The database is the Trial-4 relational projection of an IFC STEP file:

- ``elements``: entity tokens, step_id, IFC class, GlobalId, Name
- ``attributes``: direct attributes (Tag, Description, ObjectType, …)
- ``relationships``: IFC relationship-graph edges
- ``metadata``: schema version, MVD, CAD authoring tool, source name

No LLM, no language dictionaries, no CAD-vendor branches. Quantity walks
are unfiltered: every numeric NominalValue is surfaced; classification
of those numbers is left to a later agent.
"""

from __future__ import annotations

import os

from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

import duckdb

EXPECTED_TABLES = {"elements", "attributes", "relationships", "metadata"}

QUANTITY_WALK_BATCH_SQL = """
WITH rels AS (
    SELECT r.target_step_id AS element_step_id,
           rr.target_step_id AS pset_step_id
    FROM relationships r
    JOIN relationships rr
      ON rr.source_step_id = r.source_step_id
     AND rr.attribute_name = 'RelatingPropertyDefinition'
    WHERE r.source_ifc_class = 'IfcRelDefinesByProperties'
      AND r.attribute_name = 'RelatedObjects'
      AND r.target_step_id IN (SELECT unnest(?::BIGINT[]))
),
props AS (
    SELECT rels.element_step_id,
           rels.pset_step_id,
           h.target_step_id AS prop_step_id
    FROM rels
    JOIN relationships h
      ON h.source_step_id = rels.pset_step_id
     AND h.attribute_name = 'HasProperties'
)
SELECT props.element_step_id,
       pn.value_text  AS pset_name,
       nm.value_text  AS prop_name,
       a.value_kind   AS value_kind,
       a.numeric_value AS numeric_value,
       a.value_text   AS value_text
FROM props
JOIN attributes nm ON nm.step_id = props.prop_step_id AND nm.attribute_name = 'Name'
JOIN attributes a  ON a.step_id  = props.prop_step_id AND a.attribute_name = 'NominalValue'
LEFT JOIN attributes pn ON pn.step_id = props.pset_step_id AND pn.attribute_name = 'Name'
"""

IFC_MEASURE_KIND_HINT: dict[str, str] = {
    "IfcMassMeasure": "MASS",
    "IfcVolumeMeasure": "VOLUME",
    "IfcAreaMeasure": "AREA",
    "IfcLengthMeasure": "LENGTH",
    "IfcPositiveLengthMeasure": "LENGTH",
    "IfcCountMeasure": "COUNT",
}

# IFC schema-infrastructure entity tokens used only by the unit-assignment
# machinery (ISO 16739 schema facts, not building-element classes — no
# element-class policy may ever branch on an inline literal).
_IFC_SI_UNIT = "IfcSIUnit"
_IFC_CONVERSION_BASED_UNIT = "IfcConversionBasedUnit"

# IFC SI units are schema facts.  These maps describe dimensional transport
# only; they do not classify a construction product or inspect its name.
_SI_PREFIX_SCALE: Mapping[str | None, float] = {
    None: 1.0,
    "EXA": 1e18,
    "PETA": 1e15,
    "TERA": 1e12,
    "GIGA": 1e9,
    "MEGA": 1e6,
    "KILO": 1e3,
    "HECTO": 1e2,
    "DECA": 1e1,
    "DECI": 1e-1,
    "CENTI": 1e-2,
    "MILLI": 1e-3,
    "MICRO": 1e-6,
    "NANO": 1e-9,
    "PICO": 1e-12,
    "FEMTO": 1e-15,
    "ATTO": 1e-18,
}
_UNIT_EXPONENT: Mapping[str, int] = {
    "LENGTHUNIT": 1,
    "AREAUNIT": 2,
    "VOLUMEUNIT": 3,
}
_UNIT_BASE_SCALE: Mapping[str, float] = {
    # IFC represents kilogram as GRAM with the KILO prefix.  Trial 6's
    # canonical mass unit is kg, hence GRAM itself carries this base scale.
    "GRAM": 1e-3,
    "METRE": 1.0,
    "SQUARE_METRE": 1.0,
    "CUBIC_METRE": 1.0,
}

DIRECT_ATTRIBUTE_SQL = """
SELECT
    e.entity_token,
    e.step_id,
    e.ifc_class,
    e.global_id,
    e.name,
    a.attribute_name,
    a.value_kind,
    a.value_text,
    a.numeric_value,
    a.bool_value
FROM elements e
LEFT JOIN attributes a
  ON a.step_id = e.step_id
 AND a.attribute_ordinal IS NULL
WHERE e.entity_token IN (SELECT unnest(?::VARCHAR[]))
ORDER BY e.step_id, a.attribute_name
"""


def connect_four_tables(
    database_path: Path | str,
    *,
    read_only: bool = True,
) -> duckdb.DuckDBPyConnection:
    """Open a four-table DuckDB. Caller owns close()."""
    path = Path(database_path).resolve()
    return duckdb.connect(str(path), read_only=read_only, config=duckdb_config())


def duckdb_config() -> dict[str, str]:
    """Per-connection memory/thread bounds: a run opens many databases at
    once, and DuckDB's default (80% of RAM each) overcommits the machine."""
    return {
        "memory_limit": os.environ.get("TRIAL6_DUCKDB_MEMORY_LIMIT", "4GB"),
        "threads": os.environ.get("TRIAL6_DUCKDB_THREADS", "4"),
    }


def database_identity(
    connection: duckdb.DuckDBPyConnection,
) -> tuple[str, str]:
    """Return ``(source_ifc_name, schema)`` after checking the four-table contract."""
    tables = {str(row[0]) for row in connection.execute("SHOW TABLES").fetchall()}
    if tables != EXPECTED_TABLES:
        raise ValueError(
            "Expected the four-table DuckDB "
            f"(elements/attributes/relationships/metadata); found {sorted(tables)}"
        )
    metadata = {
        str(key): str(value)
        for key, value in connection.execute("SELECT key, value FROM metadata").fetchall()
    }
    source_ifc_name = metadata.get("source_ifc_name")
    schema = metadata.get("schema")
    if not source_ifc_name or not schema:
        raise ValueError("metadata must contain source_ifc_name and schema")
    return source_ifc_name, schema


def project_units(connection: duckdb.DuckDBPyConnection) -> dict[str, dict[str, Any]]:
    """Return IFC project-unit evidence and transport factors.

    The four-table projection retains ``IfcSIUnit`` entities, so quantity
    conversion can be based on the model's ``IfcUnitAssignment`` rather than
    a numerical-value threshold.  Unknown and conversion-based units remain
    explicit with ``scale_to_canonical=None``; callers must not infer a scale
    from a value magnitude.
    """
    rows = connection.execute(
        """
        WITH project_assignments AS (
            SELECT DISTINCT target_step_id AS assignment_step_id
            FROM relationships
            WHERE source_ifc_class = 'IfcProject'
              AND attribute_name = 'UnitsInContext'
              AND target_ifc_class = 'IfcUnitAssignment'
        ), assigned_units AS (
            SELECT DISTINCT r.target_step_id AS unit_step_id
            FROM relationships r
            JOIN project_assignments p
              ON p.assignment_step_id = r.source_step_id
            WHERE r.source_ifc_class = 'IfcUnitAssignment'
              AND r.attribute_name = 'Units'
        )
        SELECT e.step_id, e.ifc_class, a.attribute_name, a.value_text,
               a.numeric_value
        FROM assigned_units u
        JOIN elements e ON e.step_id = u.unit_step_id
        LEFT JOIN attributes a ON a.step_id = e.step_id
        WHERE e.ifc_class IN ('IfcSIUnit', 'IfcConversionBasedUnit')
          AND a.attribute_name IN ('UnitType', 'Name', 'Prefix')
        ORDER BY e.step_id, a.attribute_name
        """
    ).fetchall()
    by_step: dict[int, dict[str, Any]] = {}
    for step_id, ifc_class, attribute_name, value_text, _numeric_value in rows:
        entry = by_step.setdefault(
            int(step_id),
            {"step_id": int(step_id), "ifc_class": str(ifc_class)},
        )
        entry[str(attribute_name)] = (
            str(value_text).strip().upper() if value_text is not None else None
        )

    conversion_rows = (
        connection.execute(
            """
        SELECT cb.step_id,
               value_attr.numeric_value,
               value_attr.value_text,
               base_name.value_text,
               base_prefix.value_text
        FROM elements cb
        JOIN relationships cf
          ON cf.source_step_id = cb.step_id
         AND cf.attribute_name = 'ConversionFactor'
         AND cf.target_ifc_class = 'IfcMeasureWithUnit'
        JOIN attributes value_attr
          ON value_attr.step_id = cf.target_step_id
         AND value_attr.attribute_name = 'ValueComponent'
        JOIN relationships component
          ON component.source_step_id = cf.target_step_id
         AND component.attribute_name = 'UnitComponent'
        LEFT JOIN attributes base_name
          ON base_name.step_id = component.target_step_id
         AND base_name.attribute_name = 'Name'
        LEFT JOIN attributes base_prefix
          ON base_prefix.step_id = component.target_step_id
         AND base_prefix.attribute_name = 'Prefix'
        WHERE cb.step_id IN (SELECT unnest(?::BIGINT[]))
        """,
            [
                [
                    step_id
                    for step_id, entry in by_step.items()
                    if entry["ifc_class"] == _IFC_CONVERSION_BASED_UNIT
                ]
            ],
        ).fetchall()
        if by_step
        else []
    )
    conversion_by_step = {
        int(step_id): {
            "factor_numeric": numeric_value,
            "factor_text": value_text,
            "base_name": str(base_name).strip().upper() if base_name else None,
            "base_prefix": str(base_prefix).strip().upper() if base_prefix else None,
        }
        for step_id, numeric_value, value_text, base_name, base_prefix in conversion_rows
    }

    out: dict[str, dict[str, Any]] = {}
    for entry in by_step.values():
        unit_type = entry.get("UnitType")
        if not unit_type or unit_type in out:
            continue
        name = entry.get("Name")
        prefix = entry.get("Prefix")
        scale: float | None = None
        if entry["ifc_class"] == _IFC_SI_UNIT and name in _UNIT_BASE_SCALE:
            prefix_scale = _SI_PREFIX_SCALE.get(prefix)
            if prefix_scale is not None:
                exponent = _UNIT_EXPONENT.get(str(unit_type), 1)
                scale = _UNIT_BASE_SCALE[name] * (prefix_scale**exponent)
        elif entry["ifc_class"] == _IFC_CONVERSION_BASED_UNIT:
            conversion = conversion_by_step.get(int(entry["step_id"])) or {}
            try:
                factor = float(
                    conversion.get("factor_numeric")
                    if conversion.get("factor_numeric") is not None
                    else conversion.get("factor_text")
                )
            except (TypeError, ValueError):
                factor = None
            base_name = conversion.get("base_name")
            base_prefix_scale = _SI_PREFIX_SCALE.get(conversion.get("base_prefix"))
            if (
                factor is not None
                and base_name in _UNIT_BASE_SCALE
                and base_prefix_scale is not None
            ):
                exponent = _UNIT_EXPONENT.get(str(unit_type), 1)
                scale = factor * _UNIT_BASE_SCALE[base_name] * (base_prefix_scale**exponent)
        out[str(unit_type)] = {
            "ifc_class": entry["ifc_class"],
            "name": name,
            "prefix": prefix,
            "scale_to_canonical": scale,
        }
    return out


def list_class_members(
    connection: duckdb.DuckDBPyConnection,
    ifc_class: str,
) -> tuple[str, ...]:
    """Entity tokens of every exact-class occurrence, ordered by step_id."""
    rows = connection.execute(
        """
        SELECT entity_token
        FROM elements
        WHERE ifc_class = ?
        ORDER BY step_id
        """,
        [ifc_class],
    ).fetchall()
    return tuple(str(row[0]) for row in rows)


def parse_numeric(value_text: str | None, numeric_value: float | None) -> tuple[float | None, bool]:
    """Return ``(value, was_comma_repaired)`` from a NominalValue row."""
    if numeric_value is not None:
        try:
            return float(numeric_value), False
        except (TypeError, ValueError):
            pass
    if value_text is not None and isinstance(value_text, str):
        token = value_text.strip()
        if not token or token.upper() == "NA":
            return None, False
        repaired = token.replace(",", ".")
        try:
            return float(repaired), repaired != token
        except ValueError:
            return None, False
    return None, False


def schema_kind_hint(value_kind: str | None) -> str | None:
    """Map an IFC measure schema constant to a physical kind, or None.

    This is a schema fact (IfcMassMeasure means mass in every language),
    never a property-name heuristic, and is never used to drop a row.
    """
    if not value_kind:
        return None
    return IFC_MEASURE_KIND_HINT.get(str(value_kind))


def walk_numeric_properties(
    connection: duckdb.DuckDBPyConnection,
    element_step_ids: Sequence[int],
) -> list[tuple[int, str, str, str, float]]:
    """``(element_step_id, pset, prop, value_kind, value)`` for every numeric property."""
    if not element_step_ids:
        return []
    rows = connection.execute(QUANTITY_WALK_BATCH_SQL, [list(element_step_ids)]).fetchall()
    out: list[tuple[int, str, str, str, float]] = []
    for (
        element_step_id,
        pset_name,
        prop_name,
        value_kind,
        numeric_value,
        value_text,
    ) in rows:
        if pset_name is None or prop_name is None:
            continue
        value, _repaired = parse_numeric(value_text, numeric_value)
        if value is None:
            continue
        out.append(
            (
                int(element_step_id),
                str(pset_name),
                str(prop_name),
                str(value_kind or ""),
                float(value),
            )
        )
    return out


def candidate_dossier(
    groups: dict[tuple[str, str, str], dict[int, float]],
    n_elements: int,
) -> list[dict[str, Any]]:
    """Unfiltered numeric-property candidate list (coverage + samples)."""
    n = max(1, n_elements)
    candidates: list[dict[str, Any]] = []
    for (pset, prop, value_kind), values in groups.items():
        candidates.append(
            {
                "pset_name": pset,
                "prop_name": prop,
                "value_kind": value_kind or None,
                "schema_kind_hint": schema_kind_hint(value_kind),
                "coverage": round(len(values) / n, 4),
                "sample_values": list(values.values())[:3],
                "n_populated": len(values),
            }
        )
    candidates.sort(
        key=lambda item: (-(item["coverage"] or 0.0), item["pset_name"], item["prop_name"])
    )
    return candidates


def group_positive_properties(
    rows: Sequence[tuple[int, str, str, str, float]],
) -> dict[tuple[str, str, str], dict[int, float]]:
    groups: dict[tuple[str, str, str], dict[int, float]] = defaultdict(dict)
    for step_id, pset, prop, value_kind, value in rows:
        if float(value) > 0.0:
            groups[(pset, prop, value_kind)][int(step_id)] = float(value)
    return dict(groups)


def element_dossier(
    connection: duckdb.DuckDBPyConnection,
    tokens: Sequence[str],
) -> dict[str, Any]:
    """Fast SQL dossier for an instance subset: identity + direct attributes.

    Intended as a 5 ms-class lookup (indexed four-table joins, no graph
    walk). Occurrence/type property sets and material graphs are projected
    by :func:`ifc_lca.base.extraction.build_feature_data_for_members`.
    """
    requested = [str(token) for token in tokens]
    if not requested:
        return {"n_requested": 0, "n_found": 0, "members": []}

    rows = connection.execute(DIRECT_ATTRIBUTE_SQL, [requested]).fetchall()
    by_token: dict[str, dict[str, Any]] = {}
    for row in rows:
        token = str(row[0])
        member = by_token.setdefault(
            token,
            {
                "entity_token": token,
                "step_id": int(row[1]),
                "ifc_class": str(row[2]),
                "global_id": row[3],
                "name": row[4],
                "attributes": [],
            },
        )
        if row[5] is None:
            continue
        member["attributes"].append(
            {
                "attribute_name": str(row[5]),
                "value_kind": str(row[6]) if row[6] is not None else None,
                "value_text": row[7],
                "numeric_value": row[8],
                "bool_value": row[9],
            }
        )
    ordered = [by_token[token] for token in requested if token in by_token]
    return {
        "n_requested": len(requested),
        "n_found": len(ordered),
        "members": ordered,
    }


def physical_element_classes(database_path: Path | str) -> list[str]:
    """IfcElement subclasses present in a four-table DB, minus voids and
    virtual placeholders (the repository's LCA element scope). Schema-level
    only: used when a project lists no target classes for a model."""
    import ifcopenshell.ifcopenshell_wrapper as wrapper

    from ifc_lca.base.element_scope import NON_LCA_EXCLUDED_IFC_CLASSES, NON_LCA_EXCLUDED_IFC_SUPERTYPES

    connection = connect_four_tables(database_path)
    try:
        schema_row = connection.execute(
            "SELECT value FROM metadata WHERE key = 'schema'"
        ).fetchone()
        counts = connection.execute(
            "SELECT ifc_class, count(*) FROM elements GROUP BY 1 ORDER BY 2 DESC"
        ).fetchall()
    finally:
        connection.close()
    schema_name = schema_row[0] if schema_row else None
    if not schema_name:
        raise ValueError("metadata schema is missing")
    schema = wrapper.schema_by_name(schema_name)

    def supertypes(name: str) -> set[str]:
        try:
            declaration = schema.declaration_by_name(name)
        except (RuntimeError, IndexError):
            return set()
        names = set()
        while declaration is not None:
            names.add(declaration.name())
            declaration = declaration.supertype()
        return names

    keep = []
    for ifc_class, _count in counts:
        names = supertypes(ifc_class)
        if (
            "IfcElement" in names
            and ifc_class not in NON_LCA_EXCLUDED_IFC_CLASSES
            and not (names & set(NON_LCA_EXCLUDED_IFC_SUPERTYPES))
        ):
            keep.append(ifc_class)
    return keep
