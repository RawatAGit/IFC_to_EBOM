
"""Project the instance-vs-attribute matrix from a four-table DuckDB.

Walks direct attributes, declared types, occurrence/type property sets,
occurrence/type quantity sets (``IfcElementQuantity``), and
material-assignment graphs. Feature IDs are structural (``attr:…``,
``type:…``, ``pset:…``, ``type_pset:…``, ``qto:…``, ``type_qto:…``,
``material:signature``) — never project- or language-specific.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Literal, Sequence, cast

import duckdb

from ifc_lca.base.duckdb_engine import connect_four_tables, database_identity, project_units
from ifc_lca.base.models import FeatureData, FeatureObservation, FeatureValue, MaterialAssignmentEvidence, ValueState


def _state_for_kind(value_kind: str | None) -> Literal[
    "observed", "explicit_null", "empty_aggregate"
]:
    if value_kind == "null" or value_kind is None:
        return "explicit_null"
    if value_kind == "empty_list":
        return "empty_aggregate"
    return "observed"


def _observation_payload(observation: FeatureObservation) -> dict[str, Any]:
    if observation.value_state != "observed":
        return {"state": observation.value_state, "kind": observation.value_kind}
    payload = {
        "state": "observed",
        "kind": observation.value_kind,
        "text": observation.value_text,
        "numeric": observation.numeric_value,
        "bool": observation.bool_value,
    }
    if observation.structured_value is not None:
        payload["structured"] = observation.structured_value
    return payload


def _display_payload(payload: dict[str, Any]) -> str:
    state = str(payload["state"])
    if state == "explicit_null":
        return "EXPLICIT NULL"
    if state == "empty_aggregate":
        return "EMPTY AGGREGATE"
    if payload.get("structured") is not None:
        return json.dumps(
            payload["structured"],
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )
    text = payload.get("text")
    if text is not None:
        return str(text)
    if payload.get("bool") is not None:
        return str(payload["bool"])
    if payload.get("numeric") is not None:
        return str(payload["numeric"])
    return "OBSERVED VALUE"


def _feature_value(observations: Sequence[FeatureObservation]) -> FeatureValue:
    if not observations:
        return FeatureValue(state="absent", value=None, display_value="ABSENT")

    unique_payloads: dict[str, dict[str, Any]] = {}
    for observation in observations:
        payload = _observation_payload(observation)
        key = json.dumps(
            payload,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )
        unique_payloads[key] = payload

    payloads = [unique_payloads[key] for key in sorted(unique_payloads)]
    if len(payloads) == 1:
        payload = payloads[0]
        state = cast(ValueState, payload["state"])
        return FeatureValue(
            state=state,
            value={key: value for key, value in payload.items() if key != "state"},
            display_value=_display_payload(payload),
        )

    return FeatureValue(
        state="multi",
        value=payloads,
        display_value=json.dumps(payloads, ensure_ascii=False, sort_keys=True),
    )


def _pset_feature_id(pset_name: str | None, property_name: str | None) -> str:
    pset_component = pset_name if pset_name is not None else "<unnamed pset>"
    property_component = property_name if property_name is not None else "<unnamed property>"
    return f"pset:{pset_component}/{property_component}"


def _type_pset_feature_id(
    pset_name: str | None,
    property_name: str | None,
) -> str:
    pset_component = pset_name if pset_name is not None else "<unnamed pset>"
    property_component = property_name if property_name is not None else "<unnamed property>"
    return f"type_pset:{pset_component}/{property_component}"


def _qto_feature_id(
    qset_name: str | None, quantity_name: str | None, *, type_level: bool = False
) -> str:
    qset_component = qset_name if qset_name is not None else "<unnamed qto>"
    quantity_component = quantity_name if quantity_name is not None else "<unnamed quantity>"
    prefix = "type_qto" if type_level else "qto"
    return f"{prefix}:{qset_component}/{quantity_component}"


# ISO 16739 schema facts: each IfcPhysicalSimpleQuantity subtype carries
# its value in one attribute of one measure type. Reporting that measure
# type lets downstream stages see what a number measures, exactly as a
# property's NominalValue already reports its own measure type.
_QUANTITY_MEASURE_KIND: dict[str, str] = {
    "IfcQuantityLength": "IfcLengthMeasure",
    "IfcQuantityArea": "IfcAreaMeasure",
    "IfcQuantityVolume": "IfcVolumeMeasure",
    "IfcQuantityWeight": "IfcMassMeasure",
    "IfcQuantityCount": "IfcCountMeasure",
    "IfcQuantityTime": "IfcTimeMeasure",
}

_QUANTITY_VALUE_JOIN = """
        JOIN relationships quantity_edge
          ON quantity_edge.source_step_id = qset.step_id
         AND quantity_edge.source_ifc_class = 'IfcElementQuantity'
         AND quantity_edge.attribute_name = 'Quantities'
        JOIN elements quantity
          ON quantity.step_id = quantity_edge.target_step_id
        LEFT JOIN attributes measured
          ON measured.step_id = quantity.step_id
         AND measured.attribute_name LIKE '%Value'
         AND measured.attribute_ordinal IS NULL
"""


def _quantity_observation(
    *,
    source_ifc_name: str,
    subject: str,
    feature_id: str,
    origin_kind: Literal["occurrence_quantity", "type_quantity"],
    source_path: list[str],
    quantity_token: str,
    quantity_class: str | None,
    numeric: float | None,
    ordinal: str | None,
) -> FeatureObservation:
    measure_kind = _QUANTITY_MEASURE_KIND.get(str(quantity_class))
    observed = numeric is not None
    return FeatureObservation(
        source_ifc_name=source_ifc_name,
        subject_token=subject,
        feature_id=feature_id,
        origin_kind=origin_kind,
        origin_token=quantity_token,
        source_path=source_path,
        value_state="observed" if observed else "explicit_null",
        value_kind=(measure_kind or str(quantity_class)) if observed else "null",
        value_text=None,
        numeric_value=float(numeric) if observed else None,
        bool_value=None,
        ordinal=ordinal,
    )


def _ordinal_sort_key(value: str | None) -> tuple[tuple[int, int | str], ...]:
    if value is None:
        return ()
    parts: list[tuple[int, int | str]] = []
    for component in value.split("."):
        try:
            parts.append((0, int(component)))
        except ValueError:
            parts.append((1, component))
    return tuple(parts)


def _canonical_entity_graph(
    connection: duckdb.DuckDBPyConnection,
    root_token: str,
    *,
    max_depth: int = 8,
    max_nodes: int = 500,
) -> dict[str, Any]:
    """Canonical forward graph with occurrence tokens removed from split identity."""
    entity_cache: dict[str, tuple[str, str | None]] = {}
    attribute_cache: dict[str, list[dict[str, Any]]] = {}
    edge_cache: dict[str, list[tuple[str, str | None, str]]] = {}
    completed: dict[str, dict[str, Any]] = {}
    active: set[str] = set()
    visited_count = 0

    def entity(token: str) -> tuple[str, str | None]:
        if token not in entity_cache:
            row = connection.execute(
                "SELECT ifc_class, name FROM elements WHERE entity_token = ?",
                [token],
            ).fetchone()
            if row is None:
                entity_cache[token] = ("<missing entity>", None)
            else:
                entity_cache[token] = (str(row[0]), row[1])
        return entity_cache[token]

    def attributes(token: str) -> list[dict[str, Any]]:
        if token not in attribute_cache:
            rows = connection.execute(
                """
                SELECT attribute_name, attribute_ordinal, value_kind, value_text,
                       numeric_value, bool_value
                FROM attributes
                WHERE entity_token = ?
                """,
                [token],
            ).fetchall()
            payload = [
                {
                    "attribute_name": str(row[0]),
                    "attribute_ordinal": row[1],
                    "value_kind": str(row[2]),
                    "value_text": row[3],
                    "numeric_value": row[4],
                    "bool_value": row[5],
                }
                for row in rows
            ]
            payload.sort(
                key=lambda item: (
                    item["attribute_name"],
                    _ordinal_sort_key(item["attribute_ordinal"]),
                    item["value_kind"],
                    str(item["value_text"]),
                )
            )
            attribute_cache[token] = payload
        return attribute_cache[token]

    def edges(token: str) -> list[tuple[str, str | None, str]]:
        if token not in edge_cache:
            rows = connection.execute(
                """
                SELECT attribute_name, attribute_ordinal, target_entity_token
                FROM relationships
                WHERE source_entity_token = ?
                """,
                [token],
            ).fetchall()
            payload = [
                (str(row[0]), row[1], str(row[2]))
                for row in rows
            ]
            payload.sort(key=lambda row: (row[0], _ordinal_sort_key(row[1]), row[2]))
            edge_cache[token] = payload
        return edge_cache[token]

    def visit(token: str, depth: int) -> dict[str, Any]:
        nonlocal visited_count
        if token in completed:
            return completed[token]
        if token in active:
            ifc_class, name = entity(token)
            return {"cycle_reference": {"ifc_class": ifc_class, "name": name}}

        ifc_class, name = entity(token)
        if depth > max_depth or visited_count >= max_nodes:
            return {
                "ifc_class": ifc_class,
                "name": name,
                "truncated": True,
            }

        visited_count += 1
        active.add(token)
        payload: dict[str, Any] = {
            "ifc_class": ifc_class,
            "name": name,
            "attributes": attributes(token),
            "edges": [],
        }
        for attribute_name, ordinal, target_token in edges(token):
            payload["edges"].append(
                {
                    "attribute_name": attribute_name,
                    "attribute_ordinal": ordinal,
                    "target": visit(target_token, depth + 1),
                }
            )
        active.remove(token)
        completed[token] = payload
        return payload

    return visit(root_token, 0)


def _extract_feature_data(
    connection: duckdb.DuckDBPyConnection,
    database_path: Path,
    source_ifc_name: str,
    schema: str,
    ifc_class: str,
    members: tuple[str, ...],
    project_unit_data: dict[str, dict[str, Any]] | None = None,
) -> FeatureData:
    member_parameters = list(members)
    observations: list[FeatureObservation] = []

    direct_rows = connection.execute(
        """
        SELECT
            a.entity_token,
            a.attribute_name,
            a.value_kind,
            a.value_text,
            a.numeric_value,
            a.bool_value,
            a.attribute_ordinal
        FROM elements e
        JOIN attributes a ON a.step_id = e.step_id
        WHERE e.entity_token IN (SELECT unnest(?::VARCHAR[]))
          AND a.attribute_ordinal IS NULL
        ORDER BY e.step_id, a.attribute_name, a.value_kind, a.value_text
        """,
        [member_parameters],
    ).fetchall()
    for row in direct_rows:
        subject_token = str(row[0])
        value_kind = str(row[2])
        observations.append(
            FeatureObservation(
                source_ifc_name=source_ifc_name,
                subject_token=subject_token,
                feature_id=f"attr:{row[1]}",
                origin_kind="direct_attribute",
                origin_token=subject_token,
                source_path=[subject_token],
                value_state=_state_for_kind(value_kind),
                value_kind=value_kind,
                value_text=row[3],
                numeric_value=row[4],
                bool_value=row[5],
                ordinal=row[6],
            )
        )

    type_rows = connection.execute(
        """
        SELECT
            occurrence.entity_token,
            related.source_entity_token AS relationship_token,
            type_entity.entity_token,
            type_entity.name
        FROM elements occurrence
        JOIN relationships related
          ON related.target_step_id = occurrence.step_id
         AND related.source_ifc_class = 'IfcRelDefinesByType'
         AND related.attribute_name = 'RelatedObjects'
        JOIN relationships type_edge
          ON type_edge.source_step_id = related.source_step_id
         AND type_edge.source_ifc_class = 'IfcRelDefinesByType'
         AND type_edge.attribute_name = 'RelatingType'
        JOIN elements type_entity
          ON type_entity.step_id = type_edge.target_step_id
        WHERE occurrence.entity_token IN (SELECT unnest(?::VARCHAR[]))
        ORDER BY occurrence.step_id, type_entity.step_id
        """,
        [member_parameters],
    ).fetchall()
    for subject, relationship_token, type_token, type_name in type_rows:
        path = [str(subject), str(relationship_token), str(type_token)]
        observations.append(
            FeatureObservation(
                source_ifc_name=source_ifc_name,
                subject_token=str(subject),
                feature_id="type:token",
                origin_kind="declared_type",
                origin_token=str(type_token),
                source_path=path,
                value_state="observed",
                value_kind="entity_token",
                value_text=str(type_token),
                numeric_value=None,
                bool_value=None,
                ordinal=None,
            )
        )
        observations.append(
            FeatureObservation(
                source_ifc_name=source_ifc_name,
                subject_token=str(subject),
                feature_id="type:name",
                origin_kind="declared_type",
                origin_token=str(type_token),
                source_path=path,
                value_state="explicit_null" if type_name is None else "observed",
                value_kind="null" if type_name is None else "entity_name",
                value_text=type_name,
                numeric_value=None,
                bool_value=None,
                ordinal=None,
            )
        )

    property_rows = connection.execute(
        """
        SELECT
            occurrence.entity_token,
            related.source_entity_token AS relationship_token,
            pset.entity_token,
            pset.name,
            property.entity_token,
            property.name,
            nominal.value_kind,
            nominal.value_text,
            nominal.numeric_value,
            nominal.bool_value,
            property_edge.attribute_ordinal
        FROM elements occurrence
        JOIN relationships related
          ON related.target_step_id = occurrence.step_id
         AND related.source_ifc_class = 'IfcRelDefinesByProperties'
         AND related.attribute_name = 'RelatedObjects'
        JOIN relationships definition_edge
          ON definition_edge.source_step_id = related.source_step_id
         AND definition_edge.source_ifc_class = 'IfcRelDefinesByProperties'
         AND definition_edge.attribute_name = 'RelatingPropertyDefinition'
         AND definition_edge.target_ifc_class = 'IfcPropertySet'
        JOIN elements pset
          ON pset.step_id = definition_edge.target_step_id
        JOIN relationships property_edge
          ON property_edge.source_step_id = pset.step_id
         AND property_edge.source_ifc_class = 'IfcPropertySet'
         AND property_edge.attribute_name = 'HasProperties'
         AND property_edge.target_ifc_class = 'IfcPropertySingleValue'
        JOIN elements property
          ON property.step_id = property_edge.target_step_id
        LEFT JOIN attributes nominal
          ON nominal.step_id = property.step_id
         AND nominal.ifc_class = 'IfcPropertySingleValue'
         AND nominal.attribute_name = 'NominalValue'
         AND nominal.attribute_ordinal IS NULL
        WHERE occurrence.entity_token IN (SELECT unnest(?::VARCHAR[]))
        ORDER BY occurrence.step_id, related.source_step_id, pset.step_id,
                 property_edge.attribute_ordinal, property.step_id
        """,
        [member_parameters],
    ).fetchall()
    for row in property_rows:
        value_kind = str(row[6]) if row[6] is not None else "null"
        observations.append(
            FeatureObservation(
                source_ifc_name=source_ifc_name,
                subject_token=str(row[0]),
                feature_id=_pset_feature_id(row[3], row[5]),
                origin_kind="occurrence_property",
                origin_token=str(row[4]),
                source_path=[str(row[0]), str(row[1]), str(row[2]), str(row[4])],
                value_state=_state_for_kind(value_kind),
                value_kind=value_kind,
                value_text=row[7],
                numeric_value=row[8],
                bool_value=row[9],
                ordinal=row[10],
            )
        )

    type_property_rows = connection.execute(
        """
        SELECT
            occurrence.entity_token,
            type_relation.source_entity_token,
            type_entity.entity_token,
            definition.entity_token,
            definition.name,
            property.entity_token,
            property.name,
            nominal.value_kind,
            nominal.value_text,
            nominal.numeric_value,
            nominal.bool_value,
            property_edge.attribute_ordinal
        FROM elements occurrence
        JOIN relationships type_relation
          ON type_relation.target_step_id = occurrence.step_id
         AND type_relation.source_ifc_class = 'IfcRelDefinesByType'
         AND type_relation.attribute_name = 'RelatedObjects'
        JOIN relationships type_edge
          ON type_edge.source_step_id = type_relation.source_step_id
         AND type_edge.attribute_name = 'RelatingType'
        JOIN elements type_entity
          ON type_entity.step_id = type_edge.target_step_id
        JOIN relationships definition_edge
          ON definition_edge.source_step_id = type_entity.step_id
         AND definition_edge.attribute_name = 'HasPropertySets'
         AND definition_edge.target_ifc_class = 'IfcPropertySet'
        JOIN elements definition
          ON definition.step_id = definition_edge.target_step_id
        JOIN relationships property_edge
          ON property_edge.source_step_id = definition.step_id
         AND property_edge.attribute_name = 'HasProperties'
         AND property_edge.target_ifc_class = 'IfcPropertySingleValue'
        JOIN elements property
          ON property.step_id = property_edge.target_step_id
        LEFT JOIN attributes nominal
          ON nominal.step_id = property.step_id
         AND nominal.attribute_name = 'NominalValue'
         AND nominal.attribute_ordinal IS NULL
        WHERE occurrence.entity_token IN (SELECT unnest(?::VARCHAR[]))
        ORDER BY occurrence.step_id, type_entity.step_id, definition.step_id,
                 property_edge.attribute_ordinal, property.step_id
        """,
        [member_parameters],
    ).fetchall()
    for row in type_property_rows:
        value_kind = str(row[7]) if row[7] is not None else "null"
        observations.append(
            FeatureObservation(
                source_ifc_name=source_ifc_name,
                subject_token=str(row[0]),
                feature_id=_type_pset_feature_id(row[4], row[6]),
                origin_kind="type_property",
                origin_token=str(row[5]),
                source_path=[
                    str(row[0]),
                    str(row[1]),
                    str(row[2]),
                    str(row[3]),
                    str(row[5]),
                ],
                value_state=_state_for_kind(value_kind),
                value_kind=value_kind,
                value_text=row[8],
                numeric_value=row[9],
                bool_value=row[10],
                ordinal=row[11],
            )
        )

    quantity_rows = connection.execute(
        f"""
        SELECT
            occurrence.entity_token,
            related.source_entity_token,
            qset.entity_token,
            qset.name,
            quantity.entity_token,
            quantity.name,
            quantity.ifc_class,
            measured.numeric_value,
            quantity_edge.attribute_ordinal
        FROM elements occurrence
        JOIN relationships related
          ON related.target_step_id = occurrence.step_id
         AND related.source_ifc_class = 'IfcRelDefinesByProperties'
         AND related.attribute_name = 'RelatedObjects'
        JOIN relationships definition_edge
          ON definition_edge.source_step_id = related.source_step_id
         AND definition_edge.source_ifc_class = 'IfcRelDefinesByProperties'
         AND definition_edge.attribute_name = 'RelatingPropertyDefinition'
         AND definition_edge.target_ifc_class = 'IfcElementQuantity'
        JOIN elements qset
          ON qset.step_id = definition_edge.target_step_id
        {_QUANTITY_VALUE_JOIN}
        WHERE occurrence.entity_token IN (SELECT unnest(?::VARCHAR[]))
        ORDER BY occurrence.step_id, related.source_step_id, qset.step_id,
                 quantity_edge.attribute_ordinal, quantity.step_id
        """,
        [member_parameters],
    ).fetchall()
    for row in quantity_rows:
        observations.append(
            _quantity_observation(
                source_ifc_name=source_ifc_name,
                subject=str(row[0]),
                feature_id=_qto_feature_id(row[3], row[5]),
                origin_kind="occurrence_quantity",
                source_path=[str(row[0]), str(row[1]), str(row[2]), str(row[4])],
                quantity_token=str(row[4]),
                quantity_class=row[6],
                numeric=row[7],
                ordinal=row[8],
            )
        )

    type_quantity_rows = connection.execute(
        f"""
        SELECT
            occurrence.entity_token,
            type_relation.source_entity_token,
            type_entity.entity_token,
            qset.entity_token,
            qset.name,
            quantity.entity_token,
            quantity.name,
            quantity.ifc_class,
            measured.numeric_value,
            quantity_edge.attribute_ordinal
        FROM elements occurrence
        JOIN relationships type_relation
          ON type_relation.target_step_id = occurrence.step_id
         AND type_relation.source_ifc_class = 'IfcRelDefinesByType'
         AND type_relation.attribute_name = 'RelatedObjects'
        JOIN relationships type_edge
          ON type_edge.source_step_id = type_relation.source_step_id
         AND type_edge.attribute_name = 'RelatingType'
        JOIN elements type_entity
          ON type_entity.step_id = type_edge.target_step_id
        JOIN relationships definition_edge
          ON definition_edge.source_step_id = type_entity.step_id
         AND definition_edge.attribute_name = 'HasPropertySets'
         AND definition_edge.target_ifc_class = 'IfcElementQuantity'
        JOIN elements qset
          ON qset.step_id = definition_edge.target_step_id
        {_QUANTITY_VALUE_JOIN}
        WHERE occurrence.entity_token IN (SELECT unnest(?::VARCHAR[]))
        ORDER BY occurrence.step_id, type_entity.step_id, qset.step_id,
                 quantity_edge.attribute_ordinal, quantity.step_id
        """,
        [member_parameters],
    ).fetchall()
    for row in type_quantity_rows:
        observations.append(
            _quantity_observation(
                source_ifc_name=source_ifc_name,
                subject=str(row[0]),
                feature_id=_qto_feature_id(row[4], row[6], type_level=True),
                origin_kind="type_quantity",
                source_path=[str(row[0]), str(row[1]), str(row[2]), str(row[3]), str(row[5])],
                quantity_token=str(row[5]),
                quantity_class=row[7],
                numeric=row[8],
                ordinal=row[9],
            )
        )

    material_rows = connection.execute(
        """
        SELECT
            occurrence.entity_token,
            related.source_entity_token,
            selection.entity_token,
            selection.ifc_class
        FROM elements occurrence
        JOIN relationships related
          ON related.target_step_id = occurrence.step_id
         AND related.source_ifc_class = 'IfcRelAssociatesMaterial'
         AND related.attribute_name = 'RelatedObjects'
        JOIN relationships material_edge
          ON material_edge.source_step_id = related.source_step_id
         AND material_edge.source_ifc_class = 'IfcRelAssociatesMaterial'
         AND material_edge.attribute_name = 'RelatingMaterial'
        JOIN elements selection
          ON selection.step_id = material_edge.target_step_id
        WHERE occurrence.entity_token IN (SELECT unnest(?::VARCHAR[]))
        ORDER BY occurrence.step_id, related.source_step_id, selection.step_id
        """,
        [member_parameters],
    ).fetchall()
    signature_cache: dict[str, dict[str, Any]] = {}
    material_assignments: dict[str, list[MaterialAssignmentEvidence]] = defaultdict(list)
    for subject, relationship_token, selection_token, selection_class in material_rows:
        selection_key = str(selection_token)
        if selection_key not in signature_cache:
            signature_cache[selection_key] = _canonical_entity_graph(
                connection,
                selection_key,
            )
        material_assignments[str(subject)].append(
            MaterialAssignmentEvidence(
                relationship_token=str(relationship_token),
                selection_token=selection_key,
                selection_class=str(selection_class),
                source_path=[
                    str(subject),
                    str(relationship_token),
                    selection_key,
                ],
                signature=signature_cache[selection_key],
            )
        )

    for subject, assignments in material_assignments.items():
        signatures = [assignment.signature for assignment in assignments]
        signatures.sort(
            key=lambda value: json.dumps(
                value,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            )
        )
        first = assignments[0]
        observations.append(
            FeatureObservation(
                source_ifc_name=source_ifc_name,
                subject_token=subject,
                feature_id="material:signature",
                origin_kind="material_assignment",
                origin_token=first.selection_token,
                source_path=first.source_path,
                value_state="observed",
                value_kind="ifc_material_assignment_graph",
                value_text=None,
                numeric_value=None,
                bool_value=None,
                ordinal=None,
                structured_value=signatures,
            )
        )

    property_definition_rows = connection.execute(
        """
        SELECT occurrence.entity_token, definition.target_ifc_class
        FROM elements occurrence
        JOIN relationships related
          ON related.target_step_id = occurrence.step_id
         AND related.source_ifc_class = 'IfcRelDefinesByProperties'
         AND related.attribute_name = 'RelatedObjects'
        JOIN relationships definition
          ON definition.source_step_id = related.source_step_id
         AND definition.source_ifc_class = 'IfcRelDefinesByProperties'
         AND definition.attribute_name = 'RelatingPropertyDefinition'
        WHERE occurrence.entity_token IN (SELECT unnest(?::VARCHAR[]))
        ORDER BY occurrence.step_id, related.source_step_id
        """,
        [member_parameters],
    ).fetchall()
    property_definition_classes: dict[str, list[str]] = defaultdict(list)
    for subject, definition_class in property_definition_rows:
        property_definition_classes[str(subject)].append(str(definition_class))

    type_definition_rows = connection.execute(
        """
        SELECT occurrence.entity_token, definition.target_ifc_class
        FROM elements occurrence
        JOIN relationships type_relation
          ON type_relation.target_step_id = occurrence.step_id
         AND type_relation.source_ifc_class = 'IfcRelDefinesByType'
         AND type_relation.attribute_name = 'RelatedObjects'
        JOIN relationships type_edge
          ON type_edge.source_step_id = type_relation.source_step_id
         AND type_edge.attribute_name = 'RelatingType'
        JOIN relationships definition
          ON definition.source_step_id = type_edge.target_step_id
         AND definition.attribute_name = 'HasPropertySets'
        WHERE occurrence.entity_token IN (SELECT unnest(?::VARCHAR[]))
        ORDER BY occurrence.step_id, type_edge.target_step_id,
                 definition.attribute_ordinal, definition.target_step_id
        """,
        [member_parameters],
    ).fetchall()
    type_property_definition_classes: dict[str, list[str]] = defaultdict(list)
    for subject, definition_class in type_definition_rows:
        type_property_definition_classes[str(subject)].append(str(definition_class))

    decomposition_rows = connection.execute(
        """
        SELECT
            parent.target_entity_token,
            parent.target_ifc_class,
            child.target_entity_token,
            child.target_ifc_class
        FROM relationships parent
        JOIN relationships child
          ON child.source_step_id = parent.source_step_id
         AND child.source_ifc_class = parent.source_ifc_class
        WHERE parent.source_ifc_class IN ('IfcRelAggregates', 'IfcRelNests')
          AND parent.attribute_name = 'RelatingObject'
          AND child.attribute_name = 'RelatedObjects'
          AND (
              parent.target_entity_token IN (SELECT unnest(?::VARCHAR[]))
              OR child.target_entity_token IN (SELECT unnest(?::VARCHAR[]))
          )
        ORDER BY parent.source_step_id, child.attribute_ordinal, child.target_step_id
        """,
        [member_parameters, member_parameters],
    ).fetchall()

    by_member_feature: dict[tuple[str, str], list[FeatureObservation]] = defaultdict(list)
    for observation in observations:
        by_member_feature[(observation.subject_token, observation.feature_id)].append(
            observation
        )

    feature_ids = tuple(sorted({observation.feature_id for observation in observations}))
    values: dict[str, dict[str, FeatureValue]] = {}
    for feature_id in feature_ids:
        values[feature_id] = {
            member: _feature_value(by_member_feature.get((member, feature_id), []))
            for member in members
        }

    member_set = set(members)
    parent_classes: dict[str, list[str]] = defaultdict(list)
    child_classes: dict[str, list[str]] = defaultdict(list)
    child_tokens: dict[str, list[str]] = defaultdict(list)

    for parent_token, parent_class, child_token, child_class in decomposition_rows:
        if str(child_token) in member_set:
            parent_classes[str(child_token)].append(str(parent_class))
        if str(parent_token) in member_set:
            child_classes[str(parent_token)].append(str(child_class))
            if child_token is not None:
                child_tokens[str(parent_token)].append(str(child_token))

    return FeatureData(
        source_db=database_path,
        source_ifc_name=source_ifc_name,
        schema=schema,
        ifc_class=ifc_class,
        members=members,
        observations=tuple(observations),
        feature_ids=feature_ids,
        values=values,
        parent_classes_by_member={
            member: tuple(sorted(classes)) for member, classes in parent_classes.items()
        },
        child_classes_by_member={
            member: tuple(sorted(classes)) for member, classes in child_classes.items()
        },
        child_tokens_by_member={
            member: tuple(tokens) for member, tokens in child_tokens.items()
        },
        material_assignments_by_member={
            member: tuple(assignments)
            for member, assignments in material_assignments.items()
        },
        property_definition_classes_by_member={
            member: tuple(classes)
            for member, classes in property_definition_classes.items()
        },
        type_property_definition_classes_by_member={
            member: tuple(classes)
            for member, classes in type_property_definition_classes.items()
        },
        project_units=dict(project_unit_data or {}),
    )


def build_feature_data(database_path: Path, ifc_class: str) -> FeatureData:
    database_path = database_path.resolve()
    connection = connect_four_tables(database_path, read_only=True)
    try:
        source_ifc_name, schema = database_identity(connection)
        units = project_units(connection)
        member_rows = connection.execute(
            """
            SELECT entity_token
            FROM elements
            WHERE ifc_class = ?
            ORDER BY step_id
            """,
            [ifc_class],
        ).fetchall()
        members = tuple(str(row[0]) for row in member_rows)
        if not members:
            raise ValueError(f"No exact-class occurrences found for {ifc_class}")
        return _extract_feature_data(
            connection,
            database_path,
            source_ifc_name,
            schema,
            ifc_class,
            members,
            units,
        )
    finally:
        connection.close()


def build_feature_data_for_members(
    database_path: Path,
    members: Sequence[str],
    ifc_class: str,
) -> FeatureData:
    database_path = database_path.resolve()
    requested_members = tuple(str(member) for member in members)
    if not requested_members:
        raise ValueError("members must not be empty")

    connection = connect_four_tables(database_path, read_only=True)
    try:
        source_ifc_name, schema = database_identity(connection)
        units = project_units(connection)
        member_rows = connection.execute(
            """
            SELECT entity_token
            FROM elements
            WHERE entity_token IN (SELECT unnest(?::VARCHAR[]))
            """,
            [list(requested_members)],
        ).fetchall()
        known_members = {str(row[0]) for row in member_rows}
        unknown_members = [
            member for member in requested_members if member not in known_members
        ]
        if unknown_members:
            raise ValueError(f"Unknown member tokens: {unknown_members}")
        return _extract_feature_data(
            connection,
            database_path,
            source_ifc_name,
            schema,
            ifc_class,
            requested_members,
            units,
        )
    finally:
        connection.close()
