"""In-memory four-table DuckDB fixture for hermetic extraction tests.

Schema relationship class names (IfcRelDefinesByType, …) are the IFC
graph walk, not project logic. No language tokens, no vendor psets.
"""

from __future__ import annotations

from pathlib import Path

import duckdb

DDL = """
CREATE TABLE elements(
    entity_token VARCHAR, step_id INTEGER, ifc_class VARCHAR,
    global_id VARCHAR, name VARCHAR
);
CREATE TABLE attributes(
    entity_token VARCHAR, step_id INTEGER, ifc_class VARCHAR,
    attribute_name VARCHAR, attribute_ordinal VARCHAR, value_kind VARCHAR,
    value_text VARCHAR, numeric_value DOUBLE, bool_value INTEGER
);
CREATE TABLE relationships(
    source_entity_token VARCHAR, source_step_id INTEGER, source_ifc_class VARCHAR,
    attribute_name VARCHAR, attribute_ordinal VARCHAR,
    target_entity_token VARCHAR, target_step_id INTEGER, target_ifc_class VARCHAR
);
CREATE TABLE metadata(key VARCHAR, value VARCHAR);
"""

N_MEMBERS = 6
IFC_CLASS = "IfcWidget"


def _token(step_id: int) -> str:
    return f"step:{step_id}"


def _guid(index: int) -> str:
    return f"GID{index:019d}"  # 22-char IFC compressed GUID alphabet


def _uuid(index: int) -> str:
    return f"00000000-0000-4000-8000-{index:012d}"


def seed_four_tables(
    connection: duckdb.DuckDBPyConnection,
    *,
    mass_volume: bool = False,
    area_spread: bool = False,
) -> None:
    connection.execute(DDL)
    connection.execute(
        "INSERT INTO metadata VALUES ('source_ifc_name', 'synthetic.ifc'), ('schema', 'IFC4')"
    )

    def element(step_id: int, ifc_class: str, global_id: str | None, name: str | None) -> None:
        connection.execute(
            "INSERT INTO elements VALUES (?, ?, ?, ?, ?)",
            [_token(step_id), step_id, ifc_class, global_id, name],
        )

    def attribute(
        step_id: int,
        ifc_class: str,
        name: str,
        *,
        kind: str = "string",
        text: str | None = None,
        numeric: float | None = None,
        boolean: int | None = None,
    ) -> None:
        connection.execute(
            "INSERT INTO attributes VALUES (?, ?, ?, ?, NULL, ?, ?, ?, ?)",
            [_token(step_id), step_id, ifc_class, name, kind, text, numeric, boolean],
        )

    def edge(
        source_id: int,
        source_class: str,
        attr: str,
        target_id: int,
        target_class: str,
        ordinal: str | None = None,
    ) -> None:
        connection.execute(
            "INSERT INTO relationships VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            [
                _token(source_id),
                source_id,
                source_class,
                attr,
                ordinal,
                _token(target_id),
                target_id,
                target_class,
            ],
        )

    # Project-linked units.  Step 5 is deliberately unassigned so tests catch
    # flat "first unit entity" scans that ignore IfcProject.UnitsInContext.
    element(1, "IfcProject", _guid(999), "Synthetic project")
    element(2, "IfcUnitAssignment", None, None)
    element(3, "IfcSIUnit", None, None)
    attribute(3, "IfcSIUnit", "UnitType", text="LENGTHUNIT")
    attribute(3, "IfcSIUnit", "Name", text="METRE")
    attribute(3, "IfcSIUnit", "Prefix", text="MILLI")
    element(4, "IfcSIUnit", None, None)
    attribute(4, "IfcSIUnit", "UnitType", text="AREAUNIT")
    attribute(4, "IfcSIUnit", "Name", text="SQUARE_METRE")
    element(5, "IfcSIUnit", None, None)
    attribute(5, "IfcSIUnit", "UnitType", text="LENGTHUNIT")
    attribute(5, "IfcSIUnit", "Name", text="METRE")
    edge(1, "IfcProject", "UnitsInContext", 2, "IfcUnitAssignment")
    edge(2, "IfcUnitAssignment", "Units", 3, "IfcSIUnit", "1")
    edge(2, "IfcUnitAssignment", "Units", 4, "IfcSIUnit", "2")
    if mass_volume:
        element(6, "IfcSIUnit", None, None)
        attribute(6, "IfcSIUnit", "UnitType", text="MASSUNIT")
        attribute(6, "IfcSIUnit", "Name", text="GRAM")
        attribute(6, "IfcSIUnit", "Prefix", text="KILO")
        element(7, "IfcSIUnit", None, None)
        attribute(7, "IfcSIUnit", "UnitType", text="VOLUMEUNIT")
        attribute(7, "IfcSIUnit", "Name", text="CUBIC_METRE")
        edge(2, "IfcUnitAssignment", "Units", 6, "IfcSIUnit", "3")
        edge(2, "IfcUnitAssignment", "Units", 7, "IfcSIUnit", "4")

    # Occurrences 10..15
    for index in range(N_MEMBERS):
        step_id = 10 + index
        element(step_id, IFC_CLASS, _guid(index), f"Widget-{index}")
        attribute(step_id, IFC_CLASS, "GlobalId", text=_guid(index))
        attribute(step_id, IFC_CLASS, "Name", text="Partition")
        attribute(step_id, IFC_CLASS, "Tag", text=_uuid(index))
        attribute(step_id, IFC_CLASS, "Description", kind="null", text=None)
        attribute(step_id, IFC_CLASS, "ObjectType", kind="null", text=None)

    # Two types (20 = family A, 21 = family B)
    element(20, "IfcTypeObject", None, "Family-A")
    element(21, "IfcTypeObject", None, "Family-B")
    for index in range(N_MEMBERS):
        occ = 10 + index
        rel = 30 + index
        type_id = 20 if index < 3 else 21
        element(rel, "IfcRelDefinesByType", None, None)
        edge(rel, "IfcRelDefinesByType", "RelatedObjects", occ, IFC_CLASS)
        edge(rel, "IfcRelDefinesByType", "RelatingType", type_id, "IfcTypeObject")

    # Standard pset Reference + project echo TypeCode (exact duplicates)
    # plus numeric GrossArea and uniform Status.
    next_id = 100
    for index in range(N_MEMBERS):
        occ = 10 + index
        code = "CODE-A" if index < 3 else "CODE-B"
        if area_spread:
            # de-correlate Reference from the type axis so child branches of
            # a type split keep a policy-observed variation to dispose of
            code = "CODE-A" if index % 2 == 0 else "CODE-B"
        if area_spread:
            # 24x per-member mean spread across the two type buckets — the
            # mechanical keep-gate's rejection territory
            area = 1.0 if index < 3 else 24.0
        else:
            area = 10.0 + index

        pset_std = next_id
        prop_ref = next_id + 1
        rel_std = next_id + 2
        next_id += 3
        element(pset_std, "IfcPropertySet", None, "Pset_WidgetCommon")
        attribute(pset_std, "IfcPropertySet", "Name", text="Pset_WidgetCommon")
        element(prop_ref, "IfcPropertySingleValue", None, "Reference")
        attribute(prop_ref, "IfcPropertySingleValue", "Name", text="Reference")
        attribute(prop_ref, "IfcPropertySingleValue", "NominalValue", text=code)
        element(rel_std, "IfcRelDefinesByProperties", None, None)
        edge(rel_std, "IfcRelDefinesByProperties", "RelatedObjects", occ, IFC_CLASS)
        edge(
            rel_std,
            "IfcRelDefinesByProperties",
            "RelatingPropertyDefinition",
            pset_std,
            "IfcPropertySet",
        )
        edge(pset_std, "IfcPropertySet", "HasProperties", prop_ref, "IfcPropertySingleValue", "1")

        pset_echo = next_id
        prop_echo = next_id + 1
        rel_echo = next_id + 2
        next_id += 3
        element(pset_echo, "IfcPropertySet", None, "Project_Widget")
        attribute(pset_echo, "IfcPropertySet", "Name", text="Project_Widget")
        element(prop_echo, "IfcPropertySingleValue", None, "TypeCode")
        attribute(prop_echo, "IfcPropertySingleValue", "Name", text="TypeCode")
        attribute(prop_echo, "IfcPropertySingleValue", "NominalValue", text=code)
        element(rel_echo, "IfcRelDefinesByProperties", None, None)
        edge(rel_echo, "IfcRelDefinesByProperties", "RelatedObjects", occ, IFC_CLASS)
        edge(
            rel_echo,
            "IfcRelDefinesByProperties",
            "RelatingPropertyDefinition",
            pset_echo,
            "IfcPropertySet",
        )
        edge(pset_echo, "IfcPropertySet", "HasProperties", prop_echo, "IfcPropertySingleValue", "1")

        pset_qty = next_id
        prop_area = next_id + 1
        rel_qty = next_id + 2
        next_id += 3
        element(pset_qty, "IfcPropertySet", None, "Qto_Widget")
        attribute(pset_qty, "IfcPropertySet", "Name", text="Qto_Widget")
        element(prop_area, "IfcPropertySingleValue", None, "GrossArea")
        attribute(prop_area, "IfcPropertySingleValue", "Name", text="GrossArea")
        attribute(
            prop_area,
            "IfcPropertySingleValue",
            "NominalValue",
            kind="IfcAreaMeasure",
            text=str(area),
            numeric=area,
        )
        element(rel_qty, "IfcRelDefinesByProperties", None, None)
        edge(rel_qty, "IfcRelDefinesByProperties", "RelatedObjects", occ, IFC_CLASS)
        edge(
            rel_qty,
            "IfcRelDefinesByProperties",
            "RelatingPropertyDefinition",
            pset_qty,
            "IfcPropertySet",
        )
        edge(pset_qty, "IfcPropertySet", "HasProperties", prop_area, "IfcPropertySingleValue", "1")

        pset_phase = next_id
        prop_status = next_id + 1
        rel_phase = next_id + 2
        next_id += 3
        element(pset_phase, "IfcPropertySet", None, "Pset_Phase")
        attribute(pset_phase, "IfcPropertySet", "Name", text="Pset_Phase")
        element(prop_status, "IfcPropertySingleValue", None, "Status")
        attribute(prop_status, "IfcPropertySingleValue", "Name", text="Status")
        attribute(prop_status, "IfcPropertySingleValue", "NominalValue", text="New")
        element(rel_phase, "IfcRelDefinesByProperties", None, None)
        edge(rel_phase, "IfcRelDefinesByProperties", "RelatedObjects", occ, IFC_CLASS)
        edge(
            rel_phase,
            "IfcRelDefinesByProperties",
            "RelatingPropertyDefinition",
            pset_phase,
            "IfcPropertySet",
        )
        edge(
            pset_phase,
            "IfcPropertySet",
            "HasProperties",
            prop_status,
            "IfcPropertySingleValue",
            "1",
        )

    # Material assignment on the first occurrence only.
    element(200, "IfcMaterial", None, "GenericHost")
    attribute(200, "IfcMaterial", "Name", text="GenericHost")
    element(210, "IfcRelAssociatesMaterial", None, None)
    edge(210, "IfcRelAssociatesMaterial", "RelatedObjects", 10, IFC_CLASS)
    edge(210, "IfcRelAssociatesMaterial", "RelatingMaterial", 200, "IfcMaterial")

    if mass_volume:
        # One CAD-recorded mass + volume pair per member: an assembly-stamp
        # corruption pattern (weight implies an impossible density).
        next_id = 400
        for index in range(N_MEMBERS):
            occ = 10 + index
            mass = 5000.0 + index  # kg stamp on a tiny member
            volume = 0.002 + index * 0.0001  # m3

            pset_mv = next_id
            prop_mass = next_id + 1
            prop_vol = next_id + 2
            rel_mv = next_id + 3
            next_id += 4
            element(pset_mv, "IfcPropertySet", None, "Qto_WidgetMass")
            attribute(pset_mv, "IfcPropertySet", "Name", text="Qto_WidgetMass")
            element(prop_mass, "IfcPropertySingleValue", None, "AssemblyWeight")
            attribute(prop_mass, "IfcPropertySingleValue", "Name", text="AssemblyWeight")
            attribute(
                prop_mass,
                "IfcPropertySingleValue",
                "NominalValue",
                kind="IfcMassMeasure",
                text=str(mass),
                numeric=mass,
            )
            element(prop_vol, "IfcPropertySingleValue", None, "NetVolume")
            attribute(prop_vol, "IfcPropertySingleValue", "Name", text="NetVolume")
            attribute(
                prop_vol,
                "IfcPropertySingleValue",
                "NominalValue",
                kind="IfcVolumeMeasure",
                text=str(volume),
                numeric=volume,
            )
            element(rel_mv, "IfcRelDefinesByProperties", None, None)
            edge(rel_mv, "IfcRelDefinesByProperties", "RelatedObjects", occ, IFC_CLASS)
            edge(
                rel_mv,
                "IfcRelDefinesByProperties",
                "RelatingPropertyDefinition",
                pset_mv,
                "IfcPropertySet",
            )
            edge(pset_mv, "IfcPropertySet", "HasProperties", prop_mass, "IfcPropertySingleValue", "1")
            edge(pset_mv, "IfcPropertySet", "HasProperties", prop_vol, "IfcPropertySingleValue", "2")


def write_four_table_db(
    path: Path, *, mass_volume: bool = False, area_spread: bool = False
) -> Path:
    path = Path(path)
    connection = duckdb.connect(str(path))
    try:
        seed_four_tables(connection, mass_volume=mass_volume, area_spread=area_spread)
    finally:
        connection.close()
    return path
