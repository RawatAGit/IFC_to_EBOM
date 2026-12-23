from __future__ import annotations

import hashlib

import argparse
import importlib
import json
import math
import sqlite3
from pathlib import Path
from typing import Any


ELEMENT_COLUMNS = ("entity_token", "step_id", "ifc_class", "global_id", "name")
ATTRIBUTE_COLUMNS = (
    "entity_token",
    "step_id",
    "ifc_class",
    "attribute_name",
    "attribute_ordinal",
    "value_kind",
    "value_text",
    "numeric_value",
    "bool_value",
)
RELATIONSHIP_COLUMNS = (
    "source_entity_token",
    "source_step_id",
    "source_ifc_class",
    "attribute_name",
    "attribute_ordinal",
    "target_entity_token",
    "target_step_id",
    "target_ifc_class",
)


class SQLiteBatchWriter:
    def __init__(
        self,
        connection: sqlite3.Connection,
        table: str,
        columns: tuple[str, ...],
        batch_size: int = 50_000,
    ) -> None:
        self.connection = connection
        self.table = table
        self.columns = columns
        self.batch_size = batch_size
        self.rows: list[tuple[Any, ...]] = []
        self.count = 0

    def add(self, row: dict[str, Any]) -> None:
        self.rows.append(tuple(row.get(column) for column in self.columns))
        if len(self.rows) >= self.batch_size:
            self.flush()

    def flush(self) -> None:
        if not self.rows:
            return
        placeholders = ",".join("?" for _ in self.columns)
        self.connection.executemany(
            f"INSERT INTO {self.table} VALUES ({placeholders})",
            self.rows,
        )
        self.count += len(self.rows)
        self.rows.clear()


def create_schema(connection: sqlite3.Connection) -> None:
    connection.executescript(
        """
        CREATE TABLE elements(
            entity_token TEXT, step_id INTEGER, ifc_class TEXT, global_id TEXT, name TEXT
        );
        CREATE TABLE attributes(
            entity_token TEXT, step_id INTEGER, ifc_class TEXT, attribute_name TEXT,
            attribute_ordinal TEXT, value_kind TEXT, value_text TEXT,
            numeric_value REAL, bool_value INTEGER
        );
        CREATE TABLE relationships(
            source_entity_token TEXT, source_step_id INTEGER, source_ifc_class TEXT,
            attribute_name TEXT, attribute_ordinal TEXT, target_entity_token TEXT,
            target_step_id INTEGER, target_ifc_class TEXT
        );
        CREATE TABLE metadata(key TEXT, value TEXT);
        """
    )


def export_ifc(ifc_path: Path, sqlite_path: Path) -> dict[str, int]:
    ifcopenshell = importlib.import_module("ifcopenshell")

    model = ifcopenshell.open(str(ifc_path))
    if sqlite_path.exists():
        sqlite_path.unlink()
    sqlite_path.parent.mkdir(parents=True, exist_ok=True)

    connection = sqlite3.connect(str(sqlite_path))
    try:
        create_schema(connection)
        elements = SQLiteBatchWriter(connection, "elements", ELEMENT_COLUMNS)
        attributes = SQLiteBatchWriter(connection, "attributes", ATTRIBUTE_COLUMNS)
        relationships = SQLiteBatchWriter(connection, "relationships", RELATIONSHIP_COLUMNS)

        for entity_count, entity in enumerate(model, start=1):
            step_id = required_step_id(entity)
            ifc_class = ifc_class_of(entity)
            elements.add(
                {
                    "entity_token": f"step:{step_id}",
                    "step_id": step_id,
                    "ifc_class": ifc_class,
                    "global_id": optional_text(getattr(entity, "GlobalId", None)),
                    "name": optional_text(getattr(entity, "Name", None)),
                }
            )

            try:
                info = entity.get_info(recursive=False)
            except Exception as exc:
                raise RuntimeError(
                    f"Failed to extract step:{step_id} {ifc_class}: "
                    f"{type(exc).__name__}: {exc}"
                ) from exc

            for attribute_name, value in info.items():
                if attribute_name in {"id", "type"}:
                    continue
                try:
                    emit_value(
                        entity=entity,
                        attribute_name=str(attribute_name),
                        value=value,
                        attribute_writer=attributes,
                        relationship_writer=relationships,
                    )
                except Exception as exc:
                    raise RuntimeError(
                        f"Failed to extract step:{step_id} {ifc_class} attribute "
                        f"{attribute_name}: {type(exc).__name__}: {exc}"
                    ) from exc

            if entity_count % 100_000 == 0:
                print(f"  extracted {entity_count:,} IFC entities", flush=True)

        elements.flush()
        attributes.flush()
        relationships.flush()

        metadata_rows = [
            ("schema", model_schema_name(model)),
            ("ifcopenshell_version", ifcopenshell_version(ifcopenshell)),
            ("source_ifc_name", ifc_path.name),
            ("source_ifc_sha256", hashlib.sha256(ifc_path.read_bytes()).hexdigest()),
        ]
        connection.executemany("INSERT INTO metadata VALUES (?, ?)", metadata_rows)
        connection.commit()
        return {
            "elements": elements.count,
            "attributes": attributes.count,
            "relationships": relationships.count,
            "metadata": len(metadata_rows),
        }
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


def emit_value(
    *,
    entity: Any,
    attribute_name: str,
    value: Any,
    attribute_writer: Any,
    relationship_writer: Any,
    ordinal: str | None = None,
) -> None:
    if value is None:
        attribute_writer.add(
            attribute_row(entity, attribute_name, ordinal, "null", None)
        )
        return

    if hasattr(value, "wrappedValue"):
        wrapped = value.wrappedValue
        attribute_writer.add(
            attribute_row(
                entity,
                attribute_name,
                ordinal,
                wrapped_ifc_kind(value),
                scalar_text(wrapped),
                numeric_value=numeric_value(wrapped),
                bool_value=wrapped if isinstance(wrapped, bool) else None,
            )
        )
        return

    if is_entity_reference(value):
        relationship_writer.add(
            relationship_row(entity, attribute_name, ordinal, value)
        )
        return

    if isinstance(value, (list, tuple)):
        if not value:
            attribute_writer.add(
                attribute_row(entity, attribute_name, ordinal, "empty_list", "[]")
            )
            return
        for index, item in enumerate(value):
            item_ordinal = str(index) if ordinal is None else f"{ordinal}.{index}"
            emit_value(
                entity=entity,
                attribute_name=attribute_name,
                value=item,
                attribute_writer=attribute_writer,
                relationship_writer=relationship_writer,
                ordinal=item_ordinal,
            )
        return

    attribute_writer.add(
        attribute_row(
            entity,
            attribute_name,
            ordinal,
            type(value).__name__,
            scalar_text(value),
            numeric_value=numeric_value(value),
            bool_value=value if isinstance(value, bool) else None,
        )
    )


def attribute_row(
    entity: Any,
    attribute_name: str,
    attribute_ordinal: str | None,
    value_kind: str,
    value_text: str | None,
    numeric_value: float | None = None,
    bool_value: bool | None = None,
) -> dict[str, Any]:
    step_id = required_step_id(entity)
    return {
        "entity_token": f"step:{step_id}",
        "step_id": step_id,
        "ifc_class": ifc_class_of(entity),
        "attribute_name": attribute_name,
        "attribute_ordinal": attribute_ordinal,
        "value_kind": value_kind,
        "value_text": value_text,
        "numeric_value": numeric_value,
        "bool_value": bool_value,
    }


def relationship_row(
    entity: Any,
    attribute_name: str,
    attribute_ordinal: str | None,
    target: Any,
) -> dict[str, Any]:
    source_step_id = required_step_id(entity)
    target_step_id = required_step_id(target)
    return {
        "source_entity_token": f"step:{source_step_id}",
        "source_step_id": source_step_id,
        "source_ifc_class": ifc_class_of(entity),
        "attribute_name": attribute_name,
        "attribute_ordinal": attribute_ordinal,
        "target_entity_token": f"step:{target_step_id}",
        "target_step_id": target_step_id,
        "target_ifc_class": ifc_class_of(target),
    }


def required_step_id(entity: Any) -> int:
    try:
        step_id = int(entity.id())
    except Exception as exc:
        raise ValueError(f"IFC entity has no readable STEP id: {entity!r}") from exc
    if step_id <= 0:
        raise ValueError(f"IFC entity has non-occurrence STEP id {step_id}: {entity!r}")
    return step_id


def ifc_class_of(entity: Any) -> str:
    return str(entity.is_a())


def is_entity_reference(value: Any) -> bool:
    if not hasattr(value, "id") or not hasattr(value, "is_a"):
        return False
    try:
        return int(value.id()) > 0
    except Exception:
        return False


def wrapped_ifc_kind(value: Any) -> str:
    try:
        kind = value.is_a()
    except Exception:
        kind = None
    return str(kind) if kind else type(value).__name__


def scalar_text(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, float):
        return repr(value)
    return str(value)


def numeric_value(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    output = float(value)
    return output if math.isfinite(output) else None


def optional_text(value: Any) -> str | None:
    if value is None:
        return None
    if hasattr(value, "wrappedValue"):
        value = value.wrappedValue
    return str(value)


def model_schema_name(model: Any) -> str:
    identifiers = getattr(model, "schema_identifiers", None)
    if identifiers:
        return ",".join(str(item) for item in identifiers)
    return str(getattr(model, "schema", "unknown"))


def ifcopenshell_version(module: Any) -> str:
    return str(
        getattr(module, "__version__", None)
        or getattr(module, "version", None)
        or "unknown"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export an IFC to a temporary four-table SQLite bridge."
    )
    parser.add_argument("--ifc", required=True, type=Path)
    parser.add_argument("--output-sqlite", required=True, type=Path)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    counts = export_ifc(args.ifc.resolve(), args.output_sqlite.resolve())
    print(json.dumps(counts, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
