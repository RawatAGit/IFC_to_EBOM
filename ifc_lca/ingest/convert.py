from __future__ import annotations

import argparse
import os
import sqlite3
import subprocess
import sys
import tempfile
from pathlib import Path

import duckdb

from ifc_lca.ingest.lca_scope import apply_lca_scope_filter


ROOT = Path(__file__).resolve().parents[2]
TABLE_COLUMNS = {
    "elements": ["entity_token", "step_id", "ifc_class", "global_id", "name"],
    "attributes": [
        "entity_token",
        "step_id",
        "ifc_class",
        "attribute_name",
        "attribute_ordinal",
        "value_kind",
        "value_text",
        "numeric_value",
        "bool_value",
    ],
    "relationships": [
        "source_entity_token",
        "source_step_id",
        "source_ifc_class",
        "attribute_name",
        "attribute_ordinal",
        "target_entity_token",
        "target_step_id",
        "target_ifc_class",
    ],
    "metadata": ["key", "value"],
}


def create_duckdb_schema(connection: duckdb.DuckDBPyConnection) -> None:
    connection.execute(
        """
        CREATE TABLE elements(
            entity_token VARCHAR, step_id BIGINT, ifc_class VARCHAR,
            global_id VARCHAR, name VARCHAR
        );
        CREATE TABLE attributes(
            entity_token VARCHAR, step_id BIGINT, ifc_class VARCHAR,
            attribute_name VARCHAR, attribute_ordinal VARCHAR,
            value_kind VARCHAR, value_text VARCHAR,
            numeric_value DOUBLE, bool_value BOOLEAN
        );
        CREATE TABLE relationships(
            source_entity_token VARCHAR, source_step_id BIGINT,
            source_ifc_class VARCHAR, attribute_name VARCHAR,
            attribute_ordinal VARCHAR, target_entity_token VARCHAR,
            target_step_id BIGINT, target_ifc_class VARCHAR
        );
        CREATE TABLE metadata(key VARCHAR, value VARCHAR);
        """
    )


def import_sqlite_to_duckdb(
    sqlite_path: Path,
    output_db: Path,
    *,
    apply_lca_scope: bool = True,
) -> dict[str, int]:
    """Mirror the SQLite bridge into a four-table DuckDB.

    When ``apply_lca_scope`` is True (default), non-material IFC classes are
    removed after import via :func:`lca_scope.apply_lca_scope_filter`. This is a
    deterministic scope definition (see lca_scope.py), not a heuristic. Set it
    False only when a faithful full-model mirror is wanted for non-LCA work.
    """
    if output_db.exists():
        raise FileExistsError(f"Output already exists: {output_db}")

    source = sqlite3.connect(f"file:{sqlite_path}?mode=ro", uri=True)
    target = duckdb.connect(str(output_db))
    source_counts: dict[str, int] = {}
    copied_counts: dict[str, int] = {}
    try:
        source_tables = {
            str(row[0])
            for row in source.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
            ).fetchall()
        }
        expected_tables = set(TABLE_COLUMNS)
        if source_tables != expected_tables:
            raise ValueError(
                "SQLite bridge tables differ from expected four tables: "
                f"expected {sorted(expected_tables)}, found {sorted(source_tables)}"
            )

        create_duckdb_schema(target)
        for table, columns in TABLE_COLUMNS.items():
            available_columns = [
                str(row[1])
                for row in source.execute(f"PRAGMA table_info({table})").fetchall()
            ]
            if available_columns != columns:
                raise ValueError(
                    f"SQLite bridge table {table} columns differ: "
                    f"expected {columns}, found {available_columns}"
                )

            source_counts[table] = int(
                source.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
            )
            selected = ", ".join(f'"{column}"' for column in columns)
            target.execute(
                f"""
                INSERT INTO {table}
                SELECT {selected}
                FROM sqlite_scan(?, '{table}')
                """,
                [str(sqlite_path.resolve())],
            )
            copied_row = target.execute(f"SELECT COUNT(*) FROM {table}").fetchone()
            if copied_row is None:
                raise RuntimeError(f"Could not count copied DuckDB table {table}")
            copied_counts[table] = int(copied_row[0])

        validate_database(target, source_counts, copied_counts)

        if apply_lca_scope:
            scope_filter = apply_lca_scope_filter(target)
            if scope_filter["excluded_elements"]:
                # Recompute copied_counts so the returned dict reflects the
                # post-filter LCA-scope DB the caller will actually consume.
                copied_counts["elements"] = int(
                    target.execute("SELECT COUNT(*) FROM elements").fetchone()[0]
                )
                copied_counts["attributes"] = int(
                    target.execute("SELECT COUNT(*) FROM attributes").fetchone()[0]
                )
                copied_counts["relationships"] = int(
                    target.execute("SELECT COUNT(*) FROM relationships").fetchone()[0]
                )
                # Stash the scope breakdown on the returned dict under a stable
                # key so callers (logs, provenance) can surface it.
                copied_counts["lca_scope_filter"] = scope_filter
        target.execute("CHECKPOINT")
    except Exception:
        source.close()
        target.close()
        output_db.unlink(missing_ok=True)
        output_db.with_name(output_db.name + ".wal").unlink(missing_ok=True)
        raise
    else:
        source.close()
        target.close()
        return copied_counts


def validate_database(
    connection: duckdb.DuckDBPyConnection,
    source_counts: dict[str, int],
    copied_counts: dict[str, int],
) -> None:
    problems: list[str] = []

    target_tables = {row[0] for row in connection.execute("SHOW TABLES").fetchall()}
    if target_tables != set(TABLE_COLUMNS):
        problems.append(f"unexpected DuckDB tables: {sorted(target_tables)}")

    for table in TABLE_COLUMNS:
        count_row = connection.execute(f"SELECT COUNT(*) FROM {table}").fetchone()
        if count_row is None:
            raise RuntimeError(f"Could not count DuckDB table {table}")
        target_count = int(count_row[0])
        if source_counts[table] != copied_counts[table] or target_count != source_counts[table]:
            problems.append(
                f"row count mismatch for {table}: SQLite={source_counts[table]}, "
                f"copied={copied_counts[table]}, DuckDB={target_count}"
            )

    checks = {
        "duplicate elements.step_id": """
            SELECT COUNT(*) FROM (
                SELECT step_id FROM elements GROUP BY step_id HAVING COUNT(*) > 1
            )
        """,
        "duplicate elements.entity_token": """
            SELECT COUNT(*) FROM (
                SELECT entity_token FROM elements GROUP BY entity_token HAVING COUNT(*) > 1
            )
        """,
        "attributes with missing owner": """
            SELECT COUNT(*) FROM attributes a
            LEFT JOIN elements e ON e.step_id = a.step_id
            WHERE e.step_id IS NULL
        """,
        "attributes with inconsistent owner convenience values": """
            SELECT COUNT(*) FROM attributes a
            JOIN elements e ON e.step_id = a.step_id
            WHERE a.entity_token IS DISTINCT FROM e.entity_token
               OR a.ifc_class IS DISTINCT FROM e.ifc_class
        """,
        "relationships with missing source": """
            SELECT COUNT(*) FROM relationships r
            LEFT JOIN elements e ON e.step_id = r.source_step_id
            WHERE e.step_id IS NULL
        """,
        "relationships with inconsistent source convenience values": """
            SELECT COUNT(*) FROM relationships r
            JOIN elements e ON e.step_id = r.source_step_id
            WHERE r.source_entity_token IS DISTINCT FROM e.entity_token
               OR r.source_ifc_class IS DISTINCT FROM e.ifc_class
        """,
        "relationships with missing target": """
            SELECT COUNT(*) FROM relationships r
            LEFT JOIN elements e ON e.step_id = r.target_step_id
            WHERE e.step_id IS NULL
        """,
        "relationships with inconsistent target convenience values": """
            SELECT COUNT(*) FROM relationships r
            JOIN elements e ON e.step_id = r.target_step_id
            WHERE r.target_entity_token IS DISTINCT FROM e.entity_token
               OR r.target_ifc_class IS DISTINCT FROM e.ifc_class
        """,
    }
    for label, query in checks.items():
        count_row = connection.execute(query).fetchone()
        if count_row is None:
            raise RuntimeError(f"Completeness check returned no result: {label}")
        count = int(count_row[0])
        if count:
            problems.append(f"{label}: {count}")

    metadata = connection.execute("SELECT key, value FROM metadata").fetchall()
    metadata_keys = [row[0] for row in metadata]
    if sorted(metadata_keys) != ["ifcopenshell_version", "schema", "source_ifc_name", "source_ifc_sha256"]:
        problems.append(f"unexpected metadata keys: {metadata_keys}")

    if problems:
        raise ValueError("DuckDB completeness checks failed: " + "; ".join(problems))


def convert_ifc(
    ifc_path: Path,
    output_db: Path,
    schema_python: Path,
) -> dict[str, int]:
    if not ifc_path.is_file():
        raise FileNotFoundError(f"IFC source does not exist: {ifc_path}")
    if not schema_python.is_file():
        raise FileNotFoundError(f"Schema Python does not exist: {schema_python}")
    if output_db.exists():
        raise FileExistsError(f"Output already exists: {output_db}")

    output_db.parent.mkdir(parents=True, exist_ok=True)
    environment = dict(os.environ)
    environment["PYTHONPATH"] = str(ROOT)

    with tempfile.TemporaryDirectory(prefix=".trial4-ifc-", dir=output_db.parent) as temp_dir:
        temporary_directory = Path(temp_dir)
        sqlite_path = temporary_directory / "ifc_bridge.sqlite"
        temporary_db = temporary_directory / output_db.name
        command = [
            str(schema_python),
            "-m",
            "ifc_lca.ingest.sqlite_export",
            "--ifc",
            str(ifc_path),
            "--output-sqlite",
            str(sqlite_path),
        ]
        subprocess.run(command, check=True, cwd=ROOT, env=environment)
        counts = import_sqlite_to_duckdb(sqlite_path, temporary_db)
        if output_db.exists():
            raise FileExistsError(f"Output appeared during conversion: {output_db}")
        os.replace(temporary_db, output_db)
        return counts


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert an IFC to a faithful four-table DuckDB."
    )
    parser.add_argument("--ifc", required=True, type=Path)
    parser.add_argument("--output-db", required=True, type=Path)
    parser.add_argument("--schema-python", type=Path, default=Path(sys.executable))
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        counts = convert_ifc(
            args.ifc.resolve(),
            args.output_db.resolve(),
            # absolute, not resolve: resolve follows a venv's python link to the base interpreter, which lacks
            # the venv's packages (ifcopenshell)
            args.schema_python.absolute(),
        )
    except Exception as exc:
        print(f"Conversion failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1

    print(f"DuckDB ready: {args.output_db.resolve()}")
    print(counts)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
