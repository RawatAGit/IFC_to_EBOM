#!/usr/bin/env python3
"""Measure intrinsic B-rep geometry into the sidecar store (run BEFORE a QTO run).

Deterministic (ifcopenshell meshing + pure math; zero LLM calls). This is
the only place geometry is measured: QTO runs read the store and never
open the IFC. For every member of a measured class a row is written:
measured ``geom:*`` values when a world-coordinate mesh exists, otherwise
an explicit ``missing_reason`` (``ifc_unresolvable`` / ``no_global_id`` /
``mesh_extraction_failed``). Every class gets a status row; a class whose
measuring raises is recorded as ``extraction_error`` with the error.

Classes are measured one at a time in this single process, and the IFC is
opened once for all of them, so memory remains at one open model.

    # what is measured already
    python ifc_lca/ingest/geometry.py --database DB --status
    # measure the listed classes that have no status yet
    python ifc_lca/ingest/geometry.py --database DB \\
        --ifc-class IfcPlate --ifc-class IfcReinforcingBar --only-missing
    # every class in the four-table database that has no status yet
    python ifc_lca/ingest/geometry.py --database DB --all-classes --only-missing
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from ifc_lca.base.geometry_store import (
    _source_ifc_name,
    class_statuses,
    extract_and_persist,
    record_class_status,
    resolve_geometry_db,
)


def _all_classes(database: Path) -> list[str]:
    from ifc_lca.base.duckdb_engine import connect_four_tables

    connection = connect_four_tables(database, read_only=True)
    try:
        rows = connection.execute(
            "SELECT DISTINCT ifc_class FROM elements WHERE ifc_class IS NOT NULL ORDER BY 1"
        ).fetchall()
    finally:
        connection.close()
    return [str(row[0]) for row in rows]


def _open_model(database: Path, explicit: Path | None):
    """Open the source IFC once; None when it cannot be resolved or opened."""
    from ifc_lca.base.geometry import resolve_source_ifc

    path = explicit or resolve_source_ifc(_source_ifc_name(database), extra_roots=[database.parent])
    if path is None or not Path(path).is_file():
        return None, None
    try:
        import ifcopenshell
    except ImportError:
        return path, None
    try:
        return path, ifcopenshell.open(str(path))
    except Exception:  # noqa: BLE001 — each class then records the failure itself
        return path, None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--database", type=Path, required=True)
    parser.add_argument("--ifc-class", action="append", default=[],
                        help="IFC class to measure (repeatable)")
    parser.add_argument("--all-classes", action="store_true",
                        help="every class present in the four-table database")
    parser.add_argument("--only-missing", action="store_true",
                        help="skip classes that already have a recorded status")
    parser.add_argument("--status", action="store_true",
                        help="print the recorded status of every class and exit")
    parser.add_argument("--ifc", type=Path, default=None,
                        help="explicit source IFC path (default: resolved from metadata)")
    parser.add_argument("--output", type=Path, default=None,
                        help="explicit sidecar path (default: per-database convention)")
    parser.add_argument("--compute-external", action="store_true",
                        help="also compute geom:is_external against the class mesh set "
                        "(NOT the whole building — off by default)")
    args = parser.parse_args(argv)

    if not args.database.exists():
        print(f"database not found: {args.database}", file=sys.stderr)
        return 2

    store = resolve_geometry_db(args.database, args.output)
    statuses = class_statuses(args.database, geometry_db=args.output)
    if args.status:
        present = _all_classes(args.database)
        report = {cls: statuses.get(cls, {"status": "not_measured"}) for cls in present}
        print(json.dumps({"store": str(store), "classes": report}, ensure_ascii=False, indent=1))
        return 0

    classes = list(dict.fromkeys(args.ifc_class))
    if args.all_classes:
        classes = list(dict.fromkeys(classes + _all_classes(args.database)))
    if not classes:
        parser.error("name classes with --ifc-class or use --all-classes")
    if args.only_missing:
        skipped = [cls for cls in classes if cls in statuses]
        classes = [cls for cls in classes if cls not in statuses]
        for cls in skipped:
            print(f"[geometry] {cls}: already recorded ({statuses[cls]['status']}) — skipped")
    if not classes:
        return 0

    ifc_path, model = _open_model(args.database, args.ifc)
    print(f"[geometry] source IFC: {ifc_path} ({'opened' if model is not None else 'NOT opened'})",
          flush=True)
    for ifc_class in classes:
        print(f"[geometry] measuring {ifc_class}", flush=True)
        try:
            load = extract_and_persist(
                args.database,
                ifc_class,
                ifc_path=ifc_path,
                geometry_db=args.output,
                compute_external=args.compute_external,
                model=model,
            )
        except Exception as exc:  # noqa: BLE001 — recorded, then the next class
            note = f"{type(exc).__name__}: {exc}"
            record_class_status(
                args.database, ifc_class, status="extraction_error", note=note,
                geometry_db=args.output,
            )
            print(f"[geometry] {ifc_class}: extraction_error — {note[:300]}", flush=True)
            continue
        print(json.dumps(load.provenance, ensure_ascii=False, indent=1), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
