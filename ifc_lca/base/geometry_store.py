"""Persistent sidecar store for intrinsic B-rep geometry.

Rows are keyed by ``(ifc_class, entity_token)`` next to the four-table
DuckDB they were measured from, so any later run loads measured geometry
instead of re-tessellating the IFC. The three measured invariants and the
optional exposure factor are stored under their feature ids; every row
carries provenance (source IFC, extraction time, extractor version, mesh
availability) and an explicit reason when geometry is absent.

Missing geometry is recorded, never invented: a member whose mesh could
not be produced gets ``mesh_available = FALSE`` plus a machine-readable
``missing_reason``, and contributes NO numeric value to the overlay —
downstream formulas that rely on it then fail visibly as unresolved rows.

Every class also gets one row in ``geometry_class_status`` saying whether
it was measured, and if not why (``extraction_error``). A class with no
status row was never measured. Runs only read this store; measuring is a
separate step (``ifc_lca/ingest/geometry.py``), so a
run never opens the IFC and never decides on its own to measure.
"""

from __future__ import annotations

import json
import os
import threading
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

from ifc_lca.base.geometry import (
    GEOM_ALIASES,
    GEOM_IS_EXTERNAL,
    GEOM_PRINCIPAL_LENGTH,
    GEOM_SURFACE_AREA,
    GEOM_VOLUME,
    IntrinsicGeometry,
)
from ifc_lca.base.models import FeatureValue

EXTRACTOR_VERSION = "trial6-geometry-store-2"
# Version 1 measured volume against the model origin, which is wrong on open
# meshes; its volumes are not loaded (provenance says how many were dropped).
_UNTRUSTED_VOLUME_VERSIONS = frozenset({"trial6-geometry-store-1"})
_GEOM_LOCK = threading.Lock()

_TABLE_DDL = """
CREATE TABLE IF NOT EXISTS intrinsic_geometry (
    ifc_class              VARCHAR NOT NULL,
    entity_token           VARCHAR NOT NULL,
    global_id              VARCHAR,
    "geom:volume_m3"       DOUBLE,
    "geom:principal_length_m" DOUBLE,
    "geom:surface_area_m2" DOUBLE,
    "geom:is_external"     DOUBLE,
    mesh_available         BOOLEAN NOT NULL,
    missing_reason         VARCHAR,
    source_ifc             VARCHAR NOT NULL,
    extracted_at_utc       VARCHAR NOT NULL,
    extractor_version      VARCHAR NOT NULL,
    open_edges             INTEGER,
    PRIMARY KEY (ifc_class, entity_token)
)
"""

_STATUS_DDL = """
CREATE TABLE IF NOT EXISTS geometry_class_status (
    ifc_class          VARCHAR PRIMARY KEY,
    status             VARCHAR NOT NULL,
    n_members          INTEGER,
    n_mesh_available   INTEGER,
    missing_reasons    VARCHAR,
    source_ifc         VARCHAR,
    recorded_at_utc    VARCHAR NOT NULL,
    extractor_version  VARCHAR NOT NULL,
    note               VARCHAR
)
"""

# Plain statements of what each class status means, for agents and logs.
CLASS_STATUS_NOTES = {
    "measured": "the class was measured; members without a mesh carry their reason",
    "extraction_error": "measuring this class was attempted and failed; no member has geometry",
    "not_measured": "this class was never measured; no member has geometry",
    "store_missing": "no geometry store exists for this model; no member has geometry",
}

_MISSING_REASON_COLUMNS = (
    "ifc_unresolvable",
    "no_global_id",
    "mesh_extraction_failed",
)


@dataclass(frozen=True)
class GeometryRow:
    """One persisted member: measured values OR an explicit absence reason."""

    entity_token: str
    global_id: str | None
    mesh_available: bool
    missing_reason: str | None = None
    volume_m3: float | None = None
    principal_length_m: float | None = None
    surface_area_m2: float | None = None
    is_external: float | None = None
    open_edges: int | None = None


@dataclass
class GeometryLoad:
    """Overlay + provenance returned to the strategy runner.

    ``missing_by_member`` names, per member without a mesh, the recorded
    reason it has none. ``open_edges_by_member`` names members whose mesh
    is not closed (unmatched edge count); they carry no volume.
    """

    overlay: dict[str, dict[str, FeatureValue]]
    provenance: dict[str, Any]
    missing_by_member: dict[str, str] = field(default_factory=dict)
    open_edges_by_member: dict[str, int] = field(default_factory=dict)

    @property
    def available(self) -> bool:
        return bool(self.overlay)


def default_geometry_db(database: Path | str) -> Path:
    """Convention: one sidecar per four-table database under runs."""
    database = Path(database)
    repo = Path(__file__).resolve().parents[2]
    stem = database.name
    for suffix in (".four_tables.duckdb", ".duckdb"):
        if stem.endswith(suffix):
            stem = stem[: -len(suffix)]
            break
    return repo / "runs" / "geometry" / f"{stem}.geometry.duckdb"


def resolve_geometry_db(database: Path | str, explicit: Path | str | None = None) -> Path:
    """explicit argument > TRIAL6_GEOMETRY_DB env > per-database convention."""
    if explicit:
        return Path(explicit)
    env = os.environ.get("TRIAL6_GEOMETRY_DB", "").strip()
    if env:
        return Path(env)
    return default_geometry_db(database)


def row_from_measurement(
    entity_token: str,
    global_id: str | None,
    measured: IntrinsicGeometry | None,
) -> GeometryRow:
    if measured is None:
        return GeometryRow(
            entity_token=entity_token,
            global_id=global_id,
            mesh_available=False,
            missing_reason="mesh_extraction_failed",
        )
    return GeometryRow(
        entity_token=entity_token,
        global_id=global_id,
        mesh_available=True,
        volume_m3=measured.volume_m3,
        principal_length_m=measured.principal_length_m,
        surface_area_m2=measured.surface_area_m2,
        is_external=measured.is_external,
        open_edges=measured.open_edges,
    )


def rows_for_missing_tokens(
    tokens: Sequence[str],
    token_to_guid: dict[str, str],
    reason: str,
) -> list[GeometryRow]:
    """Explicit-absence rows so the store always answers for every member."""
    if reason not in _MISSING_REASON_COLUMNS:
        raise ValueError(f"unknown missing_reason: {reason!r}")
    return [
        GeometryRow(
            entity_token=token,
            global_id=token_to_guid.get(token),
            mesh_available=False,
            missing_reason=reason,
        )
        for token in tokens
    ]


def write_geometry(
    database: Path | str,
    ifc_class: str,
    rows: Sequence[GeometryRow],
    *,
    source_ifc: str,
    geometry_db: Path | str | None = None,
    extracted_at_utc: str | None = None,
) -> Path:
    """Persist one class's rows (per-class rewrite, provenance on every row)."""
    import duckdb

    from ifc_lca.base.duckdb_engine import duckdb_config

    path = resolve_geometry_db(database, geometry_db)
    path.parent.mkdir(parents=True, exist_ok=True)
    stamp = extracted_at_utc or datetime.now(timezone.utc).strftime(
        "%Y-%m-%dT%H:%M:%SZ"
    )
    with _GEOM_LOCK:
        connection = duckdb.connect(str(path), config=duckdb_config())
        try:
            connection.execute(_TABLE_DDL)
            connection.execute(
                "ALTER TABLE intrinsic_geometry ADD COLUMN IF NOT EXISTS open_edges INTEGER"
            )
            connection.execute("DELETE FROM intrinsic_geometry WHERE ifc_class = ?", [ifc_class])
            payload = [
                (
                    ifc_class,
                    row.entity_token,
                    row.global_id,
                    row.volume_m3,
                    row.principal_length_m,
                    row.surface_area_m2,
                    row.is_external,
                    row.mesh_available,
                    row.missing_reason,
                    str(source_ifc),
                    stamp,
                    EXTRACTOR_VERSION,
                    row.open_edges,
                )
                for row in rows
            ]
            connection.executemany(
                """
                INSERT INTO intrinsic_geometry (
                    ifc_class, entity_token, global_id, "geom:volume_m3",
                    "geom:principal_length_m", "geom:surface_area_m2", "geom:is_external",
                    mesh_available, missing_reason, source_ifc, extracted_at_utc,
                    extractor_version, open_edges
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                payload,
            )
            missing: dict[str, int] = {}
            for row in rows:
                if not row.mesh_available:
                    key = str(row.missing_reason or "unknown")
                    missing[key] = missing.get(key, 0) + 1
            _upsert_status(
                connection,
                ifc_class,
                status="measured",
                n_members=len(rows),
                n_mesh_available=sum(1 for row in rows if row.mesh_available),
                missing_reasons=missing,
                source_ifc=str(source_ifc),
                stamp=stamp,
            )
        finally:
            connection.close()
    return path


def _upsert_status(
    connection: Any,
    ifc_class: str,
    *,
    status: str,
    stamp: str,
    n_members: int | None = None,
    n_mesh_available: int | None = None,
    missing_reasons: dict[str, int] | None = None,
    source_ifc: str | None = None,
    note: str | None = None,
) -> None:
    connection.execute(_STATUS_DDL)
    connection.execute("DELETE FROM geometry_class_status WHERE ifc_class = ?", [ifc_class])
    connection.execute(
        "INSERT INTO geometry_class_status VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
        [
            ifc_class,
            status,
            n_members,
            n_mesh_available,
            json.dumps(missing_reasons or {}, sort_keys=True),
            source_ifc,
            stamp,
            EXTRACTOR_VERSION,
            note,
        ],
    )


def record_class_status(
    database: Path | str,
    ifc_class: str,
    *,
    status: str,
    note: str,
    geometry_db: Path | str | None = None,
) -> Path:
    """Record a class the measuring step could not measure, with the reason."""
    import duckdb

    from ifc_lca.base.duckdb_engine import duckdb_config

    if status not in CLASS_STATUS_NOTES:
        raise ValueError(f"unknown class status: {status!r}")
    path = resolve_geometry_db(database, geometry_db)
    path.parent.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    with _GEOM_LOCK:
        connection = duckdb.connect(str(path), config=duckdb_config())
        try:
            _upsert_status(connection, ifc_class, status=status, stamp=stamp, note=note[:500])
        finally:
            connection.close()
    return path


def _has_table(connection: Any, name: str) -> bool:
    return bool(
        connection.execute(
            "SELECT count(*) FROM information_schema.tables WHERE table_name = ?", [name]
        ).fetchone()[0]
    )


def class_statuses(
    database: Path | str,
    *,
    geometry_db: Path | str | None = None,
) -> dict[str, dict[str, Any]]:
    """Recorded status of every class in the store (legacy stores: inferred
    as measured for each class that has rows)."""
    import duckdb

    from ifc_lca.base.duckdb_engine import duckdb_config

    path = resolve_geometry_db(database, geometry_db)
    if not path.exists():
        return {}
    out: dict[str, dict[str, Any]] = {}
    with _GEOM_LOCK:
        connection = duckdb.connect(str(path), read_only=True, config=duckdb_config())
        try:
            if _has_table(connection, "intrinsic_geometry"):
                for cls, n, meshed in connection.execute(
                    "SELECT ifc_class, count(*), sum(CASE WHEN mesh_available THEN 1 ELSE 0 END) "
                    "FROM intrinsic_geometry GROUP BY ifc_class"
                ).fetchall():
                    out[str(cls)] = {
                        "status": "measured",
                        "n_members": int(n),
                        "n_mesh_available": int(meshed or 0),
                        "inferred_from_rows": True,
                    }
            if _has_table(connection, "geometry_class_status"):
                for cls, status, n, meshed, missing, note in connection.execute(
                    "SELECT ifc_class, status, n_members, n_mesh_available, "
                    "missing_reasons, note FROM geometry_class_status"
                ).fetchall():
                    out[str(cls)] = {
                        "status": str(status),
                        "n_members": n,
                        "n_mesh_available": meshed,
                        "missing_reasons": json.loads(missing or "{}"),
                        "note": note,
                    }
        finally:
            connection.close()
    return out


def _source_ifc_name(database: Path) -> str:
    import duckdb

    from ifc_lca.base.duckdb_engine import duckdb_config

    connection = duckdb.connect(str(database), read_only=True, config=duckdb_config())
    try:
        rows = connection.execute(
            "SELECT value FROM metadata WHERE key = 'source_ifc_name'"
        ).fetchall()
    finally:
        connection.close()
    return str(rows[0][0]) if rows else ""


def extract_and_persist(
    database: Path | str,
    ifc_class: str,
    *,
    ifc_path: Path | str | None = None,
    geometry_db: Path | str | None = None,
    compute_external: bool = False,
    model: Any = None,
) -> GeometryLoad:
    """Measure one class from its IFC and persist every member's row.

    Called by the measuring step only (never during a run). ``model`` is an
    already opened IFC, so measuring several classes opens the file once.
    Returns the
    in-memory overlay plus provenance whether or not persistence succeeds
    (a persistence failure is loud, never a silent no-geometry run).
    """
    from ifc_lca.base.geometry import (
        extract_intrinsic_geometry,
        load_token_guid_map,
        overlay_from_measurements,
        resolve_source_ifc,
    )

    database = Path(database)
    token_to_guid = load_token_guid_map(database, ifc_class)
    tokens = sorted(token_to_guid)
    if not tokens:
        return GeometryLoad(
            overlay={},
            provenance={
                "source": "unavailable",
                "store_path": str(resolve_geometry_db(database, geometry_db)),
                "ifc_class": ifc_class,
                "reason": "no members of this class in the four-table database",
            },
        )

    resolved = Path(ifc_path) if ifc_path else resolve_source_ifc(
        _source_ifc_name(database), extra_roots=[database.parent]
    )
    if resolved is None or not resolved.is_file():
        rows = rows_for_missing_tokens(tokens, token_to_guid, "ifc_unresolvable")
        try:
            write_geometry(
                database, ifc_class, rows,
                source_ifc="<unresolved>", geometry_db=geometry_db,
            )
        except Exception:
            pass  # absence rows are best-effort; the reason travels in provenance
        return GeometryLoad(
            overlay={},
            provenance={
                "source": "unavailable",
                "store_path": str(resolve_geometry_db(database, geometry_db)),
                "ifc_class": ifc_class,
                "source_ifc_name": _source_ifc_name(database),
                "reason": "source IFC could not be resolved — no geometry "
                "measured, none invented",
                "missing_reasons": {"ifc_unresolvable": len(rows)},
            },
        )

    no_guid = [token for token in tokens if not token_to_guid.get(token)]
    guid_tokens = [token for token in tokens if token_to_guid.get(token)]
    measured = extract_intrinsic_geometry(
        ifc_path=resolved,
        token_to_guid={token: token_to_guid[token] for token in guid_tokens},
        compute_external=compute_external,
        model=model,
    )
    rows: list[GeometryRow] = rows_for_missing_tokens(no_guid, token_to_guid, "no_global_id")
    meshed = 0
    for token in guid_tokens:
        record = measured.get(token)
        if record is None:
            rows.append(
                rows_for_missing_tokens([token], token_to_guid, "mesh_extraction_failed")[0]
            )
            continue
        meshed += 1
        rows.append(row_from_measurement(token, token_to_guid.get(token), record))

    missing: dict[str, int] = {}
    for row in rows:
        if not row.mesh_available and row.missing_reason:
            missing[row.missing_reason] = missing.get(row.missing_reason, 0) + 1
    provenance = {
        "source": "extracted",
        "store_path": str(resolve_geometry_db(database, geometry_db)),
        "ifc_class": ifc_class,
        "source_ifc": str(resolved),
        "n_members_in_store": len(rows),
        "n_mesh_available": meshed,
        "missing_reasons": missing,
    }
    try:
        write_geometry(
            database, ifc_class, rows,
            source_ifc=str(resolved), geometry_db=geometry_db,
        )
    except Exception as exc:  # noqa: BLE001 — persistence failure is loud, not silent
        provenance["persistence_error"] = f"{type(exc).__name__}: {exc}"[:300]
    open_edges_by_member = {
        token: record.open_edges for token, record in measured.items() if record.open_edges
    }
    provenance["n_open_meshes"] = len(open_edges_by_member)
    return GeometryLoad(
        overlay=overlay_from_measurements(measured),
        provenance=provenance,
        open_edges_by_member=open_edges_by_member,
    )


def _feature_value(numeric: float | None) -> FeatureValue:
    return FeatureValue(
        state="observed",
        value={"kind": "real", "text": None, "numeric": float(numeric), "bool": None},
        display_value=str(float(numeric)),
    )


def load_geometry(
    database: Path | str,
    ifc_class: str,
    *,
    geometry_db: Path | str | None = None,
) -> GeometryLoad:
    """Load one class's persisted overlay and its recorded status.

    Never measures. ``provenance["class_status"]`` is one of
    ``CLASS_STATUS_NOTES`` and ``provenance["status_note"]`` says what it
    means; a class with no status row and no rows reads ``not_measured``.
    """
    import duckdb

    from ifc_lca.base.duckdb_engine import duckdb_config

    path = resolve_geometry_db(database, geometry_db)
    if not path.exists():
        return GeometryLoad(
            overlay={},
            provenance={
                "source": "unavailable",
                "store_path": str(path),
                "ifc_class": ifc_class,
                "class_status": "store_missing",
                "status_note": CLASS_STATUS_NOTES["store_missing"],
                "reason": "geometry store does not exist — run "
                "ifc_lca/ingest/geometry.py",
            },
        )
    status_row = None
    with _GEOM_LOCK:
        connection = duckdb.connect(str(path), read_only=True, config=duckdb_config())
        try:
            rows = []
            if _has_table(connection, "intrinsic_geometry"):
                has_open_edges = bool(connection.execute(
                    "SELECT count(*) FROM information_schema.columns "
                    "WHERE table_name = 'intrinsic_geometry' AND column_name = 'open_edges'"
                ).fetchone()[0])
                open_edges_sql = "open_edges" if has_open_edges else "NULL"
                rows = connection.execute(
                    f"""
                    SELECT entity_token, "geom:volume_m3", "geom:principal_length_m",
                           "geom:surface_area_m2", "geom:is_external", mesh_available,
                           missing_reason, source_ifc, extracted_at_utc, extractor_version,
                           {open_edges_sql}
                    FROM intrinsic_geometry
                    WHERE ifc_class = ?
                    """,
                    [ifc_class],
                ).fetchall()
            if _has_table(connection, "geometry_class_status"):
                status_row = connection.execute(
                    "SELECT status, note FROM geometry_class_status WHERE ifc_class = ?",
                    [ifc_class],
                ).fetchone()
        except duckdb.Error as exc:
            return GeometryLoad(
                overlay={},
                provenance={
                    "source": "unavailable",
                    "store_path": str(path),
                    "ifc_class": ifc_class,
                    "class_status": "not_measured",
                    "status_note": CLASS_STATUS_NOTES["not_measured"],
                    "reason": f"geometry store could not be read: {type(exc).__name__}: {exc}"[:300],
                },
            )
        finally:
            connection.close()

    if status_row is not None:
        class_status, recorded_note = str(status_row[0]), status_row[1]
    else:
        class_status, recorded_note = ("measured" if rows else "not_measured"), None

    overlay: dict[str, dict[str, FeatureValue]] = {}
    missing_reasons: dict[str, int] = {}
    missing_by_member: dict[str, str] = {}
    open_edges_by_member: dict[str, int] = {}
    n_volumes_dropped_untrusted = 0
    n_meshed = 0
    source_ifc: str | None = None
    extracted_at: str | None = None
    extractor_version: str | None = None
    for (
        token,
        volume,
        length,
        area,
        external,
        mesh_available,
        missing_reason,
        src,
        stamp,
        version,
        open_edges,
    ) in rows:
        source_ifc = source_ifc or src
        extracted_at = extracted_at or stamp
        extractor_version = extractor_version or version
        if not mesh_available:
            key = str(missing_reason or "unknown")
            missing_reasons[key] = missing_reasons.get(key, 0) + 1
            missing_by_member[str(token)] = key
            continue
        n_meshed += 1
        if open_edges:
            open_edges_by_member[str(token)] = int(open_edges)
        if volume is not None and version in _UNTRUSTED_VOLUME_VERSIONS:
            n_volumes_dropped_untrusted += 1
        elif volume is not None:
            overlay.setdefault(GEOM_VOLUME, {})[token] = _feature_value(volume)
        if length is not None:
            overlay.setdefault(GEOM_PRINCIPAL_LENGTH, {})[token] = _feature_value(length)
        if area is not None:
            overlay.setdefault(GEOM_SURFACE_AREA, {})[token] = _feature_value(area)
        if external is not None:
            overlay.setdefault(GEOM_IS_EXTERNAL, {})[token] = _feature_value(external)

    provenance = {
        "source": "persisted" if rows else "unavailable",
        "store_path": str(path),
        "ifc_class": ifc_class,
        "class_status": class_status,
        "status_note": recorded_note or CLASS_STATUS_NOTES.get(class_status, class_status),
        "source_ifc": source_ifc,
        "extracted_at_utc": extracted_at,
        "extractor_version": extractor_version,
        "n_members_in_store": len(rows),
        "n_mesh_available": n_meshed,
        "missing_reasons": missing_reasons,
        "n_open_meshes": len(open_edges_by_member),
        "aliases": {fid: GEOM_ALIASES[fid] for fid in sorted(overlay)},
    }
    if n_volumes_dropped_untrusted:
        provenance["volumes_dropped_untrusted_extractor"] = n_volumes_dropped_untrusted
    return GeometryLoad(
        overlay=overlay,
        provenance=provenance,
        missing_by_member=missing_by_member,
        open_edges_by_member=open_edges_by_member,
    )
