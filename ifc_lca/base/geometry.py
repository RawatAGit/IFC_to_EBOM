"""Intrinsic 3D B-rep invariants from triangular meshes.

Python here is a mathematical sandbox: signed tetrahedra volume (closed
meshes only — an open surface encloses no defined volume), the
vertex covariance principal axis (oriented-bounding-box span), triangle
surface area, and optional sky-visibility ray casting. No property-set
names, no language tokens, no class-specific fallbacks, no fabricated
storey heights.

Feature ids emitted into the instance matrix:

* ``geom:volume_m3``
* ``geom:principal_length_m``
* ``geom:surface_area_m2``
* ``geom:is_external``  (sky-visibility factor in ``[0, 1]``, optional)

Meshes may be supplied directly (tests) or extracted from an IFC file
via ``ifcopenshell.geom`` keyed by GlobalId. Missing geometry is absent,
never invented.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

from ifc_lca.base.models import FeatureValue

GEOM_VOLUME = "geom:volume_m3"
GEOM_PRINCIPAL_LENGTH = "geom:principal_length_m"
GEOM_SURFACE_AREA = "geom:surface_area_m2"
GEOM_IS_EXTERNAL = "geom:is_external"

GEOM_FEATURE_IDS: tuple[str, ...] = (
    GEOM_VOLUME,
    GEOM_PRINCIPAL_LENGTH,
    GEOM_SURFACE_AREA,
    GEOM_IS_EXTERNAL,
)

GEOM_ALIASES: dict[str, str] = {
    GEOM_VOLUME: "geom_volume_m3",
    GEOM_PRINCIPAL_LENGTH: "geom_principal_length_m",
    GEOM_SURFACE_AREA: "geom_surface_area_m2",
    GEOM_IS_EXTERNAL: "geom_is_external",
}

_EPS = 1e-18


@dataclass(frozen=True)
class TriangleMesh:
    """A triangular mesh in metres, world coordinates.

    ``vertices`` is an ``(N, 3)`` sequence; ``faces`` is an ``(M, 3)``
    sequence of integer indices into ``vertices``.
    """

    vertices: tuple[tuple[float, float, float], ...]
    faces: tuple[tuple[int, int, int], ...]


@dataclass(frozen=True)
class IntrinsicGeometry:
    volume_m3: float | None  # None when the mesh is not closed
    principal_length_m: float
    surface_area_m2: float
    is_external: float | None = None
    open_edges: int = 0


def _cross(a: tuple[float, float, float], b: tuple[float, float, float]) -> tuple[float, float, float]:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def _dot(a: tuple[float, float, float], b: tuple[float, float, float]) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _sub(a: tuple[float, float, float], b: tuple[float, float, float]) -> tuple[float, float, float]:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _add(a: tuple[float, float, float], b: tuple[float, float, float]) -> tuple[float, float, float]:
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def _scale(a: tuple[float, float, float], s: float) -> tuple[float, float, float]:
    return (a[0] * s, a[1] * s, a[2] * s)


def _norm(a: tuple[float, float, float]) -> float:
    return math.sqrt(_dot(a, a))


def mesh_volume_m3(mesh: TriangleMesh) -> float:
    """Signed-tetrahedra volume via the divergence theorem.

    For each triangle ``(v0, v1, v2)``, with ``c`` the mean vertex:

        V = (1/6) | Σ  (v0 − c) · ((v1 − c) × (v2 − c)) |

    Referencing the mesh's own centre keeps world coordinates (often
    millions of metres from the origin) from cancelling in floating point.
    The result is only meaningful for a closed mesh (``mesh_open_edges``
    = 0); on an open one it depends on the reference point.
    """
    if not mesh.faces or not mesh.vertices:
        return 0.0
    c = _mean_vertex(mesh)
    verts = [_sub(v, c) for v in mesh.vertices]
    acc = 0.0
    for i, j, k in mesh.faces:
        acc += _dot(verts[i], _cross(verts[j], verts[k]))
    return abs(acc) / 6.0


def mesh_open_edges(mesh: TriangleMesh, *, weld_m: float = 1e-6) -> int:
    """Directed edges with no opposite partner, after welding coincident vertices.

    0 means the surface is closed and consistently oriented, so its volume
    is defined. Solids touching along an edge (an edge used by four faces)
    stay closed; a missing face or cap leaves unmatched edges.
    """
    index: dict[tuple[int, int, int], int] = {}
    welded = [
        index.setdefault(tuple(round(x / weld_m) for x in v), len(index))
        for v in mesh.vertices
    ]
    directed: dict[tuple[int, int], int] = {}
    for i, j, k in mesh.faces:
        a, b, c = welded[i], welded[j], welded[k]
        if a == b or b == c or a == c:
            continue
        for edge in ((a, b), (b, c), (c, a)):
            directed[edge] = directed.get(edge, 0) + 1
    unmatched = 0
    for (a, b), n in directed.items():
        back = directed.get((b, a), 0)
        if n > back:
            unmatched += n - back
    return unmatched


def mesh_surface_area_m2(mesh: TriangleMesh) -> float:
    if not mesh.faces or not mesh.vertices:
        return 0.0
    acc = 0.0
    verts = mesh.vertices
    for i, j, k in mesh.faces:
        v0, v1, v2 = verts[i], verts[j], verts[k]
        acc += _norm(_cross(_sub(v1, v0), _sub(v2, v0)))
    return acc * 0.5


def _mean_vertex(mesh: TriangleMesh) -> tuple[float, float, float]:
    n = len(mesh.vertices)
    if n == 0:
        return (0.0, 0.0, 0.0)
    sx = sy = sz = 0.0
    for x, y, z in mesh.vertices:
        sx += x
        sy += y
        sz += z
    inv = 1.0 / n
    return (sx * inv, sy * inv, sz * inv)


def _covariance(mesh: TriangleMesh) -> tuple[tuple[float, float, float], ...]:
    """3×3 vertex covariance tensor C = (1/N) Σ (v − mean)(v − mean)ᵀ."""
    mean = _mean_vertex(mesh)
    c00 = c01 = c02 = c11 = c12 = c22 = 0.0
    n = len(mesh.vertices)
    if n == 0:
        return ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
    inv = 1.0 / n
    for x, y, z in mesh.vertices:
        dx, dy, dz = x - mean[0], y - mean[1], z - mean[2]
        c00 += dx * dx
        c01 += dx * dy
        c02 += dx * dz
        c11 += dy * dy
        c12 += dy * dz
        c22 += dz * dz
    return (
        (c00 * inv, c01 * inv, c02 * inv),
        (c01 * inv, c11 * inv, c12 * inv),
        (c02 * inv, c12 * inv, c22 * inv),
    )


def _dominant_eigenvector(cov: tuple[tuple[float, float, float], ...]) -> tuple[float, float, float]:
    """Unit eigenvector of the largest eigenvalue of a 3×3 symmetric tensor."""
    try:
        import numpy as np

        matrix = np.array(cov, dtype=float)
        eigenvalues, eigenvectors = np.linalg.eigh(matrix)
        axis = eigenvectors[:, int(eigenvalues.argmax())]
        vec = (float(axis[0]), float(axis[1]), float(axis[2]))
    except Exception:
        # Power iteration fallback (no numpy, or a degenerate tensor).
        vec = (1.0, 0.0, 0.0)
        for _ in range(24):
            nxt = (
                cov[0][0] * vec[0] + cov[0][1] * vec[1] + cov[0][2] * vec[2],
                cov[1][0] * vec[0] + cov[1][1] * vec[1] + cov[1][2] * vec[2],
                cov[2][0] * vec[0] + cov[2][1] * vec[1] + cov[2][2] * vec[2],
            )
            nrm = _norm(nxt)
            if nrm <= _EPS:
                break
            vec = _scale(nxt, 1.0 / nrm)
    nrm = _norm(vec)
    if nrm <= _EPS:
        return (1.0, 0.0, 0.0)
    return _scale(vec, 1.0 / nrm)


def mesh_principal_length_m(mesh: TriangleMesh) -> float:
    """Longitudinal span along the dominant covariance eigenvector (OBB axis)."""
    if len(mesh.vertices) < 2:
        return 0.0
    axis = _dominant_eigenvector(_covariance(mesh))
    projections = [_dot(vertex, axis) for vertex in mesh.vertices]
    return max(projections) - min(projections)


def _ray_triangle(
    origin: tuple[float, float, float],
    direction: tuple[float, float, float],
    v0: tuple[float, float, float],
    v1: tuple[float, float, float],
    v2: tuple[float, float, float],
) -> float | None:
    """Möller–Trumbore. Returns the positive hit distance, or None."""
    edge1 = _sub(v1, v0)
    edge2 = _sub(v2, v0)
    pvec = _cross(direction, edge2)
    det = _dot(edge1, pvec)
    if abs(det) < _EPS:
        return None
    inv = 1.0 / det
    tvec = _sub(origin, v0)
    u = _dot(tvec, pvec) * inv
    if u < 0.0 or u > 1.0:
        return None
    qvec = _cross(tvec, edge1)
    v = _dot(direction, qvec) * inv
    if v < 0.0 or u + v > 1.0:
        return None
    t = _dot(edge2, qvec) * inv
    if t <= 1e-9:
        return None
    return t


def _hemisphere_dirs(count: int = 8) -> tuple[tuple[float, float, float], ...]:
    """Upward unit directions: zenith plus a ring. Pure geometry, no scene semantics."""
    dirs: list[tuple[float, float, float]] = [(0.0, 0.0, 1.0)]
    ring = max(0, count - 1)
    polar = math.pi / 6.0  # 30° off zenith
    cz, sz = math.cos(polar), math.sin(polar)
    for i in range(ring):
        az = 2.0 * math.pi * i / ring
        dirs.append((sz * math.cos(az), sz * math.sin(az), cz))
    return tuple(dirs)


def sky_visibility_factor(
    origin: tuple[float, float, float],
    occluders: Sequence[TriangleMesh],
    *,
    n_rays: int = 8,
    skip_mesh: TriangleMesh | None = None,
) -> float:
    """Fraction of upward rays that escape the supplied triangle soup.

    ``1.0`` = every sky ray is unobstructed (fully exposed);
    ``0.0`` = every sky ray hits some other mesh.
    """
    directions = _hemisphere_dirs(n_rays)
    if not directions:
        return 0.0
    hits = 0
    for direction in directions:
        blocked = False
        for mesh in occluders:
            if skip_mesh is not None and mesh is skip_mesh:
                continue
            verts = mesh.vertices
            for i, j, k in mesh.faces:
                if _ray_triangle(origin, direction, verts[i], verts[j], verts[k]) is not None:
                    blocked = True
                    break
            if blocked:
                break
        if blocked:
            hits += 1
    return 1.0 - (hits / len(directions))


def measure_mesh(
    mesh: TriangleMesh,
    *,
    occluders: Sequence[TriangleMesh] | None = None,
    compute_external: bool = False,
) -> IntrinsicGeometry:
    open_edges = mesh_open_edges(mesh)
    volume = mesh_volume_m3(mesh) if open_edges == 0 else None
    length = mesh_principal_length_m(mesh)
    area = mesh_surface_area_m2(mesh)
    external: float | None = None
    if compute_external and occluders is not None:
        external = sky_visibility_factor(_mean_vertex(mesh), occluders, skip_mesh=mesh)
    return IntrinsicGeometry(
        volume_m3=volume,
        principal_length_m=length,
        surface_area_m2=area,
        is_external=external,
        open_edges=open_edges,
    )


def box_mesh(
    xmin: float, xmax: float,
    ymin: float, ymax: float,
    zmin: float, zmax: float,
) -> TriangleMesh:
    """Axis-aligned box as 12 triangles. Test/helper geometry only."""
    v = (
        (xmin, ymin, zmin), (xmax, ymin, zmin), (xmax, ymax, zmin), (xmin, ymax, zmin),
        (xmin, ymin, zmax), (xmax, ymin, zmax), (xmax, ymax, zmax), (xmin, ymax, zmax),
    )
    faces = (
        (0, 2, 1), (0, 3, 2),
        (4, 5, 6), (4, 6, 7),
        (0, 1, 5), (0, 5, 4),
        (2, 3, 7), (2, 7, 6),
        (1, 2, 6), (1, 6, 5),
        (0, 4, 7), (0, 7, 3),
    )
    return TriangleMesh(vertices=v, faces=faces)


def _numeric_feature(value: float) -> FeatureValue:
    return FeatureValue(
        state="observed",
        value={"kind": "real", "text": None, "numeric": float(value), "bool": None},
        display_value=str(float(value)),
    )


def geometry_values_for_member(measured: IntrinsicGeometry) -> dict[str, FeatureValue]:
    values = {
        GEOM_PRINCIPAL_LENGTH: _numeric_feature(measured.principal_length_m),
        GEOM_SURFACE_AREA: _numeric_feature(measured.surface_area_m2),
    }
    if measured.volume_m3 is not None:
        values[GEOM_VOLUME] = _numeric_feature(measured.volume_m3)
    if measured.is_external is not None:
        values[GEOM_IS_EXTERNAL] = _numeric_feature(measured.is_external)
    return values


def overlay_from_measurements(
    by_member: dict[str, IntrinsicGeometry],
) -> dict[str, dict[str, FeatureValue]]:
    """feature_id → member → FeatureValue."""
    overlay: dict[str, dict[str, FeatureValue]] = {fid: {} for fid in GEOM_FEATURE_IDS}
    for member, measured in by_member.items():
        for feature_id, value in geometry_values_for_member(measured).items():
            overlay[feature_id][member] = value
    return {fid: members for fid, members in overlay.items() if members}


# ---------------------------------------------------------------------------
# IFC extraction (optional — tests never need this path)
# ---------------------------------------------------------------------------


def resolve_source_ifc(source_ifc_name: str, *, extra_roots: Sequence[Path] = ()) -> Path | None:
    """Locate a STEP file by basename. Search env + extra roots; never invent geometry."""
    raw = (source_ifc_name or "").strip()
    if not raw:
        return None
    direct = Path(raw)
    if direct.is_file():
        return direct.resolve()
    basename = direct.name
    roots: list[Path] = []
    env_dir = os.environ.get("TRIAL6_IFC_DIR", "").strip()
    if env_dir:
        roots.append(Path(env_dir))
    roots.extend(Path(p) for p in extra_roots)
    here = Path(__file__).resolve()
    repo = here.parents[2] if len(here.parents) >= 2 else here.parent
    for candidate in (
        repo / "data" / "ifc",
        repo / "data" / "mep",
        repo / "data",  # data/<project>/model/*.ifc
    ):
        if candidate.exists():
            roots.append(candidate)
    seen: set[Path] = set()
    for root in roots:
        try:
            resolved = root.resolve()
        except OSError:
            continue
        if resolved in seen or not resolved.exists():
            continue
        seen.add(resolved)
        hit = resolved / basename
        if hit.is_file():
            return hit
        if resolved.is_file() and resolved.name == basename:
            return resolved
        if resolved.is_dir():
            for path in resolved.rglob(basename):
                if path.is_file():
                    return path
    return None


def _mesh_from_shape(shape: Any) -> TriangleMesh | None:
    geometry = getattr(shape, "geometry", None)
    if geometry is None:
        return None
    verts_flat = list(getattr(geometry, "verts", ()) or ())
    faces_flat = list(getattr(geometry, "faces", ()) or ())
    if len(verts_flat) < 9 or len(faces_flat) < 3:
        return None
    vertices: list[tuple[float, float, float]] = []
    for i in range(0, len(verts_flat) - 2, 3):
        vertices.append((float(verts_flat[i]), float(verts_flat[i + 1]), float(verts_flat[i + 2])))
    faces: list[tuple[int, int, int]] = []
    nverts = len(vertices)
    for i in range(0, len(faces_flat) - 2, 3):
        a, b, c = int(faces_flat[i]), int(faces_flat[i + 1]), int(faces_flat[i + 2])
        if 0 <= a < nverts and 0 <= b < nverts and 0 <= c < nverts:
            faces.append((a, b, c))
    if not faces:
        return None
    return TriangleMesh(vertices=tuple(vertices), faces=tuple(faces))


def extract_meshes_by_guid(
    ifc_path: Path,
    guids: Iterable[str],
    model: Any = None,
) -> dict[str, TriangleMesh]:
    """World-coordinate triangle meshes for the requested GlobalIds.

    ``model`` is an already opened IFC; without it the file is opened here.
    """
    try:
        import ifcopenshell
        import ifcopenshell.geom
    except ImportError:
        return {}
    wanted = {g for g in guids if g}
    if not wanted:
        return {}
    if model is None:
        try:
            model = ifcopenshell.open(str(ifc_path))
        except Exception:
            return {}
    settings = ifcopenshell.geom.settings()
    try:
        settings.set(settings.USE_WORLD_COORDS, True)
    except Exception:
        try:
            settings.set("USE_WORLD_COORDS", True)
        except Exception:
            pass
    out: dict[str, TriangleMesh] = {}
    # Per-GUID create_shape — never tessellate the rest of the building.
    for guid in wanted:
        try:
            element = model.by_guid(guid)
        except Exception:
            continue
        try:
            shape = ifcopenshell.geom.create_shape(settings, element)
        except Exception:
            continue
        mesh = _mesh_from_shape(shape)
        if mesh is not None:
            out[guid] = mesh
    return out


def load_token_guid_map(
    database: Path,
    ifc_class: str,
) -> dict[str, str]:
    """entity_token → GlobalId for one class. ``ifc_class`` is a caller argument."""
    from ifc_lca.base.duckdb_engine import connect_four_tables

    connection = connect_four_tables(Path(database), read_only=True)
    try:
        rows = connection.execute(
            """
            SELECT entity_token, global_id
            FROM elements
            WHERE ifc_class = ?
            """,
            [ifc_class],
        ).fetchall()
    finally:
        connection.close()
    return {str(token): str(guid) for token, guid in rows if token and guid}


def extract_intrinsic_geometry(
    *,
    ifc_path: Path,
    token_to_guid: dict[str, str],
    compute_external: bool | None = None,
    model: Any = None,
) -> dict[str, IntrinsicGeometry]:
    """Measure every token whose GlobalId yields a mesh.

    Sky-visibility is opt-in (``TRIAL6_GEOM_EXTERNAL=1`` or the flag)
    because it needs the whole occluder soup.
    """
    if compute_external is None:
        compute_external = os.environ.get("TRIAL6_GEOM_EXTERNAL", "").strip().lower() in (
            "1", "true", "yes", "on",
        )
    meshes = extract_meshes_by_guid(ifc_path, token_to_guid.values(), model=model)
    guid_to_tokens: dict[str, list[str]] = {}
    for token, guid in token_to_guid.items():
        guid_to_tokens.setdefault(guid, []).append(token)
    occluders = list(meshes.values()) if compute_external else None
    measured: dict[str, IntrinsicGeometry] = {}
    for guid, mesh in meshes.items():
        geom = measure_mesh(mesh, occluders=occluders, compute_external=compute_external)
        for token in guid_to_tokens.get(guid, []):
            measured[token] = geom
    return measured
