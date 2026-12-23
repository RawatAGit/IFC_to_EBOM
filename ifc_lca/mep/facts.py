"""Building facts for the MEP takeoff harness (2026-10-18): every placed element of one model, its floor and the
spatial structure. Facts only: Python never decides what a storey, a system or a value means.

    o = Building(model)          # a key of ifc_lca/scout/kit.py DATABASES
    o.table             every placed element (index token) x every feature of its class (text; "ABSENT" = the
                        class has no such feature) + ifc_class, world x, y, z, x_axis, z_axis and the floor columns:
                          floor        name of the spatial element that holds the element
                          floor_class  its IFC class (IfcBuildingStorey, IfcBuilding, IfcSite, ...)
                          floor_via    direct (contained) | parent (an aggregation parent is contained) |
                                       +space (contained in a space; the floor is the space's storey) | none
                          floor_z      world z of that storey's placement
                          band         the storey level whose height band [z_i, z_i+1) holds the element's z
                          off_band     mm outside its own storey's band (0 inside, < 0 below, > 0 above)
    o.storeys()         one row per spatial element that holds elements: class, elevation attribute, placement z,
                        elements and how they are held, element z / x / y spread, share inside its own band
    o.floor_check()     the storey-quality numbers (storeys, distinct z levels, agreement of containment with the
                        height bands) and the elements far outside their storey, grouped
    o.units()           the project units (IfcUnitAssignment): a value with no unit of its own is in these
    o.measures()        per property feature: the IFC measure types of its values
    o.systems()         element token -> system (group) name; an element can be in several systems
    o.covers()          covering token -> covered element token (IfcRelCoversBldgElements); also the o.table
                        column `covers` (the token of the element a covering covers)
    o.near              the near:<segment class> (token of the nearest flow segment of that class) and
                        near:<segment class>:gap_m (gap from the element's centre to its surface, m) columns of
                        o.table (ensure_near; geometry only)
    o.shape             the geom:length_m, geom:width_m, geom:depth_m columns of o.table: the extents of each
                        element's 3D shape along its principal axes, largest first, in metres (ensure_shape; measured
                        from the IFC geometry, not stated in the model's properties)
    o.geometry          the geom:* columns of the geometry engine (ifc_lca/mep/geometry.py; ensure_geometry), measured from
                        each element's mesh and independent of its properties:
                          geom:family        straight, bend, offset, reducer, reducing_bend, tee, cross, manifold, cap,
                                             solid: the number of ports and how they lie (ports are the open ends of
                                             the shape; the IFC need hold none)
                          geom:centreline_m  length along the centre: a bend's arc; a tee's run + branches; a cap's
                                             depth; for a solid (no ports) its longest extent
                          geom:run_m, geom:branch_m   the straight-through part and the branches
                          geom:turn_deg      angle between the two run ports (0 = straight on)
                          geom:surface_m2, geom:area_length_m   surface, and surface / section perimeter: an independent
                                             length, and on any shape what a jacket's length is by material
                          geom:section       the ports' sizes in mm, "200/125" or "500x250/315"
                          geom:ports, geom:method   port count; how the length was found (rings, field, parts, ports,
                                             depth, extent)
                          geom:check         agree / differ: the two lengths compared on two-port shapes; none elsewhere
                          geom:source        own, or host: a jacket whose own shape is no clean tube takes these
                                             values from the element it covers
    o.ports(), o.joints()   every port (element, centre, direction, section) and which elements meet at a port
    o.mesh(token), o.measure(token)   one element's mesh (verts in m, triangles) and the engine's full reading of it
    o.geom              the engine's functions, to measure a shape it reads badly; o.derive registers the result
    o.rooms             when the project pack names an architectural model: column -> meaning of the columns it
                        adds to o.table: cx, cy, cz (centre of each element's shape), room:*, room1:* ... (the
                        spaces holding it, ifc_lca/mep/rooms.py), cell1:*, cell2:*, wall1:*, above:*, below:*
                        (walls, plan cells and slabs around it, ifc_lca/mep/arch.py); o.rooms_check() per level:
                        share of elements inside a footprint
    o.arch, o.cells     the architectural walls / columns / doors / windows / slabs / roofs (one row each, labels,
                        z0_m, z1_m, footprint as WKT in m) and the plan cells they enclose (one row each: storey level, area,
                        overlapping spaces, bounding walls, neighbouring cells)
    o.quality, o.quality_text()   how far those facts can be trusted here: per level the share of space area inside
                        a cell, cells no space overlaps, cells with spaces side by side; element classes with no role
                        (walls modelled as another class); the share of MEP elements in a cell / a space / a wall and
                        inside the architectural outline, and how the MEP storeys line up with the architectural levels
    o.con()             read-only DuckDB connection to the four tables
    o.kit(ifc_class)    the class kit of the CodeAct scout (heavy for big classes; load only when needed)
    o.derive(name, values, meaning)   register a column you computed (indexed by token) so rules can use it

The element table is cached as runs/kit_cache/<model>__ALL.parquet (built from the class kits when missing).
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from ifc_lca.scout import kit as _kit
from ifc_lca.scout import views as _views

FLOOR_CLASS = "IfcBuildingStorey"  # the IFC schema's floor entity; other spatial elements are reported, not dropped
SI_PREFIX = {"EXA": 1e18, "PETA": 1e15, "TERA": 1e12, "GIGA": 1e9, "MEGA": 1e6, "KILO": 1e3, "HECTO": 1e2,
             "DECA": 1e1, "DECI": 1e-1, "CENTI": 1e-2, "MILLI": 1e-3, "MICRO": 1e-6, "NANO": 1e-9, "PICO": 1e-12,
             "FEMTO": 1e-15, "ATTO": 1e-18}  # IfcSIPrefix


def connect(model: str):
    from ifc_lca.base.duckdb_engine import connect_four_tables

    return connect_four_tables(_kit.DATABASES[model], read_only=True)


def _pairs(con, rel: str, member: str, target: str) -> pd.DataFrame:
    return con.execute("""SELECT m.target_entity_token AS member, t.target_entity_token AS target
        FROM relationships m JOIN relationships t ON t.source_entity_token = m.source_entity_token
        WHERE m.source_ifc_class = ? AND m.attribute_name = ? AND t.attribute_name = ?""", [rel, member, target]).df()


def source_ifc(model: str) -> Path | None:
    """The IFC file the model's four tables were read from (metadata source_ifc_name), when it is on disk."""
    from ifc_lca.base.geometry import resolve_source_ifc

    con = connect(model)
    try:
        r = con.execute("SELECT value FROM metadata WHERE key = 'source_ifc_name'").fetchone()
    finally:
        con.close()
    return resolve_source_ifc(r[0]) if r else None


def covers(model: str) -> pd.DataFrame:
    """covering token -> covered element token (IfcRelCoversBldgElements)."""
    con = connect(model)
    try:
        p = _pairs(con, "IfcRelCoversBldgElements", "RelatedCoverings", "RelatingBuildingElement")
    finally:
        con.close()
    return pd.DataFrame({"covering": p.member, "covered": p.target})


NEAR_STEP_M = 0.25  # spacing of the points sampled along each segment's centre line for the nearest search


def near_segments(centres: pd.DataFrame, axes: pd.DataFrame, unit_m: float, k: int = 12) -> pd.DataFrame:
    """Per element and per flow-segment class: the nearest segment of that class (another element) and the gap from
    the element's centre to that segment's surface (centre-line distance minus half width, at least 0), in metres.
    ``centres``: cx, cy, cz per token (model units); ``axes``: segment_axes() (model units). Columns
    near:<class> (token) and near:<class>:gap_m. Geometry only: what an element sits on is the agent's reading."""
    from scipy.spatial import cKDTree

    out = pd.DataFrame(index=centres.index)
    q = centres[["cx", "cy", "cz"]].to_numpy(float) * unit_m
    ok = np.isfinite(q).all(1)
    for cls, g in axes.groupby("ifc_class"):
        p0 = g[["x0", "y0", "z0"]].to_numpy(float) * unit_m
        p1 = g[["x1", "y1", "z1"]].to_numpy(float) * unit_m
        half = g["half_width"].to_numpy(float) * unit_m
        n = np.maximum(np.ceil(np.linalg.norm(p1 - p0, axis=1) / NEAR_STEP_M).astype(int), 1) + 1
        seg = np.repeat(np.arange(len(g)), n)
        f = np.concatenate([np.linspace(0, 1, m) for m in n])
        pts = p0[seg] + (p1 - p0)[seg] * f[:, None]
        _, idx = cKDTree(pts).query(q[ok], k=min(k, len(pts)))
        cand = seg[np.asarray(idx).reshape(int(ok.sum()), -1)]
        a, b = p0[cand], p1[cand]
        x = q[ok][:, None, :]
        ab = b - a
        t = np.clip(((x - a) * ab).sum(-1) / np.maximum((ab * ab).sum(-1), 1e-12), 0, 1)
        gap = np.linalg.norm(x - (a + ab * t[..., None]), axis=-1) - half[cand]
        own = g.index.to_numpy()[cand] == centres.index.to_numpy()[ok][:, None]
        gap = np.where(own, np.inf, gap)  # a segment is not its own nearest
        j = gap.argmin(1)
        r = np.arange(len(j))
        tok = pd.Series(None, index=centres.index, dtype=object)
        gm = pd.Series(np.nan, index=centres.index)
        best = gap[r, j]
        fin = np.isfinite(best)
        tok[np.flatnonzero(ok)[fin]] = g.index.to_numpy()[cand[r, j]][fin]
        gm[np.flatnonzero(ok)[fin]] = np.maximum(best[fin], 0.0).round(3)
        out[f"near:{cls}"], out[f"near:{cls}:gap_m"] = tok, gm
    return out


def near_path(model: str) -> Path:
    return _kit.CACHE / f"{model}__near.parquet"


def ensure_near(model: str, table: pd.DataFrame, unit_m: float, mep_ifc: Path | None) -> Path | None:
    """Build (parent process, cached by the IFC's sha1) the near:* columns: element centres (shape, else the
    placement origin) and the centre lines of the flow segments."""
    import hashlib

    from ifc_lca.mep import arch

    if not mep_ifc or not mep_ifc.exists():
        return None
    sha = hashlib.sha1(mep_ifc.read_bytes()).hexdigest()
    p, meta = near_path(model), near_path(model).with_suffix(".json")
    if p.exists() and meta.exists() and json.loads(meta.read_text()).get("mep_sha1") == sha:
        return p
    cpq = _kit.CACHE / f"{model}__centres_{sha[:12]}.parquet"  # shared with rooms.ensure
    if not cpq.exists():
        arch.centres(mep_ifc, list(table.index), unit_m).to_parquet(cpq)
    pos = table[["x", "y", "z"]].apply(pd.to_numeric, errors="coerce").rename(columns={"x": "cx", "y": "cy", "z": "cz"})
    cen = pd.read_parquet(cpq).reindex(table.index)[["cx", "cy", "cz"]].fillna(pos)
    apq = _kit.CACHE / f"{model}__axes_{sha[:12]}.parquet"
    if not apq.exists():
        arch.segment_axes(mep_ifc, list(table.index), unit_m).to_parquet(apq)
    near_segments(cen, pd.read_parquet(apq), unit_m).to_parquet(p)
    meta.write_text(json.dumps({"mep_sha1": sha, "step_m": NEAR_STEP_M}))
    return p


SHAPE_COLUMNS = {"length_m": "geom:length_m", "width_m": "geom:width_m", "depth_m": "geom:depth_m"}


def shape_path(model: str) -> Path:
    return _kit.CACHE / f"{model}__shape.parquet"


def ensure_shape(model: str, table: pd.DataFrame, mep_ifc: Path | None) -> Path | None:
    """Build (parent process, cached by the IFC's sha1) the geom:* extent columns of every element with a mesh."""
    from ifc_lca.mep import arch

    if not mep_ifc or not mep_ifc.exists():
        return None
    sha = arch.sha1(mep_ifc)
    p, meta = shape_path(model), shape_path(model).with_suffix(".json")
    if p.exists() and meta.exists() and json.loads(meta.read_text()).get("mep_sha1") == sha:
        return p
    arch.shape_extents(mep_ifc, list(table.index)).rename(columns=SHAPE_COLUMNS).round(4).to_parquet(p)
    meta.write_text(json.dumps({"mep_sha1": sha}))
    return p


GEOMETRY_KEYS = ("family", "centreline_m", "run_m", "branch_m", "turn_deg", "surface_m2", "area_length_m", "section",
                 "method", "check", "source")


def geometry_path(model: str, part: str = "geometry") -> Path:
    return _kit.CACHE / f"{model}__{part}.parquet"


def mesh_path(model: str) -> Path:
    return _kit.CACHE / f"{model}__mesh.npz"


def save_meshes(path: Path, meshes: dict) -> None:
    """All meshes of a model in one file: agents cannot open the IFC, so this is how they reach the shapes."""
    vs, ts = [m[0] for m in meshes.values()], [m[1] for m in meshes.values()]
    np.savez_compressed(path, tokens=np.array(list(meshes)), verts=np.vstack(vs), tris=np.vstack(ts).astype(np.int32),
                        v_at=np.cumsum([0] + [len(x) for x in vs]), t_at=np.cumsum([0] + [len(x) for x in ts]))


def geometry_tables(meshes: dict, covered: dict) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """(geom:* columns per token, ports, joints) of a model's meshes; covered = covering token -> covered token."""
    from ifc_lca.mep import geometry

    read = {k: geometry.measure(v, t) for k, (v, t) in meshes.items()}
    rows, ports = {}, []
    for k, m in read.items():
        host = read.get(covered.get(k)) if k in covered else None
        s = geometry.settle_covering(m, host) if k in covered else dict(m, source="own")
        rows[k] = {f"geom:{c}": s[c] for c in GEOMETRY_KEYS} | {"geom:ports": len(m["ports"])}
        ports += [(k, p) for p in m["ports"]]
    table = pd.DataFrame.from_dict(rows, orient="index").rename_axis("token")
    pt = pd.DataFrame([dict(token=k, x=p["centre"][0], y=p["centre"][1], z=p["centre"][2], nx=p["normal"][0],
                            ny=p["normal"][1], nz=p["normal"][2], perimeter_m=p["perimeter"], shape=p["shape"],
                            width_m=p["width"], height_m=p["height"]) for k, p in ports])
    jt = pd.DataFrame(geometry.connections(ports), columns=["a", "b", "gap_m"])
    return table, pt, jt


def ensure_geometry(model: str, table: pd.DataFrame, mep_ifc: Path | None) -> Path | None:
    """Build (parent process, cached by the IFC's sha1) the geometry engine's facts and the mesh store."""
    from ifc_lca.mep import arch

    if not mep_ifc or not mep_ifc.exists():
        return None
    sha = arch.sha1(mep_ifc)
    p, meta = geometry_path(model), geometry_path(model).with_suffix(".json")
    if p.exists() and meta.exists() and json.loads(meta.read_text()).get("mep_sha1") == sha:
        return p
    meshes = arch.element_meshes(mep_ifc, list(table.index))
    cv = covers(model).drop_duplicates("covering").set_index("covering")["covered"].to_dict()
    geo, pt, jt = geometry_tables(meshes, cv)
    geo.to_parquet(p)
    pt.to_parquet(geometry_path(model, "ports"))
    jt.to_parquet(geometry_path(model, "joints"))
    save_meshes(mesh_path(model), meshes)
    meta.write_text(json.dumps({"mep_sha1": sha}))
    return p


def element_table(model: str) -> pd.DataFrame:
    """Every placed element x every feature of its class, with world placement (cached)."""
    path = _kit.CACHE / f"{model}__ALL.parquet"
    if path.exists():
        return pd.read_parquet(path)
    parts = []
    for cls in _kit.classes(model):
        k = _views.wrap(_kit.load(model, cls))
        d = k.df.copy()
        d["ifc_class"] = cls
        parts.append(d.join(k.placement()))
    t = pd.concat(parts).fillna("ABSENT")
    for c in ("x_axis", "z_axis"):
        t[c] = t[c].astype(str)
    path.parent.mkdir(parents=True, exist_ok=True)
    t.to_parquet(path)
    return t


def floors(model: str, tokens: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(per element: floor token, via) and (per spatial element: class, name, elevation, placement z).

    Order of the chain: the element's own containment; else the containment of its aggregation parent (up the
    chain); a container that is not a storey (a space, a zone) is followed up its aggregation to a storey.
    """
    con = connect(model)
    try:
        cont = _pairs(con, "IfcRelContainedInSpatialStructure", "RelatedElements", "RelatingStructure")
        agg = _pairs(con, "IfcRelAggregates", "RelatedObjects", "RelatingObject")
        spatial = con.execute("""SELECT e.entity_token AS token, e.ifc_class, e.name,
                (SELECT a.numeric_value FROM attributes a WHERE a.entity_token = e.entity_token
                   AND a.attribute_name = 'Elevation' LIMIT 1) AS elevation
            FROM elements e WHERE e.ifc_class IN ('IfcBuildingStorey', 'IfcBuilding', 'IfcSite', 'IfcSpace',
                                                   'IfcZone', 'IfcSpatialZone', 'IfcFacility', 'IfcFacilityPart')""").df()
        spatial = spatial.set_index("token")
        spatial = spatial.join(_views.world_placement(con, list(spatial.index))[["z"]].rename(columns={"z": "placement_z"}))
    finally:
        con.close()
    held = dict(zip(cont.member, cont.target))
    parent = dict(zip(agg.member, agg.target))
    cls = spatial["ifc_class"].to_dict()
    rows = []
    for t in tokens:
        via, cur, depth = "direct", t, 0
        while cur not in held and cur in parent and depth < 32:
            cur, via, depth = parent[cur], "parent", depth + 1
        c = held.get(cur)
        if c is None:
            rows.append((t, None, "none"))
            continue
        up, depth = c, 0
        while cls.get(up) != FLOOR_CLASS and up in parent and depth < 32:
            up, depth = parent[up], depth + 1
        if cls.get(up) == FLOOR_CLASS and up != c:  # held by a space or zone that belongs to a storey
            c, via = up, via + "+space"
        rows.append((t, c, via))
    return pd.DataFrame(rows, columns=["token", "floor_token", "floor_via"]).set_index("token"), spatial


class Building:
    def __init__(self, model: str, derived_dir: Path | None = None):
        self.model = model
        self.derived_dir = derived_dir
        t = element_table(model)
        for c in ("x", "y", "z"):
            t[c] = pd.to_numeric(t[c], errors="coerce")
        fl, self.spatial = floors(model, list(t.index))
        t = t.join(fl)
        sp = self.spatial
        t["floor"] = t["floor_token"].map(sp["name"]).fillna("(none)")
        t["floor_class"] = t["floor_token"].map(sp["ifc_class"]).fillna("(none)")
        t["floor_z"] = t["floor_token"].map(sp["placement_z"])
        levels = np.unique(sp.loc[sp.ifc_class == FLOOR_CLASS, "placement_z"].dropna().to_numpy())
        self.levels = levels
        z, fz = t["z"].to_numpy(float), t["floor_z"].to_numpy(float)
        if len(levels):
            band_i = np.clip(np.searchsorted(levels, z, side="right") - 1, 0, len(levels) - 1)
            name_of = (sp[sp.ifc_class == FLOOR_CLASS].dropna(subset=["placement_z"])
                       .groupby("placement_z")["name"].agg(lambda s: " = ".join(sorted(s))))
            t["band"] = [name_of.get(levels[i]) if np.isfinite(v) else None for i, v in zip(band_i, z)]
            own = np.searchsorted(levels, fz, side="left")
            top = np.where(own + 1 < len(levels), levels[np.minimum(own + 1, len(levels) - 1)], np.inf)
            off = np.where(z < fz, z - fz, np.where(z >= top, z - top, 0.0))
            t["off_band"] = np.where(np.isfinite(fz) & np.isfinite(z), off, np.nan)
        else:
            t["band"], t["off_band"] = None, np.nan
        self.table = t.drop(columns=["floor_token"])
        cv = covers(model).drop_duplicates("covering").set_index("covering")["covered"]
        self.table["covers"] = self.table.index.map(cv).astype(object)
        self.table["covers"] = self.table["covers"].where(self.table["covers"].notna(), None)
        np_ = near_path(model)
        self.near = []
        if np_.exists():  # nearest flow segment per segment class (ensure_near, built by the parent)
            nr = pd.read_parquet(np_).reindex(self.table.index)
            self.table = self.table.join(nr)
            self.near = list(nr.columns)
        sp_ = shape_path(model)
        self.shape = []
        if sp_.exists():  # extents of each element's shape (ensure_shape, built by the parent)
            sh = pd.read_parquet(sp_).reindex(self.table.index)
            self.table = self.table.join(sh)
            self.shape = list(sh.columns)
        gp_ = geometry_path(model)
        self.geometry = []
        if gp_.exists():  # the geometry engine's readings (ensure_geometry, built by the parent)
            ge = pd.read_parquet(gp_).reindex(self.table.index)
            self.table = self.table.join(ge)
            self.geometry = list(ge.columns)
        self._meshes = None
        self.rooms: dict[str, str] = {}
        self.arch = self.cells = self.quality = None
        self._floor_token = fl["floor_token"]
        self.derived: dict[str, str] = {}
        if derived_dir and (derived_dir / "derived.json").exists():
            for name, meaning in json.loads((derived_dir / "derived.json").read_text()).items():
                self.table[name] = pd.read_parquet(derived_dir / f"{name}.parquet")["value"]
                self.derived[name] = meaning

    @property
    def geom(self):
        from ifc_lca.mep import geometry

        return geometry

    def ports(self) -> pd.DataFrame:
        return pd.read_parquet(geometry_path(self.model, "ports"))

    def joints(self) -> pd.DataFrame:
        return pd.read_parquet(geometry_path(self.model, "joints"))

    def mesh(self, token: str) -> tuple[np.ndarray, np.ndarray]:
        if self._meshes is None:
            z = np.load(mesh_path(self.model))
            self._meshes = {k: z[k] for k in z.files}
            self._mesh_at = {k: i for i, k in enumerate(self._meshes["tokens"].tolist())}
        m, i = self._meshes, self._mesh_at[token]
        return m["verts"][m["v_at"][i]:m["v_at"][i + 1]], m["tris"][m["t_at"][i]:m["t_at"][i + 1]]

    def measure(self, token: str) -> dict:
        return self.geom.measure(*self.mesh(token))

    def add_rooms(self, parquet: Path, meta: Path) -> None:
        """Join the room columns built by ifc_lca/mep/rooms.py (cached by the parent process)."""
        r = pd.read_parquet(parquet)
        self.table = self.table.join(r.reindex(self.table.index))
        self.rooms = json.loads(meta.read_text())["columns"]
        for name in ("arch", "cells"):  # ifc_lca/mep/arch.py tables, next to the columns
            f = parquet.with_name(f"{self.model}__{name}.parquet")
            if f.exists():
                setattr(self, name, pd.read_parquet(f))
        q = parquet.with_name(f"{self.model}__quality.json")
        self.quality = json.loads(q.read_text()) if q.exists() else None

    def quality_text(self) -> str:
        """How far the architectural facts can be trusted on this building, in words and one row per level
        (ifc_lca/mep/arch.py quality); o.quality holds the numbers."""
        from ifc_lca.mep import arch

        return arch.quality_text(self.quality) if self.quality else "no architectural model in the project pack"

    def rooms_check(self) -> pd.DataFrame:
        from ifc_lca.mep import rooms

        return rooms.rooms_check(self.table)

    # ---------------------------------------------------------------- floors

    def storeys(self) -> pd.DataFrame:
        t = self.table.assign(floor_token=self._floor_token)
        sp = self.spatial
        g = t.groupby("floor_token")
        out = sp.loc[sp.index.intersection(g.size().index), ["ifc_class", "name", "elevation", "placement_z"]].copy()
        out["elements"] = g.size()
        out["held_as"] = g["floor_via"].agg(lambda s: dict(s.value_counts()))
        for q, lab in ((0.05, "z_p05"), (0.5, "z_p50"), (0.95, "z_p95")):
            out[lab] = g["z"].quantile(q)
        for c in ("x", "y"):
            out[f"{c}_min"], out[f"{c}_max"] = g[c].min(), g[c].max()
        out["in_own_band"] = g["off_band"].agg(lambda s: round(float((s == 0).mean()), 3) if s.notna().any() else None)
        out["same_z_as"] = [", ".join(sp.loc[(sp.placement_z == z) & (sp.index != i) & (sp.ifc_class == FLOOR_CLASS),
                                             "name"]) for i, z in zip(out.index, out.placement_z)]
        return out.sort_values("placement_z").reset_index(drop=True)

    def floor_check(self, far_mm: float = 1000.0) -> dict:
        t = self.table
        n_floor = int((self.spatial.ifc_class == FLOOR_CLASS).sum())
        has = t["off_band"].notna()
        far = t[has & (t["off_band"].abs() > far_mm)]
        return {"floor_storeys": n_floor, "distinct_storey_z": int(len(self.levels)),
                "elements": len(t), "held_by": dict(t["floor_class"].value_counts()),
                "how_held": dict(t["floor_via"].value_counts()),
                "with_height_and_floor_z": int(has.sum()),
                "inside_own_band": round(float((t.loc[has, "off_band"] == 0).mean()), 4) if has.any() else None,
                "within_300_mm": round(float((t.loc[has, "off_band"].abs() <= 300).mean()), 4) if has.any() else None,
                f"beyond_{far_mm:g}_mm": int(len(far)),
                "beyond_by_floor_and_class": {f"{a} / {b}": int(n) for (a, b), n in
                                              far.groupby(["floor", "ifc_class"]).size().sort_values(ascending=False)
                                              .head(15).items()}}

    # ---------------------------------------------------------------- relations

    def con(self):
        return connect(self.model)

    @lru_cache(maxsize=1)
    def systems(self) -> pd.DataFrame:
        con = self.con()
        try:
            p = _pairs(con, "IfcRelAssignsToGroup", "RelatedObjects", "RelatingGroup")
            names = con.execute("SELECT entity_token, name FROM elements WHERE entity_token IN (SELECT unnest(?))",
                                [sorted(set(p.target))]).df().set_index("entity_token")["name"]
        finally:
            con.close()
        return pd.DataFrame({"token": p.member, "system": p.target.map(names)})

    @lru_cache(maxsize=1)
    def covers(self) -> pd.DataFrame:
        return covers(self.model)

    @lru_cache(maxsize=1)
    def units(self) -> dict:
        """The project units (IfcUnitAssignment): unit type -> name, class and the factor of its SI prefix. A measure
        value with no unit of its own (most property values, all placements) is in these units. The prefix applies
        before any power: MILLI METRE = 0.001 m, DECI CUBIC_METRE = (0.1 m)^3."""
        con = self.con()
        try:
            d = con.execute("""SELECT r.target_entity_token AS unit, r.target_ifc_class AS cls, a.attribute_name AS k,
                    a.value_text AS v FROM relationships r JOIN attributes a ON a.entity_token = r.target_entity_token
                WHERE r.source_ifc_class = 'IfcUnitAssignment' AND r.attribute_name = 'Units'
                  AND a.attribute_name IN ('UnitType', 'Prefix', 'Name')""").df()
        finally:
            con.close()
        out = {}
        for _, g in d.groupby("unit"):
            a = dict(zip(g.k, g.v))
            if not a.get("UnitType"):
                continue
            name = " ".join(x for x in (a.get("Prefix"), a.get("Name")) if x)
            out[a["UnitType"]] = {"name": name, "class": g.cls.iloc[0],
                                  "prefix_factor": SI_PREFIX.get(a.get("Prefix"), 1.0) if a.get("Prefix") else 1.0}
        return out

    @lru_cache(maxsize=1)
    def measures(self) -> pd.DataFrame:
        """Per property feature (pset:<set>/<property>): the IFC measure types of its values and how many."""
        con = self.con()
        try:
            return con.execute("""SELECT 'pset:' || sn.value_text || '/' || pn.value_text AS feature,
                    nv.value_kind AS measure, count(*) AS n
                FROM relationships r
                JOIN attributes sn ON sn.entity_token = r.source_entity_token AND sn.attribute_name = 'Name'
                JOIN attributes pn ON pn.entity_token = r.target_entity_token AND pn.attribute_name = 'Name'
                JOIN attributes nv ON nv.entity_token = r.target_entity_token AND nv.attribute_name = 'NominalValue'
                WHERE r.source_ifc_class = 'IfcPropertySet' AND r.attribute_name = 'HasProperties'
                GROUP BY 1, 2 ORDER BY 1, 3 DESC""").df()
        finally:
            con.close()

    def kit(self, ifc_class: str):
        return _views.wrap(_kit.load(self.model, ifc_class))

    # ---------------------------------------------------------------- derived columns

    def derive(self, name: str, values, meaning: str) -> str:
        """Add a column you computed (a Series indexed by token, or a scalar) to o.table so location rules can
        test it. ``meaning`` says in words how it was made; it is saved with the values."""
        if not name.startswith("my:"):
            name = "my:" + name
        s = pd.Series(values, index=self.table.index) if np.isscalar(values) else pd.Series(values)
        s = s.reindex(self.table.index)
        self.table[name] = s.astype(object).where(s.notna(), None)
        self.derived[name] = str(meaning)
        if self.derived_dir:
            self.derived_dir.mkdir(parents=True, exist_ok=True)
            pd.DataFrame({"value": self.table[name].astype(str).where(self.table[name].notna(), None)}).to_parquet(
                self.derived_dir / f"{name}.parquet")
            (self.derived_dir / "derived.json").write_text(json.dumps(self.derived, ensure_ascii=False, indent=1))
        return f"{name}: {int(s.notna().sum())} of {len(s)} elements have a value"
