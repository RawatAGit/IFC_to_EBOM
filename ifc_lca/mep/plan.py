"""Plan stage of the MEP takeoff harness (2026-10-23): the enclosed plan areas of a building from its architectural
IFC model(s), as a recipe an agent writes and Python executes.

Every file models walls, openings, floors and storeys its own way (walls in layer parts, partitions as proxies,
curtain walls from plates, storeys with no heights, gross-area zone spaces ...). The free-agent baseline
(runs/arch_free_20261022) showed agents find this from the file itself; this module gives them the facts and the
heavy geometry, and executes their decision. Python decides nothing about what an element is.

Facts (built once per set of IFC files in the parent process, `build`; cached in runs/kit_cache/plan_<sha12>/):
    elements    one row per IfcElement of every model (index token "<model>:<step id>"): model, class, name, type,
                attr/*, text properties (<pset>/<property>, 2..MAX_VALUES values), storey (spatial containment,
                followed up the decomposition), part_of (token of the decomposition parent) and part_of_class,
                n_parts, voids / filled_by (an opening's host and the element that fills it), fills (the opening a
                door / window fills), has_mesh, z0_m, z1_m, x0_m .. y1_m (bounding box of the world mesh), n_tris
    meshes      the world meshes (m), read with o.mesh(token)
    storeys     model, name, elevation_m (attribute), placement_z_m, elements held
    spaces      IfcSpace: model, name, long_name, storey, level_z, z0, z1, area, footprint (shapely), properties

The recipe (PlanRecipe, written by the agent): the levels (which storeys, the level height, the height to cut the
plan at), and rules (conditions on the element table) for the elements that bound areas, close openings, give an
edge to areas with an open side, and form floors / roofs. check() cuts the chosen elements at each level, takes the
areas they enclose (the holes of their union, joints < 2 x gap_m closed) and, when edge rules are given, the parts of
the edge elements' outline the bounding elements do not close (marked bounded_by = edge); labels the areas by the
level's spaces and reports how far they hold (quality facts). Nothing is adjusted to the spaces.
"""

from __future__ import annotations

import hashlib
import json
import pickle
from collections import Counter
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from ifc_lca.mep import arch
from ifc_lca.mep.location import Condition, _mask

MAX_VALUES = 50  # a text property with more distinct values than this is an identifier, not a label
GRID_M = 1e-4  # section points are snapped to this grid so neighbouring faces meet
VERSION = 1


# ---------------------------------------------------------------- facts (parent process)

def key_of(paths: list[Path]) -> str:
    h = hashlib.sha1()
    for p in sorted(paths, key=lambda q: q.name):
        h.update(arch.sha1(p).encode())
    h.update(str(VERSION).encode())
    return h.hexdigest()[:12]


def facts_dir(cache: Path, paths: list[Path]) -> Path:
    return cache / f"plan_{key_of(paths)}"


def _storey_of(e):
    import ifcopenshell.util.element as ue

    cur, depth = e, 0
    while cur is not None and depth < 16:
        c = ue.get_container(cur)
        while c is not None and not c.is_a("IfcBuildingStorey"):
            c = next((r.RelatingObject for r in getattr(c, "Decomposes", None) or []), None)
        if c is not None:
            return c.Name
        cur = next((r.RelatingObject for r in getattr(cur, "Decomposes", None) or []), None)
        depth += 1
    return None


def build(paths: list[Path], cache: Path) -> Path:
    """Element table, meshes, storeys and spaces of the IFC file(s); cached by their sha1."""
    import ifcopenshell
    import ifcopenshell.util.placement as up
    import ifcopenshell.util.unit as uu

    from ifc_lca.mep import rooms

    out = facts_dir(cache, paths)
    if (out / "meta.json").exists():
        return out
    out.mkdir(parents=True, exist_ok=True)
    rows, storeys, spaces = [], [], []
    verts, tris, spans = [], [], {}
    nv = nt = 0
    for k, path in enumerate(paths):
        f = ifcopenshell.open(str(path))
        scale = uu.calculate_unit_scale(f)
        m = path.name
        for s in f.by_type("IfcBuildingStorey"):
            held = sum(len(r.RelatedElements) for r in s.ContainsElements or [])
            storeys.append({"model": m, "name": s.Name, "elevation_m": float(s.Elevation) * scale
                            if s.Elevation is not None else None,
                            "placement_z_m": float(up.get_local_placement(s.ObjectPlacement)[2, 3]) * scale,
                            "elements_held": held})
        for e in f.by_type("IfcElement"):
            r = {"token": f"{k}:{e.id()}", "model": m, **arch._labels(e), "storey": _storey_of(e)}
            parent = next((x.RelatingObject for x in getattr(e, "Decomposes", None) or []), None)
            r["part_of"] = f"{k}:{parent.id()}" if parent is not None and parent.is_a("IfcElement") else None
            r["part_of_class"] = parent.is_a() if parent is not None else None
            r["n_parts"] = sum(len(x.RelatedObjects) for x in getattr(e, "IsDecomposedBy", None) or [])
            if e.is_a("IfcOpeningElement"):
                host = next((x.RelatingBuildingElement for x in e.VoidsElements or []), None)
                fill = next((x.RelatedBuildingElement for x in e.HasFillings or []), None)
                r["voids"] = f"{k}:{host.id()}" if host else None
                r["filled_by"] = f"{k}:{fill.id()}" if fill else None
                r["filled_by_class"] = fill.is_a() if fill else None
            fills = next((x.RelatingOpeningElement for x in getattr(e, "FillsVoids", None) or []), None)
            r["fills"] = f"{k}:{fills.id()}" if fills else None
            rows.append(r)
        for e, v, t in arch._iterate(f, list(f.by_type("IfcElement"))):
            tok = f"{k}:{e.id()}"
            if tok in spans:
                continue
            spans[tok] = (nv, nv + len(v), nt, nt + len(t))
            verts.append(v.astype(np.float32))
            tris.append(t.astype(np.int32))
            nv, nt = nv + len(v), nt + len(t)
        sp = rooms.spaces(path)
        if len(sp):
            spaces.append(sp.assign(model=m))
    d = pd.DataFrame(rows).set_index("token")
    d["part_of"] = d["part_of"].where(d["part_of"].isin(d.index), None)
    lab = [c for c in d.columns if "/" in c]
    keep = [c for c in lab if 2 <= d[c].nunique(dropna=True) <= MAX_VALUES]
    d = d.drop(columns=[c for c in lab if c not in keep])
    V = np.vstack(verts) if verts else np.zeros((0, 3), np.float32)
    T = np.vstack(tris) if tris else np.zeros((0, 3), np.int32)
    sp_tok = list(spans)
    s = np.array([spans[t] for t in sp_tok], dtype=np.int64).reshape(-1, 4)
    geo = pd.DataFrame(index=sp_tok)
    geo["has_mesh"] = True
    lo = [V[a:b].min(0) if b > a else [np.nan] * 3 for a, b, _, _ in s]
    hi = [V[a:b].max(0) if b > a else [np.nan] * 3 for a, b, _, _ in s]
    lo, hi = np.array(lo, float).reshape(-1, 3), np.array(hi, float).reshape(-1, 3)
    geo["x0_m"], geo["y0_m"], geo["z0_m"] = lo[:, 0], lo[:, 1], lo[:, 2]
    geo["x1_m"], geo["y1_m"], geo["z1_m"] = hi[:, 0], hi[:, 1], hi[:, 2]
    geo["n_tris"] = s[:, 3] - s[:, 2]
    d = d.join(geo.round(4))
    d["has_mesh"] = d["has_mesh"].fillna(False).astype(bool)
    rooms._store(d).to_parquet(out / "elements.parquet")
    np.save(out / "verts.npy", V)
    np.save(out / "tris.npy", T)
    pd.DataFrame(s, index=sp_tok, columns=["v0", "v1", "t0", "t1"]).to_parquet(out / "mesh_index.parquet")
    pd.DataFrame(storeys).to_parquet(out / "storeys.parquet")
    sp = pd.concat(spaces, ignore_index=True) if spaces else pd.DataFrame()
    if len(sp):
        sp["enclosing"] = pd.concat([arch.enclosing(g) for _, g in sp.groupby(sp.level_z.round(3))])
    (out / "spaces.pkl").write_bytes(pickle.dumps(sp))
    meta = {"files": [p.name for p in paths], "sha1": [arch.sha1(p) for p in paths], "version": VERSION,
            "elements": len(d), "with_mesh": int(d.has_mesh.sum()), "spaces": len(sp), "storeys": len(storeys)}
    (out / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1))
    return out


# ---------------------------------------------------------------- geometry

def section(v: np.ndarray, t: np.ndarray, z: float, grid: float = GRID_M):
    """Cross-section of a triangle mesh at height z (world XY, m): segments of the triangles the plane crosses,
    snapped to the grid, polygonized; a face is kept when an odd number of segments lies to its right (inside a
    closed mesh). None when the plane misses the mesh or the segments enclose nothing (an open mesh)."""
    import shapely

    P = np.asarray(v, float)[np.asarray(t)]
    d = P[:, :, 2] - z
    s = d > 0
    cross = s.any(1) & ~s.all(1)
    if not cross.any():
        return None
    P, d, s = P[cross], d[cross], s[cross]
    segs = []
    for a, b in ((0, 1), (1, 2), (2, 0)):
        m = s[:, a] != s[:, b]
        u = (d[:, a] / np.where(m, d[:, a] - d[:, b], 1))[:, None]
        segs.append(np.where(m[:, None], P[:, a, :2] + u * (P[:, b, :2] - P[:, a, :2]), np.nan))
    pts = np.stack(segs, 1)  # (n, 3 edges, 2)
    ok = ~np.isnan(pts[:, :, 0])
    two = ok.sum(1) == 2
    seg = np.array([p[o] for p, o in zip(pts[two], ok[two])]).reshape(-1, 2, 2)
    seg = np.round(seg / grid) * grid
    seg = seg[np.any(seg[:, 0] != seg[:, 1], axis=1)]
    if not len(seg):
        return None
    lines = shapely.linestrings(seg)
    faces = list(shapely.get_parts(shapely.polygonize(shapely.get_parts(shapely.union_all(lines)))))
    if not faces:
        return None
    y1, y2, x1, x2 = seg[:, 0, 1], seg[:, 1, 1], seg[:, 0, 0], seg[:, 1, 0]
    keep = []
    for fc in faces:
        p = fc.representative_point()
        m = (y1 > p.y) != (y2 > p.y)
        xi = x1 + (p.y - y1) * (x2 - x1) / np.where(y2 == y1, 1, y2 - y1)
        if np.sum(m & (xi > p.x)) % 2 == 1:
            keep.append(fc)
    return shapely.union_all(keep) if keep else None


class Facts:
    """The plan facts in the agent's session: o.elements, o.storeys, o.spaces, o.meta; o.mesh(token) -> (verts,
    tris) in m; o.section(tokens, z) and o.footprint(tokens) -> {token: shapely geometry} (cached)."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.meta = json.loads((self.path / "meta.json").read_text())
        self.elements = pd.read_parquet(self.path / "elements.parquet")
        self.storeys = pd.read_parquet(self.path / "storeys.parquet")
        self.spaces = pickle.loads((self.path / "spaces.pkl").read_bytes())
        self._V = np.load(self.path / "verts.npy", mmap_mode="r")
        self._T = np.load(self.path / "tris.npy", mmap_mode="r")
        self._ix = pd.read_parquet(self.path / "mesh_index.parquet")
        self._sec: dict = {}
        self._fp: dict = {}

    def mesh(self, token: str) -> tuple[np.ndarray, np.ndarray]:
        if token not in self._ix.index:
            return np.zeros((0, 3)), np.zeros((0, 3), int)
        v0, v1, t0, t1 = self._ix.loc[token]
        return np.asarray(self._V[v0:v1], float), np.asarray(self._T[t0:t1], int)

    def section(self, tokens, z: float) -> dict:
        out = {}
        for tok in tokens:
            k = (tok, round(float(z), 4))
            if k not in self._sec:
                v, t = self.mesh(tok)
                try:
                    self._sec[k] = section(v, t, z) if len(t) else None
                except Exception:  # noqa: BLE001 - a degenerate mesh has no section
                    self._sec[k] = None
            out[tok] = self._sec[k]
        return out

    def footprint(self, tokens) -> dict:
        out = {}
        for tok in tokens:
            if tok not in self._fp:
                v, t = self.mesh(tok)
                self._fp[tok] = arch.footprint(v, t) if len(t) else None
            out[tok] = self._fp[tok]
        return out


# ---------------------------------------------------------------- the recipe

class _M(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Select(_M):
    rule_id: str
    where: list[Condition] = Field(description="all must hold, on the columns of o.elements; [] = every element")
    shape: Literal["section", "footprint"] = Field(
        "section", description="section = the element's cross-section at the level's cut height (falls back to its "
                               "plan footprint when the mesh gives no section, counted); footprint = its whole plan "
                               "projection")
    note: str = ""


class Level(_M):
    name: str = Field(description="the level's name (the storeys it covers, joined with ' = ', or your own)")
    storeys: list[str] = Field(description="the storeys of o.storeys this level stands for ([] when none fits)")
    z_m: float = Field(description="the level's floor height (m, world z)")
    cut_z_m: float = Field(description="the height the plan is cut at (m, world z)")
    top_z_m: float | None = Field(None, description=(
        "elements up to this height belong to the level (default: the next level's z; the highest level: no "
        "limit). Every height where elements of the services model can sit needs a level, also one with no "
        "areas (a roof): an element above the highest level's top has no level"))
    note: str = ""


class Skip(_M):
    storey: str
    reason: str


class PlanRecipe(_M):
    levels: list[Level]
    skip: list[Skip] = Field(default_factory=list, description="storeys of o.storeys with no level, and why")
    bound: list[Select] = Field(description="elements that bound areas (walls, partitions, columns ...): cut at each "
                                            "level where their z-range holds the cut height")
    close: list[Select] = Field(default_factory=list, description="elements that close openings in them (doors, "
                                                                 "windows, filled openings ...), counted as closed")
    edge: list[Select] = Field(default_factory=list, description=(
        "optional: elements whose plan outline bounds areas the bounding elements leave open (floor plates under "
        "a hall with an open side); an edge element serves the level whose height its top lies within edge_band_m "
        "of; the areas it adds are marked bounded_by = edge"))
    decks: list[Select] = Field(default_factory=list, description="floors and roofs (for what is above and below)")
    gap_m: float = Field(0.05, ge=0, le=0.3, description="joints narrower than 2 x gap_m are closed")
    min_area_m2: float = Field(0.05, ge=0, description="smaller areas are dropped (counted)")
    edge_band_m: float = Field(0.6, ge=0, le=3)
    spaces_by: Literal["storey", "height"] = Field(
        "storey", description="which spaces label a level's areas: those of its storeys, or those whose height "
                              "range holds its cut height")


def select(t: pd.DataFrame, rules: list[Select]) -> pd.DataFrame:
    """token -> rule_id, shape of the first rule each element matches (rules are a union, first match names it)."""
    rid = pd.Series(None, index=t.index, dtype=object)
    shp = pd.Series(None, index=t.index, dtype=object)
    for r in rules:
        m = np.ones(len(t), bool)
        for c in r.where:
            m &= _mask(t, c)
        new = m & rid.isna().to_numpy()
        rid[new], shp[new] = r.rule_id, r.shape
    return pd.DataFrame({"rule_id": rid, "shape": shp}).dropna()


def _geoms(o: Facts, sel: pd.DataFrame, z: float, stats: Counter) -> list:
    out = []
    sec = o.section([t for t, s in zip(sel.index, sel["shape"]) if s == "section"], z)
    fps = o.footprint([t for t, s in zip(sel.index, sel["shape"]) if s == "footprint" or sec.get(t) is None])
    for tok, rid, shp in zip(sel.index, sel.rule_id, sel["shape"]):
        g = sec.get(tok) if shp == "section" else fps.get(tok)
        if shp == "section" and g is None:
            g = fps.get(tok)
            stats[f"{rid}: no section, footprint used"] += 1
        if g is not None and not g.is_empty:
            out.append(g)
            stats[f"{rid}: cut"] += 1
        else:
            stats[f"{rid}: no shape"] += 1
    return out


def level_cells(o: Facts, rec: PlanRecipe, lev: Level, chosen: dict, stats: Counter) -> list[dict]:
    """The areas of one level: holes of the union of the bounding and closing elements cut at the level, plus the
    parts of the edge elements' outline they leave open."""
    import shapely
    from shapely.geometry import Polygon
    from shapely.ops import unary_union
    from shapely.strtree import STRtree

    t = o.elements
    z = lev.cut_z_m
    spans = (pd.to_numeric(t.z0_m, errors="coerce") < z) & (pd.to_numeric(t.z1_m, errors="coerce") > z)
    walls = [g for role in ("bound", "close") for g in _geoms(o, chosen[role][chosen[role].index.isin(t.index[spans])],
                                                             z, stats)]
    out = []
    if walls:
        solid = unary_union(walls).buffer(rec.gap_m, join_style="mitre").buffer(-rec.gap_m, join_style="mitre")
    else:
        solid = Polygon()
    polys = list(getattr(solid, "geoms", [solid])) if not solid.is_empty else []
    filled = [Polygon(p.exterior) for p in polys]
    holes = []
    if filled:
        ft = STRtree(filled)
        for i, p in enumerate(polys):
            for r in p.interiors:
                h = Polygon(r)
                inner = [filled[j] for j in ft.query(h, predicate="contains_properly") if j != i]
                holes.append(h.difference(unary_union(inner)) if inner else h)
    for h in holes:
        out.append({"geom": h, "bounded_by": "walls"})
    if len(chosen["edge"]):
        top = pd.to_numeric(t.z1_m, errors="coerce")
        near = chosen["edge"][chosen["edge"].index.isin(t.index[(top <= z) & (top >= lev.z_m - rec.edge_band_m)])]
        fp = [g for g in o.footprint(near.index).values() if g is not None and not g.is_empty]
        stats["edge elements"] += len(fp)
        if fp:
            dom = unary_union(fp)
            rest = dom.difference(solid).difference(unary_union([h for h in holes]) if holes else Polygon())
            for g in shapely.get_parts(rest):
                if g.geom_type == "Polygon":
                    out.append({"geom": g, "bounded_by": "edge"})
    small = [c for c in out if c["geom"].area < rec.min_area_m2]
    stats["areas below min_area"] += len(small)
    out = [c for c in out if c["geom"].area >= rec.min_area_m2]
    near = solid.buffer(2 * rec.gap_m + 0.02) if not solid.is_empty else None
    if len(chosen["decks"]):
        top = pd.to_numeric(t.z1_m, errors="coerce")
        dk = chosen["decks"][chosen["decks"].index.isin(t.index[(top <= z) & (top >= lev.z_m - rec.edge_band_m)])]
        floor = unary_union([g for g in o.footprint(dk.index).values() if g is not None and not g.is_empty])
    else:
        floor = None
    for c in out:  # facts about each area: how much of its outline the elements close, how much floor is under it
        g = c["geom"]
        ring = g.boundary
        c["walled_share"] = round(ring.intersection(near).length / ring.length, 3) if near is not None and ring.length else 0.0
        c["floor_share"] = round(g.intersection(floor).area / g.area, 3) if floor is not None and not floor.is_empty else None
    return out


def _label(cells: pd.DataFrame, sp: pd.DataFrame | None) -> pd.DataFrame:
    from shapely.strtree import STRtree

    cells["spaces"], cells["space_share"], cells["main_space"] = "", 0.0, None
    cells["n_side_by_side"], cells["side_by_side"], cells["side_by_side_across"] = 0, "", False
    if sp is None or not len(sp) or not len(cells):
        return cells
    tree = STRtree(list(sp.footprint))
    from shapely.ops import unary_union

    for i, h in zip(cells.index, cells.geom):
        js = tree.query(h)
        if not len(js):
            continue
        hit = sp.iloc[js].assign(ov=[sp.footprint.iloc[j].intersection(h).area for j in js])
        hit = hit[hit.ov > 0.01 * h.area].sort_values("area")
        if hit.empty:
            continue
        cells.at[i, "spaces"] = "; ".join(f"{r['name']} {r.get('long_name') or ''} {r.ov / h.area:.0%}".replace("  ", " ")
                                          for _, r in hit.iterrows())
        cells.at[i, "space_share"] = round(unary_union(list(hit.footprint)).intersection(h).area / h.area, 3)
        half = hit[hit.ov >= 0.5 * h.area]
        main = half.iloc[0] if len(half) else hit.sort_values("ov").iloc[-1]
        cells.at[i, "main_space"] = f"{main['name']} {main.get('long_name') or ''}".strip()
        side = arch._side_by_side(h, hit)
        cells.at[i, "n_side_by_side"] = len(side)
        cells.at[i, "side_by_side"] = "; ".join(f"{n} {ln or ''}".strip() + (f" (in {en})" if en else "")
                                                for n, ln, en in side)
        cells.at[i, "side_by_side_across"] = len(side) >= 2 and len({en for *_, en in side}) >= 2
    return cells


def _leaf(sp: pd.DataFrame) -> pd.DataFrame:
    """Spaces enclosing no other space (rooms, not outlines or gross-area zones)."""
    from shapely.strtree import STRtree

    parent = set()
    for _, g in sp.groupby(sp.level_z.round(3)):
        tree, fps, ar, idx = STRtree(list(g.footprint)), list(g.footprint), g.area.to_numpy(), g.index.to_numpy()
        for k, fp in enumerate(fps):
            js = [j for j in tree.query(fp) if ar[j] > ar[k] and fps[j].intersection(fp).area >= 0.9 * fp.area]
            if js:
                parent.add(idx[min(js, key=lambda j: ar[j])])
    return sp[~sp.index.isin(parent)]


def level_spaces(o: Facts, rec: PlanRecipe, lev: Level) -> pd.DataFrame | None:
    sp = o.spaces
    if sp is None or not len(sp):
        return None
    if rec.spaces_by == "storey":
        return sp[sp.storey.isin(lev.storeys)]
    return sp[(sp.z0 <= lev.cut_z_m) & (sp.z1 >= lev.cut_z_m)]


def level_quality(cells: pd.DataFrame, sp: pd.DataFrame | None) -> dict:
    from shapely.ops import unary_union
    from shapely.strtree import STRtree

    q = {"areas": len(cells), "area_m2": round(float(cells.area_m2.sum()), 1) if len(cells) else 0.0,
         "edge_area_m2": round(float(cells.loc[cells.bounded_by == "edge", "area_m2"].sum()), 1) if len(cells) else 0.0}
    if len(cells):
        ws = pd.to_numeric(cells.walled_share, errors="coerce")
        fs = pd.to_numeric(cells.floor_share, errors="coerce")
        q["edge_areas_mostly_unwalled_m2"] = round(float(cells.loc[(cells.bounded_by == "edge") & (ws < 0.5),
                                                                   "area_m2"].sum()), 1)
        q["areas_no_floor_under_m2"] = round(float(cells.loc[fs < 0.5, "area_m2"].sum()), 1) if fs.notna().any() else None
    if len(cells):
        bare = cells[cells.space_share == 0]
        q["areas_no_space"], q["areas_no_space_m2"] = len(bare), round(float(bare.area_m2.sum()), 1)
        ac = cells[cells.side_by_side_across.astype(bool)]
        q["areas_joining_outlines"], q["areas_joining_outlines_m2"] = len(ac), round(float(ac.area_m2.sum()), 1)
    if sp is None or not len(sp):
        q["spaces"] = 0
        return q
    lf = _leaf(sp)
    q["spaces"], q["room_spaces"], q["room_space_m2"] = len(sp), len(lf), round(float(lf.area.sum()), 1)
    if not len(cells) or not len(lf):
        q["room_space_in_areas"] = 0.0
        return q
    cu = unary_union(list(cells.geom))
    inside = np.array([f.intersection(cu).area for f in lf.footprint])
    q["room_space_in_areas"] = round(float(inside.sum() / lf.area.sum()), 3)
    tree = STRtree(list(cells.geom))
    split = sum(sum(cells.geom.iloc[j].intersection(fp).area >= 0.2 * fp.area for j in tree.query(fp)) >= 2
                for fp in lf.footprint)
    q["room_spaces_split"] = int(split)
    share = inside / lf.area.to_numpy()
    miss = lf.assign(share=share, missing=lf.area.to_numpy() - inside).sort_values("missing", ascending=False)
    q["largest_uncovered"] = [f"{r['name']} {r.get('long_name') or ''} ({r.area:.0f} m2, {r.share:.0%} in areas)"
                              .replace("  ", " ") for _, r in miss.head(5).iterrows() if r.share < 0.9]
    return q


def check(o: Facts, recipe, out_dir: Path) -> dict:
    """Validate a PlanRecipe, execute it on every level and write cells.parquet, cells.csv, check.json."""
    out_dir.mkdir(parents=True, exist_ok=True)
    raw = json.loads(json.dumps(recipe.model_dump() if hasattr(recipe, "model_dump") else recipe, default=str))
    (out_dir / "recipe.json").write_text(json.dumps(raw, ensure_ascii=False, indent=1))
    try:
        rec = PlanRecipe.model_validate(raw)
    except ValidationError as exc:
        return _write(out_dir, {"ok": False, "problems": [f"schema: {e['loc']}: {e['msg']}" for e in exc.errors()[:12]]})
    t = o.elements
    problems = []
    rules = [r for g in (rec.bound, rec.close, rec.edge, rec.decks) for r in g]
    cols = {c.column for r in rules for c in r.where}
    if cols - set(t.columns):
        problems.append(f"unknown columns {sorted(cols - set(t.columns))[:8]} (columns of o.elements)")
    ids = [r.rule_id for r in rules]
    if len(set(ids)) < len(ids):
        problems.append("rule_id values repeat")
    names = set(o.storeys.name.astype(str))
    given = {s for lv in rec.levels for s in lv.storeys} | {s.storey for s in rec.skip}
    if names - given:
        problems.append(f"storeys in no level and not skipped: {sorted(names - given)[:10]}")
    if given - names:
        problems.append(f"storeys not in o.storeys: {sorted(given - names)[:10]}")
    if not rec.levels:
        problems.append("no level")
    if not rec.bound:
        problems.append("no bound rule")
    if problems:
        return _write(out_dir, {"ok": False, "problems": problems})
    chosen = {k: select(t, getattr(rec, k)) for k in ("bound", "close", "edge", "decks")}
    roles = pd.concat([v.assign(role=k) for k, v in chosen.items()])
    twice = roles.index[roles.index.duplicated()].unique()
    stats: Counter = Counter()
    frames, per_level = [], {}
    for lev in rec.levels:
        st: Counter = Counter()
        cs = level_cells(o, rec, lev, chosen, st)
        c = pd.DataFrame({"geom": [x["geom"] for x in cs], "bounded_by": [x["bounded_by"] for x in cs],
                          "walled_share": [x.get("walled_share") for x in cs],
                          "floor_share": [x.get("floor_share") for x in cs]})
        c["level"], c["storey"], c["level_z_m"], c["cut_z_m"] = lev.name, " = ".join(lev.storeys) or lev.name, \
            lev.z_m, lev.cut_z_m
        c["area_m2"] = c.geom.map(lambda g: round(g.area, 3))
        sp = level_spaces(o, rec, lev)
        c = _label(c, sp)
        own = chosen["bound"][chosen["bound"].index.isin(t.index[t.storey.isin(lev.storeys)])]
        held = ((pd.to_numeric(t.z0_m, errors="coerce") < lev.cut_z_m) & (pd.to_numeric(t.z1_m, errors="coerce")
                                                                           > lev.cut_z_m)).reindex(own.index)
        per_level[lev.name] = {**level_quality(c, sp), "z_m": lev.z_m, "cut_z_m": lev.cut_z_m,
                               "own_bounding_cut": f"{int(held.sum())} of {len(own)}",
                               "cut": {k: v for k, v in st.items()}}
        stats.update(st)
        frames.append(c)
    cells = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    if len(cells):
        cells["cell_id"] = [f"{lv}#{i}" for lv, i in zip(cells.level, cells.groupby("level").cumcount() + 1)]
        cells["polygon_wkt"] = cells.geom.map(lambda g: g.wkt)
        cells.drop(columns=["geom"]).to_parquet(out_dir / "cells.parquet")
        cells[["cell_id", "storey", "level_z_m", "cut_z_m", "area_m2", "spaces", "bounded_by", "walled_share",
               "floor_share", "polygon_wkt"]].to_csv(
            out_dir / "cells.csv", index=False)
    used = set(roles.index)
    unused = (t[~t.index.isin(used) & t.has_mesh.astype(bool)].groupby("class").size().sort_values(ascending=False))
    levs = sorted(rec.levels, key=lambda lv: lv.z_m)
    bands = [f"{lv.name}: {lv.z_m:g} .. " + (f"{lv.top_z_m:g}" if lv.top_z_m is not None else
                                            (f"{levs[i + 1].z_m:g}" if i + 1 < len(levs) else "no limit"))
             for i, lv in enumerate(levs)]
    zs = pd.to_numeric(t.z1_m, errors="coerce")
    res = {"ok": True, "problems": [], "bands": bands,
           "elements_above_the_top_band": int((zs > (levs[-1].top_z_m if levs[-1].top_z_m is not None else np.inf)).sum()),
           "rules": {r.rule_id: int((roles.rule_id == r.rule_id).sum()) for r in rules},
           "rules_matching_nothing": [r.rule_id for r in rules if not (roles.rule_id == r.rule_id).any()],
           "elements_in_two_roles": {"n": int(len(twice)), "e.g.": list(twice[:5])},
           "levels": per_level,
           "classes_with_a_mesh_in_no_role": {k: int(v) for k, v in unused.head(12).items()},
           "areas": int(len(cells)), "area_m2": round(float(cells.area_m2.sum()), 1) if len(cells) else 0.0}
    return _write(out_dir, res)


def _write(out_dir: Path, res: dict) -> dict:
    (out_dir / "check.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str))
    return res


def print_result(res: dict) -> None:
    if res.get("problems"):
        print("PROBLEMS:")
        for p in res["problems"]:
            print("  -", p)
    if "levels" not in res:
        return
    print(f"{res['areas']} areas, {res['area_m2']} m2; elements per rule: {res['rules']}; rules matching nothing: "
          f"{res['rules_matching_nothing'] or 'none'}; elements in two roles: {res['elements_in_two_roles']['n']}")
    print("level | cut z | areas | m2 (edge-bounded; of it walled < half) | m2 with no floor under | room spaces in "
          "areas | rooms split | areas no space (m2) | areas joining outlines (m2)")
    for name, q in res["levels"].items():
        nf = q.get("areas_no_floor_under_m2")
        print(f"{name} | {q['cut_z_m']} | {q['areas']} | {q['area_m2']} ({q['edge_area_m2']}; "
              f"{q.get('edge_areas_mostly_unwalled_m2', 0)}) | {'no deck rule' if nf is None else nf} | "
              f"{q.get('room_space_in_areas', '-') if q.get('spaces') else 'no spaces'} | {q.get('room_spaces_split', '-')} | "
              f"{q.get('areas_no_space', 0)} ({q.get('areas_no_space_m2', 0)}) | "
              f"{q.get('areas_joining_outlines', 0)} ({q.get('areas_joining_outlines_m2', 0)})")
    for name, q in res["levels"].items():
        if q.get("largest_uncovered"):
            print(f"  {name} largest room spaces outside the areas: {'; '.join(q['largest_uncovered'])}")
    if any(q.get("largest_uncovered") for q in res["levels"].values()):
        print("  open_room(level, space_name) shows the open region such a space lies in and the elements around it")
        print(f"  {name}: bounding elements of its storeys the cut height cuts: {q.get('own_bounding_cut')}")
        odd = {k: v for k, v in q["cut"].items() if "no section" in k or "no shape" in k}
        if odd:
            print(f"  {name} cut: {odd}")
    print(f"classes with a mesh in no role: {res['classes_with_a_mesh_in_no_role']}")
    print(f"height bands (elements of the services model are placed by these): {'; '.join(res.get('bands', []))}")


def open_room(o: Facts, recipe, level: str, space: str, near_m: float = 0.5, show: int = 12) -> dict:
    """Why a room space lies outside the areas of a recipe on a level: the open region (not enclosed by the bounding
    and closing elements cut at the level) that holds the space's centre, the other room spaces in that region, and
    the elements whose plan footprint lies within near_m of the space's outline, with their class, name, z-range,
    whether that range holds the cut height and the rule that takes them (None = no rule). Facts only."""
    from shapely.geometry import box
    from shapely.ops import unary_union

    rec = recipe if isinstance(recipe, PlanRecipe) else PlanRecipe.model_validate(recipe)
    lev = next((lv for lv in rec.levels if lv.name == level), None)
    if lev is None:
        return {"error": f"no level {level!r}; levels: {[lv.name for lv in rec.levels]}"}
    sp = level_spaces(o, rec, lev)
    hit = sp[(sp["name"].astype(str) + " " + sp["long_name"].fillna("").astype(str)).str.contains(space, regex=False)] \
        if sp is not None and len(sp) else pd.DataFrame()
    if hit.empty:
        return {"error": f"no space matching {space!r} on {level}"}
    s = hit.sort_values("area").iloc[0]
    t = o.elements
    z = lev.cut_z_m
    spans = (pd.to_numeric(t.z0_m, errors="coerce") < z) & (pd.to_numeric(t.z1_m, errors="coerce") > z)
    chosen = {k: select(t, getattr(rec, k)) for k in ("bound", "close")}
    walls = [g for role in ("bound", "close") for g in _geoms(o, chosen[role][chosen[role].index.isin(t.index[spans])],
                                                             z, Counter())]
    solid = unary_union(walls).buffer(rec.gap_m, join_style="mitre").buffer(-rec.gap_m, join_style="mitre")
    fp = s.footprint
    frame = box(*solid.bounds).buffer(5) if not solid.is_empty else fp.buffer(20)
    free = frame.difference(solid)
    pt = fp.representative_point()
    region = next((g for g in getattr(free, "geoms", [free]) if g.contains(pt)), None)
    out = {"space": f"{s['name']} {s.get('long_name') or ''}".strip(), "space_m2": round(float(s.area), 1),
           "cut_z_m": z}
    if region is None:
        out["region"] = "the space's centre lies inside the bounding or closing elements"
        sel = pd.concat([chosen["bound"], chosen["close"]])
        sel = sel[sel.index.isin(t.index[spans]) & (pd.to_numeric(t.x0_m, errors="coerce").reindex(sel.index) <= pt.x)
                  & (pd.to_numeric(t.x1_m, errors="coerce").reindex(sel.index) >= pt.x)
                  & (pd.to_numeric(t.y0_m, errors="coerce").reindex(sel.index) <= pt.y)
                  & (pd.to_numeric(t.y1_m, errors="coerce").reindex(sel.index) >= pt.y)]
        geo = {**o.section([k for k, sh in zip(sel.index, sel["shape"]) if sh == "section"], z),
               **o.footprint([k for k, sh in zip(sel.index, sel["shape"]) if sh == "footprint"])}
        out["held_by"] = [{"token": k, "class": t.at[k, "class"], "name": t.at[k, "name"], "rule": sel.at[k, "rule_id"],
                           "z0_m": t.at[k, "z0_m"], "z1_m": t.at[k, "z1_m"]}
                          for k, g in geo.items() if g is not None and g.buffer(rec.gap_m).contains(pt)][:show]
    else:
        touches_frame = region.boundary.intersects(frame.boundary)
        others = sp[sp.footprint.map(lambda f: f.intersection(region).area > 0.5 * f.area)]
        out["region"] = {"area_m2": round(region.area, 1), "reaches_outside_the_building": bool(touches_frame),
                         "room_spaces_in_it": len(others),
                         "e.g.": [f"{r['name']} {r.get('long_name') or ''}".strip() for _, r in
                                  others.sort_values("area", ascending=False).head(6).iterrows()]}
    x0, y0, x1, y1 = fp.buffer(near_m).bounds
    cand = t[(pd.to_numeric(t.x1_m, errors="coerce") >= x0) & (pd.to_numeric(t.x0_m, errors="coerce") <= x1)
             & (pd.to_numeric(t.y1_m, errors="coerce") >= y0) & (pd.to_numeric(t.y0_m, errors="coerce") <= y1)
             & (pd.to_numeric(t.z1_m, errors="coerce") > lev.z_m - 0.5)
             & (pd.to_numeric(t.z0_m, errors="coerce") < (lev.top_z_m or lev.z_m + 4))]
    ring = fp.exterior.buffer(near_m)
    fps = o.footprint(cand.index)
    near = [k for k, g in fps.items() if g is not None and g.intersects(ring)]
    rule = {**chosen["bound"].rule_id.to_dict(), **chosen["close"].rule_id.to_dict()}
    rows = [{"token": k, "class": t.at[k, "class"], "name": t.at[k, "name"], "z0_m": t.at[k, "z0_m"],
             "z1_m": t.at[k, "z1_m"], "holds_cut": bool(spans.get(k, False)), "rule": rule.get(k)} for k in near]
    d = pd.DataFrame(rows)
    if len(d):
        out["near_elements_by_class"] = {f"{c} (rule {r}, holds cut {h})": int(n) for (c, r, h), n in
                                         d.fillna({"rule": "none"}).groupby(["class", "rule", "holds_cut"]).size().items()}
        free_ = d[d.rule.isna()].sort_values(["holds_cut", "class"], ascending=[False, True])
        out["near_elements_not_taken"] = free_.head(show).to_dict("records")  # those holding the cut first
    return out


def arch_inputs(o: Facts, rec: PlanRecipe) -> dict:
    """The recipe in the shape ifc_lca/mep/arch.py describes cells and places elements with: sol (role separator =
    bound, closer = close, deck = decks; labels, storey, z0, z1, footprint, thickness, tris), levels (z, name; sorted),
    cuts, given (level name -> [(area, bounded_by)]) and level_spaces (level name -> its spaces)."""
    t = o.elements
    chosen = {k: select(t, getattr(rec, k)) for k in ("bound", "close", "edge", "decks")}
    rows = []
    for role, key in (("separator", "bound"), ("closer", "close"), ("deck", "decks")):
        toks = [x for x in chosen[key].index if bool(t.at[x, "has_mesh"])]
        fps = o.footprint(toks)
        for tok in toks:
            fp = fps.get(tok)
            if fp is None or fp.is_empty:
                continue
            r = t.loc[tok]
            v, tr = o.mesh(tok)
            rows.append({"step": tok, "role": role, "class": r["class"], "name": r["name"], "type": r.get("type"),
                         "part_of": r.get("part_of_class"), "storey": r.get("storey"),
                         **{c: r[c] for c in t.columns if "/" in c},
                         "z0": float(r.z0_m), "z1": float(r.z1_m), "footprint": fp,
                         "thickness": 2 * fp.area / fp.length if fp.length else np.nan,
                         "tris": v[tr] if role == "deck" else None})
    sol = pd.DataFrame(rows)
    lab = [c for c in sol.columns if "/" in c]
    named = sol[sol.role != "closer"]
    sol = sol.drop(columns=[c for c in lab if not 2 <= named[c].nunique(dropna=True) <= MAX_VALUES])
    levs = sorted(rec.levels, key=lambda lv: lv.z_m)
    given, spaces = {}, {}
    for lev in levs:
        given[lev.name] = [(c["geom"], c["bounded_by"]) for c in level_cells(o, rec, lev, chosen, Counter())]
        spaces[lev.name] = level_spaces(o, rec, lev)
    tops = [lv.top_z_m if lv.top_z_m is not None else (levs[i + 1].z_m if i + 1 < len(levs) else np.inf)
            for i, lv in enumerate(levs)]
    return {"sol": sol, "levels": pd.DataFrame({"z": [lv.z_m for lv in levs], "name": [lv.name for lv in levs]}),
            "cuts": np.array([lv.cut_z_m for lv in levs]), "tops": np.array(tops, float), "given": given,
            "level_spaces": spaces}


def draw(o: Facts, out_dir: Path) -> list[Path]:
    """One picture per level of a check folder: bounding elements, areas (edge-bounded hatched, no space red) with
    their main space."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from shapely import wkt

    rec = PlanRecipe.model_validate_json((out_dir / "recipe.json").read_text())
    cells = pd.read_parquet(out_dir / "cells.parquet") if (out_dir / "cells.parquet").exists() else pd.DataFrame()
    bound = select(o.elements, rec.bound)
    t = o.elements
    paths = []
    for lev in rec.levels:
        fig, ax = plt.subplots(figsize=(18, 12))
        c = cells[cells.level == lev.name] if len(cells) else cells
        for _, r in c.iterrows():
            g = wkt.loads(r.polygon_wkt)
            for p in getattr(g, "geoms", [g]):
                ax.fill(*p.exterior.xy, fc="#f4f1e8" if r.space_share else "#ffd6d6", ec="#999", lw=0.3,
                        hatch="//" if r.bounded_by == "edge" else None)
            ax.text(g.centroid.x, g.centroid.y, str(r.main_space or ""), fontsize=3.5, ha="center", color="#555")
        spans = (pd.to_numeric(t.z0_m, errors="coerce") < lev.cut_z_m) & (pd.to_numeric(t.z1_m, errors="coerce") > lev.cut_z_m)
        sel = bound[bound.index.isin(t.index[spans])]
        for g in o.section(sel.index, lev.cut_z_m).values():
            for p in getattr(g, "geoms", [g]) if g is not None else []:
                if p.geom_type == "Polygon":
                    ax.fill(*p.exterior.xy, fc="#333", ec="none")
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_title(f"{lev.name}: cut at {lev.cut_z_m} m; {len(c)} areas (hatched: edge-bounded, red: no space)")
        safe = "".join(ch if ch.isalnum() else "_" for ch in lev.name)
        p = out_dir / "plans" / f"{safe}.png"
        p.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(p, dpi=170, bbox_inches="tight")
        plt.close(fig)
        paths.append(p)
    return paths


if __name__ == "__main__":
    import sys

    from ifc_lca.scout.kit import CACHE

    print(build([Path(p) for p in sys.argv[1:]], CACHE))
