"""Architectural facts of the MEP takeoff harness (2026-10-22): walls, slabs, roofs and the plan cells they enclose,
and where each MEP element sits among them.

Read from the architectural IFC of the project pack (``rooms_model``) and the MEP model's own shapes, in the parent
process (the agents' sandbox does not show the input folders). Python reads only the IFC schema (classes, names,
types, aggregation, storeys, text properties) and geometry; it decides nothing.

- Element position: the centre of the MEP element's own shape (bounding box of its world mesh), not its placement
  origin, which for a segment is one of its ends. Columns cx, cy, cz, z_lo, z_hi (model length unit).
- Separators (SEPARATORS, the IFC schema's vertical elements that bound or subdivide spaces) are cut per storey level
  at mid height; their plan footprints, with doors and windows (CLOSERS, which fill openings in them), are joined and
  joints narrower than 2 x GAP_M are closed. Every area fully enclosed by them is a cell: a room, a shaft, a stair
  as the walls draw it. Each cell is labelled by the architectural spaces that overlap it, when there are any.
- Decks (DECKS, the schema's horizontal elements) above and below each element come from a vertical ray at its XY
  through their meshes, so sloped roofs work.

Element columns (`meaning()` gives each in words):
    cell:level              storey level whose height band holds the element's centre
    cell1:id / :distance    the cell holding the centre (distance 0), else the nearest one in plan
    cell1:area, cell1:space_share, cell1:spaces   its area (m2), share covered by spaces, the overlapping spaces
    cell1:side_by_side(_across)   spaces lying side by side in it (a wall the model lacks?), and whether they lie in
                            different enclosing spaces (two units in one cell)
    cell1:space:<p>         the smallest space covering half the cell or more (else the one overlapping most)
    cell1:outline:<p>       the largest space covering half the cell or more (an outline around several rooms)
    cell2:id / :distance / :spaces   the next nearest cell (usually across the nearest wall)
    wall1:<p>, wall1:distance   the nearest separator cut on that level (0 = the centre lies in its footprint)
    below:<p>, below:gap    the nearest deck under the centre (gap = its top surface to the centre)
    above:<p>, above:gap, above:count   the nearest deck over the centre, and how many decks are over it
    in_deck:<p>             the deck whose body holds the centre
    <p> = class, name, type, part_of (aggregation parent: class name) and every text property with 2..MAX_VALUES values

Tables (`o.arch`, `o.cells`): one row per separator / deck, one row per cell with its bounding separators and its
neighbouring cells. `plan()` draws one storey for people: separators, cells and MEP elements coloured by any column.
"""

from __future__ import annotations

import hashlib
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

SEPARATORS = ("IfcWall", "IfcCurtainWall", "IfcColumn")  # bound or subdivide spaces (columns close joints)
CLOSERS = ("IfcDoor", "IfcWindow")  # fill openings of separators: they close a cell, they are not its wall
DECKS = ("IfcSlab", "IfcRoof")  # bound spaces from below and above
GAP_M = 0.05  # joints between separators narrower than 2 x this are closed (modelling tolerance)
MAX_VALUES = 50  # a text property with more distinct values than this is an identifier, not a label
Z_TOL_M = 0.02  # a centre this close to a deck surface counts as on it
SIDE_SHARE = 0.2  # a space covering this share of a cell or more counts when spaces lie side by side in it
VERSION = 5


def sha1(p: Path) -> str:
    h = hashlib.sha1()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _iterate(f, entities):
    """(entity, verts (n, 3) m, triangles (m, 3)) for every entity with a usable world mesh."""
    import ifcopenshell.geom

    s = ifcopenshell.geom.settings()
    s.set("use-world-coords", True)
    if not entities:
        return
    it = ifcopenshell.geom.iterator(s, f, 4, include=entities)
    if not it.initialize():
        return
    while True:
        sh = it.get()
        v = np.asarray(sh.geometry.verts, dtype=float).reshape(-1, 3)
        tri = np.asarray(sh.geometry.faces, dtype=np.int64).reshape(-1, 3)
        if len(v) and tri.size and tri.max() < len(v):
            yield f.by_id(sh.id), v, tri
        if not it.next():
            break


def footprint(v: np.ndarray, tri: np.ndarray, min_area: float = 1e-8):
    """Plan footprint of a mesh: the union of its triangles' XY projections (m). Meshes with degenerate faces can
    make the exact union fail (GEOS topology error); they are joined on a 0.1 mm grid instead."""
    import shapely
    from shapely.geometry import Polygon
    from shapely.ops import unary_union

    polys = [p for p in (Polygon(v[t, :2]) for t in tri) if p.area > min_area]
    try:
        return unary_union(polys).buffer(0)
    except shapely.errors.GEOSException:
        return shapely.union_all(shapely.make_valid(np.asarray(polys, dtype=object)), grid_size=1e-4).buffer(0)


def centres(ifc_path: Path, tokens, unit_m: float) -> pd.DataFrame:
    """Centre of each element's world mesh (bounding box) and its bottom / top, in the model length unit; tokens are
    'step:<id>' of that IFC."""
    import ifcopenshell

    f = ifcopenshell.open(str(ifc_path))
    want = {int(t.split(":", 1)[1]) for t in tokens}
    rows = [(f"step:{e.id()}", *((v.min(0) + v.max(0)) / 2 / unit_m), v[:, 2].min() / unit_m, v[:, 2].max() / unit_m)
            for e, v, _ in _iterate(f, [f.by_id(i) for i in sorted(want)])]
    return pd.DataFrame(rows, columns=["token", "cx", "cy", "cz", "z_lo", "z_hi"]).set_index("token")


def principal_extents(v: np.ndarray) -> np.ndarray:
    """Extents of a point set along its principal axes, largest first (same unit as ``v``)."""
    if len(v) < 2:
        return np.zeros(3)
    c = v - v.mean(0)
    p = c @ np.linalg.svd(c, full_matrices=False)[2].T
    e = np.sort(p.max(0) - p.min(0))[::-1]
    return np.pad(e, (0, 3 - len(e)))


def shape_extents(ifc_path: Path, tokens) -> pd.DataFrame:
    """Per element with a world mesh: the extents of its shape along the principal axes of its vertices, largest
    first, in metres (length_m >= width_m >= depth_m). For a straight piece length_m is its length; for a bend or a
    tee about its overall length; for a piece shorter than it is wide (an end cap) its width."""
    import ifcopenshell

    f = ifcopenshell.open(str(ifc_path))
    want = [f.by_id(int(t.split(":", 1)[1])) for t in tokens]
    rows = [(f"step:{e.id()}", *principal_extents(v)) for e, v, _ in _iterate(f, want)]
    return pd.DataFrame(rows, columns=["token", "length_m", "width_m", "depth_m"]).set_index("token")


def element_meshes(ifc_path: Path, tokens) -> dict:
    """token -> (verts in m, triangles) of every element with a usable world mesh."""
    import ifcopenshell

    f = ifcopenshell.open(str(ifc_path))
    want = [f.by_id(int(t.split(":", 1)[1])) for t in tokens]
    return {f"step:{e.id()}": (v, tri) for e, v, tri in _iterate(f, want)}


def segment_axes(ifc_path: Path, tokens, unit_m: float) -> pd.DataFrame:
    """Centre line of every flow segment (IFC schema IfcFlowSegment subtypes) among the tokens, from its world mesh:
    the principal axis of the vertices, its two ends (p0, p1) and the half width (largest distance of a vertex from
    the axis), in the model length unit."""
    import ifcopenshell

    f = ifcopenshell.open(str(ifc_path))
    want = [f.by_id(int(t.split(":", 1)[1])) for t in tokens]
    rows = []
    for e, v, _ in _iterate(f, [x for x in want if x.is_a("IfcFlowSegment")]):
        c = v.mean(0)
        d = np.linalg.svd(v - c, full_matrices=False)[2][0]
        t = (v - c) @ d
        half = float(np.linalg.norm((v - c) - np.outer(t, d), axis=1).max())
        p0, p1 = c + t.min() * d, c + t.max() * d
        rows.append((f"step:{e.id()}", e.is_a(), *(p0 / unit_m), *(p1 / unit_m), half / unit_m))
    return pd.DataFrame(rows, columns=["token", "ifc_class", "x0", "y0", "z0", "x1", "y1", "z1", "half_width"]
                        ).set_index("token")


def _labels(e) -> dict:
    import ifcopenshell.util.element as ue

    ty = ue.get_type(e)
    parent = next((r.RelatingObject for r in getattr(e, "Decomposes", None) or []), None)
    row = {"class": e.is_a(), "name": e.Name, "type": ty.Name if ty else None,
           "part_of": f"{parent.is_a()} {parent.Name or ''}".strip() if parent and not parent.is_a("IfcSpatialElement")
           else None}
    for a in ("ObjectType", "PredefinedType"):
        if isinstance(getattr(e, a, None), str):
            row[f"attr/{a}"] = getattr(e, a)
    for ps, props in ue.get_psets(e).items():
        for k, val in props.items():
            if k != "id" and isinstance(val, (str, bool)):
                row[f"{ps}/{k}"] = str(val)
    return row


def solids(ifc_path: Path) -> pd.DataFrame:
    """One row per separator, closer and deck with a shape: role, labels, storey, z0, z1 (m), footprint (world XY,
    m), thickness (m, 2 x area / perimeter of the footprint) and, for decks, the triangles (m)."""
    import ifcopenshell
    import ifcopenshell.util.element as ue

    f = ifcopenshell.open(str(ifc_path))
    role = {}
    for r, classes in (("separator", SEPARATORS), ("closer", CLOSERS), ("deck", DECKS)):
        for c in classes:
            for e in f.by_type(c):
                role[e.id()] = r
    rows = []
    for e, v, tri in _iterate(f, [f.by_id(i) for i in role]):
        fp = footprint(v, tri)
        if fp.is_empty:
            continue
        st = ue.get_container(e)
        rows.append({"step": e.id(), "role": role[e.id()], **_labels(e), "storey": st.Name if st else None,
                     "z0": float(v[:, 2].min()), "z1": float(v[:, 2].max()), "footprint": fp,
                     "thickness": 2 * fp.area / fp.length if fp.length else np.nan,
                     "tris": v[tri] if role[e.id()] == "deck" else None})
    d = pd.DataFrame(rows)
    lab = [c for c in d.columns if "/" in c]
    named = d[d.role != "closer"]  # closers only close cells; their properties label nothing
    keep = [c for c in lab if 2 <= named[c].nunique(dropna=True) <= MAX_VALUES]
    return d.drop(columns=[c for c in lab if c not in keep])


def levels_of(ifc_path: Path) -> pd.DataFrame:
    """Storey levels of the architectural model: z (m) and the storey names at that z."""
    import ifcopenshell
    import ifcopenshell.util.placement as up
    import ifcopenshell.util.unit as uu

    f = ifcopenshell.open(str(ifc_path))
    scale = uu.calculate_unit_scale(f)
    d = pd.DataFrame([(float(up.get_local_placement(s.ObjectPlacement)[2, 3]) * scale, s.Name)
                      for s in f.by_type("IfcBuildingStorey")], columns=["z", "name"])
    return d.groupby(d.z.round(3)).name.agg(lambda s: " = ".join(sorted(map(str, s)))).reset_index()


def _label_cols(d: pd.DataFrame) -> list[str]:
    return ["class", "name", "type", "part_of"] + [c for c in d.columns if "/" in c]


def _cut_height(levels: np.ndarray) -> np.ndarray:
    step = np.diff(levels)
    typical = float(np.median(step)) if len(step) else 3.0
    return levels + 0.5 * np.minimum(np.append(step, typical), typical)


def cells(sol: pd.DataFrame, levels: pd.DataFrame, sp: pd.DataFrame | None, given: dict | None = None,
          level_spaces: dict | None = None, cuts: np.ndarray | None = None) -> pd.DataFrame:
    """Plan cells per storey level: the areas fully enclosed by the separators (and closers) cut at mid height.

    given: level name -> [(polygon, bounded_by)], areas already found (a plan recipe, ifc_lca/mep/plan.py), described
    here the same way; level_spaces: level name -> the spaces labelling it (default: spaces at the level's z);
    cuts: the cut height per level (default mid storey height)."""
    from shapely.geometry import Polygon
    from shapely.ops import unary_union
    from shapely.strtree import STRtree

    cut = _cut_height(levels.z.to_numpy()) if cuts is None else np.asarray(cuts, float)
    reach = float(np.nanpercentile(sol.loc[sol.role == "separator", "thickness"], 95)) + 2 * GAP_M
    space_props = [c for c in (sp.columns if sp is not None and len(sp) else []) if c in ("name", "long_name") or "/" in c]
    out = []
    for (lz, lname), cz in zip(levels[["z", "name"]].itertuples(index=False), cut):
        here = sol[(sol.role != "deck") & (sol.z0 < cz) & (sol.z1 > cz)]
        if given is not None:
            holes = sorted(given.get(lname, []), key=lambda hb: -hb[0].area)
        elif here.empty:
            continue
        else:
            solid = unary_union(list(here.footprint)).buffer(GAP_M, join_style="mitre").buffer(-GAP_M,
                                                                                              join_style="mitre")
            polys = list(getattr(solid, "geoms", [solid]))
            filled = [Polygon(p.exterior) for p in polys]  # a walled-off area inside a cell (a shaft) is its own cell
            ft = STRtree(filled)
            holes = []
            for i, p in enumerate(polys):
                for r in p.interiors:
                    h = Polygon(r)
                    inner = [filled[j] for j in ft.query(h, predicate="contains_properly") if j != i]
                    holes.append(h.difference(unary_union(inner)) if inner else h)
            holes = [(h, "walls") for h in sorted((h for h in holes if h.area > 0.05), key=lambda h: -h.area)]
        walls = here[here.role == "separator"]
        if level_spaces is not None:
            g = level_spaces.get(lname)
        else:
            g = sp[np.isclose(sp.level_z, lz, atol=1e-3)] if sp is not None and len(sp) else None
        if g is not None and len(g):
            g = g.assign(enclosing=enclosing(g))
        for n, (h, by) in enumerate(holes, 1):
            row = {"id": f"{lname}#{n}", "level": lname, "level_z": lz, "area": round(h.area, 2), "polygon": h,
                   "cx": h.centroid.x, "cy": h.centroid.y, "bounded_by": by}
            near = walls[[fp.distance(h) <= 2 * GAP_M for fp in walls.footprint]]
            row["walls"] = _summary(near)
            row["n_walls"] = len(near)
            if g is not None and len(g):
                ov = np.array([fp.intersection(h).area for fp in g.footprint])
                hit = g[ov > 0.01 * h.area].assign(ov=ov[ov > 0.01 * h.area]).sort_values("area")
                row["space_share"] = round(unary_union(list(hit.footprint)).intersection(h).area / h.area, 3) if len(hit) else 0.0
                row["spaces"] = "; ".join(f"{r['name']} {r['long_name'] or ''} {r.ov / h.area:.0%}".replace("  ", " ")
                                          for _, r in hit.iterrows())
                half = hit[hit.ov >= 0.5 * h.area]
                side = _side_by_side(h, hit)
                row["n_side_by_side"] = len(side)
                row["side_by_side"] = "; ".join(f"{n} {ln or ''}".strip() + (f" (in {en})" if en else "")
                                                for n, ln, en in side)
                row["side_by_side_across"] = len(side) >= 2 and len({en for *_, en in side}) >= 2
                main = half.iloc[0] if len(half) else (hit.sort_values("ov").iloc[-1] if len(hit) else None)
                outline = half.iloc[-1] if len(half) else None
                for p in space_props:
                    row[f"space:{p}"] = main[p] if main is not None else None
                    row[f"outline:{p}"] = outline[p] if outline is not None else None
            out.append(row)
    c = pd.DataFrame(out)
    if c.empty:
        return c
    from shapely.strtree import STRtree

    nb = []
    for lz, grp in c.groupby("level_z"):
        tree = STRtree(list(grp.polygon))
        for i, h in zip(grp.index, grp.polygon):
            js = tree.query(h, predicate="dwithin", distance=reach)
            nb.append((i, ", ".join(grp.id.iloc[j] for j in js if grp.index[j] != i)))
    c["neighbours"] = pd.Series(dict(nb))
    c.attrs["reach_m"] = reach
    return c


def enclosing(g: pd.DataFrame) -> pd.Series:
    """Per space (index of g, one level): the name of the smallest larger space covering 90 % of it or more (an
    outline around several rooms), else None."""
    from shapely.strtree import STRtree

    tree, fps, out = STRtree(list(g.footprint)), list(g.footprint), {}
    areas, names = g.area.to_numpy(), g["name"].to_numpy()
    for k, (i, fp) in enumerate(zip(g.index, fps)):
        js = [j for j in tree.query(fp) if areas[j] > areas[k] and fps[j].intersection(fp).area >= 0.9 * fp.area]
        out[i] = names[min(js, key=lambda j: areas[j])] if js else None
    return pd.Series(out, dtype=object)


def _side_by_side(cell, hit: pd.DataFrame) -> list[tuple]:
    """(name, long_name, enclosing) of the spaces that lie side by side in a cell, each over SIDE_SHARE of it or
    more: smallest first, a space whose part of the cell lies mostly (half or more) in parts already taken is nested,
    not beside. Two or more = the walls do not separate spaces the architectural model keeps apart; with different
    enclosing spaces (enclosing()) they belong to different outlines, e.g. two units or a unit and a corridor."""
    from shapely.ops import unary_union

    taken, out = None, []
    for _, r in hit.sort_values("area").iterrows():
        part = r.footprint.intersection(cell)
        if part.area < SIDE_SHARE * cell.area:
            continue
        if taken is not None and part.intersection(taken).area >= 0.5 * part.area:
            continue
        out.append((r["name"], r.get("long_name"), r.get("enclosing")))
        taken = part if taken is None else unary_union([taken, part])
    return out


def _summary(walls: pd.DataFrame) -> str:
    """'<type or name> x n, ...' and per text property its values with counts."""
    if walls.empty:
        return ""
    lab = walls["type"].fillna(walls["name"]).fillna("?")
    parts = [", ".join(f"{k} x{v}" for k, v in lab.value_counts().items())]
    for c in [c for c in walls.columns if "/" in c]:
        vc = walls[c].dropna().value_counts()
        if len(vc):
            parts.append(f"{c}: " + ", ".join(f"{k} x{v}" for k, v in vc.items()))
    return " | ".join(parts)


def _ray(tris: np.ndarray, pts: np.ndarray) -> list[np.ndarray]:
    """Per point (x, y): the z of every triangle of the mesh the vertical line through it crosses."""
    a, b, c = tris[:, 0], tris[:, 1], tris[:, 2]
    e1, e2 = b[:, :2] - a[:, :2], c[:, :2] - a[:, :2]
    det = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]
    keep = np.abs(det) > 1e-12  # vertical faces have no plan area
    a, b, c, e1, e2, det = a[keep], b[keep], c[keep], e1[keep], e2[keep], det[keep]
    out = []
    step = max(1, 2_000_000 // max(len(a), 1))
    for s in range(0, len(pts), step):
        p = pts[s:s + step, None, :] - a[None, :, :2]
        u = (p[..., 0] * e2[:, 1] - p[..., 1] * e2[:, 0]) / det
        w = (e1[:, 0] * p[..., 1] - e1[:, 1] * p[..., 0]) / det
        ins = (u >= -1e-9) & (w >= -1e-9) & (u + w <= 1 + 1e-9)
        z = a[:, 2] + u * (b[:, 2] - a[:, 2]) + w * (c[:, 2] - a[:, 2])
        out.extend(z[i][ins[i]] for i in range(len(p)))
    return out


def element_arch(pos: pd.DataFrame, sol: pd.DataFrame, cel: pd.DataFrame, levels: pd.DataFrame,
                 cuts: np.ndarray | None = None, tops: np.ndarray | None = None) -> pd.DataFrame:
    """Element columns for pos (index token; cx, cy, cz in m); cuts: the cut height per level (default mid storey);
    tops: the height up to which elements belong to each level (default: the next level; the top one: no limit)."""
    import shapely
    from shapely.strtree import STRtree

    x, y, z = (pos[c].to_numpy(float) for c in ("cx", "cy", "cz"))
    ok = np.isfinite(x) & np.isfinite(y) & np.isfinite(z)
    pts = shapely.points(np.where(ok, x, 0), np.where(ok, y, 0))
    lv = levels.z.to_numpy()
    band = np.searchsorted(lv, z + 1e-6, side="right") - 1
    if tops is not None:  # above its band's top: no level
        band = np.where((band >= 0) & (z >= np.asarray(tops, float)[np.clip(band, 0, len(lv) - 1)]), -1, band)
    cut = _cut_height(lv) if cuts is None else np.asarray(cuts, float)
    lab = _label_cols(sol)
    cols: dict[str, np.ndarray] = {}

    def put(name, idx, vals):
        cols.setdefault(name, np.full(len(pos), None, dtype=object))[idx] = vals

    space_cols = [c for c in cel.columns if c.startswith(("space:", "outline:"))] if len(cel) else []
    for bi, (lz, lname) in enumerate(levels[["z", "name"]].itertuples(index=False)):
        rows = np.flatnonzero(ok & (band == bi))
        if not len(rows):
            continue
        put("cell:level", rows, lname)
        g = cel[np.isclose(cel.level_z, lz, atol=1e-3)].reset_index(drop=True) if len(cel) else cel
        if len(g):
            dist = shapely.distance(pts[rows][:, None], np.asarray(g.polygon)[None, :])  # every cell of the level
            order = np.argsort(dist, axis=1, kind="stable")[:, :2]
            near = pd.DataFrame({"p": np.repeat(np.arange(len(rows)), order.shape[1]), "g": order.ravel(),
                                 "rank": np.tile(np.arange(1, order.shape[1] + 1), len(rows))})
            near["d"] = dist[near.p.to_numpy(), near.g.to_numpy()]
            for k in (1, 2):
                h = near[near["rank"] == k]
                idx = rows[h.p.to_numpy()]
                gg = g.iloc[h.g.to_numpy()]
                put(f"cell{k}:id", idx, gg.id.to_numpy())
                put(f"cell{k}:distance", idx, np.round(h.d.to_numpy(), 3))
                put(f"cell{k}:spaces", idx, gg.get("spaces", pd.Series(None, index=gg.index)).to_numpy())
                if k == 1:
                    put("cell1:area", idx, gg.area.to_numpy())
                    put("cell1:space_share", idx, gg.get("space_share", pd.Series(None, index=gg.index)).to_numpy())
                    put("cell1:side_by_side", idx, gg.get("side_by_side", pd.Series(None, index=gg.index)).to_numpy())
                    put("cell1:side_by_side_across", idx,
                        gg.get("side_by_side_across", pd.Series(None, index=gg.index)).to_numpy())
                    for c in space_cols:
                        put(f"cell1:{c}", idx, gg[c].to_numpy())
        walls = sol[(sol.role == "separator") & (sol.z0 < cut[bi]) & (sol.z1 > cut[bi])].reset_index(drop=True)
        if len(walls):
            wt = STRtree(list(walls.footprint))
            (qp, qg), dd = wt.query_nearest(pts[rows], return_distance=True, all_matches=False)
            idx = rows[qp]
            put("wall1:distance", idx, np.round(dd, 3))
            for c in lab:
                put(f"wall1:{c}", idx, walls[c].to_numpy()[qg])
    decks = sol[sol.role == "deck"].reset_index(drop=True)
    if len(decks):
        dt = STRtree(list(decks.footprint))
        pi, di = dt.query(pts, predicate="within")
        keep = ok[pi]
        pi, di = pi[keep], di[keep]
        recs = []
        for j in np.unique(di):
            ps = pi[di == j]
            for p, zs in zip(ps, _ray(decks.tris[j], np.c_[x[ps], y[ps]])):
                if len(zs):
                    recs.append((p, j, zs.min(), zs.max()))
        if recs:
            r = pd.DataFrame(recs, columns=["p", "j", "bot", "top"])
            zp = z[r.p.to_numpy()]
            r["above"] = r.bot - zp
            r["below"] = zp - r.top
            for side in ("above", "below"):
                s = r[r[side] >= -Z_TOL_M].sort_values(["p", side]).drop_duplicates("p")
                idx = s.p.to_numpy()
                put(f"{side}:gap", idx, np.round(np.maximum(s[side].to_numpy(), 0), 3))
                for c in lab:
                    put(f"{side}:{c}", idx, decks[c].to_numpy()[s.j.to_numpy()])
            cnt = r[r.above >= -Z_TOL_M].groupby("p").size()
            put("above:count", np.arange(len(pos)), 0)
            put("above:count", cnt.index.to_numpy(), cnt.to_numpy())
            ins = r[(r.above < -Z_TOL_M) & (r.below < -Z_TOL_M)].drop_duplicates("p")
            for c in lab:
                put(f"in_deck:{c}", ins.p.to_numpy(), decks[c].to_numpy()[ins.j.to_numpy()])
    out = pd.DataFrame(cols, index=pos.index)
    return out.dropna(axis=1, how="all")


def meaning(columns) -> dict[str, str]:
    fixed = {
        "cx": "centre of the element's own shape (bounding box of its world mesh), model length unit; x, y, z are its "
              "placement origin, which for a segment is one end",
        "cy": "centre of the element's shape, y", "cz": "centre of the element's shape, z",
        "z_lo": "bottom of the element's shape (model length unit)", "z_hi": "top of the element's shape",
        "cell:level": "architectural storey level whose height band holds the element's centre",
        "cell1:id": "plan cell holding the centre (an area fully enclosed by walls / columns / doors / windows cut at "
                    "mid height of its storey); else the nearest cell. o.cells describes every cell",
        "cell1:distance": "0 = the centre lies in cell1; else its plan distance to cell1 (m)",
        "cell1:area": "area of cell1 (m2)",
        "cell1:space_share": "share of cell1 covered by architectural spaces (0 = a cell no space describes, e.g. a "
                             "shaft or a void)",
        "cell1:spaces": "the architectural spaces overlapping cell1: name, long name, share of the cell",
        "cell1:side_by_side": "spaces lying side by side in cell1, each over a fifth of it, with the space enclosing "
                              "each (two or more: the walls do not separate spaces the architectural model keeps "
                              "apart, e.g. an open kitchen or a missing wall)",
        "cell1:side_by_side_across": "True = the spaces side by side in cell1 lie in different enclosing spaces (or "
                                     "only some in one): the cell joins what the model draws as separate outlines, "
                                     "e.g. two units, or a unit and a corridor",
        "cell2:id": "the next nearest cell to the centre (usually the one across the nearest wall)",
        "cell2:distance": "plan distance from the centre to cell2 (m)", "cell2:spaces": "spaces overlapping cell2",
        "wall1:distance": "plan distance from the centre to the nearest wall / column cut on its level (0 = inside it, m)",
        "above:gap": "vertical distance from the centre up to the underside of the nearest slab / roof over it (m)",
        "above:count": "number of slabs / roofs over the centre (0 = nothing over it)",
        "below:gap": "vertical distance from the top of the nearest slab / roof under the centre to the centre (m)",
    }
    m = {}
    for c in columns:
        if c in fixed:
            m[c] = fixed[c]
            continue
        head, p = c.split(":", 1)
        if head == "cell1" and p.startswith("space:"):
            m[c] = f"{p[6:]} of the smallest space covering half of cell1 or more (else the space overlapping it most)"
        elif head == "cell1" and p.startswith("outline:"):
            m[c] = f"{p[8:]} of the largest space covering half of cell1 or more (an outline around several rooms)"
        else:
            what = {"wall1": "the nearest wall / column on the element's level", "above": "the nearest slab / roof "
                    "over the centre", "below": "the nearest slab / roof under the centre",
                    "in_deck": "the slab / roof whose body holds the centre"}.get(head, head)
            m[c] = f"{p} of {what}" + (" (aggregation parent: class name)" if p == "part_of" else "")
    return m


def tables(sol: pd.DataFrame, cel: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(o.arch: one row per separator / closer / deck; o.cells) without geometry objects; polygons as WKT."""
    a = sol.drop(columns=["footprint", "tris"]).assign(footprint_wkt=sol.footprint.map(lambda g: g.wkt)).rename(
        columns={"z0": "z0_m", "z1": "z1_m", "thickness": "thickness_m"})
    c = (cel.drop(columns=["polygon"]).assign(polygon_wkt=cel.polygon.map(lambda g: g.wkt))
         .rename(columns={"cx": "cx_m", "cy": "cy_m", "level_z": "level_z_m", "area": "area_m2"}) if len(cel) else cel)
    return a, c


def census(ifc_path: Path) -> dict[str, dict]:
    """Every IfcElement class of the architectural model: elements, and the role this module gives it (separator,
    closer, deck) or none. A class with many elements and no role may hold what the roles miss (walls modelled as
    another class)."""
    import ifcopenshell

    f = ifcopenshell.open(str(ifc_path))
    first: dict[str, object] = {}
    n: Counter = Counter()
    for e in f.by_type("IfcElement"):
        n[e.is_a()] += 1
        first.setdefault(e.is_a(), e)
    roles = [(r, c) for r, cs in (("separator", SEPARATORS), ("closer", CLOSERS), ("deck", DECKS)) for c in cs]
    return {c: {"elements": k, "role": next((r for r, cc in roles if first[c].is_a(cc)), None)}
            for c, k in n.most_common()}


def quality(sol: pd.DataFrame, cel: pd.DataFrame, sp: pd.DataFrame | None, levels: pd.DataFrame, cen: dict,
            elem: pd.DataFrame | None = None, mep_storeys: pd.DataFrame | None = None,
            cuts: np.ndarray | None = None) -> dict:
    """How far the architectural facts can be trusted on this building. Facts only; nothing here changes a cell.

    levels: per storey level, spaces and their area, share of the space area inside a cell, cells, cells no space
    overlaps (and their area), cells with spaces side by side, separators cut by class. classes: census(). With the
    MEP elements (elem: their centre in m and the element columns of element_arch / rooms) also: per level and for
    the building, the share of elements inside a cell, a labelled cell, a space, a wall; outside the architectural
    outline; under nothing; and how the MEP storeys (mep_storeys: name, z in m) line up with the architectural levels.
    """
    import shapely
    from shapely.ops import unary_union

    sp = sp if sp is not None and len(sp) else None
    cut = _cut_height(levels.z.to_numpy()) if cuts is None else np.asarray(cuts, float)
    rows = []
    for (lz, lname), cz in zip(levels[["z", "name"]].itertuples(index=False), cut):
        g = cel[np.isclose(cel.level_z, lz, atol=1e-3)] if len(cel) else cel
        sg = sp[np.isclose(sp.level_z, lz, atol=1e-3)] if sp is not None else None
        here = sol[(sol.role == "separator") & (sol.z0 < cz) & (sol.z1 > cz)]
        r = {"level": lname, "z_m": round(float(lz), 3), "separators": dict(here["class"].value_counts()),
             "cells": len(g), "cell_area_m2": round(float(g.area.sum()), 1) if len(g) else 0.0}
        if sg is not None:
            area = float(sg.area.sum())
            r["spaces"], r["space_area_m2"] = len(sg), round(area, 1)
            if len(sg) and len(g):
                cu = unary_union(list(g.polygon))
                r["space_area_in_cells"] = round(float(sum(f.intersection(cu).area for f in sg.footprint)) / area, 3)
            elif len(sg):
                r["space_area_in_cells"] = 0.0
        if len(g) and "space_share" in g:
            bare = g[g.space_share.fillna(0) == 0]
            r["cells_no_space"], r["cells_no_space_area_m2"] = len(bare), round(float(bare.area.sum()), 1)
            two = g[g.get("n_side_by_side", pd.Series(0, index=g.index)).fillna(0) >= 2]
            r["cells_side_by_side"], r["cells_side_by_side_area_m2"] = len(two), round(float(two.area.sum()), 1)
            across = two[two.get("side_by_side_across", pd.Series(False, index=two.index)).fillna(False).astype(bool)]
            r["cells_across"], r["cells_across_area_m2"] = len(across), round(float(across.area.sum()), 1)
            big = across.sort_values("area")
            r["across_examples"] = [f"{i} ({a:g} m2): {v}" for i, a, v in zip(big.id[-3:], big.area[-3:],
                                                                            big.side_by_side[-3:])]
        rows.append(r)
    out = {"levels": rows, "classes": cen,
           "spaces": int(len(sp)) if sp is not None else 0,
           "separators": int((sol.role == "separator").sum()), "closers": int((sol.role == "closer").sum()),
           "decks": int((sol.role == "deck").sum()), "cells": int(len(cel)),
           "storeys": int(sum(len(str(n).split(" = ")) for n in levels.name)), "n_levels": int(len(levels)),
           "parameters": {"gap_m": GAP_M, "side_share": SIDE_SHARE}}
    if elem is None or not len(elem):
        return out
    e = elem
    num = lambda c: pd.to_numeric(e[c], errors="coerce") if c in e else pd.Series(np.nan, index=e.index)  # noqa: E731
    d1, w1, sh = num("cell1:distance"), num("wall1:distance"), num("cell1:space_share")
    stat = pd.DataFrame({
        "level": e.get("cell:level", pd.Series(None, index=e.index)).fillna("(below the lowest level)"),
        "in_cell": d1 == 0, "in_labelled_cell": (d1 == 0) & (sh > 0), "in_wall": w1 == 0,
        "in_space": num("room:in") > 0, "in_cell_across": (d1 == 0) & e.get(
            "cell1:side_by_side_across", pd.Series(None, index=e.index)).astype(str).isin(["True", "1", "1.0"]),
        "outside_cells_and_walls": ~(d1 == 0) & ~(w1 == 0), "nothing_above": num("above:count") == 0})
    hull = unary_union(list(sol.footprint)).convex_hull
    ok = np.isfinite(e.cx.to_numpy(float)) & np.isfinite(e.cy.to_numpy(float))
    pts = shapely.points(np.where(ok, e.cx, 0), np.where(ok, e.cy, 0))
    stat["in_outline"] = shapely.contains(hull, pts) & ok
    share = lambda g: {c: round(float(g[c].mean()), 3) for c in g.columns if c != "level"}  # noqa: E731
    out["elements"] = {"n": int(len(e)), **share(stat)}
    per = {lv: {"elements": int(len(g)), **share(g)} for lv, g in stat.groupby("level")}
    for r in out["levels"]:
        r["mep"] = per.pop(r["level"], {"elements": 0})
    out["elements_off_levels"] = per
    q = e[ok]
    xmin, ymin, xmax, ymax = hull.bounds
    out["extent_m"] = {"architectural": [round(v, 1) for v in (xmin, ymin, xmax, ymax)],
                       "mep_p01_p99": [round(float(q.cx.quantile(0.01)), 1), round(float(q.cy.quantile(0.01)), 1),
                                       round(float(q.cx.quantile(0.99)), 1), round(float(q.cy.quantile(0.99)), 1)]}
    if mep_storeys is not None and len(mep_storeys):
        lv = levels.z.to_numpy()
        out["mep_storeys"] = [{"storey": n, "z_m": round(float(z), 3),
                               "nearest_level": levels.name.iloc[int(np.argmin(np.abs(lv - z)))],
                               "offset_m": round(float(z - lv[int(np.argmin(np.abs(lv - z)))]), 3)}
                              for n, z in mep_storeys[["name", "z"]].itertuples(index=False)]
    return out


def quality_text(q: dict) -> str:
    """The quality facts as a short text for an agent or a reviewer."""
    lines = [f"Architectural model: {q['spaces']} spaces, {q['separators']} walls / columns, {q['closers']} doors / "
             f"windows, {q['decks']} slabs / roofs with a shape; {q['cells']} plan cells "
             f"(joints < {2 * q['parameters']['gap_m'] * 1000:.0f} mm closed)."]
    if q.get("storeys", 0) > q.get("n_levels", 0):
        lines.append(f"{q['storeys']} storeys at {q['n_levels']} distinct heights: storeys sharing a height share one "
                     f"level here (their cells are cut at one height).")
    unused = {c: v["elements"] for c, v in q["classes"].items() if not v["role"] and v["elements"] >= 20}
    if unused:
        lines.append("Element classes with no role here (not walls, doors, slabs): "
                     + ", ".join(f"{c} {n}" for c, n in sorted(unused.items(), key=lambda x: -x[1])[:8]) + ".")
    if "elements" in q:
        el = q["elements"]
        lines.append(f"MEP elements ({el['n']:,}): in a cell {el['in_cell']:.0%}, in a cell some space overlaps "
                     f"{el['in_labelled_cell']:.0%}, in a space {el['in_space']:.0%}, in a wall / column "
                     f"{el['in_wall']:.0%}, in neither a cell nor a wall {el['outside_cells_and_walls']:.0%}, in a cell "
                     f"joining spaces of different outlines {el['in_cell_across']:.0%}, nothing above "
                     f"{el['nothing_above']:.0%}, "
                     f"inside the architectural outline {el['in_outline']:.0%}.")
        ex = q.get("extent_m", {})
        lines.append(f"Plan extent (m, x0 y0 x1 y1): architectural {ex.get('architectural')}, MEP centres p1-p99 "
                     f"{ex.get('mep_p01_p99')}.")
        if q.get("mep_storeys"):
            lines.append("MEP storeys -> nearest architectural level (offset m): " + "; ".join(
                f"{s['storey']} -> {s['nearest_level']} ({s['offset_m']:+.2f})" for s in q["mep_storeys"]) + ".")
        off = q.get("elements_off_levels") or {}
        if off:
            lines.append("MEP elements on no architectural level: "
                         + ", ".join(f"{k} {v['elements']}" for k, v in off.items()) + ".")
    head = ["level", "spaces", "space area in cells", "cells", "cells no space (m2)", "cells with spaces side by side",
            "of them joining different outlines (m2)"]
    if "elements" in q:
        head += ["MEP elements", "in cell", "in labelled cell", "in wall", "in neither"]
    lines += ["", "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for r in q["levels"]:
        row = [r["level"], r.get("spaces", 0), f"{r['space_area_in_cells']:.0%}" if "space_area_in_cells" in r else "-",
               r["cells"], f"{r.get('cells_no_space', 0)} ({r.get('cells_no_space_area_m2', 0):g})",
               r.get("cells_side_by_side", 0), f"{r.get('cells_across', 0)} ({r.get('cells_across_area_m2', 0):g})"]
        m = r.get("mep")
        if m is not None:
            row += [m["elements"]] + ([f"{m[k]:.0%}" for k in ("in_cell", "in_labelled_cell", "in_wall",
                                                                "outside_cells_and_walls")] if m["elements"] else
                                      ["-"] * 4)
        lines.append("| " + " | ".join(map(str, row)) + " |")
    ex = sorted((x for r in q["levels"] for x in r.get("across_examples", [])),
                key=lambda x: -float(x.split("(", 1)[1].split(" m2", 1)[0]))
    if ex:
        lines.append("\nLargest cells joining spaces of different outlines: " + " | ".join(ex[:6]))
    return "\n".join(lines)


def plan(level: str, cells_t: pd.DataFrame, arch_t: pd.DataFrame, t: pd.DataFrame, color: pd.Series | None,
         path: Path, unit_m: float, title: str = "", wall_by: str | None = None) -> Path:
    """One storey for people: walls / columns (dark; coloured by the arch_t column `wall_by` when given), doors and
    windows (light), cells with their number and main space name (red: no space overlaps them), and the elements
    whose centre lies on the level, coloured by `color` (a Series by token, e.g. the location step's block)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    from shapely import wkt

    cl = cells_t[cells_t.level == level]
    if cl.empty:
        return path
    lv = np.sort(cells_t.level_z_m.unique())
    cz = _cut_height(lv)[int(np.searchsorted(lv, cl.level_z_m.iloc[0]))]
    w = arch_t[(arch_t.role != "deck") & (arch_t.z0_m < cz) & (arch_t.z1_m > cz)]
    fig, ax = plt.subplots(figsize=(18, 12))
    for _, r in cl.iterrows():
        g = wkt.loads(r.polygon_wkt)
        for p in getattr(g, "geoms", [g]):
            ax.fill(*p.exterior.xy, fc="#f4f1e8" if r.get("space_share") else "#ffd6d6", ec="#999", lw=0.3)
        lab = r.get("space:name") or ""
        ax.text(r.cx_m, r.cy_m, f"{r.id.split('#')[1]}\n{lab}", fontsize=3.5, ha="center", va="center", color="#666")
    wv = w[wall_by].fillna("(none)").astype(str) if wall_by and wall_by in w else None
    wcats = sorted(wv[w.role == "separator"].unique()) if wv is not None else []
    wmap = plt.get_cmap("Set1", max(len(wcats), 1))
    for (_, r), v in zip(w.iterrows(), wv if wv is not None else [None] * len(w)):
        fc = "#c8c8c8" if r.role == "closer" else (wmap(wcats.index(v)) if v in wcats else "#333")
        g = wkt.loads(r.footprint_wkt)
        for p in getattr(g, "geoms", [g]):
            ax.fill(*p.exterior.xy, fc=fc, ec="none")
    handles = [Patch(color=wmap(k), label=f"{wall_by}: {c}") for k, c in enumerate(wcats)]
    here = t[t["cell:level"] == level]
    if len(here):
        xs, ys = here.cx.to_numpy(float) * unit_m, here.cy.to_numpy(float) * unit_m
        col = (color.reindex(here.index).fillna("(none)").astype(str) if color is not None
               else pd.Series("element", index=here.index))
        cats = sorted(col.unique())
        cmap = plt.get_cmap("tab20", max(len(cats), 1))
        for k, cat in enumerate(cats):
            m = (col == cat).to_numpy()
            ax.scatter(xs[m], ys[m], s=1.5, color=cmap(k), zorder=3)
            handles.append(Patch(color=cmap(k), label=f"{cat} ({int(m.sum())})"))
    ax.legend(handles=handles, fontsize=6, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    ax.set_aspect("equal")
    ax.set_title(title or level, fontsize=10)
    ax.axis("off")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return path


def draw_plans(model: str, cache: Path, location_dir: Path, unit_m: float, wall_by: str | None = None) -> list[Path]:
    """One picture per storey level into <location_dir>/plans, elements coloured by the location step's block."""
    cols = pd.read_parquet(cache / f"{model}__rooms.parquet", columns=["cx", "cy", "cell:level"])
    cel, at = pd.read_parquet(cache / f"{model}__cells.parquet"), pd.read_parquet(cache / f"{model}__arch.parquet")
    loc = pd.read_csv(location_dir / "location.csv", index_col="token", keep_default_na=False)["block"]
    block = loc.map(lambda b: b.split(" | ", 1)[-1] if b else "(none)")
    out = []
    for lev in (cel.sort_values("level_z_m").level.unique() if len(cel) else []):
        safe = "".join(ch if ch.isalnum() else "_" for ch in lev)
        out.append(plan(lev, cel, at, cols, block, location_dir / "plans" / f"{safe}.png", unit_m,
                        f"{model} {lev}: elements by the location step's block", wall_by))
    return out


def survey(ifc_path: Path, out_dir: Path) -> dict:
    """The architectural facts of one IFC with no MEP model: solids, cells, quality, one picture per storey level
    (cells red where no space overlaps them). Writes out_dir/{quality.json, QUALITY.md, cells.parquet, arch.parquet,
    plans/}."""
    import json
    import time

    from ifc_lca.mep import rooms

    t0 = time.time()
    sp = rooms.spaces(ifc_path)
    sol, lv = solids(ifc_path), levels_of(ifc_path)
    cel = cells(sol, lv, sp)
    q = quality(sol, cel, sp, lv, census(ifc_path))
    q["build_s"] = round(time.time() - t0, 1)
    out_dir.mkdir(parents=True, exist_ok=True)
    at, ct = tables(sol, cel)
    from ifc_lca.mep.rooms import _store

    _store(at).to_parquet(out_dir / "arch.parquet")
    _store(ct).to_parquet(out_dir / "cells.parquet")
    (out_dir / "quality.json").write_text(json.dumps(q, ensure_ascii=False, indent=1, default=str))
    (out_dir / "QUALITY.md").write_text(f"# {ifc_path.name}\n\n{quality_text(q)}\n", encoding="utf-8")
    none = pd.DataFrame(columns=["cx", "cy", "cell:level"])
    for lev in (ct.sort_values("level_z_m").level.unique() if len(ct) else []):
        safe = "".join(ch if ch.isalnum() else "_" for ch in lev)
        plan(lev, ct, at, none, None, out_dir / "plans" / f"{safe}.png", 1.0, f"{ifc_path.name} {lev}")
    return q


if __name__ == "__main__":
    import argparse
    import sys

    if sys.argv[1:2] == ["survey"]:  # python -m ifc_lca.mep.arch survey IFC OUT_DIR
        print(quality_text(survey(Path(sys.argv[2]), Path(sys.argv[3]))))
        sys.exit()
    from ifc_lca.mep.facts import Building
    from ifc_lca.mep.project import load
    from ifc_lca.scout.kit import CACHE

    ap = argparse.ArgumentParser(description="draw the storey plans of a location step (or: survey IFC OUT_DIR)")
    ap.add_argument("project")
    ap.add_argument("location_dir", type=Path)
    ap.add_argument("--wall-by", default=None, help="an o.arch column to colour the walls by")
    a = ap.parse_args()
    pr = load(a.project)
    lu = Building(pr.model).units().get("LENGTHUNIT", {})
    for f in draw_plans(pr.model, CACHE, a.location_dir, lu.get("prefix_factor", 1.0), a.wall_by):
        print(f)
