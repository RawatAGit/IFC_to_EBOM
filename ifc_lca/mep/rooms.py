"""Room facts of the MEP takeoff harness (2026-10-22): which spaces of an architectural model hold each MEP element.

The project pack may name an architectural IFC (project.yaml ``rooms_model``, a path from the repository root). Its
IfcSpace footprints (world XY from the space shapes) are grouped by storey level (world z of the storey placement);
each MEP element (its shape's centre, ifc_lca/mep/arch.py) is looked up among the spaces of the level band its z
falls in. A space contains an element when
the element's XY lies in its footprint and its z lies below the next level (on the top level: below the top of its
highest space + 50 mm), so a void above a ceiling remains with the room and a roof over the top level does not. Python reads only the IFC
schema (IfcSpace, its storey, Name, LongName, its text properties) and positions; it decides nothing.

Columns added to o.table (`rooms_columns()` lists them with their meaning):
    room:level      the architectural storey whose level band holds the element's z
    room:in         how many spaces of that level contain the element
    room1:*         the smallest space that contains it, else the nearest one in plan on its level
    room1:distance  0 = its XY lies in room1's footprint, else the plan distance to it (model length unit)
    room1:above_top the element's z minus the top of room1's shape (model length unit; > 0 above the space)
    room2:*, room3:*  the next larger spaces that contain it (e.g. an outline around several rooms)
    room<i>:name, room<i>:long_name and room<i>:<pset>/<property> for every text property with 2 or more values

The architectural IFC is read in the parent process (the agents' sandbox does not show the input folders); the
element columns are cached as runs/kit_cache/<model>__rooms.parquet with the source's sha1 in <model>__rooms.json;
how far these facts can be trusted on the building (arch.quality) in <model>__quality.json.
`rooms_check()` gives the share of elements inside a footprint per level, so a model that is not co-registered shows.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

LEVELS = 3  # containing spaces kept per element, smallest first
VERSION = 4  # of the columns: a cache built by another version is rebuilt
Z_TOL_M = 0.05  # an element this close above the top level's highest space still counts as in it


def _sha1(p: Path) -> str:
    h = hashlib.sha1()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def spaces(ifc_path: Path) -> pd.DataFrame:
    """One row per IfcSpace with a shape: name, long_name, storey, level_z, z0, z1 (bottom and top of its shape; m),
    area (m2), footprint (shapely, world XY in m) and its text properties as '<pset>/<property>' columns."""
    import ifcopenshell
    import ifcopenshell.geom
    import ifcopenshell.util.element as ue
    import ifcopenshell.util.placement as up
    import ifcopenshell.util.unit as uu

    from ifc_lca.mep import arch

    f = ifcopenshell.open(str(ifc_path))
    scale = uu.calculate_unit_scale(f)  # model length unit -> m (placements); shapes come in m
    s = ifcopenshell.geom.settings()
    s.set("use-world-coords", True)
    rows = []
    for sp in f.by_type("IfcSpace"):
        try:
            shape = ifcopenshell.geom.create_shape(s, sp)  # keep `shape` alive while its geometry is read
            v = np.array(shape.geometry.verts, dtype=float).reshape(-1, 3)
            tri = np.array(shape.geometry.faces, dtype=np.int64).reshape(-1, 3)
        except Exception:  # noqa: BLE001 - a space with no usable shape has no footprint
            continue
        if not tri.size or tri.max() >= len(v):
            continue
        fp = arch.footprint(v, tri, 1e-6)
        if fp.is_empty:
            continue
        st = ue.get_container(sp) or next((r.RelatingObject for r in sp.Decomposes or []), None)
        while st is not None and not st.is_a("IfcBuildingStorey"):
            st = next((r.RelatingObject for r in st.Decomposes or []), None)
        if st is None:
            continue
        row = {"name": sp.Name, "long_name": sp.LongName, "storey": st.Name,
               "level_z": float(up.get_local_placement(st.ObjectPlacement)[2, 3]) * scale,
               "z0": float(v[:, 2].min()), "z1": float(v[:, 2].max()), "area": fp.area, "footprint": fp}
        for ps, props in ue.get_psets(sp).items():
            for k, val in props.items():
                if isinstance(val, str) and k != "id":
                    row[f"{ps}/{k}"] = val
        rows.append(row)
    d = pd.DataFrame(rows)
    keep = [c for c in d.columns if "/" not in c or d[c].nunique(dropna=True) >= 2]
    return d[keep]


def element_rooms(t: pd.DataFrame, sp: pd.DataFrame, unit_m: float) -> pd.DataFrame:
    """Room columns for every element of t (x, y, z in model units; unit_m = metres per model unit)."""
    import shapely
    from shapely.strtree import STRtree

    props = [c for c in sp.columns if c in ("name", "long_name") or "/" in c]
    cols = ["room:level", "room:in"] + [f"room{i}:{p}" for i in range(1, LEVELS + 1) for p in props] + \
        ["room1:distance", "room1:above_top"]
    out = pd.DataFrame(None, index=t.index, columns=cols, dtype=object)
    x, y, z = (pd.to_numeric(t[c], errors="coerce").to_numpy(float) * unit_m for c in "xyz")
    levels = np.sort(sp["level_z"].unique())
    band = np.searchsorted(levels, z + 1e-6, side="right") - 1  # level of the storey at or below the element
    ok = np.isfinite(x) & np.isfinite(y) & np.isfinite(z) & (band >= 0)
    for bi, lz in enumerate(levels):
        rows = np.flatnonzero(ok & (band == bi))
        g = sp[sp.level_z == lz].sort_values("area").reset_index(drop=True)
        if not len(rows) or not len(g):
            continue
        idx = t.index[rows]
        out.loc[idx, "room:level"] = " = ".join(sorted(g.storey.unique()))
        pts = shapely.points(x[rows], y[rows])
        tree = STRtree(list(g.footprint))
        pi, gi = tree.query(pts, predicate="within")
        upper = levels[bi + 1] if bi + 1 < len(levels) else g.z1.max() + Z_TOL_M
        tall = z[rows][pi] < upper  # below the next level (the top level: below its highest space)
        inside = pd.DataFrame({"p": pi[tall], "g": gi[tall]}).sort_values(["p", "g"])  # g by area: smallest first
        inside["rank"] = inside.groupby("p").cumcount() + 1
        n_in = inside.groupby("p").size().reindex(range(len(rows)), fill_value=0)
        out.loc[idx, "room:in"] = n_in.to_numpy()
        for i in range(1, LEVELS + 1):
            hit = inside[inside["rank"] == i]
            for p in props:
                out.loc[idx[hit.p.to_numpy()], f"room{i}:{p}"] = g[p].to_numpy()[hit.g.to_numpy()]
        r1 = inside[inside["rank"] == 1]
        out.loc[idx[r1.p.to_numpy()], "room1:distance"] = 0.0
        out.loc[idx[r1.p.to_numpy()], "room1:above_top"] = (z[rows][r1.p.to_numpy()] - g.z1.to_numpy()[r1.g.to_numpy()]) / unit_m
        far = np.flatnonzero(n_in.to_numpy() == 0)
        if len(far):  # the nearest space in plan (smallest first among footprints holding its XY)
            (qp, qg), dist = tree.query_nearest(pts[far], return_distance=True, all_matches=True)
            near = pd.DataFrame({"p": qp, "g": qg, "d": dist}).sort_values(["p", "g"]).drop_duplicates("p")
            fidx = idx[far[near.p.to_numpy()]]
            for p in props:
                out.loc[fidx, f"room1:{p}"] = g[p].to_numpy()[near.g.to_numpy()]
            out.loc[fidx, "room1:distance"] = near.d.to_numpy() / unit_m
            out.loc[fidx, "room1:above_top"] = (z[rows][far[near.p.to_numpy()]] - g.z1.to_numpy()[near.g.to_numpy()]) / unit_m
    return out.dropna(axis=1, how="all")


def meaning(columns) -> dict[str, str]:
    m = {"room:level": "architectural storey whose level band holds the element's z",
         "room:in": "number of architectural spaces on that level that contain the element (XY in the footprint, z "
                    "below the next level; on the top level below its highest space)",
         "room1:distance": "0 = the element's XY lies in room1's footprint; else plan distance to it (model length unit)",
         "room1:above_top": "element z minus the top of room1's shape (model length unit): > 0 above the space, "
                            "e.g. on a roof over it or in a void above its ceiling"}
    for c in columns:
        if c not in m:
            i, p = c.split(":", 1)
            which = ("the smallest containing space, else the nearest in plan on the level" if i == "room1"
                     else f"containing space number {i[4:]} by size (smallest first)")
            m[c] = f"{p} of {which}"
    return m


def cache_paths(cache: Path, model: str) -> tuple[Path, Path]:
    return cache / f"{model}__rooms.parquet", cache / f"{model}__rooms.json"


def quality_path(cache: Path, model: str) -> Path:
    """arch.quality() of the model's architectural facts (written by ensure)."""
    return cache / f"{model}__quality.json"


def _store(d: pd.DataFrame) -> pd.DataFrame:
    """Numbers stay numbers, everything else is stored as text (None remains None)."""
    out = {}
    for c in d.columns:
        x = pd.to_numeric(d[c], errors="coerce")
        if x.notna().sum() == d[c].notna().sum():
            out[c] = x.astype(float)
        else:
            out[c] = d[c].astype(object).where(d[c].notna(), None).map(lambda v: None if v is None else str(v))
    return pd.DataFrame(out, index=d.index)


def ensure(project, building_table: pd.DataFrame, unit_m: float, cache: Path, repo: Path,
           mep_ifc: Path | None = None) -> Path | None:
    """Build the element centres (from the MEP model's shapes), the room columns and the wall / cell / deck columns
    of the pack's architectural model (ifc_lca/mep/arch.py) when missing or stale (parent process only)."""
    from ifc_lca.mep import arch

    rel = project.cfg.get("rooms_model")
    if not rel:
        return None
    src = repo / rel
    pq, meta = cache_paths(cache, project.model)
    recipe = project.cfg.get("plan_recipe")  # a plan agent's final recipe (ifc_lca/mep/plan.py), when given
    key = {"source": rel, "sha1": _sha1(src), "mep_ifc": mep_ifc.name if mep_ifc else None,
           "mep_sha1": _sha1(mep_ifc) if mep_ifc else None, "version": VERSION, "arch_version": arch.VERSION,
           "plan_recipe": recipe, "plan_recipe_sha1": _sha1(repo / recipe) if recipe else None}
    old = json.loads(meta.read_text()) if meta.exists() else {}
    if pq.exists() and all(old.get(k) == v for k, v in key.items()):
        return pq
    pos = building_table[["x", "y", "z"]].apply(pd.to_numeric, errors="coerce").rename(
        columns={"x": "cx", "y": "cy", "z": "cz"})
    cen = pd.DataFrame(index=building_table.index)
    if mep_ifc:
        cpq = cache / f"{project.model}__centres_{key['mep_sha1'][:12]}.parquet"  # shapes are slow to mesh
        if not cpq.exists():
            cache.mkdir(parents=True, exist_ok=True)
            arch.centres(mep_ifc, list(building_table.index), unit_m).to_parquet(cpq)
        cen = pd.read_parquet(cpq).reindex(building_table.index)
        pos = cen[["cx", "cy", "cz"]].fillna(pos)  # no shape: the placement origin stands in
    cen["centre_from"] = np.where(cen.get("cx", pd.Series(np.nan, index=cen.index)).notna(), "shape", "placement")
    sp = spaces(src)
    er = (element_rooms(pos.rename(columns={"cx": "x", "cy": "y", "cz": "z"}), sp, unit_m) if len(sp)
          else pd.DataFrame(index=pos.index))
    if recipe:  # the plan agent chose which elements bound, close and cover, the levels and the cut heights
        from ifc_lca.mep import plan

        o = plan.Facts(plan.build([src], cache))
        pin = plan.arch_inputs(o, plan.PlanRecipe.model_validate_json((repo / recipe).read_text()))
        sol, lv, cuts, tops = pin["sol"], pin["levels"], pin["cuts"], pin["tops"]
        cel = arch.cells(sol, lv, sp, pin["given"], pin["level_spaces"], cuts)
    else:
        sol, lv, cuts, tops = arch.solids(src), arch.levels_of(src), None, None
        cel = arch.cells(sol, lv, sp)
    ea = arch.element_arch(pos * unit_m, sol, cel, lv, cuts, tops)
    st = building_table[building_table.get("floor_class", pd.Series(dtype=object)) == "IfcBuildingStorey"]
    mep_storeys = (st.groupby("floor")["floor_z"].first().mul(unit_m).rename("z").reset_index()
                   .rename(columns={"floor": "name"}).sort_values("z") if len(st) else None)
    q = arch.quality(sol, cel, sp, lv, arch.census(src), (pos * unit_m).join(er).join(ea), mep_storeys, cuts)
    if recipe:
        q["plan_recipe"] = recipe
    quality_path(cache, project.model).write_text(json.dumps(q, ensure_ascii=False, indent=1, default=str))
    cache.mkdir(parents=True, exist_ok=True)
    _store(cen.join(er).join(ea)).to_parquet(pq)
    at, ct = arch.tables(sol, cel)
    _store(at).to_parquet(cache / f"{project.model}__arch.parquet")
    _store(ct).to_parquet(cache / f"{project.model}__cells.parquet")
    cols = {**{c: arch.meaning([c])[c] for c in cen.columns if c != "centre_from"},
            "centre_from": "shape = cx/cy/cz are the centre of the element's own shape; placement = it has no shape, "
                           "the placement origin stands in",
            **meaning(er.columns), **arch.meaning(ea.columns)}
    meta.write_text(json.dumps({**key, "spaces": len(sp), "solids": dict(sol.role.value_counts()),
                                "cells": len(cel), "columns": cols}, ensure_ascii=False, indent=1, default=int))
    return pq


def rooms_check(t: pd.DataFrame) -> pd.DataFrame:
    """Per architectural level: elements, share inside a space, share within 500 model length units of a footprint
    in plan."""
    d = pd.to_numeric(t["room1:distance"], errors="coerce")
    n = pd.to_numeric(t["room:in"], errors="coerce")
    g = pd.DataFrame({"level": t["room:level"].fillna("(no level)"), "inside": n > 0, "near": d <= 500})
    r = g.groupby("level").agg(elements=("inside", "size"), inside=("inside", "mean"),
                               within_500_units=("near", "mean"))
    return r.round(3).sort_values("elements", ascending=False)
