"""General data views for the harness scout (2026-10-11): facts, never interpretations.

``HKit`` extends the prototype kit with views the 86-class scouting asked for most (SYNTHESIS §7). Each view
is arithmetic or IFC structure only: no material, class, vendor or project names, no thresholds that
decide meaning, no parsing of text. The scout decides what the facts mean.

    k.material            member -> decoded IFC material name(s) (" | " between layers/constituents)
    k.ratios(a, b, by=)   quantiles of a / b per group (a, b, by: feature ids or member-indexed Series)
    k.implied(mass=)      per member: measured volume, surface, length, volume / (surface/2), volume / length
                          (and mass / volume when a mass feature is given)
    k.parent_value(f)     per member: a feature of its parent element
    k.children_sum(cls, f) per member: sum of a feature over its children of one class
    k.stamped()           numeric features whose value is identical on all members sharing a parent
    k.resolution(f)       smallest step between the distinct values of a numeric feature
    k.copies(f)           other numeric features equal to f (within the coarser step) on most members
    k.shape_items()       per member: shape representation items by representation and item class,
                          a mapped item counted with the class it maps to
    k.placement(tokens=)  world origin and axes of members (or any element tokens), in the model's length unit
    k.position(tokens=)   world bounding box, centre and distance to the building outline (metres, from the
                          world meshes; empty when the building's positions file is missing)
    k.census_volume(tokens=)  per element: the volume an optional census measured on its world mesh by ray
                          casting (also for open shells, which carry no geom:volume_m3), with the mesh's signed
                          volume, open edges, share of dropped rays and box fill; billable as the member / child
                          feature geom:census_volume_m3
    k.siblings(f, of=, scale=, area=)  per member: the parent's value of f, the sum of a thickness over the
                          member's closed-mesh siblings, the residual (parent minus siblings), the member's
                          surface and its ratio to the parent's area feature
    k.overview()          the prototype overview without the features no member has (listed by name only)
"""

from __future__ import annotations

from collections import defaultdict
from functools import cached_property

import numpy as np
import pandas as pd

from ifc_lca.scout.kit import Kit

CENSUS_FEATURE = "geom:census_volume_m3"  # the census volume as an element feature (P9, 2026-10-26)
CENSUS_METHOD = "census volume, world mesh (ray cast; measured on open shells too)"
CENSUS_COLUMNS = ["volume_m3", "mesh_volume_m3", "open_edges", "bad_rays", "box_fill"]
POSITION_COLUMNS = ["model", "token", "x_min", "y_min", "z_min", "x_max", "y_max", "z_max", "cx", "cy", "cz",
                    "outline_dist_m", "centre_outline_dist_m", "building_x_min", "building_y_min",
                    "building_x_max", "building_y_max", "z_ground"]


class HKit(Kit):
    # ---------------------------------------------------------------- tables

    def _col(self, x, name: str = "value") -> pd.Series:
        """A feature id -> its numeric column; a Series -> aligned to the members."""
        if isinstance(x, str):
            return self.num[x] if x in self.num else pd.Series(np.nan, index=self.members, name=x)
        return pd.Series(x, name=getattr(x, "name", None) or name).reindex(self.members)

    def _group(self, by) -> pd.Series | list:
        if by is None:
            return pd.Series("all", index=self.members, name="group")
        items = by if isinstance(by, list) else [by]
        cols = [self.df[b] if isinstance(b, str) and b in self.df else
                (self.material if isinstance(b, str) and b == "material" else pd.Series(b).reindex(self.members))
                for b in items]
        return cols[0].rename("group") if len(cols) == 1 else [c.rename(str(i)) for i, c in enumerate(cols)]

    @cached_property
    def material(self) -> pd.Series:
        lay = self.layers
        names = lay.dropna(subset=["material"]).groupby("member")["material"].agg(lambda s: " | ".join(map(str, s)))
        return names.reindex(self.members).fillna("ABSENT").rename("material")

    def ratios(self, a, b, by=None) -> pd.DataFrame:
        """a / b per group: members, both positive, quantiles; zero / missing counts kept visible."""
        num, den = self._col(a, "a"), self._col(b, "b")
        g = self._group(by)
        frame = pd.DataFrame({"a": num, "b": den})
        keys = [g] if isinstance(g, pd.Series) else g
        for i, key in enumerate(keys):
            frame[f"g{i}"] = key.values
        gcols = [c for c in frame if c.startswith("g")]
        rows = []
        for key, part in frame.groupby(gcols, dropna=False):
            ok = part[(part.a > 0) & (part.b > 0)]
            r = (ok.a / ok.b) if len(ok) else pd.Series(dtype=float)
            q = r.quantile([0, 0.1, 0.5, 0.9, 1]).tolist() if len(r) else [np.nan] * 5
            rows.append({"group": key if len(gcols) > 1 else key[0], "members": len(part), "both_positive": len(ok),
                         "a_zero": int((part.a == 0).sum()), "a_missing": int(part.a.isna().sum()),
                         "b_zero": int((part.b == 0).sum()), "b_missing": int(part.b.isna().sum()),
                         "min": q[0], "p10": q[1], "median": q[2], "p90": q[3], "max": q[4],
                         "sum_ratio": ok.a.sum() / ok.b.sum() if len(ok) else np.nan})
        return pd.DataFrame(rows).sort_values("members", ascending=False).reset_index(drop=True)

    def implied(self, mass=None) -> pd.DataFrame:
        """Measured-shape facts per member; volume / (surface/2) is a plate's thickness, volume / length a bar's
        section (both only meaningful for the shapes they describe)."""
        v, s, length = (self._col(f) for f in ("geom:volume_m3", "geom:surface_area_m2", "geom:principal_length_m"))
        out = pd.DataFrame({"volume_m3": v, "surface_m2": s, "length_m": length,
                            "plate_thickness_m": v / (s / 2), "bar_section_m2": v / length})
        if mass is not None:
            out["mass_per_volume"] = self._col(mass) / v
        return out.replace([np.inf, -np.inf], np.nan)

    # ---------------------------------------------------------------- hierarchy

    def parent_value(self, feature: str) -> pd.Series:
        """A feature of each member's parent (numeric when it is a number, else its display value)."""
        out = {}
        for m in self.members:
            for p in self.lk.parent_of.get(m, [])[:1]:
                v = self.lk.value(p, feature) if hasattr(self.lk, "value") else None
                out[m] = getattr(v, "display_value", v) if v is not None else None
        s = pd.Series(out, dtype=object).reindex(self.members)
        num = pd.to_numeric(s, errors="coerce")
        return (num if num.notna().sum() >= s.notna().sum() and s.notna().any() else s).rename(f"parent:{feature}")

    def children_sum(self, child_class: str, feature: str) -> pd.Series:
        num = self.related_num(child_class)
        col = num[feature] if feature in num else pd.Series(dtype=float)
        rel = self.related[(self.related.direction == "child") & (self.related.related_class == child_class)]
        sums = rel.assign(v=rel.token.map(col)).groupby("member")["v"].sum(min_count=1)
        return sums.reindex(self.members).rename(f"children_sum:{child_class}/{feature}")

    def _parent_first(self, features) -> pd.Series:
        """parent_value of one feature or, for a list, the first feature each member's parent has."""
        cols = [pd.to_numeric(self.parent_value(f), errors="coerce") for f in ([features] if isinstance(features, str) else features)]
        out = cols[0]
        for c in cols[1:]:
            out = out.combine_first(c)
        return out

    def siblings(self, parent_feature, of: str | pd.Series | None = None, scale: float = 1.0, area=None) -> pd.DataFrame:
        """Per member, against the other members of its parent: ``parent_value`` (the parent's ``parent_feature``
        times ``scale``, e.g. 0.001 to turn a stated mm thickness into m), ``siblings_closed`` (how many siblings
        have a measured volume), ``siblings_sum`` (sum of ``of`` over those closed siblings; default
        ``implied().plate_thickness_m`` = volume / (surface/2)), ``residual`` (parent_value - siblings_sum: what
        the closed siblings leave of the parent's stated thickness), ``surface_m2`` of the member and, when
        ``area`` names a parent feature, ``parent_area`` and ``surface_over_area`` (a shell with both faces
        measured reads about 2). ``parent_feature`` and ``area`` may be lists: each member's parent gives the first
        feature it has (parents of different classes name their properties differently). Example: a member with no volume (open shell) in a stack of closed layers:
        ``k.siblings("pset:<set>/<thickness>", scale=0.001, area="pset:<set>/<net area>")``."""
        parent = pd.Series({m: ps[0] for m, ps in self.lk.parent_of.items() if ps}).reindex(self.members)
        pv = self._parent_first(parent_feature) * scale
        val = self.implied().plate_thickness_m if of is None else self._col(of)
        closed = (self._col("geom:volume_m3") > 0) & val.notna()
        tot = val.where(closed, 0.0).groupby(parent).sum()
        n = closed.groupby(parent).sum()
        out = pd.DataFrame({"parent": parent, "parent_value": pv,
                            "siblings_closed": parent.map(n) - closed.astype(int), "siblings_sum": parent.map(tot) - val.where(closed, 0.0)})
        out["residual"] = out.parent_value - out.siblings_sum
        out["surface_m2"] = self._col("geom:surface_area_m2")
        if area is not None:
            out["parent_area"] = self._parent_first(area)
            out["surface_over_area"] = out.surface_m2 / out.parent_area
        return out.replace([np.inf, -np.inf], np.nan)

    def stamped(self, min_children: int = 2) -> pd.DataFrame:
        """For each numeric feature: among parents with >= min_children members of this class, how many give
        every one of those members the same nonzero value (a value of the parent copied onto its children?)."""
        parent = {m: ps[0] for m, ps in self.lk.parent_of.items() if ps and m in self.num.index}
        groups = defaultdict(list)
        for m, p in parent.items():
            groups[p].append(m)
        groups = {p: ms for p, ms in groups.items() if len(ms) >= min_children}
        rows = []
        for f in self.num.columns:
            col = self.num[f]
            if col.notna().sum() == 0:
                continue
            same = checked = 0
            for ms in groups.values():
                vals = col.loc[ms].dropna()
                if len(vals) < min_children or (vals == 0).all():
                    continue
                checked += 1
                same += int(vals.nunique() == 1)
            if checked:
                rows.append({"feature": f, "parents_checked": checked, "all_children_same": same,
                             "share": same / checked})
        cols = ["feature", "parents_checked", "all_children_same", "share"]
        return pd.DataFrame(rows, columns=cols).sort_values("share", ascending=False).reset_index(drop=True)

    # ---------------------------------------------------------------- numbers

    def resolution(self, feature: str) -> float | None:
        vals = np.unique(self.num[feature].dropna().to_numpy())
        if len(vals) < 2:
            return None
        gaps = np.diff(vals)
        gaps = gaps[gaps > 1e-12]
        return float(np.round(gaps.min(), 12)) if len(gaps) else None

    def copies(self, feature: str, min_share: float = 0.95) -> pd.DataFrame:
        """Numeric features equal to ``feature`` within the coarser of the two resolutions, on members where
        both are present."""
        base = self.num[feature]
        rb = self.resolution(feature) or 0.0
        rows = []
        for f in self.num.columns:
            if f == feature:
                continue
            other = self.num[f]
            both = base.notna() & other.notna()
            if both.sum() == 0:
                continue
            tol = max(rb, self.resolution(f) or 0.0) * 0.51 + 1e-9
            share = float((np.abs(base[both] - other[both]) <= tol).mean())
            if share >= min_share:
                rows.append({"feature": f, "members_both": int(both.sum()), "share_equal": share})
        return pd.DataFrame(rows, columns=["feature", "members_both", "share_equal"])

    # ---------------------------------------------------------------- IFC structure

    def _sql_members(self, con, tokens) -> None:
        con.register("_tok", pd.DataFrame({"t": list(tokens)}))

    def shape_items(self) -> pd.DataFrame:
        """member, representation (identifier), item_class, n. A mapped item reads 'IfcMappedItem>Inner'."""
        con = self.con()
        try:
            self._sql_members(con, self.members)
            reps = con.execute("""
                SELECT e.source_entity_token AS member, sr.target_entity_token AS sr
                FROM relationships e JOIN _tok ON e.source_entity_token = _tok.t
                JOIN relationships sr ON sr.source_entity_token = e.target_entity_token
                     AND sr.attribute_name = 'Representations'
                WHERE e.attribute_name = 'Representation'""").df()
            ident = dict(con.execute("""SELECT entity_token, value_text FROM attributes
                WHERE ifc_class = 'IfcShapeRepresentation' AND attribute_name = 'RepresentationIdentifier'""").fetchall())
            items = con.execute("""SELECT source_entity_token, target_entity_token, target_ifc_class FROM relationships
                WHERE source_ifc_class = 'IfcShapeRepresentation' AND attribute_name = 'Items'""").df()
            mapped = con.execute("""
                SELECT mi.source_entity_token AS mi, it.target_ifc_class AS inner
                FROM relationships mi
                JOIN relationships mr ON mr.source_entity_token = mi.target_entity_token
                     AND mr.attribute_name = 'MappedRepresentation'
                JOIN relationships it ON it.source_entity_token = mr.target_entity_token AND it.attribute_name = 'Items'
                WHERE mi.source_ifc_class = 'IfcMappedItem' AND mi.attribute_name = 'MappingSource'""").df()
        finally:
            con.close()
        inner = mapped.groupby("mi")["inner"].agg(lambda s: "+".join(sorted(set(s)))).to_dict()
        items = items.rename(columns={"source_entity_token": "sr", "target_entity_token": "item", "target_ifc_class": "cls"})
        frame = reps.merge(items, on="sr", how="left")
        frame["representation"] = frame.sr.map(ident).fillna("?")
        frame["item_class"] = [f"{c}>{inner.get(i, '?')}" if c == "IfcMappedItem" else c
                               for c, i in zip(frame.cls, frame.item)]
        out = frame.dropna(subset=["cls"]).groupby(["member", "representation", "item_class"]).size()
        return out.rename("n").reset_index()

    def placement(self, tokens=None) -> pd.DataFrame:
        """World origin (x, y, z) and local x / z axes of each element's ObjectPlacement chain, in the model's
        length unit. ``tokens`` defaults to the members; any element tokens of the model work."""
        con = self.con()
        try:
            return world_placement(con, list(self.members if tokens is None else tokens))
        finally:
            con.close()

    def position(self, tokens=None) -> pd.DataFrame:
        """World bounding box (x/y/z_min, x/y/z_max), centre (cx, cy, cz), ``outline_dist_m`` (horizontal distance from
        the nearest part of the element's own plan to the outside of the building footprint: 0 = some part reaches the
        outline, e.g. an inner wall whose end meets the facade), ``centre_outline_dist_m`` (the same from its box
        centre: how far it lies inside the plan), the building's footprint box and ``z_ground``, in metres,
        indexed by token (default: the members; any element tokens of this model work). From the optional
        positions file (``runs/crossmodel_harness_20261011/positions/<model>.parquet``). An element without a mesh has no row; if the file is missing the frame
        is empty with these columns (nothing is raised)."""
        from ifc_lca.scout.scout import POSITIONS

        path = POSITIONS / f"{self.building}.parquet"
        if not path.exists():
            return pd.DataFrame(columns=POSITION_COLUMNS).set_index("token").drop(columns="model")
        p = pd.read_parquet(path)
        p = p[p.model == self.building]
        keep = set(self.members if tokens is None else tokens)
        return p[p.token.isin(keep)].set_index("token").drop(columns="model")

    def census_volume(self, tokens=None) -> pd.DataFrame:
        """Per element token (default: the members; any element tokens of this model work): ``volume_m3`` as the
        optional census measured it on the world mesh by ray casting (open shells included, which have no
        geom:volume_m3), ``mesh_volume_m3`` (the mesh's signed volume), ``open_edges``, ``bad_rays`` (share of rays
        dropped) and ``box_fill`` (volume / the box in its own axes), and ``method``. From
        ``runs/crossmodel_harness_20261011/census/<model>/elements.parquet``; empty with these
        columns when the file is missing. The same volume is the feature ``geom:census_volume_m3`` of the members and their related elements (a rule can bill it)."""
        from ifc_lca.scout.scout import CENSUS

        path = CENSUS / self.building / "elements.parquet"
        empty = pd.DataFrame(columns=["token", *CENSUS_COLUMNS, "method"]).set_index("token")
        if not path.exists():
            return empty
        c = pd.read_parquet(path).reindex(columns=["model", "token", *CENSUS_COLUMNS])  # older files: fewer columns
        c = c[(c.model == self.building) & c.volume_m3.notna()]
        keep = set(self.members if tokens is None else tokens)
        out = c[c.token.isin(keep)].set_index("token").drop(columns="model")
        return out.assign(method=CENSUS_METHOD) if len(out) else empty

    def add_census_feature(self) -> int:
        """Puts the census volume (``census_volume``) on the member and related-element evidence as
        ``geom:census_volume_m3`` (only where it is positive), so a rule can bill it like any measured feature.
        Returns how many elements got it."""
        from ifc_lca.base.geometry_store import _feature_value

        evs = {id(e): e for e in [self.ev, *self.lk.by_class.values()]}.values()
        tokens = set(self.members) | {t for e in evs for t in e.members}
        vol = self.census_volume(tokens).volume_m3
        vol = vol[vol > 0]
        n = 0
        for e in evs:
            col = {t: _feature_value(float(vol[t])) for t in e.members if t in vol.index}
            if col:
                e.values[CENSUS_FEATURE] = col
                e.feature_ids = tuple(sorted(e.values))
                n += len(col)
        if n:
            self.__dict__.pop("_own", None)  # rebuilt with the new feature
            self._extra.clear()
        return n

    # ---------------------------------------------------------------- overview

    def overview(self) -> "Overview":
        ov = super().overview()
        feats = ov.get("features") or []
        empty = [f["feature_id"] for f in feats if not f.get("present")]
        if empty:
            ov["features"] = [f for f in feats if f.get("present")]
            ov["features_no_member_has"] = empty
        return Overview(ov)


def world_placement(con, tokens: list[str]) -> pd.DataFrame:
    """World origin (x, y, z) and local x / z axes of the ObjectPlacement chain of any element tokens, in the
    model's length unit, from an open four-table connection."""
    con.register("_tok", pd.DataFrame({"t": list(tokens)}))
    own = dict(con.execute("""SELECT r.source_entity_token, r.target_entity_token FROM relationships r
        JOIN _tok ON r.source_entity_token = _tok.t WHERE r.attribute_name = 'ObjectPlacement'""").fetchall())
    lp = con.execute("""SELECT source_entity_token, attribute_name, target_entity_token FROM relationships
        WHERE source_ifc_class = 'IfcLocalPlacement'
          AND attribute_name IN ('PlacementRelTo', 'RelativePlacement')""").fetchall()
    ax = con.execute("""SELECT source_entity_token, attribute_name, target_entity_token FROM relationships
        WHERE source_ifc_class IN ('IfcAxis2Placement3D', 'IfcAxis2Placement2D')
          AND attribute_name IN ('Location', 'Axis', 'RefDirection')""").fetchall()
    coords = con.execute("""SELECT entity_token, CAST(attribute_ordinal AS INTEGER), numeric_value FROM attributes
        WHERE attribute_name IN ('Coordinates', 'DirectionRatios')
          AND ifc_class IN ('IfcCartesianPoint', 'IfcDirection')""").fetchall()
    vec = defaultdict(dict)
    for t, i, v in coords:
        vec[t][i] = v
    vec = {t: np.array([d.get(0, 0.0), d.get(1, 0.0), d.get(2, 0.0)], float) for t, d in vec.items()}
    rel = defaultdict(dict)
    for s, a, t in lp:
        rel[s][a] = t
    axes = defaultdict(dict)
    for s, a, t in ax:
        axes[s][a] = t
    memo: dict[str, np.ndarray] = {}

    def local(a2p: str | None) -> np.ndarray:
        m = np.eye(4)
        if a2p is None:
            return m
        d = axes.get(a2p, {})
        z = vec.get(d.get("Axis"), np.array([0.0, 0.0, 1.0]))
        x = vec.get(d.get("RefDirection"), np.array([1.0, 0.0, 0.0]))
        z = z / (np.linalg.norm(z) or 1.0)
        x = x - np.dot(x, z) * z
        x = x / (np.linalg.norm(x) or 1.0)
        m[:3, 0], m[:3, 1], m[:3, 2] = x, np.cross(z, x), z
        m[:3, 3] = vec.get(d.get("Location"), np.zeros(3))
        return m

    def world(p: str, depth: int = 0) -> np.ndarray:
        if p in memo:
            return memo[p]
        d = rel.get(p, {})
        parent = d.get("PlacementRelTo")
        m = local(d.get("RelativePlacement"))
        if parent and depth < 64:
            m = world(parent, depth + 1) @ m
        memo[p] = m
        return m

    rows = []
    for t in tokens:
        p = own.get(t)
        if p is None:
            rows.append({"token": t})
            continue
        m = world(p)
        rows.append({"token": t, "x": m[0, 3], "y": m[1, 3], "z": m[2, 3],
                     "x_axis": tuple(np.round(m[:3, 0], 4)), "z_axis": tuple(np.round(m[:3, 2], 4))})
    return pd.DataFrame(rows).set_index("token")


def _short(v, n: int = 28) -> str:
    t = str(v).replace("\n", " ")
    return t if len(t) <= n else t[: n - 1] + "…"


def _num(x) -> str:
    return "–" if x is None else f"{x:.4g}" if isinstance(x, (int, float)) else str(x)


class Overview(dict):
    """The overview dict, displayed compactly: one line per feature. Every key and value is still there
    (ov["features"], ov["calibration"], ...)."""

    def __repr__(self) -> str:
        lines = [f"{self.get('ifc_class')} in {self.get('building')}: {self.get('n_members')} members; "
                 f"units {_short(self.get('project_units'), 300)}",
                 f"structure {_short(self.get('structure'), 400)}",
                 f"related {_short(self.get('related_elements'), 400)}", "",
                 "feature | present | distinct | numeric min / median / max (zeros) | top values (count)"]
        for f in self.get("features", []):
            num = f.get("numeric") or {}
            nums = (f"{_num(num.get('min'))} / {_num(num.get('median'))} / {_num(num.get('max'))} "
                    f"({num.get('n_zero', 0)})") if num else ""
            tops = ("decoded in k.material" if f["feature_id"] == "material:signature" else
                    ", ".join(f"{_short(t.get('value'), 22)} ({t.get('n')})" for t in (f.get("top_values") or [])[:3]))
            lines.append(f"{f['feature_id']} | {f.get('present')} | {f.get('distinct')} | {nums} | {tops}")
        if self.get("features_no_member_has"):
            lines.append(f"no member has: {', '.join(self['features_no_member_has'])}")
        cal = (self.get("calibration") or {}).get("features") or []
        if cal:
            lines += ["", "calibration: feature / shape as [p10, median, p90, n] (see ov['calibration']['meaning'])"]
            for c in cal:
                parts = [f"{k[4:]} {[_num(x) for x in c[k]]}" for k in ("per_volume", "per_length", "per_surface")
                         if c.get(k)]
                lines.append(f"{c['fact_id'].removeprefix('calibration:')} | " + " | ".join(parts))
        lines += ["", "full details: ov['features'][i], ov['calibration'], ov['structure'], ov['related_elements']"]
        return "\n".join(lines)


def wrap(kit: Kit) -> HKit:
    return HKit(kit.building, kit.ifc_class, kit.v5, kit.lk)
