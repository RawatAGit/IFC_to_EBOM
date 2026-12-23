"""Prototype CodeAct scout kit (2026-10-11): the data a scout explores, as tables.

A subagent acting as the scout imports this in its own Python. It is the "run_python"
environment of the planned CodeAct scout: the real v5 evidence, nothing interpreted.

    from ifc_lca.scout.kit import load
    k = load("my_project", "IfcBeam")
    k.overview()        # facts-only overview of the class (v5 overview + calibration)
    k.df                # members x features, display values (str; "ABSENT" when missing)
    k.num               # members x features, numbers (float; NaN when not a number)
    k.related           # member, token, direction (parent|child), related_class
    k.related_df(cls)   # display table of the related elements of one class
    k.related_num(cls)  # numeric table of the same
    k.layers            # member, i, material, thickness, thickness_unit, fraction, profile
    k.con()             # read-only DuckDB connection to the four tables (elements,
                        # attributes, relationships, metadata)

Loads are cached as pickles under runs/kit_cache (rebuilt when the four-table database is newer than the pickle;
a load in which a related class failed, e.g. MemoryError, is not cached and not reused).
"""

from __future__ import annotations

import math
import pickle
from collections import Counter
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[2]
CACHE = REPO / "runs" / "kit_cache"
# data/<project>/<file>.four_tables.duckdb is the model key <project>
DATABASES: dict[str, Path] = {p.parent.name: p for p in sorted((REPO / "data").glob("*/*.four_tables.duckdb"))}


@dataclass
class Kit:
    building: str
    ifc_class: str
    v5: object  # V5Evidence
    lk: object  # Linked
    _extra: dict = field(default_factory=dict)

    @property
    def ev(self):
        return self.v5.ev

    @property
    def members(self) -> list[str]:
        return list(self.ev.members)

    @property
    def database(self) -> Path:
        return DATABASES[self.building]

    def con(self):
        from ifc_lca.base.duckdb_engine import connect_four_tables

        return connect_four_tables(self.database, read_only=True)

    def overview(self) -> dict:
        from ifc_lca.engine.evidence_core import build_overview
        from ifc_lca.engine import facts as facts_mod

        ov = build_overview(self.ev)
        ov["mesh_status"] = dict(Counter(self.ev.value("geom:mesh_status", m).display_value for m in self.members))
        if self.v5.multi_readings:
            ov["features_stated_several_times"] = self.v5.multi_readings
        cal = facts_mod.calibration(self.ev)
        if cal.get("features"):
            ov["calibration"] = cal
        lk = self.lk
        ov["related_elements"] = {
            "members_with_children": len(lk.children_of),
            "child_classes": dict(Counter(lk.token_class[c] for c in lk.all_children())),
            "members_with_parent": len(lk.parent_of),
            "parent_classes": dict(Counter(lk.token_class[p] for p in lk.all_parents())),
            "load_errors": dict(lk.load_errors),
        }
        return ov

    @staticmethod
    def _tables(ev, tokens) -> tuple[pd.DataFrame, pd.DataFrame]:
        from ifc_lca.core.physics.quantities import numeric_value

        disp, num = {}, {}
        for f in ev.feature_ids:
            col = ev.values.get(f, {})
            d, n = [], []
            for m in tokens:
                v = col.get(m)
                d.append("ABSENT" if v is None else v.display_value)
                x = None if v is None else numeric_value(v)
                n.append(float(x) if x is not None and math.isfinite(x) else math.nan)
            disp[f], num[f] = d, n
        return pd.DataFrame(disp, index=list(tokens)), pd.DataFrame(num, index=list(tokens))

    @cached_property
    def _own(self):
        return self._tables(self.ev, self.members)

    @property
    def df(self) -> pd.DataFrame:
        return self._own[0]

    @property
    def num(self) -> pd.DataFrame:
        return self._own[1]

    @cached_property
    def related(self) -> pd.DataFrame:
        rows = []
        for m, ps in self.lk.parent_of.items():
            rows += [(m, p, "parent", self.lk.token_class.get(p)) for p in ps]
        for m, cs in self.lk.children_of.items():
            rows += [(m, c, "child", self.lk.token_class.get(c)) for c in cs]
        return pd.DataFrame(rows, columns=["member", "token", "direction", "related_class"])

    def _related_tables(self, cls: str):
        key = ("rel", cls)
        if key not in self._extra:
            ev = self.lk.by_class.get(cls)
            if ev is None:
                raise KeyError(f"no loaded evidence for related class {cls}; loaded: {sorted(self.lk.by_class)}")
            toks = sorted(set(self.related.loc[self.related.related_class == cls, "token"]))
            self._extra[key] = self._tables(ev, toks)
        return self._extra[key]

    def related_df(self, cls: str) -> pd.DataFrame:
        return self._related_tables(cls)[0]

    def related_num(self, cls: str) -> pd.DataFrame:
        return self._related_tables(cls)[1]

    @cached_property
    def layers(self) -> pd.DataFrame:
        from ifc_lca.engine.executor import flatten_material_graph

        rows = []
        unit = self.ev.length_unit_label()
        for m in self.members:
            v = self.ev.value("material:signature", m)
            if v.state not in ("observed", "multi"):
                continue
            p = v.value
            sig = p.get("structured") if isinstance(p, dict) else (
                [i.get("structured") for i in p if isinstance(i, dict)] if isinstance(p, list) else None)
            for i, c in enumerate(flatten_material_graph(sig, unit)):
                vals = c.get("values", {})
                rows.append((m, i, c.get("token"), vals.get("thickness"), vals.get("thickness_unit"),
                             vals.get("fraction"), vals.get("profile")))
        return pd.DataFrame(rows, columns=["member", "i", "material", "thickness", "thickness_unit", "fraction",
                                           "profile"])


def load(building: str, ifc_class: str, *, fresh: bool = False) -> Kit:
    from ifc_lca.engine.evidence import build_linked, load_class_evidence

    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / f"{building}__{ifc_class}.pkl"
    stale = path.exists() and path.stat().st_mtime < Path(DATABASES[building]).stat().st_mtime  # database rebuilt
    if path.exists() and not fresh and not stale:
        with path.open("rb") as fh:
            v5, lk = pickle.load(fh)
        if not lk.load_errors:
            return Kit(building, ifc_class, v5, lk)
    # a related class that failed to load (e.g. MemoryError) is never cached: the next load tries again (2026-10-24)
    v5 = load_class_evidence(DATABASES[building], ifc_class, building)
    lk = build_linked(v5.ev)
    if not lk.load_errors:
        tmp = path.with_suffix(".pkl.tmp")
        try:
            with tmp.open("wb") as fh:  # atomic: a failed dump never leaves a truncated cache
                pickle.dump((v5, lk), fh, protocol=pickle.HIGHEST_PROTOCOL)
            tmp.replace(path)
        except OSError:  # a read-only cache (the agent's sandbox): the kit is used from memory
            pass
    return Kit(building, ifc_class, v5, lk)


SPATIAL = ("IfcSite", "IfcBuilding", "IfcBuildingStorey", "IfcSpace", "IfcOpeningElement", "IfcProject",
           "IfcAnnotation", "IfcGrid", "IfcVirtualElement")


def classes(building: str) -> dict[str, int]:
    """The placed element classes of a model (spatial structure, openings, annotations left out)."""
    from ifc_lca.base.duckdb_engine import connect_four_tables

    con = connect_four_tables(DATABASES[building], read_only=True)
    try:
        rows = con.execute(
            "SELECT source_ifc_class, count(DISTINCT source_step_id) FROM relationships "
            "WHERE attribute_name = 'ObjectPlacement' AND source_ifc_class NOT IN (SELECT unnest(?)) "
            "GROUP BY 1 ORDER BY 2 DESC", [list(SPATIAL)]).fetchall()
    finally:
        con.close()
    return {c: n for c, n in rows}
