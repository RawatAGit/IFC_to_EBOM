"""Building-level facts of one MEP model, for a notebook or script. Facts only: no meaning, no thresholds.
The model is the data/<name>/ folder named by MEP_KIT_MODEL (default my_project).

    import ifc_lca.mep.kit as m
    m.table()              ONE building-wide table: every placed element (index token) x every feature of its class
                           (text values; "ABSENT" = the element has no such feature), plus ifc_class, world x, y, z
                           (mm), x_axis, z_axis and storey. Cheap (~0.4 GB); prefer it over loading class kits.
    m.classes()            placed element classes of the model -> member count
    m.elements()           every placed element: token, ifc_class, name, global_id
    m.load(cls)            the class kit (members x features), same API as the CodeAct scout kit (k.overview(), k.df,
                           k.num, k.placement(), k.ratios(), k.material, ...)
    m.storey()             token -> name of the spatial structure element that contains it
    m.systems()            token -> system (group) name; an element can belong to several systems
    m.covers()             covering token -> the element it covers (IfcRelCoversBldgElements)
    m.placement(tokens)    world origin x, y, z and axes of any element tokens, in the model's length unit (mm)
    m.con()                read-only DuckDB connection to the four tables (elements, attributes, relationships,
                           metadata), for anything the helpers do not cover
"""

from __future__ import annotations

import os
from functools import lru_cache

import pandas as pd

from ifc_lca.base.duckdb_engine import connect_four_tables
from ifc_lca.scout import views as _views
from ifc_lca.scout import kit as _kit

BUILDING = os.environ.get("MEP_KIT_MODEL", "my_project")


def table() -> pd.DataFrame:
    return pd.read_parquet(_kit.CACHE / f"{BUILDING}__ALL.parquet")


def con():
    return connect_four_tables(_kit.DATABASES[BUILDING], read_only=True)


def classes() -> dict[str, int]:
    return _kit.classes(BUILDING)


def load(ifc_class: str):
    return _views.wrap(_kit.load(BUILDING, ifc_class))


def _tok(s: pd.Series) -> pd.Series:
    return "step:" + s.astype("int64").astype(str)


@lru_cache(maxsize=1)
def elements() -> pd.DataFrame:
    cls = list(classes())
    c = con()
    df = c.execute(f"select step_id, ifc_class, name, global_id from elements where ifc_class in "
                   f"({', '.join('?' * len(cls))})", cls).df()
    df.insert(0, "token", _tok(df.pop("step_id")))
    return df.set_index("token")


def _pairs(rel_class: str, member_attr: str, target_attr: str) -> pd.DataFrame:
    return con().execute(
        """select m.target_step_id as "member", t.target_step_id as "target"
           from relationships m join relationships t on t.source_step_id = m.source_step_id
           where m.source_ifc_class = ? and m.attribute_name = ? and t.attribute_name = ?""",
        [rel_class, member_attr, target_attr]).df()


def _names(step_ids) -> pd.Series:
    ids = sorted({int(i) for i in step_ids})
    if not ids:
        return pd.Series(dtype=object)
    d = con().execute(f"select step_id, name from elements where step_id in ({', '.join('?' * len(ids))})", ids).df()
    return d.set_index("step_id")["name"]


@lru_cache(maxsize=1)
def storey() -> pd.Series:
    p = _pairs("IfcRelContainedInSpatialStructure", "RelatedElements", "RelatingStructure")
    s = p["target"].map(_names(p["target"]))
    return pd.Series(s.values, index=_tok(p["member"]), name="storey")


@lru_cache(maxsize=1)
def systems() -> pd.DataFrame:
    p = _pairs("IfcRelAssignsToGroup", "RelatedObjects", "RelatingGroup")
    return pd.DataFrame({"token": _tok(p["member"]), "system": p["target"].map(_names(p["target"])).values})


@lru_cache(maxsize=1)
def covers() -> pd.DataFrame:
    p = _pairs("IfcRelCoversBldgElements", "RelatedCoverings", "RelatingBuildingElement")
    return pd.DataFrame({"covering": _tok(p["member"]), "covered": _tok(p["target"])})


def placement(tokens) -> pd.DataFrame:
    """World placement of any element tokens (computed by the scout kit from the placement chain)."""
    small = min(classes().items(), key=lambda kv: kv[1])[0]
    return load(small).placement(tokens=list(tokens))
