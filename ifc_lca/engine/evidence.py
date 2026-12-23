"""v5 evidence: the v4 class evidence plus closedness, split multi-readings and the
linked parent/child evidence (plan WP1.4, WP1.9, D4).

Facts only. Nothing here reads a name, a class or a vendor to decide meaning.
"""

from __future__ import annotations

import dataclasses
import json
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ifc_lca.base.duckdb_engine import connect_four_tables
from ifc_lca.base.geometry_store import load_geometry
from ifc_lca.base.models import FeatureValue
from ifc_lca.core.physics.quantities import numeric_value
from ifc_lca.engine.evidence_core import (
    GEOM_MESH_STATUS,
    STRUCT_HAS_REPRESENTATION,
    ClassEvidence,
    build_class_evidence,
)

_ABSENT = FeatureValue(state="absent", value=None, display_value="ABSENT")
MULTI_SEPARATOR = "#"  # fid#1, fid#2: the k-th reading of a feature stated several times
# IFC schema: the spatial structure (not physical related elements).
SPATIAL_STRUCTURE_CLASSES = frozenset(
    {"IfcProject", "IfcSite", "IfcBuilding", "IfcBuildingStorey", "IfcSpace", "IfcSpatialZone"}
)
MESH_STATUS_CLOSED, MESH_STATUS_OPEN, MESH_STATUS_NONE = "mesh", "open_mesh_no_volume", "no_mesh"
# IFC schema convention (RepresentationIdentifier): representations that draw no 3D body.
# An element whose representations are all of these (an axis, a footprint, a bounding box)
# has no body (night 10-09 P2: 2,161 axis-only containers counted as shaped).
NON_BODY_REPRESENTATIONS = frozenset(
    {"axis", "footprint", "box", "annotation", "profile", "reference", "cog", "clearance", "lighting"}
)
MATERIAL_GRAPH_FEATURE = "material:signature"
STRUCT_MATERIAL_FROM_TYPE = "struct:material_from_type"


def observed(value: FeatureValue) -> bool:
    return value.state in ("observed", "multi")


def _numeric_readings(value: FeatureValue) -> list[float]:
    if value.state != "multi" or not isinstance(value.value, list):
        return []
    out = []
    for payload in value.value:
        x = numeric_value(FeatureValue(state="observed", value=payload, display_value=""))
        if x is None:
            return []
        out.append(x)
    return out


def _reading(x: float) -> FeatureValue:
    return FeatureValue(
        state="observed",
        value={"kind": "real", "text": None, "numeric": x, "bool": None},
        display_value=repr(x),
    )


def split_multi_readings(values: dict[str, dict[str, FeatureValue]]) -> dict[str, list[str]]:
    """WP1.9: a quantity stated several times on one member (e.g. once per unit) reads as
    ``multi`` and has no single number. Add ``<fid>#k`` = the k-th numeric reading, in the
    order the model states them, so an agent can pick one with its own si_scale.
    Returns {fid: [added ids]}; mutates ``values``."""
    added: dict[str, list[str]] = {}
    for fid in list(values):
        per_member = {m: _numeric_readings(v) for m, v in values[fid].items()}
        per_member = {m: xs for m, xs in per_member.items() if len(xs) >= 2}
        if not per_member:
            continue
        k_max = max(len(xs) for xs in per_member.values())
        ids = []
        for k in range(k_max):
            new = f"{fid}{MULTI_SEPARATOR}{k + 1}"
            values[new] = {m: _reading(xs[k]) for m, xs in per_member.items() if k < len(xs)}
            ids.append(new)
        added[fid] = ids
    return added


def multi_reading_facts(ev: ClassEvidence, added: dict[str, list[str]]) -> list[dict[str, Any]]:
    """Ratio of each later reading to the first one (a constant 1e9 says: another unit)."""
    out = []
    for fid, ids in sorted(added.items()):
        first = ev.values.get(ids[0], {})
        entry: dict[str, Any] = {"feature_id": fid, "readings": ids, "n_members": len(first)}
        for later in ids[1:]:
            ratios = Counter()
            for m, v in ev.values.get(later, {}).items():
                a, b = numeric_value(first.get(m, _ABSENT)), numeric_value(v)
                if a and b:
                    ratios[float(f"{b / a:.4g}")] += 1
            entry[f"{later} / {ids[0]}"] = dict(ratios.most_common(4))
        out.append(entry)
    return out


@dataclass
class V5Evidence:
    """The class evidence (v4 ClassEvidence) and what v5 adds to it."""

    ev: ClassEvidence
    open_edges: dict[str, int] = field(default_factory=dict)
    multi_readings: list[dict[str, Any]] = field(default_factory=list)


def mesh_status(open_edges: dict[str, int], volumes: dict[str, FeatureValue], member: str) -> str:
    if numeric_value(volumes.get(member, _ABSENT)) is not None:
        return MESH_STATUS_CLOSED
    if open_edges.get(member, 0) > 0:
        return MESH_STATUS_OPEN
    return MESH_STATUS_NONE


def enrich(ev: ClassEvidence, open_edges: dict[str, int]) -> V5Evidence:
    """Closedness status (D4) and split multi-readings (WP1.9) on a v4 ClassEvidence.
    Updates ``ev.values`` in place (no copy: large classes are near the memory limit)."""
    values = ev.values
    volumes = values.get("geom:volume_m3", {})
    values[GEOM_MESH_STATUS] = {
        m: FeatureValue(
            state="observed",
            value={"kind": "text", "text": s, "numeric": None, "bool": None},
            display_value=s,
        )
        for m in ev.members
        for s in [mesh_status(open_edges, volumes, m)]
    }
    added = split_multi_readings(values)
    kinds = {k: set(v) for k, v in ev.measure_kinds.items()}
    for fid, ids in added.items():
        for new in ids:
            if fid in kinds:
                kinds[new] = set(kinds[fid])
    out = dataclasses.replace(
        ev, values=values, feature_ids=tuple(sorted(values)), measure_kinds=kinds
    )
    return V5Evidence(out, dict(open_edges), multi_reading_facts(out, added))


def representation_identifiers(database: Path, members) -> dict[str, list[str | None]]:
    """member -> RepresentationIdentifier of each of its shape representations (schema facts)."""
    con = connect_four_tables(database, read_only=True)
    try:
        rows = con.execute(
            """
            SELECT e.entity_token, ai.value_text
            FROM elements e
            JOIN relationships r1 ON r1.source_step_id = e.step_id AND r1.attribute_name = 'Representation'
            JOIN relationships r2 ON r2.source_step_id = r1.target_step_id AND r2.attribute_name = 'Representations'
            LEFT JOIN attributes ai ON ai.step_id = r2.target_step_id AND ai.attribute_name = 'RepresentationIdentifier'
            WHERE e.entity_token IN (SELECT unnest(?::VARCHAR[]))
            """,
            [list(members)],
        ).fetchall()
    finally:
        con.close()
    out: dict[str, list[str | None]] = defaultdict(list)
    for token, ident in rows:
        out[str(token)].append(None if ident is None else str(ident))
    return dict(out)


def body_representation(identifiers: list[str | None], mesh: str) -> str:
    """'yes' when a representation can draw a body (an identifier outside the non-body set, or
    none given: unknown counts as a body) or a mesh was measured; 'no' otherwise."""
    if mesh != MESH_STATUS_NONE:
        return "yes"
    return "yes" if any(i is None or i.strip().lower() not in NON_BODY_REPRESENTATIONS for i in identifiers) else "no"


def apply_body_representation(ev: ClassEvidence, identifiers: dict[str, list[str | None]]) -> int:
    """Replace the v4 has_representation (any Representation row) by the body test. Returns the
    number of members that change from yes to no."""
    col = ev.values.setdefault(STRUCT_HAS_REPRESENTATION, {})
    changed = 0
    for m in ev.members:
        new = body_representation(identifiers.get(m, []), ev.value(GEOM_MESH_STATUS, m).display_value)
        changed += col.get(m) is not None and col[m].display_value == "yes" and new == "no"
        col[m] = FeatureValue(state="observed", value={"kind": "text", "text": new, "numeric": None, "bool": None},
                              display_value=new)
    return changed


def type_material_signatures(database: Path, members) -> dict[str, list[Any]]:
    """member -> the material graphs associated with its TYPE (IFC: a type's material applies to
    occurrences that state none). Same canonical graph as the occurrence feature."""
    from ifc_lca.base.extraction import _canonical_entity_graph

    con = connect_four_tables(database, read_only=True)
    try:
        rows = con.execute(
            """
            SELECT occ.entity_token, sel.entity_token
            FROM elements occ
            JOIN relationships rt ON rt.target_step_id = occ.step_id
             AND rt.source_ifc_class = 'IfcRelDefinesByType' AND rt.attribute_name = 'RelatedObjects'
            JOIN relationships te ON te.source_step_id = rt.source_step_id
             AND te.source_ifc_class = 'IfcRelDefinesByType' AND te.attribute_name = 'RelatingType'
            JOIN relationships rm ON rm.target_step_id = te.target_step_id
             AND rm.source_ifc_class = 'IfcRelAssociatesMaterial' AND rm.attribute_name = 'RelatedObjects'
            JOIN relationships me ON me.source_step_id = rm.source_step_id
             AND me.source_ifc_class = 'IfcRelAssociatesMaterial' AND me.attribute_name = 'RelatingMaterial'
            JOIN elements sel ON sel.step_id = me.target_step_id
            WHERE occ.entity_token IN (SELECT unnest(?::VARCHAR[]))
            ORDER BY occ.step_id, sel.step_id
            """,
            [list(members)],
        ).fetchall()
        cache: dict[str, Any] = {}
        out: dict[str, list[Any]] = defaultdict(list)
        for occ, sel in rows:
            sel = str(sel)
            if sel not in cache:
                cache[sel] = _canonical_entity_graph(con, sel)
            out[str(occ)].append(cache[sel])
    finally:
        con.close()
    return dict(out)


def apply_type_material(ev: ClassEvidence, signatures: dict[str, list[Any]]) -> int:
    """Members with no occurrence material get their type's material graph in the material
    feature, and struct:material_from_type=yes says where it came from. Returns the count."""
    col = ev.values.setdefault(MATERIAL_GRAPH_FEATURE, {})
    added = 0
    for m in ev.members:
        sigs = signatures.get(m)
        if not sigs or (m in col and observed(col[m])):
            continue
        sigs = sorted(sigs, key=lambda v: json.dumps(v, ensure_ascii=False, sort_keys=True, separators=(",", ":")))
        col[m] = FeatureValue(
            state="observed",
            value={"state": "observed", "kind": "ifc_material_assignment_graph", "text": None, "numeric": None,
                   "bool": None, "structured": sigs},
            display_value=json.dumps(sigs, ensure_ascii=False, sort_keys=True, separators=(",", ":")),
        )
        ev.values.setdefault(STRUCT_MATERIAL_FROM_TYPE, {})[m] = FeatureValue(
            state="observed", value={"kind": "text", "text": "yes", "numeric": None, "bool": None}, display_value="yes")
        added += 1
    if not col:
        ev.values.pop(MATERIAL_GRAPH_FEATURE, None)
    return added


def load_class_evidence(
    database: Path, ifc_class: str, building: str, members: tuple[str, ...] | None = None
) -> V5Evidence:
    ev = build_class_evidence(Path(database), ifc_class, building, members)
    try:
        open_edges = load_geometry(Path(database), ifc_class).open_edges_by_member
    except Exception:  # noqa: BLE001 - closedness is a fact; without a store it is unknown
        open_edges = {}
    v5 = enrich(ev, open_edges)
    ev = v5.ev
    apply_body_representation(ev, representation_identifiers(Path(database), ev.members))
    if apply_type_material(ev, type_material_signatures(Path(database), ev.members)):
        v5.ev = dataclasses.replace(ev, feature_ids=tuple(sorted(ev.values)))
    return v5


# --------------------------------------------------------------------------
# Linked evidence: parents and children of the class members (schema edges)
# --------------------------------------------------------------------------
@dataclass
class Linked:
    parent_of: dict[str, list[str]] = field(default_factory=dict)
    children_of: dict[str, list[str]] = field(default_factory=dict)
    token_class: dict[str, str] = field(default_factory=dict)
    by_class: dict[str, ClassEvidence] = field(default_factory=dict)  # related class -> evidence
    siblings_in_class: dict[str, list[str]] = field(default_factory=dict)  # parent -> class members
    load_errors: dict[str, str] = field(default_factory=dict)

    def value(self, token: str, feature_id: str) -> FeatureValue:
        ev = self.by_class.get(self.token_class.get(token, ""))
        return ev.value(feature_id, token) if ev else _ABSENT

    def feature_ids(self, tokens) -> set[str]:
        out: set[str] = set()
        for c in {self.token_class.get(t) for t in tokens}:
            if c in self.by_class:
                out |= set(self.by_class[c].feature_ids)
        return out

    def all_children(self) -> set[str]:
        return {c for cs in self.children_of.values() for c in cs}

    def all_parents(self) -> set[str]:
        return {p for ps in self.parent_of.values() for p in ps}

    def descendants(self, member: str) -> set[str]:
        out, todo = set(), list(self.children_of.get(member, []))
        while todo:
            c = todo.pop()
            if c not in out:
                out.add(c)
                todo.extend(self.children_of.get(c, []))
        return out


def aggregation_edges(database: Path) -> list[tuple[str, str, str, str]]:
    """(parent, parent class, child, child class) of every aggregation/nesting relation."""
    con = connect_four_tables(database, read_only=True)
    try:
        rows = con.execute(
            """
            SELECT parent.target_entity_token, parent.target_ifc_class,
                   child.target_entity_token, child.target_ifc_class
            FROM relationships parent
            JOIN relationships child
              ON child.source_step_id = parent.source_step_id
             AND child.source_ifc_class = parent.source_ifc_class
            WHERE parent.source_ifc_class IN ('IfcRelAggregates', 'IfcRelNests')
              AND parent.attribute_name = 'RelatingObject'
              AND child.attribute_name = 'RelatedObjects'
            """
        ).fetchall()
    finally:
        con.close()
    return [(str(p), str(pc), str(c), str(cc)) for p, pc, c, cc in rows]


def build_linked(ev: ClassEvidence, edges=None, *, loader=None, max_related: int = 60000) -> Linked:
    """WP1.4: parents/children that are members of the class itself read from the class's
    own evidence (a stair made of stairs); other classes are loaded per class."""
    edges = aggregation_edges(ev.database) if edges is None else edges
    loader = loader or (  # related classes get the same closedness facts as the class itself
        lambda cls, toks: load_class_evidence(ev.database, cls, ev.building, tuple(sorted(toks))).ev
    )
    members = set(ev.members)
    lk = Linked()
    for p, pc, c, cc in edges:
        if c in members and p:
            lk.parent_of.setdefault(c, []).append(p)
            lk.token_class[p] = pc
        if p in members and c:
            lk.children_of.setdefault(p, []).append(c)
            lk.token_class[c] = cc
    for m, ps in lk.parent_of.items():
        for p in ps:
            lk.siblings_in_class.setdefault(p, []).append(m)
    related = lk.all_children() | lk.all_parents()
    if related & members:
        lk.by_class[ev.ifc_class] = ev
    by_cls: dict[str, list[str]] = defaultdict(list)
    for t in related - members:
        by_cls[lk.token_class[t]].append(t)
    for cls, toks in sorted(by_cls.items()):
        if cls in SPATIAL_STRUCTURE_CLASSES or cls == ev.ifc_class or len(toks) > max_related:
            continue
        try:
            lk.by_class[cls] = loader(cls, toks)
        except Exception as exc:  # noqa: BLE001 - recorded as a fact, never silent
            lk.load_errors[cls] = f"{type(exc).__name__}: {exc}"[:300]
    return lk


def related_overview(lk: Linked, tokens, top_k: int = 6, clip: int = 160) -> dict[str, Any]:
    """One-column marginals of related elements' features (facts only)."""
    by_cls: dict[str, list[str]] = defaultdict(list)
    for t in tokens:
        by_cls[lk.token_class.get(t, "?")].append(t)
    out = {}
    for cls, toks in sorted(by_cls.items()):
        ev = lk.by_class.get(cls)
        if ev is None:
            out[cls] = {"n": len(toks), "features": "not loaded"}
            continue
        feats = []
        for fid in ev.feature_ids:
            vals = ev.values.get(fid, {})
            cnt = Counter(vals[t].display_value for t in toks if t in vals and observed(vals[t]))
            if not cnt:
                continue
            row: dict[str, Any] = {
                "feature_id": fid,
                "present": sum(cnt.values()),
                "distinct": len(cnt),
                "top_values": [{"value": v[:clip], "n": n} for v, n in cnt.most_common(top_k)],
            }
            nums = sorted(x for t in toks if t in vals for x in [numeric_value(vals[t])] if x is not None)
            if nums:
                row["numeric"] = {"n": len(nums), "min": nums[0], "median": nums[len(nums) // 2],
                                  "max": nums[-1], "sum": round(sum(nums), 6)}
            feats.append(row)
        out[cls] = {"n": len(toks), "features": feats}
    return out
