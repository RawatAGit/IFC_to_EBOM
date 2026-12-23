"""Try the geometry engine on any IFC and test it against what the model states. No model calls.

    python tools/geometry_trial.py MODEL.ifc --name my_project --length-attr Length --angle-attr Angle \\
        --type-attr "Component type" [--sample 3000]

Writes runs/geometry/<name>/{measures.parquet, ports.parquet, joints.parquet, summary.json}. The attribute names are
arguments because they belong to the model: the engine itself never reads them, they are only the test.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ifc_lca.mep import geometry as g  # noqa: E402
from ifc_lca.mep.arch import _iterate  # noqa: E402

CLASSES = ("IfcFlowFitting", "IfcFlowSegment", "IfcCovering")  # IFC schema classes, subtypes included


def stated(e, names: dict) -> dict:
    import ifcopenshell.util.element as ue

    out = {k: None for k in names}
    if names.get("s_type") == "@type":  # models with no property sets still name their type object
        ty = ue.get_type(e)
        out["s_type"] = ty.Name if ty else None
    for pset in ue.get_psets(e).values():
        for key, attr in names.items():
            if attr and attr in pset:
                out[key] = pset[attr]
    return out


def main() -> None:
    a = argparse.ArgumentParser()
    a.add_argument("ifc")
    a.add_argument("--name", required=True)
    a.add_argument("--sample", type=int, default=0, help="at most this many elements per class")
    a.add_argument("--length-attr")
    a.add_argument("--angle-attr")
    a.add_argument("--type-attr")
    a.add_argument("--length-unit", type=float, default=0.001, help="stated length unit in m")
    x = a.parse_args()
    import ifcopenshell

    t0 = time.time()
    f = ifcopenshell.open(x.ifc)
    random.seed(1)
    want = []
    for c in CLASSES:
        es = f.by_type(c)
        want += random.sample(es, min(len(es), x.sample)) if x.sample else es
    host = {c.id(): r.RelatingBuildingElement.id() for r in f.by_type("IfcRelCoversBldgElements")
            for c in r.RelatedCoverings}
    seen = {e.id() for e in want}
    want += [f.by_id(h) for h in {host[e.id()] for e in want if e.id() in host} - seen]  # a jacket needs its host
    names = {"s_length": x.length_attr, "s_angle": x.angle_attr, "s_type": x.type_attr}
    rows, ports = [], []
    for e, v, t in _iterate(f, want):
        m = g.measure(v, t)
        ps = m.pop("ports")
        rows.append(dict(id=e.id(), ifc_class=e.is_a(), host=host.get(e.id()), n_ports=len(ps), nv=len(v), nt=len(t),
                         **m, **stated(e, names)))
        for i, p in enumerate(ps):
            ports.append(dict(id=e.id(), port=i, x=p["centre"][0], y=p["centre"][1], z=p["centre"][2],
                              nx=p["normal"][0], ny=p["normal"][1], nz=p["normal"][2], perimeter=p["perimeter"],
                              shape=p["shape"], width=p["width"], height=p["height"]))
    d = pd.DataFrame(rows)
    by_id = d.set_index("id").to_dict("index")
    settled = []
    for r in d.to_dict("records"):
        h = by_id.get(r["host"]) if pd.notna(r["host"]) else None
        h = {k: (None if pd.isna(x) else x) for k, x in h.items()} if h else None
        o = {k: (None if isinstance(x, float) and np.isnan(x) else x) for k, x in r.items()}
        settled.append(g.settle_covering(o, h) if r["ifc_class"] == "IfcCovering" else dict(o, source="own"))
    d = d.assign(own_family=d.family, own_centreline_m=d.centreline_m)
    for k in ("family", "centreline_m", "run_m", "branch_m", "turn_deg", "source"):
        d[k] = [x[k] for x in settled]
    P = pd.DataFrame(ports)
    for c in ("s_length", "s_angle"):
        d[c] = pd.to_numeric(d[c], errors="coerce")
    d["s_type"] = d["s_type"].astype("string")
    pairs = [(r.id, dict(centre=np.array([r.x, r.y, r.z]), normal=np.array([r.nx, r.ny, r.nz]),
                         perimeter=r.perimeter)) for r in P.itertuples()] if len(P) else []
    J = pd.DataFrame(g.connections(pairs), columns=["a", "b", "gap_m"])
    out = ROOT / "runs" / "geometry" / x.name
    out.mkdir(parents=True, exist_ok=True)
    d.to_parquet(out / "measures.parquet")
    P.to_parquet(out / "ports.parquet")
    J.to_parquet(out / "joints.parquet")
    summary = dict(ifc=Path(x.ifc).name, schema=f.schema, elements=len(d), seconds=round(time.time() - t0),
                   family=d.family.value_counts().to_dict(), method=d.method.value_counts().to_dict(),
                   check=d.check.value_counts().to_dict(), joints=len(J))
    (out / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False))
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
