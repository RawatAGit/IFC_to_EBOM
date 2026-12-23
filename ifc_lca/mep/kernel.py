"""Persistent Python session of one MEP takeoff agent (runs inside the bubblewrap sandbox).

usage: python -m ifc_lca.mep.kernel location PROJECT WORKDIR
       python -m ifc_lca.mep.kernel class PROJECT WORKDIR IfcClass LOCATION_DIR
       python -m ifc_lca.mep.kernel session PROJECT WORKDIR

Same JSON-lines protocol as the class-scout kernel (ifc_lca/scout/kernel.py). Preloaded in both stages: `o` (the
building facts, ifc_lca/mep/facts.py), `project` (the pack: project.template, project.blocks, project.dir ...), pd,
np, json, math, Counter. Location stage: check(report). Class stage: `loc` (token -> block, rule_id, flag of the
location stage), `members` (the class's element tokens), `c` (o.table rows of the class) and
check(table, derived=None, off_catalogue=None, scope=None). Session stage (a person's chat, session.py): `project` is the session's
copy of the pack, `run`, `ui` and `uploads` as in workspace.py; no check().
"""

from __future__ import annotations

import json
import math
import sys
import time
from collections import Counter
from pathlib import Path

from ifc_lca.scout import kernel as ck


def main() -> None:
    stage, name, workdir = sys.argv[1], sys.argv[2], Path(sys.argv[3])
    ck.open_channel()
    t0 = time.time()
    try:
        import numpy as np
        import pandas as pd

        from ifc_lca.mep import lines, location
        from ifc_lca.mep.facts import Building
        from ifc_lca.mep.project import load

        pd.set_option("display.width", 200)
        pd.set_option("display.max_columns", 30)
        pd.set_option("display.max_colwidth", 60)
        pd.set_option("display.max_rows", 60)
        if stage == "plan":  # name = the plan facts folder (ifc_lca/mep/plan.py)
            ns, ready = _plan_session(Path(name), workdir)
            name = None
        project = (load(name, workdir / "pack") if stage == "session" else load(name)) if name else None
        if project:  # the run's own template and compiled rules (run.py copies them into the agent's folder)
            project.apply_runtime_overrides(workdir)
        o = Building(project.model, derived_dir=workdir / "derived" if stage in ("location", "session") else None) \
            if project else None
        if project and project.cfg.get("rooms_model"):
            from ifc_lca.mep import rooms
            from ifc_lca.scout.kit import CACHE

            pq, meta = rooms.cache_paths(CACHE, project.model)
            if not pq.exists():
                raise RuntimeError(f"room columns not built ({pq}); the parent builds them (run.py)")
            o.add_rooms(pq, meta)
        if project:
            ns = {"__name__": "__mep__", "o": o, "project": project, "pd": pd, "np": np, "json": json, "math": math,
                  "Counter": Counter}
        checks = workdir / "checks"
        counter = [len(list(checks.glob("check_*")))] if checks.exists() else [0]
        if stage == "location":
            shown = [False]

            def empty_facts(check_id: int | None = None) -> None:
                """Facts on the template blocks a check leaves empty (default: the latest check): what the inputs say
                about them, and what the rules put on the same tabs, with the IFC systems there."""
                cid = check_id or counter[0]
                d = checks / f"check_{cid:02d}"
                res = json.loads((d / "check.json").read_text())
                loc = pd.read_csv(d / "location.csv", index_col="token", keep_default_na=False)["block"]
                print(location.empty_block_facts(project, loc, o.systems(), res["template_blocks_with_no_element"]))

            def check(report) -> dict:
                """Validate a LocationReport, apply its rules to every element; prints per rule and per block. The
                first check that leaves template blocks empty also prints empty_facts()."""
                counter[0] += 1
                res = {"check_id": counter[0], **location.check(o, project, report, checks / f"check_{counter[0]:02d}")}
                (checks / f"check_{counter[0]:02d}" / "check.json").write_text(
                    json.dumps(res, ensure_ascii=False, indent=1, default=str))
                print(f"check {counter[0]}:")
                location.print_result(res)
                if res.get("template_blocks_with_no_element") and not shown[0]:
                    shown[0] = True
                    print("\nFacts on the empty blocks (printed once; call empty_facts() to see them again for a "
                          "later check):")
                    empty_facts()
                return res

            def disagreement(check_id: int | None = None, by: list[str] | None = None, **kw) -> dict:
                """Elements whose block (of a check, default the latest) differs from what most elements of the same
                storey with the same value of a column get; by = columns to compare (default the plan cell and its
                space labels); kw: min_group, majority, inside_only, examples."""
                cid = check_id or counter[0]
                loc = pd.read_csv(checks / f"check_{cid:02d}" / "location.csv", index_col="token",
                                  keep_default_na=False)["block"].replace("", None)
                res = location.disagreement(o.table, loc, by, **kw)
                for col, r in sorted(res.items(), key=lambda kv: -kv[1]["elements"]):
                    print(f"{col}: {r['elements']} elements in {r['groups']} groups {r.get('by_discipline', {})}")
                    for x in r.get("examples", []):
                        print("   ", x)
                return res

            ns["empty_facts"] = empty_facts
            ns["disagreement"] = disagreement

            ready = {"n_members": len(o.table)}
        elif stage == "plan":
            pass
        elif stage == "session":
            from ifc_lca.mep.workspace import RunWorkspace, UIHooks

            run = RunWorkspace(workdir / "run")
            ns.update(run=run, uploads=workdir / "uploads", ui=UIHooks(workdir, name, o, run))
            ready = {"n_members": len(o.table)}
        else:
            ifc_class, loc_dir = sys.argv[4], Path(sys.argv[5])
            loc = pd.read_csv(loc_dir / "location.csv", index_col="token", keep_default_na=False)
            members = list(o.table.index[o.table["ifc_class"] == ifc_class])
            ns.update(loc=loc, members=members, c=o.table.loc[members])
            lu = o.units().get("LENGTHUNIT", {})
            unit_factor = lu.get("prefix_factor", 1.0) if lu.get("name", "").endswith("METRE") else 1.0
            meas = o.measures()
            lf = [f for f in meas.loc[meas.measure.str.contains("LengthMeasure", na=False), "feature"].unique()
                  if f in o.table.columns]
            raw_lengths = o.table.loc[members, lf].apply(pd.to_numeric, errors="coerce").dropna(axis=1, how="all")

            def check(table, derived=None, off_catalogue=None, scope=None) -> dict:
                """Check your class table (and derived lines); prints the problems and the totals. off_catalogue:
                {designation: {'family': id, 'evidence': text}} for billed names the catalogue does not list. scope:
                {rule: {'field': column of c, 'value': value or list}} or {rule: {'why': text}} per exclude rule."""
                counter[0] += 1
                d = checks / f"check_{counter[0]:02d}"
                res = {"check_id": counter[0], **lines.check(project, loc, members, table, derived, d, raw_lengths,
                                                             unit_factor, off_catalogue, ifc_class, ns["c"], scope)}
                d.mkdir(parents=True, exist_ok=True)  # an early return (bad table shape) writes no folder
                (d / "check.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))
                print(f"check {counter[0]}:")
                lines.print_result(res)
                return res

            ready = {"n_members": len(members)}
        if stage not in ("plan", "session"):
            ns["check"] = check
    except BaseException as exc:  # noqa: BLE001
        ck.send({"op": "fatal", "error": f"{type(exc).__name__}: {exc}"[:2000]})
        return
    outs: dict[int, str] = {}
    ns["_out"] = outs
    ck.send({"op": "ready", "load_s": round(time.time() - t0, 1), **ready})
    for line in ck._proto_in:
        req = json.loads(line)
        if req.get("op") != "exec":
            continue
        t = time.time()
        output, error = ck.run_cell(req["code"], ns, req["cell"])
        outs[req["cell"]] = output
        ck.send({"op": "result", "cell": req["cell"], "output": ck.clip(output, req["cell"]) or "(no output)",
                 "error": error, "elapsed_s": round(time.time() - t, 1)})


def _plan_session(facts: Path, workdir: Path) -> tuple[dict, dict]:
    """Namespace of the plan stage: o (plan facts), check(recipe), cells(check_id=None)."""
    import numpy as np
    import pandas as pd

    from ifc_lca.mep import plan

    o = plan.Facts(facts)
    checks = workdir / "checks"
    counter = [len(list(checks.glob("check_*")))] if checks.exists() else [0]

    def check(recipe) -> dict:
        """Validate a PlanRecipe and execute it on every level; prints per level what it gives."""
        counter[0] += 1
        d = checks / f"check_{counter[0]:02d}"
        res = {"check_id": counter[0], **plan.check(o, recipe, d)}
        (d / "check.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str))
        print(f"check {counter[0]}:")
        plan.print_result(res)
        return res

    def cells(check_id: int | None = None) -> pd.DataFrame:
        """The areas of a check (default the latest): level, cell_id, area_m2, bounded_by, spaces, main_space,
        side_by_side, polygon_wkt."""
        f = checks / f"check_{(check_id or counter[0]):02d}" / "cells.parquet"
        return pd.read_parquet(f) if f.exists() else pd.DataFrame()

    def open_room(level: str, space: str, check_id: int | None = None, **kw) -> dict:
        """Why a room space lies outside the areas of a check (default the latest) on a level: the open region it
        lies in, the other spaces there, and the elements around its outline with the rule that takes them."""
        rec = json.loads((checks / f"check_{(check_id or counter[0]):02d}" / "recipe.json").read_text())
        res = plan.open_room(o, rec, level, space, **kw)
        print(json.dumps(res, ensure_ascii=False, indent=1, default=str)[:5000])
        return res

    ns = {"__name__": "__mep__", "o": o, "check": check, "cells": cells, "open_room": open_room, "pd": pd, "np": np,
          "json": json,
          "math": math, "Counter": Counter}
    return ns, {"n_members": len(o.elements)}


if __name__ == "__main__":
    main()
