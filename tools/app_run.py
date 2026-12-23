"""One run of the whole chain for a project pack, as the app starts it (also usable from the command line).

usage: python tools/app_run.py PACK --tag TAG [--plan | --no-plan] [--parallel N (8)] [--max-turns N (350)]
           [--wall-min M] [--no-score]
           [--stage all|prepare|classes|location|join] [--classes IfcA IfcB ...]
           [--resume] [--feedback-file PATH] [--reconcile-after] [--recompile-rules]

Steps (each prints a line `[stage] <name>` so a watcher can follow; the API key comes from the environment only):
  1. prepare   tools/bootstrap.py (cache seeds, example links)
  2. convert   when the pack's four-table database is missing: data/<model>/model/<MEP IFC> -> four tables
               (python -m ifc_lca.ingest.convert); the MEP IFC is the one .ifc in data/<model>/model/ that is not the
               pack's rooms_model
  3. plan      when the pack names rooms_model and has no plan_recipe yet (or with --plan; --no-plan skips it) the
               plan agent on the architectural IFC (python -m ifc_lca.mep.plan_run); its recipe is written into the
               pack as plan_recipe
  4. agents    python -m ifc_lca.mep.run PACK --stage all --tag TAG (location, classes, reconcile, relocate, join)
  5. score     only when an optional scorer is installed (ifc_lca/mep/eval/score.py, not part of this repository) and
               data/<PACK>/expert/ebom.json names an expert E-BOM; skipped otherwise
--stage prepare stops after conversion and the geometry columns (no model calls). --stage classes reruns the named class
agents of an existing run (with --feedback-file as their note; --reconcile-after adds reconcile and relocate) and joins
again; --stage location reruns the location step and joins again (every class's lines on the new blocks); --stage join
only joins. --resume (with --stage all) keeps the run's started time, skips the plan agent when the pack or this run
has a recipe, and runs only what is not finished (python -m ifc_lca.mep.run --resume). --recompile-rules compiles the
rules again.
Writes runs/mep_harness/<PACK>/<TAG>/app_status.json (stage, started, finished, return code). All runs started this way
are metered in METER; BUDGET_USD caps them (no cap by default).
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import os
import re
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
METER = ROOT / "runs" / "app_usage.jsonl"     # every model call of every run started this way; delete it to start over
BUDGET_USD = math.inf                         # no cap; set a number (USD) to stop runs there
STOP_MARGIN_USD = 0.25                        # agents stop this much early: finishing their turns costs a little more


def now() -> str:
    return dt.datetime.now().isoformat(timespec="seconds")


class Status:
    def __init__(self, path: Path, resume: bool = False):
        self.path, self.d = path, {"started": now(), "stage": "prepare", "pid": os.getpid(), "stages": []}
        if resume and path.exists():  # the run's own start remains; each resume is added
            old = json.loads(path.read_text(encoding="utf-8"))
            self.d.update({k: old[k] for k in ("started", "stages", "resumed_at") if k in old})
            self.d["resumed_at"] = [*self.d.get("resumed_at", []), now()]
        path.parent.mkdir(parents=True, exist_ok=True)
        self.write()

    def stage(self, name: str) -> None:
        print(f"[stage] {name}", flush=True)
        self.d["stage"] = name
        self.d["stages"].append({"stage": name, "at": now()})
        self.write()

    def finish(self, code: int, note: str = "") -> None:
        self.d.update(finished=now(), returncode=code, note=note, stage="done" if code == 0 else "failed")
        self.write()

    def write(self) -> None:
        self.path.write_text(json.dumps(self.d, indent=1), encoding="utf-8")


def sh(cmd: list[str]) -> int:
    print("$", " ".join(cmd), flush=True)
    env = {**os.environ, "PYTHONPATH": str(ROOT), "PYTHONUNBUFFERED": "1"}
    return subprocess.call(cmd, cwd=ROOT, env=env)


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser()
    ap.add_argument("pack")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--plan", action="store_true", help="run the plan agent even when the pack has a plan_recipe")
    ap.add_argument("--no-plan", action="store_true", help="never run the plan agent")
    ap.add_argument("--parallel", type=int, default=8)
    ap.add_argument("--max-turns", type=int, default=350)
    ap.add_argument("--wall-min", type=float, default=60)
    ap.add_argument("--no-score", action="store_true")
    ap.add_argument("--stage", default="all", choices=["all", "prepare", "classes", "location", "join"])
    ap.add_argument("--classes", nargs="*", default=[])
    ap.add_argument("--resume", action="store_true", help="with --stage all: run only what is not finished")
    ap.add_argument("--feedback-file", default=None, help="with --stage classes / location: the person's feedback")
    ap.add_argument("--reconcile-after", action="store_true", help="with --stage classes: reconcile and relocate")
    ap.add_argument("--recompile-rules", action="store_true", help="compile the rules again")
    return ap


def plan_recipe(pack: str, tag: str) -> str:
    """Where the plan agent of this run writes its recipe (relative to ROOT)."""
    return f"runs/mep_plan/{pack}/{tag}/plan/final/recipe.json"


def agent_cmds(a: argparse.Namespace, py: str) -> list[list[str]]:
    """The ifc_lca.mep.run commands of the agents step, in order: the stage asked, then a join for a targeted rerun
    (classes, location) so the lines are built on the new results."""
    run = [py, "-m", "ifc_lca.mep.run", a.pack, "--tag", a.tag]
    knobs = ["--parallel", str(a.parallel), "--max-turns", str(a.max_turns), "--wall-min", str(a.wall_min)]
    rc = ["--recompile-rules"] if a.recompile_rules else []
    fb = ["--feedback-file", str(a.feedback_file)] if a.feedback_file else []
    if a.stage == "join":
        return [run + ["--stage", "join"] + rc]
    if a.stage == "location":
        return [run + ["--stage", "location"] + knobs + fb + rc, run + ["--stage", "join"]]
    if a.stage == "classes":
        return [run + ["--stage", "classes"] + knobs + (["--classes", *a.classes] if a.classes else []) + fb
                + (["--reconcile-after"] if a.reconcile_after else []) + rc, run + ["--stage", "join"]]
    return [run + ["--stage", "all"] + knobs + (["--resume"] if a.resume else []) + rc]


def wants_plan(a: argparse.Namespace, cfg: dict) -> bool:
    """The plan agent runs for a pack with an architectural model: asked (--plan), or by default in a full run while
    the pack has no plan_recipe (not with --no-plan)."""
    return bool(cfg.get("rooms_model")) and (a.plan or (a.stage == "all" and not a.no_plan
                                                        and not cfg.get("plan_recipe")))


def can_score(a: argparse.Namespace) -> bool:
    """There is an expert E-BOM to score against and the optional scorer is installed."""
    return (not a.no_score and (ROOT / "data" / a.pack / "expert" / "ebom.json").exists()
            and (ROOT / "ifc_lca" / "mep" / "eval" / "score.py").exists())


def main(argv=None) -> int:
    a = parser().parse_args(argv)
    py = sys.executable
    if a.resume and a.stage != "all":
        print("--resume goes with --stage all", file=sys.stderr)
        return 2
    st = Status(ROOT / "runs" / "mep_harness" / a.pack / a.tag / "app_status.json", resume=a.resume)
    os.environ.update(USAGE_METER=str(METER), USAGE_TOTAL_CAP_USD=str(BUDGET_USD - STOP_MARGIN_USD))
    sh([py, "tools/bootstrap.py"])
    pack_dir = ROOT / "ifc_lca" / "mep" / "projects" / a.pack
    cfg_path = pack_dir / "project.yaml"
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    model = cfg["model"]
    sys.path.insert(0, str(ROOT))
    from ifc_lca.scout.kit import DATABASES

    if model not in DATABASES or not Path(DATABASES[model]).exists():
        st.stage("convert")
        rooms = Path(cfg.get("rooms_model") or "").name
        ifcs = [p for p in sorted((ROOT / "data" / model / "model").glob("*.ifc")) if p.name != rooms]
        if len(ifcs) != 1:
            st.finish(2, f"expected one MEP IFC in data/{model}/model/, found {len(ifcs)}")
            return 2
        db = ROOT / "data" / model / f"{ifcs[0].stem.replace(' ', '_')}.four_tables.duckdb"
        if sh([py, "-m", "ifc_lca.ingest.convert", "--ifc", str(ifcs[0]), "--output-db", str(db)]) != 0:
            st.finish(3, "IFC conversion failed")
            return 3
    if a.stage == "prepare":
        st.stage("prepare")
        code = sh([py, "-m", "ifc_lca.mep.run", a.pack, "--stage", "prepare", "--tag", a.tag])
        st.finish(code, "" if code == 0 else "preparing the model failed")
        return code
    rec = plan_recipe(a.pack, a.tag)
    resumed_plan = a.resume and wants_plan(a, cfg) and (ROOT / rec).exists()  # this run's plan agent had finished
    if wants_plan(a, cfg) and not resumed_plan:
        st.stage("plan")
        if sh([py, "-m", "ifc_lca.mep.plan_run", a.pack, str(ROOT / cfg["rooms_model"]), "--tag", a.tag]) != 0:
            st.finish(4, "plan agent failed")
            return 4
    if wants_plan(a, cfg):
        text = cfg_path.read_text(encoding="utf-8")
        line = f'plan_recipe: "{rec}"'
        text = re.sub(r"(?m)^#?\s*plan_recipe:.*$", line, text) if re.search(r"(?m)^#?\s*plan_recipe:", text) \
            else text.rstrip() + "\n" + line + "\n"
        cfg_path.write_text(text, encoding="utf-8")
    st.stage("agents")
    code = 0
    for cmd in agent_cmds(a, py):
        code = sh(cmd)
        if code != 0:
            break
    if code != 0:
        st.finish(code, "agent run failed (see the log)")
        return code
    if can_score(a):
        st.stage("score")
        sh([py, "-m", "ifc_lca.mep.eval.score", a.pack, a.tag])
    st.finish(0)
    return 0


if __name__ == "__main__":
    sys.exit(main())
