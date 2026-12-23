"""Run the CodeAct scout brief through OpenCode + DeepSeek, one class per process (prototype driver).

usage: python -m ifc_lca.scout.opencode ARM BUILDING IfcClass [BUILDING IfcClass ...] [--parallel N]
ARM is `off` (deepseek-flash#none: no thinking), `on` (deepseek-flash#high) or `qwen` (a local
Qwen3.8-27B under the OpenCode provider name `local`, its default thinking; run one at a time).

Each class runs `opencode run --format json --thinking` inside a bubblewrap sandbox:
  - the whole filesystem read-only, except the class output dir, the run's workspace/data dirs
    and OpenCode's cache;
  - every held-out path (HELD_OUT_NAMES) and the repo .env hidden (enforced, not requested);
  - cwd outside the repo, so the repo's AGENTS.md is not loaded;
  - an isolated OpenCode config (no web, no MCP, no subagents, no skills) and data dir (no stored keys).
Events go to <out>/<arm>/<building>__<Class>/opencode_events.jsonl.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "runs" / "opencode_scout"
SCRATCH = Path(os.environ.get("CODEACT_DS_SCRATCH") or Path(tempfile.gettempdir()) / f"opencode_scout_{os.getuid()}")
CFG = SCRATCH / "oc_cfg"
HOME = Path.home()
WALL_S = 5400
MODEL = {"off": "deepseek/deepseek-flash#none", "on": "deepseek/deepseek-flash#high",
         "qwen": "local/unsloth/Qwen3.8-27B-GGUF"}
WALL = {"qwen": 3 * 3600}

PROMPT = """You are a CodeAct scout prototype. Repository root: {repo}. Run every shell command from the repository root (start commands with `cd {repo} && ...`).

First read {repo}/ifc_lca/scout/BRIEF.md completely and follow it. It defines the task, the 8 principles, the output contract, the kit API, the boundaries and the report sections. The `python` and `submit` tools it names are not available here: load the kit with ifc_lca.scout.kit in your own scripts, run rules with the CLI `python3 -m ifc_lca.scout.try_rule`, and hand in the files named below.

Your job: building `{building}`, class {ifc_class} only. Work in {cls_dir}/ (report.json, scratch/ for your scripts, and final/ from `try_rule ... --full --out {cls_dir}/final`). Write your scripts into {cls_dir}/scratch/ and run them from the repository root.

Rules:
- Memory: every Python run (scripts and try_rule) is `ulimit -v {vmem}; PYTHONPATH=. python3 ...` from the repository root. Run exactly one Python process at a time, never in the background. If a run fails with MemoryError, reduce memory use once; if it still fails, stop and report it as a limit.
- Respect the BRIEF boundaries: read-only on databases; never open a path of another project; do not edit any file outside {cls_dir}; no git commands; no network access.
- When done, write the per-class report from the BRIEF (Result, The data, Journal, Confidence, Limits, Traps, Tools) to {cls_dir}/REPORT.md, headed `### {building} / {ifc_class}`, followed by a `## Cross-class observations` section. Then print the same report as your final message. All numbers must come from your final try_rule run.
- Be honest about what you could not settle; a limit reported is better than a guess.
"""

HEAVY: dict[tuple[str, str], int] = {}  # (building, class) -> memory cap in KB, for a class that needs more


def held_out_paths() -> list[Path]:
    """Every path whose name contains one of HELD_OUT_NAMES (comma separated, any case) under HELD_OUT_ROOT (default:
    the folder this repository sits in), pruned at the first hit. Without HELD_OUT_NAMES nothing is held out."""
    names = [n.strip() for n in os.environ.get("HELD_OUT_NAMES", "").split(",") if n.strip()]
    if not names:
        return []
    root = Path(os.environ.get("HELD_OUT_ROOT") or REPO.parent)
    match = [x for n in names for x in ("-o", "-iname", f"*{n}*")][1:]
    out = subprocess.run(["find", str(root), "(", *match, ")", "-prune"], capture_output=True, text=True).stdout
    return [Path(p) for p in out.splitlines() if p]


def sandbox_args(cls_dir: Path, ws: Path, data: Path) -> list[str]:
    args = ["bwrap", "--ro-bind", "/", "/", "--dev", "/dev", "--proc", "/proc", "--tmpfs", "/tmp",
            "--tmpfs", "/dev/shm", "--die-with-parent"]
    for p in (CFG, ws, data, cls_dir, HOME / ".cache/opencode"):
        p.mkdir(parents=True, exist_ok=True)
        args += ["--bind", str(p), str(p)]
    for p in held_out_paths() + [REPO / ".env"]:
        args += (["--tmpfs", str(p)] if p.is_dir() else ["--ro-bind", "/dev/null", str(p)])
    return args + ["--chdir", str(ws), "--"]


def run_one(arm: str, building: str, ifc_class: str) -> dict:
    cls_dir = OUT / arm / f"{building}__{ifc_class}"
    (cls_dir / "scratch").mkdir(parents=True, exist_ok=True)
    tag = f"{arm}_{building}__{ifc_class}"
    ws, data = SCRATCH / "oc_ws" / tag, SCRATCH / "oc_data" / tag
    prompt = PROMPT.format(repo=REPO, building=building, ifc_class=ifc_class, cls_dir=cls_dir,
                           vmem=HEAVY.get((building, ifc_class), 8000000))
    env = dict(os.environ, OPENCODE_CONFIG_DIR=str(CFG), OPENCODE_DISABLE_AUTOUPDATE="1",
               XDG_DATA_HOME=str(data), PYTHONDONTWRITEBYTECODE="1")
    cmd = sandbox_args(cls_dir, ws, data) + ["opencode", "run", "--standalone", "--format", "json", "--thinking",
                                             "-m", MODEL[arm], "--title", f"codeact {tag}", prompt]
    t0 = time.time()
    with (cls_dir / "opencode_events.jsonl").open("w") as out, (cls_dir / "opencode_stderr.log").open("w") as err:
        try:
            rc = subprocess.run(cmd, env=env, stdin=subprocess.DEVNULL, stdout=out, stderr=err,
                                timeout=WALL.get(arm, WALL_S)).returncode
        except subprocess.TimeoutExpired:
            rc = "timeout"
    res = {"arm": arm, "model": MODEL[arm], "building": building, "ifc_class": ifc_class, "rc": rc,
           "wall_s": round(time.time() - t0, 1), **usage(cls_dir / "opencode_events.jsonl"),
           "final_exists": (cls_dir / "final" / "try_rule_result.json").exists(),
           "report_exists": (cls_dir / "REPORT.md").exists()}
    (cls_dir / "run_meta.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res), flush=True)
    return res


def usage(events: Path) -> dict:
    """Steps, tool calls and token totals from the event stream."""
    tok = {"input": 0, "output": 0, "reasoning": 0, "cache_read": 0}
    steps = tools = errors = 0
    cost = 0.0
    for line in events.read_text().splitlines():
        try:
            e = json.loads(line)
        except ValueError:
            continue
        t, p = e.get("type"), e.get("part", {})
        if t == "step_finish":
            steps += 1
            k = p.get("tokens") or {}
            for f in ("input", "output", "reasoning"):
                tok[f] += k.get(f) or 0
            tok["cache_read"] += (k.get("cache") or {}).get("read") or 0
            cost += p.get("cost") or 0
        elif t == "tool_use":
            tools += 1
        elif t == "error":
            errors += 1
    return {"steps": steps, "tool_calls": tools, "errors": errors, "tokens": tok, "opencode_cost_usd": round(cost, 4)}


def main(argv: list[str]) -> None:
    par = 1
    if "--parallel" in argv:
        i = argv.index("--parallel"); par = int(argv[i + 1]); del argv[i:i + 2]
    arm, rest = argv[0], argv[1:]
    assert arm in MODEL and len(rest) % 2 == 0
    jobs = list(zip(rest[::2], rest[1::2]))
    with ThreadPoolExecutor(par) as ex:
        list(ex.map(lambda j: run_one(arm, *j), jobs))


if __name__ == "__main__":
    main(sys.argv[1:])
