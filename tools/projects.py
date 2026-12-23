"""Projects of the tester interface: company settings, new projects from uploaded files, run status, comments.

A company's settings are a pack `_company_<company>` (catalogue, conventions, rules, project.yaml defaults); the leading
underscore keeps it out of the run lists. A new project is a copy of it named `<company>_<slug>`, with the project's own
E-BOM template, model files and documents. The pages decide who may see what (tools/logins.py); this module only
reads and writes files.

usage: python tools/projects.py setup COMPANY [--from PACK]    (settings from a pack's catalogue, conventions and rules)
"""
from __future__ import annotations

import datetime as dt
import json
import math
import os
import re
import shutil
import statistics
import sys
from pathlib import Path

import duckdb
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import pack_tools  # noqa: E402

PACKS = ROOT / "ifc_lca" / "mep" / "projects"
DATA = ROOT / "data"
RUNS = ROOT / "runs" / "mep_harness"
STEPS = {"prepare": "Getting ready", "convert": "Reading the model", "plan": "Reading the floor plans",
         "agents": "Making the E-BOM", "score": "Finishing", "done": "Ready", "failed": "Stopped"}


def company_pack(company: str) -> str:
    return f"_company_{re.sub(r'[^a-z0-9_]', '_', company.lower())}"


def setup_company(company: str, source: str | None = None) -> Path:
    """The company's settings from a pack (its catalogue, conventions and rules) or from the blank template. The
    source's building-specific parts stay behind: block template, documents, model paths, tabs left empty."""
    dst = PACKS / company_pack(company)
    if dst.exists():
        raise FileExistsError(f"{company} is set up already: {dst}")
    src = PACKS / source if source else pack_tools.TEMPLATE
    shutil.copytree(src, dst, ignore=shutil.ignore_patterns("__pycache__", "plan_recipe", "documents"))
    (dst / "documents").mkdir()
    shutil.copy2(pack_tools.TEMPLATE / "template.json", dst / "template.json")
    cfg = yaml.safe_load((dst / "project.yaml").read_text(encoding="utf-8"))
    for k in ("rooms_model", "plan_recipe"):
        cfg.pop(k, None)
    cfg.update(name=f"Settings of {company}", model="PACK_NAME", not_filled=[])
    (dst / "project.yaml").write_text(f"# Company settings of {company} (tools/projects.py); new projects copy them.\n"
                                      + yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return dst


def catalogue(pack_dir: Path) -> list[dict]:
    """The designations of a pack's vocabulary, one row per name."""
    v = yaml.safe_load((pack_dir / "vocabulary.yaml").read_text(encoding="utf-8")) or {}
    return [{"designation": n, "unit": f.get("unit", ""), "discipline": f.get("discipline", ""), "kind": f.get("kind", "")}
            for f in v.get("families") or [] for n in f.get("names_covered") or []]


def inputs(pack_dir: Path) -> dict[str, Path]:
    """The pack's text inputs the agents read: {"rules": path, "conventions": path}."""
    cfg = yaml.safe_load((pack_dir / "project.yaml").read_text(encoding="utf-8")) or {}
    return {k: pack_dir / v for k, v in (cfg.get("inputs") or {}).items() if k in ("rules", "conventions")}


def slug(title: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "_", title.lower().translate(str.maketrans("äåöü", "aaou"))).strip("_")
    return s or "project"


def new_name(company: str, title: str) -> str:
    base = f"{company_pack(company)[9:]}_{slug(title)}"[:36].rstrip("_")
    name, i = base, 2
    while (PACKS / name).exists() or (DATA / name).exists():
        name, i = f"{base}_{i}", i + 1
    return pack_tools.check_name(name)


def new_project(company: str, title: str, mep_ifc: Path, arch_ifc: Path | None = None,
                templates: dict[str, Path] | None = None, template_table: Path | None = None,
                documents: list[Path] = (), rules: str | None = None, template_text: str | None = None,
                template_file: Path | None = None, rules_file: Path | None = None,
                template_mode: str | None = None) -> str:
    """A project from the company's settings and the uploaded files; the files are moved into data/<project>/model/.
    The blocks come from the blank E-BOM workbooks or the block list; without either, the run builds the template:
    one block per discipline for ``template_mode`` whole_building, else from the block instructions
    (``template_text`` / ``template_file``) or, with none, per discipline and storey
    (pack_tools.set_block_instructions). The run compiles the rules into runtime parameters (dynamic_rules). On any
    error nothing is kept."""
    if not (PACKS / company_pack(company)).exists():
        raise ValueError("The company settings are not set up yet.")
    if Path(mep_ifc).suffix.lower() != ".ifc":
        raise ValueError("The MEP model must be an .ifc file.")
    name = new_name(company, title)
    d = pack_tools.new_pack(name, company_pack(company), title=title)
    try:
        if templates or template_table:
            for disc, book in (templates or {}).items():
                pack_tools.set_template(name, Path(book), disc)
            if template_table:
                pack_tools.set_template(name, Path(template_table))
            if pack_tools._is_placeholder(json.loads((d / "template.json").read_text(encoding="utf-8"))):
                raise ValueError("No floors or blocks were found in the E-BOM template.")
        elif template_mode in ("whole_building", "auto"):
            pack_tools.set_block_instructions(name, mode=template_mode)
        else:
            pack_tools.set_block_instructions(name, template_text, Path(template_file) if template_file else None)
        mdir = DATA / name / "model"
        mdir.mkdir(parents=True, exist_ok=True)
        y = d / "project.yaml"
        text = y.read_text(encoding="utf-8").rstrip() + f"\ncompany: {company}\n"
        text = pack_tools.set_key(text, "dynamic_rules", "true")
        if arch_ifc:
            dst = mdir / ("ARCH_" + Path(arch_ifc).name)
            shutil.move(str(arch_ifc), dst)
            text += f'rooms_model: "data/{name}/model/{dst.name}"\n'
        shutil.move(str(mep_ifc), mdir / Path(mep_ifc).name)
        y.write_text(text, encoding="utf-8")
        if documents:
            pack_tools.add_documents(name, [Path(p) for p in documents])
        if rules is not None or rules_file:
            pack_tools.set_rules(name, rules, Path(rules_file) if rules_file else None)
    except Exception:
        shutil.rmtree(d, ignore_errors=True)
        shutil.rmtree(DATA / name, ignore_errors=True)
        raise
    return name


def company_rules_text(pack_dir: Path) -> str:
    """A company's (or project's) rules and conventions as one text for one box (pack_tools.read_merged_rules)."""
    return pack_tools.read_merged_rules(pack_dir)


def save_company_rules(pack_dir: Path, text: str) -> None:
    """Save the one-box text back: rules and conventions each to their own file (pack_tools.write_merged_rules)."""
    pack_tools.write_merged_rules(pack_dir, text)


def title(pack: str) -> str:
    p = PACKS / pack / "project.yaml"
    cfg = yaml.safe_load(p.read_text(encoding="utf-8")) if p.exists() else {}
    return str((cfg or {}).get("title") or "")


# ------------------------------------------------------------------ runs

def alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    try:  # a finished child that was not reaped is a zombie
        return Path(f"/proc/{pid}/stat").read_text().split()[2] != "Z"
    except OSError:
        return True


def format_duration(seconds: float | None) -> str:
    """A time span in words: "42 s", "14 min", "1 h 13 min" ("" when not known)."""
    if seconds is None:
        return ""
    s = max(0, round(seconds))
    if s < 60:
        return f"{s} s"
    hours, minutes = divmod(round(s / 60), 60)
    return f"{minutes} min" if not hours else f"{hours} h" + (f" {minutes} min" if minutes else "")


def _seconds(start: str | None, end: str | None) -> float | None:
    try:
        return max(0.0, (dt.datetime.fromisoformat(end) - dt.datetime.fromisoformat(start)).total_seconds())
    except (TypeError, ValueError):
        return None


def status(rd: Path) -> dict:
    """Where a run stands, in words for the page: step, ready, stopped, agents finished of those started, times
    (duration_s: from start to finish, once it finished)."""
    st = json.loads((rd / "app_status.json").read_text()) if (rd / "app_status.json").exists() else {}
    launch = json.loads((rd / "app_launch.json").read_text()) if (rd / "app_launch.json").exists() else {}
    joined = (rd / "join" / "summary.json").exists()
    stage = st.get("stage") or ("done" if joined else "prepare")
    if stage not in ("done", "failed") and launch.get("pid") and not alive(int(launch["pid"])):
        stage, st["note"] = "failed", "The run stopped unexpectedly."
    metas = [json.loads(p.read_text()) for p in rd.glob("location/run_meta.json")] + \
        [json.loads(p.read_text()) for p in rd.glob("classes/*/run_meta.json")]
    started = [d for d in [rd / "location", *rd.glob("classes/*")] if d.is_dir()]
    return {"stage": stage, "step": STEPS.get(stage, stage), "ready": stage == "done" and joined,
            "failed": stage == "failed" or (stage == "done" and not joined), "note": st.get("note", ""),
            "agents_done": sum(1 for m in metas if m.get("status") not in (None, "running")),
            "agents_started": len(started), "started": st.get("started") or launch.get("started"),
            "finished": st.get("finished"),
            "duration_s": _seconds(st.get("started") or launch.get("started"), st.get("finished"))}


def placed_classes(rd: Path) -> dict[str, int]:
    """{IFC class: elements} of the run's converted model, the classes the pipeline runs agents for; {} while there is
    no database (or it is still being written)."""
    try:
        from ifc_lca.scout.kit import DATABASES, SPATIAL
        from ifc_lca.base.duckdb_engine import connect_four_tables

        cfg = yaml.safe_load((PACKS / rd.parent.name / "project.yaml").read_text()) or {}
        model = cfg["model"]
        db = next(iter(sorted((DATA / model).glob("*.four_tables.duckdb"))), DATABASES.get(model))
        if db and Path(db).exists():
            con = connect_four_tables(db, read_only=True)
            try:
                return dict(con.execute(
                    "SELECT source_ifc_class, count(DISTINCT source_step_id) FROM relationships "
                    "WHERE attribute_name = 'ObjectPlacement' AND source_ifc_class NOT IN (SELECT unnest(?)) "
                    "GROUP BY 1", [list(SPATIAL)]).fetchall())
            finally:
                con.close()
    except (OSError, KeyError, ValueError, RuntimeError, duckdb.Error):
        pass  # Conversion may still be writing the database.
    return {}


def progress(rd: Path, now: dt.datetime | None = None) -> dict:
    """Progress from the run files and the converted model, without reading agent output."""
    now = now or dt.datetime.now()
    s = status(rd)
    st = json.loads((rd / "app_status.json").read_text()) if (rd / "app_status.json").exists() else {}
    try:
        elapsed = max(0, (now - dt.datetime.fromisoformat(s["started"])).total_seconds())
    except (TypeError, ValueError):
        elapsed = None

    # Use the same placed classes as the pipeline; workers create their folders only as they start.
    classes = placed_classes(rd)

    location = rd / "location"
    loc_meta = location / "run_meta.json"
    dirs = [d for d in (rd / "classes").glob("*") if d.is_dir()]
    completed = []
    active = []
    for d in dirs:
        meta = d / "run_meta.json"
        if meta.exists():
            m = json.loads(meta.read_text())
            if m.get("status") not in (None, "running"):
                completed.append(m)
            else:
                active.append(d)
        else:
            active.append(d)
    total = len(classes) if classes else None
    done = len(completed)
    if s["stage"] in ("done", "score") or (total is not None and done >= total):
        step = 3
    elif dirs:
        step = 2
    elif s["stage"] == "agents":
        step = 1
    else:
        step = 0
    fraction = done / total if total else 0
    bar = (0, 0.2, 0.4 + 0.5 * min(1, fraction), 0.95)[step]

    eta = None
    if not s["ready"] and not s["failed"]:
        durations = [m["wall_s"] for m in completed if isinstance(m.get("wall_s"), (int, float))
                     and m["wall_s"] > 0]
        if step == 3:
            eta = (60, 60)
        elif durations and total:
            # Early files approximate start even when the folder and transcript are updated.
            ages = [max(0, now.timestamp() - min((p.stat().st_mtime for p in d.rglob("*") if p.is_file()),
                                                default=d.stat().st_mtime)) for d in active]
            typical = max(statistics.median(durations), max(ages, default=0))
            workers = [max(typical - age, typical / 2) for age in ages]
            workers += [0] * max(0, 4 - len(workers))
            for _ in range(max(0, total - done - len(active))):
                i = workers.index(min(workers))
                workers[i] += typical
            remaining = max(workers, default=0) + 5  # finishing
            eta = (remaining, remaining)
        else:
            size = sum(classes.values())
            low, high = (5 + 55 * size / 20000) * 60, (10 + 110 * size / 20000) * 60
            eta = (max(60, low - (elapsed or 0)), max(60, high - (elapsed or 0)))

        # Estimates are whole minutes; coarser rounding avoids false precision on long runs.
        def rounded(seconds):
            minutes = max(1, seconds / 60)
            unit = 10 if minutes >= 60 else 5 if minutes > 20 else 1
            return max(1, math.ceil(minutes / unit) * unit) * 60

        eta = tuple(rounded(value) for value in eta)

    files = [rd / "app_status.json", rd / "app_run.log", loc_meta, location / "transcript.jsonl"]
    files += [p for d in dirs for p in (d / "transcript.jsonl", d / "run_meta.json")]
    times = [p.stat().st_mtime for p in files if p.exists()]
    activity_age = max(0, now.timestamp() - max(times)) if times else None
    return {"step": step, "fraction": bar, "done": done, "total": total, "elapsed": elapsed,
            "eta": eta, "activity": [d.name for d in active if (d / "transcript.jsonl").exists()],
            "activity_age": activity_age}


def new_tag() -> str:
    return f"run_{dt.datetime.now():%Y%m%d_%H%M%S}"


# ------------------------------------------------------------------ revisions, history, resume (2026-12-01)

AGENT_DONE = ("submitted", "salvaged_no_submit")
REV_RE = re.compile(r"_r(\d+)$")
NOT_COPIED = {"app_launch.json", "app_status.json", "app_run.log", "tester_comments.json", "join", "run_info.json",
              "rerun_feedback.json", "_failed"}  # top level of a run: a revision gets its own


def _json(p: Path) -> dict:
    try:
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    except ValueError:
        return {}


def read_run_info(rd: Path) -> dict:
    return _json(rd / "run_info.json")


def write_run_info(rd: Path, info: dict) -> None:
    rd.mkdir(parents=True, exist_ok=True)
    (rd / "run_info.json").write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8")


def _live(rd: Path) -> bool:
    """A process of the run still works on it: the app's launch, or app_run.py while its stage is not done/failed."""
    launch, st = _json(rd / "app_launch.json"), _json(rd / "app_status.json")
    return bool((launch.get("pid") and alive(int(launch["pid"])))
                or (st.get("pid") and st.get("stage") not in ("done", "failed") and alive(int(st["pid"]))))


def _agent_done(d: Path, final_file: str) -> bool:
    """An agent folder with its final result and a run that ended in a submit (as ifc_lca.mep.run._finished)."""
    return (d / "final" / final_file).exists() and _json(d / "run_meta.json").get("status") in AGENT_DONE


def next_revision_tag(pack: str, parent_tag: str, runs_root: Path | None = None) -> tuple[str, int]:
    """(<base>_r<n>, n) for the next revision of a run: <base> is the tag without its _r<n>, n one more than the
    highest revision of that base so far (a tag with no _r<n> is revision 1)."""
    base = REV_RE.sub("", parent_tag)
    root = (runs_root or RUNS) / pack
    pat = re.compile(re.escape(base) + r"_r(\d+)$")
    revs = [int(m.group(1)) for p in (root.iterdir() if root.exists() else []) if (m := pat.match(p.name))]
    m = REV_RE.search(parent_tag)
    n = max(revs + [int(m.group(1)) if m else 1]) + 1
    return f"{base}_r{n}", n


def prepare_revision(pack: str, parent_tag: str, plan: dict, feedback_text: str,
                     runs_root: Path | None = None) -> tuple[str, Path, Path]:
    """A new revision of a run for a rerun plan (ifc_lca.mep.runtime_setup.plan_rerun): an empty folder for a full
    rerun, else a copy of the parent's agent results (not its app files, comments or join: the rerun makes its own).
    The parent remains as it is. Writes run_info.json and rerun_feedback.json (the --feedback-file of the rerun).
    Returns (tag, folder, feedback file)."""
    root = (runs_root or RUNS) / pack
    parent = root / parent_tag
    if not parent.is_dir():
        raise ValueError(f"no run {parent_tag} of {pack}")
    tag, rev = next_revision_tag(pack, parent_tag, runs_root)
    rd = root / tag
    if plan.get("scope") == "full":
        rd.mkdir(parents=True)
    else:
        shutil.copytree(parent, rd, ignore=lambda d, names: [n for n in names if n in NOT_COPIED]
                        if Path(d) == parent else [])
    write_run_info(rd, {"revision": rev, "parent_tag": parent_tag, "scope": plan.get("scope"),
                        "classes": list(plan.get("classes") or []), "feedback": feedback_text,
                        "explained": plan.get("explanation", ""), "suggested_rule": plan.get("suggested_rule", ""),
                        "recompile_rules": bool(plan.get("recompile_rules")), "reconcile": bool(plan.get("reconcile")),
                        "created": dt.datetime.now().isoformat(timespec="seconds")})
    fb = rd / "rerun_feedback.json"
    fb.write_text(json.dumps({"default": feedback_text, "per_agent": plan.get("per_agent_notes") or {}},
                             ensure_ascii=False, indent=1), encoding="utf-8")
    return tag, rd, fb


def marked_feedback(rd: Path) -> list[dict]:
    """The lines and review items a tester marked wrong or commented on, with what the E-BOM says of them:
    [{kind: line | review, block, designation, unit, classes, check, comment}]."""
    import pandas as pd

    p = rd / "join" / "building_lines.csv"
    bl = pd.read_csv(p, keep_default_na=False, dtype=str) if p.exists() else pd.DataFrame()
    by_line = {line_key(r["block"], r["designation"], r["unit"]): r for r in bl.to_dict("records")} if len(bl) else {}
    rv = _json(rd / "join" / "review.json") if (rd / "join" / "review.json").exists() else []
    rv = rv.get("review", []) if isinstance(rv, dict) else rv
    by_review = {review_key(i, str(it.get("what", ""))): it for i, it in enumerate(rv) if isinstance(it, dict)}
    out = []
    for key, v in read_comments(rd).items():
        check, comment = str(v.get("check") or ""), str(v.get("comment") or "").strip()
        if check != "wrong" and not comment:
            continue
        if key.startswith("line | "):
            r = by_line.get(key) or dict(zip(("block", "designation", "unit"), key[7:].rsplit(" | ", 2)))
            out.append({"kind": "line", "block": r.get("block", ""), "designation": r.get("designation", ""),
                        "unit": r.get("unit", ""), "classes": r.get("classes", ""), "check": check, "comment": comment})
        elif key.startswith("review | "):
            it = by_review.get(key) or {"what": key.split(" | ", 2)[-1]}
            stage = str(it.get("stage", ""))
            out.append({"kind": "review", "block": str(it.get("where", "")), "designation": str(it.get("what", "")),
                        "unit": "", "classes": stage if stage.startswith("Ifc") else "", "check": check,
                        "comment": comment})
    return out


def checkpoint_summary(rd: Path, placed: dict | None = None) -> dict:
    """One run for the history list: ready, running or stopped (and whether it can be resumed), agents done of the
    model's classes, its revision and what it was rerun for, and the E-BOM's size when joined. ``placed``: the pack's
    placed_classes, when the caller has them already (one database read for a whole history)."""
    s, info, summ = status(rd), read_run_info(rd), _json(rd / "join" / "summary.json")
    state = "ready" if s["ready"] else "running" if _live(rd) else "stopped"
    done = sum(_agent_done(d, "elements.csv") for d in (rd / "classes").glob("*") if d.is_dir())
    placed = placed_classes(rd) if placed is None else placed
    total = len(placed) or len([d for d in (rd / "classes").glob("*") if d.is_dir()]) or None
    m = REV_RE.search(rd.name)
    return {"tag": rd.name, "state": state, "can_resume": state == "stopped", "done": done, "total": total,
            "location_done": _agent_done(rd / "location", "location.csv"),
            "revision": info.get("revision") or (int(m.group(1)) if m else 1), "parent_tag": info.get("parent_tag"),
            "scope": info.get("scope"), "feedback": info.get("feedback", ""), "started": s["started"],
            "finished": s["finished"], "duration_s": s["duration_s"], "note": s["note"], "lines": summ.get("lines"),
            "metres_billed": summ.get("metres_billed"), "pieces": summ.get("pieces")}


def run_history(pack: str, runs_root: Path | None = None, allowed_tags: set[str] | None = None) -> list[dict]:
    """checkpoint_summary of every run of a pack (not the _-folders such as _scores), newest first."""
    root = (runs_root or RUNS) / pack
    rds = [d for d in (root.iterdir() if root.exists() else []) if d.is_dir() and not d.name.startswith("_")
           and (allowed_tags is None or d.name in allowed_tags)]
    placed = placed_classes(rds[0]) if rds else {}  # the same model for every run of the pack
    return [checkpoint_summary(d, placed) for d in sorted(rds, key=lambda d: d.stat().st_mtime, reverse=True)]


def check_can_resume(rd: Path) -> None:
    """ValueError when a run must not be resumed: it does not exist, it is ready, or its process still runs."""
    if not rd.is_dir():
        raise ValueError(f"There is no run {rd.name}.")
    if status(rd)["ready"]:
        raise ValueError("This run is finished; there is nothing to resume.")
    if _live(rd):
        raise ValueError("This run is still running.")


# ------------------------------------------------------------------ comments

def comments_path(rd: Path) -> Path:
    return rd / "tester_comments.json"


def read_comments(rd: Path) -> dict:
    p = comments_path(rd)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def save_comments(rd: Path, rows: dict[str, dict], user: str) -> int:
    """Merge {key: {"check": ..., "comment": ...}}; a row with neither is removed. Returns how many rows changed."""
    old = read_comments(rd)
    now = dt.datetime.now().isoformat(timespec="seconds")
    n = 0
    for key, v in rows.items():
        v = {"check": (v.get("check") or "").strip(), "comment": (v.get("comment") or "").strip()}
        prev = old.get(key, {})
        if (prev.get("check", ""), prev.get("comment", "")) == (v["check"], v["comment"]):
            continue
        n += 1
        if v["check"] or v["comment"]:
            old[key] = {**v, "by": user, "at": now}
        else:
            old.pop(key, None)
    if n:
        comments_path(rd).write_text(json.dumps(old, ensure_ascii=False, indent=1), encoding="utf-8")
    return n


def line_key(block: str, designation: str, unit: str) -> str:
    return f"line | {block} | {designation} | {unit}"


def review_key(i: int, what: str) -> str:
    return f"review | {i} | {what[:80]}"


if __name__ == "__main__":
    a = sys.argv[1:]
    if len(a) >= 2 and a[0] == "setup":
        print(setup_company(a[1], a[a.index("--from") + 1] if "--from" in a else None))
    else:
        sys.exit(__doc__)
