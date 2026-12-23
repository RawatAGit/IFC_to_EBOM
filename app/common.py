"""Shared helpers of the app: paths, packs, runs, providers, cost estimate. Reads files only; never stores a key."""

from __future__ import annotations

import datetime as dt
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd
import streamlit as st
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

PACKS = ROOT / "ifc_lca" / "mep" / "projects"
RUNS = ROOT / "runs" / "mep_harness"
DATA = ROOT / "data"
DEMO = ROOT / "runs" / "demo"
REAL_PACKS, REAL_RUNS = PACKS, RUNS
if os.environ.get("MEP_FULL_APP") != "1":        # the tester's version shows nothing before the login, which opens only the
    PUBLIC = ROOT / "runs" / "public"            # runs granted to the company; these folders may be missing or empty
    PACKS, RUNS, DEMO, DATA = PUBLIC / "packs", PUBLIC / "runs", PUBLIC / "demo", PUBLIC / "data"
LABELS = Path(__file__).with_name("display_names.yaml")
FLAG_RULE, FLAG_ROUND = "rule-based line", "rounded to sticks"

CSS = """
<style>
  .block-container {padding-top: 2.2rem; max-width: 1250px;}
  div[data-testid="stMetricValue"] {font-size: 1.5rem;}
  .muted {color: #6b7280; font-size: 0.9rem;}
</style>
"""


def page(title: str, icon: str = "") -> None:
    st.set_page_config(page_title=f"MEP E-BOM - {title}", layout="wide")
    st.session_state["company_data"] = False      # every page starts on the public copy
    st.markdown(CSS, unsafe_allow_html=True)
    st.title(title)


@st.cache_data(ttl=60)
def bootstrap() -> str:
    r = subprocess.run([sys.executable, str(ROOT / "tools" / "bootstrap.py")], capture_output=True, text=True)
    return r.stdout + r.stderr


def packs() -> list[str]:
    root = packs_root()
    if not root.is_dir():
        return []
    return sorted(p.name for p in root.iterdir() if (p / "project.yaml").exists() and not p.name.startswith("_"))


def packs_root() -> Path:
    return REAL_PACKS if st.session_state.get("company_data") else PACKS


def runs_root() -> Path:
    return REAL_RUNS if st.session_state.get("company_data") else RUNS


def login_gate() -> str:
    """The company of the person signed in; anyone else gets the form and goes no further on this page."""
    import logins

    company = st.session_state.get("company")
    if company:
        st.sidebar.caption(f"Signed in: {company}")
        if st.sidebar.button("Sign out"):
            st.session_state.pop("company")
            st.rerun()
        return company
    st.info("Sign in with the login your company was given. Each company sees only its own projects.")
    with st.form("login"):
        user = st.text_input("Username")
        password = st.text_input("Password", type="password")
        sent = st.form_submit_button("Sign in", type="primary")
    if sent:
        company = logins.check(user, password)
        if company:
            st.session_state["company"], st.session_state["user"] = company, user.strip()
            st.rerun()
        st.error("That username and password do not match.")
    st.stop()


def pack_label(pack: str) -> str:
    """What a page calls a project: its display name, else the title in its project.yaml, never its folder name
    when either is set. (``name:`` is not used: the blank template holds a long description there.)"""
    names = yaml.safe_load(LABELS.read_text(encoding="utf-8")) if LABELS.exists() else {}
    if (names or {}).get(pack):
        return names[pack]
    try:
        cfg = yaml.safe_load((packs_root() / pack / "project.yaml").read_text(encoding="utf-8")) or {}
    except (OSError, yaml.YAMLError):
        cfg = {}
    return str(cfg.get("title") or "").strip() or pack


VOCABULARY = "Company / contractor vocabulary (your E-BOM product names)"
VOCABULARY_EXAMPLE = pd.DataFrame(
    [("Spiral duct 100", "m", "duct", "HVAC", "Straight round duct carrying supply or exhaust air"),
     ("Duct bend 100 90", "kpl", "bend", "HVAC", "90-degree round duct elbow changing airflow direction"),
     ("Air terminal 100", "kpl", "terminal", "HVAC", "Air terminal / diffuser supplying air into a room"),
     ("Copper pipe 15", "m", "pipe", "Plumbing", "Copper pipe carrying heating or domestic water"),
     ("Ball valve 15", "kpl", "valve", "Plumbing", "Shut-off ball valve controlling flow in a pipe")],
    columns=["name", "unit", "kind", "discipline", "what it means"])


def vocabulary_help(key: str | None = None) -> None:
    """What the company vocabulary is, the example CSV to download and the example table (New run, Company settings)."""
    import pack_tools

    st.caption("Every contractor uses different product names for the same 3D MEP model elements (for example, one "
               "company writes `DUCT-R 100` for a round air duct while another writes `Spiral duct 100`). This table "
               "defines your company's vocabulary so the E-BOM uses your exact names — it tells the AI what elements "
               "are called and how they are measured. The AI never invents a company name; anything missing is "
               "flagged for review.")
    st.download_button("Download example vocabulary (CSV)", pack_tools.starter_catalogue_csv(),
                       file_name="example_vocabulary.csv", mime="text/csv", key=key)
    st.caption("Want to see the format? Download this example CSV, open it in Excel, replace the rows with your "
               "company's own E-BOM product names, and upload it below. Columns: `name` (your E-BOM designation), "
               "`unit` (`m` or `kpl`), `kind` (element category such as `duct`, `pipe`, `bend`, `valve`), "
               "`discipline` (e.g. `IV`, `LVV`, `HVAC`), and optional `meaning` (what the element is/does).")
    with st.expander("See example vocabulary & what each element means"):
        st.dataframe(VOCABULARY_EXAMPLE, hide_index=True, width="stretch")


def run_label(pack: str, tag: str) -> str:
    """What a page calls a run: its date, because a tag can hold a project or a person's name; a revision (a rerun
    made from another run, tools/projects.prepare_revision) adds its number: "Rev 2 · Run of 1 Dec 2026, 10:15"."""
    p = runs_root() / pack / tag
    if not p.exists():
        return "Run"
    label = f"Run of {dt.datetime.fromtimestamp(p.stat().st_mtime):%-d %b %Y, %H:%M}"
    rev = revision(p)
    return f"Rev {rev} · {label}" if rev > 1 or _run_info(p).get("parent_tag") else label


def _run_info(rd: Path) -> dict:
    import projects

    return projects.read_run_info(rd)


def revision(rd: Path) -> int:
    """The revision number of a run: from its run_info.json, else from a tag ending _r<n>, else 1."""
    import projects

    m = projects.REV_RE.search(rd.name)
    return int(_run_info(rd).get("revision") or (m.group(1) if m else 1))


def revision_caption(pack: str, rd: Path) -> str | None:
    """'Rev 2 · created from Rev 1 (Run of ...): "<feedback>"' for a revision, None for a first run."""
    info = _run_info(rd)
    parent = info.get("parent_tag")
    if not parent:
        return None
    prd = runs_root() / pack / parent
    fb = str(info.get("feedback") or "").strip()
    fb = fb if len(fb) <= 160 else fb[:157] + "…"
    return (f"Rev {revision(rd)} · created from Rev {revision(prd)} ({run_label(pack, parent).split(' · ')[-1]})"
            + (f': "{fb}"' if fb else ""))


def public_name(pack: str, tag: str = "") -> str:
    """A pack and run for a download's file name."""
    return re.sub(r"\W+", "_", f"{pack_label(pack)} {run_label(pack, tag) if tag else ''}").strip("_").lower()


def scrub(text: str) -> str:
    """Folder names out of text shown on a page (paths, logs)."""
    for p in packs():
        text = text.replace(p, re.sub(r"\W+", "_", pack_label(p)).lower())
    return text


def pack_cfg(pack: str) -> dict:
    return yaml.safe_load((packs_root() / pack / "project.yaml").read_text(encoding="utf-8")) or {}


def load_project(pack: str):
    from ifc_lca.mep.project import load

    return load(pack, packs_root())


def load_project_for_run(pack: str, rd: Path):
    """The pack as a run saw it: with the run's own generated template and compiled rules, when it made them."""
    proj = load_project(pack)
    proj.apply_runtime_overrides(rd)
    return proj


def _run_json(p: Path):
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def compiled_rules(rd: Path) -> dict | None:
    """The run's rules compiled into parameters (ifc_lca/mep/runtime_setup.py), or None."""
    return _run_json(rd / "compiled_rules.json")


def generated_template(rd: Path) -> dict | None:
    """The block template the run built for itself (ifc_lca/mep/runtime_setup.py), or None."""
    return _run_json(rd / "generated_template.json")


def template_notes(rd: Path) -> list[str]:
    """Notes of the run's template step (a fallback to one block per storey and why)."""
    return _run_json(rd / "runtime_template" / "notes.json") or []


def interpretation(rd: Path) -> None:
    """A collapsed section: how the run read the stated rules and block instructions. Nothing when it read neither."""
    tpl, comp = generated_template(rd), compiled_rules(rd)
    if tpl is None and comp is None:
        return
    with st.expander("How your rules & blocks were interpreted"):
        if tpl is not None:
            n_tabs = sum(len(tabs) for tabs in tpl.values())
            n_blocks = sum(len(b) for tabs in tpl.values() for b in tabs.values())
            st.markdown(f"**Blocks:** {n_blocks} blocks in {n_tabs} tabs, made for this run "
                        f"({', '.join(tpl) or 'no discipline'}).")
            for note in template_notes(rd):
                st.caption(f"- {note}")
        if comp is not None:
            rows = [{"stick (m)": r.get("stick_m"),
                     "applies to": "; ".join(f"{k}: {', '.join(r[k])}" for k in
                                             ("kinds", "families", "disciplines", "name_contains") if r.get(k))
                     or "all metre lines", "from the rule": r.get("reason", "")}
                    for r in comp.get("rounding_rules") or []]
            if rows:
                st.markdown("**Rounding to whole lengths** (stick 0 = not rounded; the first matching rule wins)")
                st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
            if comp.get("not_filled"):
                st.markdown("**Tabs left empty:** " + ", ".join(comp["not_filled"]))
            opts = {k: v for k, v in (comp.get("output_options") or {}).items() if v is not None}
            if opts:
                st.markdown("**Workbooks:** " + "; ".join(
                    f"{'empty system columns' if k == 'omit_empty_blocks' else 'empty tabs'} "
                    f"{'left out' if v else 'kept'}" for k, v in opts.items()))
            if isinstance(comp.get("connectors"), dict):
                k = comp["connectors"]
                st.markdown(f"**Connectors:** {k.get('family', '')} between {', '.join(k.get('between') or [])} "
                            f"({k.get('rule', '')})")
            if not (rows or comp.get("not_filled") or comp.get("connectors") or opts):
                st.markdown("No rule was turned into a fixed setting; the agents read the rules themselves.")
            for note in comp.get("notes") or []:
                st.caption(f"- {note}")


def model_db(model: str) -> Path | None:
    """The four-table database of a model key: data/<model>/*.four_tables.duckdb (as the patched kit registers it)."""
    hits = sorted((DATA / model).glob("*.four_tables.duckdb"))
    if hits:
        return hits[0]
    from ifc_lca.scout import kit

    p = kit.DATABASES.get(model)
    return Path(p) if p and Path(p).exists() else None


def model_files(model: str) -> list[Path]:
    d = DATA / model / "model"
    return sorted(p for p in d.iterdir() if p.is_file()) if d.exists() else []


def expert_books(pack: str) -> dict:
    p = DATA / pack / "expert" / "ebom.json"
    return json.loads(p.read_text()) if p.exists() else {}


# ------------------------------------------------------------------ runs

def runs_of(pack: str) -> list[str]:
    d = runs_root() / pack
    if not d.exists():
        return []
    return sorted((p.name for p in d.iterdir() if p.is_dir() and not p.name.startswith("_")),
                  key=lambda n: -(d / n).stat().st_mtime)


def can_score() -> bool:
    """A scorer against an expert E-BOM is an optional add-on (ifc_lca/mep/eval/), not part of this repository."""
    return (ROOT / "ifc_lca" / "mep" / "eval" / "score.py").exists()


def example_tags() -> dict[tuple[str, str], str]:
    out = {}
    for m in sorted((ROOT / "examples").glob("*/EXAMPLE.json")):
        e = json.loads(m.read_text())
        out[(e["project"], e["tag"])] = m.parent.name
    return out


def run_dir(pack: str, tag: str) -> Path:
    return runs_root() / pack / tag


def agent_metas(rd: Path) -> list[dict]:
    """Every agent of a run (location, classes; earlier waves too) with its status, turns and cost."""
    out = []
    for d in [rd / "location", *sorted((rd / "classes").glob("*"))] if rd.exists() else []:
        if not d.is_dir():
            continue
        m = json.loads((d / "run_meta.json").read_text()) if (d / "run_meta.json").exists() else {}
        tr = d / "transcript.jsonl"
        turns = m.get("turns")
        if turns is None and tr.exists():
            with tr.open("rb") as f:
                turns = sum(1 for _ in f)
        out.append({"agent": d.name, "status": m.get("status") or ("running" if tr.exists() else "waiting"),
                    "turns": turns, "checks": m.get("checks"), "cost_usd": m.get("cost_usd"),
                    "wall_min": round(m["wall_s"] / 60, 1) if m.get("wall_s") else None,
                    "model": m.get("model")})
    return out


def duration(seconds: float) -> str:
    import projects

    return projects.format_duration(seconds)


def show_progress(p: dict, box=st) -> None:
    """A running run in words (tools/projects.progress): milestones with ticks, a bar, component types done, time
    running, activity. No time left is shown (2026-12-01): the steps take very different times, so no estimate holds."""
    labels = ["Reading the model", "Placing items on floors and blocks", "Counting by type", "Finishing"]
    if p["total"] is not None:
        labels[2] += f" ({p['done']} / {p['total']} component types done)"
    for i, label in enumerate(labels):
        box.markdown(f"{'✓' if i < p['step'] else '▶' if i == p['step'] else '○'} {label}")
    box.progress(p["fraction"])
    box.caption((f"Running for {duration(p['elapsed'])}" if p["elapsed"] is not None else "Running") + ".")
    if p["activity"]:
        box.caption("Working on: " + ", ".join(plain_class(name).lower() for name in p["activity"]) + ".")
    if p["activity_age"] is not None:
        age = duration(p["activity_age"])
        if p["activity_age"] >= 600:
            box.warning(f"No activity for {age}; we may need to look at it.")
        else:
            box.caption(f"Last activity {age} ago.")


def completed_in(rd: Path) -> str | None:
    """"Completed in 1 h 13 min" for a ready run whose start and finish are known, else None."""
    import projects

    s = projects.status(rd)
    return f"Completed in {duration(s['duration_s'])}" if s["ready"] and s["duration_s"] is not None else None


def run_cost(rd: Path) -> float:
    return sum(float(json.loads(p.read_text()).get("cost_usd") or 0) for p in rd.rglob("run_meta.json"))


def read_csv(p: Path) -> pd.DataFrame:
    return pd.read_csv(p, keep_default_na=False) if p.exists() else pd.DataFrame()


def derived_lines(rd: Path) -> pd.DataFrame:
    """Lines made by a stated rule (classes/*/final/derived.csv): block, designation, convention, basis."""
    parts = []
    for f in sorted((rd / "classes").glob("*/final/derived.csv")):
        t = read_csv(f)
        if len(t):
            t.insert(0, "class", f.parents[1].name)
            parts.append(t)
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(
        columns=["class", "block", "designation", "unit", "qty", "convention", "basis"])


def ebom_lines(rd: Path) -> pd.DataFrame:
    """join/building_lines.csv with flags: rule-based (a derived line) and rounded (billed above measured)."""
    t = read_csv(rd / "join" / "building_lines.csv")
    if t.empty:
        return t
    parts = t["block"].str.split(" | ", n=2, regex=False)
    t.insert(0, "discipline", parts.str[0])
    t.insert(1, "tab", parts.str[1])
    t["block_title"] = parts.str[2]
    flags = []
    for src, m, b in zip(t["sources"].astype(str), pd.to_numeric(t["measured"], errors="coerce"),
                         pd.to_numeric(t["billed"], errors="coerce")):
        f = []
        if "derived" in src:
            f.append(FLAG_RULE)
        if pd.notna(m) and pd.notna(b) and b > m + 1e-9:
            f.append(FLAG_ROUND)
        flags.append(", ".join(f))
    t["flags"] = flags
    d = derived_lines(rd)
    if len(d):
        basis = (d.groupby(["block", "designation"])
                 .apply(lambda g: " | ".join(f"{c}: {b}" for c, b in zip(g["convention"], g["basis"])),
                        include_groups=False).rename("rule_basis").reset_index())
        t = t.merge(basis, on=["block", "designation"], how="left")
    else:
        t["rule_basis"] = ""
    t["rule_basis"] = t["rule_basis"].fillna("")
    return t


def review_items(rd: Path) -> pd.DataFrame:
    p = rd / "join" / "review.json"
    if not p.exists():
        return pd.DataFrame()
    r = json.loads(p.read_text())
    r = r.get("review", r) if isinstance(r, dict) else r
    t = pd.DataFrame(r)
    keep = [c for c in ("stage", "kind", "members", "what", "where") if c in t.columns]
    return t[keep + [c for c in t.columns if c not in keep]]


# ------------------------------------------------------------------ menu and feedback

def full_app() -> bool:
    """The default is the tester's version; MEP_FULL_APP=1 adds the pages that start runs and the technical views."""
    return os.environ.get("MEP_FULL_APP") == "1"


def dev_pages() -> bool:
    """MEP_DEV_PAGES=1 adds the company (tester) pages to the full app's menu."""
    return os.environ.get("MEP_DEV_PAGES") == "1"


def nav_pages(full: bool | None = None, dev: bool | None = None) -> dict[str, list[tuple[str, str]]]:
    """The menu (app/Home.py) as {section: [(page file, title), ...]}; the first page opens first, section "" has no
    header. One working set per version: the tester's Projects, E-BOM, Company settings and Feedback; the full app's
    run, results, workspace, settings and feedback. The full app shows the tester pages only with MEP_DEV_PAGES=1."""
    full = full_app() if full is None else full
    dev = dev_pages() if dev is None else dev
    feedback, settings = ("pages/5_Feedback.py", "Tell us what you think"), ("pages/11_Company_settings.py",
                                                                            "Company settings")
    if full:
        menu = {"Takeoff workflow": [("pages/1_New_run.py", "New project & run"), ("pages/3_Results.py", "E-BOM & Results"),
                                     ("pages/7_Workspace.py", "Interactive Workspace"), settings, feedback]}
        if dev:
            menu["Developer pages"] = [("pages/9_Projects.py", "Company projects"), ("pages/10_EBOM.py", "Company E-BOM")]
        return menu
    return {"": [("pages/9_Projects.py", "Projects"), ("pages/10_EBOM.py", "E-BOM"), settings, feedback]}


def demo_pack() -> str:
    """The pack feedback is kept under: the first with demo content, else the first pack, else "general"."""
    names = packs()
    return next((p for p in names if (DEMO / p / "scenarios.yaml").exists()), names[0] if names else "general")


def add_feedback(pack: str, answer: dict) -> None:
    p = DEMO / pack / "feedback.jsonl"
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a", encoding="utf-8") as f:
        f.write(json.dumps(answer, ensure_ascii=False) + "\n")


def read_feedback(pack: str) -> list[dict]:
    p = DEMO / pack / "feedback.jsonl"
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines()] if p.exists() else []


def plain_class(name: str) -> str:
    """IfcDuctFitting -> Duct fitting."""
    words = re.sub(r"([a-z])([A-Z])", r"\1 \2", name.removeprefix("Ifc"))
    return words[:1] + words[1:].lower()


def demo_config(pack: str) -> dict:
    p = DEMO / pack / "scenarios.yaml"
    return (yaml.safe_load(p.read_text(encoding="utf-8")) or {}) if p.exists() else {}


def line_changes(before: Path, after: Path) -> pd.DataFrame:
    """E-BOM lines whose billed quantity differs between two runs, largest change first."""
    key = ["block", "designation", "unit"]
    a, b = (read_csv(r / "join" / "building_lines.csv")[key + ["billed"]] for r in (before, after))
    t = a.merge(b, on=key, how="outer", suffixes=("_before", "_after"))
    t[["billed_before", "billed_after"]] = t[["billed_before", "billed_after"]].apply(pd.to_numeric).fillna(0.0)
    t["change"] = (t["billed_after"] - t["billed_before"]).round(3)
    t = t[t["change"].abs() > 1e-6]
    return t.reindex(t["change"].abs().sort_values(ascending=False).index).reset_index(drop=True)


def rerun_estimate(rd: Path, agents: list[str], parallel: int = 3) -> dict:
    """Time and cost of rerunning some agents, from what the same agents took in a finished run."""
    rows = [a for a in agent_metas(rd) if a["agent"] in agents]
    minutes = [a["wall_min"] or 0 for a in rows]
    return {"cost": sum(a["cost_usd"] or 0 for a in rows),
            "minutes": max(max(minutes, default=0), sum(minutes) / parallel)}


# ------------------------------------------------------------------ providers and cost

RUN_ROW = "azure_ds_v4_flash_thinking"   # the only row the app runs on: Azure AI Foundry, EU Data Zone


def run_row():
    from ifc_lca.base.providers import load_rows

    return load_rows()[RUN_ROW]


def run_key(row) -> str:
    """The row's key, from the environment or .env. It goes to the run's process only and is never shown."""
    return _setting(row.api_key_env)


def _setting(name: str) -> str:
    """A variable from the environment, else from the .env of this folder, else ''."""
    from dotenv import dotenv_values

    return os.environ.get(name) or dotenv_values(ROOT / ".env").get(name) or ""


def endpoint_env(row) -> dict[str, str]:
    """The variables the row's endpoint names (AZURE_FOUNDRY_BASE_URL ...), as far as they are set."""
    return {v: x for v in row.base_url_env if (x := _setting(v))}


def connection_ready(row) -> bool:
    """The row has its key and its endpoint, so a model call can be made."""
    return bool(run_key(row)) and set(endpoint_env(row)) == set(row.base_url_env)


def run_budget() -> dict:
    """What the runs started from the app have used of their shared budget."""
    from app_run import BUDGET_USD, METER, STOP_MARGIN_USD
    from ifc_lca.base.providers import meter_spend

    spent = meter_spend(str(METER))
    return {"spent": spent, "budget": BUDGET_USD, "left": max(0.0, BUDGET_USD - spent),
            "used_up": spent >= BUDGET_USD - STOP_MARGIN_USD}


@st.cache_data(ttl=3600)
def tokens_per_agent() -> dict:
    """Average tokens of one agent of the example runs (uncached prompt, cached prompt, completion)."""
    rows = []
    for m in sorted((ROOT / "examples").glob("*/**/run_meta.json")):
        d = json.loads(m.read_text())
        if d.get("prompt"):
            rows.append((d["prompt"] - d.get("cache_hit", 0), d.get("cache_hit", 0), d.get("completion", 0)))
    if not rows:
        return {"input": 2.0e6, "cached": 1.5e6, "output": 0.1e6, "n": 0}
    t = pd.DataFrame(rows, columns=["input", "cached", "output"])
    return {**t.mean().to_dict(), "n": len(t)}


def cost_estimate(row, n_classes: int, plan: bool) -> dict:
    tok = tokens_per_agent()
    p = row.prices
    per_agent = (tok["input"] * p.get("input", 0) + tok["cached"] * p.get("cached", 0)
                 + tok["output"] * p.get("output", 0)) / 1e6
    n_agents = 1 + n_classes + max(1, round(n_classes / 4)) + 1 + (1 if plan else 0)  # location, classes,
    # reconcile reruns (about a quarter of the classes in the example), relocate, plan
    return {"agents": n_agents, "per_agent": per_agent, "low": 0.5 * per_agent * n_agents,
            "mid": per_agent * n_agents, "high": 2.0 * per_agent * n_agents, "basis_agents": tok["n"]}


def n_classes(model: str) -> int | None:
    db = model_db(model)
    if not db:
        return None
    from ifc_lca.scout import kit

    kit.DATABASES.setdefault(model, db)  # a database converted after the app started
    try:
        return len(kit.classes(model))
    except Exception:  # noqa: BLE001 - an estimate only
        return None


def has_bwrap() -> bool:
    return shutil.which("bwrap") is not None


def start_run(pack: str, tag: str, args: list[str]) -> int:
    """Start tools/app_run.py in the background; its log and launch record go in the run folder."""
    import datetime as dt

    row = run_row()
    rd = run_dir(pack, tag)
    rd.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, str(ROOT / "tools" / "app_run.py"), pack, "--tag", tag, *args]
    with (rd / "app_run.log").open("w") as log:
        proc = subprocess.Popen(cmd, cwd=ROOT, env=env_for_run(row, run_key(row)), stdout=log, stderr=subprocess.STDOUT,
                                start_new_session=True)
    (rd / "app_launch.json").write_text(json.dumps({"pid": proc.pid, "cmd": cmd[1:], "provider": row.name,
                                                    "started": dt.datetime.now().isoformat(timespec="seconds")}))
    return proc.pid


def env_for_run(row, key: str) -> dict:
    env = {k: v for k, v in os.environ.items() if not k.endswith(("_API_KEY", "_API_TOKEN"))}
    env.update(EI_PROVIDER=row.name, PYTHONPATH=str(ROOT), PYTHONUNBUFFERED="1", **endpoint_env(row))
    env[row.api_key_env] = key
    return env


# ------------------------------------------------------------------ resume, revisions (2026-12-01)

def start_resume(pack: str, tag: str, args: list[str] | None = None) -> int:
    """Resume a stopped run in the background (tools/app_run.py --resume: only what is not finished runs). The log
    goes on in the same app_run.log; ValueError when the run must not be resumed (projects.check_can_resume)."""
    import projects

    rd = run_dir(pack, tag)
    projects.check_can_resume(rd)
    row = run_row()
    cmd = [sys.executable, str(ROOT / "tools" / "app_run.py"), pack, "--tag", tag, "--resume", *(args or [])]
    now = dt.datetime.now().isoformat(timespec="seconds")
    with (rd / "app_run.log").open("a") as log:
        log.write(f"\n--- resumed {now} ---\n")
        log.flush()
        proc = subprocess.Popen(cmd, cwd=ROOT, env=env_for_run(row, run_key(row)), stdout=log, stderr=subprocess.STDOUT,
                                start_new_session=True)
    launch = _run_json(rd / "app_launch.json") or {}
    launch.update(pid=proc.pid, cmd=cmd[1:], provider=row.name, resumed=[*launch.get("resumed", []), now])
    launch.setdefault("started", now)
    (rd / "app_launch.json").write_text(json.dumps(launch))
    return proc.pid


def revision_args(plan: dict, fb_path: Path, recompile: bool, parallel: int = 8, max_turns: int = 350) -> list[str]:
    """The tools/app_run.py arguments of a rerun plan (ifc_lca/mep/runtime_setup.plan_rerun)."""
    knobs = ["--parallel", str(parallel), "--max-turns", str(max_turns)]
    rc = ["--recompile-rules"] if recompile else []
    scope = plan.get("scope")
    if scope == "join_only":
        return ["--stage", "join"] + rc
    if scope == "classes":
        return (["--stage", "classes", "--classes", *plan["classes"], "--feedback-file", str(fb_path)] + knobs
                + (["--reconcile-after"] if plan.get("reconcile", True) else []) + rc)
    if scope == "location":
        return ["--stage", "location", "--feedback-file", str(fb_path)] + knobs + rc
    if scope == "full":
        return knobs
    raise ValueError(f"unknown scope {scope!r}")


def start_revision(pack: str, parent_tag: str, plan: dict, feedback_text: str, *, save_rule: bool = False,
                   rule_text: str | None = None, company: str | None = None, parallel: int = 8,
                   max_turns: int = 350) -> tuple[str, int]:
    """Start the next revision of a run for a rerun plan: the rule added to the project rules when asked, a copy of
    the run (projects.prepare_revision; the parent remains as it is), then tools/app_run.py on the copy. The new run is
    granted to ``company``. Returns (new tag, process id)."""
    import pack_tools
    import projects

    if plan.get("scope") == "classes" and not plan.get("classes"):
        raise ValueError("Choose at least one element type to run again.")
    if save_rule:
        rule = (rule_text if rule_text is not None else plan.get("suggested_rule") or feedback_text).strip()
        if rule:  # in place of the rule it changes (runtime_setup.validate_plan), else added
            pdir = packs_root() / pack
            pack_tools.write_merged_rules(pdir, pack_tools.replace_rule(
                pack_tools.read_merged_rules(pdir), plan.get("replaces_rule") or "", rule))
    tag, _, fb = projects.prepare_revision(pack, parent_tag, plan, feedback_text, runs_root=runs_root())
    pid = start_run(pack, tag, revision_args(plan, fb, bool(plan.get("recompile_rules") or save_rule),
                                             parallel, max_turns))
    if company:
        import logins

        logins.grant(company, pack, tag)
    return tag, pid


def _with_provider_env(fn):
    """fn() with the app's provider row, its endpoint and its key in os.environ (the model call of plan_rerun reads them there),
    metered with the app runs; the environment is put back as it was afterwards. The key is never shown or logged."""
    from tools.app_run import METER

    row = run_row()
    new = {"EI_PROVIDER": row.name, row.api_key_env: run_key(row), "USAGE_METER": str(METER),
           **endpoint_env(row)}
    old = {k: os.environ.get(k) for k in new}
    try:
        os.environ.update({k: v for k, v in new.items() if v})
        return fn()
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


# ------------------------------------------------------------------ review: names the catalogue lacks (2026-12-01)

CATALOGUE_WORD = re.compile(r"catalog", re.I)


def missing_catalogue_items(review: pd.DataFrame) -> pd.DataFrame:
    """Review items of an element type (stage Ifc...) that speak of the catalogue: elements the agents could not bill
    because the vocabulary has no name for them, or names billed that it does not list."""
    if review.empty or not {"stage", "what"} <= set(review.columns):
        return review.iloc[0:0]
    return review[review["stage"].astype(str).str.startswith("Ifc")
                  & review["what"].astype(str).str.contains(CATALOGUE_WORD)]


def render_vocabulary_helper(pack: str, review: pd.DataFrame, key: str) -> None:
    """A collapsed form next to the review items: define the item family the catalogue lacked (pack_tools.
    add_vocabulary_family, into the project's vocabulary.yaml), then rerun those element types with Plan fix. The
    names are the person's; nothing is suggested."""
    import pack_tools

    miss = missing_catalogue_items(review)
    if miss.empty:
        return
    classes = list(dict.fromkeys(miss["stage"].astype(str)))
    n = int(pd.to_numeric(miss.get("members"), errors="coerce").fillna(0).sum())
    pdir = packs_root() / pack
    try:
        discs = sorted({str(x) for x in load_project(pack).catalogue["discipline"] if x}) or ["MEP"]
    except Exception:  # noqa: BLE001 - a free discipline field is enough
        discs = ["MEP"]
    with st.expander(f"Add missing item family to project vocabulary ({n:,} elements of "
                     f"{len(classes)} element types lack a catalogue name)"):
        st.caption("The agents bill only names your vocabulary lists, so these elements wait for you. Give the names "
                   "your E-BOM uses for them; afterwards ask **Plan fix** below to run those element types again "
                   "(e.g. \"rerun pipe fittings with the new vocabulary\").")
        cls = st.selectbox("Element type", classes, format_func=plain_class, key=f"{key}_cls")
        names = st.text_area("Item names, one per line or comma separated", key=f"{key}_names",
                             placeholder="PIPE BEND 15\nPIPE BEND 20")
        a, b, d = st.columns(3)
        unit = a.selectbox("Unit", ["kpl", "m"], key=f"{key}_unit",
                           help="kpl: whole pieces (fittings, valves, terminals, devices); m: metres of straight runs")
        kind = b.text_input("Kind", value=plain_class(cls).lower(), key=f"{key}_kind")
        disc = d.selectbox("Discipline", discs, key=f"{key}_disc")
        pattern = st.text_input("Name pattern (optional)", key=f"{key}_pattern", placeholder="PIPE BEND <d>")
        if st.button("Add to vocabulary", key=f"{key}_add", type="primary"):
            try:
                fid, added = pack_tools.add_vocabulary_family(pdir, re.split(r"[,\n;]+", names), unit, kind, disc,
                                                              ifc_class=cls, pattern=pattern)
            except ValueError as exc:
                st.error(str(exc))
            else:
                st.success(f"Added {added} name(s) to the family {fid} of the project vocabulary. Now use Plan fix "
                           f"below to run {plain_class(cls).lower()} again with them.")


# ------------------------------------------------------------------ run history, fix panel, revision diff

HISTORY_SHOWN = 6  # newest runs shown before "Show all"


def _snippet(text: str, n: int = 90) -> str:
    text = " ".join(str(text or "").split())
    return text if len(text) <= n else text[:n - 1] + "…"


def render_run_history(pack: str, runs: list[dict], *, open_page: str, key_prefix: str,
                       active_tag: str | None = None) -> None:
    """Every run and revision of a pack (tools/projects.run_history, newest first), one bordered box each: ready ones
    open their E-BOM, running ones show progress and can be stopped, stopped ones resume from their checkpoint."""
    import signal

    import projects as pj

    revs = {r["tag"]: r["revision"] for r in runs}
    shown = runs
    if len(runs) > HISTORY_SHOWN and not st.toggle(f"Show all {len(runs)} runs", key=f"{key_prefix}_all"):
        shown = runs[:HISTORY_SHOWN] + [r for r in runs[HISTORY_SHOWN:] if r["tag"] == active_tag]
    for r in shown:
        tag, rd = r["tag"], run_dir(pack, r["tag"])
        k = f"{key_prefix}_{tag}"
        with st.container(border=True):
            head, state, act = st.columns([5, 4, 2], vertical_alignment="center")
            date = run_label(pack, tag).split(" · ")[-1].removeprefix("Run of ")   # the time the list is sorted by
            line = f"**Rev {r['revision']}** · {date}" + ("  ·  *selected*" if tag == active_tag else "")
            if r["parent_tag"]:
                parent = revs.get(r["parent_tag"]) or revision(run_dir(pack, r["parent_tag"]))
                fb = _snippet(r["feedback"])
                line += f"  \n<span class='muted'>from Rev {parent}" + (f': "{fb}"' if fb else "") + "</span>"
            head.markdown(line, unsafe_allow_html=True)
            if r["state"] == "ready":
                state.badge("Ready", icon=":material/check_circle:", color="green")
                size = [f"{r['lines']:,} lines" if r["lines"] is not None else "",
                        f"{r['metres_billed']:,.0f} m" if r["metres_billed"] is not None else "",
                        f"{r['pieces']:,.0f} pcs" if r["pieces"] is not None else ""]
                if r.get("duration_s") is not None:
                    state.markdown(f"**Completed in {duration(r['duration_s'])}**")
                if any(size):
                    state.caption(" · ".join(x for x in size if x))
                if act.button("Open E-BOM", key=f"{k}_open", type="primary"):
                    st.session_state["results_run"] = (pack, tag)
                    st.switch_page(open_page)
            elif r["state"] == "running":
                show_progress(pj.progress(rd), state)
                launch = _run_json(rd / "app_launch.json") or {}
                if launch.get("pid") and act.button("Stop", key=f"{k}_stop"):
                    try:
                        os.killpg(int(launch["pid"]), signal.SIGTERM)
                        act.warning("Stop signal sent.")
                    except OSError as exc:
                        act.error(str(exc))
                act.caption("You can close this page; the work goes on.")
            else:
                state.badge("Stopped midway", icon=":material/pause_circle:", color="orange")
                where = ("Location not finished" if not r["location_done"] else
                         f"{r['done']} of {r['total'] or '?'} element types saved")
                state.caption(where + (f" · {r['note']}" if r["note"] else ""))
                if act.button("Resume from checkpoint", key=f"{k}_resume", type="primary"):
                    try:
                        start_resume(pack, tag)
                    except (ValueError, OSError) as exc:
                        act.error(str(exc))
                    else:
                        st.session_state["active_run"] = (pack, tag)
                        st.rerun()


FIX_HINT = ('e.g. "Copper pipes should round up to 5 m sticks instead of 3 m, and DN15 radiator elbows used the wrong '
            'catalogue name."')
SCOPE_NAMES = {"join_only": "Rebuild the E-BOM only (no agent runs)", "classes": "Re-run some element types",
               "location": "Re-run floor & block placement", "full": "Full new takeoff"}


def _marked_text(marked: list[dict]) -> str:
    """Marked rows as feedback lines, when the person wrote no text of their own."""
    return "\n".join(f"- {m['designation']} ({m['block']}): " + "; ".join(
        x for x in (f"marked {m['check']}" if m["check"] else "", m["comment"]) if x) for m in marked)


def render_fix_panel(pack: str, tag: str, rd: Path, *, company: str | None = None,
                     follow_page: str | None = None) -> None:
    """Fix or improve the E-BOM in plain words, in two steps: Plan fix (one model call, runtime_setup.plan_rerun) shows
    what would run as a diagram; Apply fix starts the next revision (start_revision). The run itself remains."""
    import projects as pj
    from ifc_lca.mep import runtime_setup as rs

    key = f"fix_plan_{pack}_{tag}"
    with st.container(border=True):
        st.subheader("Fix or improve this E-BOM (natural language)")
        st.caption("Say what is wrong in your own words. You see the plan before anything runs; the fix makes a new "
                   "revision and this one remains as it is.")
        marked = pj.marked_feedback(rd)
        include = False
        if marked:
            st.info(f"{len(marked)} E-BOM item(s) marked wrong or commented — automatically included as context")
            include = st.checkbox("Include my marked rows & comments", value=True, key=f"fix_inc_{pack}_{tag}")
        text = st.text_area("Describe what needs fixing or changing", key=f"fix_text_{pack}_{tag}", height=110,
                            placeholder=FIX_HINT)
        row = run_row()
        has_key, used_up = connection_ready(row), run_budget()["used_up"]
        if not has_key:
            st.caption("The model connection is not set up on this computer, so a fix cannot be planned here.")
        elif used_up:
            st.caption("The test budget is used up, so a fix cannot be planned now.")
        if st.button("Plan fix", key=f"fix_go_{pack}_{tag}", disabled=not has_key or used_up):
            use = marked if include else []
            feedback = text.strip() or _marked_text(use)
            if not feedback:
                st.error("Describe what needs fixing first" + (", or include your marked rows." if marked else "."))
            else:
                try:
                    with st.spinner("Planning the fix (one model call, about half a minute)..."):
                        proj = load_project_for_run(pack, rd)
                        plan = _with_provider_env(lambda: rs.plan_rerun(proj, rd, feedback, use))
                except Exception as exc:  # noqa: BLE001 - shown to the person; nothing has started
                    st.error(str(exc) if isinstance(exc, ValueError) else f"Could not plan fix: {exc}")
                else:
                    st.session_state[key] = {"plan": plan, "feedback": feedback}
                    for s in ("scope", "classes", "reconcile", "save", "rule"):  # widgets of an earlier plan
                        st.session_state.pop(f"fix_{s}_{pack}_{tag}", None)
                    st.rerun()
        if key in st.session_state:
            _fix_preview(pack, tag, rd, st.session_state[key], company=company, follow_page=follow_page)


def _fix_preview(pack: str, tag: str, rd: Path, draft: dict, *, company: str | None, follow_page: str | None) -> None:
    """Step 2 of the fix panel: the plan in words and as a diagram, optional changes, Apply or Cancel."""
    from ifc_lca.mep import runtime_setup as rs

    plan, cur = draft["plan"], revision(rd)
    try:
        known = rs.known_classes(load_project_for_run(pack, rd), rd)
    except Exception:  # noqa: BLE001 - the run's class folders are enough
        known = sorted(p.name for p in (rd / "classes").glob("*") if p.is_dir())
    known = list(dict.fromkeys(known + list(plan.get("classes") or [])))
    k = lambda s: f"fix_{s}_{pack}_{tag}"  # noqa: E731
    st.divider()
    st.markdown(f"#### Proposed update plan (Rev {cur} → Rev {cur + 1})")
    if plan.get("explanation"):
        st.markdown(plan["explanation"])
    box = st.container()                     # filled below, once the optional changes are read
    save = st.checkbox("Also save this rule into the project rules for future runs",
                       value=bool(plan.get("suggested_rule")), key=k("save"))
    rule = st.text_input("Rule to save", value=plan.get("suggested_rule") or "", key=k("rule")) if save else None
    if save and plan.get("replaces_rule"):
        st.caption(f'It takes the place of the current rule: "{plan["replaces_rule"]}"')
    with st.expander("Adjust scope or element types (optional)"):
        scope = st.selectbox("What runs again", rs.SCOPES, index=rs.SCOPES.index(plan["scope"]), key=k("scope"),
                             format_func=SCOPE_NAMES.get)
        classes, reconcile = [], False
        if scope == "classes":
            classes = st.multiselect("Element types", known, default=[x for x in plan.get("classes") or []
                                                                     if x in known],
                                     key=k("classes"), format_func=rs.plain_class)
            reconcile = st.checkbox("Automatic cross-check between element types (reconcile)",
                                    value=bool(plan.get("reconcile")) or plan["scope"] != "classes", key=k("reconcile"))
    runs = set(classes) | ({"location"} if scope in ("location", "full") else set()) | (set(known)
                                                                                      if scope == "full" else set())
    eff = {**plan, "scope": scope, "classes": classes, "reconcile": reconcile,
           "recompile_rules": bool(plan.get("recompile_rules") or save),
           "per_agent_notes": {a: n for a, n in (plan.get("per_agent_notes") or {}).items() if a in runs}}
    total = len(known) or len(classes)
    with box:
        st.code(rs.format_plan_ascii(eff, total, cur), language=None)
        if scope == "join_only":
            what = "No agent runs: Python rebuilds the lines from the saved results."
        elif scope == "classes":
            what = "Element types that run again: " + (", ".join(rs.plain_class(x) for x in classes) or "none chosen")
        elif scope == "location":
            what = "The floor & block placement agent runs again; every element type's lines move onto its blocks."
        else:
            what = f"A fresh takeoff: placement and all {total} element types."
        items = [what]
        items += [f"Instructions for *{'Floor & block placement' if a == 'location' else rs.plain_class(a)}*: {n}"
                  for a, n in eff["per_agent_notes"].items()]
        items.append("The project rules are compiled again." if eff["recompile_rules"] else
                     f"The rules stay as compiled for Rev {cur}.")
        if scope == "classes":
            items.append("Automatic cross-check (reconcile): " + ("yes" if reconcile else "no"))
        if scope in ("classes", "location"):
            est = rerun_estimate(rd, sorted(runs))
            if est["cost"]:
                items.append(f"Estimate from the same agents in Rev {cur}: about \\${est['cost']:.2f}, "
                             f"{max(1, round(est['minutes']))} min")
        st.markdown("\n".join(f"- {x}" for x in items))
        for w in plan.get("warnings") or []:
            st.warning(w)
    if scope == "classes" and not classes:
        st.warning("Choose at least one element type, or another scope.")
    a, b, _ = st.columns([3, 1, 4])
    if a.button(f"Apply fix (start Rev {cur + 1})", type="primary", key=k("apply"),
                disabled=scope == "classes" and not classes):
        try:
            new_tag, _pid = start_revision(pack, tag, eff, draft["feedback"], save_rule=save, rule_text=rule,
                                           company=company)
        except Exception as exc:  # noqa: BLE001 - shown to the person
            st.error(f"Could not start the fix: {exc}")
            return
        st.session_state.pop(f"fix_plan_{pack}_{tag}", None)
        st.session_state["active_run"] = (pack, new_tag)
        st.session_state["pack"] = pack
        msg = f"Started Rev {cur + 1} ({run_label(pack, new_tag)}). Follow it under the run history."
        if follow_page:                      # each page shows its own flash slot (9_Projects / 1_New_run)
            st.session_state["_flash_projects" if "9_Projects" in follow_page else "_flash"] = msg
            st.switch_page(follow_page)
        st.success(msg)
    if b.button("Cancel", key=k("cancel")):
        st.session_state.pop(f"fix_plan_{pack}_{tag}", None)
        st.rerun()


def render_revision_diff(pack: str, rd: Path) -> None:
    """For a revision: the E-BOM lines whose billed quantity changed against the run it was made from."""
    parent = _run_info(rd).get("parent_tag")
    if not parent:
        return
    prd = runs_root() / pack / parent
    if not ((prd / "join" / "building_lines.csv").exists() and (rd / "join" / "building_lines.csv").exists()):
        return
    diff = line_changes(prd, rd)
    with st.expander(f"What changed vs Rev {revision(prd)}", expanded=not diff.empty):
        if diff.empty:
            st.caption("*No billed quantities changed vs the previous revision.*")
            return
        m = diff["unit"] == "m"
        a, b, d = st.columns(3)
        a.metric("Lines changed", f"{len(diff):,}")
        b.metric("Net m", f"{diff.loc[m, 'change'].sum():+,.1f}")
        d.metric("Net pcs", f"{diff.loc[~m, 'change'].sum():+,.0f}")
        st.dataframe(diff[["block", "designation", "unit", "billed_before", "billed_after", "change"]],
                     hide_index=True, width="stretch",
                     column_config={c: st.column_config.NumberColumn(format="%.2f")
                                    for c in ("billed_before", "billed_after", "change")})
