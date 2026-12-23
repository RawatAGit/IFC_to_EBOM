"""Workspace: the draft E-BOM on the left, a chat with the data on the right (ifc_lca/mep/session.py). Full version only."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import common as c
import pack_tools
from app_run import BUDGET_USD, METER, STOP_MARGIN_USD
from ifc_lca.mep import session as ses
from ifc_lca.mep.project import load
from ifc_lca.mep.workspace import emit, read_events

st.set_page_config(page_title="MEP E-BOM - Workspace", layout="wide")
st.markdown("""<style>
  .block-container {padding-top: 1.6rem; max-width: 100%;}
  div[data-testid="stMetricValue"] {font-size: 1.25rem;}
</style>""", unsafe_allow_html=True)


# ------------------------------------------------------------------ the session process
def running(root: Path) -> bool:
    p = root / "worker.json"
    if not p.exists():
        return False
    pid = json.loads(p.read_text())["pid"]
    try:
        return Path(f"/proc/{pid}/stat").read_text().split()[2] != "Z"
    except OSError:
        return False


def launch(root: Path) -> None:
    """Start the session process; the key goes to that process only. Model use counts on the shared budget."""
    row = c.run_row()
    env = {**c.env_for_run(row, c.run_key(row)), "USAGE_METER": str(METER), "USAGE_TOTAL_CAP_USD": str(BUDGET_USD - STOP_MARGIN_USD)}
    log = (root / "worker.log").open("a")
    proc = subprocess.Popen([sys.executable, "-m", "ifc_lca.mep.session", str(root)], cwd=c.ROOT, env=env, stdout=log,
                            stderr=subprocess.STDOUT, start_new_session=True)
    (root / "worker.json").write_text(json.dumps({"pid": proc.pid}))


def send(root: Path, text: str, shown: str | None = None) -> None:
    emit(root, type="user", text=shown if shown is not None else text)
    with (root / "inbox.jsonl").open("a", encoding="utf-8") as fh:
        fh.write(json.dumps({"text": text}, ensure_ascii=False) + "\n")
    if not running(root):
        launch(root)


def save_files(root: Path, files) -> list[str]:
    names = []
    for up in files:
        name = Path(up.name).name
        with (root / "uploads" / name).open("wb") as f:
            shutil.copyfileobj(up, f, length=16 * 1024 * 1024)
        names.append(name)
    return names


def busy(events: list[dict]) -> bool:
    last = [e["type"] for e in events if e["type"] in ("user", "turn_start", "turn_end")]
    return bool(last) and last[-1] != "turn_end"


# ------------------------------------------------------------------ top bar
packs = c.packs()
finished = lambda p: [t for t in c.runs_of(p) if (c.run_dir(p, t) / "join" / "summary.json").exists()]  # noqa: E731
sid = st.query_params.get("s")
root = next((d for d in ses.SESSIONS.glob(f"*/{sid}") if (d / "meta.json").exists()), None) if sid else None

if root is None:
    st.title("Workspace")
    st.markdown("Pick a project and talk to it: ask why something was counted, drop in any file, or state a rule. You work on "
                "a private draft, so nothing changes in the project until you keep it.")
    left, right = st.columns(2)
    with left, st.container(border=True):
        st.subheader("Open a project")
        if not packs:
            st.caption("No projects yet.")
        else:
            pack = st.selectbox("Project", packs, format_func=c.pack_label)
            runs = finished(pack)
            demo = c.demo_config(pack).get("try_run")
            tag = st.selectbox("Result to start from", runs + ["(none yet)"], index=runs.index(demo) if demo in runs else 0,
                               format_func=lambda t: t if t == "(none yet)" else c.run_label(pack, t))
            if st.button("Open", type="primary"):
                root = ses.open_session(pack, None if tag == "(none yet)" else tag)
                launch(root)
                st.query_params["s"] = root.name
                st.rerun()
    with right, st.container(border=True):
        st.subheader("Start a new project")
        name = st.text_input("Name (lower case, digits, _)", placeholder="my_building")
        ifc = st.file_uploader("The MEP model (IFC)", type=["ifc"])
        if st.button("Create", disabled=not (name.strip() and ifc)):
            try:
                pack_tools.new_pack(name.strip(), None)
                d = c.DATA / name.strip() / "model"
                d.mkdir(parents=True, exist_ok=True)
                with (d / Path(ifc.name).name).open("wb") as f:
                    shutil.copyfileobj(ifc, f, length=16 * 1024 * 1024)
                root = ses.open_session(name.strip(), None)
                launch(root)
                st.query_params["s"] = root.name
                st.rerun()
            except Exception as exc:  # noqa: BLE001 - shown to the person
                st.error(f"{type(exc).__name__}: {exc}")
    st.stop()

meta = json.loads((root / "meta.json").read_text())
pack, tag = meta["pack"], meta.get("tag")
rd = root / "run"
project = load(pack, root / "pack")
events = read_events(root)
money = c.run_budget()

bar = st.columns([3, 2, 2, 1.2, 1.2])
bar[0].markdown(f"### {c.pack_label(pack)}")
bar[1].caption(f"Draft from **{c.run_label(pack, tag)}**" if tag else "No result yet")
bar[2].caption(f"Model use: \\${money['spent']:.2f}"     # no budget shown when there is none (BUDGET_USD inf)
               + (f" of \\${money['budget']:.0f} budget" if money["budget"] < float("inf") else ""))
book = next(iter(sorted((rd / "join").glob("*.xlsx"))), None) if (rd / "join").exists() else None
if book:
    bar[3].download_button("Export .xlsx", book.read_bytes(), file_name=book.name)
if bar[4].button("Close"):
    del st.query_params["s"]
    st.rerun()

pane, chat_col = st.columns([3, 2], gap="medium")


# ------------------------------------------------------------------ left: E-BOM
def write_selection(sel: dict) -> None:
    (root / "ui").mkdir(exist_ok=True)
    (root / "ui" / "selection.json").write_text(json.dumps(sel, ensure_ascii=False))


def selection() -> dict:
    p = root / "ui" / "selection.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def ebom_tab() -> None:
    lines = c.ebom_lines(rd)
    if lines.empty:
        st.info("No E-BOM yet. Tell the assistant about the project, and it will offer to start the agents.")
        return
    summary = json.loads((rd / "join" / "summary.json").read_text())
    m = st.columns(4)
    m[0].metric("Lines", f"{summary['lines']:,}")
    m[1].metric("Metres", f"{summary['metres_billed']:,.0f}")
    m[2].metric("Pieces", f"{summary['pieces']:,.0f}")
    m[3].metric("To review", summary["review_items"])
    a, b = st.columns(2)
    disc = a.selectbox("Discipline", sorted(lines["discipline"].unique()))
    sub = lines[lines["discipline"] == disc]
    tabs = [t for t in project.template.get(disc, {}) if t in set(sub["tab"])] or sorted(sub["tab"].unique())
    tab = b.selectbox("Tab", ["all tabs"] + tabs, index=1 if tabs else 0)
    if tab != "all tabs":
        sub = sub[sub["tab"] == tab]
    cols = ["block_title", "designation", "unit", "billed", "elements", "flags"]
    pick = st.dataframe(sub[cols].rename(columns={"block_title": "block"}), hide_index=True, width="stretch", height=430,
                        on_select="rerun", selection_mode="single-row", key=f"lines_{disc}_{tab}")
    rows = pick.selection.rows if pick else []
    if rows:
        r = sub.iloc[rows[0]]
        eb = c.read_csv(rd / "join" / "element_blocks.csv")
        toks = eb[(eb["final_block"] == r["block"]) & (eb["designation"] == r["designation"])]["token"].astype(str).tolist()
        sel = {"block": r["block"], "designation": r["designation"], "unit": r["unit"], "billed": float(r["billed"]), "tokens": toks}
        if sel != selection():
            write_selection(sel)
        st.caption(f"Selected: {r['designation']}, {len(toks)} elements. Ask about it in the chat, or see it on the map.")


# ------------------------------------------------------------------ left: map
def stick(v: np.ndarray) -> np.ndarray:
    """One element drawn as a line: its two far ends along its longest direction (x0 y0 z0 x1 y1 z1)."""
    c = v.mean(axis=0)
    axis = np.linalg.eigh(np.cov((v - c).T))[1][:, 2]
    along = (v - c) @ axis
    return np.r_[c + axis * along.min(), c + axis * along.max()]


@st.cache_data(show_spinner=False, max_entries=3)
def sticks(model: str, stamp: float) -> pd.DataFrame:
    from ifc_lca.mep.facts import mesh_path

    z = np.load(mesh_path(model))
    verts, v_at = z["verts"], z["v_at"]
    rows = [stick(verts[v_at[i]:v_at[i + 1]]) for i in range(len(v_at) - 1)]
    return pd.DataFrame(rows, index=z["tokens"].tolist(), columns=["x0", "y0", "z0", "x1", "y1", "z1"])


def segments(t: pd.DataFrame, a: str, b: str) -> tuple[np.ndarray, np.ndarray]:
    nan = np.full(len(t), np.nan)
    return (np.c_[t[a + "0"], t[a + "1"], nan].ravel(), np.c_[t[b + "0"], t[b + "1"], nan].ravel())


def map_tab() -> None:
    from ifc_lca.mep.facts import mesh_path

    src = mesh_path(project.model)
    if not src.exists():
        st.info("No element shapes for this model yet.")
        return
    t = sticks(project.model, src.stat().st_mtime)
    marked, label = list(selection().get("tokens") or []), selection().get("designation", "")
    h = root / "ui" / "highlight.json"
    source = "selected row"
    if h.exists() and (not marked or h.stat().st_mtime > (root / "ui" / "selection.json").stat().st_mtime):
        d = json.loads(h.read_text(encoding="utf-8"))
        marked, label, source = d["tokens"], d.get("label", ""), "from the assistant"
    view = st.radio("View", ["From above", "From the side", "3D"], horizontal=True, label_visibility="collapsed")
    mark = t.reindex([x for x in marked if x in t.index])
    if len(marked):
        st.caption(f"{len(mark):,} of {len(marked):,} elements marked ({source}): {label}")
    fig = go.Figure()
    if view == "3D":
        for part, colour, width in ((t, "#c3c8cf", 1), (mark, "#d6312b", 5)):
            xs, ys = segments(part, "x", "y")
            zs = segments(part, "z", "z")[0]
            fig.add_scatter3d(x=xs, y=ys, z=zs, mode="lines", line={"color": colour, "width": width}, hoverinfo="skip")
        fig.update_layout(scene={"aspectmode": "data", "xaxis": {"visible": False}, "yaxis": {"visible": False},
                                 "zaxis": {"visible": False}})
    else:
        a, b = ("x", "y") if view == "From above" else ("x", "z")
        for part, colour, width in ((t, "#c3c8cf", 1), (mark, "#d6312b", 3)):
            xs, ys = segments(part, a, b)
            fig.add_scattergl(x=xs, y=ys, mode="lines", line={"color": colour, "width": width}, hoverinfo="skip")
        fig.add_scattergl(x=(t[a + "0"] + t[a + "1"]) / 2, y=(t[b + "0"] + t[b + "1"]) / 2, mode="markers",
                          marker={"size": 7, "opacity": 0}, customdata=t.index, hoverinfo="skip")
        fig.update_yaxes(scaleanchor="x", visible=False)
        fig.update_xaxes(visible=False)
    fig.update_layout(height=560, margin={"l": 0, "r": 0, "t": 0, "b": 0}, showlegend=False, dragmode="pan",
                      plot_bgcolor="white", paper_bgcolor="white")
    if view == "3D":
        st.plotly_chart(fig, config={"scrollZoom": True, "displaylogo": False})
        return
    got = st.plotly_chart(fig, config={"scrollZoom": True, "displaylogo": False}, on_select="rerun", selection_mode="points",
                          key=f"map_{view}")
    pts = got.selection.points if got else []
    toks = [str(p["customdata"]) for p in pts if p.get("customdata")]
    if toks and toks != selection().get("tokens"):
        write_selection({"tokens": toks, "designation": f"{len(toks)} elements picked on the map"})
        st.rerun()


# ------------------------------------------------------------------ left: rules
def rules_tab() -> None:
    changed = ses.changed_files(root)
    if changed:
        st.warning("You have changes in this draft that are not in the project yet: " + ", ".join(changed))
        if st.button("Keep these changes in the project"):
            st.success("Saved in the project: " + ", ".join(ses.keep_changes(root)))
    real = {t for _, t in c.load_project(pack).statements()}
    rows = pd.DataFrame([{"rule": t, "new": "new" if t not in real else ""} for _, t in project.statements()],
                        columns=["rule", "new"])
    st.dataframe(rows.sort_values("new", ascending=False), hide_index=True, width="stretch", height=500)


def review_tab() -> None:
    t = c.review_items(rd)
    if t.empty:
        st.caption("Nothing to review.")
    else:
        st.dataframe(t, hide_index=True, width="stretch", height=540)


with pane:
    t1, t2, t3, t4 = st.tabs(["E-BOM", "Map", "Rules", "To review"])
    with t1:
        ebom_tab()
    with t2:
        map_tab()
    with t3:
        rules_tab()
    with t4:
        review_tab()


# ------------------------------------------------------------------ right: the chat
def start_spawned(e: dict) -> None:
    """A person's click: the rules go into the project, then the agents start."""
    new = f"{tag or 'run'}_ws{root.name[:6]}"
    while c.run_dir(pack, new).exists():
        new += "x"
    kept = ses.keep_changes(root)
    if e["stage"] == "classes":
        shutil.copytree(rd, c.run_dir(pack, new))
        args = ["--stage", "classes", "--classes", *e["classes"]]
    else:
        args = []
    c.start_run(pack, new, args)
    (root / "spawned.json").write_text(json.dumps({"tag": new}))
    emit(root, type="run_started", tag=new, kept=kept)


def estimate(e: dict) -> float:
    est = c.cost_estimate(c.run_row(), c.n_classes(project.model) or 16, False)
    return est["per_agent"] * len(e["classes"]) if e["stage"] == "classes" else est["mid"]


def draw(e: dict, last_question: bool, answered: set[int], i: int) -> None:
    kind = e["type"]
    if kind == "user":
        with st.chat_message("user"):
            st.markdown(e["text"])
    elif kind == "assistant":
        with st.chat_message("assistant"):
            st.markdown(e["text"])
    elif kind == "step":
        with st.expander(f"{'Problem: ' if e.get('error') else 'Done: '}{e['label']} · {e['seconds']} s"):
            st.code(e["code"], language="python")
            st.code(e["output"], language=None)
    elif kind == "table":
        f = root / "ui" / e["file"]
        with st.chat_message("assistant"):
            if e.get("title"):
                st.markdown(f"**{e['title']}**")
            st.dataframe(pd.read_csv(f, keep_default_na=False) if f.stat().st_size > 1 else pd.DataFrame(),
                         hide_index=True, width="stretch", height=min(320, 42 + 35 * max(1, e["rows"])))
    elif kind == "highlight":
        st.caption(f"Marked {e['n']:,} elements on the map: {e['label']}")
    elif kind == "rejoined":
        st.success(f"E-BOM updated: {e['lines']:,} lines, {e['metres_billed']:,.0f} m, {e['pieces']:,.0f} pieces.")
    elif kind == "hand_quantities":
        st.warning(f"{e['n']:,} element quantities now differ from what was measured, on your word: {e['text']}")
    elif kind == "ask":
        with st.chat_message("assistant"):
            st.markdown(e["question"])
            if last_question and e.get("choices"):
                cols = st.columns(min(len(e["choices"]), 4))
                for j, ch in enumerate(e["choices"]):
                    if cols[j % 4].button(ch, key=f"ch_{i}_{j}"):
                        send(root, ch)
                        st.rerun(scope="fragment")
    elif kind == "spawn_request" and i not in answered:
        with st.container(border=True):
            what = (f"Rerun {len(e['classes'])} agent(s): {', '.join(e['classes'])}" if e["stage"] == "classes"
                    else "Run all the agents on this project")
            st.markdown(f"**{what}**. About \\${estimate(e):.2f}.")
            if e.get("note"):
                st.caption(e["note"])
            if ses.changed_files(root):
                st.caption("Your rule changes in this draft go into the project first.")
            a, b = st.columns(2)
            if a.button("Start", key=f"go_{i}", type="primary", disabled=money["used_up"]):
                start_spawned(e)
                emit(root, type="spawn_answer", to=i)
                st.rerun(scope="fragment")
            if b.button("Not now", key=f"no_{i}"):
                emit(root, type="spawn_answer", to=i)
                send(root, "Not now.")
                st.rerun(scope="fragment")
    elif kind == "run_started":
        st.info(f"Agents started. You can keep working; the draft refreshes when they finish.")
    elif kind == "run_done":
        st.success("The agents have finished: the draft is updated.")
    elif kind == "note":
        st.caption(e["text"])
    elif kind == "error":
        st.error(e["text"])


@st.fragment(run_every="1500ms")
def chat() -> None:
    evs = read_events(root)
    n = sum(e["type"] in ("ready", "rejoined", "run_done") for e in evs)
    if st.session_state.setdefault(f"seen_{root.name}", n) != n:
        st.session_state[f"seen_{root.name}"] = n
        st.rerun(scope="app")
    answered = {e["to"] for e in evs if e["type"] == "spawn_answer"}
    asks = [i for i, e in enumerate(evs) if e["type"] == "ask"]
    users = [i for i, e in enumerate(evs) if e["type"] == "user"]
    with st.container(height=620, border=False, autoscroll=True):
        for i, e in enumerate(evs):
            draw(e, bool(asks) and i == asks[-1] and not (users and users[-1] > i), answered, i)
        if busy(evs):
            st.caption("Working...")


with chat_col:
    chat()
    said = st.chat_input("Ask anything, state a rule, or drop a file", accept_file="multiple")
    if said:
        names = save_files(root, said.files)
        text = said.text or ""
        note = f"\n\n[The person uploaded to `uploads`: {', '.join(names)}]" if names else ""
        sel = selection()
        hint = (f"\n\n[Selected on the page: {sel.get('designation')} in {sel.get('block')}, billed {sel.get('billed')} "
                f"{sel.get('unit')}; `ui.selection` has its elements.]") if sel.get("designation") else ""
        shown = text + ("\n\n" + " · ".join(f"📎 {n}" for n in names) if names else "")
        send(root, (text or "See the file.") + note + hint, shown or "See the file.")
        st.rerun()
