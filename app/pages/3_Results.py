"""Results: E-BOM per tab and block with rule-based lines flagged, review items, downloads, score, agent reports."""

from __future__ import annotations

import io
import json
import os
import subprocess
import sys

import pandas as pd
import streamlit as st

import common as c

c.page("See the result")
c.bootstrap()
st.markdown("This is the draft E-BOM the agents wrote. Lines marked as rule-based were not in the model: they were "
            "counted from a rule a person stated. **Review items** are what the agents could not settle, so a person "
            "decides.")

examples = c.example_tags()
if c.full_app():
    choices = [(p, t) for p in c.packs() for t in c.runs_of(p) if (c.run_dir(p, t) / "join").exists()
               or (c.run_dir(p, t) / "location").exists()]
else:
    import logins

    company = c.login_gate()
    choices = logins.granted(company)
    if not choices:
        st.info("No result is shared with your company yet. Your own results will appear here once a project of yours has run.")
        st.stop()
    st.session_state["company_data"] = True      # this page only, and only the runs granted above
if not choices:
    st.info("No runs yet. Start one on the New run page.")
    st.stop()


def label(pt):
    p, t = pt
    return f"{c.pack_label(p)}: {c.run_label(p, t)}" + ("  (example)" if pt in examples else "")


best = [(p, c.demo_config(p)["try_run"]) for p in c.packs() if c.demo_config(p).get("try_run")]
pre = st.session_state.get("results_run") or next(iter(best + list(examples)), None)
if c.full_app() or pre not in choices:
    pack, tag = st.selectbox("Run", choices, format_func=label, index=choices.index(pre) if pre in choices else 0)
else:
    pack, tag = pre                                  # testers see the one current run
st.session_state["results_run"] = (pack, tag)
rd = c.run_dir(pack, tag)
summary = json.loads((rd / "join" / "summary.json").read_text()) if (rd / "join" / "summary.json").exists() else None
if summary is None:
    st.warning("This run has no join yet (still running, or it stopped before the join). Agent reports are below.")

lines = c.ebom_lines(rd)
review = c.review_items(rd)
agents = c.agent_metas(rd)
try:  # the pack as this run saw it: its own template and compiled rules, when it made them
    proj = c.load_project_for_run(pack, rd)
    rank = {b: i for i, b in enumerate(proj.blocks)}
except Exception:  # noqa: BLE001 - the template order is a nicety
    proj, rank = None, {}

if summary:
    m = st.columns(6)
    m[0].metric("E-BOM lines", f"{summary.get('lines', len(lines)):,}")
    m[1].metric("Metres billed", f"{summary.get('metres_billed', 0):,.0f}",
                help=f"measured {summary.get('metres_measured', 0):,.0f} m before stick rounding")
    m[2].metric("Pieces", f"{summary.get('pieces', 0):,.0f}")
    m[3].metric("Rule-based lines", int((lines["flags"].str.contains(c.FLAG_RULE)).sum()) if len(lines) else 0)
    m[4].metric("Review items", summary.get("review_items", len(review)))
    m[5].metric("Agent cost", f"${c.run_cost(rd):.2f}",
                help="List-price estimate from the tokens of every agent of the run (earlier waves included).")

if took := c.completed_in(rd):
    st.markdown(f"**{took}**")
if cap := c.revision_caption(pack, rd):
    st.caption(cap)
c.render_revision_diff(pack, rd)
c.interpretation(rd)

page_tabs = st.tabs(["E-BOM", "Review items", "Downloads"] + ((["Score"] if c.can_score() else []) + ["Agents and reports"]
                                                       if c.full_app() else []))
tab_ebom, tab_review, tab_dl = page_tabs[:3]

# ------------------------------------------------------------------ E-BOM
with tab_ebom:
    if lines.empty:
        st.write("No E-BOM lines yet.")
    else:
        f1, f2, f3, f4 = st.columns([1, 2, 2, 2])
        disc = f1.selectbox("Discipline", sorted(lines["discipline"].unique()))
        sub = lines[lines["discipline"] == disc]
        tabs = list(dict.fromkeys(sub["tab"]))
        if proj is not None:  # template order
            order = [t for t in proj.template.get(disc, {}) if t in tabs]
            tabs = order + [t for t in tabs if t not in order]
        tsel = f2.selectbox("Tab", ["all tabs"] + tabs, index=1 if tabs else 0)
        q = f3.text_input("Designation contains")
        only = f4.multiselect("Show only", [c.FLAG_RULE, c.FLAG_ROUND])
        if tsel != "all tabs":
            sub = sub[sub["tab"] == tsel]
        if q:
            sub = sub[sub["designation"].str.contains(q, case=False, regex=False)]
        for fl in only:
            sub = sub[sub["flags"].str.contains(fl, regex=False)]
        st.caption(f"{len(sub)} lines. **{c.FLAG_RULE}**: a line the agents derived from a stated rule of the pack "
                   "(for example connectors per stick length) rather than from modelled elements; its basis is shown. "
                   f"**{c.FLAG_ROUND}**: metres rounded up to whole sticks by the join (project.yaml rounding).")
        cols = ["designation", "unit", "measured", "billed", "elements", "classes", "flags", "rule_basis"]

        def show(t: pd.DataFrame, key: str) -> None:
            st.dataframe(t[cols].style.apply(
                lambda r: ["background-color: #fff4d6" if r["flags"] else "" for _ in r], axis=1),
                hide_index=True, width="stretch", key=key,
                column_config={"measured": st.column_config.NumberColumn(format="%.2f"),
                               "billed": st.column_config.NumberColumn(format="%.2f"),
                               "rule_basis": st.column_config.TextColumn("rule basis", width="large")})

        view = st.radio("View", ["per block", "one table"], horizontal=True, label_visibility="collapsed")
        if view == "one table":
            st.dataframe(sub[["tab", "block_title"] + cols], hide_index=True, width="stretch", height=600)
        else:
            for blk in sorted(sub["block"].unique(), key=lambda b: (rank.get(b, len(rank)), b)):
                g = sub[sub["block"] == blk]
                n_rule = int(g["flags"].str.contains(c.FLAG_RULE).sum())
                with st.expander(f"{blk}  ·  {len(g)} lines" + (f"  ·  {n_rule} rule-based" if n_rule else ""),
                                 expanded=len(sub["block"].unique()) <= 6):
                    show(g, f"b_{blk}")

# ------------------------------------------------------------------ review
with tab_review:
    c.render_vocabulary_helper(pack, review, key=f"vocab_{pack}_{tag}")
    if review.empty:
        st.write("No review items.")
    else:
        st.caption("What the agents could not settle from the model data and the pack, handed to a person. "
                   "`members` = elements concerned; `where` = the agent's reference to its rule or check.")
        a, b = st.columns(2)
        kinds = a.multiselect("Kind", sorted(review["kind"].unique()), default=sorted(review["kind"].unique()))
        stages = b.multiselect("From agent", sorted(review["stage"].unique()))
        r = review[review["kind"].isin(kinds)]
        if stages:
            r = r[r["stage"].isin(stages)]
        r = r.sort_values("members", ascending=False)[["stage", "kind", "members", "what", "where"]]
        ev = st.dataframe(r, hide_index=True, width="stretch", height=480, on_select="rerun",
                          selection_mode="single-row", key="review_table",
                          column_config={"what": st.column_config.TextColumn("what", width="large")})
        sel = ev.selection.rows if ev is not None else []
        if sel:
            it = r.iloc[sel[0]]
            st.markdown(f"**{it['stage']} · {it['kind']} · {it['members']} elements · {it['where']}**\n\n{it['what']}")
        else:
            st.caption("Select a row to read the whole item.")

# ------------------------------------------------------------------ downloads
with tab_dl:
    books = sorted((rd / "join").glob("*.xlsx")) if (rd / "join").exists() else []
    if not books:
        st.write("No workbooks yet.")
    for p in books:
        st.download_button(f"Download {p.name}", p.read_bytes(), file_name=f"{c.public_name(pack, tag)}_{p.name}",
                           mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", key=f"dl_{p.name}")
    if len(lines):
        buf = io.BytesIO()
        with pd.ExcelWriter(buf, engine="openpyxl") as xw:
            lines.drop(columns=["block_title"]).to_excel(xw, sheet_name="E-BOM lines", index=False)
            if len(review):
                review.to_excel(xw, sheet_name="Review items", index=False)
            d = c.derived_lines(rd)
            if len(d):
                d.to_excel(xw, sheet_name="Rule-based lines", index=False)
        st.download_button("Download lines, flags and review items (xlsx)", buf.getvalue(),
                           file_name=f"{c.public_name(pack, tag)}_lines_and_review.xlsx", key="dl_lines")

# ------------------------------------------------------------------ fix in plain words (a new revision)
if summary:
    c.render_fix_panel(pack, tag, rd, company=None if c.full_app() else company,
                       follow_page="pages/1_New_run.py" if c.full_app() else None)  # the full app's menu only

if not c.full_app():
    st.stop()
tab_agents = page_tabs[-1]

# ------------------------------------------------------------------ score
if c.can_score():
    with page_tabs[3]:
        books = c.expert_books(pack)
        if not books:
            st.write("No expert E-BOM for this project (add one as `data/<pack>/expert/ebom.json` = "
                     "{discipline: workbook file name} next to the workbooks to score runs against it).")
        else:
            sd = c.RUNS / pack / "_scores"
            lay = c.read_csv(sd / "layers.csv")
            lay = lay[lay["tag"] == tag] if len(lay) else lay
            if st.button("Score this run against the expert E-BOM" if lay.empty else "Score again"):
                with st.spinner("Scoring (a few seconds)..."):
                    r = subprocess.run([sys.executable, "-m", "ifc_lca.mep.eval.score", pack, tag], cwd=c.ROOT,
                                       capture_output=True, text=True, env={**os.environ, "PYTHONPATH": str(c.ROOT)})
                if r.returncode:
                    st.error(r.stderr[-1500:])
                st.rerun()
            if len(lay):
                st.markdown("**Agreement with the expert's E-BOM** (share of quantity that agrees, 1.0 = identical). "
                            "*block* is the headline: same designation family, same block, same quantity (metre lines "
                            "within 3 m count as equal).")
                show = lay[["discipline", "unit", "quantity", "placement", "naming", "block", "human_total", "ai_total"]]
                st.dataframe(show, hide_index=True, width="stretch")
                st.caption("quantity = whole building per item; placement = of that, the share also on the right block; "
                           "naming = the share also with the exact designation; block = overall per block.")
                cmp_ = c.read_csv(sd / "compare.csv")
                if len(cmp_):
                    with st.expander("All score columns (compare.csv)"):
                        st.dataframe(cmp_[cmp_["tag"] == tag], hide_index=True, width="stretch")
                loss = [x for x in lay.columns if x.startswith("loss_")]
                with st.expander("Where the block-level gap comes from (cause register of the evaluation)"):
                    st.dataframe(lay[["discipline", "unit", "block_loss"] + loss], hide_index=True, width="stretch")

# ------------------------------------------------------------------ agents
with tab_agents:
    if agents:
        st.dataframe(pd.DataFrame(agents), hide_index=True, width="stretch")
    for a in agents:
        d = rd / ("location" if a["agent"] == "location" else f"classes/{a['agent']}")
        rep = d / "REPORT.md"
        if rep.exists():
            with st.expander(f"Report of the {a['agent']} agent"):
                st.markdown(rep.read_text(encoding="utf-8")[:30000])
    plans = sorted((rd / "location" / "final" / "plans").glob("*.png"))
    if plans:
        with st.expander(f"Storey plans of the location step ({len(plans)})"):
            pick = st.select_slider("Storey", [p.stem for p in plans])
            st.image(str(next(p for p in plans if p.stem == pick)), width="stretch")
