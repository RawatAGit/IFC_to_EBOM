"""E-BOM (tester interface): the lists per floor tab and block, the review items, downloads, a check and a comment
on every line and item."""

from __future__ import annotations

import io

import pandas as pd
import streamlit as st

import common as c
import logins
import projects as pj

c.page("E-BOM")
company = c.login_gate()
st.session_state["company_data"] = True          # this company's own files, and only the runs granted to it
user = st.session_state.get("user", company)

ready = [pt for pt in logins.granted(company) if pj.status(c.run_dir(*pt))["ready"]]
if not ready:
    st.info("No E-BOM is ready yet. Start a project on the Projects page; it appears here when it is ready.")
    st.stop()
ready.sort(key=lambda pt: -c.run_dir(*pt).stat().st_mtime)


def label(pt) -> str:
    return f"{pj.title(pt[0]) or c.pack_label(pt[0])}: {c.run_label(*pt)}"


pre = st.session_state.get("results_run")
pack, tag = st.selectbox("Project", ready, format_func=label, index=ready.index(pre) if pre in ready else 0)
st.session_state["results_run"] = (pack, tag)
rd = c.run_dir(pack, tag)
lines, review, comments = c.ebom_lines(rd), c.review_items(rd), pj.read_comments(rd)
CHECKS = ["right", "wrong"]

m = st.columns(4)
m[0].metric("E-BOM lines", f"{len(lines):,}")
m[1].metric("Metres", f"{pd.to_numeric(lines.loc[lines['unit'] == 'm', 'billed']).sum():,.0f}" if len(lines) else "0")
m[2].metric("Pieces", f"{pd.to_numeric(lines.loc[lines['unit'] != 'm', 'billed']).sum():,.0f}" if len(lines) else "0")
m[3].metric("For you to decide", f"{len(review):,}")
st.markdown("Mark a line **right** or **wrong** and add a comment where you can, then press Save. Your marks do not "
            "change the E-BOM; they tell us what to fix. To have it fixed, describe the fix in the box below the "
            "tables.")
if took := c.completed_in(rd):
    st.markdown(f"**{took}**")
if cap := c.revision_caption(pack, rd):
    st.caption(cap)
c.render_revision_diff(pack, rd)
c.interpretation(rd)

t_ebom, t_review, t_dl = st.tabs(["E-BOM", "For you to decide", "Download"])


def source(flags: str, basis: str) -> str:
    if c.FLAG_RULE in flags:
        return "your rule: " + basis if basis else "your rule"
    return "model, rounded up" if c.FLAG_ROUND in flags else "model"


# ------------------------------------------------------------------ E-BOM
with t_ebom:
    if lines.empty:
        st.write("No lines.")
    else:
        a, b, d = st.columns([1, 2, 3])
        disc = a.radio("Discipline", sorted(lines["discipline"].unique()), horizontal=True)
        sub = lines[lines["discipline"] == disc]
        tabs = list(dict.fromkeys(sub["tab"]))
        try:
            order = [t for t in c.load_project_for_run(pack, rd).template.get(disc, {}) if t in tabs]
            tabs = order + [t for t in tabs if t not in order]
        except Exception:  # noqa: BLE001 - the order is a nicety
            pass
        tab = b.selectbox("Tab", tabs)
        sub = sub[sub["tab"] == tab]
        blocks = list(dict.fromkeys(sub["block_title"]))
        pick = d.multiselect("Blocks", blocks, placeholder="all blocks")
        if pick:
            sub = sub[sub["block_title"].isin(pick)]
        keys = [pj.line_key(*k) for k in zip(sub["block"], sub["designation"], sub["unit"])]
        view = pd.DataFrame({
            "Block": sub["block_title"].values, "Designation": sub["designation"].values,
            "Quantity": pd.to_numeric(sub["billed"]).round(2).values, "Unit": sub["unit"].values,
            "From": [source(f, r) for f, r in zip(sub["flags"], sub["rule_basis"])],
            "Elements": sub["elements"].values,
            "Check": [comments.get(k, {}).get("check") or None for k in keys],
            "Comment": [comments.get(k, {}).get("comment", "") for k in keys]}, index=keys)
        st.caption(f"{len(view)} lines on {tab}. *From* says whether a line was counted from the model or from one "
                   "of your rules; *rounded up* means metres rounded up to whole lengths.")
        ed = st.data_editor(view, hide_index=True, width="stretch", height=560, key=f"ed_{pack}_{tag}_{disc}_{tab}",
                            disabled=["Block", "Designation", "Quantity", "Unit", "From", "Elements"],
                            placeholder="",
                            column_config={"Check": st.column_config.SelectboxColumn(options=CHECKS),
                                           "Comment": st.column_config.TextColumn(width="large"),
                                           "From": st.column_config.TextColumn(width="medium")})
        if st.button("Save", type="primary", key="save_lines"):
            n = pj.save_comments(rd, {k: {"check": r["Check"], "comment": r["Comment"]} for k, r in ed.iterrows()}, user)
            st.success(f"Saved {n} change{'s' * (n != 1)}.")

# ------------------------------------------------------------------ review
with t_review:
    c.render_vocabulary_helper(pack, review, key=f"vocab_{pack}_{tag}")
    if review.empty:
        st.write("Nothing left to decide.")
    else:
        st.caption("What the agents could not settle from the model and your rules. Tell us what you would do.")
        keys = [pj.review_key(i, str(w)) for i, w in enumerate(review["what"])]
        view = pd.DataFrame({
            "Part": [c.plain_class(s) if str(s).startswith("Ifc") else "Location" for s in review["stage"]],
            "Elements": review["members"].values, "What": review["what"].values,
            "Your answer": [comments.get(k, {}).get("comment", "") for k in keys]}, index=keys)
        ed = st.data_editor(view, hide_index=True, width="stretch", height=560, key=f"rv_{pack}_{tag}",
                            disabled=["Part", "Elements", "What"],
                            column_config={"What": st.column_config.TextColumn(width="large"),
                                           "Your answer": st.column_config.TextColumn(width="large")})
        if st.button("Save", type="primary", key="save_review"):
            n = pj.save_comments(rd, {k: {"comment": r["Your answer"]} for k, r in ed.iterrows()}, user)
            st.success(f"Saved {n} change{'s' * (n != 1)}.")

# ------------------------------------------------------------------ downloads
with t_dl:
    name = pj.slug(pj.title(pack) or c.pack_label(pack))
    for p in sorted((rd / "join").glob("*.xlsx")):
        st.download_button(f"E-BOM workbook: {p.stem.replace('_', ' ')}", p.read_bytes(), file_name=f"{name}_{p.name}",
                           mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", key=f"dl_{p.name}")
    if len(lines):
        out = lines[["discipline", "tab", "block_title", "designation", "billed", "unit", "elements"]].rename(
            columns={"block_title": "block", "billed": "quantity"})
        out["from"] = [source(f, r) for f, r in zip(lines["flags"], lines["rule_basis"])]
        keys = [pj.line_key(*k) for k in zip(lines["block"], lines["designation"], lines["unit"])]
        out["check"] = [comments.get(k, {}).get("check", "") for k in keys]
        out["comment"] = [comments.get(k, {}).get("comment", "") for k in keys]
        buf = io.BytesIO()
        with pd.ExcelWriter(buf, engine="openpyxl") as xw:
            out.to_excel(xw, sheet_name="E-BOM lines", index=False)
            if len(review):
                rk = [pj.review_key(i, str(w)) for i, w in enumerate(review["what"])]
                pd.DataFrame({"elements": review["members"], "what": review["what"],
                              "your answer": [comments.get(k, {}).get("comment", "") for k in rk]}).to_excel(
                    xw, sheet_name="For you to decide", index=False)
        st.download_button("All lines and items with your marks (one table)", buf.getvalue(),
                           file_name=f"{name}_lines_and_marks.xlsx", key="dl_lines")

# ------------------------------------------------------------------ fix in plain words (a new revision)
c.render_fix_panel(pack, tag, rd, company=company, follow_page="pages/9_Projects.py")
