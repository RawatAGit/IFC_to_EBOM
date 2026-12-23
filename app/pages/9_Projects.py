"""Projects (tester interface): the company's projects with their status, and a new project from uploaded files."""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path

import streamlit as st

import common as c
import logins
import projects as pj

c.page("Projects")
company = c.login_gate()
st.session_state["company_data"] = True          # this company's own files, and only the runs granted to it
user = st.session_state.get("user", company)


def project_name(pack: str) -> str:
    return pj.title(pack) or c.pack_label(pack)


# ------------------------------------------------------------------ your projects
@st.fragment(run_every=15)
def project_list() -> None:
    """The company's projects, newest first, each with all its granted runs and revisions."""
    tags: dict[str, set[str]] = {}
    for pack, tag in logins.granted(company):
        if c.run_dir(pack, tag).exists():
            tags.setdefault(pack, set()).add(tag)
    if not tags:
        st.info("No projects yet. Start one below.")
        return
    act = st.session_state.get("active_run")
    hist = {p: pj.run_history(p, runs_root=c.runs_root(), allowed_tags=t) for p, t in tags.items()}
    for pack in sorted(hist, key=lambda p: -max((c.run_dir(p, r["tag"]).stat().st_mtime for r in hist[p]),
                                                default=0)):
        st.subheader(project_name(pack))
        c.render_run_history(pack, hist[pack], open_page="pages/10_EBOM.py", key_prefix=f"pj_{pack}",
                             active_tag=act[1] if act and act[0] == pack else None)


st.header("Your projects")
flash = st.empty()        # always one element, so a message does not shift (and collapse) what follows
if msg := st.session_state.pop("_flash_projects", None):
    flash.success(msg)
project_list()


# ------------------------------------------------------------------ new project
st.header("New project")
base = c.REAL_PACKS / pj.company_pack(company)
if not base.exists():
    st.warning("Your company settings (catalogue of designations, conventions) are not set up yet. Add them on the "
               "Company settings page, or ask us to do it.")
    st.stop()
discs = sorted({r["discipline"] for r in pj.catalogue(base) if r["discipline"]}) or ["IV"]
BLOCK_MODES = ["Whole building takeoff (no split — no template needed)",
               "Automatic by floor from IFC (no template needed)",
               "Describe in plain text or upload a document",
               "Upload a spreadsheet or blank E-BOM (optional)"]
RULE_TYPES = ["txt", "md", "doc", "docx", "pdf"]
v = st.session_state.setdefault("new_project_form", 0)


def k(s: str) -> str:
    return f"np_{s}_{v}"                    # a new form number after a start: the fields start empty


st.markdown("Upload the MEP model and press Start. The agents make the E-BOM with names from your catalogue only. "
            "Floors and blocks, documents and rules are optional. A building of about 20,000 elements takes one to "
            "two hours.")
with st.container(border=True):
    name = st.text_input("Project name", key=k("name"), placeholder="e.g. Office Building HVAC")
    mep = st.file_uploader("MEP model (IFC), required — HVAC / plumbing / piping 3D model", type=["ifc"], key=k("mep"))
    arch = st.file_uploader("Architectural model (IFC), optional — rooms and walls help place items into spaces",
                            type=["ifc"], key=k("arch"))
    st.markdown("**Floors and blocks (optional)**")
    st.caption("Optional — no template file is required. Choose **Whole building takeoff** for one combined list per "
               "discipline, **Automatic by floor** to split by IFC storeys, **Describe in plain text** to write your "
               "grouping in words, or **Upload a spreadsheet** only if you already have a blank E-BOM or CSV template.")
    picked = st.radio("Floors and blocks", BLOCK_MODES, key=k("bmode"), label_visibility="collapsed")
    bmode = BLOCK_MODES.index(picked)
    books, table, btext, bfile = {}, None, "", None
    if bmode == 0:
        st.caption("Fastest: one combined list per discipline for the whole building, no floor tabs.")
    elif bmode == 1:
        st.caption("No template needed. Storeys are read from your IFC file automatically, one section per storey.")
    elif bmode == 2:
        btext = st.text_area("Describe the floors and blocks", key=k("btext"), height=110,
                             placeholder="- One tab per floor; the roof is its own tab.\n"
                                         "- Stairwells A and B are separate blocks on every floor.")
        bfile = st.file_uploader("or upload a document that describes them (TXT, MD, DOC, DOCX, PDF, XLSX, CSV)",
                                 type=["txt", "md", "doc", "docx", "pdf", "xlsx", "xlsm", "xls", "csv"], key=k("bdoc"))
    else:
        st.caption("Upload a 3-column table (`discipline`, `tab`, `block`), OR one blank E-BOM Excel workbook per "
                   "discipline (one sheet per floor, block titles above each section).")
        books = {d: st.file_uploader(f"Blank E-BOM workbook, {d}", type=["xlsx", "xlsm"], key=k(f"book_{d}"))
                 for d in discs}
        table = st.file_uploader("or a list of floors and blocks (CSV/Excel with columns discipline, tab, block)",
                                 type=["csv", "tsv", "xlsx", "xlsm", "xls"], key=k("table"))
    docs = st.file_uploader("Project documents, optional (work descriptions, equipment lists in PDF, Word DOC/DOCX, "
                            "Excel, TXT, CSV)", type=["pdf", "docx", "doc", "txt", "md", "xlsx", "csv"],
                            accept_multiple_files=True, key=k("docs"))
    with st.expander("Rules for this project (plain language — optional; starts from your company defaults)"):
        company_rules = pj.company_rules_text(base)
        rules = st.text_area("Rules", company_rules, height=300, key=k("rules"), label_visibility="collapsed")
        if pj.pack_tools.MARK_RE.search(company_rules):
            st.caption("Keep the `<!-- conventions: ... -->` divider line: the text below it is your conventions.")
        rfile = st.file_uploader("or add rules from a file (TXT, MD, DOC, DOCX, PDF)", type=RULE_TYPES, key=k("rfile"))
    go = st.button("Start", type="primary", key=k("go"))

if go:
    problems = []
    missing = [x for x, ok in (("a project name", name.strip()), ("the MEP model", mep)) if not ok]
    if missing:
        problems.append("Add " + " and ".join(missing) + ".")
    if bmode == 2 and not (btext.strip() or bfile):
        problems.append("Describe the floors and blocks or upload a document, or choose Whole building or Automatic "
                        "by floor.")
    if bmode == 3 and not (any(books.values()) or table):
        problems.append("Add the blank E-BOM workbook or the list of floors and blocks, or choose another option.")
    for p in problems:
        st.error(p)
    if problems:
        st.stop()
    pj.DATA.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix="mep_new_", dir=pj.DATA))   # same disk as the model folder: a move, no copy

    def keep(up, prefix: str = "") -> Path:
        p = Path(tempfile.mkdtemp(dir=tmp)) / (prefix + Path(up.name).name)
        up.seek(0)
        with p.open("wb") as f:
            shutil.copyfileobj(up, f, length=16 * 1024 * 1024)
        return p

    try:
        with st.spinner("Saving the files..."):
            pack = pj.new_project(company, name.strip(), keep(mep), keep(arch) if arch else None,
                                  {d: keep(b, f"{d}_") for d, b in books.items() if b},
                                  keep(table) if table else None, [keep(u) for u in docs or []], rules,
                                  template_text=btext if bmode == 2 else None,
                                  template_file=keep(bfile) if bmode == 2 and bfile else None,
                                  rules_file=keep(rfile) if rfile else None,
                                  template_mode=("whole_building", "auto")[bmode] if bmode in (0, 1) else None)
        tag = pj.new_tag()
        c.start_run(pack, tag, [])
        logins.grant(company, pack, tag)
        st.session_state["new_project_form"] = v + 1
        st.session_state["_flash_projects"] = (f"Started: {name.strip()}. It appears under Your projects; open it "
                                               "when it says Ready.")
        ok = True
    except Exception as exc:  # noqa: BLE001 - shown to the user; new_project kept nothing
        st.error(str(exc) if isinstance(exc, ValueError) else f"{type(exc).__name__}: {exc}")
        ok = False
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    if ok:
        st.rerun()
