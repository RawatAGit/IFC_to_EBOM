"""Company settings (tester interface): the catalogue of designations, conventions and rules every new project starts
from. The administrator sets them up; the company can replace them here."""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path

import pandas as pd
import streamlit as st

import common as c
import projects as pj

c.page("Company settings")
company = c.login_gate()
st.session_state["company_data"] = True
base = c.REAL_PACKS / pj.company_pack(company)
st.markdown("New projects start from these settings. Changes here apply to projects you start afterwards.")
if not base.exists():
    st.info("Not set up yet. Upload your company vocabulary below to start, or ask us to set it up.")

# ------------------------------------------------------------------ catalogue
st.header(c.VOCABULARY)
c.vocabulary_help()
if base.exists():
    cat = pd.DataFrame(pj.catalogue(base))
    if len(cat):
        st.caption(f"{len(cat):,} item names loaded")
        st.dataframe(cat, hide_index=True, width="stretch", height=320)
up = st.file_uploader("Replace the company vocabulary (Excel, CSV, or TSV with columns name, unit, kind, discipline; "
                      "optional meaning, family, code)", type=["csv", "tsv", "xlsx", "xlsm", "xls"])
if up and st.button("Use this vocabulary", type="primary"):
    tmp = Path(tempfile.mkdtemp(prefix="mep_cat_"))
    try:
        p = tmp / Path(up.name).name
        p.write_bytes(up.getvalue())
        if not base.exists():
            pj.setup_company(company)
        n = pj.pack_tools.set_vocabulary(base.name, p)
        st.session_state["_flash_vocabulary"] = f"Company vocabulary saved: {n:,} item names."
        st.rerun()
    except ValueError as exc:
        st.error(str(exc))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
if msg := st.session_state.pop("_flash_vocabulary", None):
    st.success(msg)

if not base.exists():
    st.stop()

# ------------------------------------------------------------------ rules and conventions
st.header("Company rules & conventions")
st.caption("Write your company's estimating rules in plain everyday language (sentences, bullets, or numbered lists) "
           "or import a document: pipe/duct rounding lengths, contract exclusions, naming conventions, and allowances.")
rv = st.session_state.get("company_rules_form", 0)
merged = pj.company_rules_text(base)
text = st.text_area("Company rules & conventions", merged, height=360, label_visibility="collapsed",
                    key=f"company_rules_{rv}")
if pj.pack_tools.MARK_RE.search(merged):
    st.caption("Keep the `<!-- conventions: ... -->` divider line: the text below it is saved as your conventions.")
rfile = st.file_uploader("Import / append from file (TXT, MD, DOC, DOCX, PDF)", type=["txt", "md", "doc", "docx", "pdf"],
                         key=f"company_rules_file_{rv}")
if st.button("Save rules & conventions", type="primary"):
    tmp = Path(tempfile.mkdtemp(prefix="mep_rules_"))
    try:
        extra = ""
        if rfile:
            p = tmp / Path(rfile.name).name
            p.write_bytes(rfile.getvalue())
            extra = pj.pack_tools.document_text(p)
        pj.save_company_rules(base, pj.pack_tools.append_rules(text, extra))
        st.session_state["company_rules_form"] = rv + 1
        st.session_state["_flash_company"] = "Saved."
        ok = True
    except Exception as exc:  # noqa: BLE001 - shown to the user
        st.error(f"Rules: {exc}")
        ok = False
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    if ok:
        st.rerun()
if msg := st.session_state.pop("_flash_company", None):
    st.success(msg)
