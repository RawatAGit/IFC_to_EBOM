"""New run: the project (new or existing, with its catalogue, floors and blocks, documents), the building models, the
rules, then one button to start the takeoff and a plain view of its progress. Technical controls stay in collapsed
sections."""

from __future__ import annotations

import datetime as dt
import re
import shutil
import sys
import tempfile
from pathlib import Path

import pandas as pd
import streamlit as st
import yaml

import common as c

sys.path.insert(0, str(c.ROOT / "tools"))
import pack_tools  # noqa: E402
import projects as pj  # noqa: E402

c.page("New project & run")
c.bootstrap()
st.caption("Turn an IFC building model into an Excel bill of materials (E-BOM): "
           "1) choose or create a project, 2) upload the building IFC model, "
           "3) add any estimating rules in plain language, and 4) click **Start takeoff**.")

if not c.has_bwrap():
    st.error("bubblewrap (`bwrap`) is not installed. The agents run in a bubblewrap sandbox; install it "
             "(`sudo apt install bubblewrap` / `sudo dnf install bubblewrap`) before starting a run.")

OPEN, CREATE = "Open an existing project", "Create a new project"
CATALOGUE_TYPES = ["xlsx", "xlsm", "xls", "csv", "tsv", "yaml", "yml"]
BLOCK_DOC_TYPES = ["txt", "md", "doc", "docx", "pdf", "xlsx", "xlsm", "xls", "csv", "tsv"]
TEMPLATE_TYPES = ["xlsx", "xlsm", "xls", "csv", "tsv", "json"]
RULE_TYPES = ["txt", "md", "doc", "docx", "pdf"]
DOC_TYPES = ["pdf", "docx", "doc", "txt", "md", "xlsx", "xlsm", "xls", "csv"]
BLOCK_MODES = ["Whole building takeoff (no split — no template needed)",
               "Automatic by floor from IFC (no template needed)",
               "Describe in plain text or upload a document",
               "Upload a spreadsheet or blank E-BOM (optional)"]
MODE_OF = {"whole_building": 0, "auto": 1, "from_instructions": 2}       # template_mode -> BLOCK_MODES index; else 3
BLOCKS_CAPTION = ("Optional — no template file is required. Choose **Whole building takeoff** for one combined list per "
                  "discipline, **Automatic by floor** to split by IFC storeys, **Describe in plain text** to write your "
                  "grouping in words, or **Upload a spreadsheet** only if you already have a blank E-BOM or CSV "
                  "template.")
BLOCKS_HINT = "- One tab per floor; the roof is its own tab.\n- Stairwells A and B are separate blocks on every floor."
RULES_HINT = ("- Round spiral ducts to 3 m sticks, copper pipes to 5 m sticks, PEX coils not rounded.\n"
              "- Leave out underground sewers.")
PLAN = {"Automatic (when an architectural IFC is given)": [], "Always run the plan agent": ["--plan"],
        "Never run the plan agent": ["--no-plan"]}


def save_upload(up, dst: Path) -> Path:
    dst.parent.mkdir(parents=True, exist_ok=True)
    up.seek(0)
    with dst.open("wb") as f:
        shutil.copyfileobj(up, f, length=16 * 1024 * 1024)
    return dst


def keep(up, folder: Path) -> Path:
    """An upload saved in a folder of its own under ``folder``, so two uploads of one name do not clash."""
    return save_upload(up, Path(tempfile.mkdtemp(dir=folder)) / Path(up.name).name)


def apply(fn, what: str) -> None:
    """Run ``fn(tmp)`` with a temporary folder for the uploads; show its message after a rerun, or the error here."""
    with tempfile.TemporaryDirectory(prefix="mep_upload_") as tmp:
        try:
            msg = fn(Path(tmp))
        except Exception as exc:  # noqa: BLE001 - shown to the user, nothing else changed
            st.error(f"{what}: {exc}")
            return
    st.session_state["_flash"] = msg
    st.session_state["edit_form"] = st.session_state.get("edit_form", 0) + 1   # clears the upload fields
    st.rerun()


def block_inputs(k, mode: int = 0, text: str = "") -> dict:
    """The four ways to give the floors and blocks: whole building, by floor, a description, or a template file."""
    st.caption(BLOCKS_CAPTION)
    picked = st.radio("Floors & blocks structure", BLOCK_MODES, index=mode, key=k("bmode"),
                      label_visibility="collapsed")
    out = {"mode": BLOCK_MODES.index(picked), "text": "", "file": None, "disc": ""}
    if out["mode"] == 0:
        st.caption("Fastest: one combined list per discipline for the whole building, no floor tabs. Nothing to "
                   "upload, and the run spends no time on splitting.")
    elif out["mode"] == 1:
        st.caption("No template needed. At the start of the run the storeys are read directly from your IFC file and "
                   "one section is made per storey and discipline.")
    elif out["mode"] == 2:
        out["text"] = st.text_area("Describe the floors and blocks", value=text, key=k("btext"), height=120,
                                   placeholder=BLOCKS_HINT)
        out["file"] = st.file_uploader("or upload a document that describes them (TXT, MD, DOC, DOCX, PDF, XLSX, CSV)",
                                       type=BLOCK_DOC_TYPES, key=k("bdoc"))
        with st.expander("See an example floor & block description"):
            st.markdown(
                "- Separate Excel workbooks for `IV` (ventilation) and `LVV` (heating & water).\n"
                "- One tab per storey (`1st floor`, `2nd floor`, ..., `Roof`).\n"
                "- Split each residential floor into `Apartments` and `Common spaces`; keep `Plant room` separate."
            )
        st.caption("Turned into tabs and blocks automatically when the run starts; the E-BOM & Results page shows what "
                   "was built.")
    else:
        out["file"] = st.file_uploader("Upload template or blank E-BOM (XLSX, CSV, TSV, JSON)", type=TEMPLATE_TYPES,
                                       key=k("btpl"))
        out["disc"] = st.text_input("Discipline of uploaded E-BOM workbook (e.g. IV)", key=k("bdisc"),
                                    help="Required only if uploading a blank Excel E-BOM workbook with one sheet per "
                                         "floor; leave blank for a CSV/XLSX table or JSON template.")
        with st.expander("See accepted template formats"):
            st.markdown("Upload either:")
            st.markdown("1. **A 3-column table** (`.csv` or `.xlsx`) with columns `discipline`, `tab`, `block`:")
            st.dataframe(pd.DataFrame([
                {"discipline": "IV", "tab": "1st floor", "block": "Apartments"},
                {"discipline": "IV", "tab": "1st floor", "block": "Common spaces"},
                {"discipline": "IV", "tab": "Roof", "block": "Roof"},
            ]), hide_index=True, width="stretch")
            st.markdown("2. **Your own blank E-BOM Excel workbook** (one sheet per floor, block titles above each "
                        "section's columns — fill in the discipline above, e.g. `IV`), or a `template.json`.")
    return out


def blocks_summary(cfg: dict, proj) -> str:
    """The floors & blocks of a project in words (edit_files and the step 4 checklist)."""
    return {"whole_building": "whole building (one section per discipline)",
            "auto": "automatic by floor from the IFC model",
            "from_instructions": "from your description (made at the start of the run)"}.get(
        cfg.get("template_mode"), f"{len(proj.blocks)} blocks in {len(proj.tabs)} tabs")


def block_problem(b: dict) -> str | None:
    if b["mode"] == 2 and not (b["text"].strip() or b["file"]):
        return "Floors & blocks: describe them or upload a document, or choose Whole building or Automatic by floor."
    if b["mode"] == 3 and not b["file"]:
        return "Floors & blocks: upload the template or blank E-BOM, or choose another option."
    return None


# ------------------------------------------------------------------ 1. project
def create_project(packs: list[str]) -> None:
    v = st.session_state.setdefault("new_form", 0)

    def k(s: str) -> str:
        return f"new_{s}_{v}"

    title = st.text_input("Project name", key=k("title"), placeholder="e.g. Office Building HVAC",
                          help="Any name: capitals, spaces and ä / ö / å are fine.")
    base = st.selectbox("Start from", [""] + packs, key=k("base"),
                        format_func=lambda p: f"Copy settings from {c.pack_label(p)}" if p else "Blank project",
                        help="A copy keeps that project's catalogue, rules and conventions; the floors and blocks "
                             "are set for this building below.")

    st.subheader(c.VOCABULARY)
    c.vocabulary_help(k("starter"))
    cat = st.file_uploader(c.VOCABULARY, type=CATALOGUE_TYPES, key=k("cat"), label_visibility="collapsed")
    st.caption("Accepts Excel (`.xlsx`), CSV, TSV, or `vocabulary.yaml`. Required columns: `name`, `unit`, `kind`, "
               "`discipline`. Optional: `meaning`, `family`, `code`, `ifc_class`, `pattern`. "
               + ("Leave empty to keep the copied project's vocabulary." if base else
                  "Optional for a blank project — if left empty, a built-in generic English MEP vocabulary "
                  "(ventilation, plumbing & heating) is used automatically."))

    st.subheader("Floors & blocks structure (optional)")
    blocks = block_inputs(k)

    st.subheader("Rules & instructions (optional)")
    rules = st.text_area("Rules & instructions (optional)", key=k("rules"), height=130, placeholder=RULES_HINT,
                         label_visibility="collapsed")
    rfile = st.file_uploader("or upload rules (TXT, MD, DOC, DOCX, PDF)", type=RULE_TYPES, key=k("rfile"))
    st.caption("Write any company or project rules in plain everyday language (sentences, bullets, or numbered lists). "
               "The AI interprets rounding, exclusions, and naming rules automatically at run time. "
               + ("Added to the rules of the copied project." if base else ""))

    st.subheader("Project documents (optional)")
    docs = st.file_uploader("Project documents (optional)", type=DOC_TYPES, accept_multiple_files=True,
                            key=k("docs"), label_visibility="collapsed")
    st.caption("Optional reference files (work descriptions, equipment schedules, specifications in PDF, Word "
               "`.doc`/`.docx`, Excel, or TXT). The AI reads them to resolve unclear model items.")

    if not st.button("Create project", type="primary", key=k("go")):
        return
    problems = [p for p in ("Enter a project name." if not title.strip() else None, block_problem(blocks)) if p]
    for p in problems:
        st.error(p)
    if problems:
        return
    if base and (rules.strip() or rfile):      # a copy keeps its rules: the new ones are added
        rules_text = pack_tools.append_rules(pack_tools.read_merged_rules(pack_tools.PACKS / base), rules)
    else:
        rules_text = rules.strip() or None
    with tempfile.TemporaryDirectory(prefix="mep_new_project_") as tmp:
        tmp = Path(tmp)
        try:
            name, done = pack_tools.create_pack_atomic(
                title.strip(), base or None, vocabulary=keep(cat, tmp) if cat else None,
                template=keep(blocks["file"], tmp) if blocks["mode"] == 3 else None,
                template_discipline=blocks["disc"].strip() or None,
                template_text=blocks["text"] if blocks["mode"] == 2 else None,
                template_file=keep(blocks["file"], tmp) if blocks["mode"] == 2 and blocks["file"] else None,
                template_mode=("whole_building", "auto", "from_instructions", None)[blocks["mode"]],
                rules_text=rules_text, rules_file=keep(rfile, tmp) if rfile else None,
                documents=[keep(u, tmp) for u in docs or []])
        except Exception as exc:  # noqa: BLE001 - shown to the user; nothing was kept
            st.error(str(exc) if isinstance(exc, ValueError) else f"{type(exc).__name__}: {exc}")
            st.caption("Nothing was saved. Fix that input and press Create project again: the name is still free.")
            return
    st.session_state["pack"] = name
    st.session_state["new_form"] = v + 1                  # new widget keys: the fields start empty
    st.session_state["_open_created"] = True
    st.session_state["_flash"] = f"Created {title.strip()}: " + " · ".join(done)
    st.rerun()


def edit_files(pack: str, pdir: Path, cfg: dict, proj) -> None:
    ver = st.session_state.get("edit_form", 0)

    def k(s: str) -> str:
        return f"edit_{s}_{pack}_{ver}"

    with st.expander("Edit project files (vocabulary, blocks, documents)"):
        n_cat = len(proj.catalogue)
        st.markdown(f"**{c.VOCABULARY}:** {n_cat:,} item names loaded"
                    + (" *(small sample — upload your company vocabulary below for a real project)*" if 0 < n_cat <= 10 else ""))
        c.vocabulary_help(k("starter"))
        if n_cat:
            meaning = {f.get("id"): f.get("meaning_en") or "" for f in proj.vocabulary.get("families", [])}
            view = proj.catalogue.assign(meaning=proj.catalogue["family"].map(meaning)).fillna("")
            cols = ["name", "unit", "kind", "discipline", "code"] + [
                col for col in ("meaning", "pattern") if view[col].astype(str).str.strip().any()]
            with st.expander(f"Preview current {n_cat:,} vocabulary items"):
                st.dataframe(view[cols], hide_index=True, width="stretch", height=240)
        cat = st.file_uploader("Replace the company vocabulary (Excel, CSV, TSV, or YAML)", type=CATALOGUE_TYPES,
                               key=k("cat"))
        if cat and st.button("Use this vocabulary", key=k("cat_go")):
            apply(lambda tmp: f"Company vocabulary saved: {pack_tools.set_vocabulary(pack, keep(cat, tmp)):,} item "
                              "names.", "Company vocabulary")

        st.divider()
        mode = MODE_OF.get(cfg.get("template_mode"), 3)
        st.markdown("**Floors & blocks:** " + blocks_summary(cfg, proj))
        if mode == 3:
            st.dataframe(pd.DataFrame([{"discipline": d, "tab": t, "blocks": len(ids),
                                        "first blocks": ", ".join(b.split(" | ")[-1] for b in ids[:4])
                                        + (" …" if len(ids) > 4 else "")}
                                       for d, tabs in proj.template.items() for t, ids in tabs.items()]),
                         hide_index=True, width="stretch", height=200)
        instr = pdir / pack_tools.BLOCK_INSTRUCTIONS
        b = block_inputs(k, mode, instr.read_text(encoding="utf-8") if instr.exists() else "")
        if st.button("Save floors & blocks", key=k("b_go")):
            problem = block_problem(b)
            if problem:
                st.error(problem)
            elif b["mode"] in (0, 1):
                apply(lambda tmp: "Floors & blocks: " + pack_tools.set_block_instructions(
                    pack, mode=("whole_building", "auto")[b["mode"]]), "Floors & blocks")
            elif b["mode"] == 2:
                apply(lambda tmp: "Floors & blocks: " + pack_tools.set_block_instructions(
                    pack, b["text"], keep(b["file"], tmp) if b["file"] else None), "Floors & blocks")
            else:
                apply(lambda tmp: f"Floors & blocks: {pack_tools.set_template(pack, keep(b['file'], tmp), b['disc'].strip() or None)} "
                                  "blocks.", "Floors & blocks")

        st.divider()
        have = sorted(p.name for p in (pdir / "documents").glob("*") if p.is_file())
        st.markdown("**Project documents:** " + (", ".join(have) if have else "none"))
        docs = st.file_uploader("Add project documents", type=DOC_TYPES, accept_multiple_files=True, key=k("docs"))
        if docs and st.button("Add documents", key=k("docs_go")):
            apply(lambda tmp: "Documents added: " + ", ".join(pack_tools.add_documents(pack, [keep(u, tmp) for u in docs])),
                  "Project documents")


st.header("1. Project")
if st.session_state.pop("_open_created", False):
    st.session_state["project_mode"] = OPEN
mode = st.radio("Project", [OPEN, CREATE], horizontal=True, label_visibility="collapsed", key="project_mode")
packs = c.packs()
if mode == CREATE:
    create_project(packs)
    st.stop()
if not packs:
    st.info("No project yet: choose *Create a new project*.")
    st.stop()
if st.session_state.get("pack") not in packs:
    st.session_state["pack"] = packs[0]
st.session_state["pack_pick"] = st.session_state["pack"]   # a fixed key: an index= that changes made a new widget


def _picked() -> None:
    st.session_state["pack"] = st.session_state["pack_pick"]


pack = st.selectbox("Project", packs, key="pack_pick", format_func=c.pack_label, on_change=_picked)
flash = st.empty()        # always one element: a message here must not shift (and so collapse) the expanders below
if msg := st.session_state.pop("_flash", None):
    flash.success(msg)
cfg = c.pack_cfg(pack)
pdir = c.packs_root() / pack
model = cfg.get("model", pack)
try:
    proj = c.load_project(pack)
    statements = proj.statements()
except Exception as exc:  # noqa: BLE001
    st.error(f"The project does not load: {type(exc).__name__}: {exc}")
    st.stop()
edit_files(pack, pdir, cfg, proj)

# ------------------------------------------------------------------ 2. building models
st.header("2. Building models (IFC)")
db = c.model_db(model)
files = c.model_files(model)
rooms = str(cfg.get("rooms_model") or "")
arch_ifcs = [p for p in files if p.suffix.lower() == ".ifc" and rooms.endswith(p.name)]
mep_ifcs = [p for p in files if p.suffix.lower() == ".ifc" and p not in arch_ifcs]
if files:
    st.dataframe(pd.DataFrame([{"file": p.name, "MB": round(p.stat().st_size / 1e6, 1),
                                "role": "architectural" if p in arch_ifcs else ("MEP" if p in mep_ifcs else "document")}
                               for p in files]), hide_index=True, width="stretch")
st.caption("Model database: " + (f"ready ({db.stat().st_size / 1e6:.0f} MB)" if db else
                                 "converted from the MEP IFC at the start of the run") +
           ". The agents read the converted database, never the files.")
mep_up = st.file_uploader("MEP IFC (required)" + (" — replaces the file above" if mep_ifcs else ""),
                          type=["ifc"], key=f"mep_ifc_{pack}")
st.caption("Your HVAC / plumbing / piping 3D model exported from MagiCAD, Revit, etc.")
arch_up = st.file_uploader("Architectural IFC (optional)", type=["ifc"], key=f"arch_ifc_{pack}")
st.caption("Rooms, walls, and slabs from the architect's IFC help place items into apartments, shafts, and corridors.")
with st.expander("Or use an IFC path already on this server"):
    mep_path = st.text_input("Path to the MEP IFC on this server", key="mep_path")
    arch_path = st.text_input("Path to the architectural IFC on this server", key="arch_path")
if (mep_up or arch_up or mep_path.strip() or arch_path.strip()) and st.button("Save building models", type="primary"):
    mdir = c.DATA / model / "model"
    done = []
    for up, path, arch in ((mep_up, mep_path, False), (arch_up, arch_path, True)):
        dst = None
        if up is not None:
            dst = save_upload(up, mdir / Path(up.name).name)
        elif path.strip():
            src = Path(path.strip()).expanduser()
            if not src.is_file():
                st.error(f"Not a file: {src}")
                continue
            dst = mdir / src.name
            mdir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
        if dst is None:
            continue
        done.append(dst.name)
        if arch:
            y = pdir / "project.yaml"
            text = y.read_text(encoding="utf-8")
            line = f'rooms_model: "data/{model}/model/{dst.name}"'
            text = (re.sub(r"(?m)^#?\s*rooms_model:.*$", line, text, count=1)
                    if re.search(r"(?m)^#?\s*rooms_model:", text) else text.rstrip() + "\n" + line + "\n")
            y.write_text(text, encoding="utf-8")
        elif db is not None:
            st.warning("A converted database exists for this model: delete it to convert the new IFC at the next "
                       f"run: `{db.relative_to(c.ROOT) if db.is_relative_to(c.ROOT) else db}`")
    if done:
        st.session_state["_flash"] = "Saved: " + ", ".join(done)
        st.rerun()

# ------------------------------------------------------------------ 3. rules and conventions
st.header("3. Rules & conventions")
st.caption("Write any rules in plain everyday language (sentences, bullets, or numbered lists) or import a file: "
           "what to leave out, pipe/duct stick lengths, connector allowances, or naming preferences. "
           "The AI interprets parameters at run time and cites each rule.")
with st.expander("See examples of rules you can write"):
    st.markdown(
        "- Round spiral ducts up to 3 m sticks; round copper pipes to 5 m sticks; do not round PEX coils.\n"
        "- Leave out underground sewers and contractor-supplied equipment.\n"
        "- Split non-standard bend angles (e.g. 60 deg) into standard 45 + 15 deg catalogue bends."
    )
rv = st.session_state.get("rules_form", 0)
merged = pack_tools.read_merged_rules(pdir)
text = st.text_area("Rules & conventions", merged, height=320, key=f"rules_{pack}_{rv}",
                    label_visibility="collapsed")
if pack_tools.MARK_RE.search(merged):
    st.caption("Keep the `<!-- conventions: ... -->` divider line: the text below it is saved as the contractor's "
               "conventions.")
rfile = st.file_uploader("Import or append rules from file (TXT, MD, DOC, DOCX, PDF)", type=RULE_TYPES,
                         key=f"rules_file_{pack}_{rv}")
if st.button("Save rules", type="primary"):
    with tempfile.TemporaryDirectory(prefix="mep_rules_") as tmp:
        try:
            new = pack_tools.append_rules(text, pack_tools.document_text(keep(rfile, Path(tmp))) if rfile else "")
            pack_tools.write_merged_rules(pdir, new)
            ok = True
        except Exception as exc:  # noqa: BLE001 - shown to the user
            st.error(f"Rules: {exc}")
            ok = False
    if ok:
        st.session_state["rules_form"] = rv + 1
        st.session_state["_flash"] = "Rules saved."
        st.rerun()
with st.expander("How rules split into statements"):
    st.dataframe(pd.DataFrame(statements, columns=["id", "statement"]), hide_index=True, width="stretch")

FIXED = {"name", "title", "model", "template", "template_mode", "inputs", "rooms_model", "plan_recipe"}
with st.expander("Advanced settings (technical)"):
    kinds = sorted({str(f.get("kind")) for f in proj.vocabulary.get("families", []) if f.get("kind")})
    params = sorted({k for f in proj.vocabulary.get("families", []) for k in (f.get("parameters") or {})})
    tabs = proj.tabs
    st.caption(f"project.yaml · {len(proj.blocks)} template blocks in {len(tabs)} tabs · {len(proj.catalogue)} "
               f"catalogue designations · {len(statements)} numbered statements")
    with st.form("params"):
        new = {}
        rnd = dict(cfg.get("rounding") or {})
        a, b = st.columns(2)
        stick = a.number_input("Stick length for rounding (m)", min_value=0.0, step=0.5,
                               value=float(rnd.get("stick_m", 3) or 0),
                               help="Metres per block x designation are rounded up to whole sticks by the join. "
                                    "0 = no rounding.")
        rkinds = b.multiselect("Kinds that are rounded", sorted(set(kinds) | set(rnd.get("kinds") or [])),
                               default=list(rnd.get("kinds") or []))
        snap = a.multiselect("Catalogue snap (family parameters mapped onto catalogue values)",
                             sorted(set(params) | set(cfg.get("catalogue_snap") or [])),
                             default=list(cfg.get("catalogue_snap") or []))
        nf = b.multiselect("Tabs left empty in this run", tabs,
                           default=[t for t in cfg.get("not_filled") or [] if t in tabs])
        prec = a.text_input("Precedence when inputs disagree (earliest wins)", ", ".join(cfg.get("precedence") or []))
        other = {k: v for k, v in cfg.items()
                 if k not in FIXED | {"rounding", "catalogue_snap", "not_filled", "precedence"}}
        for k, v in other.items():  # any other scalar field of the pack, generically
            if isinstance(v, bool):
                new[k] = b.checkbox(k, value=v)
            elif isinstance(v, (int, float)):
                new[k] = b.number_input(k, value=float(v))
            elif isinstance(v, str):
                new[k] = b.text_input(k, value=v)
        saved = st.form_submit_button("Save settings")
    if saved:
        y = pdir / "project.yaml"
        shutil.copy2(y, pdir / "project.yaml.bak_app")
        cfg2 = dict(cfg)
        cfg2["rounding"] = {**rnd, "stick_m": stick, "kinds": rkinds}
        cfg2["catalogue_snap"] = snap
        cfg2["not_filled"] = nf
        cfg2["precedence"] = [x.strip() for x in prec.split(",") if x.strip()]
        cfg2.update({k: (int(v) if isinstance(other[k], int) and not isinstance(other[k], bool) else v)
                     for k, v in new.items()})
        y.write_text("# Project pack (saved by the app; previous version in project.yaml.bak_app)\n"
                     + yaml.safe_dump(cfg2, allow_unicode=True, sort_keys=False), encoding="utf-8")
        st.session_state["_flash"] = "Settings saved."
        st.rerun()

# ------------------------------------------------------------------ 4. run takeoff
st.header("4. Run takeoff")
row = c.run_row()
connected = c.connection_ready(row)
money = c.run_budget()
ready_mep = db is not None or bool(mep_ifcs)
checks = [(ready_mep, "MEP model: " + (mep_ifcs[0].name if mep_ifcs else "converted database ready" if db else
                                       "missing: add it in step 2")),
          (bool(arch_ifcs) or bool(rooms), "Architectural model: " + (arch_ifcs[0].name if arch_ifcs else
                                                                      "given" if rooms else "none (optional)")),
          (len(proj.catalogue) > 0, f"Company vocabulary: {len(proj.catalogue):,} item names"
           + (" (small sample — upload your company vocabulary in step 1 if needed)" if 0 < len(proj.catalogue) <= 10
              else "")),
          (True, f"Floors & blocks: {blocks_summary(cfg, proj)}"),
          (True, f"Rules: {len(statements)} statements")]
st.markdown("\n".join(f"- {'✅' if ok else '⚪'} {t}" for ok, t in checks))

if "run_tag" not in st.session_state or st.session_state.pop("_new_tag", False):
    st.session_state["run_tag"] = f"run_{dt.datetime.now():%Y%m%d_%H%M%S}"
with st.expander("Developer / Admin run options"):
    st.caption(f"Model: DeepSeek V4 Flash on Azure AI Foundry (provider row `{row.name}`, meant for an EU Data Zone "
               "deployment). Where data is processed depends on the deployment your endpoint names.")
    a, b, d = st.columns(3)
    a.text_input("Run name (tag)", key="run_tag")
    parallel = b.slider("Agents in parallel", 1, 16, 8, help="About 1 GB of RAM per class agent.")
    max_turns = d.number_input("Turn budget per agent", 30, 400, 350)
    plan_pick = st.selectbox("Plan agent", list(PLAN), disabled=not rooms,
                             help="Reads the architectural IFC first: levels, cut heights and which elements bound "
                                  "rooms. Automatic runs it when an architectural IFC is given and the project has no "
                                  "plan recipe yet." + ("" if rooms else " Needs an architectural IFC."))
    plan = bool(rooms) and (plan_pick == "Always run the plan agent" or
                            (not PLAN[plan_pick] and not cfg.get("plan_recipe")))
    st.metric("Spent by app runs, all together", f"\\${money['spent']:.2f}"
              + (f" of \\${money['budget']:.0f}" if money["budget"] < float("inf") else ""),
              help="At the limit the agents stop and no new run can start.")
    nc = c.n_classes(model)
    est = c.cost_estimate(row, nc or 16, plan)
    st.info(f"**Cost estimate: about \\${est['mid']:.2f}** (range \\${est['low']:.2f} to \\${est['high']:.2f}) "
            f"for {est['agents']} agents at about \\${est['per_agent']:.3f} each "
            f"({'%d IFC classes in the model' % nc if nc else 'class count unknown before conversion, 16 assumed'}). "
            f"Based on the average tokens of {est['basis_agents']} agents of the example run, at list prices. "
            "The connection's rate limit sets the time: a small model takes under an hour, a large one can take a day.")
    if est["high"] > money["left"] and not money["used_up"]:
        st.warning(f"Only \\${money['left']:.2f} of the budget is left: this run may stop before it finishes.")

tag = re.sub(r"[^\w.-]+", "_", st.session_state["run_tag"].strip()).strip("._") or "run"
rd = c.run_dir(pack, tag)
can = connected and c.has_bwrap() and not money["used_up"] and ready_mep
if not connected:
    st.caption("The model connection is not set up on this computer (endpoint and key in .env, see .env.example).")
elif money["used_up"]:
    st.caption("The test budget is used up.")
elif not ready_mep:
    st.caption("Add the MEP IFC in step 2 first.")
if st.button("Start takeoff", type="primary", disabled=not can or rd.exists()):
    pid = c.start_run(pack, tag, ["--parallel", str(parallel), "--max-turns", str(max_turns)] + PLAN[plan_pick])
    st.session_state["active_run"] = (pack, tag)
    st.session_state["_new_tag"] = True
    st.success(f"Started the takeoff (process {pid}). Follow it below; you can close this page meanwhile.")
elif rd.exists() and st.session_state.get("active_run") != (pack, tag):
    st.caption(f"A run named `{tag}` exists: choose another name under Developer / Admin run options.")


# ------------------------------------------------------------------ 5. progress
def app_runs(p_: str) -> list[str]:
    """The runs of project ``p_`` started from the app, as "pack/tag"."""
    return [f"{p_}/{t}" for t in c.runs_of(p_) if (c.run_dir(p_, t) / "app_run.log").exists()]


def run_label(x: str) -> str:
    return f"{c.pack_label(x.split('/', 1)[0])}: {c.run_label(*x.split('/', 1))}"


def technical(fp: str, ft: str) -> None:
    """Agents, cost and the log tail of one run."""
    rd = c.run_dir(fp, ft)
    s = pj.status(rd)
    agents = c.agent_metas(rd)
    done = sum(a["status"] not in ("running", "waiting") for a in agents)
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Stage", s["stage"] + (" (running)" if not (s["ready"] or s["failed"]) else ""))
    m2.metric("Agents finished", f"{done} / {len(agents)}")
    m3.metric("Agent cost so far", f"${c.run_cost(rd):.2f}")
    m4.metric("Join", "written" if (rd / "join" / "summary.json").exists() else "not yet")
    if agents:
        st.dataframe(pd.DataFrame(agents), hide_index=True, width="stretch")
    log = rd / "app_run.log"
    if log.exists():
        lines = log.read_text(encoding="utf-8", errors="replace").splitlines()
        st.code(c.scrub("\n".join(lines[-60:])) or "(empty)", language=None)


def history(fp: str) -> None:
    """Every run and revision of the project, then the technical details of one of them."""
    hist = pj.run_history(fp, runs_root=c.runs_root())
    if not hist:
        st.caption("No takeoff started for this project yet.")
        return
    act = st.session_state.get("active_run")
    active_tag = act[1] if act and act[0] == fp else None
    c.render_run_history(fp, hist, open_page="pages/3_Results.py", key_prefix=f"nr_{fp}", active_tag=active_tag)
    with st.expander("Technical details & live log"):
        tags = [r["tag"] for r in hist]
        pick = st.selectbox("Run", tags, index=tags.index(active_tag) if active_tag in tags else 0,
                            format_func=lambda t: c.run_label(fp, t), key=f"tech_{fp}")
        technical(fp, pick)


def state(x: str) -> str:
    s = pj.status(c.run_dir(*x.split("/", 1)))
    return "finished" if s["ready"] else "stopped" if s["failed"] else "running"


st.header("5. Progress & run history")
others = [x for p_ in c.packs() if p_ != pack for x in app_runs(p_)]
live = any(pj._live(c.run_dir(pack, t)) for t in c.runs_of(pack))        # a run's process still works
st.fragment(history, run_every=8 if live else None)(pack)   # refreshes itself only while a run is going
if others:
    with st.expander("Runs of other projects"):
        st.markdown("\n".join(f"- {run_label(x)} — {state(x)}" for x in others))
