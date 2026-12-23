"""The app's pages, run headless with streamlit.testing (AppTest) on folders under tmp_path: New run, Projects,
Company settings, E-BOM and Results, in the full app (MEP_FULL_APP=1) and the tester version. No model call, no run
is started (start_run is replaced), nothing under ifc_lca/mep/projects/, data/ or runs/ is touched."""
import json
import os
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
APP = ROOT / "app"
PAGES = ["1_New_run.py", "9_Projects.py", "11_Company_settings.py", "10_EBOM.py", "3_Results.py"]
AppTest = pytest.importorskip("streamlit.testing.v1").AppTest
BLOCK_MODES = ["Whole building takeoff (no split — no template needed)", "Automatic by floor from IFC (no template needed)",
               "Describe in plain text or upload a document", "Upload a spreadsheet or blank E-BOM (optional)"]
CATALOGUE = b"name,unit,kind,discipline\nSpiral duct 100,m,duct,IV\nDuct bend 100 90,kpl,bend,IV\n"
LINES = ("block,designation,unit,measured,billed,sources,elements,classes\n"
         "IV | 1st floor | Shops,Spiral duct 100,m,4.2,6,model,3,IfcDuctSegment\n"
         "IV | Roof | Roof,Duct bend 100 90,kpl,2,2,derived,2,IfcDuctFitting\n")


@pytest.fixture
def env(tmp_path, monkeypatch):
    """The app's modules (as the pages import them) pointed at folders under tmp_path."""
    monkeypatch.syspath_prepend(str(ROOT / "tools"))
    monkeypatch.syspath_prepend(str(APP))
    import common
    import logins
    import pack_tools
    import projects

    packs, data, runs = tmp_path / "projects", tmp_path / "data", tmp_path / "runs"
    for d in (packs, data, runs):
        d.mkdir()
    for mod, name, value in ((common, "PACKS", packs), (common, "REAL_PACKS", packs), (common, "RUNS", runs),
                             (common, "REAL_RUNS", runs), (common, "DATA", data), (common, "DEMO", tmp_path / "demo"),
                             (pack_tools, "PACKS", packs), (pack_tools, "ROOT", tmp_path),
                             (projects, "PACKS", packs), (projects, "DATA", data), (projects, "RUNS", runs)):
        monkeypatch.setattr(mod, name, value)
    started = []

    def start_run(pack, tag, args):
        rd = runs / pack / tag
        rd.mkdir(parents=True, exist_ok=True)
        (rd / "app_run.log").write_text("started\n")
        (rd / "app_launch.json").write_text(json.dumps({"pid": os.getpid()}))   # a live process: "running"
        started.append((pack, tag, args))
        return 0

    monkeypatch.setattr(common, "bootstrap", lambda: "")
    monkeypatch.setattr(common, "has_bwrap", lambda: True)
    monkeypatch.setattr(common, "run_key", lambda row: "test-key")
    monkeypatch.setattr(common, "run_budget", lambda: {"spent": 0.0, "budget": float("inf"), "left": float("inf"),
                                                       "used_up": False})
    monkeypatch.setattr(common, "n_classes", lambda model: None)
    monkeypatch.setattr(common, "tokens_per_agent", lambda: {"input": 1e6, "cached": 1e6, "output": 1e5, "n": 0})
    monkeypatch.setattr(common, "start_run", start_run)
    monkeypatch.setenv("MEP_LOGINS_DB", str(tmp_path / "logins.db"))
    monkeypatch.delenv("MEP_FULL_APP", raising=False)
    projects.setup_company("acme")
    logins.add_company("acme")
    real = [ROOT / "ifc_lca" / "mep" / "projects", ROOT / "data"]
    before = [sorted(p.name for p in d.iterdir()) if d.exists() else [] for d in real]
    yield {"common": common, "logins": logins, "pack_tools": pack_tools, "projects": projects, "packs": packs,
           "data": data, "runs": runs, "started": started, "tmp": tmp_path}
    assert [sorted(p.name for p in d.iterdir()) if d.exists() else [] for d in real] == before  # nothing left there
    assert not [p for p in data.iterdir() if p.name.startswith("mep_new_")]                    # upload folders removed


def page(name: str, full: bool, monkeypatch, **state) -> AppTest:
    if full:
        monkeypatch.setenv("MEP_FULL_APP", "1")
    at = AppTest.from_file(str(APP / "pages" / name), default_timeout=60)
    for k, v in state.items():
        at.session_state[k] = v
    return at.run()


def ok(at: AppTest) -> AppTest:
    assert not at.exception, [e.value for e in at.exception]
    return at


def texts(elements) -> str:
    return " | ".join(str(e.value) for e in elements)


def downloads(at: AppTest) -> list[str]:
    return [e.proto.label for e in at.get("download_button")]


def labels(at: AppTest) -> list[str]:
    return [e.label for e in at.expander]


def finished_run(env, pack: str = "acme_school", tag: str = "run_1") -> Path:
    """A ready run of the company with its own generated template (Roof before 1st floor) and compiled rules."""
    if not (env["packs"] / pack).exists():
        env["pack_tools"].new_pack(pack, "_company_acme", title="School Ä")
    rd = env["runs"] / pack / tag
    (rd / "join").mkdir(parents=True)
    (rd / "join" / "summary.json").write_text(json.dumps({"lines": 2}))
    (rd / "join" / "building_lines.csv").write_text(LINES)
    (rd / "app_status.json").write_text(json.dumps({"stage": "done", "started": "2026-11-30T10:00:00"}))
    (rd / "app_run.log").write_text("done\n")
    (rd / "generated_template.json").write_text(json.dumps(
        {"IV": {"Roof": ["IV | Roof | Roof"], "1st floor": ["IV | 1st floor | Shops"]}}))
    (rd / "runtime_template").mkdir()
    (rd / "runtime_template" / "notes.json").write_text(json.dumps(["shafts merged into their floor"]))
    (rd / "compiled_rules.json").write_text(json.dumps(
        {"rounding_rules": [{"stick_m": 3.0, "kinds": ["duct"], "reason": "rules:1"}], "not_filled": [],
         "catalogue_snap": [], "connectors": None, "notes": ["insulation left to the agents"]}))
    env["logins"].grant("acme", pack, tag)
    return rd


@pytest.mark.parametrize("full", [True, False], ids=["full_app", "tester"])
@pytest.mark.parametrize("name", PAGES)
def test_every_page_renders(env, monkeypatch, name, full):
    finished_run(env)
    at = ok(page(name, full, monkeypatch, company="acme", user="tester"))
    assert at.title and at.title[0].value


@pytest.mark.parametrize("full", [True, False], ids=["full_app", "tester"])
@pytest.mark.parametrize("name", [*PAGES, "5_Feedback.py", "7_Workspace.py"])
def test_every_page_renders_on_a_fresh_checkout(env, monkeypatch, name, full):
    """No project, run, example, public copy or endpoint: none of the folders exist and nothing is set up."""
    common, gone = env["common"], env["tmp"] / "nowhere"
    for attr in ("PACKS", "RUNS", "DATA", "DEMO"):
        monkeypatch.setattr(common, attr, gone / attr.lower())
    monkeypatch.delenv("AZURE_FOUNDRY_BASE_URL")
    monkeypatch.setattr(common, "run_key", lambda row: "")
    ok(page(name, full, monkeypatch))                                                      # signed out
    ok(page(name, full, monkeypatch, company="acme", user="tester"))
    assert common.demo_pack() == "general"


def test_a_run_gets_the_endpoint_and_only_its_own_key(env, monkeypatch, tmp_path):
    """The app starts a run with the row's endpoint and key, from the environment or .env, and no other key."""
    common = env["common"]
    row = common.run_row()
    monkeypatch.setenv("OTHER_API_KEY", "not-for-the-run")
    run_env = common.env_for_run(row, "test-key")
    assert run_env["AZURE_FOUNDRY_BASE_URL"] == "https://endpoint.invalid/openai/v1/"
    assert run_env[row.api_key_env] == "test-key" and "OTHER_API_KEY" not in run_env
    assert common.connection_ready(row)
    monkeypatch.setattr(common, "ROOT", tmp_path)
    monkeypatch.delenv("AZURE_FOUNDRY_BASE_URL")
    assert not common.connection_ready(row)                                                # a key alone is not enough
    (tmp_path / ".env").write_text("AZURE_FOUNDRY_BASE_URL=https://from-file.invalid/v1/\n")
    assert common.connection_ready(row)
    assert common.env_for_run(row, "test-key")["AZURE_FOUNDRY_BASE_URL"] == "https://from-file.invalid/v1/"


# ---------------------------------------------------------------- New run

def test_new_run_creates_a_project_from_a_free_name(env, monkeypatch):
    at = ok(page("1_New_run.py", True, monkeypatch))
    at.radio(key="project_mode").set_value("Create a new project").run()
    assert "Download example vocabulary (CSV)" in downloads(at)
    assert "See example vocabulary & what each element means" in labels(at)
    assert at.radio(key="new_bmode_0").options == BLOCK_MODES
    assert at.radio(key="new_bmode_0").value == BLOCK_MODES[0]                  # whole building by default
    at.button(key="new_go_0").click().run()                                     # no name: nothing made
    assert "Enter a project name." in texts(at.error)
    assert sorted(p.name for p in env["packs"].iterdir()) == ["_company_acme"]

    at.text_input(key="new_title_0").set_value("Office Building HVAC")
    at.radio(key="new_bmode_0").set_value(BLOCK_MODES[3]).run()
    at.button(key="new_go_0").click().run()                                     # mode 3 needs its file
    assert "upload the template" in texts(at.error)

    at.file_uploader(key="new_cat_0").set_value(("catalogue.csv", b"name,unit\nDuct,m,extra\n", "text/csv"))
    at.file_uploader(key="new_btpl_0").set_value(
        ("blocks.csv", b"discipline,tab,block\nIV,1st floor,Shops\nIV,Roof,Roof\n", "text/csv"))
    at.run()
    at.button(key="new_go_0").click().run()                                     # a bad catalogue: nothing kept
    assert "Company vocabulary (catalogue.csv)" in texts(at.error) and "Nothing was saved" in texts(at.caption)
    assert sorted(p.name for p in env["packs"].iterdir()) == ["_company_acme"]
    assert not (env["tmp"] / "data" / "office_building_hvac").exists()

    at.file_uploader(key="new_cat_0").set_value(("catalogue.csv", CATALOGUE, "text/csv"))
    at.text_area(key="new_rules_0").set_value("- Leave out underground sewers.")
    at.file_uploader(key="new_docs_0").set_value([("spec.txt", b"work description", "text/plain")])
    at.run()
    at.button(key="new_go_0").click().run()                                     # the same name, fixed upload
    ok(at)
    d = env["packs"] / "office_building_hvac"
    assert (d / "project.yaml").exists() and at.session_state["pack"] == "office_building_hvac"
    assert json.loads((d / "template.json").read_text()) == {"IV": {"1st floor": ["IV | 1st floor | Shops"],
                                                                     "Roof": ["IV | Roof | Roof"]}}
    assert (d / "PROJECT_RULES.md").read_text() == "- Leave out underground sewers.\n"
    assert (d / "documents" / "spec.txt").read_text() == "work description"
    assert at.radio(key="project_mode").value == "Open an existing project"
    assert at.selectbox[0].value == "office_building_hvac" and "Office Building HVAC" in at.selectbox[0].options
    assert "Created Office Building HVAC" in texts(at.success)


def test_new_run_copy_adds_rules_above_the_conventions(env, monkeypatch):
    pt = env["pack_tools"]
    src, _ = pt.create_pack_atomic("Old School", rules_text="- Old rule.")
    (env["packs"] / src / "CONVENTIONS.md").write_text("- A stated convention.\n")
    at = ok(page("1_New_run.py", True, monkeypatch, project_mode="Create a new project"))
    at.text_input(key="new_title_0").set_value("New School")
    at.selectbox(key="new_base_0").set_value(src)
    at.text_area(key="new_rules_0").set_value("- New rule.")
    at.file_uploader(key="new_rfile_0").set_value(("more.md", b"- Rule from a file.", "text/markdown"))
    at.radio(key="new_bmode_0").set_value(BLOCK_MODES[2])
    at.run()
    at.text_area(key="new_btext_0").set_value("One tab per floor.")
    at.button(key="new_go_0").click().run()
    ok(at)
    d = env["packs"] / "new_school"
    assert (d / "PROJECT_RULES.md").read_text() == "- Old rule.\n\n- New rule.\n\n- Rule from a file.\n"
    assert (d / "CONVENTIONS.md").read_text() == (env["packs"] / src / "CONVENTIONS.md").read_text()
    assert (d / "BLOCK_INSTRUCTIONS.md").read_text().strip() == "One tab per floor."


def test_new_run_existing_project_rules_models_and_start(env, monkeypatch):
    pt = env["pack_tools"]
    name, _ = pt.create_pack_atomic("School", rules_text="- A rule.")
    at = ok(page("1_New_run.py", True, monkeypatch, pack=name))
    heads = [h.value for h in at.header]
    assert heads == ["1. Project", "2. Building models (IFC)", "3. Rules & conventions", "4. Run takeoff",
                     "5. Progress & run history"]
    assert {"Edit project files (vocabulary, blocks, documents)", "Or use an IFC path already on this server",
            "How rules split into statements", "See examples of rules you can write",
            "Advanced settings (technical)", "Developer / Admin run options"} <= set(labels(at))
    assert any(lbl.startswith("Preview current ") and lbl.endswith(" vocabulary items") for lbl in labels(at))
    assert [t.label for t in at.text_area] == ["Rules & conventions"]           # one box, no second one
    assert at.slider[0].value == 8
    assert next(n for n in at.number_input if n.label == "Turn budget per agent").value == 350
    assert "MEP model: missing" in texts(at.markdown)
    start = next(b for b in at.button if b.label == "Start takeoff")
    assert start.disabled                                                       # no MEP IFC yet

    rules = at.text_area[0]
    rules.set_value(rules.value.replace("- A rule.", "- A changed rule."))
    at.file_uploader(key=f"rules_file_{name}_0").set_value(("extra.txt", b"- Appended rule.", "text/plain"))
    at.run()
    next(b for b in at.button if b.label == "Save rules").click().run()
    ok(at)
    text = (env["packs"] / name / "PROJECT_RULES.md").read_text()
    assert "- A changed rule.\n\n- Appended rule.\n" in text
    assert "<!-- conventions" not in text and "Rules saved." in texts(at.success)

    at.file_uploader(key=f"mep_ifc_{name}").set_value(("house.ifc", b"ISO-10303-21;", "application/octet-stream"))
    at.run()
    next(b for b in at.button if b.label == "Save building models").click().run()
    ok(at)
    assert (env["data"] / name / "model" / "house.ifc").exists()
    assert "MEP model: house.ifc" in texts(at.markdown)
    tag = at.text_input(key="run_tag").value
    assert tag.startswith("run_")
    next(b for b in at.button if b.label == "Start takeoff").click().run()
    ok(at)
    assert env["started"] == [(name, tag, ["--parallel", "8", "--max-turns", "350"])]
    assert "Started the takeoff" in texts(at.success)
    assert "Technical details & live log" in labels(at) and "Reading the model" in texts(at.markdown)


def test_new_run_edit_blocks_and_open_results(env, monkeypatch):
    rd = finished_run(env)
    pack = rd.parent.name
    at = ok(page("1_New_run.py", True, monkeypatch, pack=pack, active_run=(pack, rd.name)))
    assert "Ready" in texts(at.markdown) and "2 lines" in texts(at.caption)
    assert any(b.label == "Open E-BOM" for b in at.button)
    assert "Runs of other projects" not in labels(at)
    at.radio(key=f"edit_bmode_{pack}_0").set_value(BLOCK_MODES[3]).run()
    at.file_uploader(key=f"edit_btpl_{pack}_0").set_value(("b.csv", b"discipline,tab,block\nIV,Roof,Roof\n", "text/csv"))
    at.run()
    next(b for b in at.button if b.label == "Save floors & blocks").click().run()
    ok(at)
    assert json.loads((env["packs"] / pack / "template.json").read_text()) == {"IV": {"Roof": ["IV | Roof | Roof"]}}
    assert "Floors & blocks: 1 blocks." in texts(at.success)
    assert at.radio(key=f"edit_bmode_{pack}_1").value == BLOCK_MODES[3]


def test_new_run_blank_project_is_clean_and_shows_only_its_own_runs(env, monkeypatch):
    """A blank project next to a project with a finished run: no template text in the rules box, and step 5 shows
    its own (none) runs, the other project's run only in a collapsed expander."""
    rd = finished_run(env)
    at = ok(page("1_New_run.py", True, monkeypatch, project_mode="Create a new project", active_run=(rd.parent.name,
                                                                                                    rd.name)))
    at.text_input(key="new_title_0").set_value("Blank Clean")
    at.button(key="new_go_0").click().run()
    ok(at)
    assert at.session_state["pack"] == "blank_clean"
    assert at.text_area(key="rules_blank_clean_0").value == ""
    assert "Keep the `<!-- conventions" not in texts(at.caption)
    assert "No takeoff started for this project yet." in texts(at.caption)
    assert not any(b.label == "Open E-BOM" for b in at.button)
    ex = next(e for e in at.expander if e.label == "Runs of other projects")
    assert not ex.proto.expanded and "School Ä: Run of" in texts(ex.markdown) and "finished" in texts(ex.markdown)


def test_new_run_project_switches_stick(env, monkeypatch):
    """Every pick in the Project box holds, not only every other one (an index= that followed the last pick made a
    new widget, which came back with its default)."""
    names = [env["pack_tools"].create_pack_atomic(t)[0] for t in ("Alpha", "Beta", "Gamma")]
    at = ok(page("1_New_run.py", True, monkeypatch))
    for name in (names[1], names[2], names[0], names[2]):
        at.selectbox[0].set_value(name).run()                                  # the Project box
        ok(at)
        assert at.selectbox[0].value == name and at.session_state["pack"] == name
        assert at.text_area[0].key == f"rules_{name}_0"


def test_new_run_whole_building_then_switch_block_modes(env, monkeypatch):
    at = ok(page("1_New_run.py", True, monkeypatch, project_mode="Create a new project"))
    at.text_input(key="new_title_0").set_value("Whole Site")
    at.radio(key="new_bmode_0").set_value(BLOCK_MODES[0])
    at.button(key="new_go_0").click().run()
    ok(at)
    pack = "whole_site"
    d = env["packs"] / pack
    load = lambda: yaml.safe_load((d / "project.yaml").read_text())  # noqa: E731
    assert load()["template_mode"] == "whole_building" and not (d / "BLOCK_INSTRUCTIONS.md").exists()
    assert "template: whole_building" in texts(at.success)
    assert "Floors & blocks: whole building (one section per discipline)" in texts(at.markdown)
    assert at.radio(key=f"edit_bmode_{pack}_0").value == BLOCK_MODES[0]
    at.radio(key=f"edit_bmode_{pack}_0").set_value(BLOCK_MODES[1]).run()          # to automatic by floor
    next(b for b in at.button if b.label == "Save floors & blocks").click().run()
    ok(at)
    assert load()["template_mode"] == "auto" and "Floors & blocks: auto" in texts(at.success)
    assert "Floors & blocks: automatic by floor from the IFC model" in texts(at.markdown)
    at.radio(key=f"edit_bmode_{pack}_1").set_value(BLOCK_MODES[2]).run()          # to a description
    at.text_area(key=f"edit_btext_{pack}_1").set_value("One tab per floor.")
    next(b for b in at.button if b.label == "Save floors & blocks").click().run()
    ok(at)
    assert load()["template_mode"] == "from_instructions" and (d / "BLOCK_INSTRUCTIONS.md").exists()
    at.radio(key=f"edit_bmode_{pack}_2").set_value(BLOCK_MODES[0]).run()          # back to the whole building
    next(b for b in at.button if b.label == "Save floors & blocks").click().run()
    ok(at)
    cfg = load()
    assert cfg["template_mode"] == "whole_building" and "block_instructions" not in cfg["inputs"]
    assert not (d / "BLOCK_INSTRUCTIONS.md").exists()
    assert at.radio(key=f"edit_bmode_{pack}_3").value == BLOCK_MODES[0]


# ---------------------------------------------------------------- Projects, Company settings

def test_projects_new_project_needs_only_a_name_and_the_model(env, monkeypatch):
    at = ok(page("9_Projects.py", False, monkeypatch, company="acme", user="tester"))
    assert at.radio(key="np_bmode_0").value == BLOCK_MODES[0]
    at.button(key="np_go_0").click().run()
    assert "Add a project name and the MEP model." in texts(at.error)
    at.text_input(key="np_name_0").set_value("Block Ä")
    at.file_uploader(key="np_mep_0").set_value(("mep.ifc", b"ISO-10303-21;", "application/octet-stream"))
    at.file_uploader(key="np_docs_0").set_value([("spec.txt", b"work", "text/plain")])
    at.file_uploader(key="np_rfile_0").set_value(("more.txt", b"- Rule from a file.", "text/plain"))
    at.run()
    at.button(key="np_go_0").click().run()
    ok(at)
    name = "acme_block_a"
    d = env["packs"] / name
    assert (env["data"] / name / "model" / "mep.ifc").exists()
    rules = (d / "PROJECT_RULES.md").read_text()
    assert rules.rstrip().endswith("- Rule from a file.") and "<!-- conventions" not in rules
    assert (d / "CONVENTIONS.md").read_text() == (env["packs"] / "_company_acme" / "CONVENTIONS.md").read_text()
    assert env["started"][0][0] == name and env["logins"].granted("acme") == [(name, env["started"][0][1])]
    assert "Started: Block Ä." in texts(at.success) and at.text_input(key="np_name_1").value == ""
    assert not [p for p in env["data"].iterdir() if p.name.startswith("mep_new_")]      # upload folder removed
    cfg = yaml.safe_load((d / "project.yaml").read_text())                             # whole building by default
    assert cfg["template_mode"] == "whole_building" and "block_instructions" not in cfg["inputs"]


def test_projects_automatic_by_floor(env, monkeypatch):
    at = ok(page("9_Projects.py", False, monkeypatch, company="acme", user="tester"))
    at.text_input(key="np_name_0").set_value("Office")
    at.file_uploader(key="np_mep_0").set_value(("mep.ifc", b"x", "application/octet-stream"))
    at.radio(key="np_bmode_0").set_value(BLOCK_MODES[1]).run()
    at.button(key="np_go_0").click().run()
    ok(at)
    assert yaml.safe_load((env["packs"] / "acme_office" / "project.yaml").read_text())["template_mode"] == "auto"


def test_projects_block_upload_mode_requires_a_file(env, monkeypatch):
    at = ok(page("9_Projects.py", False, monkeypatch, company="acme", user="tester"))
    at.text_input(key="np_name_0").set_value("School")
    at.file_uploader(key="np_mep_0").set_value(("mep.ifc", b"x", "application/octet-stream"))
    at.radio(key="np_bmode_0").set_value(BLOCK_MODES[3]).run()
    at.button(key="np_go_0").click().run()
    assert "Add the blank E-BOM workbook or the list of floors and blocks" in texts(at.error)
    assert sorted(p.name for p in env["packs"].iterdir()) == ["_company_acme"] and not env["started"]


def test_company_settings_one_rules_box(env, monkeypatch):
    base = env["packs"] / "_company_acme"
    conv = (base / "CONVENTIONS.md").read_text()
    at = ok(page("11_Company_settings.py", False, monkeypatch, company="acme", user="tester"))
    assert [h.value for h in at.header] == ["Company / contractor vocabulary (your E-BOM product names)",
                                            "Company rules & conventions"]
    assert "Download example vocabulary (CSV)" in downloads(at)
    assert "See example vocabulary & what each element means" in labels(at)
    assert len(at.text_area) == 1 and "<!-- conventions: CONVENTIONS.md" in at.text_area[0].value
    at.text_area[0].set_value(at.text_area[0].value.replace("## Disciplines", "## Trades"))
    at.file_uploader[1].set_value(("extra.md", b"- Extra rule.", "text/markdown"))
    at.run()
    next(b for b in at.button if b.label == "Save rules & conventions").click().run()
    ok(at)
    rules = (base / "PROJECT_RULES.md").read_text()
    assert "## Trades" in rules and rules.rstrip().endswith("- Extra rule.")
    assert (base / "CONVENTIONS.md").read_text() == conv and "Saved." in texts(at.success)


# ---------------------------------------------------------------- E-BOM, Results

def test_ebom_orders_tabs_by_the_run_template_and_explains(env, monkeypatch):
    finished_run(env)
    at = ok(page("10_EBOM.py", False, monkeypatch, company="acme", user="tester"))
    assert "How your rules & blocks were interpreted" in labels(at)
    tab = next(s for s in at.selectbox if s.label == "Tab")
    assert tab.options == ["Roof", "1st floor"]
    shown = texts(at.markdown) + texts(at.caption)
    assert "2 blocks in 2 tabs" in shown and "shafts merged into their floor" in shown
    assert "insulation left to the agents" in shown


@pytest.mark.parametrize("full", [True, False], ids=["full_app", "tester"])
def test_results_orders_tabs_by_the_run_template_and_explains(env, monkeypatch, full):
    rd = finished_run(env)
    at = ok(page("3_Results.py", full, monkeypatch, company="acme", results_run=(rd.parent.name, rd.name)))
    assert "How your rules & blocks were interpreted" in labels(at)
    tab = next(s for s in at.selectbox if s.label == "Tab")
    assert tab.options == ["all tabs", "Roof", "1st floor"]
    assert any(e.label.startswith("IV | Roof | Roof") for e in at.expander)


def test_no_interpretation_without_runtime_files(env, monkeypatch):
    rd = finished_run(env)
    for f in ("generated_template.json", "compiled_rules.json"):
        (rd / f).unlink()
    at = ok(page("10_EBOM.py", False, monkeypatch, company="acme", user="tester"))
    assert "How your rules & blocks were interpreted" not in labels(at)


def test_pack_label_reads_title_not_name(env, monkeypatch):
    common = env["common"]
    name, _ = env["pack_tools"].create_pack_atomic("Block Ö")
    assert common.pack_label(name) == "Block Ö"
    (env["packs"] / "bare").mkdir()
    (env["packs"] / "bare" / "project.yaml").write_text('name: "a long description"\nmodel: bare\n')
    assert common.pack_label("bare") == "bare" and common.pack_label("missing") == "missing"
    names = env["tmp"] / "names.yaml"
    names.write_text("bare: Building A\n")
    monkeypatch.setattr(common, "LABELS", names)
    assert common.pack_label("bare") == "Building A"                           # display_names.yaml first


# ---------------------------------------------------------------- run history, resume, fix in plain words, revisions

LINES_R2 = ("block,designation,unit,measured,billed,sources,elements,classes\n"
            "IV | 1st floor | Shops,Spiral duct 100,m,4.2,9,model,3,IfcDuctSegment\n"
            "IV | Roof | Roof,Duct bend 100 90,kpl,2,2,derived,2,IfcDuctFitting\n")
PLAN = {"scope": "classes", "classes": ["IfcDuctSegment"], "recompile_rules": True, "reconcile": True,
        "suggested_rule": "Round spiral ducts up to 5 m sticks.",
        "per_agent_notes": {"IfcDuctSegment": "Use 5 m sticks for spiral ducts."},
        "explanation": "Only the duct segments run again, with your note.", "warnings": ["Sticks are a guess."]}


def stopped_run(env, pack: str = "acme_school", tag: str = "run_0") -> Path:
    """A run that stopped midway: location done, one of two element types saved, no process, no join."""
    rd = env["runs"] / pack / tag
    for d, final in ((rd / "location", "location.csv"), (rd / "classes" / "IfcDuctSegment", "elements.csv")):
        (d / "final").mkdir(parents=True)
        (d / "final" / final).write_text("x\n")
        (d / "run_meta.json").write_text(json.dumps({"status": "submitted"}))
    (rd / "classes" / "IfcDuctFitting").mkdir()
    (rd / "app_status.json").write_text(json.dumps({"stage": "agents", "started": "2026-11-29T09:00:00"}))
    (rd / "app_run.log").write_text("agents\n")
    env["logins"].grant("acme", pack, tag)
    return rd


def revision_run(env, parent: Path, lines: str = LINES_R2, feedback: str = "Ducts to 5 m sticks") -> Path:
    rd = parent.parent / f"{parent.name}_r2"
    (rd / "join").mkdir(parents=True)
    (rd / "join" / "summary.json").write_text(json.dumps({"lines": 2, "metres_billed": 9, "pieces": 2}))
    (rd / "join" / "building_lines.csv").write_text(lines)
    (rd / "app_status.json").write_text(json.dumps({"stage": "done", "started": "2026-12-01T10:15:00"}))
    (rd / "run_info.json").write_text(json.dumps({"revision": 2, "parent_tag": parent.name, "scope": "join_only",
                                                  "feedback": feedback}))
    env["logins"].grant("acme", parent.parent.name, rd.name)
    return rd


@pytest.fixture
def fakes(env, monkeypatch):
    """Stand-ins for the model call (plan_rerun), the resume launch and page switches: what they were given."""
    from ifc_lca.mep import runtime_setup

    seen = {"plans": [], "resumed": [], "switched": []}

    def plan_rerun(project, run_dir, feedback_text, marked_comments=None, chat_fn=None):
        seen["plans"].append({"run": run_dir.name, "feedback": feedback_text, "marked": marked_comments,
                              "provider": os.environ.get("EI_PROVIDER")})
        return json.loads(json.dumps(PLAN))

    monkeypatch.setattr(runtime_setup, "plan_rerun", plan_rerun)
    monkeypatch.setattr(env["common"], "start_resume", lambda pack, tag, args=None: seen["resumed"].append((pack, tag)))
    monkeypatch.setattr(env["common"].st, "switch_page", lambda p: seen["switched"].append(p))
    return seen


def boxes(at: AppTest) -> str:
    return texts(at.markdown) + " | " + texts(at.caption)


def test_new_run_history_shows_ready_stopped_and_revisions_and_resumes(env, monkeypatch, fakes):
    rd = finished_run(env)
    stopped_run(env)
    revision_run(env, rd)
    at = ok(page("1_New_run.py", True, monkeypatch, pack="acme_school"))
    assert "5. Progress & run history" in [h.value for h in at.header]
    shown = boxes(at)
    assert shown.count("**Rev 1**") == 2 and "**Rev 2**" in shown and 'from Rev 1: "Ducts to 5 m sticks"' in shown
    assert "Ready" in shown and "Stopped midway" in shown and "1 of 2 element types saved" in shown
    assert "2 lines · 9 m · 2 pcs" in shown
    assert [b.label for b in at.button if b.key and b.key.startswith("nr_")].count("Open E-BOM") == 2
    assert "Technical details & live log" in labels(at)
    next(b for b in at.button if b.label == "Resume from checkpoint").click().run()
    ok(at)
    assert fakes["resumed"] == [("acme_school", "run_0")] and at.session_state["active_run"] == ("acme_school", "run_0")


def test_projects_history_lists_every_revision_and_resumes(env, monkeypatch, fakes):
    rd = finished_run(env)
    stopped_run(env)
    revision_run(env, rd)
    at = ok(page("9_Projects.py", False, monkeypatch, company="acme", user="tester"))
    assert "School Ä" in [s.value for s in at.subheader]
    shown = boxes(at)
    assert "**Rev 2**" in shown and shown.count("**Rev 1**") == 2 and "Stopped midway" in shown
    next(b for b in at.button if b.label == "Open E-BOM" and b.key.endswith("run_1_r2_open")).click().run()
    assert fakes["switched"] == ["pages/10_EBOM.py"] and at.session_state["results_run"] == ("acme_school", "run_1_r2")
    next(b for b in at.button if b.label == "Resume from checkpoint").click().run()
    ok(at)
    assert fakes["resumed"] == [("acme_school", "run_0")]


def test_resume_refusal_is_shown(env, monkeypatch, fakes):
    stopped_run(env)
    finished_run(env)

    def refuse(pack, tag, args=None):
        raise ValueError("This run is still running.")

    monkeypatch.setattr(env["common"], "start_resume", refuse)
    at = ok(page("9_Projects.py", False, monkeypatch, company="acme", user="tester"))
    next(b for b in at.button if b.label == "Resume from checkpoint").click().run()
    ok(at)
    assert "This run is still running." in texts(at.error) and "active_run" not in at.session_state


def _plan_and_apply(at: AppTest, fakes, pack: str, tag: str) -> AppTest:
    at.text_area(key=f"fix_text_{pack}_{tag}").set_value("Spiral ducts should round to 5 m sticks.")
    at.button(key=f"fix_go_{pack}_{tag}").click().run()
    ok(at)
    assert fakes["plans"][-1]["feedback"] == "Spiral ducts should round to 5 m sticks."
    assert "Proposed update plan (Rev 1 → Rev 2)" in texts(at.markdown)
    diagram = at.code[-1].value
    assert "REUSED" in diagram and "WILL RUN" in diagram and "Re-run Duct segment with feedback" in diagram
    assert "Instructions for *Duct segment*: Use 5 m sticks for spiral ducts." in texts(at.markdown)
    assert "Sticks are a guess." in texts(at.warning)
    assert at.checkbox(key=f"fix_save_{pack}_{tag}").value is True                # a suggested rule: saved by default
    assert at.text_input(key=f"fix_rule_{pack}_{tag}").value == PLAN["suggested_rule"]
    next(b for b in at.button if b.label == "Apply fix (start Rev 2)").click().run()
    return ok(at)


def test_results_fix_plans_then_applies_a_revision(env, monkeypatch, fakes):
    rd = finished_run(env)
    pack = rd.parent.name
    at = ok(page("3_Results.py", True, monkeypatch, results_run=(pack, rd.name)))
    assert "Fix or improve this E-BOM (natural language)" in [s.value for s in at.subheader]
    assert not env["started"]
    before = os.environ.get("EI_PROVIDER")
    at = _plan_and_apply(at, fakes, pack, rd.name)
    assert fakes["plans"][0]["provider"] == "azure_ds_v4_flash_thinking" and os.environ.get("EI_PROVIDER") == before
    new = env["runs"] / pack / "run_1_r2"
    info = json.loads((new / "run_info.json").read_text())
    assert info["parent_tag"] == "run_1" and info["revision"] == 2 and info["classes"] == ["IfcDuctSegment"]
    fb = new / "rerun_feedback.json"
    assert env["started"] == [(pack, "run_1_r2", ["--stage", "classes", "--classes", "IfcDuctSegment",
                                                  "--feedback-file", str(fb), "--parallel", "8", "--max-turns", "350",
                                                  "--reconcile-after", "--recompile-rules"])]
    assert json.loads(fb.read_text())["per_agent"] == PLAN["per_agent_notes"]
    assert (env["packs"] / pack / "PROJECT_RULES.md").read_text().rstrip().endswith(PLAN["suggested_rule"])
    assert fakes["switched"] == ["pages/1_New_run.py"]
    assert at.session_state["active_run"] == (pack, "run_1_r2") and f"fix_plan_{pack}_run_1" not in at.session_state
    assert (rd / "join" / "building_lines.csv").read_text() == LINES                  # the parent remains as it was
    assert env["logins"].granted("acme") == [(pack, "run_1")]                         # full app: no company grant


def test_ebom_fix_uses_marked_rows_adjusts_scope_and_grants_the_revision(env, monkeypatch, fakes):
    rd = finished_run(env)
    pack = rd.parent.name
    key = env["projects"].line_key("IV | Roof | Roof", "Duct bend 100 90", "kpl")
    (rd / "tester_comments.json").write_text(json.dumps({key: {"check": "wrong", "comment": "wrong angle"}}))
    at = ok(page("10_EBOM.py", False, monkeypatch, company="acme", user="tester"))
    assert "1 E-BOM item(s) marked wrong or commented — automatically included as context" in texts(at.info)
    assert at.checkbox(key=f"fix_inc_{pack}_run_1").value is True
    at.button(key=f"fix_go_{pack}_run_1").click().run()                             # no text: the marked rows speak
    ok(at)
    got = fakes["plans"][-1]
    assert got["marked"][0]["designation"] == "Duct bend 100 90" and "wrong angle" in got["feedback"]
    at.selectbox(key=f"fix_scope_{pack}_run_1").set_value("join_only").run()          # adjust: no agent runs
    ok(at)
    assert "Re-run Duct segment" not in at.code[-1].value and "Python rebuild of the lines" in at.code[-1].value
    at.checkbox(key=f"fix_save_{pack}_run_1").uncheck().run()
    rules_before = (env["packs"] / pack / "PROJECT_RULES.md").read_text()
    next(b for b in at.button if b.label == "Apply fix (start Rev 2)").click().run()
    ok(at)
    assert env["started"] == [(pack, "run_1_r2", ["--stage", "join", "--recompile-rules"])]   # the plan recompiles
    assert (env["packs"] / pack / "PROJECT_RULES.md").read_text() == rules_before            # no rule saved
    assert (pack, "run_1_r2") in env["logins"].granted("acme")
    assert fakes["switched"] == ["pages/9_Projects.py"]
    assert "Started Rev 2" in at.session_state["_flash_projects"]


def test_fix_that_changes_a_rule_replaces_it(env, monkeypatch, fakes):
    rd = finished_run(env)
    pack = rd.parent.name
    rules = env["packs"] / pack / "PROJECT_RULES.md"
    rules.write_text("Round spiral ducts up to 3 m sticks. Leave out sewers.\n")
    PLAN_R = {**PLAN, "scope": "join_only", "classes": [], "replaces_rule": "Round spiral ducts up to 3 m sticks."}
    from ifc_lca.mep import runtime_setup
    monkeypatch.setattr(runtime_setup, "plan_rerun", lambda *a, **k: json.loads(json.dumps(PLAN_R)))
    at = ok(page("3_Results.py", True, monkeypatch, results_run=(pack, rd.name)))
    at.text_area(key=f"fix_text_{pack}_run_1").set_value("Ducts to 5 m sticks, not 3 m.")
    at.button(key=f"fix_go_{pack}_run_1").click().run()
    ok(at)
    assert 'It takes the place of the current rule: "Round spiral ducts up to 3 m sticks."' in texts(at.caption)
    next(b for b in at.button if b.label == "Apply fix (start Rev 2)").click().run()
    ok(at)
    assert rules.read_text() == "Round spiral ducts up to 5 m sticks. Leave out sewers.\n"     # not both sticks
    assert env["started"] == [(pack, "run_1_r2", ["--stage", "join", "--recompile-rules"])]


def test_fix_cancel_and_no_key(env, monkeypatch, fakes):
    rd = finished_run(env)
    pack = rd.parent.name
    at = ok(page("10_EBOM.py", False, monkeypatch, company="acme", user="tester"))
    at.button(key=f"fix_go_{pack}_run_1").click().run()                             # nothing to plan from
    assert "Describe what needs fixing first." in texts(at.error) and not fakes["plans"]
    at.text_area(key=f"fix_text_{pack}_run_1").set_value("More bends.")
    at.button(key=f"fix_go_{pack}_run_1").click().run()
    at.button(key=f"fix_cancel_{pack}_run_1").click().run()
    ok(at)
    assert f"fix_plan_{pack}_run_1" not in at.session_state and not env["started"]
    monkeypatch.setattr(env["common"], "run_key", lambda row: "")
    at = ok(page("10_EBOM.py", False, monkeypatch, company="acme", user="tester"))
    assert at.button(key=f"fix_go_{pack}_run_1").disabled
    assert "model connection is not set up" in texts(at.caption)


@pytest.mark.parametrize("full", [True, False], ids=["full_app", "tester"])
def test_revision_diff_and_caption(env, monkeypatch, full):
    rd = finished_run(env)
    r2 = revision_run(env, rd)
    page_name = "3_Results.py" if full else "10_EBOM.py"
    at = ok(page(page_name, full, monkeypatch, company="acme", user="tester", results_run=(rd.parent.name, r2.name)))
    assert any(x.startswith('Rev 2 · created from Rev 1 (Run of ') and x.endswith('): "Ducts to 5 m sticks"')
               for x in (str(c.value) for c in at.caption))
    ex = next(e for e in at.expander if e.label == "What changed vs Rev 1")
    assert ex.proto.expanded
    assert {m.label: m.value for m in ex.metric} == {"Lines changed": "1", "Net m": "+3.0", "Net pcs": "+0"}
    t = ex.dataframe[0].value
    assert t[["designation", "billed_before", "billed_after", "change"]].values.tolist() == [
        ["Spiral duct 100", 6.0, 9.0, 3.0]]


def test_revision_diff_without_changes(env, monkeypatch):
    rd = finished_run(env)
    r2 = revision_run(env, rd, lines=LINES)
    at = ok(page("10_EBOM.py", False, monkeypatch, company="acme", user="tester", results_run=(rd.parent.name, r2.name)))
    ex = next(e for e in at.expander if e.label == "What changed vs Rev 1")
    assert "No billed quantities changed vs the previous revision." in texts(ex.caption)
    assert at.selectbox[0].value == (rd.parent.name, r2.name) and "Rev 2 · Run of" in at.selectbox[0].format_func(
        at.selectbox[0].value)


def test_revision_args_every_scope(env):
    c, fb = env["common"], Path("/x/fb.json")
    assert c.revision_args({"scope": "join_only"}, fb, False) == ["--stage", "join"]
    assert c.revision_args({"scope": "location"}, fb, True, 4, 100) == [
        "--stage", "location", "--feedback-file", "/x/fb.json", "--parallel", "4", "--max-turns", "100",
        "--recompile-rules"]
    assert c.revision_args({"scope": "classes", "classes": ["IfcA", "IfcB"], "reconcile": False}, fb, False) == [
        "--stage", "classes", "--classes", "IfcA", "IfcB", "--feedback-file", "/x/fb.json", "--parallel", "8",
        "--max-turns", "350"]
    assert c.revision_args({"scope": "full"}, fb, True) == ["--parallel", "8", "--max-turns", "350"]


def test_with_provider_env_puts_the_environment_back(env, monkeypatch):
    c = env["common"]
    row = c.run_row()
    monkeypatch.setenv("EI_PROVIDER", "before")
    monkeypatch.delenv(row.api_key_env, raising=False)
    seen = c._with_provider_env(lambda: (os.environ["EI_PROVIDER"], os.environ[row.api_key_env]))
    assert seen == (row.name, "test-key")
    assert os.environ["EI_PROVIDER"] == "before" and row.api_key_env not in os.environ
    with pytest.raises(RuntimeError):
        c._with_provider_env(lambda: (_ for _ in ()).throw(RuntimeError("boom")))
    assert os.environ["EI_PROVIDER"] == "before" and row.api_key_env not in os.environ


def test_start_resume_appends_the_log_and_keeps_the_start(env, monkeypatch):
    c = env["common"]
    rd = stopped_run(env)
    (rd / "app_launch.json").write_text(json.dumps({"pid": 2 ** 22 + 7, "started": "2026-11-29T09:00:00"}))
    calls = []

    class Proc:
        pid = 4242

    def popen(cmd, **kw):
        calls.append((cmd, kw["env"]))
        return Proc()

    monkeypatch.setattr(c.subprocess, "Popen", popen)
    assert c.start_resume("acme_school", "run_0") == 4242
    cmd, run_env = calls[0]
    assert cmd[-4:] == ["acme_school", "--tag", "run_0", "--resume"] and run_env["EI_PROVIDER"] == c.RUN_ROW
    log = (rd / "app_run.log").read_text()
    assert log.startswith("agents\n") and "--- resumed " in log
    launch = json.loads((rd / "app_launch.json").read_text())
    assert launch["pid"] == 4242 and launch["started"] == "2026-11-29T09:00:00" and len(launch["resumed"]) == 1
    with pytest.raises(ValueError, match="finished"):
        c.start_resume("acme_school", finished_run(env).name)


# ---------------------------------------------------------------- menu, progress, duration, vocabulary (2026-12-01)

TESTER_MENU = [("pages/9_Projects.py", "Projects"), ("pages/10_EBOM.py", "E-BOM"),
               ("pages/11_Company_settings.py", "Company settings"), ("pages/5_Feedback.py", "Tell us what you think")]
FULL_MENU = [("pages/1_New_run.py", "New project & run"), ("pages/3_Results.py", "E-BOM & Results"),
             ("pages/7_Workspace.py", "Interactive Workspace"), ("pages/11_Company_settings.py", "Company settings"),
             ("pages/5_Feedback.py", "Tell us what you think")]


@pytest.mark.parametrize("full, dev", [(False, False), (True, False), (False, True), (True, True)],
                         ids=["tester", "full_app", "tester_dev", "full_app_dev"])
def test_menu_one_working_set_and_dev_pages_on_request(env, monkeypatch, full, dev):
    """One clean menu per version; the full app shows the tester pages only with MEP_DEV_PAGES=1, and every page the
    menu lists is there. Home.py renders it."""
    common = env["common"]
    for var, on in (("MEP_FULL_APP", full), ("MEP_DEV_PAGES", dev)):
        monkeypatch.setenv(var, "1") if on else monkeypatch.delenv(var, raising=False)
    menu = common.nav_pages()
    flat = [p for pages in menu.values() for p in pages]
    assert flat[:5 if full else 4] == (FULL_MENU if full else TESTER_MENU)
    files = [f for f, _ in flat]
    assert len(files) == len(set(files))
    assert not [f for f in files if not (APP / f).exists()]
    assert set(files) <= {f"pages/{p.name}" for p in (APP / "pages").glob("*.py")}
    assert ("pages/9_Projects.py" in files) == (not full or dev)
    assert ok(AppTest.from_file(str(APP / "Home.py"), default_timeout=60).run())


class _Box:
    def __init__(self):
        self.out = []

    def markdown(self, x):
        self.out.append(str(x))

    caption = warning = markdown

    def progress(self, x):
        self.out.append(f"bar {x}")


def test_progress_shows_milestones_and_time_running_never_time_left(env):
    box = _Box()
    env["common"].show_progress({"step": 2, "fraction": 0.6, "done": 12, "total": 17, "elapsed": 840,
                                 "eta": (300, 600), "activity": ["IfcPipeFitting"], "activity_age": 5}, box)
    assert "▶ Counting by type (12 / 17 component types done)" in box.out and "✓ Reading the model" in box.out
    assert "Running for 14 min." in box.out and "bar 0.6" in box.out
    assert not [x for x in box.out if "left" in x or "about" in x]


@pytest.mark.parametrize("name, full", [("9_Projects.py", False), ("1_New_run.py", True), ("10_EBOM.py", False),
                                        ("3_Results.py", True)])
def test_finished_runs_show_how_long_they_took(env, monkeypatch, name, full):
    rd = finished_run(env)
    (rd / "app_status.json").write_text(json.dumps({"stage": "done", "started": "2026-11-30T10:00:00",
                                                    "finished": "2026-11-30T11:13:08"}))
    at = ok(page(name, full, monkeypatch, company="acme", user="tester", pack="acme_school",
                 results_run=("acme_school", "run_1")))
    assert "**Completed in 1 h 13 min**" in texts(at.markdown)


def test_review_adds_a_missing_family_to_the_vocabulary(env, monkeypatch):
    rd = finished_run(env)
    (rd / "join" / "review.json").write_text(json.dumps([
        {"stage": "IfcPipeFitting", "where": "elements", "members": 1894, "kind": "unsettled",
         "what": "not billed, for review: no_pipe_fitting_catalogue"},
        {"stage": "location", "where": "x", "members": 3, "kind": "unsettled", "what": "storey unclear"}]))
    at = ok(page("10_EBOM.py", False, monkeypatch, company="acme", user="tester"))
    key = "vocab_acme_school_run_1"
    assert any(e.label.startswith("Add missing item family to project vocabulary (1,894 elements of 1 element")
               for e in at.expander)
    assert at.selectbox(key=f"{key}_cls").options == ["Pipe fitting"]          # IfcPipeFitting, in words
    at.text_area(key=f"{key}_names").input("ELBOW 15, ELBOW 20\nELBOW 25")
    at.text_input(key=f"{key}_kind").input("elbow")
    at.selectbox(key=f"{key}_disc").select("LVV")
    at.button(key=f"{key}_add").click().run()
    ok(at)
    assert "Added 3 name(s) to the family elbow_lvv_kpl" in texts(at.success)
    fams = yaml.safe_load((env["packs"] / "acme_school" / "vocabulary.yaml").read_text())["families"]
    fam = next(f for f in fams if f["id"] == "elbow_lvv_kpl")
    assert fam["names_covered"] == ["ELBOW 15", "ELBOW 20", "ELBOW 25"] and fam["unit"] == "kpl"
    assert fam["ifc_evidence"] == {"ifc_class": "IfcPipeFitting"}
    finished_run(env, tag="run_2")                                 # nothing missing: no helper
    at = ok(page("10_EBOM.py", False, monkeypatch, company="acme", user="tester", results_run=("acme_school", "run_2")))
    assert not any(e.label.startswith("Add missing item family") for e in at.expander)
