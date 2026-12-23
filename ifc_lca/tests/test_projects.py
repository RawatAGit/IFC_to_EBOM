"""Tester interface projects: company settings, a project from uploaded files, run status, comments."""
import io
import json

import pandas as pd
import pytest
import yaml

from tools import projects

pack_tools = projects.pack_tools                         # the module projects itself uses


@pytest.fixture(autouse=True)
def folders(tmp_path, monkeypatch):
    packs, data = tmp_path / "projects", tmp_path / "data"
    packs.mkdir()
    for mod, name, value in ((pack_tools, "PACKS", packs), (pack_tools, "ROOT", tmp_path),
                             (projects, "PACKS", packs), (projects, "DATA", data)):
        monkeypatch.setattr(mod, name, value)
    projects.setup_company("acme")
    return tmp_path


def upload(tmp_path, name, text="x"):
    p = tmp_path / name
    p.write_text(text)
    return p


def test_settings_keep_the_catalogue_but_not_the_building(tmp_path):
    base = pack_tools.PACKS / projects.company_pack("acme")
    assert projects.catalogue(base)                       # the template's designations
    assert pack_tools._is_placeholder(json.loads((base / "template.json").read_text()))
    assert set(projects.inputs(base)) == {"rules", "conventions"}
    with pytest.raises(FileExistsError):
        projects.setup_company("acme")


def test_new_project_from_uploads(tmp_path):
    table = upload(tmp_path, "blocks.csv", "discipline,tab,block\nIV,1st floor,Shops\nIV,Roof,Roof\n")
    name = projects.new_project("acme", "School Ä", upload(tmp_path, "mep.ifc"), upload(tmp_path, "arch.ifc"),
                                template_table=table, rules="- Leave the kitchen hoods out.\n")
    d = pack_tools.PACKS / name
    assert name == "acme_school_a" and projects.title(name) == "School Ä"
    cfg = (d / "project.yaml").read_text()
    assert f"model: {name}" in cfg and f'rooms_model: "data/{name}/model/ARCH_arch.ifc"' in cfg
    assert sorted(p.name for p in (projects.DATA / name / "model").iterdir()) == ["ARCH_arch.ifc", "mep.ifc"]
    assert json.loads((d / "template.json").read_text()) == {"IV": {"1st floor": ["IV | 1st floor | Shops"],
                                                                     "Roof": ["IV | Roof | Roof"]}}
    assert "kitchen hoods" in projects.inputs(d)["rules"].read_text()
    assert projects.new_name("acme", "School Ä") == "acme_school_a_2"


def test_no_template_keeps_nothing(tmp_path):
    bad = upload(tmp_path, "blocks.csv", "discipline,tab,block\n")
    with pytest.raises(ValueError):
        projects.new_project("acme", "School", upload(tmp_path, "mep.ifc"), template_table=bad)
    assert [p.name for p in pack_tools.PACKS.iterdir()] == [projects.company_pack("acme")]
    assert not (projects.DATA / "acme_school").exists()
    name = projects.new_project("acme", "School", upload(tmp_path, "mep.ifc"))  # no template: the run builds one
    cfg = yaml.safe_load((pack_tools.PACKS / name / "project.yaml").read_text())
    assert (cfg["template_mode"], cfg["dynamic_rules"], cfg["company"]) == ("auto", True, "acme")
    assert "block_instructions" not in cfg["inputs"]


def test_new_project_with_block_instructions_and_rules_file(tmp_path):
    rules = upload(tmp_path, "rules.txt", "Insulation is not rounded.")
    name = projects.new_project("acme", "Office", upload(tmp_path, "mep.ifc"), template_text="One tab per storey.",
                                template_file=upload(tmp_path, "blocks.md", "Shafts get their own block."),
                                rules="- Leave the kitchen hoods out.", rules_file=rules)
    d = pack_tools.PACKS / name
    cfg = yaml.safe_load((d / "project.yaml").read_text())
    assert cfg["template_mode"] == "from_instructions" and cfg["inputs"]["block_instructions"] == "BLOCK_INSTRUCTIONS.md"
    text = (d / "BLOCK_INSTRUCTIONS.md").read_text()
    assert "One tab per storey." in text and "Shafts get their own block." in text
    rules_text = projects.inputs(d)["rules"].read_text()
    assert "kitchen hoods" in rules_text and "not rounded" in rules_text
    assert (d / "CONVENTIONS.md").read_text() == (pack_tools.TEMPLATE / "CONVENTIONS.md").read_text()


# ---------------------------------------------------------------- pack_tools (2026-11-30)

def test_slug_and_unique_name(tmp_path):
    assert pack_tools.slug("Office Testi Ääkköset 1") == "office_testi_aakkoset_1"
    assert pack_tools.slug("2024 School") == "p_2024_school"
    assert pack_tools.slug("  !!! ") == "project" and pack_tools.slug("A") == "a_p"
    long = pack_tools.slug("x" * 80)
    assert len(long) == 40 and pack_tools.NAME_RE.match(long)
    (pack_tools.PACKS / "school").mkdir()
    (tmp_path / "data" / "school_2").mkdir(parents=True)
    assert pack_tools.unique_pack_name("School") == "school_3"
    assert pack_tools.NAME_RE.match(pack_tools.unique_pack_name("9" * 60))


def packs_and_data(tmp_path):
    data = tmp_path / "data"
    return sorted(p.name for p in pack_tools.PACKS.iterdir()), sorted(p.name for p in data.iterdir()) if data.exists() else []


def test_create_pack_atomic(tmp_path):
    with pytest.raises(ValueError, match="Enter a project name"):
        pack_tools.create_pack_atomic("  ")
    before = packs_and_data(tmp_path)
    bad = upload(tmp_path, "catalogue.csv", "name,unit,kind,discipline\nDuct,m,duct,HVAC,extra,extra\n")
    with pytest.raises(ValueError, match=r"^Company vocabulary \(catalogue.csv\): "):
        pack_tools.create_pack_atomic("Block Ä", vocabulary=bad)
    with pytest.raises(ValueError, match=r"^Block template \(blocks.csv\): "):
        pack_tools.create_pack_atomic("Block Ä", template=upload(tmp_path, "blocks.csv", "a;b\n1;2\n"))
    assert packs_and_data(tmp_path) == before                  # nothing left behind
    cat = tmp_path / "starter.csv"
    cat.write_bytes(pack_tools.starter_catalogue_csv())
    name, done = pack_tools.create_pack_atomic("Block Ä", vocabulary=cat, rules_text="- A rule.",
                                               rules_file=upload(tmp_path, "more.txt", "A second rule."),
                                               documents=[upload(tmp_path, "spec.txt", "work description")])
    d = pack_tools.PACKS / name
    cfg = yaml.safe_load((d / "project.yaml").read_text())
    assert name == "block_a" and (cfg["name"], cfg["title"], cfg["model"]) == ("Block Ä", "Block Ä", "block_a")
    assert cfg["template_mode"] == "auto" and cfg["dynamic_rules"] is True and len(done) == 4
    assert (d / "PROJECT_RULES.md").read_text() == "- A rule.\n\nA second rule.\n"
    assert (d / "documents" / "spec.txt").read_text() == "work description"
    starter = yaml.safe_load((pack_tools.TEMPLATE / "vocabulary.yaml").read_text())["families"]
    assert len(pack_tools.vocabulary_from_catalogue(pack_tools.read_table(cat))["families"]) == len(starter)


def test_blank_project_has_no_template_text(tmp_path):
    name, _ = pack_tools.create_pack_atomic("Blank Clean")
    d = pack_tools.PACKS / name
    assert pack_tools.read_merged_rules(d) == "" and (d / "CONVENTIONS.md").read_text() == ""
    name, _ = pack_tools.create_pack_atomic("Blank Rules", rules_text="- A rule.")
    text = pack_tools.read_merged_rules(pack_tools.PACKS / name)
    assert text == "- A rule.\n" and "<!-- conventions" not in text
    copy, _ = pack_tools.create_pack_atomic("Copy", source=projects.company_pack("acme"))   # a copy keeps its text
    assert "<!-- conventions: CONVENTIONS.md" in pack_tools.read_merged_rules(pack_tools.PACKS / copy)


def test_template_modes_switch_cleanly(tmp_path):
    name, _ = pack_tools.create_pack_atomic("Site", template_text="Blocks per staircase.")
    d = pack_tools.PACKS / name
    load = lambda: yaml.safe_load((d / "project.yaml").read_text())  # noqa: E731
    assert load()["template_mode"] == "from_instructions" and (d / "BLOCK_INSTRUCTIONS.md").exists()
    assert pack_tools.set_block_instructions(name, "Again.") == "from_instructions"
    assert (d / "project.yaml").read_text().count("block_instructions:") == 1 and load()["inputs"]["block_instructions"]
    pack_tools.set_template(name, upload(tmp_path, "b.csv", "discipline,tab,block\nIV,Roof,Roof\n"))
    cfg = load()
    assert "template_mode" not in cfg and "block_instructions" not in cfg["inputs"]
    assert not (d / "BLOCK_INSTRUCTIONS.md").exists()
    assert pack_tools.set_block_instructions(name, "", mode="auto") == "auto" and load()["template_mode"] == "auto"
    pack_tools.set_block_instructions(name, "Blocks per staircase.")
    assert pack_tools.set_block_instructions(name, "ignored", mode="whole_building") == "whole_building"
    cfg = load()
    assert cfg["template_mode"] == "whole_building" and "block_instructions" not in cfg["inputs"]
    assert not (d / "BLOCK_INSTRUCTIONS.md").exists()
    assert (d / "project.yaml").read_text().count("template_mode:") == 1
    assert pack_tools.set_block_instructions(name, "Again.") == "from_instructions"   # and back
    assert load()["inputs"]["block_instructions"] == "BLOCK_INSTRUCTIONS.md"


def test_whole_building_project(tmp_path):
    name, done = pack_tools.create_pack_atomic("Hall", template_mode="whole_building", template_text="ignored")
    d = pack_tools.PACKS / name
    cfg = yaml.safe_load((d / "project.yaml").read_text())
    assert cfg["template_mode"] == "whole_building" and "block_instructions" not in cfg["inputs"]
    assert "template: whole_building" in done and not (d / "BLOCK_INSTRUCTIONS.md").exists()
    assert pack_tools.set_block_instructions(name, mode="auto") == "auto"
    pname = projects.new_project("acme", "Hall", upload(tmp_path, "mep.ifc"), template_mode="whole_building")
    assert yaml.safe_load((pack_tools.PACKS / pname / "project.yaml").read_text())["template_mode"] == "whole_building"


def test_starter_catalogue_has_meanings():
    t = pd.read_csv(io.BytesIO(pack_tools.starter_catalogue_csv()), dtype=str, keep_default_na=False)
    assert list(t.columns) == ["name", "unit", "kind", "discipline", "family", "ifc_class", "pattern", "meaning"]
    v = pack_tools.vocabulary_from_catalogue(t)
    assert len(v["families"]) == t["family"].nunique() and all(f["meaning_en"] for f in v["families"])


STARTER_CLASSES = {"IfcDuctSegment": "m", "IfcPipeSegment": "m", "IfcCovering": "m", "IfcDuctFitting": "kpl",
                   "IfcPipeFitting": "kpl", "IfcValve": "kpl", "IfcDamper": "kpl", "IfcAirTerminal": "kpl",
                   "IfcDuctSilencer": "kpl", "IfcSpaceHeater": "kpl", "IfcSanitaryTerminal": "kpl",
                   "IfcWasteTerminal": "kpl", "IfcFan": "kpl", "IfcFilter": "kpl", "IfcFlowMeter": "kpl", "IfcCoil": "kpl",
                   "IfcUnitaryEquipment": "kpl", "IfcAirToAirHeatRecovery": "kpl", "IfcPump": "kpl",
                   "IfcHeatExchanger": "kpl", "IfcBoiler": "kpl", "IfcChiller": "kpl", "IfcTank": "kpl",
                   "IfcFireSuppressionTerminal": "kpl", "IfcFlowInstrument": "kpl", "IfcSensor": "kpl"}


def test_starter_vocabulary_covers_both_disciplines_in_metres_and_pieces(tmp_path):
    """A new project starts with a complete generic catalogue (2026-12-01): ventilation and plumbing / heating,
    straight runs and insulation in m, every fitting, valve, terminal and device in kpl, a connector family; the
    downloadable table gives the same families back; no contractor's or project's words."""
    import re

    from ifc_lca.mep.project import load, norm

    fams = yaml.safe_load((pack_tools.TEMPLATE / "vocabulary.yaml").read_text())["families"]
    assert {f["discipline"] for f in fams} == {"IV", "LVV"} and {f["unit"] for f in fams} == {"m", "kpl"}
    assert len(fams) == 57 and len({f["id"] for f in fams}) == 57
    named = [norm(n) for f in fams for n in f["names_covered"]]
    assert len(named) == len(set(named))                                        # no name in two families
    assert {"RECT DUCT 400X200", "PIPE 22", "SEWER PIPE 110"} <= set(named)
    by_class = {}
    for f in fams:
        by_class.setdefault((f.get("ifc_evidence") or {}).get("ifc_class"), set()).add(f["unit"])
    assert {c: by_class.get(c) for c in STARTER_CLASSES} == {c: {u} for c, u in STARTER_CLASSES.items()}
    assert any(f["kind"] == "connector" and f["unit"] == "kpl" for f in fams)
    assert {f["kind"] for f in fams if f["unit"] == "m"} == {"duct", "pipe", "insulation"}
    cat = tmp_path / "starter.csv"
    cat.write_bytes(pack_tools.starter_catalogue_csv())
    keys = ("id", "discipline", "kind", "unit", "pattern", "meaning_en", "ifc_evidence", "names_covered")
    back = pack_tools.vocabulary_from_catalogue(pack_tools.read_table(cat))["families"]
    assert [{k: f.get(k) for k in keys} for f in back] == [{k: f.get(k) for k in keys} for f in fams]
    words = r"kerros|krs\b|vesikatto|kellari|alapohja|rappu|asunnot|IV-|MagiCAD|FI_\w+|kanava|käyrä"
    text = (pack_tools.TEMPLATE / "vocabulary.yaml").read_text() + cat.read_text()
    assert not re.findall(words, text, re.I)
    name, _ = pack_tools.create_pack_atomic("Starter Hall")                    # a blank project gets all of it
    p = load(name, pack_tools.PACKS)
    assert len(p.catalogue) == sum(len(f["names_covered"]) for f in fams)
    assert set(p.catalogue.loc[p.catalogue["unit"] == "kpl", "kind"]) >= {"bend", "valve", "terminal", "connector"}


def test_add_vocabulary_family(tmp_path):
    """A person defines the names a run lacked (the review's no-catalogue items): one family per kind, discipline
    and unit, more names added to it; units as the catalogue upload reads them; never an empty or unknown unit."""
    from ifc_lca.mep.project import load

    name, _ = pack_tools.create_pack_atomic("Defs")
    d = pack_tools.PACKS / name
    n0 = len(load(name, pack_tools.PACKS).catalogue)
    fid, n = pack_tools.add_vocabulary_family(d, ["ELBOW 15", " ELBOW 20 ", "ELBOW 15"], "pcs", "elbow", "LVV",
                                              ifc_class="IfcPipeFitting", pattern="ELBOW <d>")
    assert (fid, n) == ("elbow_lvv_kpl", 2)
    assert pack_tools.add_vocabulary_family(d, ["ELBOW 20", "ELBOW 25"], "kpl", "elbow", "LVV") == ("elbow_lvv_kpl", 1)
    fam = next(f for f in yaml.safe_load((d / "vocabulary.yaml").read_text())["families"] if f["id"] == fid)
    assert fam["names_covered"] == ["ELBOW 15", "ELBOW 20", "ELBOW 25"] and fam["unit"] == "kpl"
    assert fam["ifc_evidence"] == {"ifc_class": "IfcPipeFitting"} and fam["pattern"] == "ELBOW <d>"
    p = load(name, pack_tools.PACKS)
    assert len(p.catalogue) == n0 + 3 and p.unit_of["ELBOW 25"] == "kpl"
    with pytest.raises(ValueError, match="unit"):
        pack_tools.add_vocabulary_family(d, ["X"], "box", "elbow", "LVV")
    with pytest.raises(ValueError, match="at least one name"):
        pack_tools.add_vocabulary_family(d, [" ", ""], "kpl", "elbow", "LVV")


def test_format_duration_and_run_duration(tmp_path):
    assert [projects.format_duration(s) for s in (None, 0, 42.4, 60, 14 * 60 + 20, 4388, 7200)] == [
        "", "0 s", "42 s", "1 min", "14 min", "1 h 13 min", "2 h"]
    rd = tmp_path / "runs" / "p" / "run_1"
    (rd / "join").mkdir(parents=True)
    (rd / "join" / "summary.json").write_text("{}")
    (rd / "app_status.json").write_text(json.dumps({"stage": "done", "started": "2026-12-01T12:16:48",
                                                    "finished": "2026-12-01T13:29:56"}))
    s = projects.status(rd)
    assert s["ready"] and s["duration_s"] == 4388 and projects.format_duration(s["duration_s"]) == "1 h 13 min"
    hist = projects.run_history("p", runs_root=tmp_path / "runs")
    assert hist[0]["duration_s"] == 4388
    (rd / "app_status.json").write_text(json.dumps({"stage": "agents", "started": "2026-12-01T12:16:48"}))
    assert projects.status(rd)["duration_s"] is None                        # still running: no duration yet


def test_read_table_encodings_and_separators(tmp_path):
    eu = tmp_path / "eu.csv"
    eu.write_bytes("name;unit;qty\nKanava Ø100;m;1,5\nKäyrä;kpl;2\n".encode("cp1252", errors="replace"))
    t = pack_tools.read_table(eu)
    assert list(t.columns) == ["name", "unit", "qty"] and t.qty.tolist() == ["1,5", "2"]
    assert t.name[1] == "Käyrä"
    bom = tmp_path / "bom.csv"
    bom.write_bytes("﻿name,unit\nA,m\n".encode("utf-8"))
    assert list(pack_tools.read_table(bom).columns) == ["name", "unit"]
    tsv = tmp_path / "t.tsv"
    tsv.write_text("name\tunit\nA, B\tm\n")
    assert pack_tools.read_table(tsv).name.tolist() == ["A, B"]
    one = tmp_path / "one.csv"
    one.write_text("name\nA\n")
    assert pack_tools.read_table(one).shape == (1, 1)
    ragged = tmp_path / "ragged.csv"
    ragged.write_text("a,b,c\n1,2\n3,4,5,6,7\n")
    with pytest.raises(ValueError, match="Could not parse table ragged.csv"):
        pack_tools.read_table(ragged)
    shifted = tmp_path / "shifted.csv"                          # pandas would shift every column
    shifted.write_text("name,unit,kind,discipline\nDuct,m,duct,HVAC,extra,extra\n")
    with pytest.raises(ValueError, match="line 2 has 6 fields, the header 4"):
        pack_tools.read_table(shifted)
    trailing = tmp_path / "trailing.csv"                        # a stray separator at the end of a row is fine
    trailing.write_text("name;unit\nA;m;\n")
    assert pack_tools.read_table(trailing).to_dict("records") == [{"name": "A", "unit": "m"}]


def test_document_text_formats(tmp_path, monkeypatch):
    import subprocess

    import docx

    txt = tmp_path / "a.txt"
    txt.write_bytes("Kellari ja käytävä".encode("cp1252"))
    assert pack_tools.document_text(txt) == "Kellari ja käytävä"
    doc = docx.Document()
    doc.add_paragraph("Work description")
    table = doc.add_table(rows=2, cols=2)
    for (i, j), v in {(0, 0): "Item", (0, 1): "Qty", (1, 0): "Fan", (1, 1): "2"}.items():
        table.cell(i, j).text = v
    doc.add_table(rows=1, cols=2)                               # an empty table gives no row
    doc.save(tmp_path / "w.docx")
    assert pack_tools.document_text(tmp_path / "w.docx").splitlines() == ["Work description", "Item | Qty", "Fan | 2"]
    calls = []

    def fake(cmd, **kw):
        calls.append(cmd[0])
        ok = cmd[0] == "catdoc"
        return subprocess.CompletedProcess(cmd, 0 if ok else 1, b"legacy text" if ok else b"", b"")

    monkeypatch.setattr(pack_tools.subprocess, "run", fake)
    (tmp_path / "old.doc").write_bytes(b"\xd0\xcf")
    assert pack_tools.document_text(tmp_path / "old.doc") == "legacy text" and calls == ["antiword", "catdoc"]
    monkeypatch.setattr(pack_tools.subprocess, "run", lambda cmd, **kw: (_ for _ in ()).throw(FileNotFoundError()))
    with pytest.raises(ValueError, match="Could not read legacy .doc file old.doc"):
        pack_tools.document_text(tmp_path / "old.doc")


def test_vocabulary_units_are_the_checks_units(tmp_path):
    t = pd.DataFrame({"name": ["Spiral duct 200", "Supply diffuser", "Duct bend 90"], "unit": ["Metres", "pcs", "PC."],
                      "kind": ["Duct", "Terminal", "Fitting"], "discipline": ["IV"] * 3})
    v = pack_tools.vocabulary_from_catalogue(t)
    assert [(f["names_covered"], f["unit"]) for f in v["families"]] == [
        (["Spiral duct 200"], "m"), (["Supply diffuser"], "kpl"), (["Duct bend 90"], "kpl")]
    with pytest.raises(ValueError, match=r"unit must be m \(metres\) or kpl .*\['m2'\]"):
        pack_tools.vocabulary_from_catalogue(t.assign(unit=["m", "m2", "kpl"]))
    before = packs_and_data(tmp_path)
    bad = upload(tmp_path, "voc.csv", "name,unit,kind,discipline\nInsulation,m2,insulation,IV\n")
    with pytest.raises(ValueError, match=r"^Company vocabulary \(voc.csv\): unit must be"):
        pack_tools.create_pack_atomic("Units", vocabulary=bad)
    assert packs_and_data(tmp_path) == before                                    # nothing kept


def test_replace_rule_in_place_or_added():
    mark = pack_tools.CONVENTIONS_MARK.format(file="CONVENTIONS.md")
    text = f"Ducts in 3 m sticks. Leave out sewers.\n\n{mark}\nPipes in 5 m sticks.\n"
    new = pack_tools.replace_rule(text, "Ducts in 3 m sticks.", "Ducts in 5 m sticks.")
    assert new == f"Ducts in 5 m sticks. Leave out sewers.\n\n{mark}\nPipes in 5 m sticks.\n"
    assert pack_tools.replace_rule(text, "Not there.", "Ducts in 6 m sticks.") == pack_tools.append_rules(
        text, "Ducts in 6 m sticks.")                                            # not found: added above the marker
    assert pack_tools.replace_rule(text, "", "A rule.") == pack_tools.append_rules(text, "A rule.")


def test_documents_of_one_stem_do_not_overwrite_each_other(tmp_path):
    name, _ = pack_tools.create_pack_atomic("Docs")
    a, b = tmp_path / "x", tmp_path / "y"
    a.mkdir(), b.mkdir()
    spec_md, spec_txt = upload(a, "spec.md", "from md"), upload(b, "spec.txt", "from txt")
    spec_csv = upload(a, "spec.csv", "from csv")
    assert pack_tools.add_documents(name, [spec_txt, spec_csv, spec_md]) == ["spec.txt", "spec_csv.txt", "spec.md"]
    d = pack_tools.PACKS / name / "documents"
    assert [(d / n).read_text() for n in ("spec.txt", "spec_csv.txt", "spec.md")] == ["from txt", "from csv", "from md"]


def test_merged_rules_round_trip(tmp_path):
    base = pack_tools.PACKS / projects.company_pack("acme")
    rules, conv = (base / "PROJECT_RULES.md").read_text(), (base / "CONVENTIONS.md").read_text()
    text = projects.company_rules_text(base)
    assert rules.strip() in text and conv in text and "<!-- conventions: CONVENTIONS.md" in text
    projects.save_company_rules(base, text.replace("Disciplines", "Trades"))
    assert (base / "PROJECT_RULES.md").read_text() == rules.replace("Disciplines", "Trades").rstrip() + "\n"
    assert (base / "CONVENTIONS.md").read_text() == conv
    projects.save_company_rules(base, "- Only rules now.\n")       # no marker line: the conventions stay
    assert (base / "PROJECT_RULES.md").read_text() == "- Only rules now.\n"
    assert (base / "CONVENTIONS.md").read_text() == conv


def test_added_rules_stay_rules(tmp_path):
    base = pack_tools.PACKS / projects.company_pack("acme")
    text = projects.company_rules_text(base)
    assert pack_tools.append_rules(text, "  ") == text.strip() + "\n"
    out = pack_tools.append_rules(text, "- New rule.")
    assert out.index("- New rule.") < out.index("<!-- conventions")      # above the marker: saved as a rule
    assert pack_tools.append_rules("", "- New rule.") == "- New rule.\n" and pack_tools.append_rules("", "") == ""
    name = projects.new_project("acme", "Shop", upload(tmp_path, "mep.ifc"), rules=text,
                                rules_file=upload(tmp_path, "more.txt", "- From a file."))
    d = pack_tools.PACKS / name
    assert projects.inputs(d)["rules"].read_text().rstrip().endswith("- From a file.")
    assert (d / "CONVENTIONS.md").read_text() == (base / "CONVENTIONS.md").read_text()


def test_status_in_words(tmp_path):
    rd = tmp_path / "run"
    (rd / "classes" / "IfcDuctSegment").mkdir(parents=True)
    (rd / "location").mkdir()
    (rd / "location" / "run_meta.json").write_text('{"status": "submitted"}')
    (rd / "app_status.json").write_text('{"stage": "agents", "started": "2026-11-10T09:00:00"}')
    s = projects.status(rd)
    assert (s["step"], s["agents_done"], s["agents_started"], s["ready"]) == ("Making the E-BOM", 1, 2, False)
    (rd / "join").mkdir()
    (rd / "join" / "summary.json").write_text("{}")
    (rd / "app_status.json").write_text('{"stage": "done"}')
    assert projects.status(rd)["ready"]
    (rd / "app_launch.json").write_text('{"pid": 999999999}')
    (rd / "app_status.json").write_text('{"stage": "agents"}')
    assert projects.status(rd)["failed"]                  # the process is gone


def test_comments_merge_and_clear(tmp_path):
    k = projects.line_key("IV | Roof | Roof", "DUCT 100", "m")
    assert projects.save_comments(tmp_path, {k: {"check": "wrong", "comment": "12 m, not 9"}}, "anna") == 1
    assert projects.save_comments(tmp_path, {k: {"check": "wrong", "comment": "12 m, not 9"}}, "anna") == 0
    assert projects.read_comments(tmp_path)[k]["by"] == "anna"
    assert projects.save_comments(tmp_path, {k: {"check": "", "comment": ""}}, "anna") == 1
    assert projects.read_comments(tmp_path) == {}


def progress_run(tmp_path, class_count=6):
    import datetime as dt
    import duckdb

    rd = tmp_path / "runs" / "sample" / "run"
    rd.mkdir(parents=True)
    pack = projects.PACKS / "sample"
    pack.mkdir()
    (pack / "project.yaml").write_text("model: sample\n")
    model = projects.DATA / "sample"
    model.mkdir(parents=True)
    con = duckdb.connect(str(model / "model.four_tables.duckdb"))
    con.execute("CREATE TABLE relationships (source_ifc_class VARCHAR, source_step_id INTEGER, attribute_name VARCHAR)")
    con.executemany("INSERT INTO relationships VALUES (?, ?, 'ObjectPlacement')",
                    [(f"IfcType{i}", i) for i in range(class_count)])
    con.close()
    now = dt.datetime.now().replace(microsecond=0)
    (rd / "app_status.json").write_text(json.dumps({"stage": "agents", "started": (now - dt.timedelta(seconds=60)).isoformat()}))
    return rd, now


def test_progress_early_run(tmp_path):
    rd, now = progress_run(tmp_path)
    (rd / "location").mkdir()
    p = projects.progress(rd, now)
    assert (p["step"], p["done"], p["total"]) == (1, 0, 6)
    assert p["eta"] and p["eta"][0] < p["eta"][1]
    assert p["elapsed"] == 60


def test_progress_classes_and_eta(tmp_path):
    import os

    rd, now = progress_run(tmp_path)
    loc = rd / "location"
    loc.mkdir()
    meta = loc / "run_meta.json"
    meta.write_text('{"status": "submitted", "wall_s": 100}')
    os.utime(meta, (now.timestamp() - 30, now.timestamp() - 30))
    for i in range(3):
        d = rd / "classes" / f"IfcType{i}"
        d.mkdir(parents=True)
        if i < 2:
            (d / "run_meta.json").write_text('{"status": "submitted", "wall_s": 120}')
        else:
            (d / "transcript.jsonl").write_text("private output")
    p = projects.progress(rd, now)
    assert (p["step"], p["done"], p["total"]) == (2, 2, 6)
    assert p["eta"] == (180, 180)  # remaining workers and a short finishing allowance
    assert p["activity"] == ["IfcType2"]


def test_progress_stalled_live_run(tmp_path):
    import os

    rd, now = progress_run(tmp_path)
    (rd / "app_launch.json").write_text(json.dumps({"pid": os.getpid()}))
    log = rd / "app_run.log"
    log.write_text("")
    for p in (log, rd / "app_status.json"):
        os.utime(p, (now.timestamp() - 720, now.timestamp() - 720))
    assert not projects.status(rd)["failed"]
    assert projects.progress(rd, now)["activity_age"] == 720


def test_progress_finished_run(tmp_path):
    rd, now = progress_run(tmp_path)
    (rd / "app_status.json").write_text('{"stage": "done"}')
    (rd / "join").mkdir()
    (rd / "join" / "summary.json").write_text("{}")
    assert projects.status(rd)["ready"]
    p = projects.progress(rd, now)
    assert p["step"] == 3 and p["eta"] is None


def replay_progress(rd, now, start, jobs):
    """Materialize only files that would exist at this point in the run."""
    import os
    import shutil

    classes = rd / "classes"
    shutil.rmtree(classes, ignore_errors=True)
    for i, (began, duration) in enumerate(jobs):
        if began > now:
            continue
        d = classes / f"IfcType{i}"
        d.mkdir(parents=True)
        transcript = d / "transcript.jsonl"
        transcript.write_text("private output")
        early = d / "kernel_stderr.log"
        early.write_text("")
        os.utime(early, (start + began + 3, start + began + 3))
        if began + duration <= now:
            (d / "run_meta.json").write_text(json.dumps({"status": "submitted", "wall_s": duration}))
        os.utime(transcript, (start + now, start + now))
        os.utime(d, (start + now, start + now))
    return projects.progress(rd, __import__("datetime").datetime.fromtimestamp(start + now))["eta"]


def test_progress_replay_small_run(tmp_path):
    import datetime as dt
    import os

    rd, _ = progress_run(tmp_path, 4)
    start = dt.datetime(2026, 11, 10, 10, 12, 48).timestamp()
    (rd / "app_status.json").write_text(json.dumps({"stage": "agents", "started": dt.datetime.fromtimestamp(start).isoformat()}))
    loc = rd / "location"
    loc.mkdir()
    meta = loc / "run_meta.json"
    meta.write_text('{"status": "submitted", "wall_s": 89}')
    os.utime(meta, (start + 93, start + 93))
    jobs = [(93, duration) for duration in (73, 80, 146, 224)]
    for moment in (102, 167, 177, 242, 312):
        eta = replay_progress(rd, moment, start, jobs)
        true_left = 317 - moment
        # The one-minute display floor makes a raw ratio impossible near completion.
        assert eta and all(60 <= value <= 3 * max(60, true_left) for value in eta)
        assert all(value >= max(60, true_left) / 3 for value in eta)
        if moment == 167:
            assert eta == (60, 60)  # A moving transcript must not reset the active agents' ages.
    join = rd / "join"
    join.mkdir()
    summary = join / "summary.json"
    summary.write_text("{}")
    os.utime(summary, (start + 317, start + 317))
    (rd / "app_status.json").write_text('{"stage": "done"}')
    assert projects.progress(rd, dt.datetime.fromtimestamp(start + 318))["eta"] is None


def test_progress_replay_four_worker_waves(tmp_path):
    import datetime as dt
    import heapq
    import os

    rd, _ = progress_run(tmp_path, 16)
    start = dt.datetime(2026, 11, 10, 10, 0).timestamp()
    (rd / "app_status.json").write_text(json.dumps({"stage": "agents", "started": dt.datetime.fromtimestamp(start).isoformat()}))
    loc = rd / "location"
    loc.mkdir()
    meta = loc / "run_meta.json"
    meta.write_text('{"status": "submitted", "wall_s": 809}')
    os.utime(meta, (start + 809, start + 809))
    workers = [809] * 4
    jobs = []
    for duration in (222, 252, 291, 326, 349, 376, 393, 421, 429, 485, 489, 523, 543, 610, 773, 1142):
        began = heapq.heappop(workers)
        jobs.append((began, duration))
        heapq.heappush(workers, began + duration)
    end = max(workers) + 60
    for moment in (1200, 1600, 2000, 2400):
        eta = replay_progress(rd, moment, start, jobs)
        true_left = end - moment
        assert eta and all(60 <= value <= 3 * max(60, true_left) for value in eta)
        assert all(value >= max(60, true_left) / 3 for value in eta)


def test_progress_finishing_and_unknown_model(tmp_path):
    rd = tmp_path / "run"
    rd.mkdir()
    (rd / "app_status.json").write_text('{"stage": "convert"}')
    assert projects.progress(rd)["eta"] == (300, 600)
    (rd / "app_status.json").write_text('{"stage": "score"}')
    assert projects.progress(rd)["eta"] == (60, 60)


# ---------------------------------------------------------------- revisions, history, resume (2026-12-01)

def agent(d, final_file, status="submitted"):
    d.mkdir(parents=True, exist_ok=True)
    if status in ("submitted", "salvaged_no_submit"):
        (d / "final").mkdir(exist_ok=True)
        (d / "final" / final_file).write_text("x")
    (d / "run_meta.json").write_text(json.dumps({"status": status}))


def finished(rd, classes=("IfcDuctSegment", "IfcValve")):
    agent(rd / "location", "location.csv")
    for c in classes:
        agent(rd / "classes" / c, "elements.csv")
    (rd / "join").mkdir(parents=True)
    (rd / "join" / "summary.json").write_text(json.dumps({"lines": 7, "metres_billed": 42.0, "pieces": 3.0}))
    pd.DataFrame({"block": ["IV | Roof | Roof", "IV | F1 | Flats"], "designation": ["DUCT 100", "BEND 100"],
                  "unit": ["m", "kpl"], "classes": ["IfcDuctSegment", "IfcDuctFitting"]}).to_csv(
        rd / "join" / "building_lines.csv", index=False)
    (rd / "join" / "review.json").write_text(json.dumps([{"stage": "IfcValve", "where": "elements", "members": 2,
                                                          "kind": "unsettled", "what": "two valves with no size"}]))
    (rd / "app_status.json").write_text('{"stage": "done", "started": "2026-12-01T09:00:00"}')
    return rd


def test_next_revision_tag(tmp_path):
    root = tmp_path / "runs"
    (root / "pk" / "run_1").mkdir(parents=True)
    assert projects.next_revision_tag("pk", "run_1", root) == ("run_1_r2", 2)
    for t in ("run_1_r2", "run_1_r5", "run_10_r9"):
        (root / "pk" / t).mkdir()
    assert projects.next_revision_tag("pk", "run_1", root) == ("run_1_r6", 6)
    assert projects.next_revision_tag("pk", "run_1_r2", root) == ("run_1_r6", 6)     # from any revision
    assert projects.next_revision_tag("pk", "new_r3", root) == ("new_r4", 4)
    assert projects.next_revision_tag("none", "a", root) == ("a_r2", 2)


def test_prepare_revision_keeps_rev_1(tmp_path):
    root = tmp_path / "runs"
    rd = finished(root / "pk" / "run_1")
    for f in ("app_launch.json", "app_run.log", "tester_comments.json"):
        (rd / f).write_text("{}")
    (rd / "classes" / "IfcValve" / "join").mkdir()                          # only the top-level join remains behind
    before = sorted(str(p.relative_to(rd)) for p in rd.rglob("*"))
    plan = {"scope": "classes", "classes": ["IfcValve"], "per_agent_notes": {"IfcValve": "Per piece."},
            "explanation": "Valves again.", "recompile_rules": False, "reconcile": True}
    tag, new, fb = projects.prepare_revision("pk", "run_1", plan, "Valves are wrong.", root)
    assert (tag, new) == ("run_1_r2", root / "pk" / "run_1_r2")
    assert sorted(str(p.relative_to(rd)) for p in rd.rglob("*")) == before                 # Rev 1 untouched
    assert (new / "classes" / "IfcValve" / "final" / "elements.csv").exists() and (new / "classes" / "IfcValve" / "join").exists()
    assert not any((new / f).exists() for f in ("app_launch.json", "app_status.json", "app_run.log",
                                                 "tester_comments.json", "join"))
    info = projects.read_run_info(new)
    assert (info["revision"], info["parent_tag"], info["scope"], info["classes"]) == (2, "run_1", "classes", ["IfcValve"])
    assert (info["feedback"], info["explained"]) == ("Valves are wrong.", "Valves again.")
    assert json.loads(fb.read_text()) == {"default": "Valves are wrong.", "per_agent": {"IfcValve": "Per piece."}}
    tag3, new3, _ = projects.prepare_revision("pk", tag, {"scope": "full"}, "Start over.", root)
    assert tag3 == "run_1_r3" and sorted(p.name for p in new3.iterdir()) == ["rerun_feedback.json", "run_info.json"]
    with pytest.raises(ValueError):
        projects.prepare_revision("pk", "nope", plan, "", root)
    projects.write_run_info(new3, {"revision": 3, "note": "x"})
    assert projects.read_run_info(new3)["note"] == "x" and projects.read_run_info(tmp_path) == {}


def test_marked_feedback(tmp_path):
    rd = finished(tmp_path / "run")
    projects.save_comments(rd, {
        projects.line_key("IV | Roof | Roof", "DUCT 100", "m"): {"check": "wrong", "comment": ""},
        projects.line_key("IV | F1 | Flats", "BEND 100", "kpl"): {"check": "right", "comment": ""},     # not marked
        projects.line_key("IV | Gone | Gone", "PIPE 15", "m"): {"check": "", "comment": "missing"},     # not in lines
        projects.review_key(0, "two valves with no size"): {"check": "", "comment": "They are DN20."}}, "anna")
    rows = projects.marked_feedback(rd)
    assert rows == [
        {"kind": "line", "block": "IV | Roof | Roof", "designation": "DUCT 100", "unit": "m",
         "classes": "IfcDuctSegment", "check": "wrong", "comment": ""},
        {"kind": "line", "block": "IV | Gone | Gone", "designation": "PIPE 15", "unit": "m", "classes": "",
         "check": "", "comment": "missing"},
        {"kind": "review", "block": "elements", "designation": "two valves with no size", "unit": "",
         "classes": "IfcValve", "check": "", "comment": "They are DN20."}]
    assert projects.marked_feedback(tmp_path / "empty") == []


def test_history_ready_running_stopped(tmp_path):
    import os

    root = tmp_path / "runs"
    done = finished(root / "pk" / "run_1")
    live = root / "pk" / "run_1_r2"
    agent(live / "location", "location.csv")
    agent(live / "classes" / "IfcValve", "elements.csv")
    (live / "app_status.json").write_text(json.dumps({"stage": "agents", "pid": os.getpid()}))
    projects.write_run_info(live, {"revision": 2, "parent_tag": "run_1", "scope": "classes", "feedback": "fix"})
    stopped = root / "pk" / "run_1_r3"
    agent(stopped / "location", "location.csv", "error: boom")
    agent(stopped / "classes" / "IfcValve", "elements.csv", "no_submit")
    (stopped / "app_launch.json").write_text('{"pid": 999999999}')
    (stopped / "app_status.json").write_text('{"stage": "agents", "pid": 999999999}')
    (root / "pk" / "_scores").mkdir()
    for i, d in enumerate((done, live, stopped)):
        os.utime(d, (1_000_000 + i, 1_000_000 + i))
    h = projects.run_history("pk", root)
    assert [r["tag"] for r in h] == ["run_1_r3", "run_1_r2", "run_1"]                       # newest first, no _scores
    s3, s2, s1 = h
    assert (s1["state"], s1["can_resume"], s1["lines"], s1["metres_billed"], s1["pieces"]) == ("ready", False, 7, 42.0, 3.0)
    assert (s1["done"], s1["total"], s1["location_done"], s1["revision"]) == (2, 2, True, 1)
    assert (s2["state"], s2["can_resume"], s2["revision"], s2["parent_tag"], s2["feedback"]) == (
        "running", False, 2, "run_1", "fix")
    assert (s3["state"], s3["can_resume"], s3["done"], s3["location_done"], s3["revision"]) == (
        "stopped", True, 0, False, 3)
    assert [r["tag"] for r in projects.run_history("pk", root, allowed_tags={"run_1"})] == ["run_1"]
    assert projects.run_history("other", root) == []
    with pytest.raises(ValueError, match="finished"):
        projects.check_can_resume(done)
    with pytest.raises(ValueError, match="still running"):
        projects.check_can_resume(live)
    (live / "app_status.json").write_text('{"stage": "agents"}')
    (live / "app_launch.json").write_text(json.dumps({"pid": os.getpid()}))
    with pytest.raises(ValueError, match="still running"):
        projects.check_can_resume(live)
    projects.check_can_resume(stopped)                                      # no error
    with pytest.raises(ValueError):
        projects.check_can_resume(root / "pk" / "nope")
