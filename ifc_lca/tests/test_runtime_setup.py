"""Step 0 of a run (ifc_lca/mep/runtime_setup.py, 2026-11-30): the run's own template and compiled rules, how a
project applies them, prose statements, per-type rounding rules, and the run defaults."""
import json
from pathlib import Path

import pandas as pd
import pytest

from ifc_lca.mep import lines
from ifc_lca.mep import runtime_setup as rs
from ifc_lca.mep.project import Project, statement_texts

VOCAB = """families:
- {id: duct_m, kind: duct, discipline: HVAC, unit: m, names_covered: [DUCT 100, DUCT 125]}
- {id: pipe_m, kind: pipe, discipline: PLB, unit: m, names_covered: [PIPE 15, PIPE 22 PRE]}
- {id: wrap_m, kind: insulation, discipline: PLB, unit: m, names_covered: [WRAP 15]}
- {id: bend, kind: bend, discipline: HVAC, unit: kpl, pattern: BEND <d>, parameters: {angle: [45, 90]},
   names_covered: [BEND 100]}
"""


def project(tmp_path: Path, **cfg) -> Project:
    tmp_path.mkdir(parents=True, exist_ok=True)
    (tmp_path / "template.json").write_text(json.dumps({"HVAC": {"S1": ["HVAC | S1 | S1"]}}))
    (tmp_path / "vocabulary.yaml").write_text(VOCAB)
    (tmp_path / "RULES.md").write_text("Ducts come in 3 m sticks.\n\nInsulation is not rounded.\n")
    base = {"model": "x", "template": "template.json", "not_filled": [],
            "inputs": {"rules": "RULES.md", "vocabulary": "vocabulary.yaml"}, "rounding": {"stick_m": 3, "kinds": ["duct"]}}
    return Project("t", tmp_path, {**base, **cfg})


@pytest.fixture
def facts(monkeypatch):
    monkeypatch.setattr(rs, "model_facts", lambda p: (["Basement", "Floor 1"], ["Supply air", "Heating"]))
    monkeypatch.setattr(rs, "storey_systems", lambda p: {"Basement": ["Heating"], "Floor 1": ["Supply air", "Heating"]})


# ---------------------------------------------------------------- template

def test_no_template_mode_builds_nothing(tmp_path, facts):
    assert rs.build_dynamic_template(project(tmp_path), tmp_path / "run") is None
    assert not (tmp_path / "run").exists()


def test_auto_template_per_discipline_and_storey(tmp_path, facts):
    p, run = project(tmp_path, template_mode="auto"), tmp_path / "run"
    before = (tmp_path / "template.json").read_text()
    t = rs.build_dynamic_template(p, run, chat_fn=lambda m: pytest.fail("auto makes no model call"))
    assert t == {d: {s: [f"{d} | {s} | {s}"] for s in ("Basement", "Floor 1")} for d in ("HVAC", "PLB")}
    assert json.loads((run / "generated_template.json").read_text()) == t
    assert (tmp_path / "template.json").read_text() == before        # the pack remains as it is
    p.apply_runtime_overrides(run)
    assert p.tabs == ["HVAC | Basement", "HVAC | Floor 1", "PLB | Basement", "PLB | Floor 1"] and len(p.fillable) == 4
    assert str(run / "generated_template.json") in p.inputs_text()


def test_whole_building_template_needs_no_model(tmp_path, monkeypatch):
    monkeypatch.setattr(rs, "model_facts", lambda p: pytest.fail("whole building reads no storeys"))
    p, run = project(tmp_path, template_mode="whole_building"), tmp_path / "run"
    t = rs.build_dynamic_template(p, run, chat_fn=lambda m: pytest.fail("whole building makes no model call"))
    assert t == {d: {"Whole building": [f"{d} | Whole building | Whole building"]} for d in ("HVAC", "PLB")}
    assert t == rs.whole_building_template(["HVAC", "PLB"])
    assert json.loads((run / "generated_template.json").read_text()) == t
    p.apply_runtime_overrides(run)
    assert p.tabs == ["HVAC | Whole building", "PLB | Whole building"] and len(p.fillable) == 2


def test_template_from_instructions(tmp_path, facts):
    (tmp_path / "BLOCK.md").write_text("One tab per storey; the risers get their own block.")
    p = project(tmp_path, template_mode="from_instructions")
    p.cfg["inputs"]["block_instructions"] = "BLOCK.md"
    seen = []
    answer = ('```json\n{"HVAC": {"Floor 1": ["HVAC | Floor 1 | Flats", "Risers", "Risers"], "Roof": []},'
              ' "Electrical": {"Floor 1": ["x"]}}\n```')
    t = rs.build_dynamic_template(p, tmp_path / "run", chat_fn=lambda m: seen.append(m) or answer)
    assert t == {"HVAC": {"Floor 1": ["HVAC | Floor 1 | Flats", "HVAC | Floor 1 | Risers"]}}
    prompt = seen[0][0]["content"]
    assert "risers get their own block" in prompt and "Basement" in prompt and "Supply air" in prompt
    assert rs.build_dynamic_template(p, tmp_path / "run", chat_fn=lambda m: pytest.fail("cached")) == t
    assert "block_instructions:1" not in dict(p.statements())          # instructions are not statements


def test_bad_answer_falls_back_to_storeys(tmp_path, facts):
    (tmp_path / "BLOCK_INSTRUCTIONS.md").write_text("Blocks by staircase.")
    p, run = project(tmp_path, template_mode="from_instructions"), tmp_path / "run"
    t = rs.build_dynamic_template(p, run, chat_fn=lambda m: "I cannot answer in JSON.")
    assert t == rs.storey_template(["HVAC", "PLB"], ["Basement", "Floor 1"])
    assert any("failed" in n for n in json.loads((run / "runtime_template" / "notes.json").read_text()))


def test_instructions_ask_for_their_own_disciplines_and_apartments_side_by_side(tmp_path, facts):
    """A discipline the instructions ask for is kept though the catalogue lacks it, one they do not name is dropped;
    blocks of one apartment sit side by side; the prompt holds which system is on which storey and what each
    catalogue discipline holds (2026-12-01)."""
    (tmp_path / "BLOCK.md").write_text("Ventilation in its own workbook and plumbing in its own workbook, floors in "
                                       "their own tabs.")
    p = project(tmp_path, template_mode="from_instructions")
    p.cfg["inputs"]["block_instructions"] = "BLOCK.md"
    seen = []
    answer = {"HVAC": {"Floor 1": ["P8", "P6", "P4", "T8", "T6", "T4", "General (T1, P1)"]},
              "Plumbing": {"Basement": ["Heating"]}, "Electrical": {"Floor 1": ["Lights"]}}
    t = rs.build_dynamic_template(p, tmp_path / "run", chat_fn=lambda m: seen.append(m) or json.dumps(answer))
    assert list(t) == ["HVAC", "Plumbing"] and t["Plumbing"] == {"Basement": ["Plumbing | Basement | Heating"]}
    assert [b.split(" | ")[-1] for b in t["HVAC"]["Floor 1"]] == ["General (T1, P1)", "P4", "T4", "P6", "T6", "P8", "T8"]
    notes = json.loads((tmp_path / "run" / "runtime_template" / "notes.json").read_text())
    assert any("'Plumbing'" in n and "kept" in n for n in notes) and any("'Electrical'" in n and "dropped" in n
                                                                         for n in notes)
    prompt = seen[0][0]["content"]
    assert '"Basement": ["Heating"]' in prompt and '"PLB": ["insulation", "pipe"]' in prompt
    assert "side by side" in prompt
    assert rs.normalise_template(answer, ["HVAC"])[0].keys() == {"HVAC"}            # the default remains strict
    assert rs.normalise_template(answer, ["HVAC"], allow_extra_disciplines=True)[0].keys() == {
        "HVAC", "Plumbing", "Electrical"}


def test_sort_template_blocks():
    ids = lambda *x: [f"V | F | {b}" for b in x]  # noqa: E731
    t = {"V": {"F": ids("Apt 4 (T4)", "Apt 3 (P3)", "Stairs", "Apt 4 (P4)", "Apt 3 (T3)"),
               "F2": ids("Floor 2 P6", "Floor 2 T4", "Floor 2 P4", "Floor 2 T6"), "R": ids("Roof")}}
    out = rs.sort_template_blocks(t)
    assert out["V"]["F"] == ids("Stairs", "Apt 3 (P3)", "Apt 3 (T3)", "Apt 4 (T4)", "Apt 4 (P4)")
    assert out["V"]["F2"] == ids("Floor 2 T4", "Floor 2 P4", "Floor 2 P6", "Floor 2 T6")   # the storey number is shared
    assert list(out["V"]) == ["F", "F2", "R"] and out["V"]["R"] == ids("Roof")


# ---------------------------------------------------------------- rules

def test_compile_rules_validates_against_the_pack(tmp_path):
    p, run = project(tmp_path, connectors={"family": "bend", "between": ["IfcDuctSegment"]}), tmp_path / "run"
    answer = {"rounding_rules": [{"stick_m": 0, "kinds": ["insulation"], "reason": "rules:2"},
                                 {"stick_m": 3, "families": ["duct_m"], "reason": "rules:1"},
                                 {"stick_m": -1, "kinds": ["pipe"]}, {"stick_m": 5, "kinds": ["nope"]},
                                 {"stick_m": 5, "name_regex": "("}],
              "not_filled": ["HVAC | S1", "HVAC | Nowhere"], "catalogue_snap": ["angle", "colour"],
              "connectors": {"family": "unknown", "between": ["IfcDuctSegment"]}, "notes": ["two rules compiled"]}
    calls = []
    res = rs.compile_rules(p, run, chat_fn=lambda m: calls.append(m) or json.dumps(answer))
    assert res["rounding_rules"] == [{"stick_m": 0.0, "kinds": ["insulation"], "reason": "rules:2"},
                                     {"stick_m": 3.0, "families": ["duct_m"], "reason": "rules:1"}]
    assert (res["not_filled"], res["catalogue_snap"], res["connectors"]) == (["HVAC | S1"], ["angle"], None)
    assert len(res["notes"]) == 7 and "3 m sticks" in calls[0][0]["content"]
    assert rs.compile_rules(p, run, chat_fn=lambda m: pytest.fail("cached")) == res
    p.apply_runtime_overrides(run)
    assert p.not_filled == {"HVAC | S1"} and p.fillable == set() and p.cfg["catalogue_snap"] == ["angle"]
    assert p.cfg["connectors"]["family"] == "bend"                     # the pack's own connector rule wins


def test_compile_output_options_and_scope_a_catch_all_stick(tmp_path):
    """"Remove any template tab that contains no elements" compiles into output_options, which the run applies; a
    stick rule that names no item rounds the straight-run kinds only, with a note (the 4 m valve of 2026-12-01)."""
    p, run = project(tmp_path, rounding={"stick_m": 3, "kinds": ["duct", "pipe"]}), tmp_path / "run"
    answer = {"rounding_rules": [{"stick_m": 4, "reason": "rules:1"}],
              "output_options": {"omit_empty_tabs": "yes", "omit_empty_blocks": None}, "notes": []}
    res = rs.compile_rules(p, run, chat_fn=lambda m: json.dumps(answer))
    assert res["rounding_rules"] == [{"stick_m": 4.0, "reason": "rules:1", "kinds": ["duct", "pipe"]}]
    assert any("names no item" in n for n in res["notes"])
    assert res["output_options"] == {"omit_empty_blocks": None, "omit_empty_tabs": True}
    p.apply_runtime_overrides(run)
    assert p.cfg["output_options"] == {"omit_empty_tabs": True}
    assert lines.output_options(p) == {"omit_empty_blocks": False, "omit_empty_tabs": True}   # fixed template
    bl = pd.DataFrame({"designation": ["DUCT 100", "BEND 100", "WRAP 15"], "unit": ["m", "m", "m"], "qty": [3.7, 0.3, 1]})
    assert lines.rounded(p, bl).tolist() == [4.0, 0.3, 1.0]
    p2 = project(tmp_path / "p2")
    assert rs.validate_rules({"output_options": "no"}, p2)["output_options"] == rs.EMPTY_RULES["output_options"]


def test_no_rules_no_call(tmp_path):
    p = project(tmp_path)
    (tmp_path / "RULES.md").write_text("  \n")
    res = rs.compile_rules(p, tmp_path / "run", chat_fn=lambda m: pytest.fail("no rules, no call"))
    assert res == rs.EMPTY_RULES


def test_apply_compiled_rules_connectors_and_unknown_tabs(tmp_path):
    p = project(tmp_path)
    p.apply_compiled_rules({"not_filled": ["HVAC | S1", "X | Y"], "connectors": {"family": "bend", "between": ["IfcA"]},
                            "rounding_rules": [{"stick_m": 6}]})
    assert p.cfg["not_filled"] == ["HVAC | S1"] and p.cfg["connectors"]["family"] == "bend"
    assert p.cfg["rounding_rules"] == [{"stick_m": 6}] and p.fillable == set()


# ---------------------------------------------------------------- rounding

def test_rounding_rules_per_family_kind_and_name(tmp_path):
    p = project(tmp_path)
    bl = pd.DataFrame({"designation": ["DUCT 100", "PIPE 15", "PIPE 22 PRE", "WRAP 15", "BEND 100", "DUCT 125"],
                       "unit": ["m", "m", "m", "m", "kpl", "m"], "qty": [3.7, 7.2, 7.2, 3.7, 2.0, 1.0]})
    assert lines.rounded(p, bl).tolist() == [6.0, 7.2, 7.2, 3.7, 2.0, 3.0]  # legacy: duct to 3 m sticks
    p.cfg["rounding_rules"] = [{"stick_m": 0, "name_contains": ["pre"]}, {"stick_m": 5, "kinds": ["pipe"]},
                               {"stick_m": 4, "families": ["duct_m"], "disciplines": ["HVAC"], "name_regex": r"100$"}]
    assert lines.rounded(p, bl).tolist() == [4.0, 10.0, 7.2, 3.7, 2.0, 3.0]  # DUCT 125: no rule, legacy 3 m


def test_statements_from_prose_and_numbered_lists(tmp_path):
    assert statement_texts("# Rules\n\nDucts come in 3 m\nsticks.\n\n## More\nInsulation is not rounded.\n") == [
        "Ducts come in 3 m sticks.", "Insulation is not rounded."]
    assert statement_texts("Intro line.\n1. First\n   continued\n2) Second\n* Third\n") == [
        "First continued", "Second", "Third"]
    p = project(tmp_path)
    (tmp_path / "C.txt").write_text("- a\n  b\n- c\n")
    p.cfg["inputs"]["conventions"] = "C.txt"
    assert p.statements() == [("rules:1", "Ducts come in 3 m sticks."), ("rules:2", "Insulation is not rounded."),
                              ("conventions:1", "a b"), ("conventions:2", "c")]


# ---------------------------------------------------------------- the run

def test_agent_folder_gets_the_run_files(tmp_path):
    from ifc_lca.mep import run

    run_dir = tmp_path / "run"
    (run_dir / "location").mkdir(parents=True)
    (run_dir / "generated_template.json").write_text(json.dumps({"HVAC": {"F1": ["HVAC | F1 | F1"]}}))
    (run_dir / "compiled_rules.json").write_text(json.dumps({"not_filled": ["HVAC | F1"]}))
    a = run.MepAgent.__new__(run.MepAgent)
    a.stage, a.run_dir, a.dir, a.project = "location", run_dir, run_dir / "location", project(tmp_path / "pack")
    args, _ = a.kernel_spec()
    assert args[0] == "location" and (a.dir / "generated_template.json").exists()
    assert (a.dir / "compiled_rules.json").exists() and a.project.fillable == set()
    assert str(a.dir / "generated_template.json") in a.project.inputs_text()


def test_join_reads_the_run_files_and_records_notes(tmp_path):
    p, run_dir = project(tmp_path / "pack"), tmp_path / "run"
    (run_dir / "location").mkdir(parents=True)
    (run_dir / "compiled_rules.json").write_text(json.dumps({**rs.EMPTY_RULES, "notes": ["nothing to compile"]}))
    (run_dir / "generated_template.json").write_text(json.dumps({"HVAC": {"F1": ["HVAC | F1 | F1"]}}))
    res = lines.join(p, run_dir / "location", [], run_dir / "join")
    assert res["compiled_rules_notes"] == ["nothing to compile"] and p.tabs == ["HVAC | F1"]


def test_lines_off_the_template_go_to_review(tmp_path):
    p = project(tmp_path / "pack")                                            # template: HVAC | S1 | S1 only
    bl = pd.DataFrame({"block": ["HVAC | S1 | S1", "HVAC | Whole building | Whole building"],
                       "designation": ["DUCT 100", "DUCT 125"], "unit": ["m", "m"], "elements": [2, 1]})
    items = lines.off_template_items(p, bl)
    assert len(items) == 1 and items[0]["members"] == 1 and items[0]["kind"] == "unsettled"
    assert "'HVAC | Whole building | Whole building', a block the template does not hold" in items[0]["what"]
    assert lines.off_template_items(p, bl.iloc[:1]) == []


def test_run_defaults():
    from ifc_lca.mep import run
    from tools import app_run

    a = run.parser().parse_args(["p"])
    assert (a.parallel, a.max_turns) == (8, 350)
    b = app_run.parser().parse_args(["p", "--tag", "t"])
    assert (b.parallel, b.max_turns, b.plan, b.no_plan) == (8, 350, False, False)
    arch = {"rooms_model": "data/p/model/ARCH.ifc"}
    assert app_run.wants_plan(b, arch) and not app_run.wants_plan(b, {})
    assert not app_run.wants_plan(b, {**arch, "plan_recipe": "r.json"})
    assert not app_run.wants_plan(app_run.parser().parse_args(["p", "--tag", "t", "--no-plan"]), arch)
    assert app_run.wants_plan(app_run.parser().parse_args(["p", "--tag", "t", "--plan"]), {**arch, "plan_recipe": "r"})
    assert not app_run.wants_plan(app_run.parser().parse_args(["p", "--tag", "t", "--stage", "classes"]), arch)
