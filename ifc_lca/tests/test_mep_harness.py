"""MEP takeoff harness (ifc_lca/mep, 2026-10-18): floor chain, location check, class check, join rounding, and the
rule that the harness code holds no project words (everything project-specific comes from the pack)."""

from __future__ import annotations

import json
import re
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import pytest

from ifc_lca.mep import facts, lines, location
from ifc_lca.mep.project import Project, norm
from ifc_lca.tests.four_table_fixture import DDL

MEP = Path(__file__).resolve().parents[1] / "mep"


# ---------------------------------------------------------------- floor chain

def _rel(con, rel_step, rel_class, member_attr, members, target_attr, target):
    for i, (m, mc) in enumerate(members):
        con.execute("INSERT INTO relationships VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                    [f"step:{rel_step}", rel_step, rel_class, member_attr, str(i), f"step:{m}", m, mc])
    con.execute("INSERT INTO relationships VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                [f"step:{rel_step}", rel_step, rel_class, target_attr, None, f"step:{target[0]}", target[0], target[1]])


def test_floor_chain_direct_parent_space_none(monkeypatch):
    con = duckdb.connect()
    con.execute(DDL)
    for step, cls, name in [(10, "IfcBuildingStorey", "S1"), (20, "IfcBuildingStorey", "S2"), (30, "IfcSpace", "R1"),
                            (40, "IfcBuilding", "B")]:
        con.execute("INSERT INTO elements VALUES (?, ?, ?, ?, ?)", [f"step:{step}", step, cls, None, name])
    _rel(con, 100, "IfcRelContainedInSpatialStructure", "RelatedElements", [(1, "IfcPipeSegment")],
         "RelatingStructure", (10, "IfcBuildingStorey"))
    _rel(con, 101, "IfcRelContainedInSpatialStructure", "RelatedElements", [(3, "IfcElementAssembly")],
         "RelatingStructure", (20, "IfcBuildingStorey"))
    _rel(con, 102, "IfcRelAggregates", "RelatedObjects", [(2, "IfcPipeSegment")], "RelatingObject",
         (3, "IfcElementAssembly"))
    _rel(con, 103, "IfcRelContainedInSpatialStructure", "RelatedElements", [(4, "IfcPipeSegment")],
         "RelatingStructure", (30, "IfcSpace"))
    _rel(con, 104, "IfcRelAggregates", "RelatedObjects", [(30, "IfcSpace")], "RelatingObject",
         (10, "IfcBuildingStorey"))
    _rel(con, 105, "IfcRelAggregates", "RelatedObjects", [(10, "IfcBuildingStorey"), (20, "IfcBuildingStorey")],
         "RelatingObject", (40, "IfcBuilding"))
    monkeypatch.setattr(facts, "connect", lambda model: con.cursor())
    monkeypatch.setattr(facts._views, "world_placement",
                        lambda c, toks: pd.DataFrame({"z": [0.0] * len(toks)}, index=pd.Index(toks, name="token")))
    fl, spatial = facts.floors("x", ["step:1", "step:2", "step:4", "step:5"])
    assert fl.loc["step:1"].tolist() == ["step:10", "direct"]
    assert fl.loc["step:2"].tolist() == ["step:20", "parent"]
    assert fl.loc["step:4"].tolist() == ["step:10", "direct+space"]
    assert fl.loc["step:5", "floor_via"] == "none"
    assert spatial.loc["step:30", "ifc_class"] == "IfcSpace"


# ---------------------------------------------------------------- project and fakes

def _project(tmp_path: Path) -> Project:
    template = {"A": {"T1": ["A | T1 | b1", "A | T1 | b2"], "T2": ["A | T2 | b3"]}, "B": {"T9": ["B | T9 | all"]}}
    (tmp_path / "template.json").write_text(json.dumps(template))
    (tmp_path / "vocabulary.yaml").write_text("families:\n- {kind: duct, unit: m, names_covered: [PIPE 10]}\n"
                                              "- {kind: insulation, unit: m, names_covered: [WRAP 10]}\n")
    cfg = {"model": "x", "template": "template.json", "not_filled": ["B | T9"],
           "inputs": {"vocabulary": "vocabulary.yaml"}, "rounding": {"stick_m": 3, "kinds": ["duct"]}}
    return Project("t", tmp_path, cfg)


class _O:
    def __init__(self):
        self.table = pd.DataFrame({"ifc_class": ["P", "P", "F"], "floor": ["S1", "S1", "S2"], "x": ["1", "50", "5"],
                                   "z": [0.0, 0.0, 3.0]}, index=pd.Index(["step:1", "step:2", "step:3"], name="token"))

    def storeys(self):
        return pd.DataFrame({"name": ["S1", "S2"]})


def _report(**kw):
    rep = {"storeys": [{"storey": "S1", "role": "floor", "tabs": ["A | T1"]},
                       {"storey": "S2", "role": "floor", "tabs": ["A | T2"]}],
           "rules": [{"rule_id": "R1", "where": [{"column": "x", "op": "lt", "value": 10}], "block": "A | T1 | b1",
                      "population": "west", "evidence": "x"},
                     {"rule_id": "R2", "where": [], "block": "A | T1 | b2", "population": "rest", "evidence": "x"}]}
    rep.update(kw)
    return rep


def test_location_first_match_and_storey_tab_flag(tmp_path):
    p, o = _project(tmp_path), _O()
    res = location.check(o, p, _report(), tmp_path / "c1")
    assert res["ok"], res["problems"]
    loc = pd.read_csv(tmp_path / "c1" / "location.csv", index_col="token", keep_default_na=False)
    assert loc.block.tolist() == ["A | T1 | b1", "A | T1 | b2", "A | T1 | b1"]
    assert loc.flag.tolist() == ["", "", "tab_not_given_for_its_storey"]  # S2 feeds A | T2 only
    assert res["template_blocks_with_no_element"] == ["A | T2 | b3"]


def test_location_problems(tmp_path):
    p, o = _project(tmp_path), _O()
    bad = _report(rules=[{"rule_id": "R1", "where": [{"column": "nope", "op": "present"}], "block": "B | T9 | all",
                          "population": "", "evidence": ""}], storeys=[])
    probs = " ".join(location.check(o, p, bad, tmp_path / "c2")["problems"])
    assert "unknown columns" in probs and "leaves empty" in probs and "storeys without a role" in probs
    partial = _report(rules=[_report()["rules"][0]])
    probs = location.check(o, p, partial, tmp_path / "c3")["problems"]
    assert any("match no rule" in x for x in probs)
    with pytest.raises(ValueError):
        location.Condition(column="x", op="gt", value="a")


# ---------------------------------------------------------------- class check and join

def _rows(**over):
    d = pd.DataFrame({"token": ["step:1", "step:2"], "outcome": ["bill", "bill"], "block": ["A | T1 | b1"] * 2,
                      "designation": ["PIPE 10"] * 2, "unit": ["m"] * 2, "qty": [1.2, 2.5], "rule": ["", ""]})
    for k, v in over.items():
        d[k] = v
    return d


def test_class_check(tmp_path):
    p = _project(tmp_path)
    loc = pd.DataFrame({"block": ["A | T1 | b1", "review"]}, index=pd.Index(["step:1", "step:2"], name="token"))
    mem = ["step:1", "step:2"]
    probs = " ".join(lines.check(p, loc, mem, _rows())["problems"])
    assert "left the block to review" in probs  # step:2 has no reason for its block
    ok = lines.check(p, loc, mem, _rows(block_reason=["", "nearest riser"]), out_dir=tmp_path / "k")
    assert ok["ok"] and ok["metres"] == 3.7 and ok["block_chosen_where_location_review"] == 1
    moved = _rows(block=["A | T1 | b2", "A | T1 | b1"], block_reason=["", "x"])
    assert any("differs from the location" in x for x in lines.check(p, loc, mem, moved)["problems"])
    dup = pd.concat([_rows(block_reason=["", "x"]), _rows(block_reason=["", "x"]).iloc[:1]])
    assert any("more than once" in x for x in lines.check(p, loc, mem, dup)["problems"])
    empty = _rows(block=["B | T9 | all"] * 2, block_reason=["x", "x"])
    assert any("not a fillable" in x for x in lines.check(p, loc, mem, empty)["problems"])
    der = [{"block": "A | T1 | b1", "designation": "SL", "unit": "kpl", "qty": 2, "convention": "c", "basis": ""}]
    assert any("no basis" in x for x in lines.check(p, loc, mem, _rows(block_reason=["", "x"]), der)["problems"])


def test_rounding_only_listed_kinds(tmp_path):
    p = _project(tmp_path)
    bl = pd.DataFrame({"designation": ["PIPE 10", "WRAP 10", "PIPE 10"], "unit": ["m", "m", "kpl"],
                       "qty": [3.7, 3.7, 2.0]})
    assert lines.rounded(p, bl).tolist() == [6.0, 3.7, 2.0]


# ---------------------------------------------------------------- generality

PROJECT_WORDS = r"kerros|krs\b|vesikatto|kellari|alapohja|rappu|asunnot|TK0\d|IV-|LVV|MagiCAD|FI_\w+"


@pytest.mark.parametrize("name", ["facts.py", "location.py", "lines.py", "kernel.py", "run.py", "project.py",
                                  "runtime_setup.py", "BRIEF_location.md", "BRIEF_class.md"])
def test_harness_code_holds_no_project_words(name):
    text = (MEP / name).read_text()
    hits = sorted(set(m.group(0) for m in re.finditer(PROJECT_WORDS, text, re.I)))
    assert not hits, f"{name}: {hits}"


def test_location_check_that_places_nothing_cannot_be_handed_in():
    from ifc_lca.mep.run import MepAgent

    a = MepAgent.__new__(MepAgent)
    a.stage = "location"
    assert a._places_nothing({"elements": 5, "to_review": 5})
    assert not a._places_nothing({"elements": 5, "to_review": 4})
    a.stage = "class"
    assert a._places_nothing({"outcomes": {"review": 3, "exclude": 2}})  # nothing billed, work left in review
    assert not a._places_nothing({"outcomes": {"exclude": 5}})
    assert not a._places_nothing({"outcomes": {"bill": 1, "review": 4}})


def test_class_check_shows_billed_quantity_per_element(tmp_path):
    p = _project(tmp_path)
    loc = pd.DataFrame({"block": ["A | T1 | b1"] * 2}, index=pd.Index(["step:1", "step:2"], name="token"))
    res = lines.check(p, loc, ["step:1", "step:2"], _rows(qty=[1.2, 2500.0]))
    assert res["billed_per_element"]["m"]["max"] == 2500.0 and res["billed_per_element"]["m"]["max_token"] == "step:2"


def test_submit_gates(tmp_path, monkeypatch):
    from ifc_lca.mep import run

    a = run.MepAgent.__new__(run.MepAgent)
    a.confirmed, a.dir, a.project, a.notes = set(), tmp_path, None, []
    a.tools = run.tools("class")
    monkeypatch.setattr(a, "_peer_refusal", lambda res: None, raising=False)
    sections = {s: "x" for s in run.SECTIONS}
    nothing = {"check_id": 1, "ok": True, "problems": [], "outcomes": {"exclude": 70, "review": 9}}
    monkeypatch.setattr(a, "_check", lambda cid: (nothing, None), raising=False)
    monkeypatch.setattr(a, "write_final", lambda res, args: None, raising=False)
    a.stage = "class"
    (tmp_path / "PROJECT_RULES.md").write_text("# r\n- first rule\n  continued\n- second rule\n")
    a.project = _project(tmp_path)
    a.project.cfg["inputs"]["rules"] = "PROJECT_RULES.md"
    nothing["per_rule"] = {"R_mod": {"exclude": 70}}
    cst = [{"id": "rules:1", "rule_ids": ["R_mod"], "note": ""}, {"id": "rules:2", "rule_ids": [], "note": "n/a"}]
    assert "submit again" in a.check_submit({"check_id": 1, "statements": cst, **sections}, forced=False)
    assert "statements" in a.check_submit({"check_id": 1, "statements": cst[:1], **sections}, forced=False)
    assert a.check_submit({"check_id": 1, "statements": cst, **sections}, forced=False) is None  # confirmed
    a.stage = "location"
    assert a.project.statements() == [("rules:1", "first rule continued"), ("rules:2", "second rule")]
    loc = {"check_id": 2, "ok": True, "problems": [], "elements": 3, "to_review": 1, "per_rule": {"R1": {}},
           "template_blocks_with_no_element": ["A | T2 | b3"]}
    monkeypatch.setattr(a, "_check", lambda cid: (loc, None), raising=False)
    assert "empty_blocks" in a.check_submit({"check_id": 2, **sections}, forced=False)
    ok = {"check_id": 2, "empty_blocks": [{"block": "A | T2 | b3", "reason": "no such part"}], **sections}
    assert "facts_note" in a.check_submit(ok, forced=False)  # the location step says how far its facts hold
    ok["facts_note"] = "cells hold on every floor"
    assert a.check_submit(ok, forced=False) is None  # the location stage traces no statements
    loc.update(check_id=3, to_review=2)  # most elements in review: confirmed once
    assert "review" in a.check_submit(ok, forced=False) and a.check_submit(ok, forced=False) is None


def test_unconverted_lengths_are_a_problem(tmp_path):
    p = _project(tmp_path)
    loc = pd.DataFrame({"block": ["A | T1 | b1"] * 2}, index=pd.Index(["step:1", "step:2"], name="token"))
    raw = pd.DataFrame({"pset:G/Length": [1200.0, 2500.0]}, index=pd.Index(["step:1", "step:2"], name="token"))
    bad = lines.check(p, loc, ["step:1", "step:2"], _rows(qty=[1200.0, 2500.0]), raw_lengths=raw, unit_factor=0.001)
    assert any("not converted" in x for x in bad["problems"])
    good = lines.check(p, loc, ["step:1", "step:2"], _rows(qty=[1.2, 2.5]), raw_lengths=raw, unit_factor=0.001)
    assert good["ok"]
    assert lines.unconverted(_rows(qty=[1200.0, 2500.0]).assign(outcome="bill"), raw, 1.0) == {}  # metre project


def test_prerounded_metres_are_a_problem(tmp_path):
    p = _project(tmp_path)
    mem = ["step:1", "step:2"]
    loc = pd.DataFrame({"block": ["A | T1 | b1"] * 2}, index=pd.Index(mem, name="token"))
    feats = pd.DataFrame({"geom:length_m": [3.8, 2.5], "rule_ok": ["1", "1"]}, index=pd.Index(mem, name="token"))

    # 1. Legacy rounding (stick_m=3, kinds=[duct]): pre-rounded 6.0 on 3.8 m is refused; measured 3.8 passes
    bad = lines.check(p, loc, mem, _rows(qty=[6.0, 2.5], rule=["R1", "R1"]), features=feats)
    assert not bad["ok"] and any("pre-rounded" in x for x in bad["problems"])
    assert lines.check(p, loc, mem, _rows(qty=[3.8, 2.5], rule=["R1", "R1"]), features=feats)["ok"]

    # 2. Compiled rounding_rules: stick_m=3 refused on duct, stick_m=0 allowed on insulation; 5 m join rounds 3.8 -> 5.0
    p.apply_compiled_rules({"rounding_rules": [
        {"stick_m": 0, "kinds": ["insulation"], "reason": "no wrap rounding"},
        {"stick_m": 3, "kinds": ["duct"], "reason": "3m sticks"},
    ]})
    assert any("pre-rounded" in x for x in lines.check(
        p, loc, mem, _rows(qty=[6.0, 2.5], rule=["R1", "R1"]), features=feats)["problems"])
    assert lines.check(p, loc, mem, _rows(designation=["WRAP 10", "PIPE 10"], qty=[3.0, 2.5], rule=["R1", "R1"]),
                       features=feats)["ok"]
    p.apply_compiled_rules({"rounding_rules": [{"stick_m": 5, "kinds": ["duct"], "reason": "5m sticks"}]})
    bl = pd.DataFrame({"designation": ["PIPE 10"], "unit": ["m"], "qty": [3.8]})
    assert lines.rounded(p, bl).tolist() == [5.0]

    # 3. True exact-length 3.0 m and 6.0 m elements pass without false positives
    p = _project(tmp_path)
    exact = pd.DataFrame({"geom:length_m": [3.0, 6.0]}, index=pd.Index(mem, name="token"))
    assert lines.check(p, loc, mem, _rows(qty=[3.0, 6.0], rule=["R1", "R1"]), features=exact)["ok"]

    # 4. Fallback to raw_lengths when features=None
    raw = pd.DataFrame({"pset:G/Length": [3800.0, 2500.0]}, index=pd.Index(mem, name="token"))
    assert any("pre-rounded" in x for x in lines.check(
        p, loc, mem, _rows(qty=[6.0, 2.5]), raw_lengths=raw, unit_factor=0.001)["problems"])

    # 5. Unrelated large LengthMeasure (Elevation=15.0 m) does not mask geom:length_m pre-rounding
    raw_elev = pd.DataFrame({"pset:G/Elevation": [15000.0, 15000.0]}, index=pd.Index(mem, name="token"))
    assert any("pre-rounded" in x for x in lines.check(
        p, loc, mem, _rows(qty=[6.0, 2.5], rule=["R1", "R1"]),
        raw_lengths=raw_elev, unit_factor=0.001, features=feats)["problems"])


def test_scope_contradictions_find_a_rule_applied_in_one_class_only():
    toks = [f"step:{i}" for i in range(80)]
    table = pd.DataFrame({"status": ["M"] * 20 + ["S"] * 20 + ["M"] * 25 + ["S"] * 15},
                         index=pd.Index(toks, name="token"))
    outs = pd.DataFrame({"token": toks, "ifc_class": ["A"] * 40 + ["B"] * 40,
                         "outcome": ["exclude"] * 20 + ["bill"] * 20 + ["bill"] * 40,
                         "rule": ["mod"] * 20 + [""] * 60})
    found = lines.scope_contradictions(table, outs)
    assert len(found) == 1 and found[0]["where"] == "status = M" and found[0]["members"] == 25
    outs.loc[40:64, "outcome"] = "exclude"  # B applies the rule too
    assert lines.scope_contradictions(table, outs) == []


def test_unit_must_match_the_vocabulary_family(tmp_path):
    p = _project(tmp_path)
    loc = pd.DataFrame({"block": ["A | T1 | b1"] * 2}, index=pd.Index(["step:1", "step:2"], name="token"))
    res = lines.check(p, loc, ["step:1", "step:2"], _rows(designation=["WRAP 10"] * 2, unit=["kpl"] * 2, qty=[1, 1]))
    assert any("vocabulary family" in x for x in res["problems"])


def test_inline_fields_are_recovered():
    from ifc_lca.mep.run import unpack_inline_fields

    keys = {"check_id", "checks", "unsure", "review", "empty_blocks"}
    args = {"check_id": 3, "checks": 'ok</checks>\n<parameter name="unsure">a b</unsure>\n<parameter name="review">'
            '[{"where": "x"}]</parameter>\n<parameter name="other">[]', "empty_blocks": [{"block": "b"}]}
    f = unpack_inline_fields(args, keys)
    assert f["checks"] == "ok" and f["unsure"] == "a b" and f["review"] == [{"where": "x"}]
    assert f["empty_blocks"] == [{"block": "b"}] and "other" not in f
    assert unpack_inline_fields({"checks": "plain text"}, keys) == {"checks": "plain text"}


def test_scope_contradictions_ignore_position():
    toks = [f"step:{i}" for i in range(80)]
    table = pd.DataFrame({"storey": ["K9"] * 20 + ["K1"] * 20 + ["K9"] * 25 + ["K1"] * 15},
                         index=pd.Index(toks, name="token"))
    outs = pd.DataFrame({"token": toks, "ifc_class": ["A"] * 40 + ["B"] * 40,
                         "outcome": ["exclude"] * 20 + ["bill"] * 60, "rule": ["boxes"] * 20 + [""] * 60})
    assert lines.scope_contradictions(table, outs) == []


def test_infinite_quantity_is_a_problem(tmp_path):
    p = _project(tmp_path)
    loc = pd.DataFrame({"block": ["A | T1 | b1"] * 2}, index=pd.Index(["step:1", "step:2"], name="token"))
    res = lines.check(p, loc, ["step:1", "step:2"], _rows(qty=[1.0, float("inf")]))
    assert any("not finite" in x for x in res["problems"])


# ---------------------------------------------------------------- cross-class facts (2026-10-19)

def _outcomes():
    return pd.DataFrame({"token": ["step:1", "step:2", "step:3", "step:4"], "outcome": ["bill"] * 3 + ["exclude"],
                         "rule": [""] * 4, "block": ["A | T1 | b1", "A | T1 | b2", "A | T1 | b1", "A | T1 | b2"],
                         "ifc_class": ["Duct", "Wrap", "Wrap", "Wrap"]})


def _billed(**over):
    b = pd.DataFrame({"token": ["step:1", "step:2", "step:3", "step:5"], "designation": ["D", "W", "W", "P"],
                      "unit": ["m", "m", "m", "kpl"], "qty": [1.0, 1.0, 1.0, 1.0],
                      "block": ["A | T1 | b2", "A | T1 | b1", "A | T1 | b1", "A | T1 | b1"],
                      "block_reason": ["series rule", "", "", ""], "ifc_class": ["Duct", "Wrap", "Wrap", "Piece"],
                      "relocated": [False] * 4, "seen_block": ["A | T1 | b1"] * 4, "loc_block": ["A | T1 | b1"] * 4})
    for k, v in over.items():
        b[k] = v
    return b


def test_a_covering_billed_apart_from_what_it_covers_goes_to_review():
    cov = pd.DataFrame({"covering": ["step:2", "step:3"], "covered": ["step:1", "step:4"]})  # step:4 not billed
    f = lines.final_blocks(_billed(), cov).set_index("token")
    assert f.loc["step:2", "final_block"] == "A | T1 | b1"  # no fixed rule moves a covering (2026-10-22)
    assert f.loc["step:2", "host_block"] == "A | T1 | b2"
    assert f.loc["step:1", "block_via"] == "class"  # the class agent's move stands without a later location step
    items = lines.block_items(f.reset_index())
    assert any("does not bill" in i["what"] and i["members"] == 1 for i in items)
    assert any("cover elements billed on A | T1 | b2" in i["what"] for i in items)
    assert any("block set by the class agent" in i["what"] for i in items)


def test_a_later_location_step_owns_the_block():
    b = _billed(relocated=[True] * 4, loc_block=["A | T1 | b2", "A | T1 | b2", "A | T1 | b1", "A | T1 | b2"])
    cov = pd.DataFrame({"covering": ["step:2"], "covered": ["step:1"]})
    f = lines.final_blocks(b, cov).set_index("token")
    assert f.loc["step:5", "final_block"] == "A | T1 | b2" and f.loc["step:5", "block_via"] == "location"
    assert f.loc["step:1", "final_block"] == "A | T1 | b2"  # the move was taken: no review item for it
    assert f.loc["step:2", "final_block"] == "A | T1 | b2"  # the location step put the covering with its element
    items = lines.block_items(f.reset_index())
    assert not any("block set by the class agent" in i["what"] or "cover elements" in i["what"] for i in items)
    prop = location.proposals(_billed())
    assert prop.to_dict("records") == [{"token": "step:1", "ifc_class": "Duct", "from_block": "A | T1 | b1",
                                        "to_block": "A | T1 | b2", "reason": "series rule"}]


def test_location_rule_can_follow_the_covered_element(tmp_path):
    p, o = _project(tmp_path), _O()
    o.table["covers"] = [None, "step:1", None]
    rules = [{"rule_id": "C", "where": [{"column": "covers", "op": "present"}], "block": location.COVERED,
              "population": "coverings", "evidence": "IfcRelCoversBldgElements"}] + _report()["rules"]
    res = location.check(o, p, _report(rules=rules), tmp_path / "c")
    assert res["ok"], res["problems"]
    loc = pd.read_csv(tmp_path / "c" / "location.csv", index_col="token", keep_default_na=False)
    assert loc.loc["step:2", "block"] == "A | T1 | b1"  # the block of step:1 (x < 10)
    assert res["coverings_on_another_block"]["elements"] == 0
    res = location.check(o, p, _report(), tmp_path / "d")  # without it: a fact, not a problem
    assert res["ok"] and res["coverings_on_another_block"]["elements"] == 1
    lone = [{**rules[0], "where": []}] + _report()["rules"]  # elements that cover nothing
    assert any("no element to follow" in x for x in location.check(o, p, _report(rules=lone), tmp_path / "e")["problems"])


def test_location_rule_can_follow_the_nearest_segment_and_touching_is_counted(tmp_path):
    p, o = _project(tmp_path), _O()
    o.table["near:Seg"] = [None, None, "step:1"]  # step:3 sits on step:1
    o.table["near:Seg:gap_m"] = [None, None, 0.01]
    o.table["ifc_class"] = ["Seg", "Seg", "F"]
    res = location.check(o, p, _report(), tmp_path / "a")  # step:3 on b1 by R1 (x < 10), like step:1: no fact
    assert res["ok"] and res["touching_a_segment_on_another_block"] == {}
    rules = [{"rule_id": "R0", "where": [{"column": "x", "op": "equals", "value": "1"}], "block": "A | T1 | b2",
              "population": "", "evidence": ""}] + _report()["rules"]
    res = location.check(o, p, _report(rules=rules), tmp_path / "b")
    assert res["touching_a_segment_on_another_block"]["near:Seg"]["elements"] == 1
    fol = [{"rule_id": "F", "where": [{"column": "ifc_class", "op": "equals", "value": "F"}],
            "block": "follow:near:Seg", "population": "", "evidence": ""}] + rules
    res = location.check(o, p, _report(rules=fol), tmp_path / "c")
    loc = pd.read_csv(tmp_path / "c" / "location.csv", index_col="token", keep_default_na=False)
    assert res["ok"] and loc.loc["step:3", "block"] == "A | T1 | b2" == loc.loc["step:1", "block"]
    assert res["touching_a_segment_on_another_block"] == {}
    bad = [{**fol[0], "block": "follow:nope"}] + rules
    assert any("not in o.table" in x for x in location.check(o, p, _report(rules=bad), tmp_path / "d")["problems"])


def test_billed_names_come_from_the_catalogue(tmp_path):
    p = _project(tmp_path)
    loc = pd.DataFrame({"block": ["A | T1 | b1"] * 2}, index=pd.Index(["step:1", "step:2"], name="token"))
    mem = ["step:1", "step:2"]
    assert lines.check(p, loc, mem, _rows())["ok"]  # PIPE 10 is a catalogue name
    made_up = _rows(designation=["PIPE 10", "PIPE 12"])
    res = lines.check(p, loc, mem, made_up)
    assert any("not in the catalogue" in x and "PIPE 10" in x for x in res["problems"])  # closest name shown
    assert res["off_catalogue_unanswered"]["PIPE 12"]["closest"][0] == "PIPE 10"
    vague = lines.check(p, loc, mem, made_up, off_catalogue={"PIPE 12": {"family": "nope", "evidence": "x"}})
    assert any("off_catalogue answers" in x for x in vague["problems"])
    p.vocabulary["families"][0]["id"] = "pipe"
    ok = lines.check(p, loc, mem, made_up, off_catalogue={"PIPE 12": {"family": "pipe", "evidence": "d 12 mm"}})
    assert ok["ok"] and ok["off_catalogue"]["PIPE 12"]["family"] == "pipe"
    wrong_unit = made_up.assign(unit="kpl", qty=1.0)                 # a family in another unit: review is the way out, not a new unit
    refused = lines.check(p, loc, mem, wrong_unit, off_catalogue={"PIPE 12": {"family": "pipe", "evidence": "its data"}})
    assert any("send its elements to review" in x and "never change the unit or the quantity" in x for x in refused["problems"])
    der = [{"block": "A | T1 | b1", "designation": "SLEEVE", "unit": "kpl", "qty": 2, "convention": "c", "basis": "b"}]
    assert any("SLEEVE" in x for x in lines.check(p, loc, mem, _rows(), der)["problems"])  # derived lines too


def test_a_listed_size_at_another_angle_must_be_mapped_not_answered(tmp_path):
    p = _project(tmp_path)
    p.vocabulary["families"].append({"id": "bend", "kind": "bend", "unit": "kpl", "pattern": "BEND <angle> <d>",
                                     "parameters": {"angle": {"values_seen": [15, 30, 45, 90]}, "d": {}},
                                     "names_covered": ["BEND 45 35", "BEND 90 35", "BEND 45 22"]})
    p.cfg["catalogue_snap"] = ["angle"]
    loc = pd.DataFrame({"block": ["A | T1 | b1"] * 2}, index=pd.Index(["step:1", "step:2"], name="token"))
    rows = _rows(designation=["BEND 18 35", "BEND 18 12"], unit=["kpl"] * 2, qty=[1, 1])
    ans = {d: {"family": "bend", "evidence": "angle 18 from the model"} for d in ("BEND 18 35", "BEND 18 12")}
    res = lines.check(p, loc, ["step:1", "step:2"], rows, off_catalogue=ans)
    msg = " ".join(res["problems"])
    assert "BEND 18 35: the catalogue lists this size" in msg and "BEND 45 35" in msg
    assert "BEND 18 12:" not in msg  # size 12 is not in the catalogue: the answer stands, the line goes to review
    p.cfg["catalogue_snap"] = []
    assert lines.check(p, loc, ["step:1", "step:2"], rows, off_catalogue=ans)["ok"]


def test_room_columns_smallest_containing_space_first():
    from shapely.geometry import box

    from ifc_lca.mep import rooms

    sp = pd.DataFrame({"name": ["K1", "APT", "UP"], "long_name": ["kitchen", "flat", "attic"],
                       "storey": ["F1", "F1", "F2"], "level_z": [0.0, 0.0, 3.0], "z0": [0.0, 0.0, 3.0],
                       "z1": [3.0, 3.0, 6.0],
                       "area": [4.0, 100.0, 100.0], "footprint": [box(0, 0, 2, 2), box(0, 0, 10, 10), box(0, 0, 10, 10)],
                       "P/letter": [None, "A", None]})
    t = pd.DataFrame({"x": [1000, 5000, 15000, 1000, 1000, 1000], "y": [1000, 5000, 5000, 1000, None, 1000],
                      "z": [2500, 0, 0, 3200, 0, 7000]}, index=[f"step:{i}" for i in range(6)])
    r = rooms.element_rooms(t, sp, 0.001)  # model unit mm
    assert r.loc["step:0", ["room:in", "room1:name", "room2:name", "room2:P/letter"]].tolist() == [2, "K1", "APT", "A"]
    assert r.loc["step:1", "room1:name"] == "APT" and r.loc["step:1", "room1:distance"] == 0
    assert r.loc["step:2", "room1:name"] == "APT" and r.loc["step:2", "room1:distance"] == pytest.approx(5000)
    assert r.loc["step:3", ["room:level", "room1:name"]].tolist() == ["F2", "UP"]  # its z is in the upper band
    assert pd.isna(r.loc["step:4", "room:level"])  # no position, no room
    # above the top space (a roof over it): not in it; the space below is the nearest, 1 m under the element
    assert r.loc["step:5", ["room:in", "room1:name", "room1:distance", "room1:above_top"]].tolist() == [0, "UP", 0, 1000]


def test_arch_cells_walls_and_decks_from_geometry():
    """Two rooms split by a wall, a shaft walled off inside room B (no space describes it), a floor slab and a roof."""
    from shapely.geometry import box

    from ifc_lca.mep import arch

    def slab(x0, y0, x1, y1, z0, z1):  # top and bottom faces are enough for the vertical ray
        q = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], float)
        f = [np.c_[q[[0, 1, 2]], [z, z, z]] for z in (z0, z1)] + [np.c_[q[[0, 2, 3]], [z, z, z]] for z in (z0, z1)]
        return np.array(f)

    ring = box(0, 0, 10, 5).difference(box(0.2, 0.2, 9.8, 4.8))
    shaft = box(7.95, 2.95, 9.05, 4.05).difference(box(8, 3, 9, 4))
    rows = [("separator", "IfcWall", "outer", ring, 0.0, 3.0, None), ("separator", "IfcWall", "inner",
            box(4.9, 0.2, 5.1, 4.8), 0.0, 3.0, None), ("separator", "IfcWall", "kotelo", shaft, 0.0, 3.0, None),
            ("deck", "IfcSlab", "floor", box(0, 0, 10, 5), -0.2, 0.0, slab(0, 0, 10, 5, -0.2, 0.0)),
            ("deck", "IfcRoof", "roof", box(0, 0, 10, 5), 3.0, 3.3, slab(0, 0, 10, 5, 3.0, 3.3))]
    sol = pd.DataFrame([{"role": r, "class": c, "name": n, "type": n, "part_of": None, "footprint": fp, "z0": z0,
                         "z1": z1, "thickness": 2 * fp.area / fp.length, "tris": tr} for r, c, n, fp, z0, z1, tr in rows])
    levels = pd.DataFrame({"z": [0.0], "name": ["F1"]})
    sp = pd.DataFrame({"name": ["A1", "B1"], "long_name": ["room", "room"], "level_z": [0.0, 0.0], "area": [22.6, 21.4],
                       "footprint": [box(0.2, 0.2, 4.9, 4.8), box(5.1, 0.2, 9.8, 4.8).difference(box(7.95, 2.95, 9.05, 4.05))]})
    cel = arch.cells(sol, levels, sp)
    assert len(cel) == 3 and sorted(cel["space:name"].fillna("-")) == ["-", "A1", "B1"]
    shaft_id = cel.loc[cel.space_share == 0, "id"].item()
    assert "kotelo x" in cel.loc[cel.id == shaft_id, "walls"].item()
    pos = pd.DataFrame({"cx": [2, 5, 8.5, 2], "cy": [2, 2, 3.5, 2], "cz": [1, 1, 1, 4]},
                       index=[f"step:{i}" for i in range(4)], dtype=float)
    e = arch.element_arch(pos, sol, cel, levels)
    assert e.loc["step:0", ["cell1:space:name", "cell1:distance"]].tolist() == ["A1", 0]
    assert e.loc["step:1", ["wall1:name", "wall1:distance"]].tolist() == ["inner", 0]
    assert {e.loc["step:1", "cell1:spaces"][:2], e.loc["step:1", "cell2:spaces"][:2]} == {"A1", "B1"}  # both sides
    assert e.loc["step:2", "cell1:id"] == shaft_id and e.loc["step:2", "cell2:spaces"].startswith("B1")
    assert e.loc["step:0", ["below:name", "below:gap", "above:name", "above:gap", "above:count"]].tolist() == \
        ["floor", 1.0, "roof", 2.0, 1]
    assert e.loc["step:3", ["above:count", "below:name"]].tolist() == [0, "roof"]  # on the roof
    assert e.loc["step:3", "below:gap"] == pytest.approx(0.7)


def test_draw_plans_with_no_rooms_returns_empty(tmp_path):
    from ifc_lca.mep import arch

    model = "empty_rooms"
    pd.DataFrame().to_parquet(tmp_path / f"{model}__cells.parquet")
    pd.DataFrame({"role": ["separator"], "z0_m": [0.0], "z1_m": [3.0],
                  "footprint_wkt": ["POLYGON ((0 0, 1 0, 1 1, 0 1, 0 0))"]}).to_parquet(
        tmp_path / f"{model}__arch.parquet")
    pd.DataFrame({"cx": [0.5], "cy": [0.5], "cell:level": ["F1"]},
                 index=pd.Index(["step:1"], name="token")).to_parquet(tmp_path / f"{model}__rooms.parquet")
    pd.DataFrame({"token": ["step:1"], "block": ["A | T1 | b1"]}).to_csv(tmp_path / "location.csv", index=False)
    assert arch.draw_plans(model, tmp_path, tmp_path, 1.0) == []


def test_arch_quality_side_by_side_spaces_and_block_disagreement():
    """One walled room holding two apartments' spaces side by side (a wall the model lacks) inside an outline space
    around both; a second room with one space; the quality facts and the blocks against the cells."""
    from shapely.geometry import box

    from ifc_lca.mep import arch

    ring = box(0, 0, 20, 5).difference(box(0.2, 0.2, 19.8, 4.8))
    sol = pd.DataFrame([{"role": "separator", "class": "IfcWall", "name": n, "type": n, "part_of": None,
                         "footprint": fp, "z0": 0.0, "z1": 3.0, "thickness": 0.2, "tris": None}
                        for n, fp in (("outer", ring), ("inner", box(9.9, 0.2, 10.1, 4.8)))])
    levels = pd.DataFrame({"z": [0.0], "name": ["F1"]})
    sp = pd.DataFrame({"name": ["A1", "B1", "AB", "C1"], "long_name": ["flat", "flat", "outline", "flat"],
                       "level_z": [0.0] * 4, "area": [22.0, 22.0, 44.0, 45.0],
                       "footprint": [box(0.2, 0.2, 5, 4.8), box(5, 0.2, 9.9, 4.8), box(0.2, 0.2, 9.9, 4.8),
                                     box(10.1, 0.2, 19.8, 4.8)]})
    cel = arch.cells(sol, levels, sp)
    two = cel[cel.n_side_by_side >= 2]
    assert len(cel) == 2 and len(two) == 1 and two.side_by_side.item() == "A1 flat (in AB); B1 flat (in AB)"
    assert not two.side_by_side_across.item()  # one outline around both: an open plan, not two units
    pos = pd.DataFrame({"cx": [2, 3, 4, 7, 12, 13, 14, 15, 16, 17, 30.0], "cy": [2.0] * 11, "cz": [1.0] * 11},
                       index=[f"step:{i}" for i in range(11)])
    e = arch.element_arch(pos, sol, cel, levels)
    cen = {"IfcWall": {"elements": 2, "role": "separator"}, "IfcBuildingElementProxy": {"elements": 40, "role": None}}
    q = arch.quality(sol, cel, sp, levels, cen, pos.join(e),
                     pd.DataFrame({"name": ["1. krs", "2. krs"], "z": [0.05, 3.1]}))
    lv = q["levels"][0]
    assert lv["space_area_in_cells"] == pytest.approx(1.0, abs=0.01) and lv["cells_side_by_side"] == 1
    assert lv["cells_across"] == 0
    sp2 = sp.copy()  # the outline encloses A1 only: B1 lies outside it (a unit and a corridor in one cell)
    sp2.loc[sp2["name"] == "AB", "footprint"] = box(0.2, 0.2, 5.2, 4.8)
    assert arch.cells(sol, levels, sp2).side_by_side_across.sum() == 1
    assert q["elements"]["in_cell"] == pytest.approx(10 / 11, abs=1e-3) and q["elements"]["in_outline"] < 1
    assert q["mep_storeys"][0]["offset_m"] == pytest.approx(0.05) and q["mep_storeys"][1]["nearest_level"] == "F1"
    txt = arch.quality_text(q)
    assert "IfcBuildingElementProxy 40" in txt and "| F1 |" in txt
    t = pos.join(e).assign(floor="1. krs")
    block = pd.Series(["IV | F1 | flat"] * 9 + ["IV | F1 | common", "IV | F1 | flat"], index=t.index)
    block["step:4"] = "LVV | F1 | sewer"  # another discipline in the same cell is not compared with IV
    d = location.disagreement(t, block)
    assert d["cell1:id"]["elements"] == 1 and "1 on IV | F1 | common, 4 of 5" in d["cell1:id"]["examples"][0]
    assert d["cell1:id"]["by_discipline"] == {"IV": 1}
    assert d["cell1:id"]["groups"] == 1 and "step:10" not in t.index[t["cell1:distance"] == 0]  # outside: not counted


def test_move_answers_must_match_the_check():
    prop = pd.DataFrame({"token": [f"step:{i}" for i in range(4)] + ["step:9"], "ifc_class": ["Duct"] * 5,
                         "from_block": ["a"] * 4 + ["c"], "to_block": ["b"] * 4 + ["d"], "reason": [""] * 5})
    on_b = pd.Series(["b"] * 4 + ["c"], index=prop.token)
    assert len(location.move_answers(prop, on_b, [])) == 1  # the group of 4 needs an answer; the single move not
    assert location.move_answers(prop, on_b, [{"from_block": "a", "to_block": "b", "decision": "taken",
                                               "why": "rule R2"}]) == []
    assert "answered 'kept'" in location.move_answers(prop, on_b, [{"from_block": "a", "to_block": "b",
                                                                    "decision": "kept", "why": "x"}])[0]


def test_line_billed_from_two_sources():
    ln = pd.DataFrame({"block": ["b1", "b1", "b1", "b2", "b2"], "designation": ["SET", "SET", "PIPE", "SL", "SL"],
                       "unit": ["kpl", "kpl", "m", "kpl", "kpl"],
                       "source": ["elements", "derived", "elements", "elements", "derived"],
                       "qty": [5, 5, 3.0, 2, 19], "elements": [5, 0, 2, 2, 0],
                       "ifc_class": ["Heater", "Pipe", "Pipe", "Fitting", "Fitting"]})
    sh = lines.shared_lines(ln)
    assert sorted(set(zip(sh.block, sh.designation))) == [("b1", "SET"), ("b2", "SL")]  # PIPE has one source
    assert {tuple(i["billing_classes"]) for i in lines.shared_items(sh)} == {("Heater", "Pipe"), ("Fitting",)}


def test_precedence_of_inputs_is_shown(tmp_path):
    p = _project(tmp_path)
    (tmp_path / "rules.md").write_text("- a\n")
    p.cfg["inputs"]["rules"] = "rules.md"
    assert "disagree" not in p.inputs_text()
    p.cfg["precedence"] = ["rules", "nope", "vocabulary"]
    assert p.precedence == ["rules", "vocabulary"] and "rules > vocabulary" in p.inputs_text()


# ---------------------------------------------------------------- block titles of an E-BOM workbook

def test_workbook_section_below_a_gap_is_read_but_side_notes_are_not():
    from ifc_lca.mep import workbook as wb

    def grid(rows):
        g = [list(r) + [None] * (3 - len(r)) for r in rows]
        return g, (lambda r, c: wb._s(g[r][c]) if 0 <= r < len(g) and 0 <= c < len(g[r]) else "")

    g, cell = grid([["PIPE 10", 3], [None], [None], [None], ["Second section"], ["PIPE 20", 4]])
    assert wb._next_section(g, cell, 2, 0) == 4
    g, cell = grid([["PIPE 10", 3], [None], [None], ["pipe 20", 171]])  # a loose note with a number
    assert wb._next_section(g, cell, 2, 0) is None
    g, cell = grid([["PIPE 10", 3], [None], [None], ["Next block"], ["Designation", "Quantity"], ["PIPE 20", 4]])
    assert wb._next_section(g, cell, 2, 0) is None


def test_workbook_blocks_become_the_template(tmp_path):
    """Blocks side by side and below each other, a stacked section, and the two title rows of a plumbing workbook."""
    import openpyxl

    from ifc_lca.mep import workbook

    def book(name, rows):
        wb = openpyxl.Workbook()
        ws = wb.active
        ws.title = "1st floor"
        for r in rows:
            ws.append(r)
        wb.save(tmp_path / name)
        return tmp_path / name

    iv = book("iv.xlsx", [["Shops", None, None, "Stairs"], ["Designation", "Qty", None, "Suunittelunimike ACME", "Qty"],
                          ["DUCT 100", 3, None, "DUCT 125", 2], [None], ["Shaft"], ["DUCT 200", 1], [None], [None],
                          ["Lobby"], ["Designation", "Qty"], ["DUCT 100", 4]])
    lvv = book("lvv.xlsx", [["Apartments"], ["Heating"], ["Designation", "Qty"], ["PIPE 15", 3]])
    assert workbook.template({"IV": iv, "LVV": lvv}) == {
        "IV": {"1st floor": ["IV | 1st floor | Shops", "IV | 1st floor | Shops / Shaft", "IV | 1st floor | Lobby",
                             "IV | 1st floor | Stairs"]},
        "LVV": {"1st floor": ["LVV | 1st floor | Apartments / Heating"]}}


# ---------------------------------------------------------------- plan stage (2026-10-23)

def _box(x0, y0, z0, x1, y1, z1):
    v = np.array([[x, y, z] for z in (z0, z1) for y in (y0, y1) for x in (x0, x1)], float)
    f = [(0, 1, 3), (0, 3, 2), (4, 6, 7), (4, 7, 5), (0, 4, 5), (0, 5, 1), (2, 3, 7), (2, 7, 6), (0, 2, 6), (0, 6, 4),
         (1, 5, 7), (1, 7, 3)]
    return v, np.array(f)


def _plan_facts(tmp_path, boxes, spaces):
    """A facts folder as plan.build writes it, from (token, class, box) rows and space footprints."""
    import pickle

    from shapely.geometry import box

    V, T, ix, rows = [], [], [], []
    nv = nt = 0
    for tok, cls, b in boxes:
        v, t = _box(*b)
        V.append(v.astype(np.float32))
        T.append(t.astype(np.int32))
        ix.append((tok, nv, nv + len(v), nt, nt + len(t)))
        nv, nt = nv + len(v), nt + len(t)
        rows.append({"token": tok, "model": "m.ifc", "class": cls, "name": cls, "type": None, "storey": "F1",
                     "part_of": None, "part_of_class": None, "n_parts": 0, "has_mesh": True, "x0_m": b[0],
                     "y0_m": b[1], "z0_m": b[2], "x1_m": b[3], "y1_m": b[4], "z1_m": b[5], "n_tris": 12})
    pd.DataFrame(rows).set_index("token").to_parquet(tmp_path / "elements.parquet")
    np.save(tmp_path / "verts.npy", np.vstack(V))
    np.save(tmp_path / "tris.npy", np.vstack(T))
    pd.DataFrame([r[1:] for r in ix], index=[r[0] for r in ix], columns=["v0", "v1", "t0", "t1"]).to_parquet(
        tmp_path / "mesh_index.parquet")
    pd.DataFrame([{"model": "m.ifc", "name": "F1", "elevation_m": 0.0, "placement_z_m": 0.0, "elements_held": 1}]
                 ).to_parquet(tmp_path / "storeys.parquet")
    sp = pd.DataFrame([{"model": "m.ifc", "name": n, "long_name": "room", "storey": "F1", "level_z": 0.0, "z0": 0.0,
                        "z1": 3.0, "area": box(*xy).area, "footprint": box(*xy), "enclosing": None}
                       for n, xy in spaces])
    (tmp_path / "spaces.pkl").write_bytes(pickle.dumps(sp))
    (tmp_path / "meta.json").write_text(json.dumps({"files": ["m.ifc"], "spaces": len(sp)}))


def test_plan_section_of_a_closed_mesh():
    from ifc_lca.mep import plan

    v, t = _box(0, 0, 0, 2, 0.2, 3)
    g = plan.section(v, t, 1.5)
    assert g.area == pytest.approx(0.4, abs=1e-3) and plan.section(v, t, 5.0) is None


def test_plan_recipe_rooms_a_door_and_an_open_hall(tmp_path):
    """Two rooms split by a wall with a door gap closed by a door; east of them a hall walled on three sides only,
    over a floor slab: without an edge rule it is no area, with one it is an edge-bounded area."""
    from ifc_lca.mep import plan

    boxes = [("0:1", "IfcWall", (0, 0, 0, 10, 0.2, 3)), ("0:2", "IfcWall", (0, 4.8, 0, 10, 5, 3)),
             ("0:3", "IfcWall", (0, 0, 0, 0.2, 5, 3)), ("0:4", "IfcWall", (9.8, 0, 0, 10, 5, 3)),
             ("0:5", "IfcWall", (4.9, 0, 0, 5.1, 3.5, 3)), ("0:6", "IfcWall", (4.9, 4.4, 0, 5.1, 5, 3)),
             ("0:7", "IfcDoor", (4.9, 3.5, 0, 5.1, 4.4, 2.1)),
             ("0:8", "IfcWall", (10, 0, 0, 16, 0.2, 3)), ("0:9", "IfcWall", (10, 4.8, 0, 16, 5, 3)),
             ("0:10", "IfcSlab", (10, 0, -0.3, 16, 5, 0))]
    _plan_facts(tmp_path, boxes, [("A1", (0.2, 0.2, 4.9, 4.8)), ("B1", (5.1, 0.2, 9.8, 4.8)),
                                  ("H1", (10, 0.2, 16, 4.8))])
    o = plan.Facts(tmp_path)
    rec = {"levels": [{"name": "F1", "storeys": ["F1"], "z_m": 0.0, "cut_z_m": 1.2}],
           "bound": [{"rule_id": "walls", "where": [{"column": "class", "op": "equals", "value": "IfcWall"}]}],
           "close": [{"rule_id": "doors", "where": [{"column": "class", "op": "equals", "value": "IfcDoor"}],
                      "shape": "footprint"}]}
    res = plan.check(o, rec, tmp_path / "c1")
    lv = res["levels"]["F1"]
    assert res["ok"] and lv["areas"] == 2 and lv["room_space_in_areas"] == pytest.approx(43.2 / 70.8, abs=0.01)
    assert any("H1" in x for x in lv["largest_uncovered"])
    why = plan.open_room(o, rec, "F1", "H1")
    assert why["region"]["reaches_outside_the_building"] and why["near_elements_by_class"]
    rec["edge"] = [{"rule_id": "slab", "where": [{"column": "class", "op": "equals", "value": "IfcSlab"}],
                    "shape": "footprint"}]
    lv = plan.check(o, rec, tmp_path / "c2")["levels"]["F1"]
    assert lv["areas"] == 3 and lv["edge_area_m2"] == pytest.approx(6 * 4.6, abs=0.1)
    assert lv["room_space_in_areas"] == pytest.approx(1.0, abs=0.02)
    del rec["close"]  # without the door the two rooms are one area: the spaces lie side by side in it
    lv = plan.check(o, rec, tmp_path / "c3")["levels"]["F1"]
    assert lv["areas"] == 2 and lv["room_spaces_split"] == 0
    bad = plan.check(o, {**rec, "levels": []}, tmp_path / "c4")
    assert not bad["ok"] and any("storeys in no level" in p for p in bad["problems"])


def test_an_item_is_derived_by_the_class_the_pack_bills_it_from(tmp_path):
    p = _project(tmp_path)
    p.vocabulary["families"].append({"kind": "connector", "unit": "kpl", "names_covered": ["SL 10"],
                                     "ifc_evidence": {"ifc_class": "IfcDuctFitting, generic name joint"}})
    assert p.billing_classes[norm("SL 10")] == ("IfcDuctFitting",) and norm("PIPE 10") not in p.billing_classes
    loc = pd.DataFrame({"block": ["A | T1 | b1"] * 2}, index=pd.Index(["step:1", "step:2"], name="token"))
    mem = ["step:1", "step:2"]
    der = [{"block": "A | T1 | b1", "designation": "SL 10", "unit": "kpl", "qty": 3, "convention": "c", "basis": "b"}]
    res = lines.check(p, loc, mem, _rows(), der, ifc_class="IfcDuctSegment")
    assert any("another class" in x and "IfcDuctFitting" in x for x in res["problems"])
    assert lines.check(p, loc, mem, _rows(), der, ifc_class="IfcDuctFitting")["ok"]
    ln = pd.DataFrame({"block": ["b1"] * 4, "designation": ["SL 10", "SL 10", "SL 10", "WRAP 10"],
                       "unit": ["kpl", "kpl", "kpl", "m"], "source": ["elements", "derived", "derived", "derived"],
                       "qty": [6, 20, 20, 2.0], "elements": [6, 0, 0, 0],
                       "ifc_class": ["IfcDuctFitting", "IfcDuctFitting", "IfcDuctSegment", "IfcDuctSegment"]})
    kept, items = lines.derived_once(p, ln)
    assert kept[kept.designation == "SL 10"].qty.sum() == 26  # modelled + one derivation, not two
    assert len(items) == 1 and "not billed: IfcDuctSegment 20 kpl" in items[0]["what"]
    no_owner = ln.assign(designation=["X", "X", "X", "WRAP 10"])
    assert len(lines.derived_once(p, no_owner)[0]) == 4  # no class named: both stay, shared_items reports it


# ---------------------------------------------------------------- 2026-11-04: measured shape, predicted lines

def test_shape_extents_are_measured_along_the_principal_axes():
    from ifc_lca.mep import arch

    rng = np.random.default_rng(0)
    box = rng.uniform([-1.2, -0.1, -0.05], [1.2, 0.1, 0.05], size=(4000, 3))  # 2.4 x 0.2 x 0.1 m
    box = np.vstack([box, [[-1.2, -0.1, -0.05], [1.2, 0.1, 0.05]]])
    a = np.radians(37)
    rot = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    e = arch.principal_extents(box @ rot.T + [5, 7, 9])  # placement and rotation do not change the extents
    assert e[0] == pytest.approx(2.4, abs=0.02) and e[1] == pytest.approx(0.2, abs=0.02)
    assert e[2] == pytest.approx(0.1, abs=0.02) and e[0] >= e[1] >= e[2]
    cap = np.array([[x, y, z] for x in (-0.15, 0.15) for y in (-0.15, 0.15) for z in (0, 0.03)])  # wider than long
    e = arch.principal_extents(cap)  # the longest extent of a piece shorter than wide is its width
    assert e[0] == pytest.approx(0.3, abs=1e-6) and e[2] == pytest.approx(0.03, abs=1e-6)
    assert list(arch.principal_extents(np.zeros((1, 3)))) == [0, 0, 0]


def test_derived_lines_are_flagged_as_predicted(tmp_path):
    f = tmp_path / "IfcX" / "final"
    f.mkdir(parents=True)
    pd.DataFrame({"block": ["A | T1 | b1", "A | T1 | b2"], "designation": ["SL 1", "SL 2"], "unit": ["kpl", "kpl"],
                  "qty": [3, 4], "convention": ["rules:7", "rules:7"],
                  "basis": ["ceil(8 m / 3 m)", "ceil(11 m / 3 m)"]}).to_csv(f / "derived.csv", index=False)
    (tmp_path / "IfcY" / "final").mkdir(parents=True)  # a class without derived lines adds nothing
    items = lines.predicted_items([tmp_path / "IfcX", tmp_path / "IfcY"])
    assert len(items) == 1 and items[0]["kind"] == "predicted" and items[0]["stage"] == "IfcX"
    assert "2 predicted lines (7 kpl" in items[0]["what"] and "rules:7" in items[0]["what"]


def test_connectors_are_counted_from_the_measured_joints_in_every_block(tmp_path):
    """2026-11-13: a bare joint of two straight pieces and every stick inside a longer one predict a connector, in any
    block; a modelled connector between two pieces leaves no bare joint; a joint of two unbilled pieces is not ours;
    a size the catalogue does not list goes to review."""
    p = _project(tmp_path)
    (tmp_path / "vocabulary.yaml").write_text("families:\n- {kind: duct, unit: m, names_covered: [PIPE 10]}\n"
                                              "- {id: sl, kind: connector, unit: kpl, pattern: 'SL <d>', "
                                              "names_covered: [SL 125, SL 200]}\n")
    p = Project("t", tmp_path, {**p.cfg, "connectors": {"family": "sl", "between": ["S"]}})
    tok = [f"step:{i}" for i in range(1, 9)]
    table = pd.DataFrame({"ifc_class": ["S", "S", "C", "S", "S", "S", "S", "S"]}, index=pd.Index(tok, name="token"))
    geometry = pd.DataFrame({"geom:section": ["125/125", "125/125", "125/125", "125/125", "200/200", "200/200",
                                              "300x200/300x200", "300x200/300x200"]}, index=table.index)
    # 1-2 bare (block b1); 2-3-4 through a modelled connector; 5-6 unbilled (a shaft); 7-8 bare, rectangular
    joints = pd.DataFrame({"a": ["step:1", "step:2", "step:3", "step:5", "step:7"],
                           "b": ["step:2", "step:3", "step:4", "step:6", "step:8"]})
    b = pd.DataFrame({"token": ["step:1", "step:2", "step:3", "step:4", "step:7"],
                      "final_block": ["A | T1 | b1", "A | T1 | b1", "A | T1 | b2", "A | T1 | b2", "A | T1 | b2"],
                      "unit": ["m", "m", "kpl", "m", "m"], "qty": [7.0, 2.0, 1.0, 3.0, 1.0]})
    got, items = lines.measured_connectors(p, b, table, joints, geometry)
    assert got.set_index(["block", "designation"])["qty"].to_dict() == {("A | T1 | b1", "SL 125"): 3}  # 1 joint + 2 sticks
    assert set(got["source"]) == {"derived"}
    assert "3 connectors predicted" in items[0]["what"] and items[0]["kind"] == "predicted"
    assert items[1]["members"] == 1 and "300x200" in items[1]["what"]


def test_sandbox_hides_everything_around_the_folder(tmp_path, monkeypatch):
    """bubblewrap binds / read-only, so the raw data next to the repository and other projects' expert files and keys must
    be hidden by path; the folder itself and everything outside the home folder stay visible."""
    from ifc_lca.scout import scout

    repo = tmp_path / "Documents" / "workspace" / "mep-ebom-ai"
    (repo / "data" / "my_project" / "expert").mkdir(parents=True)
    raw, other = repo.parent / "data", tmp_path / "Documents" / "other_project"
    raw.mkdir()
    other.mkdir()
    monkeypatch.setattr(scout, "REPO", repo)
    monkeypatch.setattr(scout.Path, "home", lambda: tmp_path)
    hidden = scout.extra_hidden()
    assert {raw, other, repo / "data" / "my_project" / "expert", repo / "examples"} <= set(hidden)
    assert repo not in hidden and repo.parent not in hidden

    monkeypatch.setattr(scout.Path, "home", lambda: tmp_path / "elsewhere")
    assert raw not in scout.extra_hidden()


def test_a_running_agent_stops_at_the_budget(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from ifc_lca.base import providers as pv
    from ifc_lca.mep import run

    class Kernel:
        load_s, restarts = 0, 0

        def __init__(self, *a):
            pass

        def start(self):
            pass

        def stop(self):
            pass

    class Agent(run.MepAgent):
        def __init__(self):
            self.project, self.building, self.stage, self.ifc_class, self.dir = None, "b", "class", "c", tmp_path
            self.max_turns, self.wall_s, self.calls, self.notes, self.masked = 100, 3600, [], [], set()
            self.cells, self.streak, self.submitted, self.stopped, self.tools = 0, 0, None, False, []

        def kernel_spec(self):
            return [], {}

        def first_message(self):
            return ""

        def add(self, m):
            pass

        def _checks(self):
            return []

        def _clean_checks(self):
            return []

        def turn(self, *a):
            self.calls.append({"prompt": 1, "cache_hit": 0, "completion": 0, "cost_usd": 1.0})
            pv.meter(1.0, "row", "2026-11-05T10:00:00+00:00")

        def force_finish(self):
            self.stopped, self.submitted = True, {"salvaged": True}

    monkeypatch.setattr(run, "MepKernel", Kernel)
    monkeypatch.setattr(run.sc, "Chat", lambda: SimpleNamespace(row=SimpleNamespace(name="r", model="m")))
    monkeypatch.setattr(run, "system_prompt", lambda s: "")
    monkeypatch.setenv("USAGE_METER", str(tmp_path / "meter.jsonl"))
    monkeypatch.setenv("USAGE_TOTAL_CAP_USD", "3")
    a = Agent()
    a.run()
    assert a.stopped and len(a.calls) == 3, a.status                  # stopped by money, with 97 turns still left


# ---------------------------------------------------------------- whole pieces, empty blocks, catch-all sticks (2026-12-01)

def _piece_project(tmp_path: Path, **cfg) -> Project:
    p = _project(tmp_path)
    (tmp_path / "vocabulary.yaml").write_text(
        "families:\n- {id: pipe, kind: pipe, unit: m, names_covered: [PIPE 10]}\n"
        "- {id: valve, kind: valve, unit: kpl, names_covered: [VALVE 10]}\n"
        "- {id: bend, kind: bend, unit: kpl, names_covered: [BEND 10]}\n")
    p.cfg.update(cfg)
    return p


def test_pieces_are_whole_and_never_metres(tmp_path):
    """A kpl row is a whole number of pieces; a valve, fitting, terminal or device billed in metres is refused unless
    its name is in a metre family of the catalogue (the 0.15 m radiator valve, the 0.01 m coupling)."""
    p = _piece_project(tmp_path)
    mem = ["step:1", "step:2"]
    loc = pd.DataFrame({"block": ["A | T1 | b1"] * 2}, index=pd.Index(mem, name="token"))
    rows = lambda **o: _rows(rule=["R1", "R1"], **o)  # noqa: E731
    half = lines.check(p, loc, mem, rows(designation=["VALVE 10"] * 2, unit=["kpl"] * 2, qty=[0.5, 2.0]),
                       ifc_class="IfcValve")
    assert not half["ok"] and any("not a whole number" in x and "step:1" in x for x in half["problems"])
    assert lines.check(p, loc, mem, rows(designation=["VALVE 10"] * 2, unit=["kpl"] * 2, qty=[1.0, 2]),
                       ifc_class="IfcValve")["ok"]
    for cls in ("IfcValve", "IfcDuctFitting", "IfcPump", "IfcFlowController"):     # IFC4 and IFC2x3 classes
        bad = lines.check(p, loc, mem, rows(designation=["COUPLING 315", "VALVE 10"], qty=[0.01, 0.15]),
                          ifc_class=cls, off_catalogue={"COUPLING 315": {"family": "pipe", "evidence": "name"}})
        assert any(f"{cls} is a discrete piece billed in metres" in x and "2 billed rows" in x for x in bad["problems"])
    assert lines.check(p, loc, mem, rows(qty=[0.3, 0.4]), ifc_class="IfcPipeFitting")["ok"]   # a metre family
    assert lines.check(p, loc, mem, rows(qty=[0.3, 0.4]), ifc_class="IfcPipeSegment")["ok"]
    assert lines.check(p, loc, mem, rows(qty=[0.3, 0.4]))["ok"]                                # no class: no guard


def test_catch_all_stick_rule_rounds_straight_runs_only(tmp_path):
    p = _piece_project(tmp_path, rounding={"stick_m": 3, "kinds": ["duct", "pipe"]})
    bl = pd.DataFrame({"designation": ["PIPE 10", "VALVE 10", "COUPLING 315"], "unit": ["m"] * 3, "qty": [2.5, 0.15, 0.01]})
    p.cfg["rounding_rules"] = [{"stick_m": 4, "reason": "round to 4m sticks"}]
    assert lines.rounded(p, bl).tolist() == [4.0, 0.15, 0.01]
    assert lines.scoped_rounding_rule(p, {"stick_m": 4})["kinds"] == ["pipe"]        # only kinds the catalogue holds
    keep = {"stick_m": 0}
    assert lines.scoped_rounding_rule(p, keep) is keep and lines.scoped_rounding_rule(p, {"stick_m": 4, "kinds": ["x"]}) \
        == {"stick_m": 4, "kinds": ["x"]}


def _sheets(path: str) -> dict[str, list[str]]:
    import openpyxl

    wb = openpyxl.load_workbook(path)
    return {ws.title: [c.value for c in ws[1] if c.value is not None] for ws in wb.worksheets}


def test_workbooks_leave_out_empty_blocks_and_tabs(tmp_path):
    template = {"A": {"T1": ["A | T1 | b1", "A | T1 | b2"], "T2": ["A | T2 | b3"]}, "B": {"T9": ["B | T9 | all"]}}
    bl = pd.DataFrame({"block": ["A | T1 | b2"], "designation": ["PIPE 10"], "unit": ["m"], "billed": [3.0],
                       "sources": ["elements"]})
    nb = pd.DataFrame([{"ifc_class": "IfcValve", "outcome": "review", "rule": "no catalogue", "elements": 2,
                        "how_found": ""}])

    def books(sub, **cfg):
        p = _project(tmp_path / sub)
        p.cfg.update(cfg)
        p.__dict__["template"] = template
        return [_sheets(x) for x in lines.workbooks(p, bl, tmp_path / sub, nb)]

    (tmp_path / "fixed").mkdir()
    fixed = books("fixed")                                         # a fixed company template: every placeholder remains
    assert fixed[0] == {"T1": ["b1", "b2"], "T2": ["b3"], "Not billed": ["Class", "Outcome", "Rule", "Elements",
                                                                         "How the rule was found in the model"]}
    assert set(fixed[1]) == {"T9", "Not billed"}
    for mode in ("auto", "whole_building", "from_instructions"):
        (tmp_path / mode).mkdir()
        a, b = books(mode, template_mode=mode)
        assert a == {"T1": ["b2"], "Not billed": fixed[0]["Not billed"]}
        assert list(b) == ["E-BOM", "Not billed"] and b["E-BOM"] == ["No line was billed for B."]
    (tmp_path / "keep").mkdir()                                    # stated options win over the mode
    a, _ = books("keep", template_mode="auto", output_options={"omit_empty_blocks": False, "omit_empty_tabs": None})
    assert list(a) == ["T1", "Not billed"] and a["T1"] == ["b1", "b2"]
    (tmp_path / "solo").mkdir()                                    # no line, no not-billed list: still a workbook
    p = _project(tmp_path / "solo")
    p.cfg.update(template_mode="auto")
    out = lines.workbooks(p, bl.iloc[0:0], tmp_path / "solo")
    assert [list(_sheets(x)) for x in out] == [["E-BOM"], ["E-BOM"]]
