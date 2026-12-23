"""What holds an agent to its own declarations, and what says so when a check cannot run (2026-11-06)."""
import json
from types import SimpleNamespace

import pandas as pd

from ifc_lca.mep import lines


def _table(rows):
    t = pd.DataFrame(rows, columns=["token", "outcome", "rule", "note", "designation"])
    return t


FEATS = pd.DataFrame({"kind": ["a", "a", "b"]}, index=["t1", "t2", "t3"])


def test_an_exclude_rule_needs_a_declaration():
    t = _table([("t1", "exclude", "r1", "", ""), ("t2", "exclude", "r1", "", ""), ("t3", "bill", "x", "", "P")])
    assert "no declaration" in lines.scope_check(FEATS, t, None)[0][0]
    assert lines.scope_check(FEATS, t, {"r1": {"field": "kind", "value": "a"}}) == (
        [], {"r1": {"field": "kind", "value": ["a"]}})
    assert lines.scope_check(FEATS, t, {"r1": {"why": "shows in the position"}})[1] == {"r1": {"why": "shows in the position"}}


def test_a_declaration_that_matches_nothing_is_refused_not_passed():
    t = _table([("t1", "exclude", "r1", "", ""), ("t2", "bill", "x", "", "P"), ("t3", "bill", "x", "", "P")])
    assert "no element" in lines.scope_check(FEATS, t, {"r1": {"field": "kind", "value": "zzz"}})[0][0]
    assert "not a column" in lines.scope_check(FEATS, t, {"r1": {"field": "nope", "value": "a"}})[0][0]


def test_rows_are_held_to_the_declaration_and_a_note_is_the_way_out():
    sel = {"r1": {"field": "kind", "value": "a"}}
    left = _table([("t1", "exclude", "r1", "", ""), ("t2", "review", "off_catalogue", "", ""), ("t3", "bill", "x", "", "P")])
    assert "not excluded by it" in lines.scope_check(FEATS, left, sel)[0][0]
    said = left.assign(note=["", "ours whatever its status", ""])
    assert lines.scope_check(FEATS, said, sel)[0] == []
    beyond = _table([("t1", "exclude", "r1", "", ""), ("t2", "exclude", "r1", "", ""), ("t3", "exclude", "r1", "", "")])
    assert "do not have" in lines.scope_check(FEATS, beyond, sel)[0][0]


def test_a_value_another_class_excludes_by_needs_the_same_rule_or_a_note():
    declared = [("IfcValve", "r3", {"field": "kind", "value": ["a"]})]
    t = _table([("t1", "review", "no name", "", ""), ("t2", "exclude", "mine", "", ""), ("t3", "bill", "x", "", "P")])
    assert "IfcValve excludes" in lines.peer_scope_problems(FEATS, t, declared)[0]
    assert lines.peer_scope_problems(FEATS, t.assign(note="differs"), declared) == []
    where = pd.DataFrame({"floor": ["a", "a", "b"]}, index=FEATS.index)  # a position is the location step's matter
    assert lines.peer_scope_problems(where, t, [("IfcValve", "r3", {"field": "floor", "value": ["a"]})]) == []


def _pack():
    return SimpleNamespace(vocabulary={"families": [{"id": "ins", "pattern": "SER<n> <host size>"},
                                                    {"id": "fire", "pattern": "E<c>[P] <host size>   |   X <d>"},
                                                    {"id": "pipe", "pattern": "PIPE <d>"}]})


COVERS = pd.DataFrame({"covering": ["t1", "t2", "t3", "t4"], "covered": ["h1", "h2", "h3", "h4"]})
HOSTS = pd.Series({"h1": "PIPE 50", "h2": "PIPE 50", "h3": "BEND 90 400X200"})


def test_a_name_takes_the_size_of_its_hosts_line():
    t = _table([("t1", "bill", "r", "", "SER24 50"), ("t2", "bill", "r", "", "SER24 60"),
                ("t3", "bill", "r", "", "E60P 400x200"), ("t5", "bill", "r", "", "PIPE 15")])
    bad, unchecked = lines.host_size_check(_pack(), t, COVERS, HOSTS)
    assert bad["token"].tolist() == ["t2"] and bad["host"].tolist() == ["PIPE 50"] and unchecked == []


def test_a_size_that_cannot_be_checked_is_listed_not_passed():
    t = _table([("t4", "bill", "r", "", "SER24 50"), ("t9", "bill", "r", "", "SER24 50")])  # host not billed, no host link
    bad, unchecked = lines.host_size_check(_pack(), t, COVERS, HOSTS)
    assert bad.empty and sorted(unchecked) == ["t4", "t9"]
    plain = SimpleNamespace(vocabulary={"families": [{"id": "x", "pattern": "PIPE <d>"}]})  # a pack without such names
    assert lines.host_size_check(plain, t, COVERS, HOSTS)[1] == []


def test_the_run_lists_every_rule_and_the_size_it_could_not_reach(tmp_path):
    c = tmp_path / "IfcCovering"
    (c / "final").mkdir(parents=True)
    _table([("t1", "bill", "r", "", "SER24 60"), ("t4", "bill", "r", "", "SER24 50"), ("t5", "exclude", "r3", "", "")]).to_csv(
        c / "final" / "elements.csv", index=False)
    (c / "final" / "check.json").write_text(json.dumps({"ok": True, "scope": {"r3": {"field": "kind", "value": ["a"]}}}))
    p = tmp_path / "IfcPipeSegment"
    (p / "final").mkdir(parents=True)
    _table([("h1", "bill", "r", "", "PIPE 50")]).to_csv(p / "final" / "elements.csv", index=False)
    what = " ".join(i["what"] for i in lines.host_size_items(_pack(), [c, p], COVERS))
    assert "1 names carry a size" in what and "size not checked on 1" in what
    nb = lines.not_billed([c, p])
    assert nb.to_dict("records") == [{"ifc_class": "IfcCovering", "outcome": "exclude", "rule": "r3", "elements": 1,
                                      "how_found": "kind = a"}]


def test_a_refusal_at_submit_reads_the_other_classes(tmp_path):
    me, peer = tmp_path / "IfcCovering", tmp_path / "IfcValve"
    for d in (me, peer):
        (d / "checks" / "check_01").mkdir(parents=True)
    _table([("t3", "exclude", "r3", "", "")]).to_csv(peer / "checks" / "check_01" / "elements.csv", index=False)
    (peer / "checks" / "check_01" / "check.json").write_text(json.dumps(
        {"ok": True, "scope": {"r3": {"field": "kind", "value": ["a"]}}}))
    t = _table([("t1", "review", "no name", "", "")])
    got = lines.peer_problems(_pack(), me, t, FEATS, COVERS)
    assert len(got) == 1 and "IfcValve excludes" in got[0]


def test_a_rerun_hands_in_its_own_work_only(tmp_path):
    from ifc_lca.mep import run

    for i in (1, 2):
        (tmp_path / "checks" / f"check_{i:02d}").mkdir(parents=True)
        (tmp_path / "checks" / f"check_{i:02d}" / "check.json").write_text(json.dumps({"check_id": i, "ok": True}))
    a = run.MepAgent.__new__(run.MepAgent)
    a.dir, a.stage, a.first_check = tmp_path, "class", 1
    assert [c["check_id"] for c in a._clean_checks()] == [2]
    assert "earlier run" in a._check(1)[1] and a._check(2)[0]["check_id"] == 2
