"""Resume, targeted reruns with feedback, rerun plans and the app's dispatch (2026-12-01). No model calls: the agents
are stand-ins that write the files a real agent leaves."""
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from ifc_lca.mep import run
from ifc_lca.mep import runtime_setup as rs
from ifc_lca.mep.project import Project
from tools import app_run

CLASSES = ["IfcDuctSegment", "IfcPipeSegment", "IfcValve"]
REAL_RECONCILE, REAL_RELOCATE = run.reconcile, run.relocate              # the harness puts stand-ins in their place


def agent_dir(d: Path, final_file: str, status: str = "submitted", text: str = "old") -> Path:
    """An agent folder as a run leaves it: final result and run_meta (status), or only run_meta for a failed one."""
    d.mkdir(parents=True, exist_ok=True)
    if status in run.DONE:
        (d / "final").mkdir(exist_ok=True)
        (d / "final" / final_file).write_text(text)
        (d / "final" / "location.json").write_text("{}")
        (d / "REPORT.md").write_text(f"report {text}")
    (d / "run_meta.json").write_text(json.dumps({"status": status}))
    return d


def finished_run(run_dir: Path, classes=CLASSES) -> Path:
    agent_dir(run_dir / "location", "location.csv")
    (run_dir / "location" / "derived").mkdir()
    for c in classes:
        agent_dir(run_dir / "classes" / c, "elements.csv")
    return run_dir


class FakeAgent:
    """MepAgent's constructor and run(): writes a finished (or failed) result and records what it was given."""
    log: list[dict] = []
    fail: set[str] = set()

    def __init__(self, project, stage, run_dir, ifc_class, max_turns, wall_min, peer_note="", feedback=""):
        self.name = "location" if stage == "location" else ifc_class
        self.dir = run_dir / "location" if stage == "location" else run_dir / "classes" / ifc_class
        self.peer_note, self.feedback = peer_note, feedback

    def run(self) -> dict:
        self.dir.mkdir(parents=True, exist_ok=True)
        files = sorted(p.name for p in self.dir.iterdir())
        FakeAgent.log.append({"agent": self.name, "peer_note": self.peer_note, "feedback": self.feedback,
                              "files": files})
        ok = self.name not in FakeAgent.fail
        agent_dir(self.dir, "location.csv" if self.name == "location" else "elements.csv",
                  "submitted" if ok else "no_submit", "new")
        return {"submitted": {"check_id": 1} if ok else None, "status": "submitted" if ok else "no_submit"}


@pytest.fixture
def harness(tmp_path, monkeypatch):
    """run.main with stand-ins for the model, the agents, reconcile, relocate and the join."""
    FakeAgent.log, FakeAgent.fail = [], set()
    proj = SimpleNamespace(cfg={}, model="m", dir=tmp_path / "pack", apply_runtime_overrides=lambda d: None)
    calls = []
    monkeypatch.setattr(run, "OUT", tmp_path / "out")
    monkeypatch.setattr(run, "load", lambda name: proj)
    monkeypatch.setattr(run, "ensure_rooms", lambda p: None)
    monkeypatch.setattr(run, "classes_of", lambda p: list(CLASSES))
    monkeypatch.setattr(run, "draw_plans", lambda p, d: None)
    monkeypatch.setattr(run, "over_budget", lambda: False)
    monkeypatch.setattr(run, "MepAgent", FakeAgent)
    monkeypatch.setattr(run, "reconcile", lambda p, a, d: calls.append("reconcile"))
    monkeypatch.setattr(run, "relocate", lambda p, a, d: calls.append("relocate"))
    monkeypatch.setattr(run, "join_stage", lambda p, d: calls.append("join"))
    return SimpleNamespace(run_dir=tmp_path / "out" / "pk" / "t", calls=calls, project=proj, tmp=tmp_path)


# ---------------------------------------------------------------- waves, archives, inspect

def test_next_wave_never_collides(tmp_path):
    first = run._next_wave(tmp_path, "classes/IfcValve")
    assert first == tmp_path / "_wave1" / "classes" / "IfcValve" and first.parent.is_dir() and not first.exists()
    first.mkdir()
    assert run._next_wave(tmp_path, "classes/IfcValve") == tmp_path / "_wave2" / "classes" / "IfcValve"
    assert run._next_wave(tmp_path, "location") == tmp_path / "_wave1" / "location"   # per slot
    (tmp_path / "_wave2" / "classes" / "IfcValve").mkdir(parents=True)
    assert run._next_wave(tmp_path, "classes/IfcValve").parent.parent.name == "_wave3"


def test_archive_failed_keeps_the_partial_work(tmp_path):
    assert run._archive_failed(tmp_path / "nothing", tmp_path, "x") is None
    d = agent_dir(tmp_path / "classes" / "IfcValve", "elements.csv", "error: boom")
    a = run._archive_failed(d, tmp_path, "IfcValve")
    b = run._archive_failed(agent_dir(d, "elements.csv", "no_submit"), tmp_path, "IfcValve")
    assert not d.exists() and a != b and a.parent == b.parent == tmp_path / "_failed"
    assert a.name.startswith("IfcValve_") and json.loads((a / "run_meta.json").read_text())["status"] == "error: boom"


def test_inspect_run_partial_errored_finished(tmp_path, monkeypatch):
    p = SimpleNamespace(model="no_such_model")
    rd = tmp_path / "run"
    s = run.inspect_run(p, rd)                                             # nothing yet, model not converted
    assert (s["location_done"], s["classes_total"], s["join_done"]) == (False, [], False)
    monkeypatch.setattr(run, "classes_of", lambda p: list(CLASSES))
    agent_dir(rd / "location", "location.csv")
    agent_dir(rd / "classes" / "IfcDuctSegment", "elements.csv", "salvaged_no_submit")
    agent_dir(rd / "classes" / "IfcPipeSegment", "elements.csv", "error: RuntimeError")
    s = run.inspect_run(p, rd)
    assert s["location_done"] and s["classes_done"] == ["IfcDuctSegment"]
    assert s["classes_pending"] == ["IfcPipeSegment", "IfcValve"] and s["classes_failed"] == ["IfcPipeSegment"]
    assert not (s["reconcile_done"] or s["relocate_done"] or s["join_done"])
    (rd / "reconcile.json").write_text(json.dumps({"IfcDuctSegment": ["- note"]}))     # a run before 2026-12-01
    assert run.inspect_run(p, rd)["reconcile_done"]
    (rd / "reconcile.json").write_text(json.dumps({"IfcPipeSegment": ["- note"]}))     # its second look failed
    assert not run.inspect_run(p, rd)["reconcile_done"]
    for f in ("reconcile_done.json", "relocate_done.json"):
        (rd / f).write_text("{}")
    (rd / "join").mkdir()
    (rd / "join" / "summary.json").write_text("{}")
    s = run.inspect_run(p, rd)
    assert s["reconcile_done"] and s["relocate_done"] and s["join_done"]
    (rd / "location" / "run_meta.json").write_text('{"status": "no_submit"}')
    assert not run.inspect_run(p, rd)["location_done"]


# ---------------------------------------------------------------- resume

def test_resume_runs_only_what_is_missing(harness):
    rd = harness.run_dir
    agent_dir(rd / "location", "location.csv")
    agent_dir(rd / "classes" / "IfcDuctSegment", "elements.csv")
    agent_dir(rd / "classes" / "IfcPipeSegment", "elements.csv", "error: RuntimeError: kernel")
    run.main(["pk", "--stage", "all", "--tag", "t", "--resume"])
    assert sorted(x["agent"] for x in FakeAgent.log) == ["IfcPipeSegment", "IfcValve"]  # location and Duct skipped
    assert next(x for x in FakeAgent.log if x["agent"] == "IfcPipeSegment")["files"] == []   # a fresh folder
    failed = list((rd / "_failed").iterdir())
    assert len(failed) == 1 and failed[0].name.startswith("IfcPipeSegment_")
    assert harness.calls == ["reconcile", "relocate", "join"]
    assert (rd / "classes" / "IfcDuctSegment" / "final" / "elements.csv").read_text() == "old"
    assert (rd / "location" / "final" / "location.csv").read_text() == "old"


def test_resume_of_a_finished_run_only_joins(harness):
    rd = finished_run(harness.run_dir)
    for f in ("reconcile_done.json", "relocate_done.json"):
        (rd / f).write_text("{}")
    run.main(["pk", "--stage", "all", "--tag", "t", "--resume"])
    assert FakeAgent.log == [] and harness.calls == ["join"]


def test_resume_puts_back_an_interrupted_second_look(harness):
    rd = harness.run_dir
    finished_run(rd)
    (rd / "location").rename(run._next_wave(rd, "location"))               # relocate moved it away, then died
    (rd / "location").mkdir()
    (rd / "location" / "proposals.csv").write_text("token\n")
    (rd / "reconcile_done.json").write_text("{}")
    run.main(["pk", "--stage", "all", "--tag", "t", "--resume"])
    assert FakeAgent.log == [] and harness.calls == ["relocate", "join"]
    assert (rd / "location" / "final" / "location.csv").read_text() == "old" and not (rd / "_wave1" / "location").exists()
    assert len(list((rd / "_failed").iterdir())) == 1


def test_resume_needs_stage_all(harness):
    with pytest.raises(SystemExit):
        run.main(["pk", "--stage", "classes", "--tag", "t", "--resume"])


# ---------------------------------------------------------------- targeted reruns

def test_read_feedback(tmp_path):
    assert run.read_feedback(None) == {"default": "", "per_agent": {}}
    (tmp_path / "f.txt").write_text("  Valves are counted twice.\n")
    assert run.read_feedback(tmp_path / "f.txt") == {"default": "Valves are counted twice.", "per_agent": {}}
    (tmp_path / "f.json").write_text(json.dumps({"default": "d", "per_agent": {"IfcValve": "v", "IfcA": " "}}))
    fb = run.read_feedback(tmp_path / "f.json")
    assert fb == {"default": "d", "per_agent": {"IfcValve": "v"}}
    assert run.feedback_for(fb, "IfcValve") == "v" and run.feedback_for(fb, "location") == "d"


def test_classes_rerun_with_feedback_and_reconcile(harness):
    rd = finished_run(harness.run_dir)
    fb = harness.tmp / "fb.json"
    fb.write_text(json.dumps({"default": "Check the counts.", "per_agent": {"IfcValve": "Bill valves per piece."}}))
    run.main(["pk", "--stage", "classes", "--tag", "t", "--classes", "IfcValve", "IfcPipeSegment",
              "--feedback-file", str(fb), "--reconcile-after"])
    by = {x["agent"]: x for x in FakeAgent.log}
    assert set(by) == {"IfcValve", "IfcPipeSegment"}
    assert "Bill valves per piece." in by["IfcValve"]["feedback"] and "Check the counts." in by["IfcPipeSegment"]["feedback"]
    assert by["IfcValve"]["peer_note"] == "" and "previous_elements.csv" in by["IfcValve"]["feedback"]
    assert by["IfcValve"]["files"] == ["previous_elements.csv", "previous_report.md"]
    assert (rd / "_wave1" / "classes" / "IfcValve" / "final" / "elements.csv").read_text() == "old"
    assert (rd / "classes" / "IfcValve" / "final" / "elements.csv").read_text() == "new"
    assert (rd / "classes" / "IfcDuctSegment" / "final" / "elements.csv").read_text() == "old"   # not asked
    assert harness.calls == ["reconcile", "relocate"]                       # app_run.py joins next
    run.main(["pk", "--stage", "classes", "--tag", "t", "--classes", "IfcValve"])      # again: the next wave
    assert (rd / "_wave2" / "classes" / "IfcValve" / "final" / "elements.csv").read_text() == "new"


def test_classes_rerun_that_fails_gets_its_earlier_result_back(harness):
    rd = finished_run(harness.run_dir)
    FakeAgent.fail = {"IfcValve"}
    with pytest.raises(SystemExit, match="IfcValve"):
        run.main(["pk", "--stage", "classes", "--tag", "t", "--classes", "IfcValve", "IfcPipeSegment",
                  "--reconcile-after"])
    assert (rd / "classes" / "IfcValve" / "final" / "elements.csv").read_text() == "old"       # rolled back
    assert not (rd / "_wave1" / "classes" / "IfcValve").exists()
    assert json.loads((next((rd / "_failed").iterdir()) / "run_meta.json").read_text())["status"] == "no_submit"
    assert (rd / "classes" / "IfcPipeSegment" / "final" / "elements.csv").read_text() == "new"  # its new one remains
    assert harness.calls == []                                               # no reconcile after a failure
    assert run.inspect_run(harness.project, rd)["classes_pending"] == []    # a resume only joins


def test_location_rerun_with_feedback(harness):
    rd = finished_run(harness.run_dir)
    (harness.tmp / "fb.txt").write_text("The roof fans belong to the roof block.")
    run.main(["pk", "--stage", "location", "--tag", "t", "--feedback-file", str(harness.tmp / "fb.txt")])
    (x,) = FakeAgent.log
    assert x["agent"] == "location" and "roof fans" in x["feedback"] and x["peer_note"] == ""
    assert x["files"] == ["derived", "previous_location.json", "previous_report.md"]
    assert (rd / "_wave1" / "location" / "final" / "location.csv").read_text() == "old"
    assert (rd / "location" / "final" / "location.csv").read_text() == "new"
    assert harness.calls == [] and (rd / "classes" / "IfcValve" / "final" / "elements.csv").read_text() == "old"


def test_location_rerun_that_fails_is_rolled_back(harness):
    rd = finished_run(harness.run_dir)
    FakeAgent.fail = {"location"}
    with pytest.raises(SystemExit, match="earlier location step is kept"):
        run.main(["pk", "--stage", "location", "--tag", "t"])
    assert (rd / "location" / "final" / "location.csv").read_text() == "old"
    assert not (rd / "_wave1" / "location").exists() and len(list((rd / "_failed").iterdir())) == 1


def test_reconcile_and_relocate_mark_done(harness, monkeypatch):
    rd = finished_run(harness.run_dir)
    monkeypatch.setattr(run, "peer_findings", lambda p, d: ({"IfcValve": ["- `X` billed twice."]},
                                                            {"IfcValve": {"peer_shared_lines.csv": pd.DataFrame({"a": [1]})}}))
    a = run.parser().parse_args(["pk", "--tag", "t"])
    for _ in range(2):                                                     # a second reconcile: the next wave
        REAL_RECONCILE(None, a, rd)
    assert [x["peer_note"] for x in FakeAgent.log] == ["- `X` billed twice."] * 2
    assert FakeAgent.log[0]["files"] == ["peer_shared_lines.csv"]
    assert (rd / "_wave1" / "classes" / "IfcValve" / "final" / "elements.csv").read_text() == "old"
    assert (rd / "_wave2" / "classes" / "IfcValve" / "final" / "elements.csv").read_text() == "new"
    assert json.loads((rd / "reconcile_done.json").read_text())["reconciled"] == ["IfcValve"]
    from ifc_lca.mep import location

    monkeypatch.setattr(run.lines, "billed_elements", lambda d, dirs: pd.DataFrame({"relocated": [False]}))
    monkeypatch.setattr(location, "proposals", lambda b: pd.DataFrame())
    REAL_RELOCATE(None, a, rd)                                             # nothing moved: no agent
    assert json.loads((rd / "relocate_done.json").read_text())["moved"] == 0 and len(FakeAgent.log) == 2


# ---------------------------------------------------------------- compiled rules

VOCAB = """families:
- {id: duct_m, kind: duct, discipline: HVAC, unit: m, names_covered: [DUCT 100]}
- {id: pipe_m, kind: pipe, discipline: PLB, unit: m, names_covered: [PIPE 15]}
"""


def project(tmp_path: Path, **cfg) -> Project:
    tmp_path.mkdir(parents=True, exist_ok=True)
    (tmp_path / "template.json").write_text(json.dumps({"HVAC": {"S1": ["HVAC | S1 | S1"], "S2": ["HVAC | S2 | S2"]}}))
    (tmp_path / "vocabulary.yaml").write_text(VOCAB)
    (tmp_path / "RULES.md").write_text("Ducts come in 3 m sticks.\n")
    base = {"model": "x", "template": "template.json", "not_filled": [],
            "inputs": {"rules": "RULES.md", "vocabulary": "vocabulary.yaml"}}
    return Project("t", tmp_path, {**base, **cfg})


def test_compile_rules_follows_the_rules_text(tmp_path):
    p, rd = project(tmp_path / "pack"), tmp_path / "run"
    answer = lambda n: lambda m: json.dumps({"rounding_rules": [{"stick_m": n, "kinds": ["duct"]}]})  # noqa: E731
    assert rs.compile_rules(p, rd, chat_fn=answer(3))["rounding_rules"][0]["stick_m"] == 3.0
    saved = json.loads((rd / "compiled_rules.json").read_text())
    assert saved["rules_sha"] == rs.rules_sha(rs.rules_text(p))
    assert "rules_sha" not in rs.compile_rules(p, rd, chat_fn=lambda m: pytest.fail("unchanged rules: cached"))
    assert rs.compile_rules(p, rd, chat_fn=answer(4), force=True)["rounding_rules"][0]["stick_m"] == 4.0
    (tmp_path / "pack" / "RULES.md").write_text("Ducts come in 6 m sticks.\n")             # edited rules
    assert rs.compile_rules(p, rd, chat_fn=answer(6))["rounding_rules"][0]["stick_m"] == 6.0
    legacy = {k: v for k, v in json.loads((rd / "compiled_rules.json").read_text()).items() if k != "rules_sha"}
    (rd / "compiled_rules.json").write_text(json.dumps(legacy))                          # a file before 2026-12-01
    (tmp_path / "pack" / "RULES.md").write_text("Ducts come in 9 m sticks.\n")
    assert rs.compile_rules(p, rd, chat_fn=lambda m: pytest.fail("legacy file: cached")) == legacy


def test_compile_step_drops_an_earlier_compile(tmp_path):
    p, rd = project(tmp_path / "pack", dynamic_rules=True), tmp_path / "run"
    rd.mkdir()
    (rd / "compiled_rules.json").write_text(json.dumps({**rs.EMPTY_RULES, "not_filled": ["HVAC | S1"]}))
    p.apply_runtime_overrides(rd)
    assert p.not_filled == {"HVAC | S1"}
    import ifc_lca.mep.runtime_setup as mod

    orig = mod.compile_rules
    mod.compile_rules = lambda project, run_dir, force=False: orig(
        project, run_dir, chat_fn=lambda m: json.dumps({"not_filled": ["HVAC | S2"]}), force=force)
    try:
        q = project(tmp_path / "pack", dynamic_rules=True)
        run.compile_step(q, rd, force=True)
    finally:
        mod.compile_rules = orig
    assert q.not_filled == {"HVAC | S2"}                                    # not S1 of the earlier compile
    assert json.loads((rd / "compiled_rules.json").read_text())["not_filled"] == ["HVAC | S2"]


# ---------------------------------------------------------------- rerun plans

MARKED = [{"kind": "line", "block": "HVAC | S1 | S1", "designation": "DUCT 100", "unit": "m",
           "classes": "IfcDuctSegment, IfcDuctFitting", "check": "wrong", "comment": "12 m, not 9"}]


def plan_with(tmp_path, answer, marked=None):
    p, rd = project(tmp_path / "pack"), tmp_path / "run"
    for c in ("IfcDuctSegment", "IfcValve"):
        (rd / "classes" / c).mkdir(parents=True, exist_ok=True)
    seen = []
    out = rs.plan_rerun(p, rd, "The duct metres are short.", marked,
                        chat_fn=lambda m: seen.append(m[0]["content"]) or json.dumps(answer))
    return out, seen[0]


def test_plan_rerun_scopes(tmp_path):
    out, prompt = plan_with(tmp_path, {"scope": "join_only", "classes": ["IfcValve"], "suggested_rule": "Round up.",
                                       "explanation": "Only rounding."}, MARKED)
    assert (out["scope"], out["classes"], out["recompile_rules"], out["reconcile"]) == ("join_only", [], True, False)
    assert "The duct metres are short." in prompt and "12 m, not 9" in prompt and "IfcValve" in prompt
    assert "Ducts come in 3 m sticks." in prompt and "duct_m" in prompt
    out, _ = plan_with(tmp_path, {"scope": "classes", "classes": ["IfcDuctSegment", "IfcNope"],
                                  "per_agent_notes": {"IfcDuctSegment": "Measure again.", "IfcValve": "x"}})
    assert (out["scope"], out["classes"], out["reconcile"]) == ("classes", ["IfcDuctSegment"], True)
    assert out["per_agent_notes"] == {"IfcDuctSegment": "Measure again."}
    assert any("IfcNope" in w for w in out["warnings"]) and any("IfcValve" in w for w in out["warnings"])
    out, _ = plan_with(tmp_path, {"scope": "location", "classes": ["IfcValve"], "reconcile": "true",
                                  "per_agent_notes": {"location": "Roof units on the roof."}})
    assert (out["scope"], out["classes"], out["reconcile"]) == ("location", [], False)
    assert out["per_agent_notes"] == {"location": "Roof units on the roof."}
    out, _ = plan_with(tmp_path, {"scope": "full", "recompile_rules": "no"})
    assert (out["scope"], out["recompile_rules"]) == ("full", False)


def test_plan_rerun_falls_back_cleanly(tmp_path):
    out, _ = plan_with(tmp_path, {"scope": "classes", "classes": ["IfcNope"]}, MARKED)
    assert (out["scope"], out["classes"]) == ("classes", ["IfcDuctSegment"])        # from the marked line
    out, _ = plan_with(tmp_path, {"scope": "classes", "classes": []})
    assert out["scope"] == "join_only" and any("join_only" in w for w in out["warnings"])
    with pytest.raises(ValueError, match="Could not plan fix"):
        plan_with(tmp_path, {"scope": "everything"})
    p, rd = project(tmp_path / "pack"), tmp_path / "run"
    with pytest.raises(ValueError, match="Could not plan fix"):
        rs.plan_rerun(p, rd, "x", chat_fn=lambda m: "I cannot answer in JSON.")
    with pytest.raises(ValueError, match="Could not plan fix: RuntimeError"):
        rs.plan_rerun(p, rd, "x", chat_fn=lambda m: (_ for _ in ()).throw(RuntimeError("endpoint down")))


def test_plan_rerun_replaces_a_stated_rule_and_leaves_the_run_as_it_was(tmp_path, monkeypatch):
    out, prompt = plan_with(tmp_path, {"scope": "join_only", "suggested_rule": "Ducts come in 5 m sticks.",
                                       "replaces_rule": "Ducts come in 3 m sticks."})
    assert "replaces_rule" in prompt and out["replaces_rule"] == "Ducts come in 3 m sticks."
    out, _ = plan_with(tmp_path, {"scope": "join_only", "suggested_rule": "Ducts come in 5 m sticks.",
                                  "replaces_rule": "Ducts are 3 m long."})              # not word for word: added
    assert out["replaces_rule"] == "" and any("not in the project rules" in w for w in out["warnings"])
    out, _ = plan_with(tmp_path, {"scope": "join_only", "replaces_rule": "Ducts come in 3 m sticks."})
    assert out["replaces_rule"] == ""                                             # nothing takes its place
    logs = []
    monkeypatch.setattr(rs, "default_chat", lambda d: logs.append(d) or (lambda m: '{"scope": "join_only"}'))
    rd = tmp_path / "runs" / "run_1"
    (rd / "join").mkdir(parents=True)
    rs.plan_rerun(project(tmp_path / "pack"), rd, "x")
    assert logs == [tmp_path / "runs" / "_rerun_plans" / "run_1"]                 # the run's folder is not written


def test_format_plan_ascii_every_scope():
    plans = {"join_only": {"scope": "join_only", "recompile_rules": True},
             "classes": {"scope": "classes", "classes": ["IfcDuctSegment", "IfcValve"], "reconcile": True},
             "location": {"scope": "location"}, "full": {"scope": "full"}}
    texts = {k: rs.format_plan_ascii(v, 12, parent_rev=2) for k, v in plans.items()}
    for t in texts.values():
        assert t.startswith("Rev 2  ──►  Rev 3") and "Rev 2 remains untouched" in t
        boxes = [ln for ln in t.splitlines() if ln.startswith("|")]
        assert boxes and len({len(ln) for ln in boxes}) == 1                 # boxes of one width
    assert "[✓] REUSED" in texts["join_only"] and "Location and all 12 element types kept" in texts["join_only"]
    assert "[▶] WILL RUN  Recompile the rules" in texts["join_only"] and "New Excel E-BOM (Rev 3)" in texts["join_only"]
    assert "10 of 12 element types kept" in texts["classes"] and "Re-run Duct segment, Valve with feedback" in texts["classes"]
    assert "[○] SKIPPED   Recompile the rules" in texts["classes"] and "[▶] WILL RUN  Auto cross-check" in texts["classes"]
    assert "All 12 element types kept" in texts["location"] and "(location) with feedback" in texts["location"]
    assert "[✓]" not in texts["full"].split("\n", 1)[1] and "All 12 element types" in texts["full"]
    with pytest.raises(ValueError):
        rs.format_plan_ascii({"scope": "nope"}, 1)


# ---------------------------------------------------------------- app_run.py

def cmds(*argv):
    return app_run.agent_cmds(app_run.parser().parse_args(["pk", "--tag", "t", *argv]), "py")


def test_app_run_dispatch():
    base = ["py", "-m", "ifc_lca.mep.run", "pk", "--tag", "t"]
    knobs = ["--parallel", "8", "--max-turns", "350", "--wall-min", "60"]
    assert cmds() == [base + ["--stage", "all"] + knobs]
    assert cmds("--resume", "--recompile-rules") == [base + ["--stage", "all"] + knobs + ["--resume", "--recompile-rules"]]
    assert cmds("--stage", "join", "--recompile-rules") == [base + ["--stage", "join", "--recompile-rules"]]
    assert cmds("--stage", "location", "--feedback-file", "f.json") == [
        base + ["--stage", "location"] + knobs + ["--feedback-file", "f.json"], base + ["--stage", "join"]]
    assert cmds("--stage", "classes", "--classes", "IfcA", "IfcB", "--reconcile-after", "--feedback-file", "f.json",
                "--recompile-rules") == [
        base + ["--stage", "classes"] + knobs + ["--classes", "IfcA", "IfcB", "--feedback-file", "f.json",
                                                 "--reconcile-after", "--recompile-rules"], base + ["--stage", "join"]]
    for argv in (["--stage", "location"], ["--stage", "join"], ["--feedback-file", "x", "--stage", "classes"]):
        run.parser().parse_args(["pk", *argv])                              # every forwarded flag parses
    run.parser().parse_args(["pk", "--reconcile-after", "--recompile-rules", "--resume"])


@pytest.fixture
def app_root(tmp_path, monkeypatch):
    import sys

    from ifc_lca.scout import kit

    monkeypatch.setattr(sys, "path", list(sys.path))                       # main() adds its ROOT
    monkeypatch.setenv("USAGE_TOTAL_CAP_USD", "")                          # main() sets both for its children

    pack = tmp_path / "ifc_lca" / "mep" / "projects" / "pk"
    pack.mkdir(parents=True)
    (pack / "project.yaml").write_text("model: m_test\nrooms_model: data/pk/model/ARCH.ifc\n")
    db = tmp_path / "m.duckdb"
    db.write_text("")
    monkeypatch.setitem(kit.DATABASES, "m_test", db)
    monkeypatch.setattr(app_run, "ROOT", tmp_path)
    monkeypatch.setattr(app_run, "METER", tmp_path / "usage.jsonl")
    monkeypatch.setenv("USAGE_METER", "")
    seen = []
    monkeypatch.setattr(app_run, "sh", lambda cmd: seen.append(cmd) or 0)
    return SimpleNamespace(root=tmp_path, pack=pack, seen=seen)


def test_app_run_resume_keeps_the_start_and_skips_a_finished_plan(app_root):
    st = app_root.root / "runs" / "mep_harness" / "pk" / "t" / "app_status.json"
    st.parent.mkdir(parents=True)
    st.write_text(json.dumps({"started": "2026-11-30T10:00:00", "stage": "failed", "returncode": 1, "stages": [
        {"stage": "agents", "at": "2026-11-30T10:05:00"}]}))
    rec = app_root.root / app_run.plan_recipe("pk", "t")
    rec.parent.mkdir(parents=True)
    rec.write_text("{}")
    assert app_run.main(["pk", "--tag", "t", "--resume", "--no-score"]) == 0
    d = json.loads(st.read_text())
    assert d["started"] == "2026-11-30T10:00:00" and len(d["resumed_at"]) == 1 and d["stage"] == "done"
    assert d["stages"][0]["stage"] == "agents" and d["pid"] == os.getpid()
    runs = [c for c in app_root.seen if "ifc_lca.mep.plan_run" in c or "ifc_lca.mep.run" in c]
    assert len(runs) == 1 and "--resume" in runs[0]                          # no plan agent again
    assert app_run.plan_recipe("pk", "t") in (app_root.pack / "project.yaml").read_text()
    assert app_run.main(["pk", "--tag", "t", "--resume", "--stage", "classes"]) == 2


def test_app_run_targeted_rerun_joins_after(app_root, monkeypatch):
    assert app_run.main(["pk", "--tag", "t", "--stage", "classes", "--classes", "IfcValve", "--feedback-file", "f",
                         "--reconcile-after", "--no-score"]) == 0
    runs = [c for c in app_root.seen if "ifc_lca.mep.run" in c]
    assert [c[c.index("--stage") + 1] for c in runs] == ["classes", "join"]
    assert not any("ifc_lca.mep.plan_run" in c for c in app_root.seen)      # no plan for a targeted rerun
    app_root.seen.clear()
    monkeypatch.setattr(app_run, "sh", lambda cmd: app_root.seen.append(cmd) or (1 if "location" in cmd else 0))
    assert app_run.main(["pk", "--tag", "t", "--stage", "location", "--no-score"]) == 1
    assert [c[c.index("--stage") + 1] for c in app_root.seen if "ifc_lca.mep.run" in c] == ["location"]  # no join
    st = json.loads((app_root.root / "runs" / "mep_harness" / "pk" / "t" / "app_status.json").read_text())
    assert st["stage"] == "failed" and "resumed_at" not in st
