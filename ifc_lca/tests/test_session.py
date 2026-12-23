"""The chat session (ifc_lca/mep/session.py, workspace.py): copies, the turn loop, what it may not reach. No model calls."""

from __future__ import annotations

import hashlib
import json
import shutil
import types
from pathlib import Path

import pandas as pd
import pytest

from ifc_lca.mep import session as ses
from ifc_lca.mep import workspace as ws
from ifc_lca.scout import scout as sc

REPO = Path(__file__).resolve().parents[2]


@pytest.fixture
def pack(tmp_path, monkeypatch):
    packs = tmp_path / "packs"
    shutil.copytree(REPO / "pack_template", packs / "demo")
    y = packs / "demo" / "project.yaml"
    y.write_text(y.read_text().replace("PACK_NAME", "demo"))
    monkeypatch.setattr(ses, "PACKS", packs)
    monkeypatch.setattr(ses, "SESSIONS", tmp_path / "sessions")
    monkeypatch.setattr(ses, "OUT", tmp_path / "runs")
    run = tmp_path / "runs" / "demo" / "r1"
    (run / "join").mkdir(parents=True)
    (run / "join" / "building_lines.csv").write_text("block,designation,unit,billed\nb,x,m,1\n")
    (run / "classes" / "IfcPipe" / "final").mkdir(parents=True)
    (run / "classes" / "IfcPipe" / "transcript.jsonl").write_text("{}")
    (run / "classes" / "IfcPipe" / "final" / "elements.csv").write_text("token,outcome\na,bill\n")
    return packs


def test_a_session_works_on_copies_and_a_person_keeps_them(pack):
    root = ses.open_session("demo", "r1")
    assert (root / "run" / "join" / "building_lines.csv").exists()
    assert not (root / "run" / "classes" / "IfcPipe" / "transcript.jsonl").exists()  # the agents' working papers stay out
    f = root / "pack" / "demo" / "CONVENTIONS.md"
    f.write_text(f.read_text() + "\n- A new rule.\n")
    (root / "pack" / "demo" / "documents" / "note.txt").write_text("new")
    assert "A new rule" not in (pack / "demo" / "CONVENTIONS.md").read_text()
    assert ses.changed_files(root) == ["CONVENTIONS.md", "documents/note.txt"]
    assert ses.keep_changes(root) == ["CONVENTIONS.md", "documents/note.txt"]
    assert "A new rule" in (pack / "demo" / "CONVENTIONS.md").read_text() and ses.changed_files(root) == []


def _reply(content="", calls=()):
    fn = [types.SimpleNamespace(id=f"c{i}", function=types.SimpleNamespace(name=n, arguments=json.dumps(a)))
          for i, (n, a) in enumerate(calls)]
    msg = types.SimpleNamespace(content=content, tool_calls=fn or None, model_extra={"reasoning_content": "thought"})
    return types.SimpleNamespace(choices=[types.SimpleNamespace(message=msg)])


class FakeChat:
    row = types.SimpleNamespace(reasoning_key="reasoning_content")

    def __init__(self, replies):
        self.replies, self.seen = list(replies), []

    def __call__(self, messages, tools, tool_choice):
        self.seen.append((messages, tool_choice))
        return self.replies.pop(0), {"prompt": 10, "cache_hit": 0, "completion": 1, "cost_usd": 0.01}


def _session(pack, replies):
    s = ses.Session(ses.open_session("demo", "r1"))
    s.chat = FakeChat(replies)
    s.kernel = types.SimpleNamespace(execute=lambda code, cell: {"output": f"ran {code}", "error": False, "elapsed_s": 0.1})
    return s


def test_a_turn_runs_its_cells_then_replies_and_shows_the_label(pack):
    s = _session(pack, [_reply(calls=[("python", {"code": "1+1", "label": "Added up"})]), _reply("The answer is 2.")])
    s.answer("what is it?")
    ev = ws.read_events(s.root)
    assert [e["type"] for e in ev] == ["turn_start", "step", "assistant", "turn_end"]
    assert ev[1]["label"] == "Added up" and ev[2]["text"] == "The answer is 2." and ev[3]["cost_usd"] == 0.02
    assert s.chat.seen[1][0][-1] == {"role": "tool", "tool_call_id": "c0", "content": "[cell 1, 0.1 s]\nran 1+1"}
    assert s.messages[1]["reasoning_content"] == "thought"  # the thinking goes back, as the endpoints need


def test_ask_user_ends_the_turn_and_the_reply_comes_back_as_its_result(pack):
    s = _session(pack, [_reply(calls=[("ask_user", {"question": "Which?", "choices": ["A", "B"]})]), _reply("Done with B.")])
    s.answer("do it")
    ev = ws.read_events(s.root)
    assert ev[1]["type"] == "ask" and ev[1]["choices"] == ["A", "B"] and s.pending == "c0"
    assert len(s.chat.seen) == 1
    s.answer("B")
    assert s.pending is None
    assert s.chat.seen[1][0][-1] == {"role": "tool", "tool_call_id": "c0", "content": "B"}


def test_a_session_stops_at_the_budget(pack, monkeypatch):
    s = _session(pack, [_reply("never")])
    monkeypatch.setattr(ses, "over_budget", lambda: True)
    s.answer("hello")
    assert not s.chat.seen and any(e["type"] == "error" for e in ws.read_events(s.root))


def test_a_turn_that_keeps_working_is_made_to_reply(pack, monkeypatch):
    monkeypatch.setattr(ses, "MAX_STEPS", 2)
    s = _session(pack, [_reply(calls=[("python", {"code": "1", "label": "x"})])] * 2 + [_reply("Here is what I have.")])
    s.answer("go on")
    assert len(s.chat.seen) == 3 and s.chat.seen[2][1] == "none"
    assert ws.read_events(s.root)[-2]["text"] == "Here is what I have."


def test_content_the_filter_refuses_leaves_the_conversation_and_the_chat_goes_on(pack):
    class Filter(FakeChat):
        def __call__(self, messages, tools, tool_choice):
            if any("planted" in str(m.get("content")) for m in messages):
                raise RuntimeError("Error code: 400 - finish_reason content_filter")
            return super().__call__(messages, tools, tool_choice)

    s = _session(pack, [_reply("I could not read that part."), _reply("Yes.")])
    s.chat = Filter(s.chat.replies)
    s.kernel.execute = lambda code, cell: {"output": "planted text", "error": False, "elapsed_s": 0.1}
    s.add({"role": "tool", "tool_call_id": "c9", "content": "planted text"})
    s.answer("read it")  # the newest input is clean, so two are removed before the filter lets it pass
    assert ws.read_events(s.root)[-2]["text"] == "I could not read that part."
    assert not any("planted" in str(m.get("content")) for m in s.messages)
    s.answer("and now?")
    assert ws.read_events(s.root)[-2]["text"] == "Yes."


def test_a_conversation_survives_a_restart(pack):
    s = _session(pack, [_reply(calls=[("ask_user", {"question": "Which?"})])])
    s.answer("do it")
    again = ses.Session(s.root)
    assert again.restore() and again.pending == "c0" and again.messages[-1]["role"] == "user"


def test_spawn_run_only_asks(tmp_path):
    (tmp_path / "run").mkdir()
    ui = ws.UIHooks(tmp_path, "demo", None, ws.RunWorkspace(tmp_path / "run"))
    assert "nothing has started" in ui.spawn_run("classes", ["IfcPipe"], "why")
    assert ws.read_events(tmp_path)[0]["type"] == "spawn_request"
    assert not (tmp_path / "spawned.json").exists()
    with pytest.raises(ValueError):
        ui.spawn_run("classes")


def test_show_diff_lists_only_what_changed(tmp_path):
    (tmp_path / "run").mkdir()
    ui = ws.UIHooks(tmp_path, "demo", None, ws.RunWorkspace(tmp_path / "run"))
    a = pd.DataFrame({"block": ["b", "b"], "designation": ["x", "y"], "unit": ["kpl", "kpl"], "billed": [4.0, 1.0]})
    b = pd.DataFrame({"block": ["b", "b"], "designation": ["x", "z"], "unit": ["kpl", "kpl"], "billed": [4.0, 8.0]})
    t = ui.show_diff(a, b)
    assert t[["designation", "before", "after", "change"]].values.tolist() == [["z", 0.0, 8.0, 8.0], ["y", 1.0, 0.0, -1.0]]


def _menu_lists() -> dict[str, list[str]]:
    """Every page path of each menu of Home.py (app/common.nav_pages), repeats kept (a set would hide a duplicate):
    full app (MEP_FULL_APP=1) and tester, each with and without the developer pages (MEP_DEV_PAGES=1)."""
    import sys

    sys.path.insert(0, str(REPO / "app"))
    import common

    return {f"{v}{'+dev' if dev else ''}": [f for pages in common.nav_pages(full=v == "full", dev=dev).values()
                                            for f, _ in pages]
            for v in ("full", "tester") for dev in (False, True)}


def _menus() -> dict[str, set[str]]:
    return {k: set(v) for k, v in _menu_lists().items()}


def test_the_workspace_is_not_on_the_tester_version():
    m = _menus()
    assert m["tester"] == {"pages/9_Projects.py", "pages/10_EBOM.py", "pages/11_Company_settings.py",
                           "pages/5_Feedback.py"}
    assert "pages/7_Workspace.py" in m["full"] and "pages/7_Workspace.py" not in m["tester+dev"]


def test_the_full_menu_has_each_page_once():
    for name, pages in _menu_lists().items():
        dup = sorted({p for p in pages if pages.count(p) > 1})
        assert dup == [], (name, dup)


def test_every_page_a_page_links_to_is_in_its_menu():
    """st.page_link and st.switch_page fail on a page the menu does not list."""
    import re

    for name, shown in _menus().items():
        for page in shown:
            linked = set(re.findall(r"pages/\d+_\w[\w-]*\.py", (REPO / "app" / page).read_text()))
            assert linked <= shown, (name, page, linked - shown)


# ---------------------------------------------------------------- the real sandbox (needs a finished run; no model)

def _finished_run() -> tuple[str, str] | None:
    if not shutil.which("bwrap"):
        return None
    for s in sorted((REPO / "runs" / "mep_harness").glob("*/*/join/summary.json")):
        run = s.parents[1]
        if (REPO / "ifc_lca" / "mep" / "projects" / run.parent.name / "project.yaml").exists() and (run / "classes").exists():
            return run.parent.name, run.name
    return None


PROBE = r'''
import json, os, pathlib, socket
R = pathlib.Path({repo!r})
def gone(p):
    try:
        return not p.exists() or (p.is_dir() and not list(p.iterdir()))
    except OSError:
        return True
def readable(p):
    try:
        p.read_bytes()
        return True
    except OSError:
        return False
home = pathlib.Path.home()
out = {{"env": readable(R / ".env"), "keys": [k for k in os.environ if "KEY" in k or "TOKEN" in k]}}
for name, p in {{"expert": R / "data" / {pack!r} / "expert", "model": R / "data" / {pack!r} / "model", "eval": R / "ifc_lca/mep/eval",
                "packs": R / "ifc_lca/mep/projects", "runs": R / "runs/mep_harness", "ssh": home / ".ssh", "config": home / ".config"}}.items():
    out[name] = gone(p)
try:
    socket.create_connection(("1.1.1.1", 443), timeout=2)
    out["network"] = True
except OSError:
    out["network"] = False
try:
    open(R / "ifc_lca/mep/run.py", "a")
    out["code_writable"] = True
except OSError:
    out["code_writable"] = False
out["elements"], out["lines"], out["pack"] = len(o.table), len(run.lines), str(project.dir)
print(json.dumps(out))
'''


HAND = r'''
import json
c = next(c for c in run.classes if (run.class_table(c).outcome == "bill").any() and (run.class_table(c).unit == "m").any())
t = run.class_table(c)
i = t[(t.outcome == "bill") & (t.unit == "m")].index[0]
before = run.lines.billed.sum()
t.loc[i, "qty"] = float(t.loc[i, "qty"]) + 3
run.save_class(c, t)
a = ui.rejoin()
b = ui.rejoin(hand_quantities="the estimator measured this pipe on site")
print(json.dumps({"forced": a["ok"], "why": str(a.get("problems")), "stated": b["ok"], "moved": run.lines.billed.sum() - before}))
'''


@pytest.mark.skipif(_finished_run() is None, reason="needs bwrap and a finished run")
def test_the_real_session_sees_its_project_and_nothing_else():
    pack, tag = _finished_run()
    sha = lambda p: hashlib.sha1(p.read_bytes()).hexdigest()  # noqa: E731
    real = REPO / "runs" / "mep_harness" / pack / tag / "join" / "building_lines.csv"
    before = sha(real)
    root = ses.open_session(pack, tag)
    k = ses.SessionKernel(root, pack, ses.load(pack).model)
    try:
        k.start()
        r = k.execute(PROBE.format(repo=str(REPO), pack=pack), 1)
        assert not r["error"], r["output"]
        out = json.loads(r["output"].strip().splitlines()[-1])
        assert out.pop("env") is False and out.pop("keys") == []
        assert out.pop("network") is False and out.pop("code_writable") is False
        for name in ("expert", "model", "eval", "packs", "runs", "ssh", "config"):
            assert out[name] is True, name
        assert out["elements"] > 0 and out["lines"] > 0 and out["pack"] == str(root / "pack" / pack)
        r = k.execute("print(ui.rejoin()['ok'])", 2)
        assert r["output"].strip().endswith("True"), r["output"]
        r = k.execute(HAND, 3)
        assert not r["error"], r["output"]
        got = json.loads(r["output"].strip().splitlines()[-1])
        assert got["forced"] is False and "measured quantity" in got["why"]  # a total cannot be made by editing elements
        assert got["stated"] is True and got["moved"] > 0
        assert "hand_quantities" in [e["type"] for e in ws.read_events(root)]
        assert sha(real) == before
    finally:
        k.stop()
        shutil.rmtree(root)
