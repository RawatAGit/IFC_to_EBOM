"""A person's chat with the data (2026-11-06): one long-lived process per session, beside the batch harness (run.py).

usage: python -m ifc_lca.mep.session SESSION_DIR

The agent has python(code, label) in a persistent sandboxed session and ask_user(question, choices). It runs one
conversational turn per message: as many cells as it needs, then a reply. Python remains in charge of what costs money or
changes shared files: the session works on copies (open_session), a person keeps changes (keep_changes), and a person
starts agents (ui.spawn_run only asks). The page and this process talk through files in SESSION_DIR, so a browser reload
loses nothing: inbox.jsonl in, events.jsonl out (workspace.py).

SESSION_DIR = runs/sessions/<pack>/<id>/: meta.json, pack/<pack>/, run/, uploads/, ui/, transcript.jsonl, cells.py.
"""

from __future__ import annotations

import filecmp
import json
import os
import shutil
import subprocess
import sys
import time
import uuid
from pathlib import Path

from ifc_lca.base.providers import over_budget
from ifc_lca.mep.project import PACKS, load
from ifc_lca.mep.run import HERE, OUT, MepKernel
from ifc_lca.mep.workspace import emit
from ifc_lca.scout import scout as sc

SESSIONS = sc.REPO / "runs" / "sessions"
MAX_STEPS = 30          # model calls for one message
REFUSED = ("[harness] The model provider's content filter refused what stood here, so it was removed. Do not print the same "
           "text again: use only the parts you need, such as the table columns, and tell the person what could not be read.")
IDLE_EXIT_S = 3600      # the process ends after this long without a message; the page starts it again when needed
HOME_KEEP = ("Documents", ".local")
COPY_SKIP = shutil.ignore_patterns("checks", "runs", "plans", "transcript.jsonl", "cells.py", "kernel_stderr.log", "derived",
                                   "app_run.log", "__pycache__")

TOOLS = [
    {"type": "function", "function": {
        "name": "python",
        "description": ("Run Python in your persistent session (variables persist across messages). Preloaded: o, project, "
                        "run, uploads, ui, pd, np, json, math, Counter. Print what you want to see."),
        "parameters": {"type": "object", "properties": {
            "code": {"type": "string"},
            "label": {"type": "string", "description": "a few plain words for the person, e.g. 'Checked the sewer bends'"}},
            "required": ["code", "label"]}}},
    {"type": "function", "function": {
        "name": "ask_user",
        "description": "Ask the person one question and end your turn. Their reply comes back as the result.",
        "parameters": {"type": "object", "properties": {
            "question": {"type": "string"},
            "choices": {"type": "array", "items": {"type": "string"}, "description": "the likely answers, short"}},
            "required": ["question"]}}},
]


def open_session(pack: str, tag: str | None) -> Path:
    """A new session folder with copies of the pack and of the run's results."""
    root = SESSIONS / pack / uuid.uuid4().hex[:10]
    (root / "pack").mkdir(parents=True)
    (root / "uploads").mkdir()
    shutil.copytree(PACKS / pack, root / "pack" / pack, ignore=COPY_SKIP)
    if tag:
        shutil.copytree(OUT / pack / tag, root / "run", ignore=COPY_SKIP)
    else:
        (root / "run").mkdir()
    (root / "meta.json").write_text(json.dumps({"pack": pack, "tag": tag}))
    return root


def changed_files(root: Path) -> list[str]:
    """The pack files of a session that differ from the project pack, relative to the pack."""
    pack = json.loads((root / "meta.json").read_text())["pack"]
    mine, theirs = root / "pack" / pack, PACKS / pack
    out = []
    for f in sorted(p for p in mine.rglob("*") if p.is_file() and "__pycache__" not in p.parts):
        rel = f.relative_to(mine)
        if not (theirs / rel).exists() or not filecmp.cmp(f, theirs / rel, shallow=False):
            out.append(str(rel))
    return out


def keep_changes(root: Path) -> list[str]:
    """A person's decision: the session's pack files go into the project pack."""
    pack = json.loads((root / "meta.json").read_text())["pack"]
    done = changed_files(root)
    for rel in done:
        (PACKS / pack / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(root / "pack" / pack / rel, PACKS / pack / rel)
    return done


class SessionKernel(MepKernel):
    def __init__(self, root: Path, pack: str, model: str):
        super().__init__(["session", pack, str(root)], root, [])
        self.model = model

    def scope_args(self) -> list[str]:
        """A person steers this agent, so it sees less than a batch agent: this project only (its copy of the pack, its
        model, its cache files), and nothing of the home folder but the Python packages."""
        hide = lambda p: ["--tmpfs", str(p)] if p.is_dir() else ["--ro-bind", "/dev/null", str(p)]  # noqa: E731
        home = Path.home()
        out = ["--tmpfs", str(PACKS)]
        for p in (sc.REPO / "data").iterdir():
            if p.is_dir() and p.name != self.model:
                out += hide(p)
        out += ["--tmpfs", str(sc.CACHE)]
        for p in sorted(sc.CACHE.glob(f"{self.model}__*")):
            out += ["--ro-bind", str(p), str(p)]
        for p in sorted(home.iterdir()):
            if p.name not in HOME_KEEP and p.exists() and not p.is_symlink():
                out += hide(p)
        for p in sorted((home / ".local").iterdir()) if (home / ".local").exists() else []:
            if p.name != "lib" and p.exists() and not p.is_symlink():
                out += hide(p)
        return out


class Session(sc.Scout):
    CONSULT = False

    def __init__(self, root: Path):  # no Scout.__init__: a session keeps its folder
        self.dir = self.root = root
        meta = json.loads((root / "meta.json").read_text())
        self.pack, self.tag = meta["pack"], meta.get("tag")
        self.project = load(self.pack, root / "pack")
        if self.tag:
            self.project.apply_runtime_overrides(root / "run")
        self.messages, self.masked, self.calls, self.notes = [], set(), [], []
        self.cells, self.pending = 0, None
        self.state_file = root / "messages.json"

    # -- start
    def prepare(self) -> None:
        """A project with no run yet: convert its model and build the columns the session reads."""
        if (self.root / "run" / "location").exists():
            return
        emit(self.root, type="note", text="Reading your model. This takes a minute or more on a large file.")
        with (self.root / "prepare.log").open("w") as log:
            code = subprocess.call([sys.executable, str(sc.REPO / "tools" / "app_run.py"), self.pack, "--tag", "_prepare",
                                    "--stage", "prepare"], cwd=sc.REPO, stdout=log, stderr=subprocess.STDOUT,
                                   env={**os.environ, "PYTHONPATH": str(sc.REPO)})
        if code != 0:
            raise RuntimeError("the model could not be read")

    def opening(self) -> str:
        p = self.project
        s = self.root / "run" / "join" / "summary.json"
        state = (f"The run `{self.tag}` is loaded: {s.read_text()}" if s.exists() else
                 "No agents have run on this project yet: `run` is empty. Help the person get the project ready, then "
                 "offer `ui.spawn_run('all')`.")
        return (f"[The person has opened the project.] Project **{p.name}**: {len(p.blocks)} template blocks in "
                f"{len(p.tabs)} tabs, {self.kernel.n_members:,} elements in `o`.\n\nInputs:\n{p.inputs_text()}\n\n{state}\n\n"
                "Look at what is there, then greet the person in two or three sentences: what you see, and the one or two "
                "open points with the largest effect on the result, if any. If one needs a decision, use ask_user.")

    def restore(self) -> bool:
        if not self.state_file.exists():
            return False
        d = json.loads(self.state_file.read_text())
        self.messages, self.pending, self.cells = d["messages"], d.get("pending"), d.get("cells", 0)
        self.messages.append({"role": "user", "content": "[The session was restarted: the data is loaded again, but your "
                                                         "own variables are gone. Files you saved are still there.]"})
        return True

    def save(self) -> None:
        self.state_file.write_text(json.dumps({"messages": self.messages, "pending": self.pending, "cells": self.cells},
                                              ensure_ascii=False))

    # -- one message
    def answer(self, text: str) -> None:
        if self.pending:
            self.add({"role": "tool", "tool_call_id": self.pending, "content": text})
            self.pending = None
        else:
            self.add({"role": "user", "content": text})
        emit(self.root, type="turn_start")
        before = sum(c["cost_usd"] for c in self.calls)
        try:
            self.work()
        except Exception as exc:  # noqa: BLE001 - the person sees it in plain words and can go on; the log has the rest
            print(f"{type(exc).__name__}: {exc}", flush=True)
            emit(self.root, type="error", text=(
                "The model provider's safety filter keeps refusing this content, so I have stopped. A cleaned copy of the "
                "file, or a question about something else, will work." if "content_filter" in str(exc) else
                "The connection to the model failed, so I have stopped. Please send your message again."))
        self.save()
        emit(self.root, type="turn_end", cost_usd=round(sum(c["cost_usd"] for c in self.calls) - before, 4))

    def drop_refused(self, tell: bool) -> bool:
        """The provider's filter refuses a whole request, and would refuse every later one while the text remains in the
        conversation (seen on Azure with a line in an uploaded file): the newest input goes, the chat goes on."""
        for m in reversed(self.messages):
            if m["role"] in ("tool", "user") and m["content"] != REFUSED:
                m["content"] = REFUSED
                if tell:
                    emit(self.root, type="note", text="The model provider's safety filter refused some of this content, so I "
                                                      "could not read that part. If it came from a file, part of it is the cause.")
                return True
        return False

    def work(self) -> None:
        refusals = 0
        for step in range(MAX_STEPS + 1):
            if over_budget():
                emit(self.root, type="error", text="The budget for model use is used up, so I have stopped.")
                return
            last = step == MAX_STEPS
            if last:
                self.add({"role": "user", "content": "[harness] Enough steps for this message: reply now with what you have."})
            clean = [{k: v for k, v in m.items() if not k.startswith("_")} for m in self.messages]
            try:
                resp, usage = self.chat(clean, TOOLS, "none" if last else "auto")
            except Exception as exc:  # noqa: BLE001 - only the filter's refusal is handled here
                refusals += 1
                if "content_filter" in str(exc) and refusals <= 4 and self.drop_refused(refusals == 1):
                    continue
                raise
            self.calls.append(usage)
            self.log({"usage": usage})
            msg = resp.choices[0].message
            out = {"role": "assistant", "content": msg.content or ""}
            extra = getattr(msg, "model_extra", None) or {}
            rk = self.chat.row.reasoning_key
            if extra.get(rk) is not None:
                out[rk] = extra[rk]
            calls = msg.tool_calls or []
            if calls:
                out["tool_calls"] = [{"id": c.id, "type": "function", "function": {
                    "name": c.function.name, "arguments": c.function.arguments}, **sc.call_extra(c)} for c in calls]
            self.add(out)
            if msg.content and msg.content.strip():
                emit(self.root, type="assistant", text=msg.content.strip())
            if not calls:
                return
            self.run_calls(calls)
            if self.pending:
                return
            self.trim_context(usage["prompt"])

    def run_calls(self, calls) -> None:
        asked = None
        for c in calls:
            try:
                args = json.loads(c.function.arguments or "{}")
            except ValueError as exc:
                self.add({"role": "tool", "tool_call_id": c.id, "content": f"[harness] the arguments were not valid JSON ({exc})"})
                continue
            if c.function.name == "ask_user" and asked is None:
                asked = (c.id, args)
            elif c.function.name == "ask_user":
                self.add({"role": "tool", "tool_call_id": c.id, "content": "[harness] one question at a time; ask it later."})
            elif c.function.name == "python":
                t = time.time()
                result = self.run_python(str(args.get("code", "")))
                self.add({"role": "tool", "tool_call_id": c.id, "content": result})
                emit(self.root, type="step", label=str(args.get("label") or "Checked the data"), code=args.get("code", ""),
                     output=result[:4000], seconds=round(time.time() - t, 1), error=", error" in result.split("\n", 1)[0])
            else:
                self.add({"role": "tool", "tool_call_id": c.id, "content": "[harness] the tools are python and ask_user."})
        if asked:
            self.pending = asked[0]
            emit(self.root, type="ask", question=str(asked[1].get("question", "")),
                 choices=[str(x) for x in asked[1].get("choices") or []])

    # -- the background run a person started
    def watch_run(self) -> str | None:
        f = self.root / "spawned.json"
        if not f.exists():
            return None
        tag = json.loads(f.read_text())["tag"]
        src = OUT / self.pack / tag
        status = json.loads((src / "app_status.json").read_text()) if (src / "app_status.json").exists() else {}
        if not status.get("finished"):
            return None
        f.unlink()
        if status.get("returncode") != 0:
            emit(self.root, type="error", text=f"The background run stopped: {status.get('note') or 'see its log'}.")
            return f"[The background run {tag} stopped: {status.get('note')}. Tell the person.]"
        shutil.rmtree(self.root / "run")
        shutil.copytree(src, self.root / "run", ignore=COPY_SKIP)
        meta = json.loads((self.root / "meta.json").read_text())
        (self.root / "meta.json").write_text(json.dumps({**meta, "tag": tag}))
        self.tag = tag
        shutil.rmtree(self.root / "measured", ignore_errors=True)
        self.kernel.execute("ui.rebase(); ui.keep_measured()", 0)
        emit(self.root, type="run_done", tag=tag)
        return f"[The background run {tag} has finished and its result is loaded in `run`. Tell the person what changed.]"

    # -- the process
    def serve(self) -> None:
        (self.root / "worker.json").write_text(json.dumps({"pid": os.getpid()}))
        try:
            self.prepare()
            self.kernel = SessionKernel(self.root, self.pack, self.project.model)
            self.kernel.start()
            self.chat = sc.Chat()
            emit(self.root, type="ready", load_s=self.kernel.load_s)
            if not self.restore():
                self.add({"role": "system", "content": (HERE / "BRIEF_session.md").read_text(encoding="utf-8")})
                self.answer(self.opening())
        except Exception as exc:  # noqa: BLE001
            emit(self.root, type="error", text=f"The session could not start: {type(exc).__name__}: {exc}"[:400])
            emit(self.root, type="turn_end", cost_usd=0)
            (self.root / "worker.json").unlink(missing_ok=True)
            raise
        inbox, seen_file = self.root / "inbox.jsonl", self.root / "inbox.seen"
        seen = int(seen_file.read_text()) if seen_file.exists() else 0
        idle = time.time()
        try:
            while time.time() - idle < IDLE_EXIT_S:
                rows = inbox.read_text(encoding="utf-8").splitlines() if inbox.exists() else []
                note = self.watch_run()
                if note:
                    self.answer(note)
                    idle = time.time()
                if len(rows) > seen:
                    seen += 1
                    seen_file.write_text(str(seen))
                    self.answer(json.loads(rows[seen - 1])["text"])
                    idle = time.time()
                else:
                    time.sleep(0.4)
        finally:
            self.kernel.stop()
            (self.root / "worker.json").unlink(missing_ok=True)


if __name__ == "__main__":
    Session(Path(sys.argv[1])).serve()
