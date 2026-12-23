"""Minimal CodeAct scout harness (2026-10-11): one class, one agent, two tools.

usage: python -m ifc_lca.scout.scout BUILDING IfcClass [BUILDING IfcClass ...]
           [--parallel N] [--tag NAME] [--max-turns N] [--wall-min N]

The agent gets the brief (harness/BRIEF.md + the NodeReport contract) and two tools:
  python(code)  -> a persistent Python session (kernel.py) inside a bubblewrap sandbox: no network,
                   no API keys, held-out projects / earlier outputs / docs hidden, memory capped;
                   the class kit `k` and `try_rule()` are preloaded.
  submit(...)   -> the only way to finish: names a full try_rule run without report errors and carries
                   the checklist answers (brief), review items (bad data / unsettled / estimate / scope,
                   each pointing at a rule of the submitted report) and the written report; the harness
                   writes report.json, final/, review.json and REPORT.md.

Python only orchestrates: it runs code, clips output, trims old outputs from the context when the
prompt grows past a threshold (the session keeps the data), enforces budgets and checks submit.
It never interprets the data. The model comes from ifc_lca/config/providers.yaml (EI_PROVIDER,
else the row marked default: true).

Writes runs/codeact_harness_20261011/<tag>/<building>__<IfcClass>/:
  transcript.jsonl (every message and call usage), cells.py (every code cell, re-runnable),
  runs/try_NN/ (every try_rule run), final/, report.json, review.json, REPORT.md, run_meta.json.
"""

from __future__ import annotations

import argparse
import asyncio
import datetime as dt
import json
import os
import queue
import random
import re
import resource
import shutil
import subprocess
import sys
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from ifc_lca.scout import consult

REPO = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
OUT = REPO / "runs" / "codeact_harness_20261011"
CACHE = REPO / "runs" / "kit_cache"
POSITIONS = REPO / "runs" / "crossmodel_harness_20261011" / "positions"
CENSUS = REPO / "runs" / "crossmodel_harness_20261011" / "census"  # census volumes, read by k.census_volume() (P9)

SECTIONS = ("result", "data", "journal", "confidence", "limits", "traps", "tools")
# SCOUT_CHECKLIST=0 (checklist ablation, 2026-10-17): the brief without its checklist section, submit without it
CHECKLIST_ON = os.environ.get("SCOUT_CHECKLIST", "1") != "0"
CHECKLIST = ("restatement", "body", "entity", "labels", "zeros", "geometry", "hierarchy", "priced_unit",
             "plausibility", "bad_data") if CHECKLIST_ON else ()
REVIEW_KINDS = ("bad_data", "unsettled", "estimate", "scope")
SECTION_TITLES = {"result": "Result", "data": "The data", "journal": "Journal", "confidence": "Confidence",
                  "limits": "Limits", "traps": "Traps", "tools": "Tools"}
CTX_SOFT = 60_000        # prompt tokens: above this, old tool outputs leave the conversation
KEEP_RECENT = 4          # tool outputs always kept in full
STUCK_NOTE, STUCK_STOP = 4, 8   # identical python calls (numbers aside) in a row: note, then forced finish
SUBMIT_SHORT = ("Your rules are already saved with the try_rule run, so the written sections need not repeat them: "
                "keep each section to a few sentences and the whole call well under 10,000 characters.")
ARG_CAP = 20_000         # characters of one tool call; longer calls are not run and leave the conversation
OLD_ARG_KEEP = 2_000     # past CTX_SOFT, older calls longer than this are replaced by a stub (cells.py keeps them)
CTX_HARD = 150_000       # prompt tokens even after trimming: forced finish (MEP loop only since 2026-10-24)
MEMORY_FILE = "MEMORY.md"  # agents with MEMORY keep their working memory here
MEMORY_AT = int(os.environ.get("HARNESS_MEMORY_AT") or 150_000)   # prompt tokens: past this, rewrite memory + compact
MEMORY_CAP = int(os.environ.get("HARNESS_MEMORY_CAP") or 50_000)  # characters of MEMORY.md shown after a compaction
REASONING_AT = 80_000    # prompt tokens: above this, older turns' reasoning_content is blanked to "" (key kept: OpenCode
                         # Go refuses a request without it); it is resent on every call, ~70 % of long prompts (10-24)
CELL_TIMEOUT_S = 1500    # one python call (a full try_rule with text readings can take a while)
LOAD_TIMEOUT_S = 900
VMEM_KB = 8_000_000
HEAVY_KB: dict[tuple[str, str], int] = {}  # (building, class) -> memory cap in KB, for a class that needs more
HIDDEN = ("AGENTS.md", "CLAUDE.md", ".env", "runs", "archive", "docs", "ifc_lca/mep/eval")

TOOLS = [
    {"type": "function", "function": {
        "name": "python",
        "description": ("Run Python code in your persistent session (variables persist between calls). Preloaded: "
                        "k (the class kit), pd, np, json, math, Counter, try_rule(report, full=False). Print what "
                        "you want to see; a final bare expression is shown too. Long output is clipped (head and "
                        "tail); the full text of cell n remains in _out[n]."),
        "parameters": {"type": "object", "properties": {"code": {"type": "string"}}, "required": ["code"]}}},
    {"type": "function", "function": {
        "name": "submit",
        "description": ("Hand in your work and finish. run_id: your final try_rule(..., full=True) run (no report "
                        "errors). checklist: your answer for each angle of the brief's checklist. review: what a "
                        "person must look at (bad data, unsettled, estimates, scope). The other fields are your "
                        "written report (see the brief)."),
        "parameters": {"type": "object", "properties": {
            "run_id": {"type": "integer"},
            "checklist": {"type": "object", "properties": {c: {"type": "string"} for c in CHECKLIST},
                          "required": list(CHECKLIST)},
            "review": {"type": "array", "items": {"type": "object", "properties": {
                "where": {"type": "string", "description": "rule_id, rule_id/row_id, or 'class'"},
                "members": {"type": "integer"},
                "kind": {"type": "string", "enum": list(REVIEW_KINDS)},
                "what": {"type": "string"}}, "required": ["where", "members", "kind", "what"]}},
            **{s: {"type": "string"} for s in SECTIONS}},
            "required": ["run_id", "checklist", "review", *SECTIONS]}}},
]
if not CHECKLIST_ON:
    _submit = TOOLS[1]["function"]
    _submit["description"] = _submit["description"].replace(
        "checklist: your answer for each angle of the brief's checklist. ", "")
    del _submit["parameters"]["properties"]["checklist"]
    _submit["parameters"]["required"].remove("checklist")


# ---------------------------------------------------------------- prompt

def system_prompt() -> str:
    """The brief plus the contract source (byte-stable across calls, so the provider caches it)."""
    import inspect

    from ifc_lca.engine import contracts_core as c4

    v5 = (REPO / "ifc_lca/engine/contracts.py").read_text()
    v5 = v5[:v5.index("class Node(BaseModel):")].rstrip()
    v4 = "\n\n".join(inspect.getsource(getattr(c4, n)) for n in ("Condition", "ReadField", "ReadExample"))
    brief = (HERE / "BRIEF.md").read_text()
    if not CHECKLIST_ON:
        start = brief.index("## Checklist")
        brief = brief[:start] + brief[brief.index("\n## ", start) + 1:]
        brief = brief.replace("your answers to the checklist below, ", "")
    if consult.enabled():  # the brief's "no language model" boundary is about the agent's own code
        brief = brief.replace("Do not call any language model yourself.",
                              "Do not call any language model from your code (the `consult` tool is the one way to ask one).")
    return (brief + "\n\n## The contract (source)\n\n```python\n" + v5
            + "\n\n# from evidence_investigation_v4/contracts.py\n" + v4 + "```\n")


# ---------------------------------------------------------------- sandbox + kernel

MODEL_INPUTS = (".ifc", ".four_tables.duckdb", ".geometry.duckdb")  # the only files a release unhides


def held_out_paths() -> list[Path]:
    """Held-out project paths (HELD_OUT_NAMES) hidden from the sandbox. HELD_OUT_RELEASED=<name>[,<name>] unhides the
    MODEL INPUTS (IFC, four-table database, geometry store) of a project released for its held-out test. Its human
    references, reports, drafts and earlier outputs stay hidden, as does every other held-out project."""
    from ifc_lca.scout.opencode import held_out_paths as find

    released = [n.strip() for n in os.environ.get("HELD_OUT_RELEASED", "").lower().split(",") if n.strip()]
    return [p for p in find() if not (any(r in str(p).lower() for r in released)
                                      and p.is_file() and str(p).lower().endswith(MODEL_INPUTS))]


def extra_hidden() -> list[Path]:
    """Also hidden from every agent sandbox, because bubblewrap binds / read-only: each project's input and
    expert folders (data/<project>/model, data/<project>/expert), the finished example runs, the paths in MEP_BOM_SANDBOX_HIDE (os.pathsep separated), everything next to this folder
    (raw data, past runs, other use cases) and everything next to the workspace (other projects on this computer,
    with their expert files and keys). The last two apply below the home folder only, so the system remains visible."""
    out = sorted(REPO.glob("data/*/model")) + sorted(REPO.glob("data/*/expert"))
    out += [REPO / "examples"]
    out += [Path(p) for p in os.environ.get("MEP_BOM_SANDBOX_HIDE", "").split(os.pathsep) if p.strip()]
    for top in (REPO.parent, REPO.parent.parent):
        if Path.home() in top.parents:
            out += [p for p in top.iterdir() if p not in (REPO, REPO.parent)]
    return out


def interpreter_binds() -> list[str]:
    """The running Python (its venv and base installation) remains visible in every sandbox, wherever it is installed:
    a venv under the home folder or next to this folder would otherwise sit under a hidden path."""
    dirs = (Path(sys.prefix), Path(sys.base_prefix), Path(sys.executable).resolve().parent.parent)
    out = []
    for d in dict.fromkeys(dirs):
        if d.is_dir() and d != Path("/"):
            out += ["--ro-bind", str(d), str(d)]
    return out


def sandbox_args(workdir: Path) -> list[str]:
    args = ["bwrap", "--ro-bind", "/", "/", "--dev", "/dev", "--proc", "/proc", "--tmpfs", "/tmp",
            "--tmpfs", "/dev/shm", "--unshare-net", "--die-with-parent"]
    for p in [REPO / h for h in HIDDEN] + [Path.home() / ".claude"] + held_out_paths() + extra_hidden():
        if p.is_dir():
            args += ["--tmpfs", str(p)]
        elif p.exists():
            args += ["--ro-bind", "/dev/null", str(p)]
    args += ["--ro-bind", str(CACHE), str(CACHE)]
    if POSITIONS.exists():  # element positions of the optional positions file, read by k.position()
        args += ["--ro-bind", str(POSITIONS), str(POSITIONS)]
    if CENSUS.exists():
        args += ["--ro-bind", str(CENSUS), str(CENSUS)]
    args += interpreter_binds()
    args += ["--bind", str(workdir), str(workdir), "--chdir", str(workdir)]
    return args + ["--"]


def kernel_env() -> dict[str, str]:
    """No API keys or tokens enter the sandbox."""
    keep = ("PATH", "HOME", "LANG", "LC_ALL", "TZ", "USER")
    env = {k: os.environ[k] for k in keep if k in os.environ}
    env.update(PYTHONPATH=str(REPO), PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="4", MPLBACKEND="Agg")
    return env


class Kernel:
    def __init__(self, building: str, ifc_class: str, workdir: Path, reader_fn):
        self.building, self.ifc_class, self.workdir, self.reader_fn = building, ifc_class, workdir, reader_fn
        self.vmem_kb = HEAVY_KB.get((building, ifc_class), VMEM_KB)
        self.proc: subprocess.Popen | None = None
        self.lines: queue.Queue = queue.Queue()
        self.restarts = -1
        self.load_s = None

    def start(self) -> None:
        self.restarts += 1
        limit = self.vmem_kb * 1024
        cmd = sandbox_args(self.workdir) + [sys.executable, "-m", "ifc_lca.scout.kernel",
                                            self.building, self.ifc_class, str(self.workdir)]
        err = (self.workdir / "kernel_stderr.log").open("a")
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=err, text=True,
                                     encoding="utf-8", env=kernel_env(), bufsize=1,
                                     preexec_fn=lambda: resource.setrlimit(resource.RLIMIT_AS, (limit, limit)))
        self.lines = queue.Queue()
        threading.Thread(target=self._pump, args=(self.proc, self.lines), daemon=True).start()
        msg = self._next(LOAD_TIMEOUT_S)
        if msg is None or msg.get("op") != "ready":
            self.stop()
            raise RuntimeError(f"kernel did not start: {msg}")
        self.load_s, self.n_members = msg["load_s"], msg["n_members"]

    @staticmethod
    def _pump(proc, q) -> None:
        for line in proc.stdout:
            q.put(line)
        q.put(None)

    def _next(self, timeout: float) -> dict | None:
        try:
            line = self.lines.get(timeout=timeout)
        except queue.Empty:
            return {"op": "timeout"}
        return None if line is None else json.loads(line)

    def _send(self, msg: dict) -> None:
        self.proc.stdin.write(json.dumps(msg, ensure_ascii=False, default=str) + "\n")
        self.proc.stdin.flush()

    def stop(self) -> None:
        if self.proc and self.proc.poll() is None:
            self.proc.kill()
            self.proc.wait()

    def execute(self, code: str, cell: int) -> dict:
        self._send({"op": "exec", "code": code, "cell": cell})
        deadline = time.time() + CELL_TIMEOUT_S
        while True:
            msg = self._next(max(1.0, deadline - time.time()))
            if msg is None or msg.get("op") == "timeout":
                why = ("the session ended (most likely out of memory)" if msg is None
                       else f"the call ran longer than {CELL_TIMEOUT_S} s")
                self.stop()
                self.start()
                return {"output": f"[harness] {why}; a new session was started and k / try_rule are loaded again, "
                                  f"but your own variables are gone.", "error": True, "elapsed_s": None}
            if msg["op"] == "read":
                self._send(self._read(msg["kwargs"]))
            elif msg["op"] == "result":
                return msg

    def _read(self, kw: dict) -> dict:
        from ifc_lca.engine.contracts_core import ReadExample, ReadField

        try:
            batch = self.reader_fn(guide=kw["guide"], note=kw.get("note"), items=kw["items"],
                                   fields=[ReadField.model_validate(f) for f in kw["fields"]],
                                   examples=[ReadExample.model_validate(e) for e in kw["examples"]])
            return {"op": "read_result", "batch": batch.model_dump()}
        except Exception as exc:  # noqa: BLE001 - the engine records the failed read
            return {"op": "read_result", "error": f"{type(exc).__name__}: {exc}"[:500]}


# ---------------------------------------------------------------- model calls

def off_peak(now: dt.datetime) -> bool:
    """DeepSeek list price on weekdays 01-04 and 06-10 UTC; half price otherwise (providers.yaml)."""
    return now.weekday() >= 5 or not (1 <= now.hour < 4 or 6 <= now.hour < 10)


def cache_markers(messages: list[dict]) -> list[dict]:
    """Explicit prompt-cache breakpoints (Anthropic models cache only there): the system message and the two latest
    messages with text, so each turn reads the prefix the previous turn wrote. Returns a marked copy."""
    out = [dict(m) for m in messages]
    marks = [i for i, m in enumerate(out) if m.get("role") == "system"][:1]
    marks += [i for i, m in enumerate(out) if isinstance(m.get("content"), str) and m["content"].strip()
              and m.get("role") != "system"][-2:]
    for i in marks:
        out[i]["content"] = [{"type": "text", "text": out[i]["content"], "cache_control": {"type": "ephemeral"}}]
    return out


class Chat:
    def __init__(self):
        from ifc_lca.base.llm_transport import build_timeout_provider
        from ifc_lca.base.providers import active_row, require_endpoint, require_permission

        self.row = active_row()
        require_permission(self.row)
        if self.row.is_local:
            raise RuntimeError("the harness talks to an OpenAI-compatible row; local pool rows are not wired yet")
        require_endpoint(self.row)
        self.adc = None  # rows with auth google_adc: Google credentials whose token is refreshed before it expires
        if self.row.auth == "google_adc":
            import google.auth

            self.adc = google.auth.default(scopes=["https://www.googleapis.com/auth/cloud-platform"])[0]
            key = self._adc_token()
        else:
            key = os.environ.get(self.row.api_key_env or "", "").strip()
        if not key:
            raise RuntimeError(f"{self.row.api_key_env} is not set")
        # the row's headers, and one id per agent conversation where the row names a session header (OpenCode Go
        # routes a conversation's turns to the same upstream cache by it)
        from ifc_lca.base.providers import row_headers

        self.headers = row_headers(self.row)
        self.native = None  # an AnthropicCaller for rows of kind 'anthropic' (Messages API, compaction)
        self.compact_at = None
        if self.row.kind == "anthropic":
            from ifc_lca.scout.anthropic_chat import AnthropicCaller

            self.native = AnthropicCaller(self.row, key, self.headers)
            self.compact_at = int(os.environ.get("HARNESS_COMPACT_AT") or self.row.compact_at or 0) or None
            return
        self.client = build_timeout_provider(self.row.base_url, key).client
        self.markers = str(self.row.model or "").startswith("anthropic/")

    def __call__(self, messages: list[dict], tools: list[dict], tool_choice) -> tuple[object, dict]:
        if self.native:
            return asyncio.run(self.native.call(messages, tools, tool_choice))
        return asyncio.run(self._call(cache_markers(messages) if self.markers else messages, tools, tool_choice))

    def _adc_token(self) -> str:
        import google.auth.transport.requests

        from ifc_lca.base.llm_transport import build_timeout_provider

        exp = self.adc.expiry  # naive UTC
        now = dt.datetime.now(dt.timezone.utc).replace(tzinfo=None)
        if not self.adc.token or exp is None or (exp - now).total_seconds() < 600:
            self.adc.refresh(google.auth.transport.requests.Request())
            self.client = build_timeout_provider(self.row.base_url, self.adc.token).client
        return self.adc.token

    def compact(self, messages: list[dict], tools: list[dict], prompt_tokens: int) -> tuple[dict | None, dict] | None:
        """On-demand compaction when the conversation, after trimming, still passes ``compact_at`` tokens. None when
        the row has no limit or the conversation is under it; else (block or None, usage of the summary call)."""
        if not self.compact_at or prompt_tokens <= self.compact_at:
            return None
        if self.native.count(messages, tools) <= self.compact_at:
            return None
        return asyncio.run(self.native.compact(messages, tools))

    async def _call(self, messages, tools, tool_choice):
        from ifc_lca.base.local_models import transient_local_error
        from ifc_lca.base.providers import MAX_TOKENS, RESEND_DELAYS_S, ProviderStall, machine_slot

        row = self.row
        if self.adc:
            self._adc_token()
        async with machine_slot(row):
            for delay in (*(row.resend_delays_s or RESEND_DELAYS_S), None):
                t0 = time.time()
                try:
                    extra = {} if row.temperature is None else {"temperature": row.temperature}
                    resp = await asyncio.wait_for(self.client.chat.completions.create(
                        model=row.model, messages=messages, tools=tools, tool_choice=tool_choice, **extra,
                        max_tokens=MAX_TOKENS, extra_body=dict(row.extra_body),
                        extra_headers=self.headers or None), timeout=row.request_wall_s)
                    if resp.usage is not None and resp.choices:
                        return resp, self._usage(resp, time.time() - t0)
                    if delay is None:  # an empty answer (no choices or usage), seen from one OpenRouter endpoint
                        raise ProviderStall(f"{row.name}: empty answer")
                    reason = "empty answer"
                except TimeoutError:
                    if delay is None:
                        raise ProviderStall(f"{row.name}: no answer within {row.request_wall_s:g} s") from None
                    reason = "stall"
                except Exception as exc:
                    if delay is None or not transient_local_error(exc):
                        raise
                    reason = type(exc).__name__
                print(f"[{row.name}] {reason}; sending again in {delay}s", flush=True)
                await asyncio.sleep(delay * random.uniform(1.0, 1.25))

    def _usage(self, resp, latency: float) -> dict:
        u = resp.usage
        prompt = u.prompt_tokens or 0
        hit = getattr(u, "prompt_cache_hit_tokens", None)
        if hit is None:
            det = getattr(u, "prompt_tokens_details", None)
            hit = getattr(det, "cached_tokens", 0) if det is not None else 0
        hit = min(hit or 0, prompt)
        p = self.row.prices
        now = dt.datetime.now(dt.timezone.utc)
        factor = self.row.off_peak_factor if off_peak(now) else 1.0
        # Vertex Gemini leaves thinking out of completion_tokens but bills it as output (in total_tokens)
        completion = max(u.completion_tokens or 0, (u.total_tokens or 0) - prompt)
        cost = ((prompt - hit) * p.get("input", 0) + hit * p.get("cached", 0)
                + completion * p.get("output", 0)) / 1e6 * factor
        out = {"ts": now.isoformat(timespec="seconds"), "prompt": prompt, "cache_hit": hit,
               "completion": completion, "latency_s": round(latency, 1), "cost_usd": cost}
        from ifc_lca.base.providers import meter

        meter(cost, self.row.name, out["ts"])
        reported = getattr(u, "cost", None) or (getattr(u, "model_extra", None) or {}).get("cost")
        if reported:  # the provider's own figure (OpenRouter usage.cost) beats the list price; OpenCode Go reports 0
            # on a paid subscription since 2026-10-24, so 0 keeps the list-price estimate
            out["cost_usd"], out["cost_source"] = float(reported), "provider"
        return out


def call_extra(call) -> dict:
    """Provider data a tool call must carry back unchanged (Gemini 3: extra_content.google.thought_signature)."""
    extra = (getattr(call, "model_extra", None) or {}).get("extra_content")
    return {"extra_content": extra} if extra else {}


def stub_args(arguments: str) -> str:
    """A valid, short stand-in for a long tool call (the conversation keeps its shape)."""
    return json.dumps({"code": f"# [harness: a {len(arguments):,}-character call was removed from the conversation; "
                               f"the code of run cells is kept in cells.py and their variables in the session]"})


def blank_reasoning(messages: list[dict], keep: int = KEEP_RECENT) -> int:
    """Blank the reasoning of all but the latest `keep` assistant turns; returns how many were blanked. DeepSeek drops
    that reasoning itself when a user message starts a new turn; on OpenCode Go every message keeps it, so it is
    blanked here once the prompt passes REASONING_AT (one cache break at the trim point, as for tool outputs)."""
    turns = [m for m in messages if m["role"] == "assistant" and (m.get("reasoning_content") or m.get("reasoning"))]
    for m in turns[:-keep] if keep else turns:
        for key in ("reasoning_content", "reasoning"):
            if key in m:
                m[key] = ""
    return max(len(turns) - keep, 0)


def oversize_note(arguments: str, name: str = "python") -> str:
    lines = [ln for ln in arguments.split("\\n") if ln.strip()]
    top = max(Counter(lines).values()) if lines else 0
    rep = f" One line repeats {top} times." if top > 10 else ""
    if name == "submit":
        return (f"[harness] not accepted: the submit call was {len(arguments):,} characters (limit {ARG_CAP:,}).{rep} "
                f"{SUBMIT_SHORT}")
    return (f"[harness] not run: the call was {len(arguments):,} characters (limit {ARG_CAP:,}).{rep} Build large "
            f"structures with code from the data, or in parts.")


# ---------------------------------------------------------------- the scout

class Scout:
    IDLE_NOTE = "[harness] Continue with the python tool, or call submit when your final full try_rule run is done."
    # No forced submits. At the end of the budget only submit runs, under the normal check; the MEP
    # agents keep the earlier relaxed end-of-budget check (MEP was outside that change).
    RELAXED_FINISH = False
    TOOLS = TOOLS  # the agent's tools; force_finish sends only the one named submit
    # True: past MEMORY_AT the agent rewrites MEMORY_FILE and the history is replaced by it (no reasoning blanking).
    # Blanking every turn made agents forget their plan and rebuild it (2026-10-25).
    MEMORY = False
    CONSULT = True  # with HARNESS_CONSULT=1 the agent also gets the consult tool (consult.py); MEP agents: False

    def __init__(self, building: str, ifc_class: str, tag: str, max_turns: int, wall_min: float,
                 max_cost: float | None = None, run_dir: Path | None = None):
        self.building, self.ifc_class = building, ifc_class
        self.dir = run_dir or OUT / tag / f"{building}__{ifc_class}"
        if self.dir.exists() and any(self.dir.iterdir()):  # an earlier attempt: kept aside, this run starts clean
            self.dir.rename(self.dir.with_name(f"{self.dir.name}__failed_{int(time.time())}"))
        self.dir.mkdir(parents=True, exist_ok=True)
        self.max_turns, self.wall_s = max_turns, wall_min * 60
        self.max_cost = max_cost  # USD; past it the scout must submit (cheap-model tests)
        self.messages: list[dict] = []
        self.masked: set[int] = set()
        self.calls: list[dict] = []
        self.cells = 0
        self.status = "running"
        self.submitted: dict | None = None
        self.notes: list[str] = []
        self.streak, self.last_shape = 0, None
        self.forced_choice_ok = True  # False once the provider rejects a named/required tool_choice (thinking mode)
        self.finishing = False  # budget used up: only submit runs and the forced submit check applies, any tool_choice
        self.memory_asked: tuple[int, float] | None = None  # (turn, time) the agent was asked to rewrite MEMORY_FILE
        self.compactions = 0
        self.consults: list[dict] = []  # consult records (consults.jsonl)
        self.consult_limited = False

    # -- consult (HARNESS_CONSULT=1)
    def consult_on(self) -> bool:
        return self.CONSULT and consult.enabled()

    def agent_tools(self) -> list[dict]:
        """The agent's tools for a normal turn: TOOLS, plus consult when on (reduced lists, e.g. only submit at the end
        of a budget, are built from TOOLS and leave it out)."""
        return [*self.TOOLS, consult.TOOL] if self.consult_on() else self.TOOLS

    def consult_meta(self) -> dict:
        return {"consults": consult.summary(self.consults)} if self.consult_on() else {}

    # -- bookkeeping
    def log(self, entry: dict) -> None:
        with (self.dir / "transcript.jsonl").open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, ensure_ascii=False, default=str) + "\n")

    def add(self, msg: dict) -> None:
        self.messages.append(msg)
        self.log({"message": msg})

    def stuck_streak(self, code: str) -> int:
        """Length of the current run of python calls that are the same code apart from their numbers."""
        shape = re.sub(r"\d+", "#", re.sub(r"\s+", "", code))
        self.streak = self.streak + 1 if shape == self.last_shape else 1
        self.last_shape = shape
        return self.streak

    def run_python(self, code: str) -> str:
        self.cells += 1
        with (self.dir / "cells.py").open("a", encoding="utf-8") as fh:
            fh.write(f"\n# ---- cell {self.cells} (turn {len(self.calls)}) ----\n{code}\n")
        r = self.kernel.execute(code, self.cells)
        head = f"[cell {self.cells}{', error' if r['error'] else ''}" + (
            f", {r['elapsed_s']} s]\n" if r.get("elapsed_s") is not None else "]\n")
        return head + r["output"]

    def trim_context(self, prompt_tokens: int) -> None:
        """Past CTX_SOFT, old tool outputs are replaced by a stub (the session still holds the data)."""
        if prompt_tokens <= CTX_SOFT:
            return
        outputs = [i for i, m in enumerate(self.messages) if m["role"] == "tool" or m.get("_output")]
        for i in outputs[:-KEEP_RECENT]:
            m = self.messages[i]
            if i in self.masked or len(m["content"]) < 400:
                continue
            first = m["content"].split("\n", 1)[0]
            m["content"] = f"{first} [output removed from the conversation to save space; see _out[...] in the session]"
            self.masked.add(i)
        calls = [i for i, m in enumerate(self.messages) if m["role"] == "assistant" and m.get("tool_calls")]
        for i in calls[:-KEEP_RECENT]:
            for t in self.messages[i]["tool_calls"]:
                if len(t["function"]["arguments"]) > OLD_ARG_KEEP:
                    t["function"]["arguments"] = stub_args(t["function"]["arguments"])
        blanked = blank_reasoning(self.messages) if prompt_tokens > REASONING_AT and not self.MEMORY else 0
        self.notes.append(f"trimmed at turn {len(self.calls)} ({prompt_tokens:,} prompt tokens"
                          + (f"; reasoning of {blanked} older turns blanked)" if blanked else ")"))

    # -- memory (agents with MEMORY)
    def memory_brief(self) -> str:
        """The memory paragraph appended to the opening message."""
        return (f"\n\nMemory: keep a file `{MEMORY_FILE}` in your working directory. When this conversation gets long "
                f"(about {MEMORY_AT // 1000}k tokens) it is compacted: the history is removed and you continue from this "
                f"task, {MEMORY_FILE} and your files on disk. Write into it as you learn: what the data holds, each "
                f"decision with its evidence, which of your files are current and which are dead ends, what is done and "
                f"what comes next. Keep it under {MEMORY_CAP:,} characters: rewrite it rather than let it grow.")

    def memory_step(self, prompt_tokens: int) -> None:
        """Past MEMORY_AT the agent is asked to rewrite MEMORY_FILE while it still holds its history; once it has (or
        two turns later) the conversation is rebuilt from the system message, the task and that file."""
        if self.finishing or self.submitted:  # nothing follows a hand-in (smoke 2026-10-25: a request after submit)
            return
        if self.memory_asked is None:
            if prompt_tokens > MEMORY_AT:
                self.memory_asked = (len(self.calls), time.time())
                self.add({"role": "user", "content": (
                    f"[harness] Your conversation is long ({prompt_tokens:,} tokens) and will be compacted after your "
                    f"next call: everything except the task and your files on disk will be removed. Rewrite "
                    f"{MEMORY_FILE} now, concisely (at most {MEMORY_CAP:,} characters), so that you can continue from it "
                    f"alone: the state of the work (done / not done), what the data holds, your decisions with their "
                    f"evidence, which files are current and which are obsolete, and your next steps. Rewrite it, do "
                    f"not append.")})
            return
        turn, asked = self.memory_asked
        f = self.dir / MEMORY_FILE
        written = f.exists() and f.stat().st_mtime >= asked
        if not written and len(self.calls) - turn == 1:
            self.add({"role": "user", "content": f"[harness] {MEMORY_FILE} was not rewritten. Rewrite it now; the "
                                                 f"compaction follows your next call."})
        elif written or len(self.calls) - turn >= 2:
            self.compact_to_memory(written)

    def compact_to_memory(self, written: bool) -> None:
        self.compactions += 1
        k, used = self.compactions, len(self.calls)
        f = self.dir / MEMORY_FILE
        text = f.read_text(encoding="utf-8", errors="replace") if f.exists() else ""
        (self.dir / "logs").mkdir(exist_ok=True)
        (self.dir / "logs" / f"memory_{k}.md").write_text(text, encoding="utf-8")
        over = (f"\n[harness] {MEMORY_FILE} is {len(text):,} characters, over the {MEMORY_CAP:,} limit: only the first "
                f"{MEMORY_CAP:,} are shown. Rewrite it concisely as your first action." if len(text) > MEMORY_CAP else "")
        content = (f"[harness] Compaction {k}. Your conversation history was removed; the task above, your files on "
                   f"disk and {MEMORY_FILE} remain."
                   + ("" if written else f" You did not rewrite {MEMORY_FILE} when asked: this is its last version.")
                   + f"\n\n{MEMORY_FILE}:\n-----\n{text[:MEMORY_CAP] or '(missing or empty)'}\n-----{over}\n\n"
                   f"Files in your folder (newest first):\n{self.file_list()}\n\nContinue from where {MEMORY_FILE} "
                   f"says you are.")
        self.log({"compacted": {"turn": used, "k": k, "messages_replaced": len(self.messages) - 2,
                                "memory_chars": len(text), "written": written}})
        self.messages = self.messages[:2]  # system + task, byte-identical: the cached prefix holds
        self.masked = set()
        self.memory_asked = None
        self.add({"role": "user", "content": content})
        self.notes.append(f"compacted {k} at turn {used} ({self.calls[-1]['prompt']:,} prompt tokens; {MEMORY_FILE} "
                          f"{len(text):,} characters{'' if written else ', not rewritten when asked'})")

    def file_list(self, limit: int = 60) -> str:
        """The agent's own files, newest first (inputs, logs and the harness's records left out)."""
        skip = {"input", "logs", "__pycache__"}
        files = [p for p in self.dir.rglob("*") if p.is_file() and p.name not in ("transcript.jsonl", "run_meta.json")
                 and not skip & set(p.relative_to(self.dir).parts[:-1])]
        files.sort(key=lambda p: p.stat().st_mtime, reverse=True)
        now = time.time()
        lines = [f"{p.relative_to(self.dir)} · {p.stat().st_size:,} bytes · written {(now - p.stat().st_mtime) / 60:.0f} "
                 f"min ago" for p in files[:limit]]
        return "\n".join(lines + ([f"... and {len(files) - limit} more"] if len(files) > limit else [])) or "(none)"

    # -- submit
    def check_submit(self, args: dict, forced: bool) -> str | None:
        try:
            run_id = int(args.get("run_id"))
        except (TypeError, ValueError):
            return "run_id must be the integer run_id of a try_rule run."
        path = self.dir / "runs" / f"try_{run_id:02d}" / "try_rule_result.json"
        if not path.exists():
            return f"there is no try_rule run {run_id}."
        res = json.loads(path.read_text())
        if "schema_error" in res:
            return f"run {run_id} did not validate (schema_error)."
        if not res.get("full"):
            return f"run {run_id} was not full; run try_rule(report, full=True) and submit that run_id."
        if res.get("report_errors") and not forced:
            return (f"run {run_id} has {len(res['report_errors'])} report errors, e.g. "
                    f"{json.dumps(res['report_errors'][:3], ensure_ascii=False)[:1500]}. Fix them and run again.")
        missing = [s for s in SECTIONS if not str(args.get(s, "")).strip()]
        if missing and not forced:
            return f"empty report sections: {missing}."
        checklist = args.get("checklist") if isinstance(args.get("checklist"), dict) else {}
        unanswered = [c for c in CHECKLIST if not str(checklist.get(c, "")).strip()]
        if unanswered and not forced:
            return f"checklist angles not answered: {unanswered}."
        review = args.get("review") if isinstance(args.get("review"), list) else []
        problems = self.review_problems(review, run_id)
        if problems and not forced:
            return "review items: " + "; ".join(problems[:5])
        self.write_final(run_id, res, args)
        return None

    def review_problems(self, review: list, run_id: int) -> list[str]:
        """Each item names a place that exists in the submitted report, a member count and a known kind."""
        rep = json.loads((self.dir / "runs" / f"try_{run_id:02d}" / "report.json").read_text())
        places = {"class"} | {r["rule_id"] for r in rep["rules"]} | {
            f"{r['rule_id']}/{row['row_id']}" for r in rep["rules"] for row in r.get("rows", [])}
        out = []
        for i, item in enumerate(review):
            if not isinstance(item, dict):
                out.append(f"item {i} is not an object")
                continue
            if item.get("where") not in places:
                out.append(f"item {i}: where={item.get('where')!r} is not 'class' or a rule_id(/row_id) of run {run_id}")
            if item.get("kind") not in REVIEW_KINDS:
                out.append(f"item {i}: kind must be one of {list(REVIEW_KINDS)}")
            if not isinstance(item.get("members"), int) or item["members"] < 0:
                out.append(f"item {i}: members must be a non-negative integer")
            if not str(item.get("what", "")).strip():
                out.append(f"item {i}: 'what' is empty")
        return out

    def write_final(self, run_id: int, res: dict, args: dict) -> None:
        src = self.dir / "runs" / f"try_{run_id:02d}"
        final = self.dir / "final"
        if final.exists():
            shutil.rmtree(final)
        shutil.copytree(src, final)
        shutil.copy(src / "report.json", self.dir / "report.json")
        lines = [f"### {self.building} / {self.ifc_class}", "",
                 f"Engine summary of the final try_rule run ({run_id}, full):", "",
                 "| rule/row | billed | free of codes | totals | fixed codes |", "|---|---|---|---|---|"]
        for key, v in res["rows_per_rule_row"].items():
            tot = ", ".join(f"{q:,.3f} {u}" for u, q in v["totals"].items()) or "–"
            lines.append(f"| {key} | {v['billed']} | {v['free_of_fixed_codes']} | {tot} | {v['fixed_codes'] or '–'} |")
        lines += ["", f"Members with no billed row: {res['members_with_no_billed_row'] or 'none'}; "
                      f"excluded: {res['excluded_members']}; report errors: {len(res['report_errors'])}.", ""]
        for i, s in enumerate(SECTIONS, 1):
            lines += [f"{i}. **{SECTION_TITLES[s]}**", "", str(args.get(s, "")).strip() or "(empty)", ""]
        lines += ["8. **Effort** (harness)", "", self.effort_text(), ""]
        review = args.get("review") if isinstance(args.get("review"), list) else []
        lines += ["9. **Review items**", ""]
        if review:
            lines += ["| where | members | kind | what |", "|---|---|---|---|"]
            for it in review:
                if isinstance(it, dict):
                    what = str(it.get("what", "")).replace("|", "/").replace("\n", " ")
                    lines.append(f"| {it.get('where')} | {it.get('members')} | {it.get('kind')} | {what} |")
        else:
            lines.append("(none)")
        checklist = args.get("checklist") if isinstance(args.get("checklist"), dict) else {}
        lines += ["", "10. **Checklist**", ""] + [f"- **{c}** — {str(checklist.get(c, '')).strip() or '(empty)'}"
                                                  for c in CHECKLIST] + [""]
        (self.dir / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")
        (self.dir / "review.json").write_text(json.dumps({"review": review, "checklist": checklist},
                                                         ensure_ascii=False, indent=1), encoding="utf-8")
        self.submitted = {"run_id": run_id, "report_errors": len(res["report_errors"])}

    def effort_text(self) -> str:
        t = self.totals()
        tries = len(list((self.dir / "runs").glob("try_*"))) if (self.dir / "runs").exists() else 0
        return (f"{len(self.calls)} model turns, {self.cells} python cells, {tries} try_rule runs, "
                f"{(time.time() - self.t0) / 60:.1f} min; prompt {t['prompt']:,} tokens "
                f"({t['cache_hit']:,} cached), output {t['completion']:,}; ${t['cost_usd']:.3f}.")

    def try_runs(self) -> int:
        return len(list((self.dir / "runs").glob("try_*"))) if (self.dir / "runs").exists() else 0

    def totals(self) -> dict:
        return {k: sum(c[k] for c in self.calls) for k in ("prompt", "cache_hit", "completion", "cost_usd")}

    # -- loop
    def turn(self, tools: list[dict], tool_choice="auto") -> None:
        clean = [{k: v for k, v in m.items() if not k.startswith("_")} for m in self.messages]
        resp, usage = self.chat(clean, tools, tool_choice)
        self.calls.append(usage)
        self.log({"usage": usage})
        msg = resp.choices[0].message
        out = {"role": "assistant", "content": msg.content or ""}
        extra = getattr(msg, "model_extra", None) or {}
        if extra.get("reasoning_details"):  # OpenRouter reasoning blocks go back unchanged (Anthropic thinking with
            out["reasoning_details"] = extra["reasoning_details"]  # tools needs them)
        # DeepSeek thinking (even ""): OpenCode Go refuses the next request without it (HTTP 400, 2026-10-22);
        # Ollama returns and takes it as "reasoning" (the row's reasoning_key)
        rk = getattr(getattr(self.chat, "row", None), "reasoning_key", "reasoning_content")
        if extra.get(rk) is not None:
            out[rk] = extra[rk]
        calls = msg.tool_calls or []
        oversized = {c.id: oversize_note(c.function.arguments or "", c.function.name) for c in calls
                     if len(c.function.arguments or "") > ARG_CAP}
        if calls:
            out["tool_calls"] = [{"id": c.id, "type": "function", "function": {
                "name": c.function.name,
                "arguments": stub_args(c.function.arguments) if c.id in oversized else c.function.arguments},
                **call_extra(c)} for c in calls]
        if oversized:  # the transcript keeps the raw call for audit; the conversation gets the stub
            self.log({"oversized_calls": {c.id: c.function.arguments for c in calls if c.id in oversized}})
        self.add(out)
        if not calls:
            block = re.search(r"```(?:python)?\n(.*?)```", msg.content or "", re.S)
            if block:  # text fallback: a fenced python block is run like a python call
                self.add({"role": "user", "_output": True,
                          "content": "[harness ran your python block]\n" + self.run_python(block.group(1))})
            else:
                self.idle += 1
                self.add({"role": "user", "content": self.IDLE_NOTE})
            return
        self.idle = 0
        for c in calls:
            if c.id in oversized:
                self.add({"role": "tool", "tool_call_id": c.id, "content": oversized[c.id]})
                continue
            try:
                args = json.loads(c.function.arguments or "{}")
                if isinstance(args, dict) and set(args) == {"arguments"}:  # a payload wrapped one level too deep
                    inner = args["arguments"]
                    args = json.loads(inner) if isinstance(inner, str) else inner
            except ValueError as exc:
                result = f"[harness] the arguments were not valid JSON ({exc}); send the call again."
                if c.function.name == "submit":
                    result += " " + SUBMIT_SHORT
            else:
                finishing = tool_choice != "auto" or self.finishing
                if finishing and c.function.name != "submit":
                    result = "[harness] the budget is used up: only submit is available now."
                elif c.function.name == "python":
                    code = str(args.get("code", ""))
                    result = self.run_python(code)
                    streak = self.stuck_streak(code)
                    if streak == STUCK_NOTE:
                        result += (f"\n[harness] Your last {streak} calls are the same code with different numbers. "
                                   "Step back: say what you are trying to learn and get it another way.")
                        self.notes.append(f"stuck note at turn {len(self.calls)}")
                elif c.function.name == "submit":
                    err = self.check_submit(args, forced=finishing and self.RELAXED_FINISH)
                    result = "[harness] submitted." if err is None else f"[harness] not accepted: {err}"
                elif c.function.name == "consult" and self.consult_on():
                    result = consult.ask(self, args)
                else:
                    result = f"[harness] unknown tool {c.function.name!r}; the tools are python and submit."
            self.add({"role": "tool", "tool_call_id": c.id, "content": result})
        self.trim_context(usage["prompt"])
        self.maybe_compact(usage["prompt"], tools)

    def maybe_compact(self, prompt_tokens: int, tools: list[dict]) -> None:
        """Rows with ``compact_at``: past it (after trimming), the conversation is replaced by the API's summary.
        Only between rounds (every tool call has its result) and never while finishing. Agents with MEMORY compact to
        their memory file instead (memory_step)."""
        if self.MEMORY:
            return self.memory_step(prompt_tokens)
        if self.finishing or not hasattr(self.chat, "compact"):
            return
        clean = [{k: v for k, v in m.items() if not k.startswith("_")} for m in self.messages]
        done = self.chat.compact(clean, tools, prompt_tokens)
        if done is None:
            return
        block, usage = done
        self.calls.append(usage)
        self.log({"usage": usage})
        if block is None:
            self.notes.append(f"compaction at turn {len(self.calls)} gave no summary ({usage.get('compaction')})")
            return
        from ifc_lca.scout.anthropic_chat import RESUME_NOTE

        self.log({"compacted": {"turn": len(self.calls), "messages_replaced": len(self.messages) - 1}})
        self.messages = [self.messages[0]]  # the system brief remains
        self.add({"role": "assistant", "content": "", "anthropic_content": [block]})
        self.add({"role": "user", "content": RESUME_NOTE})
        self.masked = set()
        self.notes.append(f"compacted at turn {len(self.calls)} ({prompt_tokens:,} prompt tokens before trimming)")

    def finish_note(self) -> str:
        """The end-of-budget note; a scout's last draft is run in full first if it has no full run."""
        runs = sorted((self.dir / "runs").glob("try_*")) if (self.dir / "runs").exists() else []
        full = [r for r in runs if json.loads((r / "try_rule_result.json").read_text()).get("full")]
        note = ""
        drafts = [r for r in runs if (r / "report.json").exists()]
        if not full and drafts:
            out = self.run_python(f"try_rule(json.load(open({str(drafts[-1] / 'report.json')!r})), full=True)")
            note = f" The harness ran your last draft in full:\n{out[:3000]}"
            self.notes.append(f"harness ran {drafts[-1].name} in full")
        return ("[harness] Your budget is used up. Call submit now with the run_id of your latest full try_rule run "
                "and your written report." + note)

    def force_finish(self) -> None:
        """Budget reached: only submit runs, under the normal check (any tool_choice the provider accepts); else
        salvage() keeps the latest clean result. Shared by the scouts, ownership and cross-model agents."""
        self.add({"role": "user", "content": self.finish_note()})
        self.finishing = True
        for _ in range(5):
            for choice in ({"type": "function", "function": {"name": "submit"}}, "required", "auto"):
                if choice != "auto" and not self.forced_choice_ok:
                    continue
                try:  # thinking-mode providers reject a named or required tool_choice
                    self.turn([t for t in self.TOOLS if t["function"]["name"] == "submit"], choice)
                    break
                except Exception as exc:  # noqa: BLE001 - try the next tool_choice
                    self.notes.append(f"forced submit with tool_choice={choice!r} failed: "
                                      f"{type(exc).__name__}: {exc}"[:300])
                    if choice != "auto" and "tool_choice" in str(exc):
                        self.forced_choice_ok = False  # remembered: later attempts go to 'auto' directly
            if self.submitted:
                return
        self.salvage()

    def salvage(self) -> None:
        """No submit after the budget: keep the latest clean full run (no report errors) as the result, marked as
        such; a run with report errors is never kept."""
        runs = sorted((self.dir / "runs").glob("try_*")) if (self.dir / "runs").exists() else []
        res = {r: json.loads((r / "try_rule_result.json").read_text()) for r in runs}
        full = [r for r in runs if (r / "report.json").exists() and res[r].get("full")
                and not res[r].get("report_errors") and "schema_error" not in res[r]]
        if not full:
            return
        self.write_final(res[full[-1]]["run_id"], res[full[-1]],
                         {s: "(not written: the scout did not submit before its budget ran out)" for s in SECTIONS})
        self.submitted["salvaged"] = True
        self.notes.append(f"salvaged {full[-1].name} without a written report")

    def run(self) -> dict:
        from ifc_lca.engine.agents import make_reader_fn

        self.t0 = time.time()
        self.idle = 0
        self.chat = Chat()
        reader = make_reader_fn("v4", f"codeact_harness.{self.building}__{self.ifc_class}")
        self.kernel = Kernel(self.building, self.ifc_class, self.dir, reader)
        try:
            self.kernel.start()
            self.add({"role": "system", "content": system_prompt()})
            self.add({"role": "user", "content": f"Building `{self.building}`, class {self.ifc_class} "
                                                 f"({self.kernel.n_members} members). The kit is loaded as `k`. "
                                                 f"Begin."})
            warned = False
            while not self.submitted:
                left = self.max_turns - len(self.calls)
                last_prompt = self.calls[-1]["prompt"] if self.calls else 0
                if (left <= 0 or time.time() - self.t0 > self.wall_s or self.idle >= 3 or self.streak >= STUCK_STOP
                        or (self.max_cost and self.totals()["cost_usd"] >= self.max_cost)):
                    self.notes.append(f"budget stop: turns={len(self.calls)} idle={self.idle} streak={self.streak} prompt={last_prompt:,} "
                                      f"cost=${self.totals()['cost_usd']:.3f} "
                                      f"wall={(time.time() - self.t0) / 60:.1f} min")
                    self.force_finish()
                    break
                used = len(self.calls)
                if used == 40 and self.try_runs() == 0:
                    self.add({"role": "user", "content": "[harness] 40 turns used and no try_rule run yet. Draft "
                                                         "rules now: try_rule's facts are also a view of the data, and "
                                                         "you keep exploring from there."})
                for share in (0.5, 0.8):
                    if used == int(self.max_turns * share):
                        self.add({"role": "user", "content": f"[harness] {left} of {self.max_turns} turns left."})
                if left <= 10 and not warned:
                    warned = True
                    self.add({"role": "user", "content": f"[harness] {left} turns left. Finish your rules, run "
                                                         f"try_rule(report, full=True) and call submit."})
                self.turn(self.agent_tools())
            self.status = ("salvaged_no_submit" if self.submitted and self.submitted.get("salvaged")
                           else "submitted" if self.submitted else "no_submit")
        except Exception as exc:  # noqa: BLE001 - recorded in run_meta
            self.status = f"error: {type(exc).__name__}: {exc}"[:500]
        finally:
            self.kernel.stop()
        meta = {"building": self.building, "ifc_class": self.ifc_class, "provider": self.chat.row.name,
                "model": self.chat.row.model, "status": self.status, "submitted": self.submitted,
                "turns": len(self.calls), "cells": self.cells,
                "try_rule_runs": len(list((self.dir / "runs").glob("try_*"))) if (self.dir / "runs").exists() else 0,
                "wall_s": round(time.time() - self.t0, 1), "started_at": round(self.t0, 1),
                "finished_at": round(time.time(), 1), "kernel_load_s": self.kernel.load_s,
                "kernel_restarts": max(self.kernel.restarts, 0), "max_prompt": max((c["prompt"] for c in self.calls),
                                                                                   default=0),
                "trimmed_outputs": len(self.masked), "notes": self.notes, **self.totals(), **self.consult_meta()}
        (self.dir / "run_meta.json").write_text(json.dumps(meta, indent=1))
        print(json.dumps({k: meta[k] for k in ("building", "ifc_class", "status", "turns", "cells", "wall_s",
                                                "max_prompt", "cost_usd")}), flush=True)
        return meta

def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("jobs", nargs="+", help="BUILDING IfcClass pairs")
    ap.add_argument("--parallel", type=int, default=1)
    ap.add_argument("--tag", default="ds_off")
    ap.add_argument("--max-turns", type=int, default=300)
    ap.add_argument("--wall-min", type=float, default=240)
    ap.add_argument("--max-cost", type=float, default=None, help="USD per class; then the scout must submit")
    a = ap.parse_args(argv)
    assert len(a.jobs) % 2 == 0, "jobs come in BUILDING IfcClass pairs"
    jobs = list(zip(a.jobs[::2], a.jobs[1::2]))
    with ThreadPoolExecutor(a.parallel) as ex:
        list(ex.map(lambda j: Scout(j[0], j[1], a.tag, a.max_turns, a.wall_min, a.max_cost).run(), jobs))


if __name__ == "__main__":
    main()
