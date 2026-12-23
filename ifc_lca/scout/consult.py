"""The `consult` tool (2026-10-25): an LCA agent asks Gemini 3.8 Flash as a knowledge base.

Switch: HARNESS_CONSULT=1 (default off: tool lists, briefs and run_meta stay as they were). The LCA agents (class scouts,
ownership, cross-model, EPD, mapping) get the tool from Scout.agent_tools(); the MEP agents never do (CONSULT = False),
and the reduced lists the harness sends at the end of a budget (only submit) leave it out.

One call: the agent's question and facts (the consultant sees nothing else), a fixed system instruction, ungrounded
unless `search` is true (Google Search grounding). Two calls at a time machine-wide (lock files, as
providers.machine_slot). A failure answers "consult unavailable" and never ends a run. Every consult is appended to
<run_dir>/consults.jsonl; run_meta gets `consults` (count, errors, tokens, est_usd). Gemini spend remains out of the Go
usage meter (that meter gates Go only).

`call_structured` (2026-10-26) is the same call with a caller's system instruction and a JSON response schema, behind
the same slots, resends and outage guard. It is not the agent's tool
and does not count towards MAX_PER_RUN.

`cache` / `uncache` (2026-10-27): the auditor's shared system text (policy, reference lines, every record, the whole
hand-in) as an explicit Gemini context cache, so every block call bills it at the cached price (final_v4: 79 % of the
audit's input tokens were that text, 16 % billed as cached). Without a cache (creation failed, a route without caches,
a grounded call) the call sends the system text as before.
"""

from __future__ import annotations

import datetime as dt
import fcntl
import json
import os
import random
import tempfile
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from urllib.parse import urlparse

MODEL = "gemini-3.8-flash"
TIMEOUT_S = 120
RETRY_DELAYS_S = (30, 90)        # after a 5xx / timeout
# 2026-10-26: a 429 (RESOURCE_EXHAUSTED) is a quota limit, not an outage: short resends (5-15 s, plus up to 20 % jitter),
# about a minute in all so a per-minute quota window passes; it never counts toward the outage guard below.
RATE_LIMIT_DELAYS_S = (5, 10, 15, 15, 15)
SLOTS = int(os.environ.get("HARNESS_GEMINI_SLOTS") or 2)  # concurrent Gemini calls (consults + audit) across all
                                 # processes; env override for a pass with more agents (2026-10-26)
SLOT_WAIT_S = 600                # waiting longer for a slot counts as unavailable
MAX_PER_RUN = 40                 # cost / loop guard, like max_turns: past it the tool answers "limit reached"
FACTS_CAP = 200_000              # characters of facts sent (input guard)
PRICE_IN, PRICE_OUT, PRICE_GROUNDED = 0.75, 3.75, 0.035   # USD per M tokens in / out; per grounded call
PRICE_CACHED = PRICE_IN / 10     # USD per M cached input tokens: Vertex bills implicit-cache hits of Gemini 2.5+
                                 # Flash at 10 % of the input price; TO CONFIRM for gemini-3.8-flash (pricing page)
PRICE_CACHE_HOUR = 1.0           # USD per M tokens per hour an explicit cache is stored (Gemini 2.5 Flash; TO CONFIRM)
CACHE_TTL_S = 3 * 3600           # an explicit cache outlives one audit (the final_v4 audits took 11-140 min)
UNAVAILABLE = "[consult] consult unavailable right now; decide without it."
LIMIT = "[consult] consult limit reached for this run; decide without it."

SYSTEM = ("You are a construction-engineering and building-materials consultant to an LCA agent. "
          "Answer the question from the facts given and your general knowledge. Reply concisely (at most "
          "250 words) in this form: what it is; the answer; values with units and plausible ranges; confidence (high, "
          "medium or low); if uncertain, what fact would settle it. Do not comment on the software, the process or the "
          "data pipeline. Say \"cannot tell\" when the facts do not settle it.")

TOOL = {"type": "function", "function": {
    "name": "consult",
    "description": ("Ask a second model with broad construction-engineering and building-product knowledge. Use it when a "
                    "decision hinges on general knowledge you are unsure of: what a named product or code is, its "
                    "typical density / mass per m2 / thickness / section mass, its production route (cast in place, "
                    "precast, prefabricated), what an IFC property name or value means; in particular before you send "
                    "rows to review or write a review item for that reason. It sees nothing but what you send: give the "
                    "question and every relevant fact (names, property values, quantities with units, linked readings, "
                    "notes, the record or category you consider). The answer is advice with a stated confidence: you "
                    "decide, and when you use it, say so in your reason / basis."),
    "parameters": {"type": "object", "properties": {
        "question": {"type": "string", "description": "the question"},
        "facts": {"type": "string", "description": "everything the consultant needs; it sees nothing else"},
        "search": {"type": "boolean", "description": ("Google Search grounding, for a named product, brand or code "
                                                      "(slower); default false")}},
        "required": ["question", "facts"]}}}


def enabled() -> bool:
    return os.environ.get("HARNESS_CONSULT", "").strip() == "1"


class SlotBusy(Exception):
    """No consult slot free within SLOT_WAIT_S (not retried: the other agents are using Gemini)."""


# Outage guard (2026-10-25, review before the first unattended night): after BREAK_AFTER failed consults in a row in
# this process, the next consults answer UNAVAILABLE at once for BREAK_FOR_S, then one is tried again. Without it a
# Vertex outage costs every agent ~8 min per consult (3 x 120 s timeouts + resend waits) and can run a run past its wall.
BREAK_AFTER, BREAK_FOR_S = 3, 600
_BREAKER = {"fails": 0, "until": 0.0}
_BREAKER_LOCK = threading.Lock()


@contextmanager
def slot():
    """One of SLOTS lock files (flock: threads and processes exclude each other; a dead process releases its slot).
    Raises TimeoutError past SLOT_WAIT_S."""
    folder = Path(os.environ.get("LLM_SLOT_DIR") or tempfile.gettempdir()) / f"trial6_llm_slots_{os.getuid()}" / "gemini_consult"
    folder.mkdir(parents=True, exist_ok=True)
    deadline = time.time() + SLOT_WAIT_S
    while time.time() < deadline:
        for i in random.sample(range(SLOTS), SLOTS):
            fd = os.open(folder / f"{i}.lock", os.O_RDWR | os.O_CREAT, 0o600)
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                os.close(fd)
                continue
            try:
                yield
            finally:
                fcntl.flock(fd, fcntl.LOCK_UN)
                os.close(fd)
            return
        time.sleep(random.uniform(0.2, 0.5))
    raise SlotBusy(f"no consult slot within {SLOT_WAIT_S} s")


_CLIENT: list = []
_CLIENT_LOCK = threading.Lock()


def client():
    with _CLIENT_LOCK:
        if not _CLIENT:
            from ifc_lca.base.gemini_gateway import build_genai_client

            _CLIENT.append(build_genai_client())
        return _CLIENT[0]


def _code(exc: Exception):
    return getattr(exc, "code", None) or getattr(exc, "status_code", None)


def rate_limited(exc: Exception) -> bool:
    return _code(exc) == 429 or "RESOURCE_EXHAUSTED" in str(exc)


def transient(exc: Exception) -> bool:
    return rate_limited(exc) or _code(exc) in (500, 502, 503, 504) or "timeout" in f"{type(exc).__name__} {exc}".lower() \
        or "timed out" in str(exc).lower()


def call(question: str, facts: str, search: bool) -> dict:
    """One consult with resends, behind the outage guard; returns the record fields (answer or error)."""
    return _guarded(lambda: _call(question, facts, search))


def call_structured(contents: str, system: str, schema, search: bool = False, cached: str | None = None) -> dict:
    """One structured call (JSON reply under `schema`, a google.genai Schema; Google Search grounding only when
    `search`) with resends, behind the outage guard; the record fields as `call` (the reply text under `answer`).
    `cached`: the name of an explicit cache that holds `system` (from `cache`); a grounded call sends `system` itself."""
    return _guarded(lambda: _generate(contents, system, search, schema, None if search else cached))


def cache(system: str) -> dict:
    """An explicit context cache holding `system`: {name, tokens, created} or {error}. Never raises."""
    from google.genai import types

    try:
        c = client().caches.create(model=MODEL, config=types.CreateCachedContentConfig(
            system_instruction=system, ttl=f"{CACHE_TTL_S}s", display_name="epd-audit"))
        um = getattr(c, "usage_metadata", None)
        return {"name": c.name, "tokens": int(getattr(um, "total_token_count", 0) or 0), "created": time.time()}
    except Exception as exc:  # noqa: BLE001 - without a cache the calls send the system text
        return {"error": f"{type(exc).__name__}: {exc}"[:300]}


def uncache(c: dict) -> dict:
    """Deletes the cache; returns its record with the minutes it was stored and the storage estimate (USD)."""
    if not c.get("name"):
        return c
    try:
        client().caches.delete(name=c["name"])
    except Exception as exc:  # noqa: BLE001 - it expires after CACHE_TTL_S anyway
        c = {**c, "delete_error": f"{type(exc).__name__}: {exc}"[:300]}
    minutes = (time.time() - c["created"]) / 60
    return {**c, "minutes": round(minutes, 1),
            "storage_usd": round(c["tokens"] / 1e6 * PRICE_CACHE_HOUR * minutes / 60, 4)}


def guard_left_s() -> float:
    """Seconds until the outage guard lets calls through again (0 when it is open)."""
    with _BREAKER_LOCK:
        return max(0.0, _BREAKER["until"] - time.time())


def _guarded(send) -> dict:
    with _BREAKER_LOCK:
        if time.time() < _BREAKER["until"]:
            return {"error": "outage guard: recent consults failed, not sent", "attempts": 0, "latency_s": 0.0}
    out = send()
    with _BREAKER_LOCK:
        failed = "error" in out and not out["error"].startswith("SlotBusy") and not out.get("rate_limited")
        _BREAKER["fails"] = _BREAKER["fails"] + 1 if failed else 0
        if _BREAKER["fails"] >= BREAK_AFTER:
            _BREAKER.update(fails=0, until=time.time() + BREAK_FOR_S)
    return out


def _call(question: str, facts: str, search: bool) -> dict:
    return _generate(f"Question:\n{question}\n\nFacts:\n{facts}", SYSTEM, search)


def _generate(contents: str, system: str, search: bool, schema=None, cached: str | None = None) -> dict:
    from google.genai import types

    extra = {} if schema is None else {"response_mime_type": "application/json", "response_schema": schema,
                                       "max_output_tokens": 32768}  # the standing generation budget
    extra |= {"cached_content": cached} if cached else {"system_instruction": system}
    cfg = types.GenerateContentConfig(
        http_options=types.HttpOptions(timeout=TIMEOUT_S * 1000),
        tools=[types.Tool(google_search=types.GoogleSearch())] if search else None, **extra)
    t0, attempts, other, rate = time.time(), 0, list(RETRY_DELAYS_S), list(RATE_LIMIT_DELAYS_S)
    while True:
        attempts += 1
        try:
            with slot():
                r = client().models.generate_content(model=MODEL, contents=contents, config=cfg)
            text = (r.text or "").strip()
            if not text:
                raise ValueError("empty answer")
        except Exception as exc:  # noqa: BLE001 - a consult failure never ends a run
            err = f"{type(exc).__name__}: {exc}"[:500]
            left = rate if rate_limited(exc) else other
            if not transient(exc) or not left:
                return {"error": err, "attempts": attempts, "latency_s": round(time.time() - t0, 1),
                        **({"rate_limited": True} if rate_limited(exc) else {})}
            time.sleep(left.pop(0) * (random.uniform(1.0, 1.2) if left is rate else 1.0))  # jitter: the slots spread
            continue
        um = r.usage_metadata
        n = lambda k: int(getattr(um, k, None) or 0) if um else 0  # noqa: E731
        out = {"answer": text, "attempts": attempts, "latency_s": round(time.time() - t0, 1),
               "prompt_tokens": n("prompt_token_count") + n("tool_use_prompt_token_count"),
               "cached_tokens": n("cached_content_token_count"),  # part of prompt_tokens
               "output_tokens": n("candidates_token_count") + n("thoughts_token_count")}
        gm = getattr(r.candidates[0], "grounding_metadata", None) if r.candidates else None
        if gm:
            out["grounding_queries"] = list(gm.web_search_queries or [])
            out["source_domains"] = sorted({(getattr(c.web, "title", None) or urlparse(getattr(c.web, "uri", "") or "").netloc)
                                            for c in (gm.grounding_chunks or []) if getattr(c, "web", None)})
        out["est_usd"] = round(((out["prompt_tokens"] - out["cached_tokens"]) * PRICE_IN + out["cached_tokens"]
                                * PRICE_CACHED + out["output_tokens"] * PRICE_OUT) / 1e6
                               + (PRICE_GROUNDED if search else 0), 5)
        return out


def ask(agent, args) -> str:
    """The tool for the agent loops: never raises (a consult failure never ends a run)."""
    try:
        if not isinstance(args, dict):
            return "[consult] not sent: the arguments must be an object with `question` and `facts`."
        return _ask(agent, args)
    except Exception as exc:  # noqa: BLE001
        agent.notes.append(f"consult failed in the harness at turn {len(agent.calls)}: {type(exc).__name__}: {exc}"[:300])
        return UNAVAILABLE


def _ask(agent, args: dict) -> str:
    """Checks, the call, the record (agent.dir/consults.jsonl, agent.consults) and the text for the agent."""
    question = str(args.get("question") or "").strip()
    facts = args.get("facts")
    facts = facts if isinstance(facts, str) else json.dumps(facts, ensure_ascii=False, default=str) if facts else ""
    if not question:
        return "[consult] not sent: `question` is empty."
    if len(agent.consults) >= MAX_PER_RUN:
        if not agent.consult_limited:
            agent.consult_limited = True
            agent.notes.append(f"consult limit ({MAX_PER_RUN}) reached at turn {len(agent.calls)}")
        return LIMIT
    if len(facts) > FACTS_CAP:
        facts = facts[:FACTS_CAP] + f"\n[facts cut: {len(facts):,} characters sent, the first {FACTS_CAP:,} kept]"
    search = args.get("search") in (True, "true", "True", 1)
    rec = {"ts": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), "turn": len(agent.calls),
           "question": question, "facts": facts, "search": search, **call(question, facts, search)}
    agent.consults.append(rec)
    with (agent.dir / "consults.jsonl").open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    if "error" in rec:
        return UNAVAILABLE
    src = f"; sources: {', '.join(rec['source_domains'][:8])}" if rec.get("source_domains") else ""
    return f"[consult: {MODEL}{', searched' if search else ''}, {rec['latency_s']} s{src}]\n{rec['answer']}"


def summary(consults: list[dict]) -> dict:
    return {"count": len(consults), "errors": sum("error" in c for c in consults),
            "prompt_tokens": sum(c.get("prompt_tokens", 0) for c in consults),
            "cached_tokens": sum(c.get("cached_tokens", 0) for c in consults),
            "output_tokens": sum(c.get("output_tokens", 0) for c in consults),
            "est_usd": round(sum(c.get("est_usd", 0) for c in consults), 4)}
