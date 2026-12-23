"""Loop-affine LLM transport — standby wiring for future Trial 6 agents.

Copied from the production instrumented OpenAI client. This module does
not call any model on import. Future agents must build through
:func:`build_timeout_provider` so:

- each worker thread owns its own AsyncOpenAI / httpx pool
  (``_LoopLocalOpenAIPool``), eliminating the Python 3.14 /
  pydantic-ai ``Event loop is closed`` socket rot;
- DashScope requests carry explicit ``cache_control: {"type": "ephemeral"}``
  markers (implicit prefix cache never engages when a ``tools`` array is
  present);
- local Unsloth endpoints with a registered concurrency cap get
  ``extra_body.cache_prompt = true`` and a BoundedSemaphore at the
  measured saturation point.

Endpoint addresses and API keys are never hardcoded: they come from the
caller / ``.env``. Caps are registered via
:func:`register_endpoint_concurrency`.
"""

from __future__ import annotations

import asyncio
import contextvars
import copy
import json
import os
import random
import threading
import time
import weakref
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import httpx
from openai import AsyncOpenAI, RateLimitError
from pydantic_ai.providers.openai import OpenAIProvider

DEFAULT_TIMEOUT_SECONDS = 600.0
DEFAULT_CONNECT_SECONDS = 10.0

# Standing generation budget. llama-server counts reasoning
# tokens toward the output budget; smaller values truncate structured
# JSON mid-string → HTTP 500 "missing closing quote" on heavy payloads.
# LLM_MAX_OUTPUT_TOKENS raises the ceiling for heavy-payload agents
# (e.g. a 24-scout synthesizer whose thinking alone can exceed 32k).
DEFAULT_MAX_TOKENS = 32768
DEFAULT_REASONING_EFFORT = "medium"
# Legacy qwen3.7-flash path only: that model copies thinking_budget from
# max_completion_tokens and 400s unless the budget is strictly smaller.
# qwen3.8-flash uses reasoning_effort instead and rejects both together.
DEFAULT_THINKING_BUDGET_TOKENS = 32768
DASHSCOPE_COMPLETION_FLOOR = 65536


def env_output_budget() -> int:
    """Live-read the output budget with the 32k floor enforced.

    Unlike the import-time ``DEFAULT_MAX_TOKENS`` constant, this resolves
    per call so env changes apply to providers constructed later. Values
    below 32768 (or unparseable) clamp to the floor — budgets are never
    lowered to save cost.
    """
    raw = (os.environ.get("LLM_MAX_OUTPUT_TOKENS") or "").strip()
    try:
        value = int(raw) if raw else DEFAULT_MAX_TOKENS
    except ValueError:
        value = DEFAULT_MAX_TOKENS
    return max(value, 32768)


def dashscope_copies_thinking_budget(model_name: str | None) -> bool:
    """True for the qwen3.7-flash family: the server derives
    ``thinking_budget`` from ``max_completion_tokens`` and rejects the
    request (HTTP 400) unless the budget is strictly smaller. Those models
    must take the legacy explicit-budget headroom path; qwen3.8-flash and
    later accept ``reasoning_effort`` without a budget.
    """
    return (model_name or "").strip().lower().startswith("qwen3.7")


def apply_thinking_headroom(
    max_tokens: int,
    extra_body: dict[str, Any] | None = None,
) -> tuple[int, dict[str, Any]]:
    """DashScope thinking extras for future runs.

    Standing default (qwen3.8-flash and later): ``enable_thinking`` plus
    ``reasoning_effort=medium``, and **no** ``thinking_budget``. DashScope
    rejects those two fields together on the 3.8 series.

    Explicit ``thinking_budget`` is the legacy 3.7-flash headroom path:
    keep the numeric cap strictly below ``max_completion_tokens`` and
    drop ``reasoning_effort``.
    """
    extra = dict(extra_body or {})
    if not extra.get("enable_thinking", True):
        extra["enable_thinking"] = False
        extra.pop("thinking_budget", None)
        extra.pop("reasoning_effort", None)
        return max(int(max_tokens), DEFAULT_MAX_TOKENS), extra
    extra.setdefault("enable_thinking", True)
    if "thinking_budget" in extra and extra["thinking_budget"] is not None:
        thinking = int(extra["thinking_budget"] or DEFAULT_THINKING_BUDGET_TOKENS)
        completion = max(int(max_tokens), thinking + 1, DASHSCOPE_COMPLETION_FLOOR)
        extra["thinking_budget"] = min(thinking, completion - 1)
        extra.pop("reasoning_effort", None)
        return completion, extra
    extra.pop("thinking_budget", None)
    extra.setdefault(
        "reasoning_effort",
        os.environ.get("UNSLOTH_REASONING_EFFORT", DEFAULT_REASONING_EFFORT),
    )
    return max(int(max_tokens), DEFAULT_MAX_TOKENS), extra


# Tight keepalive budget for loop-affine HTTP pools (see
# _LoopLocalOpenAIPool): pooled sockets expire after 15 s idle so an
# abandoned pool's connections cannot linger past the loop that opened
# them, and concurrent workers on one endpoint are bounded explicitly
# instead of by httpx's 100-connection default.
_HTTP_LIMITS = httpx.Limits(
    max_keepalive_connections=10,
    max_connections=20,
    keepalive_expiry=15.0,
)

_EXPLICIT_CACHE_ENV = "LLM_EXPLICIT_CACHE"
_LOCAL_CACHE_PROMPT_ENV = "LLM_LOCAL_CACHE_PROMPT"

# ---------------------------------------------------------------------------
# Request pacing + rate-limit backoff — flow control only, opt-in by env.
# Every request initiated through the instrumented client takes one slot
# from a process-wide stagger (LLM_REQUEST_PACING_S, default 0 = off) so a
# fleet of worker threads can never burst past the provider's
# requests-per-second threshold; HTTP 429s retry with exponential backoff
# + jitter (LLM_429_RETRIES, default 0 = raise immediately, preserving the
# one-request-one-attributable-error contract).
# ---------------------------------------------------------------------------

_PACE_LOCK = threading.Lock()
_NEXT_SLOT_MONOTONIC = 0.0

# Per-endpoint concurrency caps — iterative dispatch for local servers.
# A process-wide BoundedSemaphore keyed by base URL; every instrumented
# client built for the same endpoint shares it. Endpoints without a
# registered cap take the fast path (DashScope behavior unchanged).
_ENDPOINT_LOCK = threading.Lock()
_ENDPOINT_SEMAPHORES: dict[str, "threading.BoundedSemaphore"] = {}
_ENDPOINT_CAPS: dict[str, int] = {}

_ENDPOINT_POLL_S = 0.05


def default_generation_settings(*, thinking: bool = False) -> dict[str, Any]:
    """Standby ``max_tokens=32768`` + medium reasoning for future agents.

    Thinking endpoints (local Unsloth / llama-server) get
    ``extra_body.enable_thinking`` and ``reasoning_effort``. Override the
    effort with ``UNSLOTH_REASONING_EFFORT``. Cloud non-thinking
    endpoints should pass ``thinking=False`` (temperature 0).
    """
    if thinking:
        return {
            "max_tokens": DEFAULT_MAX_TOKENS,
            "extra_body": {
                "enable_thinking": True,
                "reasoning_effort": os.environ.get(
                    "UNSLOTH_REASONING_EFFORT", DEFAULT_REASONING_EFFORT
                ),
            },
        }
    return {
        "temperature": 0,
        "max_tokens": DEFAULT_MAX_TOKENS,
        "extra_body": {"enable_thinking": False},
    }


def register_endpoint_concurrency(base_url: str, cap: int) -> None:
    """Cap concurrent in-flight requests to one endpoint (local servers).

    LM Studio boxes have a measured saturation point (3 workers on the
    Q8_0 box, 2 on the IQ3_S box); past it, extra concurrency only adds
    per-call latency. First registration wins — caps are process-wide and
    a live semaphore cannot be safely resized, so conflicting later
    registrations keep the original bound.
    """
    if cap <= 0:
        return
    key = base_url.rstrip("/")
    with _ENDPOINT_LOCK:
        if key in _ENDPOINT_SEMAPHORES:
            return
        _ENDPOINT_SEMAPHORES[key] = threading.BoundedSemaphore(cap)
        _ENDPOINT_CAPS[key] = cap


def endpoint_caps() -> dict[str, int]:
    """Snapshot of registered per-endpoint caps (telemetry)."""
    with _ENDPOINT_LOCK:
        return dict(_ENDPOINT_CAPS)


async def _acquire_semaphore(sem: threading.BoundedSemaphore) -> None:
    """Async-safe slot acquisition — poll, never block the event loop."""
    while not sem.acquire(blocking=False):
        await asyncio.sleep(_ENDPOINT_POLL_S)


def _pace_request() -> None:
    interval = float(os.environ.get("LLM_REQUEST_PACING_S", "0") or 0)
    if interval <= 0:
        return
    global _NEXT_SLOT_MONOTONIC
    with _PACE_LOCK:
        now = time.monotonic()
        slot = max(now, _NEXT_SLOT_MONOTONIC)
        _NEXT_SLOT_MONOTONIC = slot + interval
    wait = slot - time.monotonic()
    if wait > 0:
        time.sleep(wait)


def _is_rate_limited(exc: Exception) -> bool:
    if isinstance(exc, RateLimitError):
        return True
    text = str(exc).lower()
    return any(marker in text for marker in ("429", "rate limit", "requests per second", "throttl"))


async def _create_with_backoff(inner, kwargs: dict[str, Any]) -> tuple[Any, int]:
    """Create with opt-in 429 retry; returns (response, retries_used)."""
    max_retries = int(os.environ.get("LLM_429_RETRIES", "0") or 0)
    attempt = 0
    while True:
        try:
            return await inner.create(**kwargs), attempt
        except Exception as exc:
            if attempt >= max_retries or not _is_rate_limited(exc):
                raise
            delay = min(2.0**attempt, 30.0) + random.uniform(0.0, 1.0)
            await asyncio.sleep(delay)
            attempt += 1


# ---------------------------------------------------------------------------
# Usage capture — every LLM request is metered (prompt / cached / creation /
# completion / reasoning / latency), so any run can report exact token and
# cache numbers instead of after-the-fact estimates. Records survive in
# memory for the process lifetime (bounded); runners diff the log around a
# decision to attribute requests to it.
# ---------------------------------------------------------------------------

_USAGE_LOG: list[dict[str, Any]] = []
_CURRENT_SCOPE: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "llm_usage_scope", default=None
)
_USAGE_LOG_LIMIT = int(os.environ.get("LLM_USAGE_LOG_LIMIT", "50000"))


@contextmanager
def usage_scope(scope: str):
    """Tag LLM requests made inside this block with a scope label."""
    token = _CURRENT_SCOPE.set(scope)
    try:
        yield
    finally:
        _CURRENT_SCOPE.reset(token)


def current_usage_scope() -> str | None:
    """The scope label active in THIS thread right now (None = unscoped).

    Needed because contextvars do NOT cross thread boundaries: any helper
    that executes LLM calls on a worker thread (e.g. the daemon-thread
    timeout guards in partition_agent) must capture the caller's scope
    and re-apply it via run_with_scope inside the worker."""
    return _CURRENT_SCOPE.get()


def run_with_scope(scope: str | None, fn):
    """Run ``fn()`` under ``scope`` (no-op when scope is None). Used to
    propagate a captured scope label onto a worker thread."""
    if scope is None:
        return fn()
    with usage_scope(scope):
        return fn()


def get_usage_log() -> list[dict[str, Any]]:
    return list(_USAGE_LOG)


def reset_usage_log() -> None:
    _USAGE_LOG.clear()


def summarize_usage(records: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    """Aggregate raw usage records into reportable numbers.

    Effective input weight uses DashScope cache billing: cached tokens at
    10%, explicit cache-creation tokens at 125%, everything else at 100%.
    """
    rows = [
        r
        for r in (records if records is not None else _USAGE_LOG)
        if r.get("prompt_tokens") is not None
    ]
    prompt = sum(r["prompt_tokens"] for r in rows)
    cached = sum(r.get("cached_tokens") or 0 for r in rows)
    creation = sum(r.get("cache_creation_tokens") or 0 for r in rows)
    completion = sum(r.get("completion_tokens") or 0 for r in rows)
    reasoning = sum(r.get("reasoning_tokens") or 0 for r in rows)
    errors = sum(1 for r in rows if r.get("error"))
    effective = (prompt - cached - creation) + 0.10 * cached + 1.25 * creation
    return {
        "requests": len(rows),
        "errors": errors,
        "input_tokens": prompt,
        "cached_tokens": cached,
        "cache_creation_tokens": creation,
        "cache_hit_pct": round(100.0 * cached / prompt, 1) if prompt else 0.0,
        "output_tokens": completion,
        "reasoning_tokens": reasoning,
        "effective_input_weight": int(round(effective)),
    }


def llm_http_timeout() -> httpx.Timeout:
    """Wall-clock deadline for any single LLM HTTP request phase."""
    seconds = float(os.environ.get("LLM_HTTP_TIMEOUT_SECONDS", str(DEFAULT_TIMEOUT_SECONDS)))
    connect = float(os.environ.get("LLM_HTTP_CONNECT_SECONDS", str(DEFAULT_CONNECT_SECONDS)))
    return httpx.Timeout(seconds, connect=connect)


def explicit_cache_enabled(base_url: str) -> bool:
    """Should requests to this base_url carry DashScope cache_control markers?

    Measured live (trial5/output/cache_param_matrix.py, 2026-08-17): the
    qwen3.7-flash deployment never engages the *implicit* context cache when
    the request includes a ``tools`` array, so every agentic call ran at 0%
    cache. Explicit ``cache_control: ephemeral`` markers work with tools
    (71.6% of partition input tokens served from cache in the A/B). Default
    on for DashScope URLs; opt out with LLM_EXPLICIT_CACHE=0.
    """
    value = os.environ.get(_EXPLICIT_CACHE_ENV)
    if value is not None:
        return value.strip().lower() not in ("0", "false", "no", "off")
    return "aliyuncs.com" in base_url


def local_cache_prompt_enabled(endpoint: str | None) -> bool:
    """Should requests to this endpoint ask the server for KV prompt reuse?

    Measured live (2026-09-03): the Unsloth-Studio boxes hold the
    processed prompt in memory but only serve it when the request body
    carries ``"cache_prompt": true`` — identical second calls dropped
    1.6 s → 0.35 s (4.4×) with ``prompt_tokens_details.cached_tokens``
    reporting the reused tokens. Scoped to endpoints with a registered
    local concurrency cap (see :func:`register_endpoint_concurrency` —
    exactly the Unsloth pool, registered by ``build_unsloth_model``) so
    cloud endpoints (DashScope, OpenRouter) never receive the flag.
    Opt out with LLM_LOCAL_CACHE_PROMPT=0.
    """
    value = os.environ.get(_LOCAL_CACHE_PROMPT_ENV)
    if value is not None:
        return value.strip().lower() not in ("0", "false", "no", "off")
    # DashScope may also carry a cap (one global limit for a cloud run);
    # it caches through explicit markers instead.
    return bool(endpoint) and endpoint in endpoint_caps() and "aliyuncs.com" not in endpoint


def inject_cache_control(messages: list[Any], max_markers: int = 4) -> list[Any]:
    """Add DashScope explicit-cache markers to a chat message list.

    Marker 1 on the last system message caches instructions + tool
    definitions (shared across every call of a run); marker 2 on the final
    message caches the conversation so far, so each agentic turn hits the
    previous turn's cache. Content-block form is required; string content is
    wrapped. Requests without markers are returned unchanged.
    """
    msgs = copy.deepcopy(messages)
    marks = 0

    sys_idx = [i for i, m in enumerate(msgs) if m.get("role") == "system"]
    if sys_idx and marks < max_markers:
        m = msgs[sys_idx[-1]]
        if isinstance(m.get("content"), str):
            m["content"] = [
                {
                    "type": "text",
                    "text": m["content"],
                    "cache_control": {"type": "ephemeral"},
                }
            ]
            marks += 1
        elif isinstance(m.get("content"), list) and m["content"]:
            block = m["content"][-1]
            if isinstance(block, dict):
                block.setdefault("cache_control", {"type": "ephemeral"})
                marks += 1

    if msgs and marks < max_markers:
        m = msgs[-1]
        if isinstance(m.get("content"), str):
            m["content"] = [
                {
                    "type": "text",
                    "text": m["content"],
                    "cache_control": {"type": "ephemeral"},
                }
            ]
            marks += 1
        elif isinstance(m.get("content"), list) and m["content"]:
            block = m["content"][-1]
            if isinstance(block, dict):
                block.setdefault("cache_control", {"type": "ephemeral"})
                marks += 1
    return msgs


class _InstrumentedCompletions:
    def __init__(self, inner, markers: bool, endpoint: str | None = None):
        self._inner = inner
        self._markers = markers
        self._endpoint = endpoint

    async def create(self, **kwargs):
        messages = kwargs.get("messages")
        record: dict[str, Any] = {
            "ts": time.strftime("%FT%T"),
            "scope": _CURRENT_SCOPE.get(),
            "model": kwargs.get("model"),
            "endpoint": self._endpoint,
            "n_messages": len(messages) if messages else 0,
            "markers_injected": False,
        }
        if self._markers and messages:
            kwargs["messages"] = inject_cache_control(messages)
            record["markers_injected"] = True
        if local_cache_prompt_enabled(self._endpoint):
            extra_body = dict(kwargs.get("extra_body") or {})
            extra_body.setdefault("cache_prompt", True)
            kwargs["extra_body"] = extra_body
            record["local_cache_prompt"] = True
        sem = _ENDPOINT_SEMAPHORES.get(self._endpoint) if self._endpoint else None
        if sem is not None:
            record["endpoint_capped"] = True
        started = time.perf_counter()
        slot_held = False
        try:
            if sem is not None:
                await _acquire_semaphore(sem)
                slot_held = True
            _pace_request()
            resp, retries = await _create_with_backoff(self._inner, kwargs)
            if retries:
                record["retries_429"] = retries
        except Exception as exc:
            record.update(
                {
                    "prompt_tokens": None,
                    "completion_tokens": None,
                    "cached_tokens": None,
                    "cache_creation_tokens": None,
                    "reasoning_tokens": None,
                    "error": f"{type(exc).__name__}: {exc}"[:300],
                }
            )
            _record_usage(record, started)
            raise
        finally:
            if slot_held:
                sem.release()
        u = getattr(resp, "usage", None)
        det = getattr(u, "prompt_tokens_details", None) if u else None
        comp_det = getattr(u, "completion_tokens_details", None) if u else None
        record.update(
            {
                "prompt_tokens": getattr(u, "prompt_tokens", None) if u else None,
                "completion_tokens": getattr(u, "completion_tokens", None) if u else None,
                "cached_tokens": (getattr(det, "cached_tokens", None) if det is not None else None),
                "cache_creation_tokens": (
                    getattr(det, "cache_creation_input_tokens", None) if det is not None else None
                ),
                "reasoning_tokens": (
                    getattr(comp_det, "reasoning_tokens", None) if comp_det is not None else None
                ),
            }
        )
        _record_usage(record, started)
        return resp


_LEDGER_FIELDS = (
    "ts",
    "scope",
    "model",
    "endpoint",
    "latency_ms",
    "prompt_tokens",
    "completion_tokens",
    "cached_tokens",
    "cache_creation_tokens",
    "reasoning_tokens",
    "error",
)


def resolve_ledger_path() -> Path:
    """Every request is recorded. An explicit path wins, then the run
    directory, then a dated file under runs/usage_ledgers.

    1. Does it name no material, class, vendor or project? It names a file.
    2. Does it follow from our contract? The October bill check (05 §4b)
       requires a ledger on every provider.
    3. Would it fire on an unseen model? The path is chosen from env and
       the date, never from IFC data.
    4. Does it reject and hand back? It only appends; it never changes
       the request.
    """
    explicit = (os.environ.get("TRIAL6_USAGE_LEDGER") or "").strip()
    if explicit:
        return Path(explicit)
    run_out = (os.environ.get("TRIAL6_RUN_OUT") or "").strip()
    if run_out:
        return Path(run_out) / "usage_ledger.jsonl"
    root = Path(__file__).resolve().parents[2] / "runs" / "usage_ledgers"
    override = (os.environ.get("TRIAL6_USAGE_LEDGER_DIR") or "").strip()
    if override:
        root = Path(override)
    return root / f"{time.strftime('%Y%m%d')}.jsonl"


def _append_ledger(record: dict[str, Any]) -> None:
    """One JSON line per request, on every provider. O_APPEND writes are
    atomic for a single line, so concurrent processes can share one file."""
    path = resolve_ledger_path()
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps({k: record.get(k) for k in _LEDGER_FIELDS}, default=str)
        with open(path, "a", encoding="utf-8") as handle:
            handle.write(line + "\n")
    except OSError:
        return  # a ledger problem must never fail a request


def _record_usage(record: dict[str, Any], started: float) -> None:
    record["latency_ms"] = int(round(1000 * (time.perf_counter() - started)))
    _append_ledger(record)
    _USAGE_LOG.append(record)
    if len(_USAGE_LOG) > _USAGE_LOG_LIMIT:
        del _USAGE_LOG[: len(_USAGE_LOG) - _USAGE_LOG_LIMIT]


class _InstrumentedChat:
    def __init__(self, inner, markers: bool, endpoint: str | None = None):
        self.completions = _InstrumentedCompletions(inner.completions, markers, endpoint)


class _LoopLocalOpenAIPool:
    """One real AsyncOpenAI per worker THREAD x event loop, for one endpoint.

    Why (live evidence — a local run degraded
    from ~18 to ~3 calls/10 min under an ``Event loop is closed`` storm,
    then reproduced deterministically on this Python 3.14.7 /
    pydantic-ai 1.106 / httpx 0.28 stack): every pydantic-ai
    ``run_sync`` pins one event loop per calling thread
    (``get_event_loop`` → ``new_event_loop`` + ``set_event_loop``), and
    the pipeline calls it from ThreadPoolExecutor workers AND from the
    per-call daemon timeout threads in ``partition_agent``. One
    AsyncOpenAI shared across those loops corrupts its httpx connection
    pool — reproduced as 98/200 calls failing with APIConnectionError /
    ``Event loop is closed`` / ``Invalid file descriptor`` at ~30×
    latency, while per-call-fresh clients stayed 300/300 clean.

    Thread slots (``threading.local``) make every sharing pattern safe:

    * each worker thread lazily builds its own AsyncOpenAI and reuses it
      for every call on that thread — prompt-cache-friendly keep-alive
      without any cross-loop reuse;
    * the slot is re-validated against the RUNNING loop on every access,
      so if the thread's loop is ever replaced the client is rebuilt —
      a pool is never reused after its event loop goes away;
    * when a worker thread dies, its slot dies with it and the client
      (plus sockets) is collected — no leak, which a loop-keyed cache
      cannot guarantee because a live httpx pool holds strong
      references back to its loop.

    Dropped clients are left to GC — an httpx pool cannot be
    ``aclose()``d from a foreign or dead loop, and the 15 s keepalive
    expiry bounds their sockets.
    """

    def __init__(self, base_url: str, api_key: str, headers: dict[str, str] | None = None):
        self.base_url = base_url
        self._api_key = api_key
        self._headers = dict(headers or {})
        self._local = threading.local()
        self._lock = threading.Lock()
        # Observability only: weak refs to BOTH thread and client so this
        # registry can never keep a dead thread's pool alive.
        self._registry: dict[int, tuple[weakref.ref, weakref.ref]] = {}
        self._template: AsyncOpenAI | None = None

    def _build(self) -> AsyncOpenAI:
        return AsyncOpenAI(
            base_url=self.base_url,
            api_key=self._api_key,
            timeout=llm_http_timeout(),
            max_retries=0,
            default_headers=self._headers or None,
            http_client=httpx.AsyncClient(
                limits=_HTTP_LIMITS,
                timeout=llm_http_timeout(),
            ),
        )

    def current(self) -> AsyncOpenAI:
        """The AsyncOpenAI for the calling thread, valid for the RUNNING
        event loop. Must be called from async context (attribute access
        inside a coroutine frame qualifies)."""
        loop = asyncio.get_running_loop()
        slot = getattr(self._local, "slot", None)
        if slot is not None and slot[0] is loop:
            return slot[1]
        client = self._build()
        self._local.slot = (loop, client)
        with self._lock:
            ident = threading.get_ident()
            self._registry[ident] = (
                weakref.ref(threading.current_thread()),
                weakref.ref(client),
            )
            for k in [k for k, (tref, _cref) in self._registry.items() if tref() is None]:
                self._registry.pop(k, None)
        return client

    def template(self) -> AsyncOpenAI:
        """A detached client for attribute delegation only (never serves
        requests — the InstrumentedClient ``chat`` property intercepts
        the request path and resolves per-thread instances instead)."""
        with self._lock:
            if self._template is None:
                self._template = self._build()
            return self._template

    def snapshot(self) -> dict[str, int]:
        """Thread slots whose thread is still alive (observability)."""
        with self._lock:
            return {
                "live_thread_slots": sum(
                    1 for tref, _cref in self._registry.values() if tref() is not None
                )
            }


class InstrumentedClient:
    """AsyncOpenAI stand-in: meters every call, injects cache markers when on.

    Two modes:

    * fixed-inner (``inner`` given): wraps one concrete client — used by
      the model-benchmark harness, which builds a fresh client per call
      under ``asyncio.run`` and needs no loop affinity.
    * loop-affine (``pool`` given): every ``chat.completions.create`` is
      routed to the AsyncOpenAI bound to the running event loop (see
      ``_LoopLocalOpenAIPool``), so a model shared across worker threads
      can never serve one httpx pool from two loops. Production builds
      (``build_timeout_provider``) always use this mode.
    """

    def __init__(
        self,
        inner: Any = None,
        markers: bool = False,
        endpoint: str | None = None,
        *,
        pool: _LoopLocalOpenAIPool | None = None,
    ):
        if inner is None and pool is None:
            raise ValueError("InstrumentedClient needs inner or pool")
        self._inner = inner
        self._markers = markers
        self._endpoint = endpoint
        self._pool = pool

    @property
    def chat(self) -> _InstrumentedChat:
        inner = self._pool.current() if self._pool is not None else self._inner
        return _InstrumentedChat(inner.chat, self._markers, self._endpoint)

    @property
    def base_url(self):
        if self._pool is not None:
            return self._pool.base_url
        return self._inner.base_url

    def __getattr__(self, name):
        # Attribute delegation only (api_key, timeout, ...). The request
        # path is always the `.chat` property above; pool-mode delegation
        # goes through a detached template so it never serves traffic.
        if self._pool is not None:
            return getattr(self._pool.template(), name)
        return getattr(self._inner, name)


def build_timeout_provider(base_url: str, api_key: str, headers: dict[str, str] | None = None) -> OpenAIProvider:
    """Build an OpenAIProvider whose client cannot hang on a dead gateway.

    ``max_retries=0`` keeps retries in the application layer (JSON-retry
    loops, provider_retry in the run config, pydantic-ai Agent retries) so
    one stalled request surfaces as one fast, attributable error.

    The returned client meters every request (see ``summarize_usage``)
    and, for DashScope endpoints, additionally injects explicit
    ``cache_control`` markers (see :func:`explicit_cache_enabled`)
    because implicit prefix caching does not engage for tool-carrying
    requests. Endpoints with a registered concurrency cap (see
    :func:`register_endpoint_concurrency` — local Unsloth servers) have
    their in-flight requests bounded at the measured saturation point
    and every request tagged ``"cache_prompt": true`` so the box serves
    its in-memory KV prompt cache (see
    :func:`local_cache_prompt_enabled`).

    Loop affinity (2026-09-12 worker-pool rot fix): the returned client
    is thread-and-loop affine — the underlying AsyncOpenAI (and its httpx
    pool, with tight keepalive limits) is created per worker thread and
    revalidated against the running event loop, never shared across
    loops and never reused after its loop goes away. This is what makes
    long multi-class runs safe: pydantic-ai ``run_sync`` pins one loop
    per worker thread, and any model built through this factory may be
    called from any thread without corrupting a shared pool.

    ``headers`` go on every request (2026-10-22: OpenCode Go needs a client
    User-Agent and an x-opencode-session id).
    """
    client = InstrumentedClient(
        pool=_LoopLocalOpenAIPool(base_url, api_key, headers),
        markers=explicit_cache_enabled(base_url),
        endpoint=base_url.rstrip("/"),
    )
    return OpenAIProvider(openai_client=client)
