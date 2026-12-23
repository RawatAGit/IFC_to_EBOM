"""Local Unsloth pool. Scout code re-exports this module.

1. Does it name no material, class, vendor or project? Servers come from env.
2. Does it follow from our contract? One pool, thinking off unless asked.
3. Would it fire on an unseen model? Any UNSLOTH_SERVER row is a server.
4. Does it reject and hand back? A missing pool raises; it picks no meaning.
"""

from __future__ import annotations

import asyncio
import copy
import os
import random
import threading
from dataclasses import dataclass, replace
from typing import Any

from pydantic_ai.models.openai import OpenAIChatModel, OpenAIModelProfile
from pydantic_ai.models.wrapper import WrapperModel
from pydantic_ai.settings import ModelSettings

from ifc_lca.base.llm_transport import (
    DEFAULT_MAX_TOKENS,
    DEFAULT_REASONING_EFFORT,
    DEFAULT_THINKING_BUDGET_TOKENS,
    apply_thinking_headroom,
    build_timeout_provider,
    dashscope_copies_thinking_budget,
    register_endpoint_concurrency,
)

_MAX_SERVER_INDEX = 9
_DEFAULT_MODEL = "unsloth/Qwen3.8-27B-GGUF"
_DASHSCOPE_MODEL_IDS = frozenset({"qwen3.7-flash", "qwen3.8-flash"})
_SCOUT_PROVIDER_ENV = "TRIAL6_SCOUT_PROVIDER"

_POOL_LOCK = threading.Lock()
_POOL: list["LocalServer"] | None = None
_NEXT_INDEX = 0


@dataclass(frozen=True)
class LocalServer:
    name: str
    base_url: str
    api_key: str
    model: str
    max_concurrency: int
    context_length: int = 0

    @property
    def endpoint_key(self) -> str:
        return self.base_url.rstrip("/")


class ReasoningStrippedModel(OpenAIChatModel):
    """Drop thinking parts from re-sent assistant history.

    Local thinking endpoints emit large reasoning traces; pydantic-ai
    would otherwise re-send them on every subsequent tool turn.
    """

    def _map_model_response(self, message: Any) -> Any:
        if any(getattr(part, "part_kind", None) == "thinking" for part in message.parts):
            message = replace(
                message,
                parts=[
                    part for part in message.parts if getattr(part, "part_kind", None) != "thinking"
                ],
            )
        return super()._map_model_response(message)


def reset_pool() -> None:
    global _POOL, _NEXT_INDEX
    with _POOL_LOCK:
        _POOL = None
        _NEXT_INDEX = 0
    _CONTEXT_PROBE_CACHE.clear()


def _norm(url: str) -> str:
    return url.strip().rstrip("/")


def _parse_rows() -> list[LocalServer]:
    from dotenv import load_dotenv

    load_dotenv()
    servers: list[LocalServer] = []
    seen: set[str] = set()

    def _add(
        name: str,
        base_url: str,
        api_key: str,
        model: str,
        cap: int,
        context_length: int = 0,
    ) -> None:
        key = _norm(base_url)
        if not key or not api_key or key in seen:
            return
        seen.add(key)
        servers.append(
            LocalServer(
                name=name or f"server{len(servers) + 1}",
                base_url=key,
                api_key=api_key.strip(),
                model=(model.strip() or _DEFAULT_MODEL),
                max_concurrency=max(1, cap),
                context_length=max(0, context_length),
            )
        )

    for index in range(1, _MAX_SERVER_INDEX + 1):
        prefix = f"UNSLOTH_SERVER_{index}_"
        base_url = os.environ.get(prefix + "BASE_URL", "").strip()
        if not base_url:
            continue
        _add(
            os.environ.get(prefix + "NAME", "").strip(),
            base_url,
            os.environ.get(prefix + "API_KEY", ""),
            os.environ.get(prefix + "MODEL", _DEFAULT_MODEL),
            int(os.environ.get(prefix + "MAX_CONCURRENCY", "0") or 0),
            int(os.environ.get(prefix + "CONTEXT_LENGTH", "0") or 0),
        )

    legacy_base = os.environ.get("UNSLOTH_BASE_URL", "").strip()
    if legacy_base:
        _add(
            "default",
            legacy_base,
            os.environ.get("UNSLOTH_API_KEY", ""),
            os.environ.get("UNSLOTH_MODEL", _DEFAULT_MODEL),
            int(os.environ.get("UNSLOTH_MAX_CONCURRENCY", "0") or 0),
            int(os.environ.get("UNSLOTH_CONTEXT_LENGTH", "0") or 0),
        )
    return servers


def load_servers(refresh: bool = False) -> list[LocalServer]:
    global _POOL
    with _POOL_LOCK:
        if _POOL is None or refresh:
            _POOL = _parse_rows()
        return list(_POOL)


_CONTEXT_PROBE_CACHE: dict[str, int] = {}


def _probe_loaded_context_length(server: LocalServer) -> int:
    """Read the loaded model's context_length from the OpenAI-compatible /models.

    Fail-closed to 0 on any transport/parse error so serial agents still
    have a deterministic fallback (first configured server).
    """
    cached = _CONTEXT_PROBE_CACHE.get(server.endpoint_key)
    if cached is not None:
        return cached
    context = 0
    try:
        import json
        import urllib.request

        url = server.endpoint_key.rstrip("/") + "/models"
        request = urllib.request.Request(
            url,
            headers={"Authorization": f"Bearer {server.api_key}"},
        )
        with urllib.request.urlopen(request, timeout=8) as response:
            payload = json.loads(response.read().decode())
        for item in payload.get("data") or []:
            if not isinstance(item, dict):
                continue
            if not item.get("loaded"):
                continue
            raw = item.get("context_length") or item.get("max_context_length") or 0
            context = int(raw or 0)
            break
    except Exception:
        context = 0
    _CONTEXT_PROBE_CACHE[server.endpoint_key] = context
    return context


def server_context_length(server: LocalServer) -> int:
    if server.context_length > 0:
        return server.context_length
    return _probe_loaded_context_length(server)


def long_context_server() -> LocalServer:
    """Pick the pool member with the largest loaded context window.

    Parallel scouts still round-robin. Serial heavy agents
    (planner, synthesizer, judge, finalizer) use this so a 85k-context
    box is not handed a 100k+ synthesizer payload.
    """
    servers = load_servers()
    if not servers:
        raise RuntimeError(
            "No local Unsloth server configured. Set UNSLOTH_SERVER_<n>_BASE_URL "
            "and UNSLOTH_SERVER_<n>_API_KEY (or the legacy UNSLOTH_BASE_URL / "
            "UNSLOTH_API_KEY aliases) in the environment."
        )
    if len(servers) == 1:
        return servers[0]
    return max(servers, key=server_context_length)


def next_server() -> LocalServer:
    global _NEXT_INDEX, _POOL
    with _POOL_LOCK:
        pool = _POOL if _POOL is not None else _parse_rows()
        if _POOL is None:
            _POOL = pool
        if not pool:
            raise RuntimeError(
                "No local Unsloth server configured. Set UNSLOTH_SERVER_<n>_BASE_URL "
                "and UNSLOTH_SERVER_<n>_API_KEY (or the legacy UNSLOTH_BASE_URL / "
                "UNSLOTH_API_KEY aliases) in the environment."
            )
        server = pool[_NEXT_INDEX % len(pool)]
        _NEXT_INDEX += 1
        return server


def describe_servers() -> list[dict[str, Any]]:
    return [
        {
            "name": server.name,
            "base_url": server.base_url,
            "model": server.model,
            "max_concurrency": server.max_concurrency,
        }
        for server in load_servers()
    ]


def register_endpoint_caps(per_endpoint: int | None = None) -> dict[str, int]:
    """Register transport semaphores. First registration in-process wins.

    Call this from the live runner before any model is built. ``per_endpoint``
    overrides each server's env cap when provided (CLI
    ``--max-workers-per-endpoint``).
    """
    caps: dict[str, int] = {}
    for server in load_servers():
        cap = int(per_endpoint) if per_endpoint is not None else server.max_concurrency
        if cap <= 0:
            continue
        register_endpoint_concurrency(server.endpoint_key, cap)
        caps[server.endpoint_key] = cap
    return caps


def _unsloth_profile() -> OpenAIModelProfile:
    # A thinking profile drops temperature in pydantic-ai 1.106. Thinking
    # is off unless TRIAL6_ENABLE_THINKING is set, so the profile remains plain.
    return OpenAIModelProfile(openai_supports_tool_choice_required=False)


def resolve_scout_provider(model_name: str | None = None) -> str:
    """Choose DashScope or Unsloth without a custom wrapper.

    Explicit ``TRIAL6_SCOUT_PROVIDER`` wins. DashScope is strictly
    opt-in and requires ALLOW_DASHSCOPE=1 even if flash model IDs are passed.
    Default is always local Unsloth servers.
    """
    explicit = (os.environ.get(_SCOUT_PROVIDER_ENV) or "").strip().lower()
    if explicit in {"dashscope", "alibaba"}:
        return "dashscope"
    if explicit in {"unsloth", "local"}:
        return "unsloth"
    allow_dashscope = os.environ.get("ALLOW_DASHSCOPE", "").strip().lower() in {"1", "true", "yes"}
    if allow_dashscope:
        name = (model_name or "").strip().lower()
        if (
            name in _DASHSCOPE_MODEL_IDS
            or name.startswith("qwen3.7-flash")
            or name.startswith("qwen3.8-flash")
        ):
            return "dashscope"
    return "unsloth"


def _build_dashscope_info(model_name: str | None) -> tuple[OpenAIChatModel, dict[str, Any]]:
    from ifc_lca.base.dashscope import build_dashscope_model, dashscope_endpoint

    name = (model_name or os.environ.get("TRIAL6_DASHSCOPE_MODEL") or "").strip()
    model = build_dashscope_model(name or None)
    base_url, _key_env = dashscope_endpoint()
    return model, {
        "api": "dashscope",
        "base_url": base_url,
        "server": "dashscope",
        "model": name,
        "is_thinking_model": True,
        "prefer_long_context": True,
        "pool": [],
    }


def build_local_model(
    model_name: str | None = None,
    *,
    server: LocalServer | None = None,
    strip_reasoning: bool = True,
    prefer_long_context: bool = False,
) -> tuple[OpenAIChatModel, dict[str, Any]]:
    if server is None and resolve_scout_provider(model_name) == "dashscope":
        return _build_dashscope_info(model_name)
    if server is None:
        server = long_context_server() if prefer_long_context else next_server()
    name = (model_name or server.model).strip() or _DEFAULT_MODEL
    model: OpenAIChatModel = OpenAIChatModel(
        name,
        provider=build_timeout_provider(server.base_url, server.api_key),
        profile=_unsloth_profile(),
    )
    if strip_reasoning:
        try:
            stripped = copy.copy(model)
            stripped.__class__ = ReasoningStrippedModel
            model = stripped
        except Exception:  # pragma: no cover - best-effort budget guard
            pass
    info = {
        "api": "unsloth",
        "base_url": server.base_url,
        "server": server.name,
        "model": name,
        "is_thinking_model": True,
        "prefer_long_context": prefer_long_context,
        "context_length": server_context_length(server),
        "pool": describe_servers(),
    }
    return model, info


def model_settings_for(
    provider_info: dict[str, Any],
    *,
    max_tokens: int = DEFAULT_MAX_TOKENS,
) -> ModelSettings:
    thinking_enabled = os.environ.get("TRIAL6_ENABLE_THINKING", "0").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )
    if not thinking_enabled:
        return ModelSettings(
            temperature=0,
            max_tokens=max_tokens,
            extra_body={"enable_thinking": False, "enable_tools": False},
        )
    extra = {
        "enable_thinking": True,
        "reasoning_effort": os.environ.get("UNSLOTH_REASONING_EFFORT", DEFAULT_REASONING_EFFORT),
    }
    if provider_info.get("api") == "dashscope":
        # qwen3.7-flash derives thinking_budget from max_completion_tokens
        # server-side and 400s unless it is strictly smaller (legacy path).
        if dashscope_copies_thinking_budget(str(provider_info.get("model") or "")):
            extra["thinking_budget"] = DEFAULT_THINKING_BUDGET_TOKENS
        completion, extra = apply_thinking_headroom(max_tokens, extra)
        return ModelSettings(
            temperature=0,
            max_tokens=completion,
            extra_body=extra,
        )
    if provider_info.get("is_thinking_model"):
        return ModelSettings(max_tokens=max_tokens, extra_body=extra)
    return ModelSettings(temperature=0, max_tokens=max_tokens)


def run_local_structured(
    *,
    system_prompt: str,
    payload: dict[str, Any],
    output_type: Any,
    model_name: str | None = None,
) -> Any:
    """Run one structured-output call against the local Unsloth server pool."""
    import json
    from pydantic_ai import Agent

    model_obj, info = build_local_model(model_name, strip_reasoning=True)
    agent = Agent(
        model_obj,
        output_type=output_type,
        instructions=system_prompt,
        retries=2,
    )
    result = agent.run_sync(
        json.dumps(payload, ensure_ascii=False),
        model_settings=model_settings_for(info),
    )
    return result.output


# Measured 2026-10-08: long agents share server 1 (≤4 in flight);
# short calls use the smaller pool (≤2). A conversation remains on the
# server its model was built on.
ROLE_CAPS = {"long": 4, "short": 2}


def server_for_role(role: str) -> LocalServer:
    """Largest context pool for long work, smallest for short work.

    Ties break as the v4 package always did: the LAST of equal-context
    servers for long work, the first for short work.
    """
    if role not in ROLE_CAPS:
        raise ValueError(f"role must be one of {sorted(ROLE_CAPS)}")
    servers = load_servers()
    if not servers:
        raise RuntimeError("No local Unsloth server configured")
    ordered = sorted(servers, key=server_context_length)
    return ordered[-1] if role == "long" else ordered[0]


# A full shared context pool, 429/503 or a dropped connection is load, not a
# bad request (measured 2026-10-08): wait while holding the slot, then resend.
POOL_RETRY_DELAYS_S = (15, 30, 60, 120, 240)  # ~8 min of waiting, then the error stands
_SLOTS: dict[str, threading.BoundedSemaphore] = {}
_SLOTS_LOCK = threading.Lock()


def transient_local_error(exc: Exception) -> bool:
    """Load, not a bad request: full shared context pool, busy, or unreachable."""
    status = getattr(exc, "status_code", None)
    text = (str(getattr(exc, "body", "") or "") + " " + str(exc)).lower()
    # 502/504: a gateway in front of the provider could not reach it (2026-10-21: DeepSeek 502 Bad Gateway)
    if status in (429, 502, 503, 504, 529) or (status == 500 and "context space" in text):  # 529: Anthropic overloaded
        return True
    return {type(exc).__name__, type(exc.__cause__).__name__} & {"APIConnectionError", "APITimeoutError"} != set()


class PoolRetryModel(WrapperModel):
    """Hold a worker slot per request; on a transient local error keep holding
    it while waiting (so fewer requests run), then send the same request again."""

    def __init__(self, wrapped, slots: threading.BoundedSemaphore):
        super().__init__(wrapped)
        self.slots = slots

    async def request(self, messages, model_settings, model_request_parameters):
        for delay in (*POOL_RETRY_DELAYS_S, None):
            while not self.slots.acquire(blocking=False):
                await asyncio.sleep(0.05)
            try:
                try:
                    return await super().request(messages, model_settings, model_request_parameters)
                except Exception as exc:
                    if delay is None or not transient_local_error(exc):
                        raise
                    print(f"[local] {type(exc).__name__}; slowing down {delay}s", flush=True)
                    await asyncio.sleep(delay * random.uniform(1.0, 1.25))
            finally:
                self.slots.release()


def build_pool_retry_model(role: str) -> PoolRetryModel:
    """Plain profile (thinking off keeps temperature), one slot cap per server."""
    server = server_for_role(role)
    with _SLOTS_LOCK:
        slots = _SLOTS.setdefault(server.endpoint_key, threading.BoundedSemaphore(ROLE_CAPS[role]))
    model = OpenAIChatModel(
        server.model,
        provider=build_timeout_provider(server.base_url, server.api_key),
        profile=_unsloth_profile(),
    )
    return PoolRetryModel(model, slots)
