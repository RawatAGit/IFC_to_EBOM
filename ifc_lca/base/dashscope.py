"""DashScope structured-output model built through Trial 6 transport."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml
from pydantic_ai.models.openai import OpenAIChatModel, OpenAIModelProfile
from pydantic_ai.settings import ModelSettings

from ifc_lca.base.llm_transport import (
    DEFAULT_REASONING_EFFORT,
    DEFAULT_THINKING_BUDGET_TOKENS,
    apply_thinking_headroom,
    build_timeout_provider,
    dashscope_copies_thinking_budget,
    env_output_budget,
)


def require_dashscope_permission() -> None:
    """Fail-closed barrier against unprompted DashScope cloud API spending.

    Standing repository rule: local models are the exclusive default.
    DashScope is strictly selective opt-in only. To explicitly permit cloud calls,
    the environment variable ALLOW_DASHSCOPE=1 must be exported.
    """
    if os.environ.get("ALLOW_DASHSCOPE", "").strip().lower() not in {"1", "true", "yes"}:
        raise RuntimeError(
            "DashScope API blocked: cloud API usage is strictly selective opt-in only "
            "(to avoid billing accumulation). The local Unsloth servers configured "
            "in .env (UNSLOTH_SERVER_<n>_BASE_URL / UNSLOTH_SERVER_<n>_API_KEY) are the "
            "repository default. DashScope cannot be used unless ALLOW_DASHSCOPE=1 is "
            "explicitly set."
        )


def dashscope_endpoint() -> tuple[str, str]:
    """Resolve endpoint and API-key variable from the repository config."""
    config_path = Path(__file__).resolve().parents[2] / "config.yaml"
    payload = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    provider = (payload.get("providers") or {}).get("alibaba") or {}
    base_url = str(provider.get("api_base") or "").strip()
    key_env = str(provider.get("api_key_env") or "DASHSCOPE_API_KEY").strip()
    if not base_url:
        raise RuntimeError("DashScope api_base is missing from config.yaml")
    return base_url, key_env


def _resolved_model_name(model_name: str | None) -> str:
    name = (model_name or os.environ.get("TRIAL6_DASHSCOPE_MODEL") or "").strip()
    if not name:
        raise RuntimeError("TRIAL6_DASHSCOPE_MODEL is required when no model name is passed")
    return name


def build_dashscope_model(model_name: str | None = None) -> OpenAIChatModel:
    require_dashscope_permission()
    name = _resolved_model_name(model_name)
    base_url, key_env = dashscope_endpoint()
    api_key = os.environ.get(key_env, "").strip()
    if not api_key:
        raise RuntimeError(f"{key_env} is required for DashScope semantic agents")
    return OpenAIChatModel(
        name,
        provider=build_timeout_provider(base_url, api_key),
        profile=OpenAIModelProfile(openai_supports_tool_choice_required=False),
    )


def dashscope_model_settings(
    *,
    max_tokens: int | None = None,
    model_name: str | None = None,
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
            max_tokens=max_tokens if max_tokens is not None else env_output_budget(),
            extra_body={"enable_thinking": False},
        )
    extra = {
        "enable_thinking": True,
        "reasoning_effort": os.environ.get("UNSLOTH_REASONING_EFFORT", DEFAULT_REASONING_EFFORT),
    }
    # qwen3.7-flash copies thinking_budget from max_completion_tokens
    # server-side and 400s unless the budget is strictly smaller — route
    # it through the legacy explicit-budget headroom path.
    if dashscope_copies_thinking_budget(_resolved_model_name(model_name)):
        extra["thinking_budget"] = DEFAULT_THINKING_BUDGET_TOKENS
    completion, extra = apply_thinking_headroom(
        max_tokens if max_tokens is not None else env_output_budget(),
        extra,
    )
    return ModelSettings(
        temperature=0,
        max_tokens=completion,
        extra_body=extra,
    )


def _transient_failure(exc: BaseException) -> bool:
    """Retry only a transport failure. A schema error is not transient.

    1. Does it name no material, class, vendor or project? It names error types.
    2. Does it follow from our contract? 429, 503, 500 and a dropped connection
       are retried; a validation error is not.
    3. Would it fire on an unseen model? The check is the exception, not the data.
    4. Does it reject and hand back? A non-transient error is re-raised at once.
    """
    if type(exc).__name__ in {
        "RateLimitError",
        "APIConnectionError",
        "APITimeoutError",
        "ConnectError",
        "ConnectTimeout",
        "ReadTimeout",
        "InternalServerError",
    }:
        return True
    status = getattr(exc, "status_code", None)
    if status in {429, 500, 503}:
        return True
    return "ran out of context space" in str(exc).casefold()


def run_dashscope_structured(
    *,
    system_prompt: str,
    payload: dict[str, Any],
    output_type: Any,
    model_name: str | None = None,
) -> Any:
    """Run one structured call. Only a transient transport error is retried."""
    import time

    from pydantic_ai import Agent

    agent = Agent(
        build_dashscope_model(model_name),
        output_type=output_type,
        instructions=system_prompt,
        retries=1,
    )
    last_exc: BaseException | None = None
    for attempt in range(3):
        try:
            result = agent.run_sync(
                __import__("json").dumps(payload, ensure_ascii=False),
                model_settings=dashscope_model_settings(model_name=model_name),
            )
            return result.output
        except Exception as exc:
            last_exc = exc
            if attempt < 2 and _transient_failure(exc):
                time.sleep(1.0 * (2**attempt))
                continue
            raise
    raise last_exc if last_exc is not None else RuntimeError("dashscope call failed")


__all__ = [
    "build_dashscope_model",
    "dashscope_endpoint",
    "dashscope_model_settings",
    "require_dashscope_permission",
    "run_dashscope_structured",
]
