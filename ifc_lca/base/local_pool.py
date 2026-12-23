"""The Qwen match agent's model: DashScope by default or the local Unsloth server pool from ``.env``."""

from __future__ import annotations

import os
from typing import Any

from pydantic_ai.settings import ModelSettings

from ifc_lca.base.local_models import (
    build_local_model,
    load_servers,
    model_settings_for,
    next_server,
    register_endpoint_caps,
)

LOCAL_SLOTS_PER_SERVER = 2


def _is_dashscope_match() -> bool:
    provider = os.environ.get("TRIAL6_MATCH_PROVIDER", "").strip().lower()
    if provider in ("dashscope", "alibaba"):
        return True
    if provider in ("unsloth", "local"):
        return False
    active = os.environ.get("LLM_ACTIVE_PROVIDER", "").strip().lower()
    return active in ("dashscope", "alibaba")


def register_local_caps() -> dict[str, int]:
    """Cap every configured server at LOCAL_SLOTS_PER_SERVER in-flight
    requests. Call once, before the first model is built."""
    if _is_dashscope_match():
        return {}
    return register_endpoint_caps(per_endpoint=LOCAL_SLOTS_PER_SERVER)


def local_pool_name() -> str:
    """Stable model name for cache keys: the same answer whichever server
    ran it (both serve the same model)."""
    if _is_dashscope_match():
        model_name = os.environ.get("TRIAL6_DASHSCOPE_MODEL", "").strip()
        return f"dashscope:{model_name}"
    servers = load_servers()
    if not servers:
        raise RuntimeError("no UNSLOTH_SERVER_<n>_* server configured in .env")
    models = sorted({server.model for server in servers})
    return "unsloth-pool:" + "+".join(models)


def build_local_match_model() -> tuple[Any, str]:
    """(model, "<server>:<model>")."""
    if _is_dashscope_match():
        from ifc_lca.base.dashscope import build_dashscope_model

        model_name = os.environ.get("TRIAL6_DASHSCOPE_MODEL", "").strip()
        return build_dashscope_model(model_name), f"dashscope:{model_name}"
    model, info = build_local_model(server=next_server(), strip_reasoning=True)
    return model, f"{info['server']}:{info['model']}"


def build_local_match_model_largest_context() -> tuple[Any, str]:
    """(model, "<server>:<model>") on the pool server with the largest
    context window (UNSLOTH_SERVER_<n>_CONTEXT_LENGTH; ties → first).

    The W6 retry model: a conversation that died on a 400 (context overflow
    on a small-window box) or a 500 reruns here."""
    if _is_dashscope_match():
        from ifc_lca.base.dashscope import build_dashscope_model

        model_name = os.environ.get("TRIAL6_DASHSCOPE_MODEL", "").strip()
        return build_dashscope_model(model_name), f"dashscope:{model_name}"
    from ifc_lca.base.local_models import long_context_server

    model, info = build_local_model(server=long_context_server(), strip_reasoning=True)
    return model, f"{info['server']}:{info['model']}"


def local_model_settings() -> ModelSettings:
    """Standing default for thinking endpoints: max_tokens 32768, medium
    reasoning."""
    if _is_dashscope_match():
        from ifc_lca.base.dashscope import dashscope_model_settings

        model_name = os.environ.get("TRIAL6_DASHSCOPE_MODEL", "").strip()
        return dashscope_model_settings(model_name=model_name)
    return model_settings_for({"api": "unsloth", "is_thinking_model": True})
