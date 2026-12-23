"""Loop-affine transport: pool semantics + standing generation budget.

No live LLM calls. The HTTP-server stress test from trial5 is not
copied — this suite only locks the contract the future agent layer
will depend on.
"""

from __future__ import annotations

import asyncio
import threading

import pytest

from ifc_lca.base.llm_transport import (
    DEFAULT_MAX_TOKENS,
    DEFAULT_REASONING_EFFORT,
    _LoopLocalOpenAIPool,
    InstrumentedClient,
    default_generation_settings,
    env_output_budget,
    explicit_cache_enabled,
    inject_cache_control,
)


async def _current(pool):
    return pool.current()


def test_standing_generation_budget():
    assert DEFAULT_MAX_TOKENS == 32768
    assert DEFAULT_REASONING_EFFORT == "medium"
    settings = default_generation_settings(thinking=True)
    assert settings["max_tokens"] == 32768
    assert settings["extra_body"]["reasoning_effort"] == "medium"
    cloud = default_generation_settings(thinking=False)
    assert cloud["temperature"] == 0 and cloud["max_tokens"] == 32768
    assert cloud["extra_body"]["enable_thinking"] is False
    assert default_generation_settings()["extra_body"]["enable_thinking"] is False


def test_env_output_budget_resolves_live_with_floor(monkeypatch):
    # Live env resolution for providers constructed after import; the
    # 32768 floor is never lowered (standing budget rule).
    monkeypatch.delenv("LLM_MAX_OUTPUT_TOKENS", raising=False)
    assert env_output_budget() == 32768
    monkeypatch.setenv("LLM_MAX_OUTPUT_TOKENS", "65536")
    assert env_output_budget() == 65536
    monkeypatch.setenv("LLM_MAX_OUTPUT_TOKENS", "1024")
    assert env_output_budget() == 32768
    monkeypatch.setenv("LLM_MAX_OUTPUT_TOKENS", "garbage")
    assert env_output_budget() == 32768


def test_each_thread_gets_its_own_client_same_loop_reuses():
    pool = _LoopLocalOpenAIPool("http://pool-1.test/v1", "test-key")
    box: dict[str, list] = {}

    def worker(name: str) -> None:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        first = loop.run_until_complete(_current(pool))
        second = loop.run_until_complete(_current(pool))
        box[name] = [first, second]
        loop.close()

    t1 = threading.Thread(target=worker, args=("a",))
    t2 = threading.Thread(target=worker, args=("b",))
    t1.start()
    t2.start()
    t1.join()
    t2.join()

    assert box["a"][0] is box["a"][1]
    assert box["b"][0] is box["b"][1]
    assert box["a"][0] is not box["b"][0]


def test_loop_replacement_rebuilds():
    pool = _LoopLocalOpenAIPool("http://pool-2.test/v1", "test-key")
    results: dict[str, object] = {}

    def worker() -> None:
        loop_a = asyncio.new_event_loop()
        client_a = loop_a.run_until_complete(_current(pool))
        loop_a.close()
        loop_b = asyncio.new_event_loop()
        client_b = loop_b.run_until_complete(_current(pool))
        client_b2 = loop_b.run_until_complete(_current(pool))
        loop_b.close()
        results.update(a=client_a, b=client_b, b2=client_b2)

    t = threading.Thread(target=worker)
    t.start()
    t.join()
    assert results["a"] is not results["b"]
    assert results["b"] is results["b2"]


def test_pool_requires_async_context():
    pool = _LoopLocalOpenAIPool("http://pool-6.test/v1", "test-key")
    with pytest.raises(RuntimeError):
        pool.current()


def test_dashscope_markers_injected_on_aliyuncs():
    assert explicit_cache_enabled("https://dashscope.aliyuncs.com/compatible-mode/v1")
    assert not explicit_cache_enabled("http://127.0.0.1:8888/v1")
    messages = [
        {"role": "system", "content": "rules"},
        {"role": "user", "content": "hello"},
    ]
    marked = inject_cache_control(messages)
    assert marked[0]["content"][0]["cache_control"] == {"type": "ephemeral"}
    assert marked[-1]["content"][0]["cache_control"] == {"type": "ephemeral"}


def test_instrumented_client_fixed_inner_mode():
    class FakeCompletions:
        async def create(self, **kwargs):
            return {"ok": True}

    class FakeChat:
        completions = FakeCompletions()

    class FakeInner:
        base_url = "http://fixed-inner.test/v1"
        chat = FakeChat()

    client = InstrumentedClient(FakeInner(), markers=False)
    assert asyncio.run(client.chat.completions.create(model="m")) == {"ok": True}


def test_reasoning_effort_env_override(monkeypatch):
    monkeypatch.setenv("UNSLOTH_REASONING_EFFORT", "high")
    settings = default_generation_settings(thinking=True)
    assert settings["extra_body"]["reasoning_effort"] == "high"


def test_apply_thinking_headroom_keeps_medium_effort_without_budget():
    from ifc_lca.base.llm_transport import apply_thinking_headroom

    completion, extra = apply_thinking_headroom(32768, {"enable_thinking": True})
    assert completion == 32768
    assert extra["enable_thinking"] is True
    assert extra["reasoning_effort"] == "medium"
    assert "thinking_budget" not in extra

    kept, extra_kept = apply_thinking_headroom(
        32768, {"reasoning_effort": "medium", "enable_thinking": True}
    )
    assert kept == 32768
    assert extra_kept["reasoning_effort"] == "medium"
    assert "thinking_budget" not in extra_kept

    raised, extra_raised = apply_thinking_headroom(80000, {"thinking_budget": 40000})
    assert raised == 80000
    assert extra_raised["thinking_budget"] == 40000
    assert extra_raised["thinking_budget"] < raised
    assert "reasoning_effort" not in extra_raised


def test_qwen37_flash_takes_legacy_thinking_budget_path(monkeypatch):
    """The 3.7 server copies thinking_budget from max_completion_tokens and
    400s on equality — those models must send an explicit, strictly smaller
    budget and drop reasoning_effort."""
    from ifc_lca.base.dashscope import dashscope_model_settings
    from ifc_lca.base.llm_transport import dashscope_copies_thinking_budget

    monkeypatch.delenv("TRIAL6_DASHSCOPE_MODEL", raising=False)
    assert dashscope_copies_thinking_budget("qwen3.7-flash") is True
    assert dashscope_copies_thinking_budget("qwen3.8-flash") is False
    assert dashscope_copies_thinking_budget(None) is False

    monkeypatch.setenv("TRIAL6_ENABLE_THINKING", "1")
    legacy = dashscope_model_settings(model_name="qwen3.7-flash")
    assert legacy["extra_body"]["thinking_budget"] < legacy["max_tokens"]
    assert "reasoning_effort" not in legacy["extra_body"]

    modern = dashscope_model_settings(model_name="qwen3.8-flash")
    assert modern["extra_body"].get("reasoning_effort") == "medium"
    assert "thinking_budget" not in modern["extra_body"]


def test_usage_ledger_appends_one_json_line_per_request(tmp_path, monkeypatch):
    import json
    import time

    from ifc_lca.base import llm_transport

    ledger = tmp_path / "usage.jsonl"
    monkeypatch.setenv("TRIAL6_USAGE_LEDGER", str(ledger))
    llm_transport._record_usage(
        {
            "ts": "t",
            "model": "m",
            "prompt_tokens": 10,
            "completion_tokens": 2,
            "cached_tokens": 4,
            "extra": 1,
        },
        time.perf_counter(),
    )
    [line] = ledger.read_text().splitlines()
    row = json.loads(line)
    assert row["prompt_tokens"] == 10 and row["cached_tokens"] == 4 and "extra" not in row
    assert "endpoint" in row and "cache_creation_tokens" in row
    monkeypatch.delenv("TRIAL6_USAGE_LEDGER", raising=False)
    monkeypatch.delenv("TRIAL6_RUN_OUT", raising=False)
    monkeypatch.setenv("TRIAL6_USAGE_LEDGER_DIR", str(tmp_path / "ledgers"))
    llm_transport._record_usage(
        {
            "model": "m",
            "endpoint": "http://127.0.0.1:9/v1",
            "prompt_tokens": 3,
            "completion_tokens": 1,
            "cached_tokens": 0,
            "cache_creation_tokens": 0,
        },
        time.perf_counter(),
    )
    assert len(ledger.read_text().splitlines()) == 1
    dated = list((tmp_path / "ledgers").glob("*.jsonl"))
    assert len(dated) == 1
    default_row = json.loads(dated[0].read_text().splitlines()[-1])
    assert default_row["endpoint"] == "http://127.0.0.1:9/v1"
    assert default_row["prompt_tokens"] == 3 and default_row["cached_tokens"] == 0


def test_build_dashscope_model_requires_a_name(monkeypatch):
    from ifc_lca.base.dashscope import build_dashscope_model

    monkeypatch.setenv("ALLOW_DASHSCOPE", "1")
    monkeypatch.delenv("TRIAL6_DASHSCOPE_MODEL", raising=False)
    with pytest.raises(RuntimeError, match="TRIAL6_DASHSCOPE_MODEL"):
        build_dashscope_model()


def test_run_dashscope_structured_does_not_retry_validation_error(monkeypatch):
    from pydantic import BaseModel, ValidationError

    from ifc_lca.base import dashscope

    class _Out(BaseModel):
        value: int

    calls = {"n": 0}

    class _Agent:
        def __init__(self, *args, **kwargs):
            pass

        def run_sync(self, *args, **kwargs):
            calls["n"] += 1
            raise ValidationError.from_exception_data("out", [])

    monkeypatch.setattr(dashscope, "build_dashscope_model", lambda model_name=None: object())
    monkeypatch.setattr("pydantic_ai.Agent", _Agent)
    with pytest.raises(ValidationError):
        dashscope.run_dashscope_structured(system_prompt="s", payload={}, output_type=_Out)
    assert calls["n"] == 1
