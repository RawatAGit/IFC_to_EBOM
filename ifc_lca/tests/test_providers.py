"""Provider rows (ifc_lca/config/providers.yaml) and the JSON-text final answer. No LLM calls."""

from __future__ import annotations

import asyncio
import subprocess
import sys
import time
from pathlib import Path

import pytest
from pydantic import BaseModel
from pydantic_ai import Agent, PromptedOutput
from pydantic_ai.messages import ModelResponse, TextPart
from pydantic_ai.models.function import FunctionModel

from ifc_lca.base import providers
from ifc_lca.engine import agents as v4_agents


class Answer(BaseModel):
    value: int


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for name in ("EI_PROVIDER", "EI_OUTPUT_MODE", "ALLOW_PAID_API", "ALLOW_DASHSCOPE"):
        monkeypatch.delenv(name, raising=False)


def test_opencode_go_rows_send_a_user_agent_and_one_session_id_per_conversation(monkeypatch):
    """OpenCode Go refuses a request without x-opencode-session (HTTP 400 MissingSessionID, probe 2026-10-22)."""
    from ifc_lca.scout import scout as sc

    monkeypatch.setenv("OPENCODE_GO_API_KEY", "test-key")
    monkeypatch.setenv("ALLOW_PAID_API", "1")
    for name in ("opencode_ds_flash", "opencode_qwen38_flash"):
        monkeypatch.setenv("EI_PROVIDER", name)
        a, b = sc.Chat(), sc.Chat()
        assert a.headers["User-Agent"] == "ifc-lca-harness/1.0"
        assert a.headers["x-opencode-session"] != b.headers["x-opencode-session"]  # one id per agent run
        providers.require_permission(a.row)  # a paid row: with the flag
    assert a.native is not None and a.native.betas == []  # no beta header through the gateway
    assert a.native.client.default_headers["x-opencode-session"] == a.headers["x-opencode-session"]


def test_azure_v41_is_the_default_without_a_flag():
    """The development default: Azure AI Foundry, DeepSeek V4.1 Flash."""
    rows = providers.load_rows()
    assert [n for n, r in rows.items() if r.default] == ["azure_ds_v41_flash_thinking"]
    row = providers.active_row()
    assert row.model == "deepseek-v4-1-flash" and row.kind == "openai_compatible"
    assert row.extra_body == {"reasoning_effort": "high"} and row.temperature is None
    assert row.api_key_env == "AZURE_FOUNDRY_V41_API_KEY" and v4_agents.use_cloud()
    providers.require_permission(row)  # no ALLOW_PAID_API needed for the default


def test_only_the_azure_rows_run_without_a_flag(monkeypatch):
    """Keys of the other paid rows (DeepSeek, OpenCode Go, Ollama, ...) are never billed by default."""
    monkeypatch.delenv("ALLOW_PAID_API", raising=False)
    rows = providers.load_rows()
    free = {n for n, r in rows.items() if r.paid and (r.default or not r.needs_permission)}
    assert free == {"azure_ds_v41_flash_thinking", "azure_ds_v4_flash_thinking"}
    for name in ("deepseek_flash_thinking", "opencode_ds_flash_thinking", "ollama_ds_flash_thinking"):
        with pytest.raises(RuntimeError, match="ALLOW_PAID_API"):
            providers.require_permission(rows[name])


def test_local_row_is_free(monkeypatch):
    monkeypatch.setenv("EI_PROVIDER", "local")
    row = providers.active_row()
    assert row.is_local and not row.paid and not v4_agents.use_cloud()
    assert providers.call_cost_usd(row, 10**6, 0, 10**6) == 0.0


def test_every_paid_row_names_a_permission_and_prices():
    for row in providers.load_rows().values():
        if row.paid:
            assert row.permission_env and row.base_url and (row.api_key_env or row.auth) and row.model
            assert {"input", "cached", "output"} <= set(row.prices)
            assert row.request_wall_s > 0 and row.concurrency > 0


def test_azure_row_asks_for_thinking_the_way_the_endpoint_takes_it(monkeypatch):
    monkeypatch.setenv("EI_PROVIDER", "azure_ds_v4_flash_thinking")
    row = providers.active_row()
    providers.require_permission(row)  # no flag needed
    assert "thinking" not in row.extra_body and row.extra_body["reasoning_effort"]
    assert row.reasoning_key == "reasoning_content" and row.api_key_env == "AZURE_FOUNDRY_API_KEY"
    assert sum(row.resend_delays_s) >= 1200  # 429s last while the shared token limit refills


def test_the_app_remains_on_the_eu_row():
    """V4.1 is GlobalStandard (data may leave the EU): development only; the app runs on V4 in the EU Data Zone."""
    app = (Path(__file__).resolve().parents[2] / "app" / "common.py").read_text()
    assert 'RUN_ROW = "azure_ds_v4_flash_thinking"' in app and "azure_ds_v41_flash_thinking" not in app


AZURE = {"azure_ds_v4_flash_thinking": "AZURE_FOUNDRY_BASE_URL", "azure_ds_v41_flash_thinking": "AZURE_FOUNDRY_V41_BASE_URL"}


def test_azure_endpoints_come_from_the_environment(monkeypatch):
    for name, var in AZURE.items():
        monkeypatch.setenv(var, f"https://{name.replace('_', '-')}.invalid/openai/v1/")
    rows = providers.load_rows()
    for name, var in AZURE.items():
        assert rows[name].base_url == f"https://{name.replace('_', '-')}.invalid/openai/v1/"
        assert rows[name].base_url_env == (var,) and rows[name].missing_env == []


@pytest.mark.parametrize("value", [None, ""], ids=["unset", "empty"])
def test_a_row_without_its_endpoint_loads_and_says_what_is_missing(monkeypatch, value):
    """The table must load (the app's pages read it) when no endpoint is set; only a model call on the row is refused."""
    from ifc_lca.scout import scout as sc

    for name, var in AZURE.items():
        monkeypatch.delenv(var) if value is None else monkeypatch.setenv(var, value)
    monkeypatch.setenv("AZURE_FOUNDRY_API_KEY", "test-key")
    monkeypatch.setenv("EI_PROVIDER", "azure_ds_v4_flash_thinking")
    row = providers.load_rows()["azure_ds_v4_flash_thinking"]
    assert row.missing_env == ["AZURE_FOUNDRY_BASE_URL"]
    assert providers.row_for_endpoint("https://api.deepseek.com/v1").name == "deepseek_flash"
    for call in (lambda: providers.build_cloud_model(row), sc.Chat):
        with pytest.raises(RuntimeError, match="set AZURE_FOUNDRY_BASE_URL"):
            call()


def test_other_paid_row_refused_without_its_permission(monkeypatch):
    monkeypatch.setenv("EI_PROVIDER", "mimo_flash")
    with pytest.raises(RuntimeError, match="paid API: set ALLOW_PAID_API=1"):
        v4_agents.build_model("scout")


def test_default_row_builds_a_capped_model_with_its_settings(monkeypatch):
    monkeypatch.setenv("AZURE_FOUNDRY_V41_API_KEY", "test-key")
    row = providers.active_row()
    model = v4_agents.build_model("scout")
    assert isinstance(model, providers.CloudModel) and model.model_name == row.model
    assert model.row.request_wall_s == 300
    settings = v4_agents.model_settings()
    assert settings["extra_body"] == row.extra_body
    assert v4_agents.deadline(100) == 100 * row.deadline_scale
    assert v4_agents.model_name() == f"azure_ds_v41_flash_thinking:{row.model}"


def test_haiku_row_builds_a_native_model_with_cache_settings(monkeypatch):
    monkeypatch.setenv("EI_PROVIDER", "anthropic_haiku")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    monkeypatch.setenv("ALLOW_PAID_API", "1")
    settings = v4_agents.model_settings()
    assert "temperature" not in settings and settings["anthropic_thinking"] == {"type": "disabled"}
    assert settings["anthropic_cache_instructions"] and "extra_body" not in settings
    assert isinstance(v4_agents.build_model("scout"), providers.CloudModel)


def test_go_headers_reach_the_pydantic_ai_clients(monkeypatch):
    monkeypatch.setenv("OPENCODE_GO_API_KEY", "test-key")
    monkeypatch.setenv("ALLOW_PAID_API", "1")
    for name in ("opencode_ds_flash", "opencode_qwen38_flash"):
        row = providers.load_rows()[name]
        a, b = providers.row_headers(row), providers.row_headers(row)
        assert a["User-Agent"] == "ifc-lca-harness/1.0" and a["x-opencode-session"] != b["x-opencode-session"]
        assert isinstance(providers.build_cloud_model(row), providers.CloudModel)


def test_haiku_thinking_rows_carry_their_effort(monkeypatch):
    monkeypatch.setenv("EI_PROVIDER", "anthropic_haiku_high")
    settings = v4_agents.model_settings()
    assert settings["anthropic_thinking"] == {"type": "adaptive"} and settings["anthropic_effort"] == "high"
    assert "extra_body" not in settings and "temperature" not in settings


def test_deepseek_row_builds_with_temperature_zero(monkeypatch):
    monkeypatch.setenv("EI_PROVIDER", "deepseek_flash")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-key")
    monkeypatch.setenv("ALLOW_PAID_API", "1")
    row = providers.active_row()
    model = v4_agents.build_model("scout")
    assert isinstance(model, providers.CloudModel) and model.row.request_wall_s == 180
    settings = v4_agents.model_settings()
    assert settings["extra_body"] == row.extra_body and settings["temperature"] == 0
    assert v4_agents.model_name() == f"deepseek_flash:{row.model}"


def test_unknown_row_is_refused(monkeypatch):
    monkeypatch.setenv("EI_PROVIDER", "nope")
    with pytest.raises(RuntimeError, match="not a row"):
        providers.active_row()


def test_final_answer_is_json_text_by_default(monkeypatch):
    assert isinstance(providers.output_spec(Answer), PromptedOutput)
    monkeypatch.setenv("EI_OUTPUT_MODE", "tool")
    assert providers.output_spec(Answer) is Answer


def test_endpoint_prices_follow_the_row_by_domain():
    rows = providers.load_rows()
    row = providers.row_for_endpoint("https://api.deepseek.com/v1", rows)
    assert row is not None and row.name == "deepseek_flash"
    assert providers.row_for_endpoint("https://other.aliyuncs.com/v1", rows).name == "dashscope"
    assert providers.row_for_endpoint("http://10.0.0.1:8888/v1", rows) is None
    p = row.prices
    assert providers.call_cost_usd(row, 1000, 400, 100) == pytest.approx(
        (600 * p["input"] + 400 * p["cached"] + 100 * p["output"]) / 1e6
    )


# ---- the cloud request wrapper: wall-clock limit and machine-wide slots ----------
def _row(tmp_path, monkeypatch, **kw):
    monkeypatch.setenv("LLM_SLOT_DIR", str(tmp_path))
    monkeypatch.setattr(providers, "RESEND_DELAYS_S", (0, 0))
    return providers.ProviderRow(name="fake", kind="openai_compatible", **kw)


def _model(row, delays):
    """Each request sleeps the next delay, then answers."""
    calls = []

    async def answer(messages, info):
        calls.append(1)
        await asyncio.sleep(delays[min(len(calls), len(delays)) - 1])
        return ModelResponse(parts=[TextPart("ok")])

    return providers.CloudModel(FunctionModel(answer), row), calls


def test_a_stalled_request_is_cancelled_and_sent_again(tmp_path, monkeypatch):
    row = _row(tmp_path, monkeypatch, concurrency=2, request_wall_s=0.2)
    model, calls = _model(row, [5, 0])
    started = time.monotonic()
    assert Agent(model).run_sync("hi").output == "ok"
    assert len(calls) == 2 and time.monotonic() - started < 2


def test_a_request_that_always_stalls_ends_as_a_provider_stall(tmp_path, monkeypatch):
    row = _row(tmp_path, monkeypatch, concurrency=2, request_wall_s=0.1)
    model, calls = _model(row, [5])
    with pytest.raises(providers.ProviderStall, match="no answer within 0.1 s, 3 attempts"):
        Agent(model).run_sync("hi")
    assert len(calls) == 3


def test_slots_are_shared_across_processes(tmp_path, monkeypatch):
    row = _row(tmp_path, monkeypatch, concurrency=2, request_wall_s=5)
    folder = providers._slot_dir(row)
    folder.mkdir(parents=True)
    holder = subprocess.Popen(
        [sys.executable, "-c", (
            "import fcntl,os,sys,time\n"
            f"fds=[os.open('{folder}/%d.lock' % i, os.O_RDWR | os.O_CREAT) for i in range(2)]\n"
            "[fcntl.flock(fd, fcntl.LOCK_EX) for fd in fds]\n"
            "print('held', flush=True); time.sleep(1.0)"
        )],
        stdout=subprocess.PIPE, text=True,
    )  # fmt: skip
    assert holder.stdout.readline().strip() == "held"

    async def take() -> float:
        started = time.monotonic()
        async with providers.machine_slot(row):
            return time.monotonic() - started

    waited = asyncio.run(take())  # both slots belong to the other process until it exits
    holder.wait()
    assert waited > 0.5
    assert asyncio.run(take()) < 0.2


def test_slots_cap_requests_in_flight_within_one_process(tmp_path, monkeypatch):
    row = _row(tmp_path, monkeypatch, concurrency=2, request_wall_s=5)
    state = {"now": 0, "peak": 0}

    async def one():
        async with providers.machine_slot(row):
            state["now"] += 1
            state["peak"] = max(state["peak"], state["now"])
            await asyncio.sleep(0.05)
            state["now"] -= 1

    async def many():
        await asyncio.gather(*(one() for _ in range(6)))

    asyncio.run(many())
    assert state["peak"] == 2


def test_usage_gate_waits_on_the_window_and_stops_at_the_total(tmp_path, monkeypatch):
    """2026-10-23: the subscription gate counts the meter's trailing window and total; no meter = no gate."""
    import datetime as dt
    import json as _json

    from ifc_lca.base import providers as pv

    monkeypatch.delenv("USAGE_METER", raising=False)
    assert pv.usage_gate("x") is True
    f = tmp_path / "meter.jsonl"
    now = dt.datetime.now(dt.timezone.utc)
    f.write_text("\n".join(_json.dumps({"ts": (now - dt.timedelta(hours=h)).isoformat(), "cost_usd": c, "row": "r"})
                           for h, c in ((6, 10.0), (1, 3.0))) + "\n")
    monkeypatch.setenv("USAGE_METER", str(f))
    assert pv.meter_spend(str(f)) == 13.0 and pv.meter_spend(str(f), 5) == 3.0
    monkeypatch.setenv("USAGE_WINDOW_CAP_USD", "5")
    monkeypatch.setenv("USAGE_TOTAL_CAP_USD", "20")
    assert pv.usage_gate("x", poll_s=0) is True                     # 3 in the last 5 h < 5
    monkeypatch.setenv("USAGE_TOTAL_CAP_USD", "12")
    assert pv.usage_gate("x", poll_s=0, log=lambda m: None) is False  # total 13 >= 12: not started
    pv.meter(0.5, "r", now.isoformat())
    assert pv.meter_spend(str(f), 5) == 3.5


def test_over_budget_needs_a_meter_and_a_cap_and_counts_the_total(tmp_path, monkeypatch):
    import json

    from ifc_lca.base import providers as pv

    path = tmp_path / "meter.jsonl"
    monkeypatch.delenv("USAGE_METER", raising=False)
    monkeypatch.delenv("USAGE_TOTAL_CAP_USD", raising=False)
    assert pv.over_budget() is False
    monkeypatch.setenv("USAGE_METER", str(path))
    assert pv.over_budget() is False                                 # a meter without a cap
    monkeypatch.setenv("USAGE_TOTAL_CAP_USD", "1.5")
    assert pv.over_budget() is False                                 # nothing spent, no file yet
    path.write_text(json.dumps({"ts": "2026-11-05T10:00:00+00:00", "cost_usd": 1.0, "row": "x"}) + "\n")
    assert pv.over_budget() is False
    pv.meter(0.5, "x", "2026-11-05T10:01:00+00:00")
    assert pv.over_budget() is True
