"""Planner / scout / revision / reader LLM calls (spec §7, §10).

Every role uses the provider row named by EI_PROVIDER (ifc_lca/config/providers.yaml;
default its ``default`` row) with thinking off, built through the metered transport. The
model settings come from that row (never via model_settings_for, which also sends
enable_tools: False when thinking is off). Final answers are JSON text (output_spec).
"""

from __future__ import annotations
import asyncio
import json
import os
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Callable
from pydantic_ai import Agent, ModelRetry, RunContext, UsageLimits, capture_run_messages
from pydantic_ai.exceptions import UnexpectedModelBehavior, UsageLimitExceeded
from pydantic_ai.settings import ModelSettings
from ifc_lca.engine import prompts
from ifc_lca.engine.contracts_core import Plan, ReadBatch, ReadExample, ReadField, ScoutReport, PropertiesBatch
from ifc_lca.engine.tools import EvidenceToolkit, RunBudget, ToolContext
from ifc_lca.base.local_models import (
    POOL_RETRY_DELAYS_S,
    PoolRetryModel,
    build_pool_retry_model,
    transient_local_error,
)
from ifc_lca.base.providers import (
    active_row,
    build_cloud_model,
    call_cost_usd,
    load_rows,
    model_settings as provider_model_settings,
    output_spec,
    row_for_endpoint,
)
from ifc_lca.engine.runtime import utc_now
from ifc_lca.engine.executor import validate_recipes


def ledger_cost(ledger_path: Path, scope_prefix: str | None = None) -> dict[str, Any]:
    if not ledger_path.exists():
        return {"usd": 0.0, "rows": 0}
    rows_by_name = load_rows()
    usd = 0.0
    rows = 0
    tokens_in = tokens_out = tokens_cached = 0
    with open(ledger_path, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if scope_prefix is not None and (
                not str(row.get("scope", "")).startswith(scope_prefix)
            ):
                continue
            prompt = float(row.get("prompt_tokens") or 0)
            cached = min(float(row.get("cached_tokens") or 0), prompt)
            completion = float(row.get("completion_tokens") or 0)
            # list price of the provider row serving that endpoint (local = 0); old
            # ledgers without an endpoint were DashScope runs
            provider = row_for_endpoint(str(row.get("endpoint") or ""), rows_by_name)
            if provider is None and not row.get("endpoint"):
                provider = rows_by_name.get("dashscope")
            usd += call_cost_usd(provider, prompt, cached, completion)
            tokens_in += prompt
            tokens_out += completion
            tokens_cached += cached
            rows += 1
    return {
        "usd": round(usd, 4),
        "rows": rows,
        "prompt_tokens": tokens_in,
        "completion_tokens": tokens_out,
        "cached_tokens": tokens_cached,
    }


SCOUT_TIMEOUT_SECONDS = 25 * 60
SCOUT_TOOL_CALLS_LIMIT = 30
SCOUT_REQUEST_LIMIT = 40
REVISION_TOOL_CALLS_LIMIT = 12
REVISION_REQUEST_LIMIT = 16


def run_agent_with_deadline(agent, prompt, *, deadline_s: float, **run_kwargs):
    """Cancel and await the agent task rather than abandoning its thread."""

    async def main():
        try:
            result = await asyncio.wait_for(agent.run(prompt, **run_kwargs), timeout=deadline_s)
            return result.output
        except TimeoutError:
            deps = run_kwargs.get("deps")
            if isinstance(deps, ToolContext):
                deps.budget.cancelled = True
            raise

    # pydantic-ai 1.106.0 / AnyIO 4.13.0 on Python 3.14: the default sync-tool
    # bridge stalled in the scope-propagation test. No public executor override
    # is exposed in this installed version; this context copies contextvars and
    # keeps sync tools on a bounded executor. Already-running tools cannot cancel.
    from pydantic_ai._utils import using_thread_executor

    # Live P1/P3 (2026-10-08): failed calls lost the model's rejected answers,
    # so the cause could only be guessed. Keep the validation feedback it got.
    with (
        capture_run_messages() as messages,
        ThreadPoolExecutor(max_workers=1) as executor,
        using_thread_executor(executor),
    ):
        try:
            return asyncio.run(main())
        except Exception as exc:
            feedback = [
                str(part.content)[:600]
                for message in messages
                for part in message.parts
                if getattr(part, "part_kind", "") == "retry-prompt"
            ][-3:]
            if feedback:
                exc.add_note("validation feedback before the failure:\n" + "\n".join(feedback))
                if isinstance(run_kwargs.get("deps"), ToolContext):
                    run_kwargs["deps"].retry_feedback = feedback
            raise


def model_settings() -> ModelSettings:
    """temperature 0, full output budget, thinking off (per provider row), tools ALLOWED."""
    return provider_model_settings()


def validated_properties_cache(cached, requests):
    from ifc_lca.engine.contracts_core import MaterialProperties
    from ifc_lca.engine.materials import property_errors

    try:
        if {k: v["request"] for k, v in cached.items()} != requests:
            return None
        for key, record in cached.items():
            if record["answer"] is None:
                if record["status"] != "missing" or not record["reasons"]:
                    return None
            else:
                item = MaterialProperties.model_validate(record["answer"])
                if item.token_id != requests[key]["token_id"] or property_errors(item):
                    return None
        return cached
    except (KeyError, TypeError, ValueError):
        return None


# ---------- provider: the providers.yaml default row ----------
# Another row with EI_PROVIDER=<row of ifc_lca/config/providers.yaml>; paid rows other
# than the default also need their permission variable (ifc_lca.base.providers).
# On EI_PROVIDER=local the pool, its slot caps and PoolRetryModel live in
# ifc_lca.base.local_models (re-exported here): planner, scouts, revisions and the
# reader go to the largest-context box, bounded calls (properties, ~2k tokens) to the
# smallest.
SHORT_ROLES = ("properties",)


def use_cloud() -> bool:
    """True when EI_PROVIDER names any row other than the local pool."""
    return not active_row().is_local


def deadline(seconds: float) -> float:
    return seconds * active_row().deadline_scale


def build_model(role: str = "scout"):
    row = active_row()
    if not row.is_local:
        return build_cloud_model(row)
    return build_pool_retry_model("short" if role in SHORT_ROLES else "long")


def model_name() -> str:
    """The stable model name in cache keys: the row's model, or the local pool name."""
    row = active_row()
    if row.is_local:
        from ifc_lca.base.local_pool import local_pool_name

        return local_pool_name()
    return f"{row.name}:{row.model}"


@dataclass
class AgentTelemetry:
    role: str
    started_at: str = field(default_factory=utc_now)
    ended_at: str | None = None
    requests: int = 0
    outcome: str = "ok"
    failure_reason: str | None = None
    retries: int = 0
    extra: dict[str, Any] = field(default_factory=dict)

    def finish(self, outcome: str, failure_reason: str | None = None) -> None:
        self.outcome = outcome
        self.failure_reason = failure_reason
        self.ended_at = utc_now()

    def as_dict(self) -> dict[str, Any]:
        return {
            "role": self.role,
            "started_at": self.started_at,
            "ended_at": self.ended_at,
            "requests": self.requests,
            "outcome": self.outcome,
            "failure_reason": self.failure_reason,
            "retries": self.retries,
            **self.extra,
        }


def _payload_bytes(payload: Any) -> str:
    return json.dumps(payload, ensure_ascii=False)


def attach_output_validator(agent):
    @agent.output_validator
    async def validate(ctx: RunContext[ToolContext], report: ScoutReport) -> ScoutReport:
        ctx.deps.validation_asks += 1
        mission = ctx.deps.mission
        others = EvidenceToolkit(ctx.deps).handed_in()
        needs = {mid: m.need for mid, m in ctx.deps.missions.items()}
        needs[mission.mission_id] = mission.need
        errors = validate_recipes(ctx.deps.evidence, [report, *others], needs, ctx.deps.missions)
        own = {k: v for k, v in errors.items() if k.startswith(report.mission_id + "/") and v}
        if report.mission_id != mission.mission_id:
            own["report:mission"] = ["mission_id does not match the assigned mission"]
        ctx.deps.validation_errors = own
        if own and ctx.deps.validation_asks < 3:
            lines = [
                f"{key.split('/', 1)[-1].rsplit(':', 1)[0]} ({key.rsplit(':', 1)[-1]}): {error}"
                for key, values in own.items()
                for error in values
            ]
            raise ModelRetry("\n".join(lines))
        return report


def run_planner(version: str, overview: dict[str, Any], *, scope: str) -> Plan:
    """One structured call, no tools (spec §7.2)."""
    model = build_model()
    agent: Agent[None, Plan] = Agent(
        model,
        output_type=output_spec(Plan),
        instructions=prompts.system_prompt(version, "planner"),
        retries=2,
    )
    from ifc_lca.base.llm_transport import usage_scope

    with usage_scope(scope):
        result = run_agent_with_deadline(
            agent,
            _payload_bytes({"class_overview": overview}),
            deadline_s=deadline(600),
            model_settings=model_settings(),
        )
    return result


def run_planner_repair(
    version: str, overview: dict[str, Any], plan: Plan, errors: list[str], *, scope: str
) -> Plan:
    model = build_model()
    agent: Agent[None, Plan] = Agent(
        model,
        output_type=output_spec(Plan),
        instructions=prompts.system_prompt(version, "planner"),
        retries=2,
    )
    from ifc_lca.base.llm_transport import usage_scope

    with usage_scope(scope):
        result = run_agent_with_deadline(
            agent,
            _payload_bytes(
                {
                    "class_overview": overview,
                    "your_previous_plan": plan.model_dump(),
                    "validation_errors": errors,
                    "instruction": "Fix the listed errors and return the corrected plan.",
                }
            ),
            deadline_s=deadline(600),
            model_settings=model_settings(),
        )
    return result


def run_scout(
    version: str,
    *,
    overview: dict[str, Any],
    hypotheses: str,
    mission: dict[str, Any],
    other_missions: list[dict[str, Any]],
    toolkit: EvidenceToolkit,
    scope: str,
    telemetry: AgentTelemetry,
    request_limit: int = SCOUT_REQUEST_LIMIT,
) -> ScoutReport:
    """One scout with eleven tools, budgets and a 25-minute wall limit."""
    model = build_model()
    agent: Agent[ToolContext, ScoutReport] = Agent(
        model,
        output_type=output_spec(ScoutReport),
        instructions=prompts.system_prompt(version, "scout"),
        deps_type=ToolContext,
        retries=3,
    )
    from ifc_lca.engine.tools import attach_tools

    attach_tools(agent, toolkit)
    attach_output_validator(agent)
    usage_limits = UsageLimits(request_limit=request_limit)
    prompt = _payload_bytes(
        {
            "class_overview": overview,
            "planner_hypotheses": hypotheses,
            "your_mission": mission,
            "other_missions": other_missions,
        }
    )
    from ifc_lca.base.llm_transport import usage_scope

    try:
        with usage_scope(scope):
            return run_agent_with_deadline(
                agent,
                prompt,
                deadline_s=deadline(SCOUT_TIMEOUT_SECONDS),
                deps=toolkit.ctx,
                model_settings=model_settings(),
                usage_limits=usage_limits,
            )
    finally:
        telemetry.extra.update(toolkit.ctx.budget.stats())
        telemetry.extra.update(
            output_validation_asks=toolkit.ctx.validation_asks,
            output_validation_errors=toolkit.ctx.validation_errors,
            retry_feedback=toolkit.ctx.retry_feedback,
        )


def run_revision(
    version: str,
    *,
    mission: dict[str, Any],
    report: ScoutReport,
    execution_slice: dict[str, Any],
    toolkit: EvidenceToolkit,
    scope: str,
    telemetry: AgentTelemetry,
) -> ScoutReport:
    """One revision turn: same scout role, fresh budget, the report in hand."""
    model = build_model()
    agent: Agent[ToolContext, ScoutReport] = Agent(
        model,
        output_type=output_spec(ScoutReport),
        instructions=prompts.system_prompt(version, "scout")
        + "\n\n"
        + prompts.ROLE_TEXT[version]["revision"],
        deps_type=ToolContext,
        retries=3,
    )
    from ifc_lca.engine.tools import attach_tools

    attach_tools(agent, toolkit)
    attach_output_validator(agent)
    prompt = _payload_bytes(
        {
            "your_mission": mission,
            "your_previous_report": report.model_dump(),
            "execution_report": execution_slice,
        }
    )
    from ifc_lca.base.llm_transport import usage_scope

    try:
        with usage_scope(scope):
            return run_agent_with_deadline(
                agent,
                prompt,
                deadline_s=deadline(SCOUT_TIMEOUT_SECONDS),
                deps=toolkit.ctx,
                model_settings=model_settings(),
                usage_limits=UsageLimits(request_limit=REVISION_REQUEST_LIMIT),
            )
    finally:
        telemetry.extra.update(toolkit.ctx.budget.stats())
        telemetry.extra.update(
            output_validation_asks=toolkit.ctx.validation_asks,
            output_validation_errors=toolkit.ctx.validation_errors,
            retry_feedback=toolkit.ctx.retry_feedback,
        )


def run_reader(
    version: str,
    *,
    guide: str,
    fields: list[ReadField],
    examples: list[ReadExample],
    items: list[dict[str, str]],
    note: str | None,
    scope: str,
) -> ReadBatch:
    """One reader call on a batch of distinct values (spec §7.5)."""
    model = build_model()
    agent: Agent[None, ReadBatch] = Agent(
        model,
        output_type=output_spec(ReadBatch),
        instructions=prompts.system_prompt(version, "reader"),
        retries=2,
    )
    payload: dict[str, Any] = {
        "reading_guide": guide,
        "fields": [f.model_dump() for f in fields],
        "examples": [e.model_dump() for e in examples],
        "values": items,
    }
    if note:
        payload["note"] = note
    from ifc_lca.base.llm_transport import usage_scope

    with usage_scope(scope):
        result = run_agent_with_deadline(
            agent,
            _payload_bytes(payload),
            deadline_s=deadline(300),
            model_settings=model_settings(),
        )
    return result


def make_reader_fn(version: str, feature_label: str) -> Callable[..., ReadBatch]:
    """ReaderFn for the executor and the try_reading tool."""

    def _reader(
        *,
        guide: str,
        fields: list[ReadField],
        examples: list[ReadExample],
        items: list[dict[str, str]],
        note: str | None = None,
    ) -> ReadBatch:
        return run_reader(
            version,
            guide=guide,
            fields=fields,
            examples=examples,
            items=items,
            note=note,
            scope=f"{feature_label}.reader",
        )

    return _reader


def make_toolkit(
    evidence,
    tracer,
    *,
    role: str,
    reader_fn=None,
    tool_calls_limit: int = 30,
    raw_sql_limit: int = 3,
    mission=None,
    missions=None,
    registry=None,
) -> EvidenceToolkit:
    context = ToolContext(
        evidence=evidence,
        tracer=tracer,
        role=role,
        budget=RunBudget(tool_calls_limit=tool_calls_limit, raw_sql_limit=raw_sql_limit),
        reader_fn=reader_fn,
        mission=mission,
        missions=missions or {},
        registry=registry,
    )
    return EvidenceToolkit(context)


def run_properties(*, ifc_class, tokens, note, scope):
    """Blind engineering properties; model-derived density remains host-only."""
    from ifc_lca.base.llm_transport import usage_scope

    tokens = [{k: v for k, v in token.items() if k != "implied_density"} for token in tokens]
    payload = dict(class_=ifc_class, tokens=tokens)
    payload["class"] = payload.pop("class_")
    if note:
        payload["note"] = note
    agent = Agent(
        build_model("properties"),
        output_type=output_spec(PropertiesBatch),
        instructions=prompts.PROPERTIES_TEXT,
        retries=2,
    )
    with usage_scope(scope):
        return run_agent_with_deadline(
            agent,
            _payload_bytes(payload),
            deadline_s=deadline(300),
            model_settings=model_settings(),
        )
