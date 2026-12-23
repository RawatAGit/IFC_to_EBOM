"""Worker LLM providers as config rows (``ifc_lca/config/providers.yaml``).

``EI_PROVIDER=<row>`` picks the row; without it the row marked ``default: true``
runs, no flag needed.
Any other paid row is refused unless its ``permission_env`` is set. Switching
models is a config change: no provider names appear in agent code.

A cloud request holds one of the row's machine-wide slots (a lock file, shared by
every process) and has a wall-clock limit; a request over the limit is cancelled
and sent again. Measured 2026-10-09: DeepSeek queues a burst of processes on open
connections for 9-70 min instead of answering 429, so the read timeout never fires.

Final answers: every worker agent asks for its final answer as JSON text
(pydantic-ai ``PromptedOutput``) instead of an answer tool. Measured 2026-10-09:
MiMo sent a stub through the answer tool (5/12) and scored 12/12 with JSON text;
DeepSeek scored 12/12 either way. ``EI_OUTPUT_MODE=tool`` restores the answer tool.
"""

from __future__ import annotations

import asyncio
import fcntl
import json
import os
import random
import re
import tempfile
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import yaml
from pydantic_ai import PromptedOutput
from pydantic_ai.models.openai import OpenAIChatModel, OpenAIModelProfile
from pydantic_ai.models.wrapper import WrapperModel
from pydantic_ai.settings import ModelSettings

PROVIDERS_PATH = Path(__file__).resolve().parents[1] / "config" / "providers.yaml"
MAX_TOKENS = 32768


@dataclass(frozen=True)
class ProviderRow:
    name: str
    kind: str
    default: bool = False
    paid: bool = False
    needs_permission: bool = True  # False: a paid row that runs without its flag
    permission_env: str | None = None
    base_url: str | None = None
    base_url_env: tuple[str, ...] = ()  # the ${VARIABLES} the row's base_url names, set or not
    api_key_env: str | None = None
    model: str | None = None
    extra_body: dict[str, Any] = field(default_factory=dict)
    prices: dict[str, float] = field(default_factory=dict)
    off_peak_factor: float = 1.0
    concurrency: int = 4
    request_wall_s: float = 300.0
    deadline_scale: float = 1.0
    profile: dict[str, Any] = field(default_factory=dict)
    temperature: float | None = 0.0  # None: not sent (thinking modes that reject a fixed temperature)
    compact_at: int | None = None  # kind anthropic: prompt tokens past which the CodeAct harness compacts
    resend_delays_s: tuple[float, ...] | None = None  # CodeAct harness: own resend schedule (None: RESEND_DELAYS_S)
    auth: str | None = None  # google_adc: a Google Cloud access token from your gcloud login, no key variable
    headers: dict[str, str] = field(default_factory=dict)  # sent on every request (e.g. the client's User-Agent)
    session_header: str | None = None  # CodeAct harness: header carrying one stable id per agent conversation
    reasoning_key: str = "reasoning_content"  # CodeAct harness: message field the row returns the model's thinking in
                                              # and takes it back in (Ollama: "reasoning"; 2026-10-29)

    @property
    def is_local(self) -> bool:
        return self.kind == "local_pool"

    @property
    def missing_env(self) -> list[str]:
        """The variables of the endpoint that are not set: the row loads, but no request can be made on it."""
        return [v for v in self.base_url_env if not os.environ.get(v, "").strip()]


_ENV_VAR = re.compile(r"\$\{(\w+)\}")


def _config_endpoint(section: str) -> tuple[str, str]:
    """``base_url_from_config``: endpoint and key variable from the repo config.yaml."""
    payload = yaml.safe_load((PROVIDERS_PATH.parents[2] / "config.yaml").read_text()) or {}
    entry = (payload.get("providers") or {}).get(section) or {}
    return str(entry.get("api_base") or ""), str(entry.get("api_key_env") or "")


def load_rows(path: Path = PROVIDERS_PATH) -> dict[str, ProviderRow]:
    raw = yaml.safe_load(path.read_text()) or {}
    rows: dict[str, ProviderRow] = {}
    for name, r in raw.items():
        base_url, key_env = r.get("base_url"), r.get("api_key_env")
        if r.get("base_url_from_config"):
            base_url, key_env = _config_endpoint(r["base_url_from_config"])
        rows[name] = ProviderRow(
            name=name,
            kind=r["kind"],
            default=bool(r.get("default", False)),
            paid=bool(r.get("paid", False)),
            needs_permission=bool(r.get("needs_permission", True)),
            permission_env=r.get("permission_env"),
            # an unset variable remains as ${NAME}: the table still loads, and require_endpoint names what is missing
            base_url=os.path.expandvars(base_url) if base_url else base_url,
            base_url_env=tuple(_ENV_VAR.findall(base_url or "")),
            api_key_env=key_env,
            model=r.get("model"),
            extra_body=dict(r.get("extra_body") or {}),
            prices=dict(r.get("prices_usd_per_m") or {}),
            off_peak_factor=float(r.get("off_peak_factor", 1.0)),
            concurrency=int(r.get("concurrency", 4)),
            request_wall_s=float(r.get("request_wall_s", 300.0)),
            deadline_scale=float(r.get("deadline_scale", 1.0)),
            profile=dict(r.get("profile") or {}),
            temperature=None if r.get("temperature", 0.0) is None else float(r.get("temperature", 0.0)),
            compact_at=int(r["compact_at"]) if r.get("compact_at") else None,
            auth=r.get("auth"),
            resend_delays_s=tuple(r["resend_delays_s"]) if r.get("resend_delays_s") else None,
            headers={str(k): str(v) for k, v in (r.get("headers") or {}).items()},
            session_header=r.get("session_header"),
            reasoning_key=str(r.get("reasoning_key") or "reasoning_content"),
        )
    return rows


def default_name(rows: dict[str, ProviderRow] | None = None) -> str:
    """The row marked ``default: true`` (exactly one)."""
    marked = [name for name, row in (rows or load_rows()).items() if row.default]
    if len(marked) != 1:
        raise RuntimeError(f"{PROVIDERS_PATH.name} must mark exactly one row default: {marked}")
    return marked[0]


def active_name() -> str:
    return os.environ.get("EI_PROVIDER", "").strip().lower() or default_name()


def active_row() -> ProviderRow:
    rows = load_rows()
    name = active_name()
    if name not in rows:
        raise RuntimeError(f"EI_PROVIDER={name!r} is not a row of {PROVIDERS_PATH.name}: {sorted(rows)}")
    return rows[name]


def require_permission(row: ProviderRow) -> None:
    """A paid row other than the default runs only when its permission variable is
    set, unless the row says ``needs_permission: false``."""
    if not row.paid or row.default or not row.needs_permission:
        return
    flag = row.permission_env or "ALLOW_PAID_API"
    if os.environ.get(flag, "").strip().lower() not in {"1", "true", "yes"}:
        raise RuntimeError(
            f"provider {row.name!r} is a paid API: set {flag}=1 to use it "
            f"(the default is {default_name()!r})"
        )


def require_endpoint(row: ProviderRow) -> None:
    """Refuse a row whose endpoint variables are not set, before any request is made."""
    if row.missing_env:
        raise RuntimeError(f"provider {row.name!r} has no endpoint: set {', '.join(row.missing_env)} (see .env.example)")


RESEND_DELAYS_S = (5, 30, 60)  # three resends after a stall or a 429/503, then the error stands


class ProviderStall(RuntimeError):
    """Every attempt of one request ran past the row's wall-clock limit."""


def _slot_dir(row: ProviderRow) -> Path:
    root = os.environ.get("LLM_SLOT_DIR") or tempfile.gettempdir()
    return Path(root) / f"trial6_llm_slots_{os.getuid()}" / row.name


@asynccontextmanager
async def machine_slot(row: ProviderRow):
    """Hold one of ``row.concurrency`` lock files. ``flock`` locks belong to one open
    file, so threads and processes exclude each other alike, and a dead process
    releases its slot."""
    folder = _slot_dir(row)
    folder.mkdir(parents=True, exist_ok=True)
    while True:
        for i in random.sample(range(row.concurrency), row.concurrency):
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
        await asyncio.sleep(random.uniform(0.05, 0.1))


class CloudModel(WrapperModel):
    """One cloud request: a machine-wide slot, the row's wall-clock limit, and a
    resend after a stall or a 429/503 (the slot is kept while waiting, so fewer
    requests run while the provider struggles)."""

    def __init__(self, wrapped, row: ProviderRow):
        super().__init__(wrapped)
        self.row = row

    async def request(self, messages, model_settings, model_request_parameters):
        from ifc_lca.base.local_models import transient_local_error

        async with machine_slot(self.row):
            for delay in (*RESEND_DELAYS_S, None):
                try:
                    return await asyncio.wait_for(
                        super().request(messages, model_settings, model_request_parameters),
                        timeout=self.row.request_wall_s,
                    )
                except TimeoutError:
                    if delay is None:
                        raise ProviderStall(
                            f"{self.row.name}: no answer within {self.row.request_wall_s:g} s, "
                            f"{len(RESEND_DELAYS_S) + 1} attempts"
                        ) from None
                    reason = f"no answer within {self.row.request_wall_s:g} s"
                except Exception as exc:
                    if delay is None or not transient_local_error(exc):
                        raise
                    reason = type(exc).__name__
                print(f"[{self.row.name}] {reason}; sending again in {delay}s", flush=True)
                await asyncio.sleep(delay * random.uniform(1.0, 1.25))


def row_headers(row: ProviderRow) -> dict[str, str]:
    """The row's headers, plus a new id under its session header: one id per model, i.e. per agent run (one model
    per call)."""
    import uuid

    out = dict(row.headers)
    if row.session_header:
        out[row.session_header] = str(uuid.uuid4())
    return out


def build_cloud_model(row: ProviderRow) -> CloudModel:
    """One model per call, wrapped in ``CloudModel``."""
    from ifc_lca.base.llm_transport import build_timeout_provider

    require_permission(row)
    require_endpoint(row)
    key = os.environ.get(row.api_key_env or "", "").strip()
    if not row.base_url or not key:
        raise RuntimeError(f"provider {row.name!r} needs base_url and {row.api_key_env} in .env")
    headers = row_headers(row)
    if row.kind == "anthropic":  # native Messages API (a fresh client per call: no loop-bound pool)
        from anthropic import AsyncAnthropic
        from pydantic_ai.models.anthropic import AnthropicModel
        from pydantic_ai.providers.anthropic import AnthropicProvider

        client = AsyncAnthropic(api_key=key, base_url=row.base_url, default_headers=headers or None)
        return CloudModel(AnthropicModel(row.model, provider=AnthropicProvider(anthropic_client=client)), row)
    model = OpenAIChatModel(
        row.model,
        provider=build_timeout_provider(row.base_url, key, headers),
        profile=OpenAIModelProfile(**row.profile),
    )
    return CloudModel(model, row)


def model_settings(row: ProviderRow | None = None) -> ModelSettings:
    """temperature 0, full output budget, the row's thinking-off body, tools allowed."""
    row = row or active_row()
    if row.kind == "anthropic":
        return anthropic_settings(row)
    return ModelSettings(temperature=0, max_tokens=MAX_TOKENS, extra_body=dict(row.extra_body))


def anthropic_settings(row: ProviderRow) -> ModelSettings:
    """Anthropic rows: the row's thinking and effort as pydantic-ai settings, cache breakpoints on the
    instructions, tools and latest message, and no temperature (Haiku 5.5 rejects any fixed value)."""
    body = dict(row.extra_body)
    settings: dict[str, Any] = {"max_tokens": MAX_TOKENS, "anthropic_cache_instructions": True,
                                "anthropic_cache_tool_definitions": True, "anthropic_cache_messages": True}
    if "thinking" in body:
        settings["anthropic_thinking"] = body.pop("thinking")
    effort = (body.get("output_config") or {}).get("effort")
    if effort:
        settings["anthropic_effort"] = effort
        body["output_config"] = {k: v for k, v in body["output_config"].items() if k != "effort"}
        if not body["output_config"]:
            body.pop("output_config")
    if body:
        settings["extra_body"] = body
    return ModelSettings(**settings)


def output_spec(output_cls: Any) -> Any:
    """The final answer as JSON text (default) or through the answer tool."""
    if os.environ.get("EI_OUTPUT_MODE", "text").strip().lower() == "tool":
        return output_cls
    return PromptedOutput(output_cls)


def _domain(url: str) -> str:
    """The registrable domain (last two labels) of a hostname; an IP remains whole."""
    host = urlsplit(url or "").hostname or ""
    if not host or host.replace(".", "").isdigit():
        return host
    return ".".join(host.split(".")[-2:])


def row_for_endpoint(endpoint: str, rows: dict[str, ProviderRow] | None = None) -> ProviderRow | None:
    """The row serving an endpoint, matched by domain (a provider's workspace hosts vary)."""
    domain = _domain(endpoint)
    for row in (rows or load_rows()).values():
        if domain and row.base_url and _domain(row.base_url) == domain:
            return row
    return None


def call_cost_usd(row: ProviderRow | None, prompt: float, cached: float, completion: float) -> float:
    """List-price cost of one request (local and unknown endpoints cost 0)."""
    if row is None or not row.prices:
        return 0.0
    cached = min(cached, prompt)
    p = row.prices
    return (
        (prompt - cached) * p.get("input", 0.0)
        + cached * p.get("cached", 0.0)
        + completion * p.get("output", 0.0)
    ) / 1e6

# ---------------------------------------------------------------- subscription usage gate (2026-10-23)
# A subscription with usage windows (OpenCode Go: a 5-hour limit and a weekly limit) refuses requests once a limit is
# reached, which would end agent runs mid-way. With USAGE_METER set, every model call appends its cost to that file
# (jsonl: ts, cost_usd, row); usage_gate() is called before a new agent run starts and waits while the spend of the
# trailing USAGE_WINDOW_H hours is at USAGE_WINDOW_CAP_USD or more, and returns False (do not start) once the
# meter's total reaches USAGE_TOTAL_CAP_USD. Without USAGE_METER: no-op. Runs already going are not stopped here; the
# MEP agents also ask over_budget() every turn, so a total cap holds for them (2026-11-05).

def meter(cost_usd: float, row_name: str, ts: str) -> None:
    path = os.environ.get("USAGE_METER")
    if path:
        with open(path, "a", encoding="utf-8") as fh:  # one short line per call: appends do not interleave
            fh.write(json.dumps({"ts": ts, "cost_usd": round(float(cost_usd), 6), "row": row_name}) + "\n")


def meter_spend(path: str, hours: float | None = None) -> float:
    import datetime as dt

    since = None if hours is None else dt.datetime.now(dt.timezone.utc) - dt.timedelta(hours=hours)
    tot = 0.0
    if os.path.exists(path):
        for line in open(path, encoding="utf-8"):
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if since is None or dt.datetime.fromisoformat(r["ts"]) >= since:
                tot += float(r.get("cost_usd") or 0)
    return tot


def over_budget() -> bool:
    """The meter's total has reached USAGE_TOTAL_CAP_USD. No meter or no cap: never."""
    path, cap = os.environ.get("USAGE_METER"), os.environ.get("USAGE_TOTAL_CAP_USD")
    return bool(path and cap) and meter_spend(path) >= float(cap)


def usage_gate(label: str = "", poll_s: float = 600, log=print) -> bool:
    import time as _time

    path = os.environ.get("USAGE_METER")
    if not path:
        return True
    hours = float(os.environ.get("USAGE_WINDOW_H", "5"))
    cap = float(os.environ.get("USAGE_WINDOW_CAP_USD", "inf"))
    total_cap = float(os.environ.get("USAGE_TOTAL_CAP_USD", "inf"))
    waited = False
    while True:
        total = meter_spend(path)
        if total >= total_cap:
            log(f"usage gate: {label} not started, total ${total:.2f} >= cap ${total_cap:.2f}")
            return False
        win = meter_spend(path, hours)
        if win < cap:
            if waited:
                log(f"usage gate: {label} starts, last {hours:g} h ${win:.2f} < ${cap:.2f}")
            return True
        if not waited:
            log(f"usage gate: {label} waits, last {hours:g} h ${win:.2f} >= ${cap:.2f}")
            waited = True
        _time.sleep(poll_s)
