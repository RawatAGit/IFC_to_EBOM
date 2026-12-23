"""Native Anthropic Messages calls for the CodeAct harnesses (provider rows with ``kind: anthropic``), 2026-10-16.

The harness keeps its conversation in the OpenAI chat shape; this module converts it to a Messages request and the
answer back, so ``Scout.turn`` and every harness built on it run unchanged. Raw JSON in both directions (no SDK
types), so blocks the installed SDK does not know yet (on-demand compaction) pass through untouched.

Context size: Haiku 5.5 bills a prompt over 100K tokens at five times the rate, and long prompts read worse. The
harness already trims old tool outputs past CTX_SOFT; when the trimmed conversation still passes the row's
``compact_at`` (tokens, counted by the free token-counting endpoint), ``compact`` asks the API for a summary
(on-demand compaction, beta ``compact-2026-09-04``) and the harness continues from it. The python session keeps every
variable, so a summary loses words, never data.
"""

from __future__ import annotations

import asyncio
import datetime as dt
import json
import math
import random
import time
from types import SimpleNamespace as NS

COMPACT_BETA = "compact-2026-09-04"
BINDING_BETA = "thinking-binding-controls-2026-08-01"
COMPACT_MAX_TOKENS = 16_000
TRANSIENT_STATUS = {429, 500, 502, 503, 504, 529}
COMPACT_INSTRUCTIONS = (
    "Summarize this working session so that the same agent can continue it from the summary alone. The system "
    "brief remains in place, so do not repeat it. Keep: the task as the user's first message states it (with its "
    "tables or lists where later steps need them); what has been established about the data, with the exact names "
    "of variables, columns, ids, run ids and the numbers later steps need; the decisions taken and their reasons; "
    "what was tried and failed; open questions; the next planned steps; and any harness notes on the remaining "
    "budget. Do not call tools; answer with the summary text only.")
RESUME_NOTE = ("[harness] The conversation so far was summarized above to keep the context short. Your python "
               "session is unchanged: every variable, _out[n] and earlier run is still there. Continue where you were.")


# ---------------------------------------------------------------- request conversion

def _args(arguments: str) -> dict:
    try:
        value = json.loads(arguments or "{}")
    except ValueError:
        return {"_unparsed_arguments": arguments}
    return value if isinstance(value, dict) else {"value": value}


def _text_blocks(content) -> list[dict]:
    if isinstance(content, list):
        return [dict(b) for b in content]
    return [{"type": "text", "text": content}] if str(content or "").strip() else []


def to_messages(messages: list[dict]) -> tuple[list[dict], list[dict]]:
    """OpenAI-shaped harness messages -> (system blocks, Messages-API messages). Tool results of one round and the
    harness notes after them join one user message, tool results first."""
    system, out = [], []
    for m in messages:
        role = m["role"]
        if role == "system":
            system += _text_blocks(m["content"])
            continue
        if role == "assistant":
            if m.get("anthropic_content"):  # a block the API returned and wants back verbatim (compaction)
                blocks = [dict(b) for b in m["anthropic_content"]]
            else:
                blocks = [dict(b) for b in m.get("reasoning_details") or []
                          if isinstance(b, dict) and b.get("type") in ("thinking", "redacted_thinking")]
                blocks += _text_blocks(m.get("content"))
                blocks += [{"type": "tool_use", "id": t["id"], "name": t["function"]["name"],
                            "input": _args(t["function"]["arguments"])} for t in m.get("tool_calls") or []]
            out.append({"role": "assistant", "content": blocks or [{"type": "text", "text": "(no reply)"}]})
            continue
        if role == "tool":
            blocks = [{"type": "tool_result", "tool_use_id": m["tool_call_id"], "content": m["content"] or "(empty)"}]
        else:
            blocks = _text_blocks(m["content"]) or [{"type": "text", "text": "(empty)"}]
        if out and out[-1]["role"] == "user":
            out[-1]["content"] += blocks
        else:
            out.append({"role": "user", "content": blocks})
    return system, out


def mark_cache(system: list[dict], msgs: list[dict]) -> None:
    """Cache breakpoints: end of the system prompt, and the last block of the two latest user messages (each turn
    reads the prefix the previous one wrote). In place."""
    targets = [system] + [m["content"] for m in msgs if m["role"] == "user"][-2:]
    for blocks in targets:
        if blocks and blocks[-1].get("type") in ("text", "tool_result"):
            blocks[-1]["cache_control"] = {"type": "ephemeral"}


def to_tools(tools: list[dict]) -> list[dict]:
    return [{"name": t["function"]["name"], "description": t["function"].get("description", ""),
             "input_schema": t["function"]["parameters"]} for t in tools]


def to_tool_choice(choice) -> dict:
    if isinstance(choice, dict):
        return {"type": "tool", "name": choice["function"]["name"]}
    return {"type": "any"} if choice == "required" else {"type": "auto"}


# ---------------------------------------------------------------- answer conversion

def to_response(data: dict) -> NS:
    """Messages-API answer -> the chat-completion shape Scout.turn reads (choices[0].message)."""
    blocks = data.get("content") or []
    text = "".join(b.get("text", "") for b in blocks if b.get("type") == "text")
    calls = [NS(id=b["id"], type="function", function=NS(name=b["name"], arguments=json.dumps(
        b.get("input") or {}, ensure_ascii=False))) for b in blocks if b.get("type") == "tool_use"]
    thinking = [b for b in blocks if b.get("type") in ("thinking", "redacted_thinking")]
    msg = NS(content=text, tool_calls=calls or None, model_extra={"reasoning_details": thinking} if thinking else {})
    return NS(choices=[NS(message=msg, finish_reason=data.get("stop_reason"))], stop_reason=data.get("stop_reason"),
              raw=data)


def cost_usd(prices: dict, inp: int, read: int, write: int, out: int) -> float:
    """List price of one call; above ``long_above_tokens`` of prompt the whole call costs ``long_factor`` times more."""
    long = (inp + read + write) > prices.get("long_above_tokens", math.inf)
    factor = prices.get("long_factor", 1.0) if long else 1.0
    return (inp * prices.get("input", 0) + read * prices.get("cached", 0)
            + write * prices.get("cache_write", prices.get("input", 0)) + out * prices.get("output", 0)) / 1e6 * factor


def usage_entry(prices: dict, data: dict, latency: float) -> dict:
    """One call's usage in the harness's fields. Compaction calls report their tokens in usage.iterations only."""
    u = data.get("usage") or {}
    parts = [it for it in u.get("iterations") or [] if it.get("type") == "compaction"] + [u]
    inp = sum(p.get("input_tokens") or 0 for p in parts)
    read = sum(p.get("cache_read_input_tokens") or 0 for p in parts)
    write = sum(p.get("cache_creation_input_tokens") or 0 for p in parts)
    out = sum(p.get("output_tokens") or 0 for p in parts)
    entry = {"ts": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), "prompt": inp + read + write,
             "cache_hit": read, "cache_write": write, "completion": out, "latency_s": round(latency, 1),
             "cost_usd": sum(cost_usd(prices, p.get("input_tokens") or 0, p.get("cache_read_input_tokens") or 0,
                                      p.get("cache_creation_input_tokens") or 0, p.get("output_tokens") or 0)
                             for p in parts)}
    if data.get("stop_reason") not in ("end_turn", "tool_use", None):
        entry["stop_reason"] = data["stop_reason"]
    return entry


# ---------------------------------------------------------------- calls

class AnthropicCaller:
    """One provider row of kind ``anthropic``. A sync client in a worker thread (no event-loop-bound connection
    pool: the harness opens a new loop per call), the row's machine-wide slots and wall limit, resends on load."""

    def __init__(self, row, key: str, headers: dict | None = None):
        import anthropic

        self.row, self.anthropic = row, anthropic
        self.client = anthropic.Anthropic(api_key=key, base_url=row.base_url or None, timeout=row.request_wall_s,
                                          max_retries=0, default_headers=headers or None)
        # rows with compact_at use on-demand compaction (a beta); a row without it sends no beta header (a gateway
        # in front of the API may not pass betas)
        self.extra, self.betas = dict(row.extra_body), [COMPACT_BETA] if row.compact_at else []
        thinking = dict(self.extra.get("thinking") or {})
        if thinking.get("type") == "adaptive":
            # the harness trims old outputs; a thinking block replayed after an edit is dropped (not a 400)
            thinking["block_binding"] = {"prefix_mismatch_behavior": "drop_block"}
            self.extra["thinking"], self.betas = thinking, self.betas + [BINDING_BETA]

    def _body(self, messages: list[dict], tools: list[dict]) -> dict:
        system, msgs = to_messages(messages)
        mark_cache(system, msgs)
        body = {"model": self.row.model, "messages": msgs, "tools": to_tools(tools)}
        if system:
            body["system"] = system
        return body

    def _transient(self, exc: Exception) -> bool:
        a = self.anthropic
        return (isinstance(exc, (a.APIConnectionError, a.APITimeoutError))
                or (isinstance(exc, a.APIStatusError) and exc.status_code in TRANSIENT_STATUS))

    async def _send(self, body: dict, max_tokens: int, extra: dict) -> tuple[dict, float]:
        from ifc_lca.base.providers import RESEND_DELAYS_S, machine_slot

        row = self.row
        async with machine_slot(row):
            for delay in (*RESEND_DELAYS_S, None):
                t0 = time.time()
                try:
                    raw = await asyncio.to_thread(
                        self.client.beta.messages.with_raw_response.create, max_tokens=max_tokens,
                        **({"betas": self.betas} if self.betas else {}), extra_body={**self.extra, **extra}, **body)
                    return json.loads(raw.http_response.text), time.time() - t0
                except Exception as exc:  # noqa: BLE001 - classified below
                    if delay is None or not self._transient(exc):
                        raise
                    print(f"[{row.name}] {type(exc).__name__}; sending again in {delay}s", flush=True)
                await asyncio.sleep(delay * random.uniform(1.0, 1.25))

    async def call(self, messages: list[dict], tools: list[dict], tool_choice) -> tuple[NS, dict]:
        from ifc_lca.base.providers import MAX_TOKENS

        body = self._body(messages, tools)
        body["tool_choice"] = to_tool_choice(tool_choice)
        data, latency = await self._send(body, MAX_TOKENS, {})
        return to_response(data), usage_entry(self.row.prices, data, latency)

    def count(self, messages: list[dict], tools: list[dict]) -> int:
        """Prompt tokens of the conversation as it stands (free endpoint; no cache markers needed)."""
        system, msgs = to_messages(messages)
        kw = {"system": system} if system else {}
        r = self.client.beta.messages.count_tokens(model=self.row.model, messages=msgs, tools=to_tools(tools),
                                                   betas=[COMPACT_BETA], **kw)
        return r.input_tokens

    async def compact(self, messages: list[dict], tools: list[dict]) -> tuple[dict | None, dict]:
        """(the compaction block or None, usage). None when no summary came back (stop_reason says why)."""
        data, latency = await self._send(self._body(messages, tools), COMPACT_MAX_TOKENS,
                                         {"compaction": {"type": "summarize", "instructions": COMPACT_INSTRUCTIONS}})
        block = next((b for b in data.get("content") or [] if b.get("type") == "compaction"), None)
        usage = usage_entry(self.row.prices, data, latency)
        usage["compaction"] = data.get("stop_reason")
        return (block if data.get("stop_reason") == "compaction" else None), usage
