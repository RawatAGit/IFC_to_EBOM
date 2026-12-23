"""Gemini transport: your own Google key (default) or an institutional OpenAI-compatible gateway.

Route switch, one variable::

    GEMINI_ROUTE=personal   # default: Google direct with your own key, GEMINI_API_KEY
    GEMINI_ROUTE=gateway    # an institutional gateway (GEMINI_GATEWAY_* below), when requested
    GEMINI_PERSONAL_BACKEND=aistudio|vertex   # personal route only: AI Studio API (default) or Vertex AI
                                              # (Google Cloud billing, e.g. the free-trial credit)
    GOOGLE_CLOUD_PROJECT=<id>, GOOGLE_CLOUD_LOCATION=global   # vertex with your own Google login
                                              # (gcloud auth application-default login) instead of a key

Which route works right now: ``python -m ifc_lca.base.gemini_gateway`` sends one tiny request on each route and prints
ok / error, model and latency (keys never printed).

Every Gemini call site builds its client through
this module, so the whole judge/auditor/grounding tier switches transport by
setting env vars in ``.env`` — no call-site changes ever again.

Supported transports (resolution in :func:`gateway_config`):

* **OpenAI-compatible gateway (when configured)** — ``/v1/chat/completions``
  at ``GEMINI_GATEWAY_BASE_URL`` with Bearer auth.
  The genai-style call sites keep their ``client.models.generate_content``
  surface via :class:`_OpenAiCompatClient`, which translates
  ``GenerateContentConfig`` to chat-completions parameters and wraps the
  reply back into a genai-shaped response object.

* **Legacy Azure APIM gateway** — Google-style ``generateContent`` routes at
  ``GEMINI_GENERATE_CONTENT_URL`` (``Ocp-Apim-Subscription-Key`` header).

* **Google direct** — the standard google-genai SDK against
  Generative Language API with ``GEMINI_API_KEY`` / ``GOOGLE_API_KEY``.
  Unchanged legacy path when no gateway env is set.

Environment contract::

    GEMINI_GATEWAY=0                       # kill switch → Google direct
    GEMINI_GATEWAY_STYLE=openai|google     # default: openai
    GEMINI_GATEWAY_BASE_URL=https://<your-gateway>/v1
    GEMINI_GATEWAY_API_KEY=<subscription key>   # never falls back to GEMINI_API_KEY
    GEMINI_GATEWAY_MODEL=gemini-3.8-flash  # default model on the gateway
    GEMINI_TIMEOUT=120                     # per-request timeout seconds
    # legacy Google-style gateway instead:
    GEMINI_GENERATE_CONTENT_URL=https://…/v1/models/<model>:generateContent
    GEMINI_API_KEY_HEADER=Ocp-Apim-Subscription-Key

Google-Search grounding tools cannot ride the OpenAI-compatible transport;
when a caller requests them the adapter drops the tool, answers ungrounded,
and attaches a ``grounding_unavailable_on_openai_transport`` note to the
response (the same posture as the drop-to-ungrounded
retry). Run grounding-needing workloads Google-direct or on the legacy
generateContent gateway.
"""

from __future__ import annotations

import contextlib
import json
import os
import threading
import time
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any

DEFAULT_GATEWAY_MODEL = "gemini-3.8-flash"
_FALSY = {"0", "false", "no", "off"}

# Gemini-dialect schema types (uppercase) → JSON Schema (chat-completions).
_GEMINI_TYPE_MAP = {
    "OBJECT": "object",
    "ARRAY": "array",
    "STRING": "string",
    "NUMBER": "number",
    "INTEGER": "integer",
    "BOOLEAN": "boolean",
}
_THINKING_LEVEL_MAP = {
    "minimal": "low",
    "low": "low",
    "medium": "medium",
    "high": "high",
}


@dataclass(frozen=True)
class GatewayConfig:
    """One resolved gateway route."""

    style: str  # "openai" | "google"
    base_url: str
    api_key: str
    model_default: str
    header: str | None = None  # google style: subscription-key header name
    api_version: str | None = None  # google style: URL path version segment
    source: str = ""  # provenance, travels in run records


def _truthy_strict(value: str) -> bool:
    return value.strip().lower() in {"1", "true", "yes", "on"}


ROUTES = ("personal", "gateway")


def gemini_route() -> str:
    """``GEMINI_ROUTE``: ``personal`` (default, your own Google key) or ``gateway`` (an institutional gateway)."""
    route = os.environ.get("GEMINI_ROUTE", "").strip().lower() or "personal"
    if route not in ROUTES:
        raise ValueError(f"GEMINI_ROUTE={route!r}: use one of {ROUTES}")
    return route


def personal_backend() -> str:
    """``GEMINI_PERSONAL_BACKEND``: ``aistudio`` (default, Generative Language API) or ``vertex`` (Vertex AI)."""
    backend = os.environ.get("GEMINI_PERSONAL_BACKEND", "").strip().lower() or "aistudio"
    if backend not in ("aistudio", "vertex"):
        raise ValueError(f"GEMINI_PERSONAL_BACKEND={backend!r}: use aistudio or vertex")
    return backend


def _gateway_key() -> str | None:
    """The gateway's subscription key only: a personal Google key never goes to the gateway."""
    return os.environ.get("GEMINI_GATEWAY_API_KEY", "").strip() or None


def _parse_google_gateway_url(url: str) -> tuple[str, str, str | None]:
    """Split a generateContent-style URL into (base, api_version, model).

    ``https://host/v1/models/gemini-3.5-flash:generateContent`` →
    ``("https://host", "v1", "gemini-3.5-flash")``. A bare base URL without
    a version segment defaults to ``v1`` (the usual gateway layout).
    """
    base = url.split("/models/")[0]
    model: str | None = None
    if "/models/" in url:
        tail = url.split("/models/", 1)[1]
        model = tail.split(":")[0].strip() or None
    version = "v1"
    for segment in base.rstrip("/").split("/")[3:]:
        if segment.startswith("v") and segment[1:].replace("beta", "").isdigit():
            version = segment
    base = base.rstrip("/")
    # strip a trailing version segment from the base (it moves to api_version)
    if base.endswith(f"/{version}"):
        base = base[: -len(version) - 1]
    return base, version, model


def gateway_config() -> GatewayConfig | None:
    """Resolve the active gateway route, or None for Google-direct.

    Order: ``GEMINI_GATEWAY=0`` kills the gateway tier entirely. The
    OpenAI-compatible v2 route activates on ``GEMINI_GATEWAY_BASE_URL``;
    the legacy generateContent route on ``GEMINI_GENERATE_CONTENT_URL`` /
    ``GEMINI_BASE_URL``. An explicit ``GEMINI_GATEWAY_STYLE`` wins when
    both are present (default: openai — the new primary endpoint).
    """
    if os.environ.get("GEMINI_GATEWAY", "").strip().lower() in _FALSY or gemini_route() == "personal":
        return None
    key = _gateway_key()
    if not key:
        return None
    model_default = (
        os.environ.get("GEMINI_GATEWAY_MODEL", "").strip() or DEFAULT_GATEWAY_MODEL
    )
    style = os.environ.get("GEMINI_GATEWAY_STYLE", "").strip().lower()
    openai_base = os.environ.get("GEMINI_GATEWAY_BASE_URL", "").strip()
    google_url = os.environ.get("GEMINI_GENERATE_CONTENT_URL", "").strip() or (
        os.environ.get("GEMINI_BASE_URL", "").strip()
    )
    if not style:
        style = "openai" if openai_base else ("google" if google_url else "")
    if style == "openai" and openai_base:
        return GatewayConfig(
            style="openai",
            base_url=openai_base.rstrip("/"),
            api_key=key,
            model_default=model_default,
            source="env:GEMINI_GATEWAY_BASE_URL",
        )
    if style == "google" and google_url:
        base, version, url_model = _parse_google_gateway_url(google_url)
        header = (
            os.environ.get("GEMINI_API_KEY_HEADER", "").strip()
            or "Ocp-Apim-Subscription-Key"
        )
        return GatewayConfig(
            style="google",
            base_url=base,
            api_key=key,
            model_default=url_model or model_default,
            header=header,
            api_version=version,
            source="env:GEMINI_GENERATE_CONTENT_URL",
        )
    return None


def gemini_api_key() -> str | None:
    """The key the caller should authenticate with — gateway key when the
    gateway tier is active, else the Google-direct key."""
    cfg = gateway_config()
    if cfg is not None:
        return cfg.api_key
    return (
        os.environ.get("GEMINI_API_KEY", "").strip()
        or os.environ.get("GOOGLE_API_KEY", "").strip()
        or None
    )


def default_gemini_model(site_default: str) -> str:
    """Model fallback for a site's env chain: the gateway's default model
    when the gateway tier is active, else the site's own legacy default."""
    cfg = gateway_config()
    if cfg is not None:
        return os.environ.get("GEMINI_GATEWAY_MODEL", "").strip() or cfg.model_default
    return site_default


def _translate_schema(node: Any) -> Any:
    """Gemini-dialect response schema (uppercase types, ``nullable``) →
    JSON Schema for the OpenAI-compatible ``response_format``."""
    if isinstance(node, list):
        return [_translate_schema(item) for item in node]
    if not isinstance(node, dict):
        return node
    out: dict[str, Any] = {}
    raw_type = node.get("type")
    if isinstance(raw_type, str) and raw_type.upper() in _GEMINI_TYPE_MAP:
        out["type"] = _GEMINI_TYPE_MAP[raw_type.upper()]
    if node.get("nullable") and "type" in out and isinstance(out["type"], str):
        out["type"] = [out["type"], "null"]
    for key in ("description", "enum", "format", "required"):
        if key in node:
            out[key] = node[key]
    if "items" in node:
        out["items"] = _translate_schema(node["items"])
    if "properties" in node:
        # a properties map is not itself a schema node — translate each value
        out["properties"] = {
            key: _translate_schema(sub) for key, sub in node["properties"].items()
        }
    return out


def _schema_for_response_format(response_schema: Any) -> dict[str, Any] | None:
    """Accept the Gemini-dialect dict (house style) or a pydantic class."""
    if isinstance(response_schema, dict):
        return _translate_schema(response_schema)
    schema_cls = response_schema
    if isinstance(schema_cls, type) and hasattr(schema_cls, "model_json_schema"):
        try:
            return schema_cls.model_json_schema()  # best effort
        except Exception:
            return None
    return None


@dataclass
class _AdapterResponse:
    """genai-shaped response wrapper over a chat-completions reply."""

    text: str = ""
    parsed: Any = None
    usage_metadata: Any = None
    model: str | None = None
    candidates: list[Any] = field(default_factory=list)
    transport_notes: list[str] = field(default_factory=list)


class _ModelsNamespace:
    def __init__(self, owner: "_OpenAiCompatClient") -> None:
        self._owner = owner

    def generate_content(
        self, *, model: str, contents: Any, config: Any = None, **_kwargs: Any
    ) -> _AdapterResponse:
        return self._owner._generate(model, contents, config)


# Gateway envelope, process-wide: at most GEMINI_GATEWAY_CONCURRENCY
# requests in flight and GEMINI_GATEWAY_MIN_INTERVAL_S between starts.
_GATEWAY_SLOTS = threading.BoundedSemaphore(int(os.environ.get("GEMINI_GATEWAY_CONCURRENCY", "2")))
_PACE_LOCK = threading.Lock()
_LAST_START = [0.0]


@contextlib.contextmanager
def _gateway_turn():
    with _GATEWAY_SLOTS:
        with _PACE_LOCK:
            interval = float(os.environ.get("GEMINI_GATEWAY_MIN_INTERVAL_S", "1.0"))
            wait = _LAST_START[0] + interval - time.monotonic()
            if wait > 0:
                time.sleep(wait)
            _LAST_START[0] = time.monotonic()
        yield


class _OpenAiCompatClient:
    """Speaks the google-genai surface over an OpenAI-compatible endpoint.

    ``client.models.generate_content(model=…, contents=<str>,
    config=types.GenerateContentConfig(…))`` is translated to one
    ``chat.completions.create`` call; the reply is wrapped into an object
    with ``.text`` / ``.parsed`` / ``.usage_metadata`` /
    ``.candidates[0].grounding_metadata`` so the house genai call sites work
    unchanged. ``openai_client=`` is the injection seam for hermetic tests.
    """

    def __init__(self, cfg: GatewayConfig, *, openai_client: Any = None) -> None:
        self.cfg = cfg
        self._client = openai_client
        self.models = _ModelsNamespace(self)

    def _openai(self) -> Any:
        if self._client is None:
            from openai import OpenAI

            timeout = float(os.environ.get("GEMINI_TIMEOUT", "120") or 120)
            self._client = OpenAI(
                base_url=self.cfg.base_url,
                api_key=self.cfg.api_key,
                timeout=timeout,
                max_retries=2,
            )
        return self._client

    def _generate(self, model: str, contents: Any, config: Any) -> _AdapterResponse:
        notes: list[str] = []

        def field_of(name: str) -> Any:
            if isinstance(config, dict):
                return config.get(name)
            return getattr(config, name, None)

        messages: list[dict[str, str]] = []
        system_instruction = field_of("system_instruction")
        if system_instruction:
            if not isinstance(system_instruction, str):
                system_instruction = json.dumps(system_instruction, ensure_ascii=False)
            messages.append({"role": "system", "content": system_instruction})
        if isinstance(contents, str):
            user_text = contents
        else:  # tolerate genai Content dicts — join their text parts
            parts = []
            items = contents if isinstance(contents, list) else [contents]
            for item in items:
                if isinstance(item, dict):
                    parts.append(
                        "".join(
                            str(p.get("text", ""))
                            for p in item.get("parts", [])
                            if isinstance(p, dict)
                        )
                    )
                else:
                    parts.append(str(getattr(item, "text", "") or ""))
            user_text = "\n".join(p for p in parts if p)
        messages.append({"role": "user", "content": user_text})

        params: dict[str, Any] = {"model": model, "messages": messages}
        temperature = field_of("temperature")
        if temperature is not None:
            params["temperature"] = temperature
        max_output_tokens = field_of("max_output_tokens")
        if max_output_tokens:
            params["max_tokens"] = int(max_output_tokens)
        thinking = field_of("thinking_config")
        thinking_raw = getattr(thinking, "thinking_level", None)
        thinking_level = str(
            getattr(thinking_raw, "value", thinking_raw) or ""
        ).lower()
        if thinking_level in _THINKING_LEVEL_MAP:
            params["reasoning_effort"] = _THINKING_LEVEL_MAP[thinking_level]
        response_format: dict[str, Any] | None = None
        response_schema = field_of("response_schema")
        wants_json = (
            str(field_of("response_mime_type") or "") == "application/json"
            or response_schema is not None
        )
        if response_schema is not None:
            schema = _schema_for_response_format(response_schema)
            if schema is not None:
                response_format = {
                    "type": "json_schema",
                    "json_schema": {"name": "response", "schema": schema, "strict": False},
                }
        elif wants_json:
            response_format = {"type": "json_object"}
        if response_format is not None:
            params["response_format"] = response_format
        tools = field_of("tools")
        if tools:
            notes.append(
                f"grounding_unavailable_on_openai_transport:{model}"
            )

        response = self._create_with_param_fallbacks(params, notes)
        return self._wrap(
            response,
            model=model,
            parsed_requested=bool(response_format),
            response_schema=response_schema,
            notes=notes,
        )

    def _create_with_param_fallbacks(
        self, params: dict[str, Any], notes: list[str]
    ) -> Any:
        """One chat-completions call; on a 400 naming an unsupported kwarg,
        drop it once and retry (reasoning_effort / max_tokens dialects)."""
        with _gateway_turn():
            return self._create_unpaced(params, notes)

    def _create_unpaced(self, params: dict[str, Any], notes: list[str]) -> Any:
        try:
            return self._openai().chat.completions.create(**params)
        except Exception as exc:  # noqa: BLE001 — inspect message, maybe retry
            message = str(exc).lower()
            if "reasoning" in message and "reasoning_effort" in params:
                params = {k: v for k, v in params.items() if k != "reasoning_effort"}
                notes.append("dropped_reasoning_effort_after_400")
                return self._openai().chat.completions.create(**params)
            if "max_tokens" in message and "max_tokens" in params:
                params["max_completion_tokens"] = params.pop("max_tokens")
                notes.append("switched_to_max_completion_tokens_after_400")
                return self._openai().chat.completions.create(**params)
            raise

    def _wrap(
        self,
        response: Any,
        *,
        model: str,
        parsed_requested: bool,
        response_schema: Any,
        notes: list[str],
    ) -> _AdapterResponse:
        choice = (getattr(response, "choices", None) or [None])[0]
        message = getattr(choice, "message", None)
        content = str(getattr(message, "content", "") or "")
        usage = getattr(response, "usage", None)
        details = getattr(usage, "completion_tokens_details", None)
        usage_metadata = SimpleNamespace(
            prompt_token_count=getattr(usage, "prompt_tokens", None),
            candidates_token_count=getattr(usage, "completion_tokens", None),
            thoughts_token_count=getattr(details, "reasoning_tokens", None),
        )
        parsed: Any = None
        if parsed_requested and content.strip():
            try:
                parsed = json.loads(content)
            except json.JSONDecodeError:
                parsed = None
            if parsed is not None and isinstance(response_schema, type) and hasattr(
                response_schema, "model_validate"
            ):
                try:
                    parsed = response_schema.model_validate(parsed)
                except Exception:  # noqa: BLE001 — keep the raw dict
                    pass
        finish_reason = str(getattr(choice, "finish_reason", "") or "")
        return _AdapterResponse(
            text=content,
            parsed=parsed,
            usage_metadata=usage_metadata,
            model=getattr(response, "model", model),
            candidates=[
                SimpleNamespace(
                    grounding_metadata=None, content=None, finish_reason=finish_reason
                )
            ],
            transport_notes=notes,
        )


def build_genai_client() -> Any:
    """The one Gemini client factory for every genai-style call site.

    * gateway style ``openai`` → :class:`_OpenAiCompatClient` (genai surface
      over chat/completions);
    * gateway style ``google`` → google-genai ``Client`` with gateway
      ``http_options`` (base URL + api version + subscription-key header);
    * no gateway → google-genai ``Client`` against Google's API.

    Raises ``RuntimeError`` when no credential is configured anywhere —
    call sites already surface that fail-visibly.
    """
    cfg = gateway_config()
    if cfg is not None and cfg.style == "openai":
        return _OpenAiCompatClient(cfg)
    if cfg is not None:  # google-style generateContent gateway
        from google import genai
        from google.genai import types

        return genai.Client(
            api_key=cfg.api_key,
            http_options=types.HttpOptions(
                base_url=cfg.base_url,
                api_version=cfg.api_version or "v1",
                headers={(cfg.header or "Ocp-Apim-Subscription-Key"): cfg.api_key},
            ),
        )
    project = os.environ.get("GOOGLE_CLOUD_PROJECT", "").strip()
    if personal_backend() == "vertex" and project:  # Application Default Credentials: no key (org policies
        from google import genai                     # may forbid service-account-bound keys)

        return genai.Client(vertexai=True, project=project,
                            location=os.environ.get("GOOGLE_CLOUD_LOCATION", "").strip() or "global")
    api_key = (
        os.environ.get("GEMINI_API_KEY", "").strip()
        or os.environ.get("GOOGLE_API_KEY", "").strip()
    )
    if not api_key:
        raise RuntimeError(
            "no GEMINI_API_KEY / GOOGLE_API_KEY configured (and no gateway: "
            "set GEMINI_GATEWAY_BASE_URL + GEMINI_GATEWAY_API_KEY)"
        )
    from google import genai

    return genai.Client(api_key=api_key, vertexai=personal_backend() == "vertex")


def build_pydantic_gemini_model(model_name: str | None = None) -> tuple[Any, dict[str, Any]] | None:
    """Pydantic-ai model for the judge/auditor tier on the active transport.

    Returns ``(model, provenance_info)`` for gateway transports, or ``None``
    when Google-direct applies (the caller builds its legacy GoogleModel and
    keeps its own credentials-missing semantics).
    """
    cfg = gateway_config()
    if cfg is None:
        return None
    name = (model_name or cfg.model_default).strip()
    if cfg.style == "openai":
        from pydantic_ai.models.openai import OpenAIChatModel
        from pydantic_ai.providers.openai import OpenAIProvider

        return OpenAIChatModel(
            name, provider=OpenAIProvider(base_url=cfg.base_url, api_key=cfg.api_key)
        ), {
            "api": "openai-compat-gateway",
            "model": name,
            "provider_lock_transport": "gateway:openai",
        }
    from google import genai
    from google.genai import types
    from pydantic_ai.models.google import GoogleModel
    from pydantic_ai.providers.google import GoogleProvider

    client = genai.Client(
        api_key=cfg.api_key,
        http_options=types.HttpOptions(
            base_url=cfg.base_url,
            api_version=cfg.api_version or "v1",
            headers={(cfg.header or "Ocp-Apim-Subscription-Key"): cfg.api_key},
        ),
    )
    return GoogleModel(name, provider=GoogleProvider(client=client)), {
        "api": "gemini",
        "model": name,
        "provider_lock_transport": "gateway:generateContent",
    }


def describe_transport() -> dict[str, Any]:
    """Provenance record for run artifacts (never includes the key)."""
    cfg = gateway_config()
    if cfg is None:
        auth = "login" if personal_backend() == "vertex" and os.environ.get("GOOGLE_CLOUD_PROJECT", "").strip() else "key"
        return {"route": gemini_route(), "transport": f"google-direct:{personal_backend()}", "auth": auth}
    return {
        "route": gemini_route(),
        "transport": f"gateway:{cfg.style}",
        "base_url": cfg.base_url,
        "model_default": cfg.model_default,
        "source": cfg.source,
    }


def check_routes(model: str = DEFAULT_GATEWAY_MODEL) -> list[dict[str, Any]]:
    """One tiny request on each route; returns ok/error, transport, model and latency per route (no keys)."""
    out = []
    saved = {k: os.environ.get(k) for k in ("GEMINI_ROUTE", "GEMINI_PERSONAL_BACKEND")}
    try:
        for route, backend in (("personal", "aistudio"), ("personal", "vertex"), ("gateway", "")):
            os.environ["GEMINI_ROUTE"], os.environ["GEMINI_PERSONAL_BACKEND"] = route, backend or "aistudio"
            row: dict[str, Any] = {"route": route, **describe_transport(), "model": model}
            t0 = time.time()
            try:
                client = build_genai_client()  # held: a google-genai client closes when it is collected
                reply = client.models.generate_content(model=model, contents="Reply with the word OK.")
                row.update(ok=True, reply=(reply.text or "").strip()[:40])
            except Exception as exc:  # noqa: BLE001 - reported, not raised
                row.update(ok=False, error=f"{type(exc).__name__}: {exc}"[:300])
            row["latency_s"] = round(time.time() - t0, 1)
            out.append(row)
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    return out


if __name__ == "__main__":
    import sys

    from dotenv import load_dotenv

    load_dotenv()
    print(f"active route: {gemini_route()}")
    for r in check_routes(sys.argv[1] if len(sys.argv) > 1 else DEFAULT_GATEWAY_MODEL):
        print(json.dumps(r, ensure_ascii=False))
