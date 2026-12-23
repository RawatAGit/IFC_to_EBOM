"""Call timeout, retries, and per-call logging for horizontal agents."""

from __future__ import annotations

import json
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from ifc_lca.base.llm_transport import current_usage_scope, run_with_scope


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class CallLog:
    def __init__(self, path: Path | None = None):
        self.path = path
        self.rows: list[dict[str, Any]] = []
        self._lock = threading.Lock()
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)

    def record(self, row: dict[str, Any]) -> None:
        payload = dict(row)
        payload.setdefault("logged_at", utc_now())
        with self._lock:
            self.rows.append(payload)
            if self.path is not None:
                with open(self.path, "a", encoding="utf-8") as handle:
                    handle.write(json.dumps(payload, ensure_ascii=False) + "\n")


def run_with_timeout(run_fn: Callable[[], Any], label: str, timeout_seconds: int) -> Any:
    result_box: list[Any] = []
    error_box: list[BaseException] = []
    scope = current_usage_scope()

    def _work() -> None:
        try:
            result_box.append(run_with_scope(scope, run_fn))
        except BaseException as exc:  # noqa: BLE001 - re-raised below
            error_box.append(exc)

    worker = threading.Thread(target=_work, daemon=True, name=f"t6-{label}")
    worker.start()
    worker.join(timeout=timeout_seconds)
    if worker.is_alive():
        raise TimeoutError(f"{label} exceeded {timeout_seconds}s timeout")
    if error_box:
        raise error_box[0]
    return result_box[0]


def call_with_retries(
    call_fn: Callable[[], Any],
    *,
    attempts: int = 3,
    sleep_s: float = 8.0,
    no_retry: tuple[type[BaseException], ...] = (),
) -> tuple[Any, int]:
    """Retry transient failures. ``no_retry`` exception types raise at once.

    Budget-exhaustion errors (pydantic-ai ``UsageLimitExceeded``) must not
    be retried: the agent already spent its budget, and the caller has a
    dedicated salvage path for that case.
    """
    last_exc: BaseException | None = None
    for attempt in range(attempts):
        if attempt:
            time.sleep(sleep_s)
        try:
            return call_fn(), attempt
        except no_retry:
            raise
        except Exception as exc:  # noqa: BLE001 - retried, then raised
            last_exc = exc
    assert last_exc is not None
    raise last_exc


def sanitize_prompt_payload(payload: Any) -> Any:
    """Strip source-file identifiers from a prompt payload.

    The model should judge fields from their values, not from the IFC
    filename or database path they came from.
    """
    source_keys = {"source_ifc_name", "source_db", "database", "source_ifc"}
    if isinstance(payload, dict):
        return {
            key: ("[redacted]" if key in source_keys else sanitize_prompt_payload(value))
            for key, value in payload.items()
        }
    if isinstance(payload, list):
        return [sanitize_prompt_payload(item) for item in payload]
    return payload
