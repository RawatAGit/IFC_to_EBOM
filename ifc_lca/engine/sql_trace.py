"""Read-only, feature-id-dynamic inspection tools.

Every call is traced with a stable query_id. Tools never consult a
feature policy: a field marked suppress_for_now remains fully inspectable.
The SQL tool opens a fresh read-only connection to the source DuckDB and
is attached only to the policy judge, never to horizontal scouts or the
synthesizer.

Horizontal scouts expose only ``inspect_more`` — pagination over the
values omitted from the initial scout preview (30 frequent + 10
distributed examples, or the full list when it already fitted).
The older triad (``profile_features``, ``correlate_features``,
``sample_elements``) remains available to reviewer roles.
"""

from __future__ import annotations

import json
import re
import threading
import time
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

from ifc_lca.base.duckdb_engine import connect_four_tables
from ifc_lca.base.models import FeatureData, FeatureValue
from ifc_lca.engine.evidence_pack import SCOUT_VALUE_CAP, format_inspect_values, scout_omitted_values

_ABSENT = FeatureValue(state="absent", value=None, display_value="ABSENT")
# Complete exact value cap: compound layer recipes must survive unclipped.
_RAW_SAMPLE_CAP = 4000
# Frequency/pair/row caps: top values, contingency pairs, and sampled row
# values stay short enough to keep batch payloads bounded.
_FREQ_DISPLAY_CAP = 300
_MAX_FEATURES_PER_CALL = 8
_MAX_TOP_K = 50
_MAX_EXAMPLES = 10
_CORRELATION_SAMPLES = 3
_MAX_ELEMENT_LIMIT = 20
_MAX_SQL_ROWS = 100
_MAX_RESULT_CHARS = 12000
_INSPECT_MORE_MAX_LIMIT = 50
_SQL_OK = re.compile(
    r"^\s*(WITH|SELECT|SHOW|DESCRIBE|DESC|EXPLAIN|PRAGMA|SUMMARIZE)\b",
    re.IGNORECASE | re.DOTALL,
)
_SQL_WRITE = re.compile(
    r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|REPLACE|COPY|ATTACH|DETACH|"
    r"TRUNCATE|GRANT|CALL|INSTALL|LOAD)\b",
    re.IGNORECASE,
)


@dataclass
class ToolBudget:
    """Workflow-level per-agent tool budget (a process guard, not semantic).

    Counts every individual tool call, refuses further calls past
    ``tool_calls_limit`` with a finalize-now guidance payload, and keeps a
    separate smaller cap for the last-resort raw SQL tool. Refusals are
    recorded so telemetry can distinguish salvaged agents from normal ones.
    """

    tool_calls_limit: int | None = None
    raw_sql_limit: int | None = None
    tool_calls_used: int = 0
    raw_sql_calls_used: int = 0
    refused: int = 0
    tool_counts: Counter = field(default_factory=Counter)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def consume(self, tool: str) -> dict[str, Any] | None:
        """Account one attempted call; return a refusal payload or None."""
        with self._lock:
            if tool == "execute_readonly_sql" and self.raw_sql_limit is not None:
                if self.raw_sql_calls_used >= self.raw_sql_limit:
                    self.refused += 1
                    return {
                        "error": "raw_sql_budget_exhausted",
                        "raw_sql_calls_used": self.raw_sql_calls_used,
                        "raw_sql_limit": self.raw_sql_limit,
                        "guidance": (
                            "Raw SQL is a last-resort diagnostic and its small "
                            "budget is spent. Finish from the evidence already "
                            "collected."
                        ),
                    }
            if self.tool_calls_limit is not None and self.tool_calls_used >= self.tool_calls_limit:
                self.refused += 1
                return {
                    "error": "tool_call_budget_exhausted",
                    "tool_calls_used": self.tool_calls_used,
                    "tool_calls_limit": self.tool_calls_limit,
                    "guidance": (
                        "Tool budget exhausted. Stop requesting tools and "
                        "produce your final report from the evidence already "
                        "collected, preserving uncertainty."
                    ),
                }
            self.tool_counts[tool] += 1
            self.tool_calls_used += 1
            if tool == "execute_readonly_sql":
                self.raw_sql_calls_used += 1
            return None

    def stats(self) -> dict[str, Any]:
        with self._lock:
            return {
                "tool_calls_used": self.tool_calls_used,
                "tool_calls_limit": self.tool_calls_limit,
                "tool_counts": dict(self.tool_counts),
                "raw_sql_calls_used": self.raw_sql_calls_used,
                "raw_sql_limit": self.raw_sql_limit,
                "refused": self.refused,
            }


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _clip(value: Any, cap: int) -> str:
    text = str(value)
    return text if len(text) <= cap else text[: cap - 1] + "…"


def _jsonable(value: Any) -> Any:
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    return str(value)


def _bound(payload: Any) -> Any:
    raw = json.dumps(_jsonable(payload), ensure_ascii=False)
    if len(raw) <= _MAX_RESULT_CHARS:
        return payload
    return {
        "truncated": True,
        "original_chars": len(raw),
        "preview": raw[:_MAX_RESULT_CHARS],
    }


class ToolTrace:
    """Thread-safe JSONL of every tool call in a run."""

    def __init__(self, path: Path | None = None, *, reset: bool = True):
        self.path = path
        self.records: list[dict[str, Any]] = []
        self._lock = threading.Lock()
        self._counter = 0
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            if reset or not path.exists():
                path.write_text("", encoding="utf-8")
            else:
                existing = [
                    line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
                ]
                self._counter = len(existing)
                for line in existing:
                    try:
                        self.records.append(json.loads(line))
                    except json.JSONDecodeError:
                        continue

    def next_id(self) -> str:
        with self._lock:
            self._counter += 1
            return f"q{self._counter:04d}"

    def record(self, row: dict[str, Any]) -> None:
        with self._lock:
            self.records.append(row)
            if self.path is not None:
                with open(self.path, "a", encoding="utf-8") as handle:
                    handle.write(json.dumps(row, ensure_ascii=False) + "\n")


class FeatureInspector:
    """Feature-id-addressable read-only view over one FeatureData matrix."""

    def __init__(
        self,
        data: FeatureData,
        *,
        tracer: ToolTrace | None = None,
        role: str = "unscoped",
        budget: ToolBudget | None = None,
        allowed_feature_ids: set[str] | None = None,
    ):
        self.data = data
        self.tracer = tracer or ToolTrace()
        self.role = role
        self.budget = budget
        self.allowed_feature_ids = allowed_feature_ids

    def bind(
        self,
        role: str,
        budget: ToolBudget | None = None,
        allowed_feature_ids: set[str] | None = None,
    ) -> "FeatureInspector":
        clone = FeatureInspector(
            self.data,
            tracer=self.tracer,
            role=role,
            budget=budget if budget is not None else self.budget,
            allowed_feature_ids=(
                allowed_feature_ids
                if allowed_feature_ids is not None
                else self.allowed_feature_ids
            ),
        )
        return clone

    def _call(self, tool: str, arguments: dict[str, Any], fn) -> dict[str, Any]:
        query_id = self.tracer.next_id()
        started = time.perf_counter()
        if self.budget is not None:
            refusal = self.budget.consume(tool)
            if refusal is not None:
                row = {
                    "query_id": query_id,
                    "ts": _utc_now(),
                    "role": self.role,
                    "tool": tool,
                    "arguments": _jsonable(arguments),
                    "result": refusal,
                    "elapsed_ms": 0,
                    "budget_refusal": True,
                }
                self.tracer.record(row)
                return {"query_id": query_id, **refusal}
        try:
            result = fn()
        except Exception as exc:  # noqa: BLE001 - surface to the agent, keep the trace
            result = {"error": f"{type(exc).__name__}: {exc}"[:400]}
        payload = _bound(result)
        row = {
            "query_id": query_id,
            "ts": _utc_now(),
            "role": self.role,
            "tool": tool,
            "arguments": _jsonable(arguments),
            "result": payload,
            "elapsed_ms": int(round(1000 * (time.perf_counter() - started))),
        }
        self.tracer.record(row)
        if isinstance(payload, dict):
            return {"query_id": query_id, **payload}
        return {"query_id": query_id, "result": payload}

    def _require_feature(self, feature_id: str) -> dict[str, Any] | None:
        if feature_id not in self.data.values:
            return {"error": "unknown_feature", "feature_id": feature_id}
        return None

    # ------------------------------------------------------------------
    # Scout tool: paginate values omitted from the initial scout preview.
    # Offset 0 is the start of the omitted-value list, not the original
    # ranked distribution.
    # ------------------------------------------------------------------

    def inspect_more(
        self,
        feature_id: str,
        offset: int = 0,
        limit: int = 50,
    ) -> dict[str, Any]:
        """Return distinct values that were not in the initial scout payload.

        Read-only, deterministic, no filters or classification. Restricted
        to assigned features when the inspector was bound with an
        assignment set. Offset 0 starts at the first omitted value.
        """
        offset_i = max(0, int(offset))
        limit_i = max(1, min(int(limit), _INSPECT_MORE_MAX_LIMIT))

        def _run() -> dict[str, Any]:
            error = self._require_feature(feature_id)
            if error:
                return error
            if (
                self.allowed_feature_ids is not None
                and feature_id not in self.allowed_feature_ids
            ):
                return {"error": "feature_not_assigned", "feature_id": feature_id}
            omitted = scout_omitted_values(self.data, feature_id)
            if not omitted:
                return {
                    "feature_id": feature_id,
                    "offset": offset_i,
                    "returned": 0,
                    "has_more": False,
                    "next_offset": offset_i,
                    "values": [],
                    "message": (
                        "All distinct values were supplied in the initial evidence."
                    ),
                }
            values = format_inspect_values(
                omitted,
                offset=offset_i,
                limit=limit_i,
                cap=SCOUT_VALUE_CAP,
            )
            next_offset = offset_i + len(values)
            return {
                "feature_id": feature_id,
                "offset": offset_i,
                "returned": len(values),
                "has_more": next_offset < len(omitted),
                "next_offset": next_offset,
                "values": values,
            }

        return self._call(
            "inspect_more",
            {"feature_id": feature_id, "offset": offset_i, "limit": limit_i},
            _run,
        )

    # ------------------------------------------------------------------
    # Reviewer tool 1: batch univariate profiler.
    # ------------------------------------------------------------------

    def profile_features(
        self,
        feature_ids: Sequence[str],
        top_k: int = 10,
        max_examples: int = 5,
    ) -> dict[str, Any]:
        """Coverage, cardinality, top-value frequencies, and raw samples
        for 1–8 features in one bounded payload."""
        wanted = list(feature_ids)[:_MAX_FEATURES_PER_CALL]
        k = max(1, min(int(top_k), _MAX_TOP_K))
        n_examples = max(1, min(int(max_examples), _MAX_EXAMPLES))

        def _run() -> dict[str, Any]:
            n_total = len(self.data.members)
            profiles: dict[str, Any] = {}
            for feature_id in wanted:
                if feature_id not in self.data.values:
                    profiles[feature_id] = {
                        "error": "unknown_feature",
                        "feature_id": feature_id,
                    }
                    continue
                values = self.data.values[feature_id]
                counts: Counter[str] = Counter()
                n_observed = 0
                for member in self.data.members:
                    value = values.get(member, _ABSENT)
                    if value.state in ("observed", "multi"):
                        n_observed += 1
                        counts[value.display_value] += 1
                top_values = [
                    {
                        "value": _clip(display, _FREQ_DISPLAY_CAP),
                        "count": count,
                        "pct": (
                            round(100.0 * count / n_observed, 2) if n_observed else 0.0
                        ),
                    }
                    for display, count in counts.most_common(k)
                ]
                samples: list[str] = []
                seen: set[str] = set()
                for member in self.data.members:
                    value = values.get(member, _ABSENT)
                    if value.state not in ("observed", "multi"):
                        continue
                    if value.display_value in seen:
                        continue
                    seen.add(value.display_value)
                    samples.append(_clip(value.display_value, _RAW_SAMPLE_CAP))
                    if len(samples) >= n_examples:
                        break
                profiles[feature_id] = {
                    "coverage_pct": (
                        round(100.0 * n_observed / n_total, 2) if n_total else 0.0
                    ),
                    "n_observed": n_observed,
                    "n_total": n_total,
                    "distinct_cardinality": len(counts),
                    "top_value_frequencies": top_values,
                    "raw_samples": samples,
                }
            return {
                "n_requested": len(list(feature_ids)),
                "n_profiled": sum(
                    1 for entry in profiles.values() if "error" not in entry
                ),
                "max_features_per_call": _MAX_FEATURES_PER_CALL,
                "profiles": profiles,
            }

        return self._call(
            "profile_features",
            {"feature_ids": wanted, "top_k": k, "max_examples": n_examples},
            _run,
        )

    # ------------------------------------------------------------------
    # Tool 2: bivariate correlator. One call answers duplicate proof,
    # bijection (translation mirror), hierarchy (one-to-many), or
    # disjoint channels, with the contingency evidence to cite.
    # ------------------------------------------------------------------

    def correlate_features(
        self,
        feature_id_a: str,
        feature_id_b: str,
        top_k: int = 10,
    ) -> dict[str, Any]:
        """Joint coverage, contingency pairs, and a deterministic
        relationship classification between exactly two features."""
        k = max(1, min(int(top_k), _MAX_TOP_K))

        def _run() -> dict[str, Any]:
            for feature_id in (feature_id_a, feature_id_b):
                error = self._require_feature(feature_id)
                if error:
                    return error
            values_a = self.data.values[feature_id_a]
            values_b = self.data.values[feature_id_b]
            n_both = n_a_only = n_b_only = n_neither = 0
            differing_members = 0
            pairs: Counter[tuple[str, str]] = Counter()
            agreeing: list[str] = []
            differing: list[dict[str, Any]] = []
            for member in self.data.members:
                value_a = values_a.get(member, _ABSENT)
                value_b = values_b.get(member, _ABSENT)
                observed_a = value_a.state in ("observed", "multi")
                observed_b = value_b.state in ("observed", "multi")
                if observed_a and observed_b:
                    n_both += 1
                    pairs[(value_a.display_value, value_b.display_value)] += 1
                    if value_a.display_value == value_b.display_value:
                        if len(agreeing) < _CORRELATION_SAMPLES:
                            agreeing.append(
                                f"{member}: "
                                f"'{_clip(value_a.display_value, _FREQ_DISPLAY_CAP)}'"
                            )
                    else:
                        differing_members += 1
                        if len(differing) < _CORRELATION_SAMPLES:
                            differing.append(
                                {
                                    "member": member,
                                    "val_a": _clip(
                                        value_a.display_value, _FREQ_DISPLAY_CAP
                                    ),
                                    "val_b": _clip(
                                        value_b.display_value, _FREQ_DISPLAY_CAP
                                    ),
                                }
                            )
                elif observed_a:
                    n_a_only += 1
                elif observed_b:
                    n_b_only += 1
                else:
                    n_neither += 1
            # Relationship classification over the co-observed pairs:
            # - never co-observed -> no mapping can be established;
            # - identical values with complete joint coverage -> exact
            #   duplicate (checked before bijection: identity is also
            #   bijective);
            # - unique pairing in both directions -> one-to-one mirror
            #   (e.g. a translation table), possibly on partial coverage;
            # - anything else -> at least one side maps to many values.
            values_of_a: dict[str, set[str]] = {}
            values_of_b: dict[str, set[str]] = {}
            for value_a, value_b in pairs:
                values_of_a.setdefault(value_a, set()).add(value_b)
                values_of_b.setdefault(value_b, set()).add(value_a)
            bijective = all(
                len(targets) == 1 for targets in values_of_a.values()
            ) and all(len(targets) == 1 for targets in values_of_b.values())
            if n_both == 0:
                relationship = "distinct_overlapping_channels"
            elif (
                differing_members == 0
                and n_a_only == 0
                and n_b_only == 0
                and n_neither == 0
            ):
                relationship = "exact_duplicate_100pct"
            elif bijective:
                relationship = "one_to_one_bijection"
            else:
                relationship = "one_to_many_or_many_to_many"
            top_pairs = [
                {
                    "val_a": _clip(a, _FREQ_DISPLAY_CAP),
                    "val_b": _clip(b, _FREQ_DISPLAY_CAP),
                    "count": count,
                    "pct": round(100.0 * count / n_both, 2) if n_both else 0.0,
                }
                for (a, b), count in pairs.most_common(k)
            ]
            return {
                "feature_id_a": feature_id_a,
                "feature_id_b": feature_id_b,
                "relationship_classification": relationship,
                "joint_coverage": {
                    "both_observed": n_both,
                    "a_only": n_a_only,
                    "b_only": n_b_only,
                    "neither": n_neither,
                },
                "n_unique_pairs": len(pairs),
                "top_contingency_pairs": top_pairs,
                "agreeing_samples": agreeing,
                "differing_samples": differing,
                "note": (
                    "Neutral overlap facts only. This correlation does not "
                    "state which field is authoritative or more relevant."
                ),
            }

        return self._call(
            "correlate_features",
            {"feature_id_a": feature_id_a, "feature_id_b": feature_id_b, "top_k": k},
            _run,
        )

    # ------------------------------------------------------------------
    # Tool 3: cohesive row sampler. Shows requested columns side by side
    # on real physical elements, with optional equality filters.
    # ------------------------------------------------------------------

    def sample_elements(
        self,
        feature_ids: Sequence[str],
        where: Mapping[str, Any] | None = None,
        limit: int = 5,
    ) -> dict[str, Any]:
        """Multi-column rows for actual elements; ``where`` filters by
        display-value equality (a list means membership)."""
        wanted = list(feature_ids)[:_MAX_FEATURES_PER_CALL]
        filters = dict(where or {})
        cap = max(1, min(int(limit), _MAX_ELEMENT_LIMIT))

        def _matches(member: str) -> bool:
            for feature_id, expected in filters.items():
                value = self.data.values.get(feature_id, {}).get(member, _ABSENT)
                display = value.display_value
                if isinstance(expected, (list, tuple, set)):
                    if display not in {str(item) for item in expected}:
                        return False
                elif display != str(expected):
                    return False
            return True

        def _run() -> dict[str, Any]:
            for feature_id in wanted + list(filters):
                error = self._require_feature(feature_id)
                if error:
                    return error
            elements: list[dict[str, Any]] = []
            for member in self.data.members:
                if not _matches(member):
                    continue
                values = {
                    feature_id: _clip(
                        self.data.values[feature_id].get(member, _ABSENT).display_value,
                        _FREQ_DISPLAY_CAP,
                    )
                    for feature_id in wanted
                }
                elements.append({"member": member, "values": values})
                if len(elements) >= cap:
                    break
            return {
                "n_matched": len(elements),
                "limit": cap,
                "filters": _jsonable(filters),
                "elements": elements,
            }

        return self._call(
            "sample_elements",
            {"feature_ids": wanted, "where": _jsonable(filters), "limit": cap},
            _run,
        )

    # ------------------------------------------------------------------
    # Raw SQL: last-resort diagnostic, attached only to the policy judge
    # — never to horizontal scouts or the synthesizer.
    # ------------------------------------------------------------------

    def execute_readonly_sql(self, sql: str) -> dict[str, Any]:
        statement = sql.strip().rstrip(";")

        def _run() -> dict[str, Any]:
            if not statement:
                return {"error": "empty_sql"}
            if not _SQL_OK.match(statement) or _SQL_WRITE.search(statement):
                return {
                    "error": "sql_not_readonly",
                    "detail": "only read-only SELECT/WITH/SHOW/DESCRIBE/EXPLAIN/PRAGMA are allowed",
                }
            connection = connect_four_tables(self.data.source_db, read_only=True)
            try:
                cursor = connection.execute(statement)
                description = cursor.description or []
                columns = [col[0] for col in description]
                fetched = cursor.fetchmany(_MAX_SQL_ROWS + 1)
                truncated = len(fetched) > _MAX_SQL_ROWS
                rows = fetched[:_MAX_SQL_ROWS]
                return {
                    "columns": columns,
                    "n_rows": len(rows),
                    "truncated": truncated,
                    "rows": [_jsonable(list(row)) for row in rows],
                    "sql": statement,
                }
            finally:
                connection.close()

        return self._call("execute_readonly_sql", {"sql": statement}, _run)
