"""Neutral compact Feature Evidence Packs and role-specific statistics.

Python calculates coverage, distinct counts, and frequency-ranked values.
Agents interpret meaning. No semantic labels ("noise", "identity",
"quantity", "material") are attached here.

Two views share one ranked distribution:
- Master Planner: at most 20 values (all, or 15 frequent + 5 additional).
- Feature Scout: at most 40 values (all, or 30 frequent + 10 additional).

Long values are preserved up to a display cap; clipping is marked only
on the clipped entry via ``truncated``.
"""

from __future__ import annotations

from collections import Counter
from typing import Any, Sequence

from pydantic import BaseModel, ConfigDict

from ifc_lca.base.models import FeatureData, FeatureValue

_ABSENT = FeatureValue(state="absent", value=None, display_value="ABSENT")
DEFAULT_TOP_K = 8
DEFAULT_MAX_RAW_EXAMPLES = 5
DEFAULT_RAW_CHAR_CAP = 800
_PACK_DISPLAY_CAP = 120

PLANNER_MAX_VALUES = 20
PLANNER_FREQUENT = 15
PLANNER_ADDITIONAL = 5
PLANNER_VALUE_CAP = 200

SCOUT_MAX_VALUES = 40
SCOUT_FREQUENT = 30
SCOUT_ADDITIONAL = 10
SCOUT_VALUE_CAP = 400


class PackTopValue(BaseModel):
    model_config = ConfigDict(extra="forbid")

    display: str
    count: int
    pct: float


class PackRawExample(BaseModel):
    model_config = ConfigDict(extra="forbid")

    member: str
    state: str
    value_kind: str | None = None
    value: str
    truncated: bool


class FeatureEvidencePack(BaseModel):
    model_config = ConfigDict(extra="forbid")

    feature_id: str
    origin_kinds: list[str]
    source_paths: list[list[str]]
    coverage: float
    n_members: int
    n_observed: int
    n_missing: int
    n_distinct: int
    scalar_or_structured: str
    top_values: list[PackTopValue]
    raw_examples: list[PackRawExample]
    note: str = (
        "Facts only. Top-value displays may be clipped for compactness; "
        "raw examples carry the exact value up to a generous cap, and full "
        "values remain retrievable through the inspection tools."
    )


def _clip(text: str, cap: int) -> tuple[str, bool]:
    if len(text) <= cap:
        return text, False
    return text[:cap], True


def _value_kind(value: FeatureValue) -> str | None:
    payload = value.value if isinstance(value.value, dict) else {}
    kind = payload.get("kind")
    return str(kind) if isinstance(kind, str) and kind else value.state


def _is_structured(value: FeatureValue) -> bool:
    payload = value.value if isinstance(value.value, dict) else {}
    return payload.get("structured") is not None


def _origin_index(data: FeatureData) -> dict[str, dict[str, Any]]:
    index: dict[str, dict[str, Any]] = {}
    for observation in data.observations:
        slot = index.setdefault(
            observation.feature_id,
            {"origin_kinds": set(), "source_paths": []},
        )
        slot["origin_kinds"].add(observation.origin_kind)
        path = [str(part) for part in observation.source_path]
        if path and path not in slot["source_paths"] and len(slot["source_paths"]) < 4:
            slot["source_paths"].append(path)
    return index


def _raw_examples(
    values: dict[str, FeatureValue],
    members: Sequence[str],
    *,
    max_examples: int,
    raw_char_cap: int,
) -> list[PackRawExample]:
    """First occurrence of each distinct display, in member order.

    This favors diversity without any semantic selection: the examples
    simply span the observed value space.
    """
    seen: set[str] = set()
    examples: list[PackRawExample] = []
    for member in members:
        value = values.get(member, _ABSENT)
        if value.state not in ("observed", "multi"):
            continue
        if value.display_value in seen:
            continue
        seen.add(value.display_value)
        clipped, truncated = _clip(value.display_value, raw_char_cap)
        examples.append(
            PackRawExample(
                member=member,
                state=value.state,
                value_kind=_value_kind(value),
                value=clipped,
                truncated=truncated,
            )
        )
        if len(examples) >= max_examples:
            break
    return examples


def build_feature_evidence_pack(
    data: FeatureData,
    feature_id: str,
    *,
    top_k: int = DEFAULT_TOP_K,
    max_raw_examples: int = DEFAULT_MAX_RAW_EXAMPLES,
    raw_char_cap: int = DEFAULT_RAW_CHAR_CAP,
) -> FeatureEvidencePack:
    members = list(data.members)
    values = data.values.get(feature_id, {})
    counts: Counter[str] = Counter()
    n_observed = 0
    n_structured = 0
    for member in members:
        value = values.get(member, _ABSENT)
        if value.state in ("observed", "multi"):
            n_observed += 1
            counts[value.display_value] += 1
            if _is_structured(value):
                n_structured += 1
    if n_observed == 0:
        shape = "no_values"
    elif n_structured == 0:
        shape = "scalar"
    elif n_structured == n_observed:
        shape = "structured"
    else:
        shape = "mixed"
    top = [
        PackTopValue(
            display=_clip(display, _PACK_DISPLAY_CAP)[0],
            count=count,
            pct=round(100.0 * count / n_observed, 2),
        )
        for display, count in counts.most_common(top_k)
    ]
    obs = _origin_index(data).get(feature_id, {})
    return FeatureEvidencePack(
        feature_id=feature_id,
        origin_kinds=sorted(obs.get("origin_kinds") or []),
        source_paths=list(obs.get("source_paths") or []),
        coverage=round(n_observed / len(members), 4) if members else 0.0,
        n_members=len(members),
        n_observed=n_observed,
        n_missing=len(members) - n_observed,
        n_distinct=len(counts),
        scalar_or_structured=shape,
        top_values=top,
        raw_examples=_raw_examples(
            values,
            members,
            max_examples=max_raw_examples,
            raw_char_cap=raw_char_cap,
        ),
    )


def build_feature_evidence_packs(
    data: FeatureData,
    *,
    top_k: int = DEFAULT_TOP_K,
    max_raw_examples: int = DEFAULT_MAX_RAW_EXAMPLES,
    raw_char_cap: int = DEFAULT_RAW_CHAR_CAP,
) -> list[FeatureEvidencePack]:
    return [
        build_feature_evidence_pack(
            data,
            feature_id,
            top_k=top_k,
            max_raw_examples=max_raw_examples,
            raw_char_cap=raw_char_cap,
        )
        for feature_id in data.feature_ids
    ]


def observed_value_counts(
    data: FeatureData,
    feature_id: str,
) -> tuple[int, list[tuple[str, int]]]:
    """Observed-member count and frequency-ranked (value, count) pairs.

    Ranking is ``Counter.most_common()``: count descending, then first-seen
    member order for ties. Absent and explicit-null states are not counted.
    """
    members = list(data.members)
    values = data.values.get(feature_id, {})
    counts: Counter[str] = Counter()
    n_observed = 0
    for member in members:
        value = values.get(member, _ABSENT)
        if value.state in ("observed", "multi"):
            n_observed += 1
            counts[value.display_value] += 1
    return n_observed, list(counts.most_common())


def _stride_additional(
    remaining: Sequence[tuple[str, int]],
    n: int,
) -> list[tuple[str, int]]:
    """Deterministic extra examples from the remaining frequency list.

    Picks evenly spaced ranks, including the first and last remaining
    entries when ``n > 1``. No semantic filtering.
    """
    if n <= 0 or not remaining:
        return []
    items = list(remaining)
    if len(items) <= n:
        return items
    if n == 1:
        return [items[len(items) // 2]]
    last = len(items) - 1
    chosen: list[int] = []
    seen: set[int] = set()
    for index in range(n):
        position = index * last // (n - 1)
        if position not in seen:
            seen.add(position)
            chosen.append(position)
    if len(chosen) < n:
        for position in range(len(items)):
            if position not in seen:
                seen.add(position)
                chosen.append(position)
                if len(chosen) >= n:
                    break
    chosen.sort()
    return [items[position] for position in chosen]


def select_preview_values(
    ranked: Sequence[tuple[str, int]],
    *,
    max_values: int,
    n_frequent: int,
    n_additional: int,
) -> list[tuple[str, int]]:
    """All values when they fit; otherwise the frequent head plus extras."""
    items = list(ranked)
    if len(items) <= max_values:
        return items
    frequent = items[:n_frequent]
    additional = _stride_additional(items[n_frequent:], n_additional)
    return frequent + additional


def omitted_preview_values(
    ranked: Sequence[tuple[str, int]],
    *,
    max_values: int,
    n_frequent: int,
    n_additional: int,
) -> list[tuple[str, int]]:
    """Ranked values that were not included in the initial preview.

    Order follows the original frequency ranking. No semantic filtering.
    """
    chosen = select_preview_values(
        ranked,
        max_values=max_values,
        n_frequent=n_frequent,
        n_additional=n_additional,
    )
    chosen_keys = {text for text, _count in chosen}
    return [(text, count) for text, count in ranked if text not in chosen_keys]


def _format_count_entry(
    text: str,
    count: int,
    *,
    cap: int,
    as_pair: bool,
) -> Any:
    clipped, truncated = _clip(text, cap)
    if as_pair and not truncated:
        return [clipped, count]
    entry: dict[str, Any] = {"value": clipped, "count": count}
    if truncated:
        entry["truncated"] = True
    return entry


def format_planner_feature(data: FeatureData, feature_id: str) -> dict[str, Any]:
    n_members = len(data.members)
    n_observed, ranked = observed_value_counts(data, feature_id)
    chosen = select_preview_values(
        ranked,
        max_values=PLANNER_MAX_VALUES,
        n_frequent=PLANNER_FREQUENT,
        n_additional=PLANNER_ADDITIONAL,
    )
    return {
        "feature_id": feature_id,
        "present": f"{n_observed}/{n_members}",
        "distinct": len(ranked),
        "values": [
            _format_count_entry(text, count, cap=PLANNER_VALUE_CAP, as_pair=True)
            for text, count in chosen
        ],
        "shown": f"{len(chosen)}/{len(ranked)}",
    }


def format_scout_feature(data: FeatureData, feature_id: str) -> dict[str, Any]:
    n_members = len(data.members)
    n_observed, ranked = observed_value_counts(data, feature_id)
    chosen = select_preview_values(
        ranked,
        max_values=SCOUT_MAX_VALUES,
        n_frequent=SCOUT_FREQUENT,
        n_additional=SCOUT_ADDITIONAL,
    )
    return {
        "feature_id": feature_id,
        "present": f"{n_observed}/{n_members}",
        "distinct": len(ranked),
        "values": [
            _format_count_entry(text, count, cap=SCOUT_VALUE_CAP, as_pair=False)
            for text, count in chosen
        ],
        "shown": f"{len(chosen)}/{len(ranked)}",
    }


def scout_omitted_values(data: FeatureData, feature_id: str) -> list[tuple[str, int]]:
    """Distinct values omitted from the scout's initial 30+10 (or full) view."""
    _n_observed, ranked = observed_value_counts(data, feature_id)
    return omitted_preview_values(
        ranked,
        max_values=SCOUT_MAX_VALUES,
        n_frequent=SCOUT_FREQUENT,
        n_additional=SCOUT_ADDITIONAL,
    )


def assigned_features_with_omitted(
    data: FeatureData,
    feature_ids: Sequence[str],
) -> list[str]:
    """Assigned feature IDs whose initial scout view omitted some values."""
    return [
        feature_id
        for feature_id in feature_ids
        if scout_omitted_values(data, feature_id)
    ]


def format_inspect_values(
    ranked: Sequence[tuple[str, int]],
    *,
    offset: int,
    limit: int,
    cap: int = SCOUT_VALUE_CAP,
) -> list[dict[str, Any]]:
    slice_ = list(ranked)[offset : offset + limit]
    values: list[dict[str, Any]] = []
    for text, count in slice_:
        entry = _format_count_entry(text, count, cap=cap, as_pair=False)
        values.append(entry if isinstance(entry, dict) else {"value": entry[0], "count": entry[1]})
    return values


def planner_pack_payload(packs: list[FeatureEvidencePack], data: FeatureData) -> dict[str, Any]:
    """Compact Master Planner view: class size once, then per-feature stats."""
    return {
        "ifc_class": data.ifc_class,
        "n_members": len(data.members),
        "features": [format_planner_feature(data, pack.feature_id) for pack in packs],
    }


def catalogue_for_orientation(packs: list[FeatureEvidencePack]) -> list[dict[str, Any]]:
    """Short non-semantic global catalogue: every feature id + source."""
    return [
        {
            "feature_id": pack.feature_id,
            "origin_kinds": pack.origin_kinds,
            "coverage": pack.coverage,
            "n_distinct": pack.n_distinct,
        }
        for pack in packs
    ]
