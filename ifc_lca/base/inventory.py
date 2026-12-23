"""Deterministic pre-scout feature inventory — pure Python, no LLM.

Computes only mathematical facts for every projected feature: coverage,
cardinality, distributions, null/uniform status, and candidate duplicate /
containment relationships. No classification, no guessing: Python never
decides whether a field is noise, quantity, identity, or provenance, and
never tells the system whether a field needs a scout. Every semantic
judgment belongs to the LLM agents, which receive these raw facts.
"""

from __future__ import annotations

from collections import Counter
from typing import Sequence

from ifc_lca.base.duplicate_validation import validate_candidates
from ifc_lca.base.models import (
    CandidateRelation,
    DeterministicInventory,
    DuplicateRelationship,
    FeatureData,
    FeatureValue,
    InventoryEntry,
    TopValue,
)
from ifc_lca.base.stats import feature_stats, feature_summary

_ABSENT = FeatureValue(state="absent", value=None, display_value="ABSENT")
_TOP_K = 8
_DISPLAY_CAP = 100


def _observed_value(data: FeatureData, member: str, feature_id: str) -> FeatureValue:
    return data.values[feature_id].get(member, _ABSENT)


def _origin_kinds(data: FeatureData, feature_id: str) -> list[str]:
    kinds = {
        observation.origin_kind
        for observation in data.observations
        if observation.feature_id == feature_id
    }
    return sorted(kinds)


def _one_entry(
    data: FeatureData,
    members: Sequence[str],
    feature_id: str,
) -> InventoryEntry:
    summary = feature_summary(data, members, feature_id)
    stats = feature_stats(data, members, feature_id, max_histogram_buckets=_TOP_K)

    state_counts: Counter[str] = Counter()
    n_real = 0
    for member in members:
        value = _observed_value(data, member, feature_id)
        state_counts[value.state] += 1
        if value.state in ("observed", "multi"):
            n_real += 1

    origins = _origin_kinds(data, feature_id)
    uniform_display = (
        stats.histogram[0].display_value[:_DISPLAY_CAP]
        if summary.n_distinct == 1 and stats.histogram
        else None
    )

    return InventoryEntry(
        feature_id=feature_id,
        origin_kinds=origins,
        coverage=round(summary.coverage, 4),
        n_observed=n_real,
        n_absent=summary.n_absent,
        n_explicit_null=summary.n_explicit_null,
        n_distinct=summary.n_distinct,
        singleton_share=round(summary.singleton_share, 4),
        instance_like_score=round(summary.instance_like_score, 4),
        value_state_distribution=dict(sorted(state_counts.items())),
        top_values=[
            TopValue(display=bucket.display_value[:_DISPLAY_CAP], count=bucket.count)
            for bucket in stats.histogram
        ],
        uniform_display=uniform_display,
    )


def _mean_display_length(
    data: FeatureData, members: Sequence[str], feature_id: str
) -> float:
    lengths = [
        len(_observed_value(data, member, feature_id).display_value)
        for member in members
        if _observed_value(data, member, feature_id).state in ("observed", "multi")
    ]
    return sum(lengths) / len(lengths) if lengths else 0.0


def _candidate_relations(
    data: FeatureData,
    members: Sequence[str],
    entries: list[InventoryEntry],
) -> list[CandidateRelation]:
    by_id = {entry.feature_id: entry for entry in entries}
    relations: list[CandidateRelation] = []
    ids = [entry.feature_id for entry in entries]
    for i, feature_a in enumerate(ids):
        for feature_b in ids[i + 1 :]:
            entry_a, entry_b = by_id[feature_a], by_id[feature_b]
            if entry_a.n_observed == 0 or entry_b.n_observed == 0:
                continue
            if entry_a.n_distinct == entry_b.n_distinct and entry_a.n_distinct > 0:
                for kind in ("exact_duplicate", "normalized_duplicate"):
                    relations.append(
                        CandidateRelation(
                            feature_a=feature_a,
                            feature_b=feature_b,
                            kind=kind,
                            note=f"equal distinct counts ({entry_a.n_distinct})",
                        )
                    )
            len_a = _mean_display_length(data, members, feature_a)
            len_b = _mean_display_length(data, members, feature_b)
            longer, shorter = (
                (feature_a, feature_b) if len_a >= len_b else (feature_b, feature_a)
            )
            if abs(len_a - len_b) >= 8:
                relations.append(
                    CandidateRelation(
                        feature_a=longer,
                        feature_b=shorter,
                        kind="containment_embeds",
                        note=(
                            f"mean display length {max(len_a, len_b):.0f} vs "
                            f"{min(len_a, len_b):.0f}"
                        ),
                    )
                )
    return relations


def build_inventory(data: FeatureData, members: Sequence[str]) -> DeterministicInventory:
    members = list(members)
    entries = [_one_entry(data, members, feature_id) for feature_id in data.feature_ids]
    return DeterministicInventory(
        ifc_class=data.ifc_class,
        member_count=len(members),
        feature_ids=list(data.feature_ids),
        entries=entries,
        candidate_relations=_candidate_relations(data, members, entries),
    )


def run_preflight(
    data: FeatureData,
    members: Sequence[str] | None = None,
) -> tuple[DeterministicInventory, list[DuplicateRelationship]]:
    """Inventory plus Python-validated duplicate proofs. Zero LLM, zero
    labels: entries are never mutated by validation — both sides of a
    proven duplicate pair stay fully visible for the agents."""
    scope = list(members if members is not None else data.members)
    inventory = build_inventory(data, scope)
    relationships = validate_candidates(data, scope, inventory.candidate_relations)
    return inventory, relationships
