"""Coverage, cardinality, histogram, and split-preview math.

Pure functions over :class:`FeatureData`. No identity-keyword ladders,
no language tokens, no IFC-class branches — those belong to a later
agentic layer.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import Sequence

from ifc_lca.base.models import (
    AxisSplitConsequence,
    DecompositionDiagnostics,
    FeatureData,
    FeatureStats,
    FeatureSummary,
    FeatureValue,
    HistogramBucket,
    SplitPreview,
)


def decomposition_diagnostics(
    data: FeatureData,
    members: Sequence[str],
) -> DecompositionDiagnostics:
    parent_counts: Counter[str] = Counter()
    child_counts: Counter[str] = Counter()
    with_parent = 0
    with_children = 0
    for member in members:
        parents = data.parent_classes_by_member.get(member, ())
        children = data.child_classes_by_member.get(member, ())
        if parents:
            with_parent += 1
            parent_counts.update(parents)
        if children:
            with_children += 1
            child_counts.update(children)
    return DecompositionDiagnostics(
        n_with_decomposition_parent=with_parent,
        n_with_decomposition_children=with_children,
        parent_ifc_class_counts=dict(sorted(parent_counts.items())),
        child_ifc_class_counts=dict(sorted(child_counts.items())),
    )


def feature_summary(
    data: FeatureData,
    members: Sequence[str],
    feature_id: str,
) -> FeatureSummary:
    if feature_id not in data.values:
        raise KeyError(feature_id)
    feature_values = data.values[feature_id]
    absent = FeatureValue(state="absent", value=None, display_value="ABSENT")
    values = [feature_values.get(member, absent) for member in members]
    covered = [value for value in values if value.state != "absent"]
    counts = Counter(value.split_key for value in covered)
    n_covered = len(covered)
    singleton_members = sum(count for count in counts.values() if count == 1)
    return FeatureSummary(
        feature_id=feature_id,
        coverage=(n_covered / len(members)) if members else 0.0,
        n_distinct=len(counts),
        n_absent=sum(value.state == "absent" for value in values),
        n_explicit_null=sum(value.state == "explicit_null" for value in values),
        singleton_share=(singleton_members / n_covered) if n_covered else 0.0,
        instance_like_score=(len(counts) / n_covered) if n_covered else 0.0,
    )


def feature_stats(
    data: FeatureData,
    members: Sequence[str],
    feature_id: str,
    max_histogram_buckets: int = 50,
) -> FeatureStats:
    summary = feature_summary(data, members, feature_id)
    counts: Counter[str] = Counter()
    displays: dict[str, str] = {}
    for member in members:
        try:
            value = data.value_for(member, feature_id)
        except KeyError:
            continue
        counts[value.split_key] += 1
        displays[value.split_key] = value.display_value
    ordered = sorted(counts.items(), key=lambda item: (-item[1], item[0]))
    shown = ordered[:max_histogram_buckets]
    return FeatureStats(
        **summary.model_dump(),
        histogram=[
            HistogramBucket(
                split_key=split_key,
                display_value=displays[split_key],
                count=count,
            )
            for split_key, count in shown
        ],
        other_count=sum(count for _, count in ordered[max_histogram_buckets:]),
        other_bucket_count=max(0, len(ordered) - len(shown)),
        predicted_child_sizes=[count for _, count in shown],
    )


def preview_split(
    data: FeatureData,
    members: Sequence[str],
    feature_id: str,
    max_children: int,
) -> SplitPreview:
    if feature_id not in data.values:
        return SplitPreview(
            feature_id=feature_id,
            n_children=0,
            children=[],
            n_singleton_children=0,
            largest_child_size=0,
            largest_child_share=0.0,
            consequence_by_axis=[],
            rejected=True,
            reject_reason="unknown_feature",
        )

    counts: Counter[str] = Counter()
    displays: dict[str, str] = {}
    for member in members:
        try:
            value = data.value_for(member, feature_id)
        except KeyError:
            continue
        counts[value.split_key] += 1
        displays[value.split_key] = value.display_value
    ordered = sorted(counts.items(), key=lambda item: (-item[1], item[0]))
    n_children = len(ordered)
    reject_reason = None
    if n_children < 2:
        reject_reason = "no_variation"
    elif n_children > max_children:
        reject_reason = "too_many_children"
    children = [] if reject_reason == "too_many_children" else [
        HistogramBucket(
            split_key=split_key,
            display_value=displays[split_key],
            count=count,
        )
        for split_key, count in ordered
    ]

    consequence_by_axis: list[AxisSplitConsequence] = []
    if reject_reason is None:
        child_members: dict[str, list[str]] = defaultdict(list)
        for member in members:
            child_members[data.value_for(member, feature_id).split_key].append(member)

        for other_feature_id in data.feature_ids:
            if other_feature_id == feature_id:
                continue
            parent_n_values = len(
                {
                    data.value_for(member, other_feature_id).split_key
                    for member in members
                }
            )
            if parent_n_values < 2:
                continue

            n_mixed_children = 0
            members_in_mixed_children = 0
            max_values_in_one_child = 0
            for bucket_members in child_members.values():
                child_n_values = len(
                    {
                        data.value_for(member, other_feature_id).split_key
                        for member in bucket_members
                    }
                )
                max_values_in_one_child = max(max_values_in_one_child, child_n_values)
                if child_n_values > 1:
                    n_mixed_children += 1
                    members_in_mixed_children += len(bucket_members)

            consequence_by_axis.append(
                AxisSplitConsequence(
                    feature_id=other_feature_id,
                    parent_n_values=parent_n_values,
                    n_mixed_children=n_mixed_children,
                    members_in_mixed_children=members_in_mixed_children,
                    mixed_member_share=(
                        members_in_mixed_children / len(members) if members else 0.0
                    ),
                    max_values_in_one_child=max_values_in_one_child,
                )
            )

    child_sizes = [count for _, count in ordered]
    largest_child_size = max(child_sizes, default=0)
    return SplitPreview(
        feature_id=feature_id,
        n_children=n_children,
        children=children,
        n_singleton_children=sum(size == 1 for size in child_sizes),
        largest_child_size=largest_child_size,
        largest_child_share=(largest_child_size / len(members)) if members else 0.0,
        consequence_by_axis=consequence_by_axis,
        rejected=reject_reason is not None,
        reject_reason=reject_reason,
    )


def materialize_split(
    data: FeatureData,
    members: Sequence[str],
    preview: SplitPreview,
) -> dict[str, tuple[str, ...]]:
    if preview.rejected:
        raise ValueError(f"Cannot materialize rejected split: {preview.reject_reason}")
    buckets: dict[str, list[str]] = defaultdict(list)
    for member in members:
        buckets[data.value_for(member, preview.feature_id).split_key].append(member)
    return {
        split_key: tuple(buckets[split_key])
        for split_key in sorted(buckets)
    }
