"""Feature matrix and deterministic-inventory schemas.

Feature models are the instance-vs-attribute projection of a four-table
DuckDB. Inventory models carry mathematical facts only — counts,
coverage, distributions, and equivalence proofs. Semantic classification
lives exclusively in the LLM agents; agent/planner/scout/integrator
schemas are intentionally absent.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict

ValueState = Literal[
    "absent",
    "observed",
    "explicit_null",
    "empty_aggregate",
    "multi",
]


class FeatureObservation(BaseModel):
    model_config = ConfigDict(frozen=True)

    source_ifc_name: str
    subject_token: str
    feature_id: str
    origin_kind: Literal[
        "direct_attribute",
        "declared_type",
        "occurrence_property",
        "type_property",
        "occurrence_quantity",
        "type_quantity",
        "material_assignment",
    ]
    origin_token: str
    source_path: list[str]
    value_state: Literal["observed", "explicit_null", "empty_aggregate"]
    value_kind: str
    value_text: str | None
    numeric_value: float | None
    bool_value: bool | None
    ordinal: str | None
    structured_value: Any = None


class MaterialAssignmentEvidence(BaseModel):
    model_config = ConfigDict(frozen=True)

    relationship_token: str
    selection_token: str
    selection_class: str
    source_path: list[str]
    signature: Any


class FeatureValue(BaseModel):
    model_config = ConfigDict(frozen=True)

    state: ValueState
    value: Any = None
    display_value: str

    @property
    def split_key(self) -> str:
        return json.dumps(
            {"state": self.state, "value": self.value},
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )


class FeatureSummary(BaseModel):
    feature_id: str
    coverage: float
    n_distinct: int
    n_absent: int
    n_explicit_null: int
    singleton_share: float
    instance_like_score: float


class HistogramBucket(BaseModel):
    split_key: str
    display_value: str
    count: int


class FeatureStats(FeatureSummary):
    histogram: list[HistogramBucket]
    other_count: int
    other_bucket_count: int
    predicted_child_sizes: list[int]


class AxisSplitConsequence(BaseModel):
    feature_id: str
    parent_n_values: int
    n_mixed_children: int
    members_in_mixed_children: int
    mixed_member_share: float
    max_values_in_one_child: int


class SplitPreview(BaseModel):
    feature_id: str
    n_children: int
    children: list[HistogramBucket]
    n_singleton_children: int
    largest_child_size: int
    largest_child_share: float
    consequence_by_axis: list[AxisSplitConsequence]
    rejected: bool
    reject_reason: Literal[
        "too_many_children",
        "no_variation",
        "unknown_feature",
    ] | None


class DecompositionDiagnostics(BaseModel):
    n_with_decomposition_parent: int
    n_with_decomposition_children: int
    parent_ifc_class_counts: dict[str, int]
    child_ifc_class_counts: dict[str, int]


@dataclass(frozen=True)
class FeatureData:
    source_db: Path
    source_ifc_name: str
    schema: str
    ifc_class: str
    members: tuple[str, ...]
    observations: tuple[FeatureObservation, ...]
    feature_ids: tuple[str, ...]
    values: dict[str, dict[str, FeatureValue]]
    parent_classes_by_member: dict[str, tuple[str, ...]]
    child_classes_by_member: dict[str, tuple[str, ...]]
    child_tokens_by_member: dict[str, tuple[str, ...]]
    material_assignments_by_member: dict[
        str,
        tuple[MaterialAssignmentEvidence, ...],
    ]
    property_definition_classes_by_member: dict[str, tuple[str, ...]]
    type_property_definition_classes_by_member: dict[str, tuple[str, ...]]
    project_units: dict[str, dict[str, Any]] = field(default_factory=dict)

    def value_for(self, member_token: str, feature_id: str) -> FeatureValue:
        return self.values[feature_id][member_token]


class TopValue(BaseModel):
    model_config = ConfigDict(extra="forbid")

    display: str
    count: int


class CandidateRelation(BaseModel):
    """Deterministic relation hypothesis (proven later by pair validation)."""

    model_config = ConfigDict(extra="forbid")

    feature_a: str
    feature_b: str
    kind: Literal["exact_duplicate", "normalized_duplicate", "containment_embeds"]
    note: str


class InventoryEntry(BaseModel):
    """Pure factual summary of one feature — counts, coverage, and
    distribution math only. No role, no labels, no scout routing."""

    model_config = ConfigDict(extra="forbid")

    feature_id: str
    origin_kinds: list[str]
    coverage: float
    n_observed: int
    n_absent: int
    n_explicit_null: int
    n_distinct: int
    singleton_share: float
    instance_like_score: float
    value_state_distribution: dict[str, int]
    top_values: list[TopValue]
    uniform_display: str | None


class DeterministicInventory(BaseModel):
    model_config = ConfigDict(extra="forbid")

    ifc_class: str
    member_count: int
    feature_ids: list[str]
    entries: list[InventoryEntry]
    candidate_relations: list[CandidateRelation]

    def entry(self, feature_id: str) -> InventoryEntry:
        for item in self.entries:
            if item.feature_id == feature_id:
                return item
        raise KeyError(feature_id)


class DuplicateRelationship(BaseModel):
    """A mathematical equivalence proof between two features.

    Pure fact record: feature ids, proof mode, measured rate, and the
    compared-member count. It never mutates inventory entries and never
    decides which side is canonical — both features stay fully visible
    and the agents make every semantic call.
    """

    model_config = ConfigDict(extra="forbid")

    feature_a: str
    feature_b: str
    mode: Literal["exact", "normalized", "containment"]
    rate: float
    n_compared: int
    evidence: str
