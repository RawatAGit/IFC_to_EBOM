"""Pydantic contracts for class routing and regime strategy."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from pydantic.json_schema import SkipJsonSchema

from ifc_lca.core.models.blueprint import DecompositionStrategy

ClassAssessment = Literal["single_regime", "multiple_regimes", "uncertain"]
QuantityStatus = Literal["resolved", "legitimate_zero", "unresolved"]
VerticalAction = Literal["keep", "split", "unresolved"]


# LLM-answer models ignore unknown keys: agents may add a field, Python only
# reads the ones below. SkipJsonSchema fields are Python-owned: hidden from the
# schema the agent sees, filled in by Python after the answer.
_ANSWER = ConfigDict(extra="ignore")


def _trim(value: str, limit: int = 180) -> str:
    text = (value or "").strip()
    return text[:limit]


class RoutingFeature(BaseModel):
    model_config = ConfigDict(extra="forbid")

    feature_id: str
    reason: str

    @field_validator("feature_id", "reason")
    @classmethod
    def _filled(cls, value: str) -> str:
        text = _trim(value)
        if not text:
            raise ValueError("must be a non-empty string")
        return text


class ExcludedRoutingFeature(BaseModel):
    model_config = ConfigDict(extra="forbid")

    feature_id: str
    reason: str

    @field_validator("feature_id", "reason")
    @classmethod
    def _filled(cls, value: str) -> str:
        text = _trim(value)
        if not text:
            raise ValueError("must be a non-empty string")
        return text


class RouterPass1(BaseModel):
    """Class Router Pass 1: which features split the class into physical kinds."""

    model_config = _ANSWER

    class_assessment: ClassAssessment
    routing_features: list[RoutingFeature] = Field(default_factory=list)
    excluded_as_routing_features: list[ExcludedRoutingFeature] = Field(default_factory=list)


class RoutingRevision(BaseModel):
    """Remove routing features (Pass 2 sees no catalogue, so it cannot add)."""

    model_config = _ANSWER

    needed: bool = False
    remove_features: list[str] = Field(default_factory=list)
    reason: str | None = None


class RegimeAssignment(BaseModel):
    model_config = ConfigDict(extra="forbid")

    regime_id: str
    description: str
    reason: str
    # Filled by Python from RouterPass2.assignments.
    pattern_ids: SkipJsonSchema[list[str]] = Field(default_factory=list)

    @field_validator("regime_id", "description", "reason")
    @classmethod
    def _filled(cls, value: str) -> str:
        text = _trim(value)
        if not text:
            raise ValueError("must be a non-empty string")
        return text


class PatternAssignment(BaseModel):
    model_config = ConfigDict(extra="forbid")

    pattern_id: str
    regime_id: str


class RouterPass2(BaseModel):
    """Class Router Pass 2: put every exact pattern in one physical regime."""

    model_config = _ANSWER

    regimes: list[RegimeAssignment] = Field(default_factory=list)
    # One row per pattern, in input order: labelling in order is far more
    # reliable for an LLM than recalling scattered ids into per-regime lists.
    assignments: list[PatternAssignment] = Field(default_factory=list)
    routing_revision: RoutingRevision = Field(default_factory=RoutingRevision)
    pattern_id_repairs: SkipJsonSchema[list[dict[str, str]]] = Field(default_factory=list)


class VerticalAxis(BaseModel):
    model_config = ConfigDict(extra="forbid")

    feature_id: str
    reason: str

    @field_validator("feature_id", "reason")
    @classmethod
    def _filled(cls, value: str) -> str:
        text = _trim(value)
        if not text:
            raise ValueError("must be a non-empty string")
        return text


class QuantitySourceSpec(BaseModel):
    """Structured binding of one quantity-bearing catalogue feature.

    ``dimension`` and ``si_scale`` are the strategist's domain reading of
    the column (what it measures, and the factor converting its native
    unit to the SI unit of that dimension — e.g. millimetres → 0.001).
    Python cross-checks the reading against host geometry keys and the
    declared scales of any calculation built on it; unit interpretation
    never comes from Python-side magnitude guessing.
    """

    model_config = ConfigDict(extra="forbid")

    feature_id: str
    dimension: Literal["length", "area", "volume", "mass", "density", "count"]
    si_scale: float = Field(default=1.0, gt=0)

    @field_validator("feature_id")
    @classmethod
    def _filled(cls, value: str) -> str:
        text = _trim(value)
        if not text:
            raise ValueError("must be a non-empty feature_id")
        return text


class QuantityOption(BaseModel):
    model_config = ConfigDict(extra="forbid")

    basis: str
    # Python-owned: filled from direct_sources (or by the derivation path).
    source_features: SkipJsonSchema[list[str]] = Field(default_factory=list)
    # Python-owned: per-member coverage is computed host-side.
    coverage: SkipJsonSchema[str] = ""
    limitations: str = ""
    # bill: billed downstream. linked: another measure (other dimension)
    # of the body a billed quantity measures — carried on that quantity's
    # rows, never billed on its own. cross_check: an independent reading of
    # a quantity another option bills — compared per member, never billed.
    # decline/review: not evaluated downstream.
    billing_posture: Literal["bill", "linked", "cross_check", "decline", "review"] = "bill"
    # The physical body or constituent this quantity measures, in the
    # agent's words. One body has exactly one billed quantity; its linked
    # measures name the same body.
    body: str = ""
    emit_downstream: SkipJsonSchema[bool] = True
    selection_note: str = ""
    # Derived options are built by Python from derived_quantity_proposals.
    is_derived: SkipJsonSchema[bool] = False
    derivation_formula: SkipJsonSchema[str | None] = None
    derivation_inputs: SkipJsonSchema[list[str] | None] = None
    target_dimension: SkipJsonSchema[str | None] = None
    # Ordered ALTERNATIVE direct sources (never calculation inputs): the
    # first feature that is present and numerically usable wins per member.
    direct_sources: list[QuantitySourceSpec] = Field(default_factory=list)
    # role -> binding for verified derived options, so a derivation remains
    # executable after serialization (no reconstruction from list order).
    derivation_bindings: SkipJsonSchema[dict[str, DerivationInput]] = Field(default_factory=dict)
    # role -> named physical constant the derivation uses (e.g. a density),
    # with the dimension the agent declared for it.
    derivation_constants: SkipJsonSchema[dict[str, DerivationConstant]] = Field(default_factory=dict)

    @field_validator("basis")
    @classmethod
    def _filled(cls, value: str) -> str:
        text = _trim(value, 240)
        if not text:
            raise ValueError("must be a non-empty string")
        return text

    @model_validator(mode="before")
    @classmethod
    def _emit_follows_posture(cls, data: Any) -> Any:
        # emit_downstream carries no information of its own: an answer is
        # sent downstream exactly when it is billed. Legacy artifacts that
        # only carry emit_downstream=false read as declined.
        if not isinstance(data, dict):
            return data
        data = dict(data)
        if "billing_posture" not in data and data.get("emit_downstream") is False:
            data["billing_posture"] = "decline"
        data["emit_downstream"] = data.get("billing_posture", "bill") == "bill"
        return data

    @model_validator(mode="after")
    def _derived_shape(self) -> "QuantityOption":
        if self.is_derived:
            if not self.derivation_formula:
                raise ValueError("is_derived requires derivation_formula")
            if not self.derivation_inputs:
                raise ValueError("is_derived requires derivation_inputs")
            if self.derivation_bindings:
                bound_features = sorted(
                    feature_id
                    for spec in self.derivation_bindings.values()
                    for feature_id, _ in spec.sources()
                )
                if bound_features != sorted(self.derivation_inputs):
                    raise ValueError(
                        "derivation_bindings must map every derivation_input "
                        "feature exactly once"
                    )
            if self.direct_sources:
                raise ValueError("derived options cannot carry direct_sources")
        else:
            if self.derivation_formula is not None or self.derivation_inputs is not None:
                raise ValueError("derivation fields require is_derived=true")
            if self.derivation_bindings or self.derivation_constants:
                raise ValueError("derivation_bindings require is_derived=true")
            if self.direct_sources:
                self.source_features = [spec.feature_id for spec in self.direct_sources]
        return self


class DerivationFallback(BaseModel):
    """Another feature that states the same input, read where the first is empty."""

    model_config = ConfigDict(extra="ignore")

    feature_id: str
    si_scale: float = Field(default=1.0, gt=0)

    @field_validator("feature_id")
    @classmethod
    def _filled(cls, value: str) -> str:
        text = _trim(value)
        if not text:
            raise ValueError("must be a non-empty feature_id")
        return text


class DerivationInput(BaseModel):
    """One declared input of a derivation, as read by the strategist.

    ``dimension`` and ``si_scale`` are the agent's domain reading of a
    catalogue column (what it measures, and the factor converting its
    native unit to the SI unit of that dimension). Python cross-checks
    the dimension against host geometry keys and verifies the arithmetic.
    ``fallbacks`` are ordered alternatives measuring the same thing: per
    member the first feature with a numeric value is used, exactly as for
    a direct option's ordered sources.
    """

    model_config = ConfigDict(extra="forbid")

    feature_id: str
    dimension: Literal["length", "area", "volume", "mass", "density", "count"]
    si_scale: float = Field(default=1.0, gt=0)
    fallbacks: list[DerivationFallback] = Field(default_factory=list)

    @field_validator("feature_id")
    @classmethod
    def _filled(cls, value: str) -> str:
        text = _trim(value)
        if not text:
            raise ValueError("must be a non-empty feature_id")
        return text

    def sources(self) -> list[tuple[str, float]]:
        """(feature_id, si_scale) in the order they are read per member."""
        return [(self.feature_id, self.si_scale)] + [
            (f.feature_id, f.si_scale) for f in self.fallbacks
        ]


class DerivationConstant(BaseModel):
    """A named physical constant in a derivation, such as a material density.

    The agent states the value, the dimension it carries and where the
    value comes from; Python only checks the arithmetic of the dimensions.
    Whether the value is right for this material is for the reviewer.
    """

    model_config = ConfigDict(extra="ignore")

    value: float = Field(gt=0)
    dimension: Literal["length", "area", "volume", "mass", "density", "count"]
    si_scale: float = Field(default=1.0, gt=0)
    source: str = ""


def _entries_by_role(value: Any, what: str) -> Any:
    # The answer schema carries role-tagged entries; the model keys them
    # by role. A repeated role is an error, not a merge.
    if not isinstance(value, list):
        return value
    keyed: dict[str, Any] = {}
    for entry in value:
        if not isinstance(entry, dict) or not entry.get("role"):
            raise ValueError(f"each {what} entry needs a role")
        role = str(entry["role"]).strip()
        if role in keyed:
            raise ValueError(f"{what} role {role!r} declared twice")
        keyed[role] = {k: v for k, v in entry.items() if k != "role"}
    return keyed


class DerivedQuantityProposal(BaseModel):
    """Strategist-proposed derivation of a poorly covered quantity basis.

    General by construction: any expression over declared inputs that
    combines to the target's dimension is legal. Python recomputes
    per-member coverage from raw values before the proposal becomes a
    QuantityOption; agent-claimed coverage is never trusted.
    """

    model_config = ConfigDict(extra="forbid")

    target_basis: Literal["length", "area", "volume", "mass", "density", "count"]
    expression: str
    inputs: dict[str, DerivationInput]
    note: str = ""
    billing_posture: Literal["bill", "linked", "cross_check"] = "bill"
    body: str = ""

    constants: dict[str, DerivationConstant] = Field(default_factory=dict)

    @field_validator("inputs", mode="before")
    @classmethod
    def _inputs_from_entries(cls, value: Any) -> Any:
        return _entries_by_role(value, "input")

    @field_validator("constants", mode="before")
    @classmethod
    def _constants_from_entries(cls, value: Any) -> Any:
        return _entries_by_role(value, "constant")

    @model_validator(mode="after")
    def _roles_are_distinct(self) -> "DerivedQuantityProposal":
        shared = sorted(set(self.inputs) & set(self.constants))
        if shared:
            raise ValueError(f"roles declared both as input and constant: {shared}")
        return self

    @field_validator("expression")
    @classmethod
    def _filled_expression(cls, value: str) -> str:
        text = (value or "").strip()
        if not text:
            raise ValueError("must be a non-empty expression")
        return text



class ChecklistAnswer(BaseModel):
    """One checklist item as the agent answered it (free text, never parsed)."""

    model_config = ConfigDict(extra="ignore")

    item: str = ""
    answer: str = ""


class RegimeStrategy(BaseModel):
    model_config = _ANSWER

    # Python-owned: stamped from the assignment after the answer.
    regime_id: SkipJsonSchema[str] = ""
    regime_description: str
    vertical_axes: list[VerticalAxis] = Field(default_factory=list)
    quantity_options: list[QuantityOption] = Field(default_factory=list)
    derived_quantity_proposals: list[DerivedQuantityProposal] = Field(default_factory=list)
    provisional_strategy: str
    # Agent-chosen downstream decomposition mode (required in the schema).
    decomposition_strategy: DecompositionStrategy
    material_evidence_features: list[str] = Field(default_factory=list)
    # The strategist's own account, read by the reviewer: its answers to
    # the checklist, how sure it is, and what it could not settle.
    checklist: list[ChecklistAnswer] = Field(default_factory=list)
    confidence: Literal["sure", "unsure"] = "sure"
    alternatives: list[str] = Field(default_factory=list)
    note_for_reviewer: str = ""

    @field_validator("regime_description", "provisional_strategy")
    @classmethod
    def _filled(cls, value: str) -> str:
        text = _trim(value, 240)
        if not text:
            raise ValueError("must be a non-empty string")
        return text


class TriageItem(BaseModel):
    """One triage disposition for one catalogue feature."""

    model_config = ConfigDict(extra="forbid")

    feature_id: str
    disposition: Literal["review_all_values", "summary_sufficient"]
    explanation: str = ""

    @field_validator("feature_id")
    @classmethod
    def _filled(cls, value: str) -> str:
        text = _trim(value)
        if not text:
            raise ValueError("must be a non-empty string")
        return text

    @model_validator(mode="after")
    def _summary_needs_explanation(self) -> "TriageItem":
        if self.disposition == "summary_sufficient" and not self.explanation.strip():
            raise ValueError("summary_sufficient requires a feature-specific explanation")
        return self


class FeatureTriage(BaseModel):
    """Gemini preliminary triage over the compact catalogue."""

    model_config = _ANSWER

    items: list[TriageItem] = Field(default_factory=list)


class ReviewBatchObservation(BaseModel):
    """Compact notes on one batch of a feature's value distribution."""

    model_config = _ANSWER

    observed_distinctions: list[str] = Field(default_factory=list)
    cautions: list[str] = Field(default_factory=list)


class FeatureReview(BaseModel):
    """One consolidated exhaustive review of a single feature."""

    model_config = _ANSWER

    # Python-owned: stamped with the reviewed feature after the answer.
    feature_id: SkipJsonSchema[str] = ""
    routing_relevance: str
    physical_distinctions_observed: list[str] = Field(default_factory=list)
    cautions: list[str] = Field(default_factory=list)

    @field_validator("routing_relevance")
    @classmethod
    def _filled(cls, value: str) -> str:
        text = _trim(value, 600)
        if not text:
            raise ValueError("must be a non-empty string")
        return text

    @field_validator(
        "physical_distinctions_observed",
        "cautions",
    )
    @classmethod
    def _trim_list(cls, value: list[str]) -> list[str]:
        return [_trim(item, 400) for item in value if _trim(item, 400)]


class MemberQuantity(BaseModel):
    model_config = ConfigDict(extra="forbid")

    member_id: str
    quantity_value: float | None
    quantity_status: QuantityStatus
    source_feature: str | None = None
    source_was_present: bool
    # why a present source still left the member unresolved
    unresolved_reason: str | None = None
