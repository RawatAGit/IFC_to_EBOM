"""Pydantic contract for the Strategic Decomposition Blueprint.

The blueprint is the agent-authored bridge between horizontal feature
discovery (advisory, evidence-audited) and downstream QTO/EPD execution.
Python validates shape, grounds every formula variable against the
horizontal policy, partitions rows by agent-authored branch predicates,
and sandbox-evaluates the arithmetic — it never authors or silently
repairs a component itself.

Hierarchical ``PartitionBranch`` records bind components to disjoint
member subsets (the column double-count fix). Legacy payloads that
still emit a flat ``components`` list are accepted as
``default_components``.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

DecompositionStrategy = Literal[
    "layer_stack",           # Multi-layer sandwich (walls, roofs, layered floors)
    "direct_product",         # Assembled unit (windows, doors, valves, luminaires)
    "monolithic",            # Bulk solid (beams, columns, mass timber, slabs)
    "linear_shell",          # Thin-walled pipes, ducts, conduits
    "recipe_companion",      # Host material + companion ratio (rebar, mortar, studs)
    "hierarchical_assembly", # Parent container requiring child part rollup (curtain walls)
    "exempt",                # Non-physical voids, spaces, metadata tags (0 carbon)
    "custom_composed",       # Novel hybrid (elevators, green roofs, solar facades)
]

DeclaredUnit = Literal["kg", "m3", "m2", "m", "piece"]

# Architect assertions retired 2026-09-19: downstream recipe/EPD agents are
# the authority for these; the blueprint only transports them for legacy
# artifacts. Never required, never re-asked of the model.
_MAX_SHORT_TEXT = 180
_LEGACY_COMPONENT_KEYS = (
    "required_variables",
    "epd_matching_protocol",
    "epd_search_anchor",
    "density_kg_m3",
)


def _truncate(value: Any, limit: int = _MAX_SHORT_TEXT) -> Any:
    if isinstance(value, str) and len(value) > limit:
        return value[:limit]
    return value


class HorizontalReconsideration(BaseModel):
    """Explicit Gemini departure from an advisory horizontal ColumnDecision."""

    model_config = ConfigDict(extra="forbid")

    feature_id: str
    original_action: str
    new_use: str
    reason: str

    @field_validator("feature_id", "original_action", "new_use", "reason")
    @classmethod
    def _non_empty(cls, value: str) -> str:
        text = (value or "").strip()
        if not text:
            raise ValueError("must be a non-empty string")
        return text

    @field_validator("reason", "new_use", mode="before")
    @classmethod
    def _cap_text(cls, value: Any) -> Any:
        return _truncate(value)


class UnresolvedRisk(BaseModel):
    """Machine-traceable open question owned by a downstream stage."""

    model_config = ConfigDict(extra="forbid")

    risk_id: str
    description: str
    blocking_stage: str | None = None
    required_filter: str | None = None
    required_evidence: str | None = None
    status: str = "open"

    @field_validator("risk_id")
    @classmethod
    def _non_empty_risk(cls, value: str) -> str:
        text = (value or "").strip()
        if not text:
            raise ValueError("must be a non-empty string")
        return text

    @field_validator("description", mode="before")
    @classmethod
    def _cap_description(cls, value: Any) -> Any:
        return _truncate(value)


class ComponentSpecification(BaseModel):
    """One billable quantity basis: name + declared unit + formula.

    The architect no longer asserts EPD protocol, search anchors, densities,
    or a variable echo list — the AST sandbox extracts formula names and the
    downstream recipe/EPD stages own those decisions. Legacy payloads
    carrying the retired keys still load: the keys are dropped, and a
    legacy ``rationale`` survives as a truncated ``note``.
    """

    model_config = ConfigDict(extra="forbid")

    component_name: str
    target_declared_unit: DeclaredUnit
    qto_formula: str  # Safe Python arithmetic (ternary + comparisons allowed)
    note: str | None = Field(default=None)
    billing_posture: Literal["bill", "linked", "decline", "review"] | None = Field(default=None)
    upstream_rationale: str | None = Field(default=None)
    # linked: another measure of the body the named billed component
    # measures. Evaluated per leaf and carried on that component's rows
    # (for EPDs declared in other units); never billed on its own.
    linked_to: str | None = Field(default=None)
    # The physical body or constituent the strategist said this quantity
    # measures, passed on so recipe agents can map layers to it.
    body: str | None = Field(default=None)

    @model_validator(mode="after")
    def _linked_names_partner(self) -> "ComponentSpecification":
        if (self.billing_posture == "linked") != bool(self.linked_to):
            raise ValueError("linked_to is required exactly when billing_posture is linked")
        return self

    @field_validator("note", mode="before")
    @classmethod
    def _cap_note(cls, value: Any) -> Any:
        return _truncate(value)

    @model_validator(mode="before")
    @classmethod
    def _accept_legacy_keys(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        payload = {k: v for k, v in data.items() if k not in _LEGACY_COMPONENT_KEYS}
        if "note" not in payload and isinstance(data.get("rationale"), str):
            payload["note"] = data["rationale"][:_MAX_SHORT_TEXT]
        payload.pop("rationale", None)
        return payload


class TreeSplitStep(BaseModel):
    model_config = ConfigDict(extra="forbid")

    step_order: int
    feature_id: str
    reason: str

    @field_validator("reason", mode="before")
    @classmethod
    def _cap_reason(cls, value: Any) -> Any:
        return _truncate(value)

    @model_validator(mode="before")
    @classmethod
    def _drop_legacy_split_type(cls, data: Any) -> Any:
        if isinstance(data, dict):
            payload = dict(data)
            payload.pop("split_type", None)
            return payload
        return data


class PartitionBranch(BaseModel):
    """One disjoint member subset and the components billed on it.

    ``predicate_feature_id IN match_values`` is evaluated as exact
    string membership against the feature's display/text/numeric
    renderings. Python never infers the predicate or the values.
    """

    model_config = ConfigDict(extra="forbid")

    branch_id: str
    predicate_feature_id: str
    match_values: list[str]
    components: list[ComponentSpecification]
    rationale: str = ""

    @field_validator("rationale", mode="before")
    @classmethod
    def _cap_rationale(cls, value: Any) -> Any:
        return _truncate(value)

    @field_validator("match_values", mode="before")
    @classmethod
    def _stringify_match_values(cls, value: Any) -> list[str]:
        if value is None:
            return []
        if not isinstance(value, list):
            raise TypeError("match_values must be a list")
        return [str(item) for item in value]

    @field_validator("branch_id", "predicate_feature_id")
    @classmethod
    def _non_empty(cls, value: str) -> str:
        text = (value or "").strip()
        if not text:
            raise ValueError("must be a non-empty string")
        return text


class StrategyBlueprint(BaseModel):
    model_config = ConfigDict(extra="forbid")

    ifc_class: str
    decomposition_strategy: DecompositionStrategy
    strategy_rationale: str = ""

    @field_validator("strategy_rationale", mode="before")
    @classmethod
    def _cap_strategy_rationale(cls, value: Any) -> Any:
        return _truncate(value)
    tree_split_hierarchy: list[TreeSplitStep] = Field(default_factory=list)
    branches: list[PartitionBranch] = Field(default_factory=list)
    default_components: list[ComponentSpecification] = Field(default_factory=list)
    unresolved_risks: list[UnresolvedRisk] = Field(default_factory=list)
    horizontal_reconsiderations: list[HorizontalReconsideration] = Field(default_factory=list)
    material_evidence_features: list[str] = Field(default_factory=list)

    @field_validator("unresolved_risks", mode="before")
    @classmethod
    def _coerce_unresolved_risks(cls, value: Any) -> Any:
        """Legacy blueprints emitted bare strings; wrap them with a stable id."""
        if value is None:
            return []
        if not isinstance(value, list):
            raise TypeError("unresolved_risks must be a list")
        coerced: list[Any] = []
        for index, item in enumerate(value):
            if isinstance(item, str):
                text = item.strip()
                if not text:
                    continue
                coerced.append(
                    {
                        "risk_id": f"legacy_{index + 1}",
                        "description": text,
                    }
                )
            else:
                coerced.append(item)
        return coerced

    @model_validator(mode="before")
    @classmethod
    def _accept_legacy_flat_components(cls, data: Any) -> Any:
        """Map the pre-branch ``components`` key onto ``default_components``.

        A flattened ``components`` view is a Python property, not a schema
        field, so it is stripped before extra=forbid validation.
        """
        if not isinstance(data, dict):
            return data
        payload = dict(data)
        legacy = payload.pop("components", None)
        if legacy is not None and "default_components" not in payload:
            payload["default_components"] = legacy
        issues = payload.pop("unresolved_issues", None)
        if issues is not None and "unresolved_risks" not in payload:
            payload["unresolved_risks"] = issues
        return payload

    @property
    def components(self) -> list[ComponentSpecification]:
        """Flattened view: default components then every branch, in order."""
        out = list(self.default_components)
        for branch in self.branches:
            out.extend(branch.components)
        return out

    def components_for_scope(self, *, branch_id: str | None = None) -> list[ComponentSpecification]:
        if branch_id is None:
            return list(self.default_components)
        for branch in self.branches:
            if branch.branch_id == branch_id:
                return list(branch.components)
        return []
