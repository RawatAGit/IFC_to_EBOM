"""v5 contracts: one general rule shape, flexible content (plan QTO_V5 §1, WP2).

A NodeRule says, for the members of one population inside its node, which rows to
emit. A row is one billed body: a material text, ONE bill quantity (a ladder of
alternatives, the first positive value wins) and linked readings of the same body
(never billed; facts, checks and unit conversion). Rows are emitted per member, per
child element, per reading of a text value, or per layer of the member's material
graph.

D1: a linked reading in the bill's unit is compared with the bill
(2x = contradiction). A reading the scout marks ``comparable: false`` measures another
quantity of the body on purpose; it needs a ``reason`` and a checkable ``relation``
(the expected linked value computed from the bill), which Python evaluates per member.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field
from pydantic.json_schema import SkipJsonSchema

from ifc_lca.engine.contracts_core import Condition, ReadExample, ReadField

Unit = Literal["count", "m", "m2", "m3", "kg"]
Dimension = Literal["length", "area", "volume", "mass", "density", "count"]
UNIT_DIMENSION = {"count": "count", "m": "length", "m2": "area", "m3": "volume", "kg": "mass"}
BILL_ROLE = "bill"  # reserved name in a relation: the billed value of the same body (SI)
FAMILY_UNKNOWN = "UNKNOWN"  # contract value: the scout cannot tell the family (H3b)


class Ref(BaseModel):
    """One named input of an expression."""

    model_config = ConfigDict(extra="forbid")
    role: str = Field(description="name used in the expression (python identifier)")
    scope: Literal["self", "parent", "children_sum", "child", "row"] = Field(
        description=(
            "self: the member's own feature; parent: its parent element's feature; "
            "children_sum: sum over its children (optionally filtered by child_where); "
            "child: the row's child (only when for_each=child); "
            "row: a field of the row's reading or material layer (for_each=reading/material_layer)"
        )
    )
    feature_id: str = Field(description="feature id, or the reading/layer field name for scope=row")
    si_scale: float = Field(description="factor converting the stored number to SI (mm->m: 0.001)")
    dimension: Dimension
    child_where: list[Condition] = Field(
        default=[], description="children_sum only: conditions on the children's features"
    )


class Constant(BaseModel):
    model_config = ConfigDict(extra="forbid")
    role: str
    value: float
    dimension: Dimension
    note: str


class Relation(BaseModel):
    """The expected value of a linked reading, computed from the bill (D1)."""

    model_config = ConfigDict(extra="forbid")
    expression: str = Field(
        description="expected linked value; the name 'bill' is the billed value of the body (SI), "
        "other names are inputs/constants (e.g. '2 * bill', 'bill / n')"
    )
    inputs: list[Ref] = []
    constants: list[Constant] = []


class Quantity(BaseModel):
    """An expression over roles; a single role name is fine."""

    model_config = ConfigDict(extra="forbid")
    expression: str
    inputs: list[Ref]
    constants: list[Constant] = []
    unit: Unit
    label: str = Field(default="", description="short name for this alternative, e.g. 'stated net volume'")
    # ---- linked readings only ----
    level: Literal["body", "member"] = Field(
        default="body",
        description=(
            "linked only: body = a reading of this row's body; member = a reading of the whole "
            "member (inputs from the member, its parent or its summed children), compared with "
            "the SUM of the member's bodies of this row"
        ),
    )
    comparable: bool = Field(
        default=True,
        description=(
            "linked only: true when the reading measures the SAME quantity as the bill (a gap "
            "beyond 2x is a contradiction). false when it measures another quantity of the body "
            "on purpose; then give reason and relation"
        ),
    )
    reason: str = Field(default="", description="linked only, comparable=false: why it is another quantity")
    relation: Relation | None = Field(
        default=None,
        description="linked only, comparable=false: the expected linked value computed from the bill",
    )


class Material(BaseModel):
    """Where the row's constituent text comes from."""

    model_config = ConfigDict(extra="forbid")
    source: Literal["literal", "self", "child", "row_token", "parent"]
    value: str | None = Field(
        default=None,
        description="literal: the text; self/child/parent: the feature id whose value names it; row_token: none",
    )


class FamilyOf(BaseModel):
    """One material text of a row and its family (night 10-10: a family set once per row tagged
    timber battens of a steel frame as steel)."""

    model_config = ConfigDict(extra="forbid")
    material_text: str = Field(description="a material text exactly as the row emits it")
    family: str = Field(description="its material family in capitals")


class RowSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")
    row_id: str
    for_each: Literal["member", "child", "reading", "material_layer"]
    child_where: list[Condition] = Field(
        default=[], description="for_each=child: which children (conditions on child features)"
    )
    reading_feature: str | None = Field(
        default=None, description="for_each=reading: the member's text feature to read into constituents"
    )
    reading_guide: str | None = None
    fields: list[ReadField] = []
    examples: list[ReadExample] = []
    material: Material
    material_family: str = Field(
        default="",
        description="the body's material family in capitals (use a family of the unit table when one fits); "
        "the default for material texts not in family_by_material. UNKNOWN (or empty) when you cannot "
        "tell: such rows go to a person",
    )
    family_by_material: list[FamilyOf] = Field(
        default=[],
        description="when the row's bodies are of different materials: the family of each material text",
    )
    body_label: str = Field(
        default="",
        description=(
            "for_each=member: a short label of the member's body this row bills (e.g. frame, glazing); "
            "two billed rows of one member with the same label bill the same body twice"
        ),
    )
    measures: str = Field(
        description="which physical body the bill number measures, in plain words"
    )
    bill: list[Quantity] = Field(description="ladder: tried in order, first positive value is billed")
    solid_fraction: float | None = Field(
        default=None,
        description=(
            "m3 bills only: when the billed number is an outline or zone that the material fills only "
            "partly, your estimate of the filled share (0 < f < 1). The program bills outline x f, keeps "
            "the outline as a linked reading and sends the row to a person"
        ),
    )
    solid_fraction_basis: str = Field(default="", description="the evidence for solid_fraction")
    linked: list[Quantity] = Field(
        default=[], description="other readings of the SAME body (or the whole member), not billed"
    )


class NodeRule(BaseModel):
    model_config = ConfigDict(extra="forbid")
    rule_id: str
    population_all_members: bool = Field(default=False, description="true = every member of YOUR node")
    population_any_of: list[list[Condition]] = Field(
        default=[], description="groups of conditions; a member belongs if it meets every condition of one group"
    )
    identity_features: list[str] = Field(
        default=[], description="the member's features that together say what it is (grouping key for EPD)"
    )
    no_body: bool = Field(
        default=False,
        description="true when these members have nothing physical to bill here (say why in reason)",
    )
    reason: str = ""
    rows: list[RowSpec] = []


class NodeReport(BaseModel):
    model_config = ConfigDict(extra="forbid")
    node_id: str
    findings: str
    rules: list[NodeRule]
    open_questions: list[str] = []


class Node(BaseModel):
    model_config = ConfigDict(extra="forbid")
    node_id: str
    population_all_members: bool = False
    population_any_of: list[list[Condition]] = []
    population_remainder: bool = Field(
        default=False,
        description="true (at most one node) = every member no other node takes; leave the other two empty",
    )
    what_it_seems_to_be: str
    questions: list[str]
    look_first: list[str]


class Plan(BaseModel):
    model_config = ConfigDict(extra="forbid")
    hypotheses: str
    nodes: list[Node]
    fallback: SkipJsonSchema[str | None] = None  # set by Python when the planner failed (WP1.2/1.3)


class CloserDecision(BaseModel):
    model_config = ConfigDict(extra="forbid")
    rule_id: str
    row_id: str | None = Field(default=None, description="null = the whole rule")
    decision: Literal["hand_over", "review"]
    reason: str
    review_members: list[str] = Field(
        default=[],
        description="hand_over only: member tokens of this rule/row a person must still see (a minority)",
    )
    review_where: list[list[Condition]] = Field(
        default=[],
        description="hand_over only: groups of conditions selecting members of this rule/row for a person",
    )
    facts_cited: list[str] = Field(
        default=[],
        description="hand_over: the fact_id values (from the facts) that show the number measures the body",
    )


class CheckAnswer(BaseModel):
    """The closer's answer to one listed check (WP4.2): outliers, not-comparable claims,
    excluded members with a shape."""

    model_config = ConfigDict(extra="forbid")
    check_id: str
    verdict: Literal["accept", "review"]
    members: list[str] = Field(default=[], description="the members answered; empty = every listed member")
    reason: str
    facts_cited: list[str] = Field(default=[], description="accept: the fact_id / check_id values that clear it")


class CloserReport(BaseModel):
    model_config = ConfigDict(extra="forbid")
    summary: str
    decisions: list[CloserDecision]
    answers: list[CheckAnswer] = []
