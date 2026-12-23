"""Agent output schemas for the evidence-investigation experiment.

Single source of truth for every LLM-facing contract (spec §5). Python
validates them further in the executor; nothing here interprets values
semantically.
"""

from __future__ import annotations
import ast
import math
import re
from typing import Literal
from pydantic import BaseModel, ConfigDict, Field, PrivateAttr, field_validator, model_validator
from pydantic.json_schema import SkipJsonSchema

Need = Literal["identity", "composition", "quantity", "structure"]
_CLIPPED = " [clipped]"


def _clipped_text(cap: int):
    """Free-text fields are clipped at their cap with a visible marker.

    Narrative overflow (observed live: findings at 1662 chars vs the 1500
    cap) is deterministic under temperature 0, so retries cannot fix it and
    a mission would die on commentary, not on data. Structured fields are
    never clipped - only these narrative ones.
    """

    def _clip(value):
        if isinstance(value, str) and len(value) > cap:
            return value[: cap - len(_CLIPPED)] + _CLIPPED
        return value

    return _clip


class Condition(BaseModel):
    model_config = ConfigDict(extra="forbid")
    feature_id: str
    op: Literal["equals", "in", "contains", "present", "absent"]
    value: str | list[str] | None = None
    # equals: display value == value (str); in: display value in value (list)
    # contains: case-insensitive substring of display value (str)
    # present / absent: member has / has no observed value (value must be None)


# ---------- planner ----------
class Mission(BaseModel):
    model_config = ConfigDict(extra="forbid")
    mission_id: str = Field(max_length=40)  # unique, [a-z0-9_]+
    need: Need
    population: str = Field(max_length=200)  # "all members" or a described group
    # Required, no defaults (live P5, 2026-10-08): the repair turn omitted both on
    # every mission and a default silently made each population "nobody stated".
    population_conditions: list[Condition]
    population_all_members: bool
    question: str = Field(max_length=300)
    look_first: list[str]  # feature ids (real or pseudo)
    oddities: str | None = Field(default=None, max_length=300)
    # Missions the program merged into this one (never written by the planner).
    merged_from: SkipJsonSchema[list[dict]] = []

    # Live P1 (2026-10-08): the planner overran these caps by a few characters
    # on every attempt and wrote hyphenated ids; the class died before any scout.
    _clip_population = field_validator("population", mode="before")(_clipped_text(200))
    _clip_question = field_validator("question", mode="before")(_clipped_text(300))
    _clip_oddities = field_validator("oddities", mode="before")(_clipped_text(300))

    @field_validator("mission_id", mode="before")
    @classmethod
    def _mission_id_shape(cls, value):
        # A label, not a meaning: shaped to [a-z0-9_]+; uniqueness is checked later.
        shaped = (
            re.sub("[^a-z0-9_]+", "_", value.lower()).strip("_")
            if isinstance(value, str)
            else value
        )
        if shaped == "":
            raise ValueError("mission_id must contain a letter or digit")
        return shaped


class IrrelevantFeature(BaseModel):
    model_config = ConfigDict(extra="forbid")
    feature_id: str
    reason: str = Field(max_length=100)
    _clip_reason = field_validator("reason", mode="before")(_clipped_text(100))


class Plan(BaseModel):
    model_config = ConfigDict(extra="forbid")
    hypotheses: str = Field(max_length=800)
    _clip_hypotheses = field_validator("hypotheses", mode="before")(_clipped_text(800))
    missions: list[Mission]  # 4..10 (checked by planner validation)
    irrelevant_features: list[IrrelevantFeature]


# ---------- scouts ----------
class Evidence(BaseModel):
    model_config = ConfigDict(extra="forbid")
    query_ids: list[str]  # tool-trace ids supporting the recipe
    summary: str = Field(max_length=300)


class ValueGroup(BaseModel):
    model_config = ConfigDict(extra="forbid")
    feature_id: str
    values: list[str]
    label: str = Field(max_length=80)
    reason: str = Field(max_length=200)


class IdentityRecipe(BaseModel):
    model_config = ConfigDict(extra="forbid")
    recipe_id: str = Field(max_length=40)
    applies_to: list[Condition]  # AND; [] = all members
    key_features: list[str]  # 1..4, ordered
    value_groups: list[ValueGroup] = []
    yields_to: list[str] = []
    what_it_is: str = Field(max_length=200)
    evidence: Evidence
    confidence: Literal["high", "medium", "low"]


class ReadField(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str = Field(max_length=40)
    meaning: str = Field(max_length=120)
    unit: str | None = Field(default=None, max_length=20)


class ReadExample(BaseModel):
    model_config = ConfigDict(extra="forbid")
    value: str  # a REAL value of the feature, verbatim
    constituents: list[dict[str, str | float | None]]  # keys: "token" + field names


class TotalCheck(BaseModel):
    model_config = ConfigDict(extra="forbid")
    feature_id: str
    si_scale: float
    field: str  # ReadField name to sum
    field_si_scale: float


class CompositionRecipe(BaseModel):
    model_config = ConfigDict(extra="forbid")
    recipe_id: str = Field(max_length=40)
    applies_to: list[Condition]
    source: Literal["material_graph", "text", "features", "identity_is_material"]
    feature_ids: list[str]
    reading_guide: str | None = Field(default=None, max_length=800)
    fields: list[ReadField] = []
    examples: list[ReadExample] = []
    layer_thickness_field: str | None = None
    layer_thickness_si_scale: float | None = None
    fraction_field: str | None = None
    yields_to: list[str] = []
    total_check: TotalCheck | None = None
    evidence: Evidence
    confidence: Literal["high", "medium", "low"]


class Input(BaseModel):
    model_config = ConfigDict(extra="forbid")
    role: str = Field(max_length=30)  # python identifier
    feature_id: str
    si_scale: float
    dimension: Literal["length", "area", "volume", "mass", "density", "count"]


class Constant(BaseModel):
    model_config = ConfigDict(extra="forbid")
    role: str = Field(max_length=30)
    value: float
    dimension: Literal["length", "area", "volume", "mass", "density", "count"]
    source_note: str = Field(max_length=120)


class SourceShape(BaseModel):
    # The fields only. Tools take this loose shape so a scout can explore with a
    # half-written source; the kind rules below bind only recipes (hand-over).
    model_config = ConfigDict(extra="forbid")
    kind: Literal["stated", "derived", "mesh", "each"]
    feature_id: str | None = None  # stated: the feature; mesh: a geom:* key
    si_scale: float | None = None  # stated only
    expression: str | None = None  # derived only
    inputs: list[Input] = []  # derived only
    constants: list[Constant] = []  # derived only


_SOURCE_FIELDS = {
    "stated": ("feature_id", "si_scale"),
    "derived": ("expression", "inputs", "constants"),
    "mesh": ("feature_id",),
    "each": (),
}


class Source(SourceShape):
    # Live P3 (2026-10-08): a scout spent 16 checks guessing a mesh key because
    # the error did not name the legal values. Every message names the fix.
    @model_validator(mode="after")
    def _kind_rules(self):
        allowed = _SOURCE_FIELDS[self.kind]
        given = [
            f
            for f in ("feature_id", "si_scale", "expression", "inputs", "constants")
            if getattr(self, f) not in (None, [])
        ]
        if extra := [f for f in given if f not in allowed]:
            raise ValueError(f"a {self.kind} source takes only {list(allowed)}; remove {extra}")
        if self.kind == "stated":
            scale = self.si_scale
            if not self.feature_id or scale is None or not math.isfinite(scale) or scale <= 0:
                raise ValueError(
                    "a stated source needs feature_id and si_scale, a finite number > 0"
                )
        elif self.kind == "derived":
            if not self.inputs:
                raise ValueError("derived_without_inputs: a derived source needs inputs")
            if not self.expression:
                raise ValueError("a derived source needs an expression over its roles")
            try:
                tree = ast.parse(self.expression, mode="eval")
                names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
            except SyntaxError as exc:
                raise ValueError(f"invalid expression {self.expression!r}: {exc.msg}") from exc
            roles = {i.role for i in self.inputs} | {c.role for c in self.constants}
            if names - roles - {"pi"} or roles - names:
                raise ValueError(
                    f"expression names {sorted(names)} must equal the roles {sorted(roles)} (pi allowed)"
                )
        elif self.kind == "mesh" and self.feature_id not in GEOM_DIMENSION:
            raise ValueError(f"a mesh source needs feature_id, one of {sorted(GEOM_DIMENSION)}")
        return self


class QuantityRecipe(BaseModel):
    model_config = ConfigDict(extra="forbid")
    recipe_id: str = Field(max_length=40)
    applies_to: list[Condition]
    body: str = Field(max_length=80)  # description only; bookkeeping uses scope
    scope: str = Field(max_length=80)  # "whole" or a constituent token
    posture: Literal["bill", "linked"]
    dimension: Literal["count", "length", "area", "volume", "mass"]
    rungs: list[Source]  # 1..4, priority order
    cross_checks: list[Source] = []  # never billed
    # What a volume measures; required for volume (checked at hand-over).
    volume_is: Literal["net_material", "drawn_outline"] | None = Field(
        default=None,
        description="volume recipes only: 'net_material' when the number measures the "
        "material itself, 'drawn_outline' when it is the drawn envelope, which may "
        "include voids or hollows",
    )
    evidence: Evidence
    confidence: Literal["high", "medium", "low"]

    @model_validator(mode="after")
    def _rung_rules(self):
        if self.volume_is is not None and self.dimension != "volume":
            raise ValueError("volume_is belongs only to a volume recipe; remove it")
        kinds = [s.kind for s in self.rungs]
        if "each" in kinds and (kinds != ["each"] or self.dimension != "count"):
            raise ValueError("'each' is legal only as the sole rung of a count recipe")
        orders = [{"stated": 0, "derived": 1, "mesh": 2}[k] for k in kinds if k != "each"]
        if orders != sorted(orders):
            raise ValueError("rung kinds must be in stated -> derived -> mesh order")
        for source in self.rungs + self.cross_checks:
            if source.kind == "mesh" and GEOM_DIMENSION[source.feature_id] != self.dimension:
                raise ValueError(
                    f"mesh feature {source.feature_id} does not measure dimension {self.dimension}"
                )
            if source.kind == "stated" and source.feature_id.startswith("geom:"):
                raise ValueError("a geom:* measure is read with kind 'mesh', not 'stated'")
        if any(s.kind == "each" for s in self.cross_checks):
            raise ValueError("cross_check cannot be 'each'")
        return self


GEOM_DIMENSION = {
    "geom:volume_m3": "volume",
    "geom:surface_area_m2": "area",
    "geom:principal_length_m": "length",
}


class ExclusionRecipe(BaseModel):
    model_config = ConfigDict(extra="forbid")
    recipe_id: str = Field(max_length=40)
    applies_to: list[Condition]
    all_members: bool = False  # must be true to allow applies_to == []
    reason: Literal["no_physical_body"]
    explanation: str = Field(max_length=300)
    evidence: Evidence


class Caution(BaseModel):
    model_config = ConfigDict(extra="forbid")
    caution_id: str = Field(max_length=40)
    applies_to: list[Condition]
    all_members: bool = False
    about_features: list[str] = []
    text: str = Field(max_length=300)
    evidence: Evidence
    _clip_text = field_validator("text", mode="before")(_clipped_text(300))


class MaterialProperties(BaseModel):
    model_config = ConfigDict(extra="forbid")
    token_id: str
    material_en: str = Field(max_length=120)
    family: str = Field(max_length=40)
    identity_resolved: bool
    density_kg_m3: float | None = None
    areal_mass_kg_m2: float | None = None
    linear_mass_kg_m: float | None = None
    solid_fraction: float | None = None
    basis: Literal["stated_in_model", "typical_value", "unknown"]
    note: str | None = Field(default=None, max_length=200)
    _clip_note = field_validator("note", mode="before")(_clipped_text(200))


class PropertiesBatch(BaseModel):
    model_config = ConfigDict(extra="forbid")
    items: list[MaterialProperties]


class NeedNote(BaseModel):
    model_config = ConfigDict(extra="forbid")
    need: Need
    text: str = Field(max_length=300)
    query_ids: list[str] = []
    _clip_text = field_validator("text", mode="before")(_clipped_text(300))


_RECIPE_LISTS = {
    "identity": (IdentityRecipe, "identity", "recipe_id"),
    "composition": (CompositionRecipe, "composition", "recipe_id"),
    "quantity": (QuantityRecipe, "quantity", "recipe_id"),
    "exclusions": (ExclusionRecipe, "exclusion", "recipe_id"),
    "cautions": (Caution, "caution", "caution_id"),
}


class ScoutReport(BaseModel):
    model_config = ConfigDict(extra="forbid")
    mission_id: str
    findings: str = Field(max_length=1500)
    identity: list[IdentityRecipe] = []
    composition: list[CompositionRecipe] = []
    quantity: list[QuantityRecipe] = []
    exclusions: list[ExclusionRecipe] = []
    cautions: list[Caution] = []
    open_questions: list[str] = []
    notes_for_other_needs: list[NeedNote] = []
    # Recipes rejected at parse time (v3 loader or hand-over), keyed like the
    # executor's validation errors, so they are reported and never executed.
    _compatibility_errors: dict = PrivateAttr(default_factory=dict)

    @model_validator(mode="wrap")
    @classmethod
    def _drop_invalid_recipes(cls, data, handler):
        # Live P3 (2026-10-08): one cross-check with the wrong dimension made the
        # whole report unparseable and a scout's 14 checked recipes were lost.
        # An invalid recipe is dropped here and reported; the rest survives.
        rejected = {}
        if isinstance(data, dict):
            data = dict(data)
            for field, (model, kind, id_key) in _RECIPE_LISTS.items():
                kept = []
                for item in data.get(field) or []:
                    try:
                        kept.append(model.model_validate(item) if isinstance(item, dict) else item)
                    except ValueError as exc:
                        key = f"{data.get('mission_id')}/{item.get(id_key, '?')}:{kind}"
                        rejected[key] = [f"rejected_at_handover: {exc}"]
                data[field] = kept
        report = handler(data)
        report._compatibility_errors.update(rejected)
        return report

    @field_validator("open_questions")
    @classmethod
    def _open_questions_short(cls, value: list[str]) -> list[str]:
        clip = _clipped_text(200)
        return [clip(item) for item in value]

    _clip_findings = field_validator("findings", mode="before")(_clipped_text(1500))


# ---------- reader ----------
class ReadConstituent(BaseModel):
    model_config = ConfigDict(extra="forbid")
    token: str
    values: dict[str, float | str | None]  # keys = recipe field names


class ReadValue(BaseModel):
    model_config = ConfigDict(extra="forbid")
    value_id: str  # id given in the request
    constituents: list[ReadConstituent]
    note: str | None = Field(default=None, max_length=200)


class ReadBatch(BaseModel):
    model_config = ConfigDict(extra="forbid")
    readings: list[ReadValue]


def load_v3_report(payload: dict) -> ScoutReport:
    """Artifact compatibility only; never used on fresh agent outputs."""
    import copy

    data = copy.deepcopy(payload)
    kept = []
    cautions = data.setdefault("cautions", [])
    for exclusion in data.get("exclusions", []):
        exclusion.pop("carrier", None)
        if exclusion["reason"] == "no_physical_body":
            kept.append(exclusion)
        else:
            cautions.append(
                dict(
                    caution_id=exclusion["recipe_id"],
                    applies_to=exclusion["applies_to"],
                    all_members=exclusion.get("all_members", False),
                    about_features=[],
                    text=f"[from v3 exclusion {exclusion['reason']}] {exclusion['explanation']}",
                    evidence=exclusion["evidence"],
                )
            )
    data["exclusions"] = kept
    errors, quantities = {}, []
    for recipe in data.get("quantity", []):
        try:
            for key in ("rungs", "cross_checks"):
                recipe[key] = [
                    {k: v for k, v in s.items() if v is not None and v != []}
                    for s in recipe.get(key, [])
                ]
            QuantityRecipe.model_validate(recipe)
            quantities.append(recipe)
        except ValueError as exc:
            errors[data["mission_id"] + "/" + recipe["recipe_id"] + ":quantity"] = [
                "v3_source_invalid:" + str(exc)
            ]
    data["quantity"] = quantities
    report = ScoutReport.model_validate(data)
    report._compatibility_errors.update(errors)
    return report
