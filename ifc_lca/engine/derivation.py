"""General derived-quantity resolution for the exhaustive class router.

A poorly covered direct quantity basis can often be computed from other
catalogue features. Who owns what:

- The regime strategist (agent) proposes the physical reading: which
  features combine, what dimension each input carries, and what SI scale
  converts its native unit. Reading a foreign-language pset column as
  "thickness, millimetres" is domain knowledge and remains with the agent.
- Python owns everything mechanical: a small dimensional algebra checks
  that the proposed expression actually combines to the target dimension,
  host-known geometry keys are cross-checked against the declared
  dimension, the expression is evaluated per member inside the shared
  AST sandbox with SI-scaled inputs, and coverage is recomputed from raw
  values. Agent-claimed coverage is never copied.

There is deliberately no closed list of formulas: any arithmetic
expression over declared inputs that is dimensionally consistent with
the target basis is accepted. Addition and subtraction are legal only
between operands of the SAME dimension; integer powers and the
dimensionless constant pi are supported (annulus cross-sections such
as ``pi/4 * (outer**2 - inner**2) * length`` verify dimensionally).
A physical constant such as a density is declared as a named constant
with its dimension, so ``pi/4 * d**2 * length * steel_density`` checks
as a mass; a bare number is always dimensionless.
"""

from __future__ import annotations

import ast
import math
from dataclasses import dataclass
from typing import Any, Iterable, Sequence

from ifc_lca.base.geometry import GEOM_PRINCIPAL_LENGTH, GEOM_SURFACE_AREA, GEOM_VOLUME
from ifc_lca.base.models import FeatureData, FeatureValue
from ifc_lca.core.physics.ast_sandbox import CONSTANTS, FormulaError, SafeFormulaEvaluator
from ifc_lca.core.physics.quantities import _ABSENT, merge_values, numeric_value
from ifc_lca.engine.routing_models import DerivedQuantityProposal, QuantityOption, RegimeStrategy

_SANDBOX = SafeFormulaEvaluator()


@dataclass(frozen=True)
class Dimension:
    """Exponent vector over base dimensions length (L) and mass (M)."""

    length: int = 0
    mass: int = 0

    def __mul__(self, other: "Dimension") -> "Dimension":
        return Dimension(self.length + other.length, self.mass + other.mass)

    def __truediv__(self, other: "Dimension") -> "Dimension":
        return Dimension(self.length - other.length, self.mass - other.mass)

    def __pow__(self, exponent: int) -> "Dimension":
        return Dimension(self.length * exponent, self.mass * exponent)

    def __eq__(self, other: object) -> bool:
        return (
            isinstance(other, Dimension)
            and self.length == other.length
            and self.mass == other.mass
        )

    def __hash__(self) -> int:
        return hash((self.length, self.mass))

    def display(self) -> str:
        parts = []
        if self.length:
            parts.append(f"L{self.length}" if self.length != 1 else "L")
        if self.mass:
            parts.append(f"M{self.mass}" if self.mass != 1 else "M")
        return "[" + "·".join(parts) + "]" if parts else "[1]"


BASIS_DIMENSIONS: dict[str, Dimension] = {
    "length": Dimension(length=1),
    "area": Dimension(length=2),
    "volume": Dimension(length=3),
    "mass": Dimension(mass=1),
    "density": Dimension(length=-3, mass=1),
    "count": Dimension(),
}

_GEOMETRY_DIMENSION_BY_KEY: dict[str, str] = {
    GEOM_VOLUME: "volume",
    GEOM_SURFACE_AREA: "area",
    GEOM_PRINCIPAL_LENGTH: "length",
}

_BASIS_TOKENS_DESC = (
    "length [L], area [L2], volume [L3], mass [M], density [M/L3], count [1]"
)


class DimensionError(ValueError):
    """The proposed expression does not combine to the target dimension."""


def _expression_dimension(expression: str, declared: dict[str, Dimension]) -> Dimension:
    """Dimension of an arithmetic expression over declared input roles.

    Supports the sandbox arithmetic subset that carries dimension:
    names (declared roles plus the dimensionless sandbox constants such
    as ``pi``), numeric constants, ``*``, ``/``, unary +/-, ``+``/``-``
    between operands of the SAME dimension, and integer powers
    (``x ** 2``) with a literal integer exponent.
    """
    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError as exc:
        raise DimensionError(f"expression syntax error: {exc.msg}") from exc

    def _int_exponent(node: ast.AST) -> int | None:
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
            inner = _int_exponent(node.operand)
            if inner is None:
                return None
            return -inner if isinstance(node.op, ast.USub) else inner
        if isinstance(node, ast.Constant) and isinstance(node.value, int) and not isinstance(
            node.value, bool
        ):
            return node.value
        return None

    def walk(node: ast.AST) -> Dimension:
        if isinstance(node, ast.Expression):
            return walk(node.body)
        if isinstance(node, ast.Constant):
            if isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
                return Dimension()
            raise DimensionError("only numeric constants are dimensionally meaningful")
        if isinstance(node, ast.Name):
            if node.id in declared:
                return declared[node.id]
            if node.id in CONSTANTS:  # dimensionless sandbox constants (pi)
                return Dimension()
            raise DimensionError(f"unknown input role {node.id!r} in expression")
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
            return walk(node.operand)
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult):
            return walk(node.left) * walk(node.right)
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
            return walk(node.left) / walk(node.right)
        if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub)):
            left, right = walk(node.left), walk(node.right)
            if left != right:
                raise DimensionError(
                    f"cannot {'add' if isinstance(node.op, ast.Add) else 'subtract'} "
                    f"{left.display()} and {right.display()} — operands of an "
                    "expression must share one dimension"
                )
            return left
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow):
            exponent = _int_exponent(node.right)
            if exponent is None:
                raise DimensionError(
                    "exponent of ** must be a literal integer for the dimension "
                    "to be computable"
                )
            return walk(node.left) ** exponent
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "floor"
        ):
            if len(node.args) != 1 or node.keywords:
                raise DimensionError("floor() takes exactly one positional argument")
            inner = walk(node.args[0])
            if inner != Dimension():
                raise DimensionError(
                    f"floor() requires a dimensionless argument, got {inner.display()}"
                )
            return Dimension()
        raise DimensionError(
            "expression must combine input roles with *, /, same-dimension "
            "+ and -, integer powers, floor() of a dimensionless value, "
            "and numeric constants only"
        )

    return walk(tree)


def constant_values(constants: dict[str, Any]) -> dict[str, float]:
    """role -> SI value of each named constant of a derivation."""
    return {role: c.value * c.si_scale for role, c in constants.items()}


def proposal_dimension_errors(proposal: DerivedQuantityProposal) -> list[str]:
    """Structural + dimensional checks usable from validate_regime_strategy."""
    errors: list[str] = []
    target = BASIS_DIMENSIONS.get(proposal.target_basis)
    if target is None:
        errors.append(
            f"target_basis {proposal.target_basis!r} is not a known dimension "
            f"({_BASIS_TOKENS_DESC})"
        )
        return errors
    # A declared role the expression never reads changes nothing but would
    # shrink coverage (members lacking it count as unmeasured) or fail an
    # input check it plays no part in: drop it before checking anything.
    try:
        expression_names = _SANDBOX.names(proposal.expression)
    except Exception:  # unparsable: the dimension check below reports it
        expression_names = set(proposal.inputs) | set(proposal.constants)
    for role in set(proposal.inputs) - expression_names:
        del proposal.inputs[role]
    for role in set(proposal.constants) - expression_names:
        del proposal.constants[role]
    declared: dict[str, Dimension] = {}
    for role, spec in proposal.inputs.items():
        dim = BASIS_DIMENSIONS.get(spec.dimension)
        if dim is None:
            errors.append(
                f"input role {role!r} declares unknown dimension {spec.dimension!r}"
            )
            continue
        for feature_id, _ in spec.sources():
            host_dim = _GEOMETRY_DIMENSION_BY_KEY.get(feature_id)
            if host_dim is not None and host_dim != spec.dimension:
                errors.append(
                    f"input role {role!r} declares {spec.dimension!r} but "
                    f"{feature_id!r} is a host geometry key measuring {host_dim!r}"
                )
        declared[role] = dim
    for role, constant in proposal.constants.items():
        declared[role] = BASIS_DIMENSIONS[constant.dimension]
    if errors:
        return errors
    try:
        combined = _expression_dimension(proposal.expression, declared)
    except DimensionError as exc:
        errors.append(f"derivation expression rejected: {exc}")
        return errors
    if combined != target:
        errors.append(
            f"expression {proposal.expression!r} combines to {combined.display()}, "
            f"not the target {proposal.target_basis} {target.display()}"
        )
    return errors


def option_target_role(
    option: QuantityOption,
    policy_basis: dict[str, str] | None = None,
) -> str | None:
    """Canonical basis token an option measures, when it can be established.

    Host-semantic geometry keys decide first; the horizontal policy's
    quantity_basis is the fallback. Options whose role cannot be
    established stay None and receive no derivation rescue.
    """
    if option.is_derived:
        return option.target_dimension
    for feature_id in option.source_features:
        role = _GEOMETRY_DIMENSION_BY_KEY.get(feature_id)
        if role is not None:
            return role
    basis = (policy_basis or {}).get(option.source_features[0]) if option.source_features else None
    return basis if basis in BASIS_DIMENSIONS else None


def evaluate_derivation(
    *,
    data: FeatureData,
    members: Sequence[str],
    overlay: dict[str, dict[str, FeatureValue]] | None,
    proposal: DerivedQuantityProposal,
) -> dict[str, Any]:
    """Per-member sandboxed evaluation; same row shape as
    evaluate_source_features, plus derived provenance and computed values."""
    merged = merge_values(data, overlay or {})
    roles = list(proposal.inputs)
    inputs = proposal.inputs
    constants = constant_values(proposal.constants)
    rows: list[dict[str, Any]] = []
    counts = {"resolved": 0, "legitimate_zero": 0, "unresolved": 0}
    for member in members:
        values: dict[str, float] = dict(constants)
        missing_role: str | None = None
        for role in roles:
            number = None
            for feature_id, scale in inputs[role].sources():
                value = merged.get(feature_id, {}).get(member, _ABSENT)
                raw = numeric_value(value) if value.state in ("observed", "multi") else None
                if raw is not None:
                    number = raw * scale
                    break
            if number is None:
                missing_role = role
                break
            values[role] = number
        if missing_role is not None:
            counts["unresolved"] += 1
            rows.append(
                {
                    "member_id": member,
                    "quantity_value": None,
                    "quantity_status": "unresolved",
                    "source_feature": inputs[missing_role].feature_id,
                    "source_was_present": False,
                }
            )
            continue
        try:
            computed = _SANDBOX.evaluate(proposal.expression, values)
        except FormulaError:
            counts["unresolved"] += 1
            rows.append(
                {
                    "member_id": member,
                    "quantity_value": None,
                    "quantity_status": "unresolved",
                    "source_feature": None,
                    "source_was_present": True,
                }
            )
            continue
        if not math.isfinite(computed) or computed <= 0:
            # zero/negative/non-finite measures no body: human review
            counts["unresolved"] += 1
            rows.append(
                {
                    "member_id": member,
                    "quantity_value": None,
                    "quantity_status": "unresolved",
                    "source_feature": None,
                    "source_was_present": True,
                    "unresolved_reason": "non_positive_value",
                }
            )
            continue
        counts["resolved"] += 1
        rows.append(
            {
                "member_id": member,
                "quantity_value": float(computed),
                "quantity_status": "resolved",
                "source_feature": "+".join(inputs[role].feature_id for role in roles),
                "source_was_present": True,
            }
        )
    return {
        "source_features": [inputs[role].feature_id for role in roles],
        "is_derived": True,
        "derivation_formula": proposal.expression,
        "derivation_inputs": [f for role in roles for f, _ in inputs[role].sources()],
        "target_dimension": proposal.target_basis,
        "n_members": len(members),
        "n_resolved": counts["resolved"],
        "n_legitimate_zero": counts["legitimate_zero"],
        "n_unresolved": counts["unresolved"],
        "members": rows,
        "note": (
            "Host-computed per member in the AST sandbox with SI-scaled "
            "inputs; agent coverage claims are not used for derived options."
        ),
    }


def verify_derived_proposals(
    *,
    strategy: RegimeStrategy,
    data: FeatureData,
    members: Sequence[str],
    overlay: dict[str, dict[str, FeatureValue]] | None,
    direct_honesty_rows: Sequence[dict[str, Any]],
    policy_basis: dict[str, str] | None = None,
) -> tuple[list[QuantityOption], list[dict[str, Any]], list[dict[str, Any]]]:
    """Convert proposals into derived QuantityOptions Python can stand behind.

    ``direct_honesty_rows`` must align 1:1 with the non-derived entries of
    ``strategy.quantity_options``. A proposal is accepted when it passes
    the dimensional checks and its host-computed evaluation resolves at
    least one member that the same-basis direct options leave unresolved
    (or measures a basis no direct option covers). There is deliberately
    no direct-coverage threshold: a physically valid derivation is judged
    by the additional members it resolves, never by how well-covered the
    direct source already is.
    """
    merged = merge_values(data, overlay or {})
    direct = [option for option in strategy.quantity_options if not option.is_derived]
    # Only billed direct options define what a derivation must rescue: a
    # cross-check reading never makes a billed derivation redundant.
    direct_billed = [option.billing_posture == "bill" for option in direct]

    def _resolved_members(row: dict[str, Any]) -> set[str]:
        return {
            item["member_id"]
            for item in row["members"]
            if item["quantity_status"] != "unresolved"
        }

    if len(direct_honesty_rows) != len(direct):
        raise AssertionError(
            "direct honesty rows must align with the direct quantity options"
        )

    derived_options: list[QuantityOption] = []
    honesty_rows: list[dict[str, Any]] = []
    rejections: list[dict[str, Any]] = []

    for proposal in strategy.derived_quantity_proposals:
        structural = proposal_dimension_errors(proposal)
        if structural:
            rejections.append(
                {
                    "target_basis": proposal.target_basis,
                    "expression": proposal.expression,
                    "inputs": {
                        role: spec.feature_id for role, spec in proposal.inputs.items()
                    },
                    "reason": "; ".join(structural),
                }
            )
            continue
        unknown = [
            feature_id
            for spec in proposal.inputs.values()
            for feature_id, _ in spec.sources()
            if feature_id not in merged
        ]
        if unknown:
            rejections.append(
                {
                    "target_basis": proposal.target_basis,
                    "expression": proposal.expression,
                    "inputs": {
                        role: spec.feature_id for role, spec in proposal.inputs.items()
                    },
                    "reason": f"input features not present in this regime: {unknown}",
                }
            )
            continue
        row = evaluate_derivation(
            data=data,
            members=members,
            overlay=overlay,
            proposal=proposal,
        )
        resolved = _resolved_members(row)
        already_resolved: set[str] = set()
        same_basis = False
        for option, baseline, billed in zip(direct, direct_honesty_rows, direct_billed):
            if not billed or option_target_role(option, policy_basis) != proposal.target_basis:
                continue
            same_basis = True
            already_resolved |= _resolved_members(baseline)
        rescued = resolved - already_resolved
        # Only a billed derivation must rescue members; a linked measure or
        # a cross_check is a second reading, not a gap filler.
        billed = proposal.billing_posture == "bill"
        if not resolved or (same_basis and not rescued and billed):
            reason = (
                "resolves no member the direct options for "
                f"{proposal.target_basis!r} leave unresolved"
                if same_basis
                else "host evaluation resolved zero members"
            )
            rejections.append(
                {
                    "target_basis": proposal.target_basis,
                    "expression": proposal.expression,
                    "inputs": {
                        role: spec.feature_id for role, spec in proposal.inputs.items()
                    },
                    "reason": reason,
                }
            )
            continue
        coverage_pct = len(resolved) / max(1, len(members))
        dim = BASIS_DIMENSIONS[proposal.target_basis]
        derived_options.append(
            QuantityOption(
                basis=f"derived_{proposal.target_basis}",
                source_features=[
                    feature_id
                    for spec in proposal.inputs.values()
                    for feature_id, _ in spec.sources()
                ],
                coverage=(
                    f"{len(resolved)}/{len(members)} ({coverage_pct:.1%}) "
                    "host-computed members with every input observed"
                ),
                limitations=(
                    f"{proposal.expression} (dimensions {dim.display()}); rescues "
                    f"{len(rescued)} members the direct source missed. " + proposal.note
                ).strip(),
                is_derived=True,
                derivation_formula=proposal.expression,
                derivation_inputs=[
                    feature_id
                    for spec in proposal.inputs.values()
                    for feature_id, _ in spec.sources()
                ],
                target_dimension=proposal.target_basis,
                derivation_bindings=dict(proposal.inputs),
                derivation_constants=dict(proposal.constants),
                billing_posture=proposal.billing_posture,
                body=proposal.body,
                emit_downstream=billed,
            )
        )
        honesty_rows.append(row)
    return derived_options, honesty_rows, rejections


def summarize_unresolved(
    *,
    honesty_rows: Sequence[dict[str, Any]],
    quantity_options: Sequence[QuantityOption],
    policy_basis: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Regime-level unresolved metrics over per-option honesty rows.

    - ``unresolved_quantity_members``: members no option (direct or
      derived) resolves — the honest regime-level truth. A member
      resolved by ANY option is not unresolved.
    - ``unresolved_quantity_members_before_derivation``: the same count
      over direct options only, so the derivation contribution is
      visible.
    - ``per_option_unresolved``: per direct option, how many members the
      derived options measuring the same basis rescued.
    """
    rows_by_option = list(zip(quantity_options, honesty_rows))
    all_members: set[str] = set()
    for row in honesty_rows:
        all_members.update(item["member_id"] for item in row["members"])

    def _resolved(row: dict[str, Any]) -> set[str]:
        return {
            item["member_id"]
            for item in row["members"]
            if item["quantity_status"] != "unresolved"
        }

    # Only billed options resolve a member; cross-check readings are
    # comparisons, and declined/review options are not evaluated downstream.
    billed_pairs = [(o, r) for o, r in rows_by_option if o.billing_posture == "bill"]
    direct_pairs = [(o, r) for o, r in billed_pairs if not o.is_derived]
    derived_pairs = [(o, r) for o, r in billed_pairs if o.is_derived]

    resolved_union_direct: set[str] = set()
    for _, row in direct_pairs:
        resolved_union_direct |= _resolved(row)
    resolved_union_all = set(resolved_union_direct)
    for _, row in derived_pairs:
        resolved_union_all |= _resolved(row)

    per_option: list[dict[str, Any]] = []
    for option, row in direct_pairs:
        unresolved = {
            item["member_id"]
            for item in row["members"]
            if item["quantity_status"] == "unresolved"
        }
        role = option_target_role(option, policy_basis)
        still = set(unresolved)
        if role is not None:
            for derived_option, derived_row in derived_pairs:
                if option_target_role(derived_option) == role:
                    still -= _resolved(derived_row)
        per_option.append(
            {
                "basis": option.basis,
                "target_dimension": role,
                "n_unresolved": len(unresolved),
                "n_unresolved_after_derivation": len(still),
            }
        )
    return {
        "unresolved_quantity_members": len(all_members - resolved_union_all),
        "unresolved_quantity_members_before_derivation": len(
            all_members - resolved_union_direct
        ),
        "per_option_unresolved": per_option,
    }


def policy_basis_map(policy_decisions: dict[str, Any]) -> dict[str, str]:
    """feature_id -> quantity_basis for options without geometry keys."""
    out: dict[str, str] = {}
    for feature_id, decision in policy_decisions.items():
        basis = getattr(decision, "quantity_basis", None)
        if isinstance(basis, str):
            out[feature_id] = basis
    return out
