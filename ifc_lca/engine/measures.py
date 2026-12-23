"""Mechanical validation of router and regime outputs. No semantic assignment."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping

from ifc_lca.base.duckdb_engine import schema_kind_hint
from ifc_lca.base.models import FeatureData

# text-derived features are written in SI by the text-reading stage
TEXT_FEATURE_PREFIX = "text:"
from ifc_lca.engine.derivation import _GEOMETRY_DIMENSION_BY_KEY, proposal_dimension_errors
from ifc_lca.engine.routing_models import FeatureTriage, RegimeStrategy, RouterPass1, RouterPass2


def _resolve_fid(catalogue: Any, token: str) -> tuple[str | None, str | None]:
    if hasattr(catalogue, "resolve"):
        try:
            return catalogue.resolve(token), None
        except KeyError as exc:
            return None, str(exc)
    if token in catalogue:
        return token, None
    return None, f"feature {token!r} is not in the catalogue"


def validate_triage(parsed: FeatureTriage, catalogue: Any) -> list[str]:
    """One disposition per catalogue feature; missing/duplicate fails visibly."""
    errors: list[str] = []
    seen: set[str] = set()
    cat_keys = (
        set(catalogue.by_feature_id.keys())
        if hasattr(catalogue, "by_feature_id")
        else set(catalogue)
    )
    for item in parsed.items:
        canonical, err = _resolve_fid(catalogue, item.feature_id)
        if err:
            errors.append(f"triage {err}")
            continue
        item.feature_id = canonical
        if canonical in seen:
            errors.append(f"duplicated triage feature {canonical!r}")
        seen.add(canonical)
    missing = cat_keys - seen
    if missing:
        errors.append(f"triage missing feature_id values: {sorted(missing)[:8]}")
    return errors


def validate_pass1(parsed: RouterPass1, catalogue: Any) -> list[str]:
    errors: list[str] = []
    seen: set[str] = set()
    for row in parsed.routing_features:
        canonical, err = _resolve_fid(catalogue, row.feature_id)
        if err:
            errors.append(f"routing {err}")
            continue
        row.feature_id = canonical
        if canonical in seen:
            errors.append(f"duplicated routing feature {canonical!r}")
        seen.add(canonical)
    for row in parsed.excluded_as_routing_features:
        canonical, err = _resolve_fid(catalogue, row.feature_id)
        if err:
            errors.append(f"excluded {err}")
            continue
        row.feature_id = canonical
    return errors


def pass1_ignore_reconsiderations(
    parsed: RouterPass1, actions: dict[str, str]
) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for item in parsed.routing_features:
        original = actions.get(item.feature_id)
        if original == "ignore":
            rows.append(
                {
                    "feature_id": item.feature_id,
                    "original_action": "ignore",
                    "new_use": "routing_feature",
                    "reason": item.reason,
                }
            )
    return rows


def normalize_pattern_id(raw: Any, valid_ids: set[str]) -> tuple[str, bool]:
    """Normalize raw transport pattern IDs only when numeric identity is unambiguous.

    Returns (normalized_id, was_repaired).
    """
    stripped = str(raw).strip()
    if stripped in valid_ids:
        return stripped, False

    numeric_part: int | None = None
    if stripped.isdigit():
        numeric_part = int(stripped)
    elif (stripped.startswith("P") or stripped.startswith("p")) and stripped[1:].strip().isdigit():
        numeric_part = int(stripped[1:].strip())

    if numeric_part is not None:
        matches = [
            vid
            for vid in valid_ids
            if (vid.startswith("P") or vid.startswith("p"))
            and vid[1:].strip().isdigit()
            and int(vid[1:].strip()) == numeric_part
        ]
        if len(matches) == 1:
            return matches[0], True

    return stripped, False


def validate_pass2(
    parsed: RouterPass2,
    pattern_ids: set[str],
    routing_ids: set[str],
    *,
    revision_available: bool = True,
) -> list[str]:
    """Every pattern assigned to exactly one defined regime, or a well-formed revision request."""
    errors: list[str] = []
    revision = parsed.routing_revision
    if revision.needed and not revision_available:
        return ["the one routing revision is already used: set routing_revision.needed "
                "to false and assign every pattern to a regime"]
    if revision.needed:
        unknown = [fid for fid in revision.remove_features if fid not in routing_ids]
        if unknown:
            errors.append(
                f"routing revision can only remove current routing features {sorted(routing_ids)}; "
                f"got {unknown}"
            )
        if not revision.remove_features:
            errors.append("routing revision needed but no features removed")
        return errors

    if not parsed.regimes:
        return ["no regimes: define at least one regime and assign every pattern to it"]
    regime_ids = [regime.regime_id for regime in parsed.regimes]
    duplicated = sorted({rid for rid in regime_ids if regime_ids.count(rid) > 1})
    if duplicated:
        errors.append(f"duplicated regime_id {duplicated}")
    assigned, problems = split_assignments(parsed, pattern_ids)
    errors.extend(problems)
    if errors:
        return errors
    for regime in parsed.regimes:
        regime.pattern_ids = [pid for pid, rid in assigned.items() if rid == regime.regime_id]
    # A defined regime that no pattern landed in decides nothing about members.
    parsed.regimes = [regime for regime in parsed.regimes if regime.pattern_ids]
    return errors


def split_assignments(parsed: RouterPass2, pattern_ids: set[str]) -> tuple[dict[str, str], list[str]]:
    """Valid unambiguous pattern -> regime rows (input order kept), and what is wrong with the rest."""
    regime_ids = {regime.regime_id for regime in parsed.regimes}
    seen: dict[str, set[str]] = {}
    problems: list[str] = []
    for row in parsed.assignments:
        pattern_id, repaired = normalize_pattern_id(row.pattern_id, pattern_ids)
        if repaired:
            parsed.pattern_id_repairs.append({"raw": str(row.pattern_id), "canonical": pattern_id})
        if pattern_id not in pattern_ids:
            problems.append(f"unknown pattern {pattern_id!r} (not in the input)")
        elif row.regime_id not in regime_ids:
            problems.append(f"pattern {pattern_id} assigned to undefined regime {row.regime_id!r}")
        else:
            seen.setdefault(pattern_id, set()).add(row.regime_id)
    assigned = {pid: next(iter(rids)) for pid, rids in seen.items() if len(rids) == 1}
    problems.extend(
        f"pattern {pid} assigned to several regimes {sorted(rids)}"
        for pid, rids in seen.items() if len(rids) > 1
    )
    missing = sorted(pattern_ids - set(seen))
    if missing:
        problems.append(f"patterns not assigned to any regime: {missing}")
    return assigned, problems


def resolve_regime_strategy_references(
    parsed: RegimeStrategy,
    catalogue: Any,
) -> RegimeStrategy:
    """Resolve all F... references or aliases in RegimeStrategy to canonical feature_ids."""
    if not hasattr(catalogue, "resolve"):
        return parsed
    for axis in parsed.vertical_axes:
        axis.feature_id = catalogue.resolve(axis.feature_id)
    if getattr(parsed, "material_evidence_features", None):
        parsed.material_evidence_features = [
            catalogue.resolve(f) for f in parsed.material_evidence_features
        ]
    for option in parsed.quantity_options:
        option.source_features = [catalogue.resolve(f) for f in option.source_features]
        for spec in option.direct_sources:
            spec.feature_id = catalogue.resolve(spec.feature_id)
    for proposal in parsed.derived_quantity_proposals:
        for spec in (proposal.inputs or {}).values():
            spec.feature_id = catalogue.resolve(spec.feature_id)
            for fallback in spec.fallbacks:
                fallback.feature_id = catalogue.resolve(fallback.feature_id)
    return parsed


@dataclass
class StrategyCheck:
    """What Python found in one regime strategy.

    errors: the answer cannot be read or executed as written (a reference
    that does not exist, a wrong regime id, a missing required choice).
    Only these send the answer back before review.
    findings: facts about the answer the reviewer weighs. Python never
    rejects a strategy on a finding.
    rejected_derived: derivations whose dimensions do not combine; they
    are dropped, since Python cannot execute them.
    """

    errors: list[str] = field(default_factory=list)
    findings: list[str] = field(default_factory=list)
    rejected_derived: list[dict[str, Any]] = field(default_factory=list)


def validate_regime_strategy(
    parsed: RegimeStrategy,
    catalogue: Any,
    expected_regime_id: str,
    measure_kinds: Mapping[str, set[str]] | None = None,
) -> tuple[list[str], list[dict[str, Any]]]:
    """Contract errors and dropped derivations (see check_regime_strategy)."""
    check = check_regime_strategy(parsed, catalogue, expected_regime_id, measure_kinds)
    return check.errors, check.rejected_derived


def check_regime_strategy(
    parsed: RegimeStrategy,
    catalogue: Any,
    expected_regime_id: str,
    measure_kinds: Mapping[str, set[str]] | None = None,
) -> StrategyCheck:
    errors: list[str] = []
    findings: list[str] = []
    rejected_derived: list[dict[str, Any]] = []
    parsed.regime_id = expected_regime_id

    def _is_valid(fid_or_ref: str) -> bool:
        if hasattr(catalogue, "is_valid_ref_or_id"):
            return catalogue.is_valid_ref_or_id(fid_or_ref)
        return fid_or_ref in catalogue

    def _resolve(fid_or_ref: str) -> str:
        if hasattr(catalogue, "resolve"):
            try:
                return catalogue.resolve(fid_or_ref)
            except KeyError:
                return fid_or_ref
        return fid_or_ref

    def _scale_problem(feature_id: str, si_scale: float) -> str | None:
        return scale_problem(_resolve(feature_id), si_scale)

    for axis in parsed.vertical_axes:
        if not _is_valid(axis.feature_id):
            errors.append(f"vertical axis {axis.feature_id!r} is not in the catalogue")
    for f in getattr(parsed, "material_evidence_features", []) or []:
        if not _is_valid(f):
            errors.append(f"material evidence feature {f!r} is not in the catalogue")
    for option in parsed.quantity_options:
        for feature_id in option.source_features:
            if not _is_valid(feature_id):
                errors.append(f"quantity source {feature_id!r} is not in the catalogue")
        if option.is_derived:
            errors.append(
                "quantity option "
                f"{option.basis!r} arrives is_derived=true: derived options are "
                "created only by Python verification of derived_quantity_proposals"
            )
            continue
        if not option.direct_sources:
            findings.append(
                f"quantity option {option.basis!r} declares no structured "
                "direct_sources; it cannot be executed (declare each source's "
                "dimension and si_scale, or move the option to "
                "derived_quantity_proposals)"
            )
            continue
        for spec in option.direct_sources:
            if not _is_valid(spec.feature_id):
                errors.append(
                    f"direct source {spec.feature_id!r} is not in the catalogue"
                )
            resolved_fid = _resolve(spec.feature_id)
            host_dim = _GEOMETRY_DIMENSION_BY_KEY.get(resolved_fid)
            if host_dim is not None and host_dim != spec.dimension:
                findings.append(
                    f"direct source {spec.feature_id!r} is a host geometry key "
                    f"measuring {host_dim!r}, not {spec.dimension!r}"
                )
            problem = _scale_problem(spec.feature_id, spec.si_scale)
            if problem:
                findings.append(f"direct source {spec.feature_id!r}: {problem}")
    valid_proposals = []
    for proposal in parsed.derived_quantity_proposals:
        if not proposal.inputs:
            rejected_derived.append(
                {
                    "target_basis": proposal.target_basis,
                    "expression": proposal.expression,
                    "errors": ["no inputs declared"],
                }
            )
            continue
        dim_errs = proposal_dimension_errors(proposal)
        if dim_errs:
            rejected_derived.append(
                {
                    "target_basis": proposal.target_basis,
                    "expression": proposal.expression,
                    "errors": dim_errs,
                }
            )
            continue
        has_invalid_input = False
        scale_errors: list[str] = []
        for role_name, spec in proposal.inputs.items():
            for feature_id, si_scale in spec.sources():
                if not _is_valid(feature_id):
                    errors.append(
                        f"derived proposal {proposal.target_basis!r} input {role_name!r} "
                        f"references unknown feature {feature_id!r}"
                    )
                    has_invalid_input = True
                problem = _scale_problem(feature_id, si_scale)
                if problem:
                    scale_errors.append(f"input {role_name!r} ({feature_id}): {problem}")
        if scale_errors:
            # Never executed with a scale that is not a unit conversion: the
            # proposal is not run (its quantity remains missing, never zero) and
            # the reason goes to the reviewer and back to the strategist.
            rejected_derived.append(
                {
                    "target_basis": proposal.target_basis,
                    "expression": proposal.expression,
                    "errors": scale_errors,
                }
            )
            findings.extend(
                f"derived proposal {proposal.target_basis!r} not executed: {err}"
                for err in scale_errors
            )
            continue
        if not has_invalid_input:
            valid_proposals.append(proposal)
    parsed.derived_quantity_proposals = valid_proposals
    findings.extend(_orphan_cross_check_errors(parsed))
    findings.extend(_body_link_errors(parsed))
    if measure_kinds:
        findings.extend(_measure_kind_errors(parsed, measure_kinds, _resolve))
    return StrategyCheck(errors=errors, findings=findings, rejected_derived=rejected_derived)


# A unit conversion factor between practical units (mm3 -> m3 is 1e-9,
# t -> kg is 1e3) lies far inside this band; a value outside it is not a
# unit conversion but a number bent to reach a result.
SI_SCALE_BAND = (1e-12, 1e12)


def scale_problem(feature_id: str, si_scale: float) -> str | None:
    """Why a declared si_scale cannot be a unit conversion, or None.

    Structural only: features Python itself produces in SI (measured mesh
    geometry, text-derived numbers) need no conversion, and no conversion
    factor lies outside SI_SCALE_BAND.
    """
    low, high = SI_SCALE_BAND
    if not (low <= si_scale <= high):
        return (
            f"si_scale {si_scale:g} is not a unit conversion (conversions lie "
            f"between {low:g} and {high:g}); state the factor from the column's "
            "native unit to SI"
        )
    already_si = (
        _GEOMETRY_DIMENSION_BY_KEY.get(feature_id) is not None
        or feature_id.startswith(TEXT_FEATURE_PREFIX)
    )
    if already_si and si_scale != 1.0:
        return f"the feature is already in SI units; si_scale must be 1.0 (got {si_scale:g})"
    return None


# Measure types that say only "a number" and so carry no dimension.
_UNTYPED_MEASURES = frozenset({"IfcNumericMeasure"})
_EXTENT_DIMENSIONS = frozenset({"length", "area", "volume", "mass"})


def feature_measure_kinds(data: FeatureData) -> dict[str, set[str]]:
    """feature_id -> IFC measure types observed on its values (schema facts)."""
    kinds: dict[str, set[str]] = {}
    for feature_id, by_member in data.values.items():
        seen: set[str] = set()
        for value in by_member.values():
            payloads = value.value if isinstance(value.value, list) else [value.value]
            for payload in payloads:
                if isinstance(payload, dict) and payload.get("kind") not in (None, "null"):
                    seen.add(str(payload["kind"]))
        if seen:
            kinds[feature_id] = seen
    return kinds


def _dimension_disagreement(declared: str, kinds: set[str]) -> str | None:
    """Why the IFC measure types contradict a declared dimension, or None.

    Definitional only: the IFC schema types each value with the measure it
    is (length, ratio, angle, power…). Untyped values carry no claim, so a
    feature whose values are untyped is never judged here.
    """
    typed = sorted(
        k for k in kinds
        if k.endswith("Measure") and k not in _UNTYPED_MEASURES
    )
    if not typed:
        return None
    for kind in typed:
        hint = schema_kind_hint(kind)
        if hint is not None and hint.lower() == declared:
            return None
        if hint is None and declared not in _EXTENT_DIMENSIONS:
            return None
    return f"its values are typed {typed} in the IFC, which do not measure {declared!r}"


def _measure_kind_errors(
    parsed: RegimeStrategy,
    measure_kinds: Mapping[str, set[str]],
    resolve: Any,
) -> list[str]:
    errors: list[str] = []
    bindings: list[tuple[str, str, str]] = []
    for option in parsed.quantity_options:
        for spec in option.direct_sources:
            bindings.append((f"direct source of {option.basis!r}", spec.feature_id, spec.dimension))
    for proposal in parsed.derived_quantity_proposals:
        for role, spec in proposal.inputs.items():
            for feature_id, _ in spec.sources():
                bindings.append(
                    (f"derived proposal {proposal.target_basis!r} input {role!r}", feature_id, spec.dimension)
                )
    for label, feature_id, declared in bindings:
        reason = _dimension_disagreement(declared, measure_kinds.get(resolve(feature_id), set()))
        if reason:
            errors.append(
                f"{label} binds {feature_id!r} as {declared!r}, but {reason}; "
                "bind a feature that measures this dimension, derive it from ones "
                "that do, or decline the quantity"
            )
    return errors


def _orphan_cross_check_errors(parsed: RegimeStrategy) -> list[str]:
    """A cross_check is a comparison against a billed reading of the same
    dimension; without one there is nothing to compare, whatever the
    material or class. The agent chooses the fix (bill it or decline it)."""
    billed: set[str] = set()
    checks: list[tuple[str, set[str]]] = []
    for option in parsed.quantity_options:
        dims = {spec.dimension for spec in option.direct_sources}
        if option.billing_posture == "bill":
            billed |= dims
        elif option.billing_posture == "cross_check":
            checks.append((f"quantity option {option.basis!r}", dims))
    for proposal in parsed.derived_quantity_proposals:
        if proposal.billing_posture == "bill":
            billed.add(proposal.target_basis)
        elif proposal.billing_posture == "cross_check":
            checks.append((f"derived proposal {proposal.target_basis!r}", {proposal.target_basis}))
    return [
        f"{label} is a cross_check of dimension {sorted(dims)} but no billed "
        "quantity of that dimension exists to compare it with; if it is another "
        "dimension of a billed body mark it linked to that body, otherwise bill it "
        "or decline it"
        for label, dims in checks
        if dims and not dims & billed
    ]


def body_key(text: str) -> str:
    """Exact body label comparison, ignoring case and spacing only."""
    return " ".join((text or "").split()).casefold()


def _entry_ladder_rungs(
    *,
    is_derived: bool,
    direct_features: list[str],
    binding_features: list[str],
) -> list[str]:
    """Structural rungs an entry's sources sit on (host geometry keys
    only): a direct entry splits stated/mesh; a derivation reading a
    geometry key sits on the mesh rung, otherwise derived."""
    rungs: list[str] = []
    if is_derived:
        return ["mesh"] if any(
            _GEOMETRY_DIMENSION_BY_KEY.get(fid) for fid in binding_features
        ) else ["derived"]
    for feature_id in direct_features:
        rung = "mesh" if _GEOMETRY_DIMENSION_BY_KEY.get(feature_id) else "stated"
        if rung not in rungs:
            rungs.append(rung)
    ordered = [r for r in ("stated", "derived", "mesh") if r in rungs]
    return ordered


def _is_valid_ladder(bills: list[tuple[str, set[str], list[str]]]) -> bool:
    """Several bill quantities for one body are legal exactly as rungs of
    one source ladder: pairwise-distinct rungs, one shared dimension."""
    if any(len(dims) != 1 for _label, dims, _rungs in bills):
        return False
    dims = next(iter(dims for _label, dims, _rungs in bills))
    if any(d != dims for _label, d, _rungs in bills):
        return False
    seen: set[str] = set()
    for _label, _dims, rungs in bills:
        if set(rungs) & seen or not rungs:
            return False
        seen |= set(rungs)
    return True


def _body_link_errors(parsed: RegimeStrategy) -> list[str]:
    """One billed quantity per named body; every linked measure names one.

    The agent decides which quantities measure the same body and which of
    them is billed. Python only checks that the declaration is complete
    and consistent: labels match exactly, a body is billed twice only as
    rungs of one source ladder (stated attribute / derivation / mesh
    measure of ONE dimension), and a linked measure is another dimension
    of its body (a same-dimension second reading is a cross_check).
    """
    entries: list[tuple[str, str, str, set[str], list[str]]] = []
    for option in parsed.quantity_options:
        if option.billing_posture in ("bill", "linked"):
            dims = {spec.dimension for spec in option.direct_sources}
            rungs = [] if option.is_derived else _entry_ladder_rungs(
                is_derived=False,
                direct_features=[spec.feature_id for spec in option.direct_sources],
                binding_features=[],
            )
            entries.append(
                (f"quantity option {option.basis!r}", option.billing_posture, option.body, dims, rungs)
            )
    for proposal in parsed.derived_quantity_proposals:
        if proposal.billing_posture in ("bill", "linked"):
            entries.append(
                (
                    f"derived proposal {proposal.target_basis!r}",
                    proposal.billing_posture,
                    proposal.body,
                    {proposal.target_basis},
                    _entry_ladder_rungs(
                        is_derived=True,
                        direct_features=[],
                        binding_features=[
                            feature_id for spec in proposal.inputs.values() for feature_id, _ in spec.sources()
                        ],
                    ),
                )
            )
    errors: list[str] = []
    billed: dict[str, list[tuple[str, set[str], list[str]]]] = {}
    for label, posture, body, dims, rungs in entries:
        if not body_key(body):
            errors.append(f"{label} is {posture} but names no body")
        elif posture == "bill":
            billed.setdefault(body_key(body), []).append((label, dims, rungs))
    for key, bills in billed.items():
        if len(bills) > 1 and not _is_valid_ladder(bills):
            errors.append(
                f"body {key!r} has {len(bills)} billed quantities "
                f"({', '.join(label for label, _d, _r in bills)}); several bill "
                "options for one body are legal only as rungs of one source "
                "ladder (a stated attribute, a derivation, the mesh measure) "
                "sharing one dimension — otherwise bill one body once, mark its "
                "other measures linked, or name the distinct bodies"
            )
    # A piece count and a physical measure billed over the same members bill
    # the same items twice (one EPD per piece, another per kg): one of them
    # must be linked. Body wording cannot separate them.
    count_bills = [label for label, posture, _b, dims, _r in entries if posture == "bill" and "count" in dims]
    measure_bills = [
        label for label, posture, _b, dims, _r in entries if posture == "bill" and dims - {"count"}
    ]
    if count_bills and measure_bills:
        errors.append(
            f"count bill ({', '.join(count_bills)}) and measure bill "
            f"({', '.join(measure_bills)}) cover the same members; bill each "
            "physical element once — by count or by a measure — and mark the "
            "other linked"
        )
    for label, posture, body, dims, _rungs in entries:
        if posture != "linked" or not body_key(body):
            continue
        partners = billed.get(body_key(body))
        if not partners:
            errors.append(
                f"{label} is linked to body {body!r}, but no billed quantity names "
                "that body; repeat the billed quantity's body text exactly"
            )
        elif dims and any(dims & partner_dims for _l, partner_dims, _r in partners):
            errors.append(
                f"{label} measures the same dimension {sorted(dims)} as the billed "
                f"quantity of body {body!r}; a second reading of one dimension is "
                "a cross_check, not a linked measure"
            )
    return errors


def telemetry_record(call: Any, *, stage: str, repair: bool = False) -> dict[str, Any]:
    return {
        "stage": stage,
        "provider": getattr(call, "provider", None),
        "model": getattr(call, "model", None),
        "ok": getattr(call, "ok", False),
        "error": getattr(call, "error", None),
        "latency_s": getattr(call, "latency_s", None),
        "usage": getattr(call, "usage", None),
        "gateway": getattr(call, "gateway", None),
        "prompt_chars": getattr(call, "prompt_chars", None),
        "repair": repair,
    }
