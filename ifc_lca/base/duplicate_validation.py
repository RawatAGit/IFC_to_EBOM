"""Deterministic validation of duplicate / containment claims — no LLM.

An LLM (scout or integrator) may *propose* that two fields are
duplicates; this module proves or refutes the claim mathematically
across the current population and records ONLY the measured fact:

- exact: identical display values member-by-member, and identical absence
  patterns (a member missing on one side but present on the other breaks it);
- normalized: identical after safe, language-neutral canonicalization —
  whitespace collapse, case folding, boolean token folding (TRUE/True/true),
  and numeric canonicalization ("250.0" == "250"). Fuzzy semantic
  equivalence is NEVER auto-accepted;
- containment: the shorter field's value is consistently embedded in
  the longer field's value (compound text carrying a compact code plus more).

Validation never mutates inventory entries, never marks a side
canonical, and never suppresses a feature: both sides of a proven pair
stay fully visible, and every semantic decision belongs to the agents.
"""

from __future__ import annotations

import re
from typing import Sequence

from pydantic import BaseModel, ConfigDict

from ifc_lca.base.models import CandidateRelation, DuplicateRelationship, FeatureData, FeatureValue

_ABSENT = FeatureValue(state="absent", value=None, display_value="ABSENT")
_MIN_COMPARED = 5
_CONTAINMENT_RATE = 0.95
_BOOL_TOKENS = {"true": "true", "false": "false", "yes": "true", "no": "false"}
_NUMBER_RE = re.compile(r"^-?\d+(?:\.\d+)?$")


class _PairStats(BaseModel):
    model_config = ConfigDict(extra="forbid")

    n_compared: int
    exact_matches: int
    normalized_matches: int
    absence_mismatches: int
    containment_hits: int


def canonical_display(display: str) -> str:
    token = " ".join(display.split()).casefold()
    if token in _BOOL_TOKENS:
        return _BOOL_TOKENS[token]
    if _NUMBER_RE.match(token):
        number = float(token)
        return str(int(number)) if number.is_integer() else repr(number)
    return token


def _value(data: FeatureData, member: str, feature_id: str) -> FeatureValue:
    return data.values[feature_id].get(member, _ABSENT)


def _pair_stats(
    data: FeatureData, members: Sequence[str], feature_a: str, feature_b: str
) -> _PairStats:
    n_compared = exact = normalized = absence_mismatch = containment = 0
    for member in members:
        value_a = _value(data, member, feature_a)
        value_b = _value(data, member, feature_b)
        real_a = value_a.state in ("observed", "multi")
        real_b = value_b.state in ("observed", "multi")
        if real_a != real_b:
            absence_mismatch += 1
            continue
        if not (real_a and real_b):
            continue
        n_compared += 1
        if value_a.display_value == value_b.display_value:
            exact += 1
        if canonical_display(value_a.display_value) == canonical_display(
            value_b.display_value
        ):
            normalized += 1
        if value_b.display_value.strip() and value_b.display_value.strip() in value_a.display_value:
            containment += 1
    return _PairStats(
        n_compared=n_compared,
        exact_matches=exact,
        normalized_matches=normalized,
        absence_mismatches=absence_mismatch,
        containment_hits=containment,
    )


def _relationship(
    feature_a: str,
    feature_b: str,
    mode: str,
    stats: _PairStats,
    evidence: str,
) -> DuplicateRelationship:
    rate = (
        stats.exact_matches
        if mode == "exact"
        else stats.normalized_matches
        if mode == "normalized"
        else stats.containment_hits
    ) / stats.n_compared
    return DuplicateRelationship(
        feature_a=feature_a,
        feature_b=feature_b,
        mode=mode,  # type: ignore[arg-type]
        rate=round(rate, 4),
        n_compared=stats.n_compared,
        evidence=evidence,
    )


def validate_candidates(
    data: FeatureData,
    members: Sequence[str],
    candidates: Sequence[CandidateRelation],
) -> list[DuplicateRelationship]:
    """Validate every deterministic candidate relation. Exact wins over
    normalized for the same pair; each unordered pair yields at most one
    duplicate relationship plus optionally one containment relationship."""
    members = list(members)
    seen_pairs: set[frozenset[str]] = set()
    relationships: list[DuplicateRelationship] = []
    for candidate in candidates:
        pair = frozenset({candidate.feature_a, candidate.feature_b})
        if len(pair) != 2:
            continue
        if candidate.kind == "containment_embeds":
            if pair in seen_pairs and any(
                item.feature_a == candidate.feature_a
                and item.feature_b == candidate.feature_b
                and item.mode == "containment"
                for item in relationships
            ):
                continue
            stats = _pair_stats(data, members, candidate.feature_a, candidate.feature_b)
            if (
                stats.n_compared >= _MIN_COMPARED
                and stats.absence_mismatches == 0
                and stats.containment_hits / stats.n_compared >= _CONTAINMENT_RATE
            ):
                relationships.append(
                    _relationship(
                        candidate.feature_a,
                        candidate.feature_b,
                        "containment",
                        stats,
                        f"{stats.containment_hits}/{stats.n_compared} members embed "
                        f"the shorter field's value in the longer field's value",
                    )
                )
            continue
        if pair in seen_pairs:
            continue
        seen_pairs.add(pair)
        stats = _pair_stats(data, members, candidate.feature_a, candidate.feature_b)
        if stats.n_compared < _MIN_COMPARED or stats.absence_mismatches > 0:
            continue
        if stats.exact_matches == stats.n_compared:
            relationships.append(
                _relationship(
                    candidate.feature_a,
                    candidate.feature_b,
                    "exact",
                    stats,
                    f"identical values on all {stats.n_compared} commonly covered "
                    f"members with identical absence patterns",
                )
            )
        elif stats.normalized_matches == stats.n_compared:
            relationships.append(
                _relationship(
                    candidate.feature_a,
                    candidate.feature_b,
                    "normalized",
                    stats,
                    f"equal after safe canonicalization on all {stats.n_compared} "
                    f"commonly covered members (absence patterns identical)",
                )
            )
    return relationships


def validate_claim(
    data: FeatureData,
    members: Sequence[str],
    feature_a: str,
    feature_b: str,
) -> DuplicateRelationship | None:
    """Re-verify a proposed duplicate claim; None when unprovable."""
    stats = _pair_stats(data, members, feature_a, feature_b)
    if stats.n_compared < _MIN_COMPARED or stats.absence_mismatches > 0:
        return None
    if stats.exact_matches == stats.n_compared:
        return _relationship(feature_a, feature_b, "exact", stats, "claim re-proven exact")
    if stats.normalized_matches == stats.n_compared:
        return _relationship(
            feature_a, feature_b, "normalized", stats, "claim re-proven normalized"
        )
    return None
