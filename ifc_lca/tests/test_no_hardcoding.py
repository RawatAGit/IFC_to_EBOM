"""No-hardcoding guard: the shared packages (ifc_lca/base, core, engine) must stay language- and
project-neutral, with no hardcoded IFC-class branches. Same scope as before the 2026-10-16 restructure
(then trial6/base, core, stages); the agent harness packages were never in it."""

from __future__ import annotations

import re
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_BASE = _HERE.parent / "base"
_CORE = _HERE.parent / "core"
_ENGINE = _HERE.parent / "engine"
# the former trial6/stages/scouts modules, now in the engine
_SCOUT_FILES = [_ENGINE / "sql_trace.py", _ENGINE / "evidence_pack.py", _ENGINE / "runtime.py"]

BANNED_TOKENS = [
    "sein",
    "krohv",
    "columbia",
    "bauroc",
    "fibo",
    "välis",
    "kandev",
    "paksus",
    "pindala",
    "viimistlus",
    "tüüp",
    "nimetus",
    "helipidavus",
    "tulekindlus",
    "soojusläbivus",
    "variseinad",
    "šahtid",
    "kips",
    "pahtel",
    "nišš",
    "plokiga",
    "sisesein",
    "betoon",
    "villa",
    "Pset_WallCommon",
    "AR_Sein",
    "IfcWall",
    "45329.9",
    "säätöpelti",
    "palopelti",
    "kulmayhde",
    "muuntoyhde",
    "TK01",
    "TK02",
    "TK07",
    "TK08",
]

def test_no_banned_tokens_in_base_and_stages_source():
    offenders: list[str] = []
    scanned = (
        sorted(_BASE.rglob("*.py"))
        + sorted(_CORE.rglob("*.py"))
        + sorted(_ENGINE.rglob("*.py"))
    )
    for path in scanned:
        text = path.read_text(encoding="utf-8")
        for token in BANNED_TOKENS:
            pattern = re.compile(
                r"(?<![a-zA-Z0-9])" + re.escape(token) + r"(?![a-zA-Z0-9])",
                re.IGNORECASE,
            )
            if pattern.search(text):
                offenders.append(f"{path.relative_to(_BASE.parent)}: {token}")
    assert not offenders, f"hardcoded tokens found: {offenders}"


def test_no_ip_address_in_package_source():
    """Servers come from the environment or config: only loopback and unspecified addresses may be written in code."""
    offenders = []
    for path in sorted(_BASE.parent.rglob("*.py")):
        if "tests" in path.parts:
            continue
        for ip in re.findall(r"(?<![\w.])\d{1,3}(?:\.\d{1,3}){3}(?![\w.])", path.read_text(encoding="utf-8")):
            if not ip.startswith(("127.", "0.")):
                offenders.append(f"{path.relative_to(_BASE.parent)}: {ip}")
    assert not offenders, f"hardcoded addresses found: {offenders}"


# Inline branching on an IFC-class string literal (equality, membership, or
# prefix test). IFC schema-infrastructure constants (unit entities) live as
# named module constants, never as inline policy branches.
_IFC_BRANCH_RE = re.compile(
    r"""(==\s*["'](?:Ifc|IFC)|!=\s*["'](?:Ifc|IFC)|(?:(?<![a-zA-Z0-9_])in)\s*[(\[{]\s*["'](?:Ifc|IFC)|\.startswith\(\s*["'](?:Ifc|IFC))"""
)


def test_no_hardcoded_ifc_class_branches():
    offenders: list[str] = []
    scanned_paths: list[Path] = []
    for package in (_BASE, _CORE):
        scanned_paths.extend(sorted(package.rglob("*.py")))
    # engine: only the modules that came from trial6/stages (the former scope); the executor's IFC
    # material-definition branches (IfcMaterialLayer, ...) were never under this guard
    scanned_paths.extend(_ENGINE / f for f in ("measures.py", "derivation.py", "routing_models.py",
                                               "sql_trace.py", "evidence_pack.py", "runtime.py"))

    for path in scanned_paths:
        for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
            if _IFC_BRANCH_RE.search(line):
                offenders.append(
                    f"{path.relative_to(_BASE.parent)}:{line_no}: {line.strip()[:100]}"
                )
    assert not offenders, f"hardcoded IFC-class branches found: {offenders}"


def test_banned_tokens_actually_guard_fixture_strings():
    sample = "pset:AR_Sein/205_Tüüp and columbia240 appear in fixture data"
    for token in ("AR_Sein", "Tüüp", "columbia"):
        assert token in sample


PURGED_HEURISTIC_TOKENS = [
    "auto_role",
    "auto_reason",
    "needs_scout",
    "optional_scout",
    "identifier_like_share",
    "numeric_share",
    "nonbinding_structural_observation",
    "noise_hidden",
    "provenance_only",
    "quantity_only",
    "duplicate_of",
    "apply_validated_duplicates",
]


# The cross-model ownership arbiter's output contract (SPEC_OWNERSHIP_
# ARBITER_20260928 §6) mandates the verdict literal "duplicate_of" — an
# agent judgment Python validates, not the purged intra-model heuristic.
_CONTRACT_TOKEN_PACKAGES: dict[str, tuple[str, ...]] = {}


def test_no_purged_heuristic_tokens_in_base_or_scouts():
    """The 0%-guesswork purge is permanent: no heuristic labels, regex
    identifier matchers, or scout-routing flags may come back."""
    offenders: list[str] = []
    for package in (_BASE, _CORE, _ENGINE):
        for path in sorted(package.rglob("*.py")):
            text = path.read_text(encoding="utf-8")
            rel = str(path.relative_to(package.parent))
            for token in PURGED_HEURISTIC_TOKENS:
                if any(
                    rel.startswith(prefix) for prefix in _CONTRACT_TOKEN_PACKAGES.get(token, ())
                ):
                    continue
                if re.search(
                    r"(?<![\w])" + re.escape(token) + r"(?![\w])",
                    text,
                ):
                    offenders.append(f"{path.relative_to(package.parent)}: {token}")
    assert not offenders, f"purged heuristic tokens re-introduced: {offenders}"


# Scout-only bans. These feature
# ids are produced in base/extraction.py; the ban is that scout code must
# not branch on them. 
_SCOUT_ONLY_TOKENS = [
    "type:name",
    "type:token",
    "material:signature",
    "attr:GlobalId",
    "attr:Description",
]


def test_no_banned_tokens_in_scout_source():
    offenders: list[str] = []
    for path in _SCOUT_FILES:
        text = path.read_text(encoding="utf-8")
        for token in BANNED_TOKENS + _SCOUT_ONLY_TOKENS:
            pattern = re.compile(
                r"(?<![\w])" + re.escape(token) + r"(?![\w])",
                re.IGNORECASE,
            )
            if pattern.search(text):
                offenders.append(f"{path.relative_to(_BASE.parent)}: {token}")
    assert not offenders, f"hardcoded tokens found: {offenders}"


def test_scout_source_does_not_filter_on_auto_role():
    """Scout source never gates on a heuristic role label."""
    offenders: list[str] = []
    pattern = re.compile(
        r"if\s+.*auto_role|auto_role\s*==|auto_role\s*in\s*\(|needs_scout\s*==",
        re.IGNORECASE,
    )
    for path in _SCOUT_FILES:
        for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if pattern.search(line):
                offenders.append(f"{path.name}:{line_no}: {line.strip()}")
    assert not offenders, f"semantic auto_role gating in scouts: {offenders}"
