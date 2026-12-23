"""Hermetic session posture for the ifc_lca tests.

The Geometric Meta-Judge and Gemini keys stay off so quantity evaluation
cannot make a live call. Tests that exercise those paths inject fakes.
"""

from __future__ import annotations

import os

os.environ.setdefault("GEOMETRIC_META_JUDGE", "0")
os.environ.setdefault("TRIAL6_META_JUDGE", "0")
os.environ.setdefault("TRIAL6_GEOM_EXTERNAL", "0")
os.environ.setdefault("TRIAL6_MATCH_PROVIDER", "unsloth")
# Pinned before any module's load_dotenv() can pull a developer's .env scout
# provider in (load_dotenv never overrides a set var): otherwise a "no local
# servers" test silently makes a live DashScope call.
os.environ.setdefault("TRIAL6_SCOUT_PROVIDER", "unsloth")
# The providers.yaml default row is a paid API: the
# hermetic session pins the local row; tests of the default unset it themselves.
os.environ.setdefault("EI_PROVIDER", "local")
# Endpoints the provider rows name: a reserved host that resolves nowhere, so no test can reach a real one.
for _url_var in ("AZURE_FOUNDRY_BASE_URL", "AZURE_FOUNDRY_V41_BASE_URL"):
    os.environ[_url_var] = "https://endpoint.invalid/openai/v1/"
# Do not override a test that set a fake key, but never inherit .env.
os.environ.setdefault("GEMINI_API_KEY", os.environ.get("GEMINI_API_KEY", ""))
os.environ.setdefault("GOOGLE_API_KEY", os.environ.get("GOOGLE_API_KEY", ""))
# Gemini gateway tier: tests never route at a gateway.
os.environ.setdefault("GEMINI_GATEWAY", "0")
for _gw_var in (
    "GEMINI_GATEWAY_BASE_URL",
    "GEMINI_GATEWAY_API_KEY",
    "GEMINI_GATEWAY_MODEL",
    "GEMINI_GATEWAY_STYLE",
    "GEMINI_GENERATE_CONTENT_URL",
    "GEMINI_BASE_URL",
    "GEMINI_API_KEY_HEADER",
):
    os.environ.pop(_gw_var, None)
# WTAC (2026-09-11): the global cross-building cache repository under
# data/cache/ is a production artifact — disabled for the hermetic test
# session (tests that exercise the two-tier logic set their own
# GLOBAL_CACHE_DIR via monkeypatch).
os.environ.setdefault("WRITE_THROUGH_GLOBAL_CACHE", "0")
# Lean Stage-1 topology: collected tests never fire the live policy
# judge / finalizer even if a developer shell has the live flags set.
os.environ["TRIAL6_LIVE_JUDGE"] = "0"
# Entry points call load_dotenv() at import, i.e. during collection and
# before any per-test env snapshot: a developer's .env (local server rows,
# UNSLOTH_REASONING_EFFORT, provider switches) would leak into every later
# test. The hermetic session never reads .env.
import dotenv  # noqa: E402

dotenv.load_dotenv = lambda *args, **kwargs: False
# Strategy review (2026-09-24): fake router handlers answer strategies
# only; tests of the review loop set their own round count.


import pytest


@pytest.fixture(autouse=True, scope="session")
def _hermetic_usage_ledger(tmp_path_factory):
    """Requests made by any collected test land in a throwaway dated
    ledger, never the real ``runs/usage_ledgers/`` file. Tests
    that exercise the ledger itself set ``TRIAL6_USAGE_LEDGER`` or their
    own ``TRIAL6_USAGE_LEDGER_DIR`` per test, which wins over this."""
    os.environ["TRIAL6_USAGE_LEDGER_DIR"] = str(
        tmp_path_factory.mktemp("usage_ledger")
    )
    yield


@pytest.fixture(autouse=True)
def _restore_process_env():
    """Undo environment changes a test makes outside monkeypatch — e.g. a
    CLI entry point whose ``load_dotenv`` pulls a developer's ``.env``
    (provider switches) into the process and leaks it into later tests."""
    snapshot = dict(os.environ)
    yield
    os.environ.clear()
    os.environ.update(snapshot)


@pytest.fixture(autouse=True)
def _isolated_geometry_store(tmp_path, monkeypatch):
    """Never let hermetic runs touch the real per-database geometry sidecar.

    Tests that need an explicit store set their own TRIAL6_GEOMETRY_DB (a
    test-body ``monkeypatch.setenv`` runs after this fixture and wins).
    """
    monkeypatch.setenv("TRIAL6_GEOMETRY_DB", str(tmp_path / "geometry.duckdb"))
