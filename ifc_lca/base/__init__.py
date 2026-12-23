"""Non-agentic plumbing for Trial 6.

No Master Planner, Horizontal Scouts, Master Decider, Integrator, or EPD
matcher lives here. Every function in this package is either pure
relational/statistical Python or a standby LLM transport client for
future wiring.
"""

from ifc_lca.base.duckdb_engine import (
    connect_four_tables,
    database_identity,
    element_dossier,
    list_class_members,
    walk_numeric_properties,
)
from ifc_lca.base.duplicate_validation import canonical_display, validate_candidates, validate_claim
from ifc_lca.base.extraction import build_feature_data, build_feature_data_for_members
from ifc_lca.base.inventory import build_inventory, run_preflight
from ifc_lca.base.llm_transport import (
    DEFAULT_MAX_TOKENS,
    DEFAULT_REASONING_EFFORT,
    build_timeout_provider,
    default_generation_settings,
    register_endpoint_concurrency,
)
from ifc_lca.base.models import (
    CandidateRelation,
    DeterministicInventory,
    DuplicateRelationship,
    FeatureData,
    FeatureObservation,
    FeatureValue,
    InventoryEntry,
)
from ifc_lca.base.stats import feature_stats, feature_summary

__all__ = [
    "CandidateRelation",
    "DEFAULT_MAX_TOKENS",
    "DEFAULT_REASONING_EFFORT",
    "DeterministicInventory",
    "DuplicateRelationship",
    "FeatureData",
    "FeatureObservation",
    "FeatureValue",
    "InventoryEntry",
    "build_feature_data",
    "build_feature_data_for_members",
    "build_inventory",
    "build_timeout_provider",
    "canonical_display",
    "connect_four_tables",
    "database_identity",
    "default_generation_settings",
    "element_dossier",
    "feature_stats",
    "feature_summary",
    "list_class_members",
    "register_endpoint_concurrency",
    "run_preflight",
    "validate_candidates",
    "validate_claim",
    "walk_numeric_properties",
]
