"""MESI-KV: Cross-Layer Directory Coherence and Attention-Taint-Bounded KV Invalidation."""

from mesikv.directory import (
    CoherenceState,
    CommitValidationResult,
    DisaggregatedKVPool,
    KVBlockDescriptor,
    MESIKVBlockHeader,
    MESIKVDirectory,
    ResourceGranuleEntry,
    SemanticToolCache,
    ToolCacheEntry,
)
from mesikv.granules import (
    GranuleDescriptor,
    PythonASTGranuleTracker,
    SQLiteRowGranuleTracker,
    StructuredConfigGranuleTracker,
    diff_granule_maps,
    sha256_hex16,
)
from mesikv.reconciler import (
    MESIKVReconciler,
    ReconcileOutcome,
    append_shifted_cache_span,
    apply_rope_delta,
    build_passive_turn_ids,
    clone_cache_prefix,
    extract_token_ids,
    generate_cot_turn_into_cache,
    parse_integer_answer,
    query_reconciled_cache,
    rotate_half,
    verify_rope_and_cache,
)
from mesikv.taint import (
    CalibrationMode,
    OnlineAttentionTaintTracker,
    compute_calibrated_influence_matrix,
    compute_transitive_taint,
)
from mesikv.vllm_lmcache_hooks import (
    LMCacheCoherentConnector,
    LMCacheLookupResult,
    MESIKVHTTPMiddleware,
    MESIKVPrefixHashSalt,
)

__version__ = "1.0.0"

__all__ = [
    "CalibrationMode",
    "CoherenceState",
    "CommitValidationResult",
    "DisaggregatedKVPool",
    "GranuleDescriptor",
    "KVBlockDescriptor",
    "LMCacheCoherentConnector",
    "LMCacheLookupResult",
    "MESIKVBlockHeader",
    "MESIKVDirectory",
    "MESIKVHTTPMiddleware",
    "MESIKVPrefixHashSalt",
    "MESIKVReconciler",
    "OnlineAttentionTaintTracker",
    "PythonASTGranuleTracker",
    "ReconcileOutcome",
    "ResourceGranuleEntry",
    "SQLiteRowGranuleTracker",
    "SemanticToolCache",
    "StructuredConfigGranuleTracker",
    "ToolCacheEntry",
    "append_shifted_cache_span",
    "apply_rope_delta",
    "build_passive_turn_ids",
    "clone_cache_prefix",
    "compute_calibrated_influence_matrix",
    "compute_transitive_taint",
    "diff_granule_maps",
    "extract_token_ids",
    "generate_cot_turn_into_cache",
    "parse_integer_answer",
    "query_reconciled_cache",
    "rotate_half",
    "sha256_hex16",
    "verify_rope_and_cache",
]
