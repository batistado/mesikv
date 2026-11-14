"""CoherenceBench-Agent v1.0: Multi-Turn Workspace-to-KV Coherence Benchmark Suite."""

from coherencebench.scenarios import (
    DISTRACTOR_MODULES,
    CoherenceScenario,
    build_coherencebench_scenarios,
)

__version__ = "1.0.0"

__all__ = [
    "CoherenceScenario",
    "DISTRACTOR_MODULES",
    "build_coherencebench_scenarios",
]
