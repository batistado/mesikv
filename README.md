# MESI-KV

**Cross-Layer Directory Coherence and Attention-Taint-Bounded Invalidation Across Mutable Workspaces, Semantic Tool Caches, and Disaggregated KV Pools**

> **Target Venue:** IEEE Transactions on Knowledge and Data Engineering (TKDE) / IEEE Transactions on Parallel and Distributed Systems (TPDS)

## Overview

`MESI-KV` brings hardware-inspired cache coherence (`Shared`, `Modified-Pending`, `Tainted-Stale`, `Invalid`) to multi-turn LLM coding/database agents operating over mutable external workspaces:

1. **3-Tier Resource-to-KV Lease Directory:** Maps fine-grained external resource version granules (filesystem/AST symbol hashes, Git worktree state, SQLite/MCP rows) across both **Semantic Tool Caches** and **KV-Cache Block Descriptors**.
2. **Zero-FLOP Block Attention-Taint DAG:** Tracks direct and transitive cross-block attention influence $\mathcal{I}(B_u \leftarrow B_s)$ during normal prefill/decode to identify downstream reasoning ("note-taking") blocks whose cached Value ($V$) vectors memoized conclusions from mutated observations.
3. **Surgical Taint-Bounded Reconciliation:** Applies closed-form RoPE position shifts $R_{\Delta_{\text{pos}}}$ to clean suffix blocks ($\text{Taint}(B_u, g) \le \tau_{\text{kv}}$) while selectively recomputing *only* the mutated source block $B_s'$ and tainted downstream blocks—eliminating stale memoized hallucinations at a fraction of full-prefix recomputation FLOPs.

## Repository Layout

```text
mesikv/
├── HANDOFF_CONTEXT.md   # Research context, theorems, baselines & hardware notes
├── pilot/               # Phase 0/1 go/no-go pilot (Qwen2.5-3B & 7B on Apple M5 Pro MPS)
│   └── results/         # Pilot JSON telemetry & Pareto curves
├── mesikv/              # Core MESI-KV library (directory, taint DAG, RoPE surgical splice)
├── benchmarks/          # End-to-end multi-turn & multi-agent serving benchmarks (MPS + A100 vLLM/LMCache)
│   └── results/
├── tests/               # Unit tests for resource directory leases, RoPE shifts & taint bounds
└── paper/               # IEEEtran manuscript, formal proofs (Theorems 1–2), and vector figures
    └── figures/
```

## Quick Start (Sanctioned Local Environment)

Reuse the pre-configured sanctioned Python 3.11 + PyTorch MPS environment (or create a binary-only venv):

```bash
# Option A: Run directly with the pre-installed PyTorch 2.15 MPS venv
/Users/mksyed/Documents/research/marginkv/pilot/.venv/bin/python pilot/mesi_kv_pilot.py

# Option B: Create an isolated binary-only venv (Santa-compliant)
/Library/GoogleCorpSupport/Python/3.11/bin/python3.11 -m venv pilot/.venv
pilot/.venv/bin/pip install --only-binary :all: torch transformers accelerate
```
