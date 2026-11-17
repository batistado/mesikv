# MESI-KV

**Cross-Layer Directory Coherence and Attention-Taint-Bounded Invalidation Across Mutable Workspaces, Semantic Tool Caches, and Disaggregated KV Pools**

[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB.svg)](pyproject.toml)
[![IEEE TPDS Preprint](https://img.shields.io/badge/IEEE_TPDS-12--Page_Preprint_PDF-b31b1b.svg)](paper/main.pdf)
[![HF Dataset: CoherenceBench-Agent](https://img.shields.io/badge/%F0%9F%A4%97_Dataset-CoherenceBench--Agent-ffcc00.svg)](https://huggingface.co/datasets/batistado/CoherenceBench-Agent)
[![HF Space: MESI-KV-Explorer](https://img.shields.io/badge/%F0%9F%A4%97_Space-MESI--KV--Explorer-ff9d00.svg)](https://huggingface.co/spaces/batistado/MESI-KV-Explorer)
[![HF Hub: MESI-KV](https://img.shields.io/badge/%F0%9F%A4%97_Hub-MESI--KV-ffd21e.svg)](https://huggingface.co/batistado/MESI-KV)

> **Target Venue:** IEEE Transactions on Parallel and Distributed Systems (TPDS) — [**12-Page Compiled PDF**](paper/main.pdf) | [**Overleaf Submission Archive (`.zip`)**](paper/mesikv_tpds_overleaf.zip) | [**LaTeX Source**](paper/main.tex)

`MESI-KV` eliminates stale memoized KV-cache hallucinations and cross-agent cache poisoning when external Python modules, configuration manifests, or SQLite database rows mutate mid-trajectory—matching **`91.7%–100.0%` `Concord` oracle agreement** across all **24 full-factorial scenarios per model** on `Qwen2.5-3B`, `Qwen2.5-7B`, and `Qwen2.5-Coder-14B` while **saving `74.0%–89.1%` of downstream KV-cache tokens** at `1.7K` (`1.66x–1.94x` wall-clock speedup) and **`93.9%–98.9%` KV tokens** at `8.5K–16.6K` long-horizon contexts (**up to `18.49x` overall / `41.78x` passive wall-clock reconciliation speedup**).

![MESI-KV Architecture Overview](paper/figures/fig1_architecture_overview.png)

---

## Why Existing Agent Serving Caches Silently Break

When a coding or database agent reads `RETRY_CAP = 3` at Turn 2 ($B_2$), computes *"max timeout is `3 * 4 = 12s`"* at Turn 8 ($B_8$), inspects unrelated files for 10 more turns, and a collaborator updates `RETRY_CAP = 10` on disk at Turn 15, existing systems fail in three ways:

1. **Stale Cache Blindness (`vLLM` APC + `ToolCaching` + `LMCache`):** Returns `0%–8.3%` post-mutation accuracy (`79.2%–100.0%` stale retention) and **`49.00%` mean stale semantic tool-cache hits** (`63.89%` at $P=8$ concurrent agents).
2. **Nuclear Prefix Flush (`Concord`):** Recomputing everything downstream from Turn 2 achieves oracle accuracy (`79.2%–100.0%`), but **flushes `~100%` of cached downstream KV blocks** and triggers **`100%` false-positive collateral evictions** when coarse file/table watchers fire on unrelated sibling functions or rows.
3. **Naive Local Patching (`Leyline` & `PatchKV`):** Splicing $B_2 \to B_2'$ and rotating suffix RoPE keys (plus a local `[s, s+1]` window in `PatchKV`) leaves Turn 8's memoized Value (`V`) vectors untouched—resulting in **`0.0%–8.3%` post-mutation accuracy** (`87.5%–100.0%` stale retention on `7B` and `24/24 = 100.0%` on `Coder-14B`).

---

## 3-Tier `MESI-KV` Architecture

1. **Tier 1 — Fine-Grained Workspace Granules ([`mesikv/granules.py`](mesikv/granules.py)):** Tracks `(file_path, symbol_name, sha256)` digests via `PythonASTGranuleTracker`, `StructuredConfigGranuleTracker` (`.env`/TOML/JSON), and live `SQLiteRowGranuleTracker` (`AFTER INSERT/UPDATE/DELETE` triggers), isolating collateral edits to unrelated sibling code or rows (**`0.00%` false-positive collateral eviction**).
2. **Tier 2 — 4-State Lease Directory & Paged Chunk Indirection ([`mesikv/directory.py`](mesikv/directory.py)):** Maintains `{Shared (S), Modified-Pending (M), Tainted-Stale (T), Invalid (I)}` leases with 64-bit monotonic epochs, `Write-Invalidate Fencing`, `TC-CAS-Fill` async race protection, `Compare-And-Validate` (`CAV`) action commit gating, and **32-byte `MESIKVBlockHeader` metadata** (`0.00013%–0.00068%` of 128-token FP16 chunk memory) with turn-aligned `token_count` tail masking and lazy `rope_delta` shifts for $\Delta \neq 0$ mutations.
3. **Tier 3 — Scale-Invariant Order-Statistic Attention Taint & Surgical RoPE Reconciliation ([`mesikv/taint.py`](mesikv/taint.py), [`mesikv/reconciler.py`](mesikv/reconciler.py)):** Accumulates pre-scaled FP32 block influence $\tilde{\mathcal{I}}(B_u \leftarrow B_m)$ online via vectorized on-device `scatter_add_`, subtracts per-head row/lag median floors scaled by $\eta_{LH}$ (**Lemma 1**), solves the multi-hop transitive taint DAG $\operatorname{Taint}(B_u, g)$, recomputes *only* source + tainted blocks ($> \tau_{\text{kv}}^*$), and aligns retained clean blocks via closed-form $SO(2)$ relative RoPE shifts $R_\Delta$ (**Proposition 1**).

---

## Verified Headline Results

### 1. `CoherenceBench-Agent` v1.0 (`FP16`, Apple M5 Pro `mps`, $N = 24$ Full Suite per Model, $\tau_{\text{kv}}^* = 0.12$)

| Model | Method | Post-Mutation Acc [95% CI] | Oracle Match [95% CI] | Stale Ret. (%) | KV Saved (%) | Prefill Tok Ratio | Wall Speedup | Mean $\|\Delta H\|_F$ | Mean KL |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`Qwen2.5-3B-Instruct`** (`N=24`) | `Stale` | 8.33% [2.3, 25.8] | 8.33% [2.3, 25.8] | 79.17 | 100.00 | 1400.5x | — | 81.266 | 8.0422 |
| | `Leyline` | 4.17% [0.7, 20.2] | 16.67% [6.7, 35.9] | 79.17 | 100.00 | 23.91x | 22.15x | 75.871 | 7.8067 |
| | `PatchKV` | 4.17% [0.7, 20.2] | 16.67% [6.7, 35.9] | 79.17 | 93.07 | 9.24x | 15.69x | 75.676 | 7.7988 |
| | **`MESI-KV`** | **79.17% [59.5, 90.8]** | **100.00% [86.2, 100]** | **0.00** | **89.14** | **6.86x** | **1.72x** | **10.476** | **0.0003** |
| | `Concord` (Oracle) | 79.17% [59.5, 90.8] | 100.00% [86.2, 100] | 0.00 | 0.05 | 1.00x | 1.00x | 0.000 | 0.0000 |
| **`Qwen2.5-7B-Instruct`** (`N=24`) | `Stale` | 0.00% [0.0, 13.8] | 8.33% [2.3, 25.8] | 91.67 | 100.00 | 1395.3x | — | 172.780 | 11.0844 |
| | `Leyline` | 8.33% [2.3, 25.8] | 16.67% [6.7, 35.9] | 87.50 | 100.00 | 23.82x | 19.17x | 163.906 | 9.5881 |
| | `PatchKV` | 8.33% [2.3, 25.8] | 16.67% [6.7, 35.9] | 87.50 | 93.04 | 9.20x | 14.49x | 163.595 | 9.5874 |
| | **`MESI-KV`** *(at $\tau^*=0.12$)* | **79.17% [59.5, 90.8]** | **91.67% [74.2, 97.7]** | **16.67** | **84.45** | **5.23x** | **1.66x** | **72.202** | **0.6268** |
| | **`MESI-KV`** *(at $\tau=0.08$)* | **87.50% [69.0, 95.7]** | **100.00% [86.2, 100]** | **12.50** | **68.87** | **2.92x** | **1.38x** | **54.082** | **0.0003** |
| | `Concord` (Oracle) | 87.50% [69.0, 95.7] | 100.00% [86.2, 100] | 12.50 | 0.10 | 1.00x | 1.00x | 0.000 | 0.0000 |
| **`Qwen2.5-Coder-14B-Instruct`** (`N=24`) | `Stale` | 0.00% [0.0, 13.8] | 0.00% [0.0, 13.8] | 100.00 | 100.00 | 1388.5x | — | 87.493 | 4.6501 |
| | `Leyline` | 0.00% [0.0, 13.8] | 0.00% [0.0, 13.8] | 100.00 | 100.00 | 23.70x | 14.93x | 79.138 | 4.0606 |
| | `PatchKV` | 0.00% [0.0, 13.8] | 0.00% [0.0, 13.8] | 100.00 | 93.00 | 9.16x | 11.74x | 79.125 | 4.0597 |
| | **`MESI-KV`** *(at $\tau^*=0.12$)* | **100.00% [86.2, 100]** | **100.00% [86.2, 100]** | **0.00** | **73.95** | **3.41x** | **1.94x** | **21.336** | **0.0000** |
| | **`MESI-KV`** *(at $\tau=0.15$)* | **100.00% [86.2, 100]** | **100.00% [86.2, 100]** | **0.00** | **80.87** | **4.41x** | **2.13x** | **21.918** | **0.0000** |
| | `Concord` (Oracle) | 100.00% [86.2, 100] | 100.00% [86.2, 100] | 0.00 | -0.01 | 1.00x | 1.00x | 0.000 | 0.0000 |

### 2. Long-Horizon Scaling (`1.7K` $\to$ `8.5K` $\to$ `16.6K` Tokens) & Wall-Clock Breakdown

| Model | Horizon (Turns / Mean Tok) | Prefill Tracker Ovh | Cal+DAG / RoPE Splice | `MESI-KV` Oracle Match | `MESI-KV` KV Saved | `RawMax` KV Saved | Measured Wall Speedup vs. `Concord` |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `Qwen2.5-3B` | `15` (`1,710` tok) | `+48.1%` | `3.6 ms` / `8.3 ms` | **100.0%** | **89.47%** | 73.53% | **1.36x** (`1.08s` vs `1.47s`) |
| `Qwen2.5-3B` | `64` (`8,531` tok) | `+119.6%` | `40.0 ms` / `33.2 ms` | **100.0%** | **98.18%** | 88.37% | **4.64x** (`1.15s` vs `5.35s`; `23.3x` passive) |
| `Qwen2.5-3B` | `124` (`16,600` tok) | `+171.3%` | `115.9 ms` / `64.0 ms` | **83.3%** | **98.86%** | 94.39% | **10.98x** (`1.04s` vs `11.40s`; `41.8x` passive) |
| `Qwen2.5-7B` | `15` (`1,694` tok) | `+17.3%` | `4.2 ms` / `9.7 ms` | **100.0%** | **83.82%** | 34.89% | **1.62x** (`1.19s` vs `1.92s`) |
| `Qwen2.5-7B` | `64` (`8,511` tok) | `+87.9%` | `49.9 ms` / `49.3 ms` | **83.3%** | **96.66%** | 69.97% | **4.91x** (`1.79s` vs `8.77s`; `15.7x` passive) |
| `Qwen2.5-7B` | `124` (`16,584` tok) | `+129.5%` | `125.6 ms` / `100.4 ms` | **83.3%** | **97.80%** | 80.39% | **18.49x** (`0.97s` vs `17.92s`; `24.2x` passive) |
| `Qwen2.5-Coder-14B` | `15` (`1,685` tok) | `+33.9%` | `9.0 ms` / `29.7 ms` | **100.0%** | **75.82%** | 1.05% | **1.84x** (`1.59s` vs `2.92s`) |
| `Qwen2.5-Coder-14B` | `64` (`8,499` tok) | `+97.7%` | `82.6 ms` / `175.4 ms` | **83.3%** | **93.88%** | 13.61% | **8.41x** (`2.13s` vs `17.89s`; `7.8x` passive) |

![Multi-Model Accuracy & Lemma 1 Savings](paper/figures/fig3_accuracy_and_ablations.png)

### 3. Concurrent Multi-Agent Coherence & AST/SQLite Collateral Isolation (`P in {1, 2, 4, 8}`, `500` ops/level)

| Protocol | Mean Stale Tool Hit (%) | Mean Stale KV Reuse (%) | Mean Poisoned Commit (%) | Mean Collateral AST/SQLite Evict (%) | Read Lease `p50` | Write-Invalidate `p99` ($P=8$) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `No-Coherence` (`vLLM`+`ToolCaching`+`LMCache`) | 49.00% | 88.03% | 100.00% | 0.00% | 1.78 us | — |
| `Coarse-File-Table` (`Concord`-style) | 0.00% | 0.00% | 0.00% | **100.00%** | 0.75 us | — |
| **`MESI-KV` (Symbol/Row Leases + CAV Gate)** | **0.00%** | **0.00%** | **0.00%** | **0.00%** | **0.83 us** | **16.50 us** |

---

## Formal Mathematical Guarantees ([`THEOREMS_AND_PROOFS.md`](paper/theory/THEOREMS_AND_PROOFS.md))

| Result | Scope & Numerical / Formal Verification (`tests/test_theorems.py`) | Violations |
| :--- | :--- | :---: |
| **Proposition 1** *(RoPE Group Homomorphism & FP16 Bound)* | Exact $SO(2)^{d_h/2}$ homomorphism $R(p+\Delta) = R(\Delta)R(p)$ (`FP64` key error $6.64\times 10^{-14}$); mixed-precision bound $\le \sqrt{2}\,u_{16}\|k\|_2$ (`max ratio = 0.3825`, matching Qwen2.5 `0.00390625 = ULP_16([4,8))`). | **0** |
| **Theorem 1 & Corollary 1.1** *(Unified Perturbation & Margin Exactness)* | Unified Lipschitz proof $\|\hat{H}_T^{(L)} - H_T^{\text{oracle},(L)}\|_F \le C_L\tau_{\text{kv}} + \Psi_L(s,\Delta,\mathcal{D}) + \varepsilon_{\text{fp16}}(\Delta)$ covering all $(s, \Delta)$ with exact $C_1 = D_1 = 0$; `1,800` trajectory evaluations (`600` interior $s>0,\Delta\neq 0$), `572`/`505` certified matches. | **0** |
| **Lemma 1** *(Extreme-Value Scale Calibration)* | Sub-Gamma correlation-free union bound across `M_LH` in `{576, 784, 1920, 5120}`; `10,000` MC trials prevent `9.14% -> 57.59%` FPR blowup, holding calibrated FPR flat at `0.41%–0.49% <= 5%`. | **0** |
| **Theorem 2** *(Distributed Safety & BFS Model Check)* | Exhaustive BFS across `20,134` reachable concurrent states (`82,319` transitions, `P=2,3`) proves Invariants I1–I3; catches 4/4 injected protocol mutants (`M1`, `M1b` async TOCTOU race, `M2` `Leyline`, `M3` deadlock). | **0** |

---

## Installation & Quickstart

```bash
git clone https://github.com/batistado/mesikv.git
cd mesikv
python3 -m venv .venv && source .venv/bin/activate
pip install --only-binary :all: -e ".[dev]"
```

### Run Full Test Suite (17/17 Unit & Theorem Tests in `< 1s`) & Quickstart Demo

```bash
python3 -m unittest discover -s tests -v
python3 examples/quickstart_surgical_reconcile.py
```

### `vLLM` APC / `LMCache` / HTTP Gateway Usage

```python
from mesikv import (
    LMCacheCoherentConnector,
    MESIKVDirectory,
    MESIKVHTTPMiddleware,
    MESIKVPrefixHashSalt,
)

directory = MESIKVDirectory()
directory.register_resource("py::config.py::RETRY_CAP", "config.py", "RETRY_CAP", "RETRY_CAP = 3")

# 1. Granule-versioned vLLM APC block salt (zero collateral evictions on sibling edits)
salt = MESIKVPrefixHashSalt(directory).compute_extra_salt({"py::config.py::RETRY_CAP"})

# 2. HTTP / Tool Gateway Compare-And-Validate commit gating (Theorem 2)
mw = MESIKVHTTPMiddleware(directory, default_tau_act=0.12)
read_headers = mw.issue_read_headers("agent_coder", {"py::config.py::RETRY_CAP"})

# Collaborator mutates RETRY_CAP -> directory bumps epoch and marks dependent KV Tainted/Invalid
directory.commit_granule_mutation("agent_reviewer", "py::config.py::RETRY_CAP", "RETRY_CAP = 10")
http_code, resp_headers, verdict = mw.validate_action_request(
    "agent_coder",
    read_headers,
    action_block_ids=[8],
    taint_by_granule={"py::config.py::RETRY_CAP": {8: 0.56}},
)
# -> HTTP 409 (RECONCILE_REQUIRED) until Agent Coder runs surgical reconciliation!
```

---

## Repository Structure

```text
mesikv/
├── mesikv/                              # Core Python library
│   ├── granules.py                      # Python AST, structured config & SQLite row-trigger trackers
│   ├── directory.py                     # 4-state MESI-KV directory, ToolCache, KVPool & 32-B wire header
│   ├── taint.py                         # Online FP32 attention taint, Order-Stat calibration & transitive DAG
│   ├── reconciler.py                    # Surgical KV splice + closed-form SO(2) RoPE rotation reconciler
│   └── vllm_lmcache_hooks.py            # Drop-in vLLM APC salt, LMCache connector & HTTP CAV middleware
├── coherencebench/                      # CoherenceBench-Agent v1.0 (24 full-factorial + 8.5K/16.6K suites)
│   ├── scenarios.py                     # AST, config & live SQLite scenarios (1/2-hop, Latent/CoT, Delta=0/!=0)
│   ├── run_coherencebench.py            # Multi-model MPS runner & tau_kv Pareto / ablation sweep
│   ├── run_review_experiments.py        # Wall-clock stage breakdown & 8.5K/16.6K long-horizon runner
│   ├── summarize_results.py             # Generates SUMMARY_TABLES.md with 95% Wilson CIs & wall speedups
│   └── results/                         # Verified JSONs (3B, 7B, Coder-14B N=24 + long_context_and_latency.json)
├── benchmarks/                          # Multi-agent concurrent lease & collateral-isolation benchmark
│   ├── bench_multi_agent_mesi.py        # P in {1,2,4,8} threads + tau_act sweep + AST & WAL SQLite DB
│   └── results/multi_agent_mesi_bench.json
├── pilot/                               # Phase 0/1 go/no-go MPS pilot & baseline verification
├── paper/
│   ├── main.tex                         # 12-page IEEE TPDS LaTeX manuscript (IEEEtran compsoc)
│   ├── main.pdf                         # Compiled 12-page IEEE TPDS preprint PDF
│   ├── references.bib                   # 35 BibTeX references (systems, coherence, attention, theory)
│   ├── validate_latex.py                # Automated IEEE TPDS pre-flight & LaTeX syntax validator
│   ├── mesikv_tpds_overleaf.zip         # Self-contained Overleaf submission bundle (9 files)
│   ├── README.md                        # Build instructions, author roster & TPDS checklist
│   ├── theory/                          # IEEEtran appendix, full proofs, numerical & BFS model checker
│   ├── results/theory_verification.json # 20,134 BFS states + 1,800 Theorem 1 + 10k Lemma 1 MC trials
│   └── figures/                         # 5 vector PDFs + 300-DPI PNGs (fig1..fig5)
├── scripts/
│   ├── generate_paper_figures.py        # Generates paper/figures/fig1..fig5.{pdf,png}
│   └── publish_huggingface.py           # Publishes CoherenceBench-Agent Dataset, Explorer Space & Hub repo
├── examples/
│   └── quickstart_surgical_reconcile.py # Self-contained <0.5s CPU quickstart demo
└── tests/                               # 17 unittest checks (unit, system, theorems & model checker)
```

---

## Citation

```bibtex
@article{syed2026mesikv,
  title   = {{MESI-KV}: Cross-Layer Directory Coherence and Attention-Taint-Bounded Invalidation Across Mutable Workspaces, Semantic Tool Caches, and Disaggregated {KV} Pools},
  author  = {Syed, Mohammed Kamran and Rentala, Anudeep and Rahul, Somesh and Pai, Raghuram Malpe and Dara, Krishna Suman},
  journal = {IEEE Transactions on Parallel and Distributed Systems (TPDS)},
  year    = {2026},
  url     = {https://github.com/batistado/mesikv}
}
```
