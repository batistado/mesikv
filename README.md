# MESI-KV

**Cross-Layer Directory Coherence and Attention-Taint-Bounded Invalidation Across Mutable Workspaces, Semantic Tool Caches, and Disaggregated KV Pools**

[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB.svg)](pyproject.toml)
[![IEEE TPDS Preprint](https://img.shields.io/badge/IEEE_TPDS-12--Page_Preprint_PDF-b31b1b.svg)](paper/main.pdf)
[![HF Dataset: CoherenceBench-Agent](https://img.shields.io/badge/%F0%9F%A4%97_Dataset-CoherenceBench--Agent-ffcc00.svg)](https://huggingface.co/datasets/batistado/CoherenceBench-Agent)
[![HF Space: MESI-KV-Explorer](https://img.shields.io/badge/%F0%9F%A4%97_Space-MESI--KV--Explorer-ff9d00.svg)](https://huggingface.co/spaces/batistado/MESI-KV-Explorer)
[![HF Hub: MESI-KV](https://img.shields.io/badge/%F0%9F%A4%97_Hub-MESI--KV-ffd21e.svg)](https://huggingface.co/batistado/MESI-KV)

> **Target Venue:** IEEE Transactions on Parallel and Distributed Systems (TPDS) — [**12-Page Compiled PDF**](paper/main.pdf) | [**Overleaf Submission Archive (`.zip`)**](paper/mesikv_tpds_overleaf.zip) | [**LaTeX Source**](paper/main.tex)

`MESI-KV` eliminates stale memoized KV-cache hallucinations and cross-agent cache poisoning when external Python modules, configuration manifests, or SQLite database rows mutate mid-trajectory—matching **`91.7%–100.0%` `Concord` oracle agreement** across `Qwen2.5-3B`, `Qwen2.5-7B`, and `Qwen2.5-Coder-14B` while **saving `71.6%–89.1%` of downstream KV-cache tokens** (`3.15x–6.86x` prefill token speedup).

![MESI-KV Architecture Overview](paper/figures/fig1_architecture_overview.png)

---

## Why Existing Agent Serving Caches Silently Break

When a coding or database agent reads `RETRY_CAP = 3` at Turn 2 ($B_2$), computes *"max timeout is `3 * 4 = 12s`"* at Turn 8 ($B_8$), inspects unrelated files for 10 more turns, and a collaborator updates `RETRY_CAP = 10` on disk at Turn 15, existing systems fail in three ways:

1. **Stale Cache Blindness (`vLLM` APC + `ToolCaching` + `LMCache`):** Returns `0%–8.3%` post-mutation accuracy (`79.2%–100.0%` stale retention) and **`47.96%` mean stale semantic tool-cache hits** (`60.19%` at $P=8$ concurrent agents).
2. **Nuclear Prefix Flush (`Concord`):** Recomputing everything downstream from Turn 2 achieves oracle accuracy (`79.2%–100.0%`), but **flushes `~100%` of cached downstream KV blocks** and triggers **`100%` false-positive collateral evictions** when coarse file/table watchers fire on unrelated sibling functions or rows.
3. **Naive Local Patching (`Leyline` & `PatchKV`):** Splicing $B_2 \to B_2'$ and rotating suffix RoPE keys (plus a local `[s, s+1]` window in `PatchKV`) leaves Turn 8's memoized Value (`V`) vectors untouched—resulting in **`0.0%–8.3%` post-mutation accuracy** (`87.5%–100.0%` stale retention on `7B` and `Coder-14B`).

---

## 3-Tier `MESI-KV` Architecture

1. **Tier 1 — Fine-Grained Workspace Granules ([`mesikv/granules.py`](mesikv/granules.py)):** Tracks `(file_path, symbol_name, sha256)` digests via `PythonASTGranuleTracker`, `StructuredConfigGranuleTracker` (`.env`/TOML/JSON), and live `SQLiteRowGranuleTracker` (`AFTER INSERT/UPDATE/DELETE` triggers), isolating collateral edits to unrelated sibling code or rows (**`0.00%` false-positive collateral eviction**).
2. **Tier 2 — 4-State Distributed Lease Directory ([`mesikv/directory.py`](mesikv/directory.py)):** Maintains `{Shared (S), Modified-Pending (M), Tainted-Stale (T), Invalid (I)}` leases with 64-bit monotonic epochs, synchronous `Write-Invalidate Fencing`, `TC-CAS-Fill` async race protection, `Compare-And-Validate` (`CAV`) action commit gating, and **32-byte `MESIKVBlockHeader` metadata** (`0.00013%–0.00068%` of FP16 block memory).
3. **Tier 3 — Scale-Invariant Order-Statistic Attention Taint & Surgical RoPE Reconciliation ([`mesikv/taint.py`](mesikv/taint.py), [`mesikv/reconciler.py`](mesikv/reconciler.py)):** Accumulates pre-scaled FP32 block influence $\tilde{\mathcal{I}}(B_u \leftarrow B_m)$ online, subtracts the sub-Gamma $(L \times H)$ extreme-value baseline $\beta(L, H)$ (**Lemma 1**), solves the multi-hop transitive taint DAG $\operatorname{Taint}(B_u, g)$, recomputes *only* source + tainted blocks ($> \tau_{\text{kv}}^*$), and aligns retained clean blocks via closed-form $SO(2)$ relative RoPE shifts $R_\Delta$ (**Proposition 1**).

---

## Verified Headline Results

### 1. `CoherenceBench-Agent` v1.0 (`FP16`, Apple M5 Pro `mps`, Universal $\tau_{\text{kv}}^* = 0.12$)

Evaluated across **24 full-factorial 15–16-turn trajectories** (`python_ast`, `config_env`, `sqlite_db`; 1-hop & 2-hop; `Latent Bridge` & `Explicit CoT`; `Delta = 0` & `Delta != 0`) on `Qwen2.5-3B`/`7B` and the balanced **12-scenario subset** on `Qwen2.5-Coder-14B`:

| Model | Method | Post-Mutation Acc (%) | Oracle Match (%) | Stale Retention (%) | Downstream KV Saved (%) | Prefill Speedup vs. Concord | Mean $\|\Delta H\|_F$ | Mean KL Div |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`Qwen2.5-3B-Instruct`** (`N=24`) | `Stale` | 8.33 | 8.33 | 79.17 | 100.00 | 1400.46x | 81.266 | 8.0422 |
| | `Leyline` | 4.17 | 16.67 | 79.17 | 100.00 | 23.91x | 75.871 | 7.8067 |
| | `PatchKV` | 4.17 | 16.67 | 79.17 | 93.07 | 9.24x | 75.676 | 7.7988 |
| | **`MESI-KV`** | **79.17** | **100.00** | **0.00** | **89.14** | **6.86x** | **10.476** | **0.0003** |
| | `Concord` (Oracle) | 79.17 | 100.00 | 0.00 | 0.05 | 1.00x | 0.000 | 0.0000 |
| **`Qwen2.5-7B-Instruct`** (`N=24`) | `Stale` | 0.00 | 8.33 | 91.67 | 100.00 | 1395.25x | 172.780 | 11.0844 |
| | `Leyline` | 8.33 | 16.67 | 87.50 | 100.00 | 23.82x | 163.906 | 9.5881 |
| | `PatchKV` | 8.33 | 16.67 | 87.50 | 93.04 | 9.20x | 163.595 | 9.5874 |
| | **`MESI-KV`** *(at $\tau^*=0.12$)* | **79.17** | **91.67** | **16.67** | **84.45** | **5.23x** | **72.202** | **0.6268** |
| | **`MESI-KV`** *(at $\tau=0.08$)* | **87.50** | **100.00** | **12.50** | **68.87** | **2.92x** | **54.082** | **0.0003** |
| | `Concord` (Oracle) | 87.50 | 100.00 | 12.50 | 0.10 | 1.00x | 0.000 | 0.0000 |
| **`Qwen2.5-Coder-14B-Instruct`** (`N=12`) | `Stale` | 0.00 | 0.00 | 100.00 | 100.00 | 1389.58x | 89.656 | 4.9271 |
| | `Leyline` | 0.00 | 0.00 | 100.00 | 100.00 | 23.82x | 79.638 | 4.3136 |
| | `PatchKV` | 0.00 | 0.00 | 100.00 | 93.01 | 9.18x | 79.791 | 4.3116 |
| | **`MESI-KV`** *(at $\tau^*=0.12$)* | **100.00** | **100.00** | **0.00** | **71.59** | **3.15x** | **19.769** | **0.0000** |
| | **`MESI-KV`** *(at $\tau=0.15$)* | **100.00** | **100.00** | **0.00** | **80.06** | **4.26x** | **20.125** | **0.0000** |
| | `Concord` (Oracle) | 100.00 | 100.00 | 0.00 | -0.01 | 1.00x | 0.000 | 0.0000 |

### 2. Core Ablations (`Order-Stat` Scale Invariance & `Transitive` Multi-Hop DAG)

| Ablation Axis | Model | Baseline Variant | `MESI-KV` Full Variant |
| :--- | :--- | :--- | :--- |
| **Order-Stat vs. `Raw Max` ($\tau=0.12$)** | `Qwen2.5-3B` (`576` heads) | `67.60%` KV saved (`2.84x`) | **`89.14%` KV saved (`6.86x`, `+21.5 pp`)** |
| **Order-Stat vs. `Raw Max` ($\tau=0.12$)** | `Qwen2.5-7B` (`784` heads) | `32.44%` KV saved (`1.45x`) | **`84.45%` KV saved (`5.23x`, `+52.0 pp`)** |
| **Order-Stat vs. `Raw Max` ($\tau=0.12$)** | `Qwen2.5-Coder-14B` (`1,920` heads) | `1.68%` KV saved (`1.02x`, collapses) | **`71.59%` KV saved (`3.15x`) / `80.06%` at `0.15`** |
| **Transitive vs. `1-Hop` (2-Hop CoT)** | `Qwen2.5-3B` (`N=6`) | `0.00%` Acc | **`50.00%` Acc (`100%` of Oracle, `87.59%` KV saved)** |
| **Transitive vs. `1-Hop` (2-Hop CoT)** | `Qwen2.5-7B` (`N=6`) | `16.67%` Acc | **`66.67%` Acc (`+50.0 pp`, `89.28%` KV saved)** |
| **Transitive vs. `1-Hop` (2-Hop CoT)** | `Qwen2.5-Coder-14B` (`N=3`) | `0.00%` Acc | **`100.00%` Acc (`+100.0 pp`, `83.59%` KV saved)** |

![Multi-Model Accuracy & Lemma 1 Savings](paper/figures/fig3_accuracy_and_ablations.png)

### 3. Concurrent Multi-Agent Coherence & AST/SQLite Collateral Isolation (`P in {1, 2, 4, 8}`, `500` ops/level)

| Protocol | Mean Stale Tool Hit (%) | Mean Stale KV Reuse (%) | Mean Poisoned Commit (%) | Mean Collateral AST/SQLite Evict (%) | Read Lease `p50` | Write-Invalidate `p99` ($P=8$) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `No-Coherence` (`vLLM`+`ToolCaching`+`LMCache`) | 47.96% | 88.03% | 100.00% | 0.00% | 1.39 us | — |
| `Coarse-File-Table` (`Concord`-style) | 0.00% | 0.00% | 0.00% | **100.00%** | 0.65 us | — |
| **`MESI-KV` (Symbol/Row Leases + CAV Gate)** | **0.00%** | **0.00%** | **0.00%** | **0.00%** | **0.66 us** | **16.21 us** |

---

## Formal Mathematical Guarantees ([`THEOREMS_AND_PROOFS.md`](paper/theory/THEOREMS_AND_PROOFS.md))

| Result | Scope & Numerical / Formal Verification (`tests/test_theorems.py`) | Violations |
| :--- | :--- | :---: |
| **Proposition 1** *(RoPE Group Homomorphism & FP16 Bound)* | Exact $SO(2)^{d_h/2}$ homomorphism $R(p+\Delta) = R(\Delta)R(p)$ (`FP64` key error $6.64\times 10^{-14}$); mixed-precision bound $\le \sqrt{2}\,u_{16}\|k\|_2$ (`max ratio = 0.3825`, matching Qwen2.5 `0.00390625 = ULP_16([4,8))`). | **0** |
| **Theorem 1 & Corollary 1.1** *(Perturbation & Margin Exactness)* | Layerwise Lipschitz proof $\|\hat{H}_T^{(L)} - H_T^{\text{oracle},(L)}\|_F \le C_L\tau_{\text{kv}} + \varepsilon_{\text{fp16}}(\Delta)$ with exact $C_1 = 0$; `1,200` trajectory evaluations (`FP64`/`FP16`), `524`/`460` margin-certified greedy matches (`338` partial surgical recomputes). | **0** |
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
├── coherencebench/                      # CoherenceBench-Agent v1.0 (24 full-factorial scenarios)
│   ├── scenarios.py                     # AST, config & live SQLite scenarios (1/2-hop, Latent/CoT, Delta=0/!=0)
│   ├── run_coherencebench.py            # Multi-model MPS runner & tau_kv Pareto / ablation sweep
│   ├── summarize_results.py             # Generates SUMMARY_TABLES.md
│   └── results/                         # Verified JSONs (3B, 7B, Coder-14B) + SUMMARY_TABLES.md
├── benchmarks/                          # Multi-agent concurrent lease & collateral-isolation benchmark
│   ├── bench_multi_agent_mesi.py        # P in {1,2,4,8} threads + real temp Python AST & WAL SQLite DB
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
│   ├── results/theory_verification.json # 20,134 BFS states + 1,200 Theorem 1 + 10k Lemma 1 MC trials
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
