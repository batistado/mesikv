# MESI-KV Phase 0/1 Go/No-Go Pilot

Empirical validation of **MESI-KV** (*Cross-Layer Directory Coherence and Attention-Taint-Bounded Invalidation Across Mutable Workspaces, Semantic Tool Caches, and Disaggregated KV Pools*) on `Qwen/Qwen2.5-3B-Instruct` and `Qwen/Qwen2.5-7B-Instruct` (`torch.float16`, Apple M5 Pro `mps`).

## 1. Verified Mathematical & Systems Components

1. **Exact Closed-Form Relative RoPE Key Shift (`apply_rope_delta`):**
   Applies orthogonal 2D relative rotation $R_{\Delta_{\text{pos}}}$ directly to post-RoPE cached keys in `DynamicCache` across positive, zero, and negative integer token-length shifts $\Delta_{\text{pos}} \in \{-41, -7, -3, -1, 0, +1, +4, +11, +53\}$:
   - `max_abs_err = 0.003906` (`< 5e-3` in FP16, 1–2 ULPs) on both 3B and 7B.
   - 100% block-by-block `DynamicCache` prefill matches monolithic prefill (`logit_cosine_similarity = 0.999995` on 3B, `0.999996` on 7B, `top1_token_match = True`).
2. **Zero-Extra-Pass Block Attention Influence & Transitive Taint DAG (`OnlineAttentionTaintTracker`):**
   Computes exact FP32-stabilized per-layer block influence during normal rollout without materializing `[L, H, N, N]` tensors:
   $$\mathcal{I}(B_u \leftarrow B_s) = \max_{l \in [L],\, h \in [H]} \frac{\sum_{j \in B_u} \sum_{i \in B_s} A_{j,i}^{(l,h)} \|V_i^{(l,h)}\|_2}{\sum_{j \in B_u} \|O_j^{(l,h)}\|_2 + \varepsilon}$$
   and propagates transitive taint over the upper-triangular block DAG:
   $$\text{Taint}(B_u, g) = \max_{B_s : g \in \mathcal{R}(B_s)} \left( \mathcal{I}(B_u \leftarrow B_s) + \max_{s < m < u} \mathcal{I}(B_u \leftarrow B_m)\cdot \text{Taint}(B_m, g) \right)$$
3. **3-Tier `MESIDirectory` (`SHARED`, `MODIFIED_PENDING`, `TAINTED_STALE`, `INVALID`):**
   Invalidates stale semantic tool-cache entries and source KV blocks upon external workspace mutation, coalesces contiguous `SHARED` suffix spans for vectorized RoPE key shifting, re-prefills tainted passive bridge blocks, and selectively re-decodes tainted assistant CoT scratchpad blocks.

## 2. Head-to-Head Pilot Results (`20` Multi-Turn Trajectories, `14–16` Turns Each)

### `Qwen/Qwen2.5-3B-Instruct` ($\tau_{\text{kv}} = 0.15$, mean `1,612.4` pre-query tokens)

| Method | Post-Mutation Acc (%) | Stale Retention (%) | Downstream KV Recomputed (%) | KV Saved (%) | Token Speedup vs `Concord` | Reconcile Latency (ms) | $\|\hat{H} - H^{\text{ora}}\|_F$ | Logit KL |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Stale` | 15.0% | 60.0% | 0.0% | 100.0% | 1321.55x | 0.0 | 77.345 | 6.4686 |
| `Leyline` | 30.0% | 60.0% | 0.0% | 100.0% | 37.12x | 43.5 | 73.441 | 6.0239 |
| `PatchKV` | 25.0% | 60.0% | 7.2% | 92.8% | 10.28x | 59.1 | 73.118 | 6.0271 |
| **`MESI-KV`** | **90.0%** | **0.0%** | **12.8%** | **87.2%** | **6.55x** | **622.6** | **16.329** | **0.7159** |
| `Concord` (Oracle) | 85.0% | 0.0% | 100.2% | -0.2% | 1.00x | 950.0 | 0.000 | 0.0000 |

- **Regime Breakdown (`3B`):**
  - *Latent Symbol-Bridge (`L01`–`L10`, pure passive re-prefill):* `Stale` = `30%`, `Leyline` = `50%`, `PatchKV` = `40%`, **`MESI-KV` = `90%` (`15.1%` down)**, `Concord` = `90%`.
  - *Explicit CoT Scratchpad (`C01`–`C10`, 1-hop & 2-hop live-decoded notes):* `Stale` = `0%`, `Leyline` = `10%`, `PatchKV` = `10%`, **`MESI-KV` = `90%` (`10.6%` down)**, `Concord` = `80%`.

### `Qwen/Qwen2.5-7B-Instruct` ($\tau_{\text{kv}} = 0.15$, mean `1,623.0` pre-query tokens)

| Method | Post-Mutation Acc (%) | Stale Retention (%) | Downstream KV Recomputed (%) | KV Saved (%) | Token Speedup vs `Concord` | Reconcile Latency (ms) | $\|\hat{H} - H^{\text{ora}}\|_F$ | Logit KL |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Stale` | 5.0% | 95.0% | 0.0% | 100.0% | 1331.85x | 0.0 | 146.695 | 9.5139 |
| `Leyline` | 10.0% | 90.0% | 0.0% | 100.0% | 37.41x | 77.8 | 141.469 | 9.2396 |
| `PatchKV` | 10.0% | 90.0% | 7.2% | 92.8% | 10.36x | 109.3 | 141.001 | 9.2370 |
| **`MESI-KV`** | **85.0%** | **10.0%** | **42.6%** | **57.4%** | **2.26x** | **1989.5** | **32.785** | **0.0002** |
| `Concord` (Oracle) | 85.0% | 10.0% | 100.1% | -0.1% | 1.00x | 2438.7 | 0.000 | 0.0000 |

- **Regime Breakdown (`7B`):**
  - *Latent Symbol-Bridge (`L01`–`L10`):* `Stale` = `10%`, `Leyline` = `20%`, `PatchKV` = `20%`, **`MESI-KV` = `70%` (`53.5%` down)**, `Concord` = `70%` (**100% Oracle parity**).
  - *Explicit CoT Scratchpad (`C01`–`C10`):* `Stale` = `0%`, `Leyline` = `0%`, `PatchKV` = `0%`, **`MESI-KV` = `100%` (`31.7%` down)**, `Concord` = `100%` (**+100.0pp over `Leyline` & `PatchKV`**).

## 3. $\tau_{\text{kv}}$ Pareto Frontier & Theorem 1 Perturbation Validation

| $\tau_{\text{kv}}$ | `3B` Acc (%) | `3B` KV Saved (%) | `3B` Speedup | `3B` $\|\Delta H\|_F$ | `7B` Acc (%) | `7B` KV Saved (%) | `7B` Speedup | `7B` $\|\Delta H\|_F$ | `7B` Logit KL |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `0.01` | 85.0% | -0.1% | 1.00x | 0.000 | 85.0% | -0.1% | 1.00x | 0.000 | 0.0000 |
| `0.03` | 85.0% | 7.1% | 1.07x | 1.754 | 85.0% | -0.1% | 1.00x | 0.000 | 0.0000 |
| `0.05` | 90.0% | 33.2% | 1.47x | 11.182 | 85.0% | 2.2% | 1.02x | 3.701 | 0.0000 |
| `0.08` | 90.0% | 65.6% | 2.75x | 13.601 | 85.0% | 19.4% | 1.23x | 17.098 | 0.0000 |
| `0.10` | 90.0% | 77.6% | 4.06x | 14.361 | 85.0% | 33.8% | 1.49x | 24.338 | 0.0001 |
| `0.15` | **90.0%** | **87.2%** | **6.55x** | **16.329** | **85.0%** | **57.4%** | **2.26x** | **32.785** | **0.0002** |
| `0.20` | 70.0% | 89.9% | 7.94x | 34.787 | 70.0% | 74.6% | 3.64x | 48.024 | 0.6774 |
| `0.30` | 50.0% | 95.5% | 14.10x | 61.496 | 50.0% | 89.9% | 7.99x | 99.757 | 5.9180 |
| `0.50` | 30.0% | 100.0% | 37.12x | 73.441 | 15.0% | 99.0% | 27.29x | 140.869 | 9.2396 |

## 4. Reproducing

```bash
# Run CPU unit tests (RoPE group homomorphism, transitive 2-hop taint DAG, MESI directory invalidation):
/Users/mksyed/Documents/research/marginkv/pilot/.venv/bin/python tests/test_mesikv_unit.py

# Run Step 1 RoPE & DynamicCache verification only:
/Users/mksyed/Documents/research/marginkv/pilot/.venv/bin/python pilot/mesi_kv_pilot.py --verify-only

# Run full 20-trajectory 3B + 7B benchmark & Pareto sweep:
/Users/mksyed/Documents/research/marginkv/pilot/.venv/bin/python pilot/mesi_kv_pilot.py
```
