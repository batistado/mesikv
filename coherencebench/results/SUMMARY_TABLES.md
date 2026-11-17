# CoherenceBench-Agent v1.0 — Empirical Summary Tables

Universal Order-Statistic Taint Threshold: `tau_kv = 0.12` (`FP16`, Apple M5 Pro `mps`).

## 1. Main Head-to-Head Comparison Across Model Scales (with 95% Wilson CIs & Wall-Clock Latency)

### Qwen2.5-3B-Instruct (`N = 24` Scenarios, Mean Context = `1695.7` tokens)

| Method | Post-Mutation Acc (%) [95% CI] | Oracle Match (%) [95% CI] | Stale Ret. (%) | KV Saved (%) | Prefill Tok Ratio | Reconcile Lat (ms) | Wall Speedup | Mean `||dH||_F` | Mean KL |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Stale** | 8.33 [2.3, 25.8] | 8.33 [2.3, 25.8] | 79.17 | 100.00 | 1400.46x | 0.0 | 106435.36x | 81.266 | 8.0422 |
| **Leyline** | 4.17 [0.7, 20.2] | 16.67 [6.7, 35.9] | 79.17 | 100.00 | 23.91x | 48.0 | 22.15x | 75.871 | 7.8067 |
| **PatchKV** | 4.17 [0.7, 20.2] | 16.67 [6.7, 35.9] | 79.17 | 93.07 | 9.24x | 67.8 | 15.69x | 75.676 | 7.7988 |
| **MESI-KV** | 79.17 [59.5, 90.8] | 100.00 [86.2, 100.0] | 0.00 | 89.14 | 6.86x | 618.9 | 1.72x | 10.476 | 0.0003 |
| **Concord** | 79.17 [59.5, 90.8] | 100.00 [86.2, 100.0] | 0.00 | 0.05 | 1.00x | 1064.3 | 1.00x | 0.000 | 0.0000 |

### Qwen2.5-7B-Instruct (`N = 24` Scenarios, Mean Context = `1691.1` tokens)

| Method | Post-Mutation Acc (%) [95% CI] | Oracle Match (%) [95% CI] | Stale Ret. (%) | KV Saved (%) | Prefill Tok Ratio | Reconcile Lat (ms) | Wall Speedup | Mean `||dH||_F` | Mean KL |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Stale** | 0.00 [0.0, 13.8] | 8.33 [2.3, 25.8] | 91.67 | 100.00 | 1395.25x | 0.0 | 182051.83x | 172.780 | 11.0844 |
| **Leyline** | 8.33 [2.3, 25.8] | 16.67 [6.7, 35.9] | 87.50 | 100.00 | 23.82x | 94.9 | 19.17x | 163.906 | 9.5881 |
| **PatchKV** | 8.33 [2.3, 25.8] | 16.67 [6.7, 35.9] | 87.50 | 93.04 | 9.20x | 125.6 | 14.49x | 163.595 | 9.5874 |
| **MESI-KV** | 79.17 [59.5, 90.8] | 91.67 [74.2, 97.7] | 16.67 | 84.45 | 5.23x | 1099.7 | 1.66x | 72.202 | 0.6268 |
| **Concord** | 87.50 [69.0, 95.7] | 100.00 [86.2, 100.0] | 12.50 | 0.10 | 1.00x | 1820.5 | 1.00x | 0.000 | 0.0000 |

### Qwen2.5-Coder-14B-Instruct (`N = 24` Scenarios, Mean Context = `1683.0` tokens)

| Method | Post-Mutation Acc (%) [95% CI] | Oracle Match (%) [95% CI] | Stale Ret. (%) | KV Saved (%) | Prefill Tok Ratio | Reconcile Lat (ms) | Wall Speedup | Mean `||dH||_F` | Mean KL |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Stale** | 0.00 [0.0, 13.8] | 0.00 [0.0, 13.8] | 100.00 | 100.00 | 1388.54x | 0.0 | 360397.03x | 87.493 | 4.6501 |
| **Leyline** | 0.00 [0.0, 13.8] | 0.00 [0.0, 13.8] | 100.00 | 100.00 | 23.70x | 241.4 | 14.93x | 79.138 | 4.0606 |
| **PatchKV** | 0.00 [0.0, 13.8] | 0.00 [0.0, 13.8] | 100.00 | 93.00 | 9.16x | 307.0 | 11.74x | 79.125 | 4.0597 |
| **MESI-KV** | 100.00 [86.2, 100.0] | 100.00 [86.2, 100.0] | 0.00 | 73.95 | 3.41x | 1857.6 | 1.94x | 21.336 | 0.0000 |
| **Concord** | 100.00 [86.2, 100.0] | 100.00 [86.2, 100.0] | 0.00 | -0.01 | 1.00x | 3604.0 | 1.00x | 0.000 | 0.0000 |

## 2. Ablation A: Order-Statistic Calibration vs. Raw Max (`L x H` Scale Invariance)

| Model (`L x H` Heads) | Variant | Acc (%) | Downstream KV Saved (%) | Prefill Tok Ratio | Wall Speedup | Mean `||dH||_F` |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `Qwen/Qwen2.5-3B-Instruct` | Order-Stat Calibrated (tau=0.12) | 79.17 | 89.14 | 6.86x | 1.72x | 10.476 |
| `Qwen/Qwen2.5-3B-Instruct` | Raw Max_{l,h} (tau=0.12) | 79.17 | 67.60 | 2.84x | 1.37x | 9.367 |
| `Qwen/Qwen2.5-3B-Instruct` | Raw Max_{l,h} (tau=0.15) | 79.17 | 78.10 | 3.98x | 1.41x | 8.390 |
| `Qwen/Qwen2.5-7B-Instruct` | Order-Stat Calibrated (tau=0.12) | 79.17 | 84.45 | 5.23x | 1.66x | 72.202 |
| `Qwen/Qwen2.5-7B-Instruct` | Raw Max_{l,h} (tau=0.12) | 87.50 | 32.44 | 1.45x | 1.13x | 32.419 |
| `Qwen/Qwen2.5-7B-Instruct` | Raw Max_{l,h} (tau=0.15) | 87.50 | 43.29 | 1.70x | 1.20x | 45.860 |
| `Qwen/Qwen2.5-Coder-14B-Instruct` | Order-Stat Calibrated (tau=0.12) | 100.00 | 73.95 | 3.41x | 1.94x | 21.336 |
| `Qwen/Qwen2.5-Coder-14B-Instruct` | Raw Max_{l,h} (tau=0.12) | 100.00 | 3.39 | 1.03x | 1.11x | 2.373 |
| `Qwen/Qwen2.5-Coder-14B-Instruct` | Raw Max_{l,h} (tau=0.15) | 100.00 | 8.99 | 1.09x | 1.15x | 2.931 |

## 3. Ablation B: 1-Hop Direct Influence vs. Multi-Hop Transitive Taint DAG (on 2-Hop Chains)

| Model | Subset | 1-Hop Only Acc (%) | MESI-KV Transitive Acc (%) | Concord Oracle Acc (%) | MESI-KV KV Saved (%) |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `Qwen/Qwen2.5-3B-Instruct` | All 2-Hop Scenarios (`N=12`) | 41.67 | 66.67 | 66.67 | 86.98 |
| `Qwen/Qwen2.5-3B-Instruct` | 2-Hop Explicit CoT (`N=6`) | 0.00 | 50.00 | 50.00 | 87.59 |
| `Qwen/Qwen2.5-3B-Instruct` | 2-Hop Latent Bridge (`N=6`) | 83.33 | 83.33 | 83.33 | 86.36 |
| `Qwen/Qwen2.5-7B-Instruct` | All 2-Hop Scenarios (`N=12`) | 41.67 | 66.67 | 83.33 | 82.29 |
| `Qwen/Qwen2.5-7B-Instruct` | 2-Hop Explicit CoT (`N=6`) | 16.67 | 66.67 | 100.00 | 89.28 |
| `Qwen/Qwen2.5-7B-Instruct` | 2-Hop Latent Bridge (`N=6`) | 66.67 | 66.67 | 66.67 | 75.31 |
| `Qwen/Qwen2.5-Coder-14B-Instruct` | All 2-Hop Scenarios (`N=12`) | 58.33 | 100.00 | 100.00 | 75.90 |
| `Qwen/Qwen2.5-Coder-14B-Instruct` | 2-Hop Explicit CoT (`N=6`) | 16.67 | 100.00 | 100.00 | 81.10 |
| `Qwen/Qwen2.5-Coder-14B-Instruct` | 2-Hop Latent Bridge (`N=6`) | 100.00 | 100.00 | 100.00 | 70.70 |

## 4. Domain & Signed-Length Shift Breakdown (`MESI-KV` vs. `PatchKV` vs. `Concord`)

| Model | Stratum | PatchKV Acc (%) | MESI-KV Acc (%) | Concord Acc (%) | MESI-KV KV Saved (%) |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `Qwen/Qwen2.5-3B-Instruct` | Domain `python_ast` (`N=8`) | 0.00 | 62.50 | 62.50 | 91.60 |
| `Qwen/Qwen2.5-3B-Instruct` | Domain `config_env` (`N=8`) | 12.50 | 87.50 | 87.50 | 89.40 |
| `Qwen/Qwen2.5-3B-Instruct` | Domain `sqlite_db` (`N=8`) | 0.00 | 87.50 | 87.50 | 86.42 |
| `Qwen/Qwen2.5-3B-Instruct` | Same-Length (`Delta = 0`) (`N=12`) | 8.33 | 66.67 | 66.67 | 90.40 |
| `Qwen/Qwen2.5-3B-Instruct` | Variable-Length (`Delta != 0` RoPE) (`N=12`) | 0.00 | 91.67 | 91.67 | 87.88 |
| `Qwen/Qwen2.5-7B-Instruct` | Domain `python_ast` (`N=8`) | 0.00 | 87.50 | 100.00 | 90.36 |
| `Qwen/Qwen2.5-7B-Instruct` | Domain `config_env` (`N=8`) | 12.50 | 87.50 | 100.00 | 87.23 |
| `Qwen/Qwen2.5-7B-Instruct` | Domain `sqlite_db` (`N=8`) | 12.50 | 62.50 | 62.50 | 75.75 |
| `Qwen/Qwen2.5-7B-Instruct` | Same-Length (`Delta = 0`) (`N=12`) | 8.33 | 75.00 | 83.33 | 85.27 |
| `Qwen/Qwen2.5-7B-Instruct` | Variable-Length (`Delta != 0` RoPE) (`N=12`) | 8.33 | 83.33 | 91.67 | 83.62 |
| `Qwen/Qwen2.5-Coder-14B-Instruct` | Domain `python_ast` (`N=8`) | 0.00 | 100.00 | 100.00 | 87.44 |
| `Qwen/Qwen2.5-Coder-14B-Instruct` | Domain `config_env` (`N=8`) | 0.00 | 100.00 | 100.00 | 85.75 |
| `Qwen/Qwen2.5-Coder-14B-Instruct` | Domain `sqlite_db` (`N=8`) | 0.00 | 100.00 | 100.00 | 48.65 |
| `Qwen/Qwen2.5-Coder-14B-Instruct` | Same-Length (`Delta = 0`) (`N=12`) | 0.00 | 100.00 | 100.00 | 74.49 |
| `Qwen/Qwen2.5-Coder-14B-Instruct` | Variable-Length (`Delta != 0` RoPE) (`N=12`) | 0.00 | 100.00 | 100.00 | 73.41 |

## 5. Wall-Clock Stage Breakdown & Long-Horizon (`1.7K` / `8.5K` / `16.5K` Tokens) Scaling

| Model | Horizon (Blocks / Mean Tok) | Prefill Ovh (%) | Cal+DAG (ms) | RoPE Splice (ms) | PatchKV Ora (%) | MESI-KV Ora (%) | MESI-KV Saved (%) | RawMax Saved (%) | Wall Speedup vs. Concord |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Qwen/Qwen2.5-3B-Instruct` | `1.7k_15turns` (`15.0` / `1710.0`) | +48.1% | 3.57 | 8.3 | 0.0 | **100.0** | **89.47** | 73.53 | **1.36x** (`1081` vs `1469` ms) |
| `Qwen/Qwen2.5-3B-Instruct` | `8k_64turns` (`64.0` / `8530.8`) | +119.6% | 40.02 | 33.2 | 16.7 | **100.0** | **98.18** | 88.37 | **4.64x** (`1152` vs `5347` ms) |
| `Qwen/Qwen2.5-3B-Instruct` | `16k_124turns` (`124.0` / `16600.3`) | +171.3% | 115.90 | 64.0 | 16.7 | **83.3** | **98.86** | 94.39 | **10.98x** (`1038` vs `11403` ms) |
| `Qwen/Qwen2.5-7B-Instruct` | `1.7k_15turns` (`15.0` / `1694.0`) | +17.3% | 4.23 | 9.7 | 0.0 | **100.0** | **83.82** | 34.89 | **1.62x** (`1188` vs `1921` ms) |
| `Qwen/Qwen2.5-7B-Instruct` | `8k_64turns` (`64.0` / `8511.0`) | +87.9% | 49.90 | 49.3 | 0.0 | **83.3** | **96.66** | 69.97 | **4.91x** (`1786` vs `8766` ms) |
| `Qwen/Qwen2.5-7B-Instruct` | `16k_124turns` (`124.0` / `16584.2`) | +129.5% | 125.59 | 100.4 | 0.0 | **83.3** | **97.80** | 80.39 | **18.49x** (`969` vs `17921` ms) |
| `Qwen/Qwen2.5-Coder-14B-Instruct` | `1.7k_15turns` (`15.0` / `1684.5`) | +33.9% | 8.99 | 29.7 | 0.0 | **100.0** | **75.82** | 1.05 | **1.84x** (`1586` vs `2925` ms) |
| `Qwen/Qwen2.5-Coder-14B-Instruct` | `8k_64turns` (`64.0` / `8498.5`) | +97.7% | 82.55 | 175.4 | 0.0 | **83.3** | **93.88** | 13.61 | **8.41x** (`2128` vs `17889` ms) |

## 6. `tau_kv` Pareto Frontier (Order-Statistic Calibrated vs. Raw Max)

### Qwen2.5-3B-Instruct

| `tau_kv` | Order-Stat Acc (%) | Order-Stat KV Saved (%) | Tok Ratio | Wall Speedup | Raw-Max Acc (%) | Raw-Max KV Saved (%) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.01 | 79.17 | 12.81 | 1.14x | 1.04x | 79.17 | 0.05 |
| 0.03 | 79.17 | 47.50 | 1.83x | 1.21x | 79.17 | 2.27 |
| 0.05 | 79.17 | 69.21 | 2.97x | 1.36x | 79.17 | 14.44 |
| 0.08 | 79.17 | 84.59 | 5.27x | 1.50x | 79.17 | 41.99 |
| 0.10 | 79.17 | 87.74 | 6.28x | 1.52x | 79.17 | 57.74 |
| 0.12 | 79.17 | 89.14 | 6.86x | 1.72x | 79.17 | 67.60 |
| 0.15 | 75.00 | 91.03 | 7.85x | 1.91x | 79.17 | 78.10 |
| 0.20 | 58.33 | 92.81 | 9.05x | 2.43x | 70.83 | 88.32 |
| 0.35 | 12.50 | 99.27 | 20.51x | 8.05x | 50.00 | 93.96 |

### Qwen2.5-7B-Instruct

| `tau_kv` | Order-Stat Acc (%) | Order-Stat KV Saved (%) | Tok Ratio | Wall Speedup | Raw-Max Acc (%) | Raw-Max KV Saved (%) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.01 | 87.50 | 4.67 | 1.04x | 1.01x | 87.50 | 0.10 |
| 0.03 | 87.50 | 26.14 | 1.33x | 1.09x | 87.50 | 0.10 |
| 0.05 | 87.50 | 43.32 | 1.70x | 1.19x | 87.50 | 1.12 |
| 0.08 | 87.50 | 68.87 | 2.92x | 1.38x | 87.50 | 12.40 |
| 0.10 | 83.33 | 75.97 | 3.66x | 1.47x | 87.50 | 22.89 |
| 0.12 | 79.17 | 84.45 | 5.23x | 1.66x | 87.50 | 32.44 |
| 0.15 | 66.67 | 87.35 | 6.13x | 2.09x | 87.50 | 43.29 |
| 0.20 | 58.33 | 91.87 | 8.37x | 3.26x | 87.50 | 60.39 |
| 0.35 | 25.00 | 98.20 | 16.88x | 9.53x | 58.33 | 86.18 |

### Qwen2.5-Coder-14B-Instruct

| `tau_kv` | Order-Stat Acc (%) | Order-Stat KV Saved (%) | Tok Ratio | Wall Speedup | Raw-Max Acc (%) | Raw-Max KV Saved (%) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.01 | 100.00 | 0.35 | 1.00x | 1.09x | 100.00 | -0.01 |
| 0.03 | 100.00 | 23.85 | 1.29x | 1.27x | 100.00 | -0.01 |
| 0.05 | 100.00 | 34.33 | 1.49x | 0.61x | 100.00 | -0.01 |
| 0.08 | 100.00 | 52.54 | 2.00x | 1.22x | 100.00 | -0.01 |
| 0.10 | 100.00 | 64.02 | 2.57x | 1.77x | 100.00 | 0.31 |
| 0.12 | 100.00 | 73.95 | 3.41x | 1.94x | 100.00 | 3.39 |
| 0.15 | 100.00 | 80.87 | 4.41x | 2.13x | 100.00 | 8.99 |
| 0.20 | 79.17 | 88.83 | 6.69x | 2.82x | 100.00 | 18.74 |
| 0.35 | 25.00 | 98.25 | 16.87x | 6.20x | 100.00 | 42.58 |

