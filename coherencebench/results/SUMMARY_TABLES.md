# CoherenceBench-Agent v1.0 — Empirical Summary Tables

Universal Order-Statistic Taint Threshold: `tau_kv = 0.12` (`FP16`, Apple M5 Pro `mps`).

## 1. Main Head-to-Head Comparison Across Model Scales

### Qwen2.5-3B-Instruct (24 Scenarios) (`N = 24`, Mean Context = `1695.7` tokens)

| Method | Post-Mutation Acc (%) | Oracle Match (%) | Stale Retention (%) | Downstream KV Saved (%) | Prefill Speedup vs. Concord | Mean `||dH||_F` | Mean KL Div |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Stale** | 8.33 | 8.33 | 79.17 | 100.00 | 1400.46x | 81.266 | 8.0422 |
| **Leyline** | 4.17 | 16.67 | 79.17 | 100.00 | 23.91x | 75.871 | 7.8067 |
| **PatchKV** | 4.17 | 16.67 | 79.17 | 93.07 | 9.24x | 75.676 | 7.7988 |
| **MESI-KV** | 79.17 | 100.00 | 0.00 | 89.14 | 6.86x | 10.476 | 0.0003 |
| **Concord** | 79.17 | 100.00 | 0.00 | 0.05 | 1.00x | 0.000 | 0.0000 |

### Qwen2.5-7B-Instruct (24 Scenarios) (`N = 24`, Mean Context = `1691.1` tokens)

| Method | Post-Mutation Acc (%) | Oracle Match (%) | Stale Retention (%) | Downstream KV Saved (%) | Prefill Speedup vs. Concord | Mean `||dH||_F` | Mean KL Div |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Stale** | 0.00 | 8.33 | 91.67 | 100.00 | 1395.25x | 172.780 | 11.0844 |
| **Leyline** | 8.33 | 16.67 | 87.50 | 100.00 | 23.82x | 163.906 | 9.5881 |
| **PatchKV** | 8.33 | 16.67 | 87.50 | 93.04 | 9.20x | 163.595 | 9.5874 |
| **MESI-KV** | 79.17 | 91.67 | 16.67 | 84.45 | 5.23x | 72.202 | 0.6268 |
| **Concord** | 87.50 | 100.00 | 12.50 | 0.10 | 1.00x | 0.000 | 0.0000 |

### Qwen2.5-Coder-14B-Instruct (12-Scenario Balanced Subset) (`N = 12`, Mean Context = `1684.3` tokens)

| Method | Post-Mutation Acc (%) | Oracle Match (%) | Stale Retention (%) | Downstream KV Saved (%) | Prefill Speedup vs. Concord | Mean `||dH||_F` | Mean KL Div |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Stale** | 0.00 | 0.00 | 100.00 | 100.00 | 1389.58x | 89.656 | 4.9271 |
| **Leyline** | 0.00 | 0.00 | 100.00 | 100.00 | 23.82x | 79.638 | 4.3136 |
| **PatchKV** | 0.00 | 0.00 | 100.00 | 93.01 | 9.18x | 79.791 | 4.3116 |
| **MESI-KV** | 100.00 | 100.00 | 0.00 | 71.59 | 3.15x | 19.769 | 0.0000 |
| **Concord** | 100.00 | 100.00 | 0.00 | -0.01 | 1.00x | 0.000 | 0.0000 |

## 2. Ablation A: Order-Statistic Calibration vs. Raw Max (`L x H` Scale Invariance)

| Model (`L x H` Heads) | Variant | Acc (%) | Downstream KV Saved (%) | Prefill Speedup | Mean `||dH||_F` |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `Qwen/Qwen2.5-3B-Instruct` | Order-Stat Calibrated (tau=0.12) | 79.17 | 89.14 | 6.86x | 10.476 |
| `Qwen/Qwen2.5-3B-Instruct` | Raw Max_{l,h} (tau=0.12) | 79.17 | 67.60 | 2.84x | 9.367 |
| `Qwen/Qwen2.5-3B-Instruct` | Raw Max_{l,h} (tau=0.15) | 79.17 | 78.10 | 3.98x | 8.390 |
| `Qwen/Qwen2.5-7B-Instruct` | Order-Stat Calibrated (tau=0.12) | 79.17 | 84.45 | 5.23x | 72.202 |
| `Qwen/Qwen2.5-7B-Instruct` | Raw Max_{l,h} (tau=0.12) | 87.50 | 32.44 | 1.45x | 32.419 |
| `Qwen/Qwen2.5-7B-Instruct` | Raw Max_{l,h} (tau=0.15) | 87.50 | 43.29 | 1.70x | 45.860 |
| `Qwen/Qwen2.5-Coder-14B-Instruct` | Order-Stat Calibrated (tau=0.12) | 100.00 | 71.59 | 3.15x | 19.769 |
| `Qwen/Qwen2.5-Coder-14B-Instruct` | Raw Max_{l,h} (tau=0.12) | 100.00 | 1.68 | 1.02x | 2.148 |
| `Qwen/Qwen2.5-Coder-14B-Instruct` | Raw Max_{l,h} (tau=0.15) | 100.00 | 7.32 | 1.07x | 3.391 |

## 3. Ablation B: 1-Hop Direct Influence vs. Multi-Hop Transitive Taint DAG (on 2-Hop Chains)

| Model | Subset | 1-Hop Only Acc (%) | MESI-KV Transitive Acc (%) | Concord Oracle Acc (%) | MESI-KV KV Saved (%) |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `Qwen/Qwen2.5-3B-Instruct` | All 2-Hop Scenarios (`N=12`) | 41.67 | 66.67 | 66.67 | 86.98 |
| `Qwen/Qwen2.5-3B-Instruct` | 2-Hop Explicit CoT (`N=6`) | 0.00 | 50.00 | 50.00 | 87.59 |
| `Qwen/Qwen2.5-3B-Instruct` | 2-Hop Latent Bridge (`N=6`) | 83.33 | 83.33 | 83.33 | 86.36 |
| `Qwen/Qwen2.5-7B-Instruct` | All 2-Hop Scenarios (`N=12`) | 41.67 | 66.67 | 83.33 | 82.29 |
| `Qwen/Qwen2.5-7B-Instruct` | 2-Hop Explicit CoT (`N=6`) | 16.67 | 66.67 | 100.00 | 89.28 |
| `Qwen/Qwen2.5-7B-Instruct` | 2-Hop Latent Bridge (`N=6`) | 66.67 | 66.67 | 66.67 | 75.31 |
| `Qwen/Qwen2.5-Coder-14B-Instruct` | All 2-Hop Scenarios (`N=6`) | 50.00 | 100.00 | 100.00 | 76.43 |
| `Qwen/Qwen2.5-Coder-14B-Instruct` | 2-Hop Explicit CoT (`N=3`) | 0.00 | 100.00 | 100.00 | 83.59 |
| `Qwen/Qwen2.5-Coder-14B-Instruct` | 2-Hop Latent Bridge (`N=3`) | 100.00 | 100.00 | 100.00 | 69.28 |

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
| `Qwen/Qwen2.5-Coder-14B-Instruct` | Domain `python_ast` (`N=4`) | 0.00 | 100.00 | 100.00 | 85.60 |
| `Qwen/Qwen2.5-Coder-14B-Instruct` | Domain `config_env` (`N=4`) | 0.00 | 100.00 | 100.00 | 83.61 |
| `Qwen/Qwen2.5-Coder-14B-Instruct` | Domain `sqlite_db` (`N=4`) | 0.00 | 100.00 | 100.00 | 45.55 |
| `Qwen/Qwen2.5-Coder-14B-Instruct` | Same-Length (`Delta = 0`) (`N=6`) | 0.00 | 100.00 | 100.00 | 71.32 |
| `Qwen/Qwen2.5-Coder-14B-Instruct` | Variable-Length (`Delta != 0` RoPE) (`N=6`) | 0.00 | 100.00 | 100.00 | 71.85 |

## 5. `tau_kv` Pareto Frontier (Order-Statistic Calibrated vs. Raw Max)

### Qwen2.5-3B-Instruct (24 Scenarios)

| `tau_kv` | Order-Stat Acc (%) | Order-Stat KV Saved (%) | Order-Stat Speedup | Raw-Max Acc (%) | Raw-Max KV Saved (%) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0.01 | 79.17 | 12.81 | 1.14x | 79.17 | 0.05 |
| 0.03 | 79.17 | 47.50 | 1.83x | 79.17 | 2.27 |
| 0.05 | 79.17 | 69.21 | 2.97x | 79.17 | 14.44 |
| 0.08 | 79.17 | 84.59 | 5.27x | 79.17 | 41.99 |
| 0.10 | 79.17 | 87.74 | 6.28x | 79.17 | 57.74 |
| 0.12 | 79.17 | 89.14 | 6.86x | 79.17 | 67.60 |
| 0.15 | 75.00 | 91.03 | 7.85x | 79.17 | 78.10 |
| 0.20 | 58.33 | 92.81 | 9.05x | 70.83 | 88.32 |
| 0.35 | 12.50 | 99.27 | 20.51x | 50.00 | 93.96 |

### Qwen2.5-7B-Instruct (24 Scenarios)

| `tau_kv` | Order-Stat Acc (%) | Order-Stat KV Saved (%) | Order-Stat Speedup | Raw-Max Acc (%) | Raw-Max KV Saved (%) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0.01 | 87.50 | 4.67 | 1.04x | 87.50 | 0.10 |
| 0.03 | 87.50 | 26.14 | 1.33x | 87.50 | 0.10 |
| 0.05 | 87.50 | 43.32 | 1.70x | 87.50 | 1.12 |
| 0.08 | 87.50 | 68.87 | 2.92x | 87.50 | 12.40 |
| 0.10 | 83.33 | 75.97 | 3.66x | 87.50 | 22.89 |
| 0.12 | 79.17 | 84.45 | 5.23x | 87.50 | 32.44 |
| 0.15 | 66.67 | 87.35 | 6.13x | 87.50 | 43.29 |
| 0.20 | 58.33 | 91.87 | 8.37x | 87.50 | 60.39 |
| 0.35 | 25.00 | 98.20 | 16.88x | 58.33 | 86.18 |

### Qwen2.5-Coder-14B-Instruct (12-Scenario Balanced Subset)

| `tau_kv` | Order-Stat Acc (%) | Order-Stat KV Saved (%) | Order-Stat Speedup | Raw-Max Acc (%) | Raw-Max KV Saved (%) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0.01 | 100.00 | 0.71 | 1.01x | 100.00 | -0.01 |
| 0.03 | 100.00 | 23.79 | 1.29x | 100.00 | -0.01 |
| 0.05 | 100.00 | 35.37 | 1.51x | 100.00 | -0.01 |
| 0.08 | 100.00 | 52.26 | 1.99x | 100.00 | -0.01 |
| 0.10 | 100.00 | 65.59 | 2.67x | 100.00 | -0.01 |
| 0.12 | 100.00 | 71.59 | 3.15x | 100.00 | 1.68 |
| 0.15 | 100.00 | 80.06 | 4.26x | 100.00 | 7.32 |
| 0.20 | 75.00 | 89.91 | 7.20x | 100.00 | 16.27 |
| 0.35 | 25.00 | 98.40 | 17.30x | 100.00 | 40.94 |

