# CoherenceBench-Agent v1.0

`CoherenceBench-Agent` v1.0 is a full-factorial 24-scenario multi-turn LLM agent benchmark designed to evaluate **workspace-to-KV cache coherence** when external files, configurations, or operational database rows mutate mid-trajectory.

## Benchmark Structure (`3 x 2 x 2 x 2 = 24` Scenarios, 15–16 Turns Each)

- **3 Operational Domains (`8` scenarios each):**
  1. `python_ast` — Python codebase modules tracked at AST-symbol granularity via `PythonASTGranuleTracker`.
  2. `config_env` — Microservice `.env`, TOML, and JSON manifests tracked per key via `StructuredConfigGranuleTracker`.
  3. `sqlite_db` — Live SQLite operational tables with `_mesikv_row_versions` row-level audit triggers via `SQLiteRowGranuleTracker`.
- **2 Reasoning Dependency Regimes × 2 Hop Depths:**
  1. `latent_bridge` (`6` 1-hop + `6` 2-hop chains) — Passive dictionary/module joins whose cached Value ($V$) vectors bake hidden resolutions without emitting intermediate numbers in text.
  2. `explicit_cot` (`6` 1-hop + `6` 2-hop chains) — Live-decoded assistant scratchpad notes where Turn 6 derives intermediate $X$ from Turn 2 and Turn 11 derives $Y$ from Turn 6's $X$ without re-reading Turn 2.
- **2 Token-Shift Regimes:**
  1. `same_len` (`Delta = 0`, 12 scenarios)
  2. `var_len` (`Delta != 0`, 12 scenarios with signed positive and negative token shifts requiring closed-form RoPE rotation $R_{\Delta}$).

## Sequential Reproduction (48 GB Unified Memory Discipline)

```bash
# 1. Qwen2.5-3B-Instruct (24 scenarios)
/Users/mksyed/Documents/research/marginkv/pilot/.venv/bin/python coherencebench/run_coherencebench.py \
  --model Qwen/Qwen2.5-3B-Instruct

# 2. Qwen2.5-7B-Instruct (24 scenarios)
/Users/mksyed/Documents/research/marginkv/pilot/.venv/bin/python coherencebench/run_coherencebench.py \
  --model Qwen/Qwen2.5-7B-Instruct

# 3. Qwen2.5-Coder-14B-Instruct (12-scenario balanced factorial half-replicate)
/Users/mksyed/Documents/research/marginkv/pilot/.venv/bin/python coherencebench/run_coherencebench.py \
  --model Qwen/Qwen2.5-Coder-14B-Instruct --subset-14b

# 4. Generate Markdown summary tables
/Users/mksyed/Documents/research/marginkv/pilot/.venv/bin/python coherencebench/summarize_results.py
```
