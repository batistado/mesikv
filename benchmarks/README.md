# MESI-KV Multi-Agent Systems & Disaggregated Coherence Benchmarks

This directory contains end-to-end systems benchmarks evaluating `MESI-KV`'s 3-tier distributed directory across concurrent agent threads (`P in {1, 2, 4, 8}`), real on-disk Python AST modules, live WAL-mode SQLite operational tables with row-version triggers, `SemanticToolCache`, and `DisaggregatedKVPool`.

## Running the Benchmark

```bash
/Users/mksyed/Documents/research/marginkv/pilot/.venv/bin/python benchmarks/bench_multi_agent_mesi.py
```

## Protocols Evaluated

1. **`No-Coherence` (`vLLM` APC + `ToolCaching` + `LMCache` baseline):** Serves cached semantic tool responses and disaggregated KV blocks without workspace mutation invalidation or commit gating.
2. **`Coarse-File-Table` (`Concord`-style whole-file / whole-table watcher):** Flushes all tool-cache entries and shared KV blocks associated with a `.py` file or SQLite table whenever any symbol or row inside that container mutates.
3. **`MESI-KV` (Fine-Grained AST-Symbol / SQLite-Row Leases + Taint-Gated Commit):** Tracks `(file_path, ast_symbol, sha256)` via `PythonASTGranuleTracker` and `(table_name, pk, version, row_sha256)` via SQLite `AFTER INSERT/UPDATE/DELETE` triggers, eliminating both stale hits (`0.0%`) and collateral false-positive evictions (`0.0%`).

## Output Artifact

Results and `p50` / `p99` directory lease latencies are written to `benchmarks/results/multi_agent_mesi_bench.json`.
