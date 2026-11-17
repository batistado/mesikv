#!/usr/bin/env python3
"""Multi-Agent Disaggregated Coherence & Fine-Grained AST/SQLite Systems Benchmark.

Evaluates concurrent multi-agent collaboration (`P in {1, 2, 4, 8}`, 500 ops per concurrency
level) over real on-disk Python AST modules + live WAL-mode SQLite operational tables with
`AFTER UPDATE/INSERT/DELETE` triggers + Shared `SemanticToolCache` + Shared `DisaggregatedKVPool`.

Compares three serving coherence protocols head-to-head:
  1. `No-Coherence`      : Standard vLLM APC + ToolCaching + LMCache (no workspace invalidation)
  2. `Coarse-File-Table` : Concord-style whole-file / whole-table invalidation
  3. `MESI-KV`           : Fine-grained AST-symbol & SQLite-row leases + Taint-Gated Commit (Theorem 2)
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import random
import sys
import tempfile
import threading
import time
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from mesikv import (  # noqa: E402
    CoherenceState,
    MESIKVBlockHeader,
    MESIKVDirectory,
    PythonASTGranuleTracker,
    SQLiteRowGranuleTracker,
    diff_granule_maps,
)

PY_MODULES = ["gateway_cfg.py", "retry_policy.py", "auth_limits.py", "shard_router.py"]
TARGET_SYMBOLS = ["RETRY_CAP", "TIMEOUT_MS", "BURST_QUOTA"]
COLLATERAL_HELPERS = ["format_banner", "build_cli_help", "render_debug_tag"]

SQL_TABLES = ["tenant_quotas", "feature_rollouts"]
TARGET_ROWS = ["prod_billing", "prod_search", "prod_checkout", "prod_auth"]
COLLATERAL_ROWS = ["sandbox_alpha", "sandbox_beta", "canary_docs", "staging_ui"]


def render_py_module(sym_vals: dict[str, int], helper_vers: dict[str, int]) -> str:
    lines = ['"""Auto-managed operational service module."""\n']
    for sym in TARGET_SYMBOLS:
        lines.append(f"{sym}: int = {sym_vals[sym]}")
    lines.append("")
    for h_name in COLLATERAL_HELPERS:
        v = helper_vers[h_name]
        lines.append(f"def {h_name}(label: str = 'svc') -> str:")
        lines.append(f"    return f'[{{label}}] helper_rev_{v}'")
        lines.append("")
    return "\n".join(lines) + "\n"


def percentile(sorted_vals: list[float], p: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = min(len(sorted_vals) - 1, max(0, int(round((p / 100.0) * (len(sorted_vals) - 1)))))
    return float(sorted_vals[idx])


def build_op_schedule(num_ops: int, seed: int) -> list[dict[str, Any]]:
    """Generate a deterministic, realistic 500-op collaborative workload schedule."""
    rng = random.Random(seed)
    ops: list[dict[str, Any]] = []
    query_templates = [
        "inspect {sym} in {container}",
        "fetch {container} {sym}",
        "please read {sym} value from {container}",
        "get current {sym} from {container}",
    ]
    for op_id in range(num_ops):
        r = rng.random()
        use_py = rng.random() < 0.55
        if r < 0.45:
            # 45%: Semantic tool cache & disaggregated KV read on operational target symbol/row
            if use_py:
                mod = rng.choice(PY_MODULES)
                sym = rng.choice(TARGET_SYMBOLS)
                q_str = rng.choice(query_templates).format(sym=sym, container=mod)
                ops.append({"op_id": op_id, "kind": "read", "domain": "py", "container": mod, "symbol": sym, "query": q_str})
            else:
                tbl = rng.choice(SQL_TABLES)
                pk = rng.choice(TARGET_ROWS)
                q_str = rng.choice(query_templates).format(sym=pk, container=tbl)
                ops.append({"op_id": op_id, "kind": "read", "domain": "sql", "container": tbl, "symbol": pk, "query": q_str})
        elif r < 0.65:
            # 20%: Operational target granule mutation
            new_val = rng.randint(10, 999)
            if use_py:
                ops.append({
                    "op_id": op_id,
                    "kind": "target_write",
                    "domain": "py",
                    "container": rng.choice(PY_MODULES),
                    "symbol": rng.choice(TARGET_SYMBOLS),
                    "new_val": new_val,
                })
            else:
                ops.append({
                    "op_id": op_id,
                    "kind": "target_write",
                    "domain": "sql",
                    "container": rng.choice(SQL_TABLES),
                    "symbol": rng.choice(TARGET_ROWS),
                    "new_val": new_val,
                })
        elif r < 0.85:
            # 20%: Collateral mutation to an UNRELATED helper function or sandbox row in the SAME file/table!
            new_val = rng.randint(1000, 9999)
            if use_py:
                ops.append({
                    "op_id": op_id,
                    "kind": "collateral_write",
                    "domain": "py",
                    "container": rng.choice(PY_MODULES),
                    "symbol": rng.choice(COLLATERAL_HELPERS),
                    "new_val": new_val,
                })
            else:
                ops.append({
                    "op_id": op_id,
                    "kind": "collateral_write",
                    "domain": "sql",
                    "container": rng.choice(SQL_TABLES),
                    "symbol": rng.choice(COLLATERAL_ROWS),
                    "new_val": new_val,
                })
        else:
            # 15%: Multi-turn reasoning + external side-effecting commit with interleaved collaborator edit
            interleaved_target_edit = rng.random() < 0.60  # 60% concurrent target edit, 40% collateral edit
            high_taint = rng.random() < 0.75  # 75% high-taint action block (0.36), 25% clean block (0.02)
            new_val = rng.randint(10, 999)
            if use_py:
                mod = rng.choice(PY_MODULES)
                sym = rng.choice(TARGET_SYMBOLS)
                col_sym = rng.choice(COLLATERAL_HELPERS)
                ops.append({
                    "op_id": op_id,
                    "kind": "commit_race",
                    "domain": "py",
                    "container": mod,
                    "symbol": sym,
                    "collateral_symbol": col_sym,
                    "interleaved_target_edit": interleaved_target_edit,
                    "taint_score": 0.36 if high_taint else 0.02,
                    "new_val": new_val,
                })
            else:
                tbl = rng.choice(SQL_TABLES)
                pk = rng.choice(TARGET_ROWS)
                col_pk = rng.choice(COLLATERAL_ROWS)
                ops.append({
                    "op_id": op_id,
                    "kind": "commit_race",
                    "domain": "sql",
                    "container": tbl,
                    "symbol": pk,
                    "collateral_symbol": col_pk,
                    "interleaved_target_edit": interleaved_target_edit,
                    "taint_score": 0.36 if high_taint else 0.02,
                    "new_val": new_val,
                })
    return ops


def run_trial(
    mode: str,
    num_agents: int,
    num_ops: int = 500,
    seed: int = 2026,
    tau_act: float = 0.12,
) -> dict[str, Any]:
    """Execute a real multi-threaded trial on temp-dir AST files + WAL SQLite database."""
    assert mode in {"No-Coherence", "Coarse-File-Table", "MESI-KV"}
    ops = build_op_schedule(num_ops=num_ops, seed=seed + num_agents * 17)

    with tempfile.TemporaryDirectory() as tmpdir:
        ws_dir = Path(tmpdir)
        ast_tracker = PythonASTGranuleTracker()
        sql_tracker = SQLiteRowGranuleTracker(ws_dir / "cluster_state.sqlite")
        directory = MESIKVDirectory()

        ws_lock = threading.RLock()
        py_state: dict[str, dict[str, dict[str, int]]] = {}
        py_granule_cache: dict[str, dict[str, Any]] = {}
        ground_truth_vals: dict[str, int] = {}

        # Initialize 4 Python modules on disk
        for m_idx, mod in enumerate(PY_MODULES):
            s_vals = {sym: (m_idx + 1) * 10 + i for i, sym in enumerate(TARGET_SYMBOLS)}
            h_vers = {h: 1 for h in COLLATERAL_HELPERS}
            py_state[mod] = {"sym": s_vals, "hlp": h_vers}
            mod_path = ws_dir / mod
            mod_path.write_text(render_py_module(s_vals, h_vers), encoding="utf-8")
            g_map = ast_tracker.scan_file(mod_path, logical_name=mod)
            py_granule_cache[mod] = g_map
            for gid, gd in g_map.items():
                directory.register_resource(gid, mod, gd.symbol_name, gd.canonical_text, gd.content_sha256)
            for sym, val in s_vals.items():
                gid = PythonASTGranuleTracker.make_granule_id(mod, sym)
                ground_truth_vals[gid] = val

        # Initialize 2 SQLite operational tables with AFTER INSERT/UPDATE/DELETE triggers
        for t_idx, tbl in enumerate(SQL_TABLES):
            sql_tracker.execute_write(f"CREATE TABLE {tbl} (row_key TEXT PRIMARY KEY, limit_val INTEGER, env_tag TEXT);")
            sql_tracker.register_table_triggers(tbl, "row_key", ["row_key", "limit_val", "env_tag"])
            for r_idx, pk in enumerate(TARGET_ROWS + COLLATERAL_ROWS):
                init_v = (t_idx + 1) * 100 + r_idx
                tag = "prod" if pk in TARGET_ROWS else "NonProd"
                sql_tracker.execute_write(f"INSERT INTO {tbl} VALUES (?, ?, ?);", (pk, init_v, tag))
                gd = sql_tracker.get_row_granule(tbl, pk)
                assert gd is not None
                directory.register_resource(gd.granule_id, tbl, pk, gd.canonical_text, gd.content_sha256)
                ground_truth_vals[gd.granule_id] = init_v

        def ensure_seeded_caches_for_targets() -> None:
            """Ensure all operational target symbols/rows have active SHARED KV blocks & ToolCache entries."""
            for mod in PY_MODULES:
                for sym in TARGET_SYMBOLS:
                    gid = PythonASTGranuleTracker.make_granule_id(mod, sym)
                    val_str = f"{sym}={ground_truth_vals[gid]}"
                    directory.cache_tool_read(
                        tool_key=f"tool::{gid}",
                        response_text=val_str,
                        read_set={gid},
                        query_text=f"inspect {sym} in {mod}",
                    )
                    _, snap = directory.acquire_read_lease("seed", {gid})
                    bmap = directory.compute_bitmap({gid})
                    directory.kv_pool.put_block(
                        pool_key=f"kv_src::{gid}",
                        container_id=mod,
                        read_set={gid},
                        granule_bitmap=bmap,
                        version_snapshot=snap,
                        lease_epoch=directory.lease_epoch,
                        taint_by_granule={gid: 0.38},
                    )
            for tbl in SQL_TABLES:
                for pk in TARGET_ROWS:
                    gid = SQLiteRowGranuleTracker.make_granule_id(tbl, pk)
                    val_str = f"{pk}={ground_truth_vals[gid]}"
                    directory.cache_tool_read(
                        tool_key=f"tool::{gid}",
                        response_text=val_str,
                        read_set={gid},
                        query_text=f"inspect {pk} in {tbl}",
                    )
                    _, snap = directory.acquire_read_lease("seed", {gid})
                    bmap = directory.compute_bitmap({gid})
                    directory.kv_pool.put_block(
                        pool_key=f"kv_src::{gid}",
                        container_id=tbl,
                        read_set={gid},
                        granule_bitmap=bmap,
                        version_snapshot=snap,
                        lease_epoch=directory.lease_epoch,
                        taint_by_granule={gid: 0.38},
                    )

        ensure_seeded_caches_for_targets()

        # Thread-safe metric counters
        metrics_lock = threading.Lock()
        counters = {
            "tool_reads_total": 0,
            "tool_cache_hits": 0,
            "stale_tool_cache_hits": 0,
            "kv_lookups_total": 0,
            "stale_kv_hits": 0,
            "collateral_sibling_blocks_exposed": 0,
            "collateral_sibling_blocks_evicted": 0,
            "tainted_commit_attempts": 0,
            "silent_tainted_commits": 0,
            "clean_commit_attempts": 0,
            "false_blocked_clean_commits": 0,
        }
        ast_scan_us: list[float] = []
        sql_trigger_us: list[float] = []

        def apply_mutation(agent_id: str, domain: str, container: str, symbol: str, new_val: int, is_collateral: bool) -> str:
            with ws_lock:
                # Count currently SHARED sibling target KV blocks in the SAME container (none of which read `symbol` if collateral!)
                sibling_target_keys: list[str] = []
                if is_collateral:
                    targets = TARGET_SYMBOLS if domain == "py" else TARGET_ROWS
                    for t_sym in targets:
                        sib_gid = (
                            PythonASTGranuleTracker.make_granule_id(container, t_sym)
                            if domain == "py"
                            else SQLiteRowGranuleTracker.make_granule_id(container, t_sym)
                        )
                        _, hdr = directory.kv_pool.get_block(f"kv_src::{sib_gid}", ignore_coherence=True)
                        if hdr is not None and hdr.state == CoherenceState.SHARED:
                            sibling_target_keys.append(f"kv_src::{sib_gid}")

                if domain == "py":
                    if is_collateral:
                        py_state[container]["hlp"][symbol] = new_val
                        gid = PythonASTGranuleTracker.make_granule_id(container, symbol)
                    else:
                        py_state[container]["sym"][symbol] = new_val
                        gid = PythonASTGranuleTracker.make_granule_id(container, symbol)
                        ground_truth_vals[gid] = new_val
                    mod_path = ws_dir / container
                    mod_path.write_text(
                        render_py_module(py_state[container]["sym"], py_state[container]["hlp"]),
                        encoding="utf-8",
                    )

                    if mode == "MESI-KV":
                        t_s = time.perf_counter_ns()
                        new_map = ast_tracker.scan_file(mod_path, logical_name=container)
                        changed_ids = diff_granule_maps(py_granule_cache[container], new_map)
                        py_granule_cache[container] = new_map
                        ast_scan_us.append((time.perf_counter_ns() - t_s) / 1000.0)
                        for ch_gid in changed_ids:
                            gd = new_map[ch_gid]
                            directory.commit_granule_mutation(
                                agent_id, ch_gid, gd.canonical_text, gd.content_sha256, tau_kv=0.12
                            )
                    elif mode == "Coarse-File-Table":
                        directory.lease_epoch += 1
                        directory.semantic_tool_cache.invalidate_by_container_prefix(container)
                        directory.kv_pool.flush_container(container, directory.lease_epoch)
                        # Coarse watcher refreshes whole-file snapshot hashes without symbol isolation
                        new_map = ast_tracker.scan_file(mod_path, logical_name=container)
                        py_granule_cache[container] = new_map
                        for ch_gid, gd in new_map.items():
                            directory.resources[ch_gid].version_hash = gd.content_sha256
                            directory.resources[ch_gid].payload_text = gd.canonical_text
                else:
                    gid = SQLiteRowGranuleTracker.make_granule_id(container, symbol)
                    t_s = time.perf_counter_ns()
                    sql_tracker.execute_write(f"UPDATE {container} SET limit_val = ? WHERE row_key = ?;", (new_val, symbol))
                    gd = sql_tracker.get_row_granule(container, symbol)
                    sql_trigger_us.append((time.perf_counter_ns() - t_s) / 1000.0)
                    assert gd is not None
                    if not is_collateral:
                        ground_truth_vals[gid] = new_val

                    if mode == "MESI-KV":
                        directory.commit_granule_mutation(
                            agent_id, gid, gd.canonical_text, gd.content_sha256, tau_kv=0.12
                        )
                    elif mode == "Coarse-File-Table":
                        directory.lease_epoch += 1
                        directory.semantic_tool_cache.invalidate_by_container_prefix(container)
                        directory.kv_pool.flush_container(container, directory.lease_epoch)
                        directory.resources[gid].version_hash = gd.content_sha256
                        directory.resources[gid].payload_text = gd.canonical_text

                if is_collateral and sibling_target_keys:
                    evicted_siblings = 0
                    for pk in sibling_target_keys:
                        _, hdr_after = directory.kv_pool.get_block(pk, ignore_coherence=True)
                        if hdr_after is None or hdr_after.state != CoherenceState.SHARED:
                            evicted_siblings += 1
                    with metrics_lock:
                        counters["collateral_sibling_blocks_exposed"] += len(sibling_target_keys)
                        counters["collateral_sibling_blocks_evicted"] += evicted_siblings

                return gid

        def execute_op(op: dict[str, Any]) -> None:
            aid = f"agent_{threading.get_ident() % 997}"
            kind = op["kind"]
            domain = op["domain"]
            container = op["container"]
            symbol = op["symbol"]
            gid = (
                PythonASTGranuleTracker.make_granule_id(container, symbol)
                if domain == "py"
                else SQLiteRowGranuleTracker.make_granule_id(container, symbol)
            )

            if kind == "read":
                with ws_lock:
                    expected_str = f"{symbol}={ground_truth_vals[gid]}"
                    ignore_coh = mode == "No-Coherence"
                    hit = directory.semantic_tool_cache.lookup(
                        tool_key=f"paraphrased::{op['op_id']}",
                        query_text=op["query"],
                        ignore_coherence=ignore_coh,
                    )
                    kv_entry, _ = directory.kv_pool.get_block(f"kv_src::{gid}", ignore_coherence=ignore_coh)

                    stale_tool = hit is not None and hit.response_text != expected_str
                    stale_kv = False
                    if kv_entry is not None:
                        snap_hash = kv_entry.version_snapshot.get(gid)
                        # Compute true live granule hash
                        if domain == "py":
                            true_hash = ast_tracker.scan_file(ws_dir / container, logical_name=container)[gid].content_sha256
                        else:
                            gd_live = sql_tracker.get_row_granule(container, symbol)
                            true_hash = gd_live.content_sha256 if gd_live else ""
                        if snap_hash != true_hash:
                            stale_kv = True

                    # On coherent cache miss, refresh from live workspace and repopulate caches!
                    if hit is None:
                        directory.cache_tool_read(
                            tool_key=f"tool::{gid}",
                            response_text=expected_str,
                            read_set={gid},
                            query_text=f"inspect {symbol} in {container}",
                        )
                    if kv_entry is None:
                        _, snap = directory.acquire_read_lease(aid, {gid})
                        bmap = directory.compute_bitmap({gid})
                        directory.kv_pool.put_block(
                            pool_key=f"kv_src::{gid}",
                            container_id=container,
                            read_set={gid},
                            granule_bitmap=bmap,
                            version_snapshot=snap,
                            lease_epoch=directory.lease_epoch,
                            taint_by_granule={gid: 0.38},
                        )

                with metrics_lock:
                    counters["tool_reads_total"] += 1
                    if hit is not None:
                        counters["tool_cache_hits"] += 1
                    if stale_tool:
                        counters["stale_tool_cache_hits"] += 1
                    counters["kv_lookups_total"] += 1
                    if stale_kv:
                        counters["stale_kv_hits"] += 1

            elif kind == "target_write":
                apply_mutation(aid, domain, container, symbol, op["new_val"], is_collateral=False)

            elif kind == "collateral_write":
                apply_mutation(aid, domain, container, symbol, op["new_val"], is_collateral=True)
                # Under Coarse-File-Table, re-warm evicted blocks on next demand; under MESI-KV they were never evicted!

            elif kind == "commit_race":
                # 1. Agent acquires initial read lease snapshot
                with ws_lock:
                    if domain == "py":
                        col_gid = PythonASTGranuleTracker.make_granule_id(container, op["collateral_symbol"])
                    else:
                        col_gid = SQLiteRowGranuleTracker.make_granule_id(container, op["collateral_symbol"])
                    _, snap = directory.acquire_read_lease(aid, {gid, col_gid})
                    container_epoch_before = directory.lease_epoch

                # 2. Interleaved collaborator write occurs before agent commits
                if op["interleaved_target_edit"]:
                    apply_mutation("collab_writer", domain, container, symbol, op["new_val"], is_collateral=False)
                else:
                    apply_mutation(
                        "collab_writer", domain, container, op["collateral_symbol"], op["new_val"], is_collateral=True
                    )

                taint_val = float(op["taint_score"])
                truly_tainted_stale = bool(op["interleaved_target_edit"] and taint_val > 0.12)

                # 3. Evaluate commit gating under each protocol
                if mode == "No-Coherence":
                    commit_allowed = True
                elif mode == "Coarse-File-Table":
                    # Coarse container-mtime guard rejects ANY edit to the container (including harmless collateral edits!)
                    with ws_lock:
                        commit_allowed = directory.lease_epoch == container_epoch_before
                else:
                    taint_map = {
                        gid: {9: taint_val},
                        col_gid: {9: 0.01},
                    }
                    verdict = directory.compare_and_validate_commit(
                        agent_id=aid,
                        version_snapshot=snap,
                        block_ids=[9],
                        taint_by_granule=taint_map,
                        tau_act=tau_act,
                    )
                    commit_allowed = verdict.allowed

                with metrics_lock:
                    if truly_tainted_stale:
                        counters["tainted_commit_attempts"] += 1
                        if commit_allowed:
                            counters["silent_tainted_commits"] += 1
                    else:
                        counters["clean_commit_attempts"] += 1
                        if not commit_allowed:
                            counters["false_blocked_clean_commits"] += 1

        t_wall_start = time.perf_counter()
        if num_agents == 1:
            for op in ops:
                execute_op(op)
        else:
            with ThreadPoolExecutor(max_workers=num_agents) as pool:
                list(pool.map(execute_op, ops))
        wall_ms = (time.perf_counter() - t_wall_start) * 1000.0

        rl_sorted = sorted(directory.telemetry_latencies_us["read_lease"])
        wi_sorted = sorted(directory.telemetry_latencies_us["write_invalidate"])
        cv_sorted = sorted(directory.telemetry_latencies_us["commit_validate"])
        ast_sorted = sorted(ast_scan_us)
        sql_sorted = sorted(sql_trigger_us)

        sql_tracker.close()

        return {
            "mode": mode,
            "concurrency_agents": num_agents,
            "num_operations": num_ops,
            "wall_time_ms": round(wall_ms, 2),
            "throughput_ops_per_sec": round(1000.0 * num_ops / max(0.01, wall_ms), 1),
            "stale_semantic_tool_cache_hit_rate_pct": round(
                100.0 * counters["stale_tool_cache_hits"] / max(1, counters["tool_reads_total"]), 2
            ),
            "stale_kv_pool_hit_rate_pct": round(
                100.0 * counters["stale_kv_hits"] / max(1, counters["kv_lookups_total"]), 2
            ),
            "silent_tainted_action_commit_rate_pct": round(
                100.0 * counters["silent_tainted_commits"] / max(1, counters["tainted_commit_attempts"]), 2
            ),
            "false_positive_collateral_kv_eviction_rate_pct": round(
                100.0
                * counters["collateral_sibling_blocks_evicted"]
                / max(1, counters["collateral_sibling_blocks_exposed"]),
                2,
            ),
            "false_blocked_clean_commit_rate_pct": round(
                100.0 * counters["false_blocked_clean_commits"] / max(1, counters["clean_commit_attempts"]), 2
            ),
            "raw_counters": counters,
            "directory_latency_us": {
                "read_lease_p50_us": round(percentile(rl_sorted, 50), 2),
                "read_lease_p99_us": round(percentile(rl_sorted, 99), 2),
                "write_invalidate_p50_us": round(percentile(wi_sorted, 50), 2),
                "write_invalidate_p99_us": round(percentile(wi_sorted, 99), 2),
                "commit_validate_p50_us": round(percentile(cv_sorted, 50), 2),
                "commit_validate_p99_us": round(percentile(cv_sorted, 99), 2),
                "python_ast_scan_p50_us": round(percentile(ast_sorted, 50), 2),
                "sqlite_trigger_update_p50_us": round(percentile(sql_sorted, 50), 2),
            },
        }


def main() -> None:
    parser = argparse.ArgumentParser(description="MESI-KV Multi-Agent Disaggregated Coherence Benchmark")
    parser.add_argument("--agents", nargs="+", type=int, default=[1, 2, 4, 8])
    parser.add_argument("--ops-per-level", type=int, default=500)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parent / "results" / "multi_agent_mesi_bench.json",
    )
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)

    modes = ["No-Coherence", "Coarse-File-Table", "MESI-KV"]
    results_by_p: dict[str, dict[str, Any]] = {}

    print("=" * 94)
    print("MESI-KV Multi-Agent Disaggregated Coherence & AST/SQLite Granule Benchmark")
    print("=" * 94)

    for p in args.agents:
        p_key = f"P={p}"
        results_by_p[p_key] = {}
        print(f"\n--- Concurrency {p_key} ({args.ops_per_level} collaborative ops) ---")
        for m in modes:
            res = run_trial(mode=m, num_agents=p, num_ops=args.ops_per_level)
            results_by_p[p_key][m] = res
            lat = res["directory_latency_us"]
            print(
                f"  {m:18s} | StaleTool={res['stale_semantic_tool_cache_hit_rate_pct']:6.2f}% | "
                f"SilentTaintCommit={res['silent_tainted_action_commit_rate_pct']:6.2f}% | "
                f"CollateralEvict={res['false_positive_collateral_kv_eviction_rate_pct']:6.2f}% | "
                f"FalseBlockCommit={res['false_blocked_clean_commit_rate_pct']:6.2f}% | "
                f"Lease p50/p99={lat['read_lease_p50_us']:.1f}/{lat['read_lease_p99_us']:.1f}us"
            )

    # Aggregate across all P levels
    aggregate_by_mode: dict[str, Any] = {}
    for m in modes:
        items = [results_by_p[f"P={p}"][m] for p in args.agents]
        n = len(items)
        aggregate_by_mode[m] = {
            "mean_stale_semantic_tool_cache_hit_rate_pct": round(
                sum(x["stale_semantic_tool_cache_hit_rate_pct"] for x in items) / n, 2
            ),
            "mean_stale_kv_pool_hit_rate_pct": round(
                sum(x["stale_kv_pool_hit_rate_pct"] for x in items) / n, 2
            ),
            "mean_silent_tainted_action_commit_rate_pct": round(
                sum(x["silent_tainted_action_commit_rate_pct"] for x in items) / n, 2
            ),
            "mean_false_positive_collateral_kv_eviction_rate_pct": round(
                sum(x["false_positive_collateral_kv_eviction_rate_pct"] for x in items) / n, 2
            ),
            "mean_false_blocked_clean_commit_rate_pct": round(
                sum(x["false_blocked_clean_commit_rate_pct"] for x in items) / n, 2
            ),
            "mean_read_lease_p50_us": round(
                sum(x["directory_latency_us"]["read_lease_p50_us"] for x in items) / n, 2
            ),
            "mean_read_lease_p99_us": round(
                sum(x["directory_latency_us"]["read_lease_p99_us"] for x in items) / n, 2
            ),
            "mean_write_invalidate_p50_us": round(
                sum(x["directory_latency_us"]["write_invalidate_p50_us"] for x in items) / n, 2
            ),
            "mean_write_invalidate_p99_us": round(
                sum(x["directory_latency_us"]["write_invalidate_p99_us"] for x in items) / n, 2
            ),
        }

    # Action-commit threshold (tau_act) sensitivity sweep at P=8
    tau_act_grid = [0.005, 0.015, 0.08, 0.12, 0.20, 0.40]
    tau_act_sensitivity: list[dict[str, Any]] = []
    print("\n--- Action-Commit Threshold (tau_act) Sensitivity Sweep (P=8, tau_kv=0.12) ---")
    for t_act in tau_act_grid:
        t_res = run_trial(mode="MESI-KV", num_agents=8, num_ops=args.ops_per_level, tau_act=t_act)
        row = {
            "tau_act": t_act,
            "satisfies_theorem2_tau_kv_le_tau_act": bool(0.12 <= t_act),
            "silent_tainted_action_commit_rate_pct": t_res["silent_tainted_action_commit_rate_pct"],
            "false_blocked_clean_commit_rate_pct": t_res["false_blocked_clean_commit_rate_pct"],
            "commit_validate_p99_us": t_res["directory_latency_us"]["commit_validate_p99_us"],
        }
        tau_act_sensitivity.append(row)
        print(
            f"  tau_act={t_act:5.3f} | PoisonedCommit={row['silent_tainted_action_commit_rate_pct']:6.2f}% | "
            f"FalseCleanAbort={row['false_blocked_clean_commit_rate_pct']:6.2f}% | "
            f"CAV p99={row['commit_validate_p99_us']:.2f}us"
        )

    wire_overhead = {
        "Qwen2.5-3B-Instruct (L=36, H_kv=2, D=128)": MESIKVBlockHeader.memory_overhead_report(128, 36, 2, 128, 2),
        "Qwen2.5-7B-Instruct (L=28, H_kv=4, D=128)": MESIKVBlockHeader.memory_overhead_report(128, 28, 4, 128, 2),
        "Qwen2.5-Coder-14B-Instruct (L=48, H_kv=8, D=128)": MESIKVBlockHeader.memory_overhead_report(128, 48, 8, 128, 2),
    }

    payload = {
        "benchmark": "MESI-KV Multi-Agent Disaggregated Coherence & Fine-Grained AST/SQLite Benchmark",
        "concurrency_levels": args.agents,
        "operations_per_level": args.ops_per_level,
        "wire_header_memory_overhead": wire_overhead,
        "aggregate_by_mode": aggregate_by_mode,
        "tau_act_sensitivity_p8": tau_act_sensitivity,
        "results_by_concurrency": results_by_p,
    }
    args.output.write_text(json.dumps(payload, indent=2))
    print(f"\nSaved telemetry to {args.output}")


if __name__ == "__main__":
    main()
