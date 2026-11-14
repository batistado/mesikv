#!/usr/bin/env python3
"""Quickstart Demo: MESI-KV Fine-Grained AST/SQLite Coherence & Surgical RoPE Reconciliation.

Runs in < 0.5s on CPU with zero GPU/network dependencies, demonstrating:
  1. Fine-grained Python AST symbol tracking (0 false positives on sibling function edits).
  2. Live SQLite AFTER UPDATE row-version triggers (`_mesikv_row_versions`).
  3. 32-byte `MESIKVBlockHeader` wire descriptor (`< 0.05%` KV memory overhead).
  4. Order-statistic calibrated attention taint & 2-hop transitive DAG propagation.
  5. Closed-form relative RoPE key rotation (`apply_rope_delta`) & Theorem 2 commit gating.
"""

from __future__ import annotations

from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from mesikv import (  # noqa: E402
    MESIKVBlockHeader,
    MESIKVDirectory,
    MESIKVHTTPMiddleware,
    PythonASTGranuleTracker,
    SQLiteRowGranuleTracker,
    apply_rope_delta,
    compute_calibrated_influence_matrix,
    compute_transitive_taint,
    diff_granule_maps,
)


def main() -> None:
    print("=== MESI-KV Surgical Coherence Quickstart ===\n")

    # 1. Fine-Grained Python AST Symbol Granules
    ast_tracker = PythonASTGranuleTracker()
    cfg_v1 = "RETRY_CAP = 3\nBACKOFF_SEC = 4\n\ndef format_banner() -> str:\n    return 'v1'\n"
    cfg_v2_collateral = "RETRY_CAP = 3\nBACKOFF_SEC = 4\n\ndef format_banner() -> str:\n    return 'v2-updated'\n"
    g1 = ast_tracker.extract_from_source("config.py", cfg_v1)
    g2 = ast_tracker.extract_from_source("config.py", cfg_v2_collateral)
    changed = diff_granule_maps(g1, g2)
    print(f"[1] Collateral edit to config.py::format_banner -> Mutated granules: {sorted(changed)}")
    print(f"    RETRY_CAP hash unchanged: {g1['py::config.py::RETRY_CAP'].content_sha256 == g2['py::config.py::RETRY_CAP'].content_sha256}")

    # 2. Live SQLite Operational Row Triggers
    sql_tracker = SQLiteRowGranuleTracker(":memory:")
    sql_tracker.execute_write("CREATE TABLE quotas (svc TEXT PRIMARY KEY, rps INTEGER);")
    sql_tracker.register_table_triggers("quotas", "svc", ["svc", "rps"])
    sql_tracker.execute_write("INSERT INTO quotas VALUES ('billing', 120), ('search', 500);")
    sql_tracker.execute_write("UPDATE quotas SET rps = 750 WHERE svc = 'search';")
    g_bill = sql_tracker.get_row_granule("quotas", "billing")
    g_srch = sql_tracker.get_row_granule("quotas", "search")
    assert g_bill is not None and g_srch is not None
    print(f"[2] SQLite row versions after updating 'search' -> billing=v{g_bill.version}, search=v{g_srch.version}")

    # 3. 32-Byte Wire Header Overhead
    rep_7b = MESIKVBlockHeader.memory_overhead_report(block_tokens=128, num_layers=28, num_kv_heads=4, head_dim=128)
    print(
        f"[3] MESIKVBlockHeader size = {rep_7b['header_wire_bytes']} B vs "
        f"{int(rep_7b['full_block_fp16_kv_bytes']) // 1024} KB 128-tok Qwen2.5-7B block "
        f"({rep_7b['overhead_vs_full_block_pct']:.5f}% overhead)"
    )

    # 4. Order-Statistic Calibrated 2-Hop Taint Propagation across a 15-Block Trajectory
    L, H, M = 28, 28, 15
    num_acc = torch.full((L, H, M, M), 0.012, dtype=torch.float32)
    den_acc = torch.ones((L, H, M), dtype=torch.float32)
    for u in range(2, M):
        num_acc[0, 0, u, u - 1] = 0.48  # Positional lag-1 recency head
    for h in range(6):
        num_acc[12, h, 6, 2] = 0.34     # Turn 6 reads RETRY_CAP from Turn 2
        num_acc[16, h, 11, 6] = 0.56    # Turn 11 derives WATCHDOG_SEC from Turn 6

    I_cal = compute_calibrated_influence_matrix(num_acc, den_acc, M, calibration="order_stat")
    taint = compute_transitive_taint(I_cal, source_blocks=[2], max_hops=None)
    recompute_blocks = [u for u in range(3, M) if taint[u] > 0.12]
    pct_saved = 100.0 * (1.0 - len(recompute_blocks) / (M - 3))
    print(f"[4] 2-Hop Trajectory Taint (tau_kv=0.12): recompute ONLY blocks {recompute_blocks} ({pct_saved:.1f}% downstream blocks saved!)")

    # 5. Directory Invalidation, Relative RoPE Rotation & Theorem 2 HTTP Commit Guard
    directory = MESIKVDirectory()
    directory.register_resource("py::config.py::RETRY_CAP", "config.py", "RETRY_CAP", "RETRY_CAP = 3")
    mw = MESIKVHTTPMiddleware(directory, default_tau_act=0.12)
    hdrs = mw.issue_read_headers("agent_coder", {"py::config.py::RETRY_CAP"})

    directory.commit_granule_mutation("agent_reviewer", "py::config.py::RETRY_CAP", "RETRY_CAP = 10")
    http_code, resp_hdrs, verdict = mw.validate_action_request(
        "agent_coder",
        hdrs,
        action_block_ids=[11],
        taint_by_granule={"py::config.py::RETRY_CAP": {11: taint[11]}},
    )
    inv_freq = 1.0 / (1000000.0 ** (torch.arange(0, 128, 2, dtype=torch.float32) / 128.0))
    dummy_k = torch.randn(1, 4, 64, 128, dtype=torch.float16)
    shifted_k = apply_rope_delta(dummy_k, inv_freq, delta_pos=+5)
    print(
        f"[5] Stale commit check -> HTTP {http_code} ({resp_hdrs['X-MESIKV-Commit-Status']}), "
        f"RoPE-shifted clean suffix shape={tuple(shifted_k.shape)}"
    )
    sql_tracker.close()


if __name__ == "__main__":
    main()
