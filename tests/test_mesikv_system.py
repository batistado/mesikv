#!/usr/bin/env python3
"""Comprehensive system unit tests for the `mesikv` package (CPU-only, < 1s)."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
import tempfile
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from mesikv import (  # noqa: E402
    CoherenceState,
    KVBlockDescriptor,
    LMCacheCoherentConnector,
    MESIKVBlockHeader,
    MESIKVDirectory,
    MESIKVHTTPMiddleware,
    MESIKVPrefixHashSalt,
    PythonASTGranuleTracker,
    SQLiteRowGranuleTracker,
    StructuredConfigGranuleTracker,
    apply_rope_delta,
    compute_calibrated_influence_matrix,
    compute_transitive_taint,
    diff_granule_maps,
    rotate_half,
)


class TestGranuleTrackers(unittest.TestCase):
    def test_python_ast_collateral_edit_zero_false_positives(self) -> None:
        tracker = PythonASTGranuleTracker()
        src_v1 = (
            '"""Service retry configuration."""\n'
            "RETRY_CAP = 3\n"
            "BACKOFF_SEC: int = 4\n\n"
            "def format_banner(env_name: str) -> str:\n"
            "    return f'[{env_name}] ready'\n"
        )
        src_v2_collateral = (
            '"""Updated docstring and banner helper only."""\n'
            "# Added ops comment\n"
            "RETRY_CAP = 3\n"
            "BACKOFF_SEC: int = 4\n\n"
            "def format_banner(env_name: str) -> str:\n"
            "    return f'>>> {env_name.upper()} READY <<<'\n"
        )
        src_v3_target_mutated = (
            "RETRY_CAP = 9\n"
            "BACKOFF_SEC: int = 4\n\n"
            "def format_banner(env_name: str) -> str:\n"
            "    return f'>>> {env_name.upper()} READY <<<'\n"
        )

        g1 = tracker.extract_from_source("config.py", src_v1)
        g2 = tracker.extract_from_source("config.py", src_v2_collateral)
        changed_12 = diff_granule_maps(g1, g2)
        self.assertEqual(changed_12, {"py::config.py::format_banner"})
        self.assertEqual(
            g1["py::config.py::RETRY_CAP"].content_sha256,
            g2["py::config.py::RETRY_CAP"].content_sha256,
        )
        self.assertEqual(g2["py::config.py::RETRY_CAP"].version, 1)
        self.assertEqual(g2["py::config.py::format_banner"].version, 2)

        g3 = tracker.extract_from_source("config.py", src_v3_target_mutated)
        changed_23 = diff_granule_maps(g2, g3)
        self.assertEqual(changed_23, {"py::config.py::RETRY_CAP"})
        self.assertEqual(g3["py::config.py::RETRY_CAP"].version, 2)

    def test_structured_config_env_json_yaml_granules(self) -> None:
        tracker = StructuredConfigGranuleTracker()
        env_v1 = "# comment\nACTIVE_SLOT = 'slot_b'\nLOG_LEVEL = 'INFO'\n"
        env_v2 = "# changed comment\nACTIVE_SLOT = \"slot_b\"\nLOG_LEVEL = 'DEBUG'\n"
        m1 = tracker.extract_from_text("runtime.env", env_v1)
        m2 = tracker.extract_from_text("runtime.env", env_v2)
        self.assertEqual(
            m1["cfg::runtime.env::ACTIVE_SLOT"].content_sha256,
            m2["cfg::runtime.env::ACTIVE_SLOT"].content_sha256,
        )
        self.assertIn("cfg::runtime.env::LOG_LEVEL", diff_granule_maps(m1, m2))
        self.assertNotIn("cfg::runtime.env::ACTIVE_SLOT", diff_granule_maps(m1, m2))

        json_v1 = '{"gateway": {"quota": 75, "banner": "v1"}}'
        json_v2 = '{"gateway": {"quota": 75, "banner": "v2"}}'
        j1 = tracker.extract_from_text("gw.json", json_v1)
        j2 = tracker.extract_from_text("gw.json", json_v2)
        self.assertEqual(diff_granule_maps(j1, j2), {"cfg::gw.json::gateway.banner"})

    def test_sqlite_row_triggers_insert_update_delete_and_collateral_isolation(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_file = Path(tmpdir) / "ops.sqlite"
            tracker = SQLiteRowGranuleTracker(db_file)
            tracker.execute_write(
                "CREATE TABLE tenant_quotas (tenant_id TEXT PRIMARY KEY, rate_rps INTEGER, tier TEXT);"
            )
            tracker.register_table_triggers("tenant_quotas", "tenant_id", ["tenant_id", "rate_rps", "tier"])

            tracker.execute_write(
                "INSERT INTO tenant_quotas VALUES ('acme', 120, 'silver'), ('globex', 50, 'bronze');"
            )
            g_acme_1 = tracker.get_row_granule("tenant_quotas", "acme")
            g_globex_1 = tracker.get_row_granule("tenant_quotas", "globex")
            self.assertIsNotNone(g_acme_1)
            self.assertIsNotNone(g_globex_1)
            assert g_acme_1 is not None and g_globex_1 is not None
            self.assertEqual(g_acme_1.version, 1)
            self.assertEqual(g_globex_1.version, 1)

            # Collateral update to sibling row 'globex' leaves 'acme' strictly untouched
            tracker.execute_write("UPDATE tenant_quotas SET rate_rps = 90 WHERE tenant_id = 'globex';")
            g_acme_2 = tracker.get_row_granule("tenant_quotas", "acme")
            g_globex_2 = tracker.get_row_granule("tenant_quotas", "globex")
            assert g_acme_2 is not None and g_globex_2 is not None
            self.assertEqual(g_acme_2.version, 1)
            self.assertEqual(g_acme_2.content_sha256, g_acme_1.content_sha256)
            self.assertEqual(g_globex_2.version, 2)
            self.assertNotEqual(g_globex_2.content_sha256, g_globex_1.content_sha256)

            # No-op update does not increment version
            tracker.execute_write("UPDATE tenant_quotas SET rate_rps = 120 WHERE tenant_id = 'acme';")
            g_acme_noop = tracker.get_row_granule("tenant_quotas", "acme")
            assert g_acme_noop is not None
            self.assertEqual(g_acme_noop.version, 1)

            # Delete trigger marks row deleted and increments version
            tracker.execute_write("DELETE FROM tenant_quotas WHERE tenant_id = 'globex';")
            snap = tracker.snapshot_table_granules("tenant_quotas")
            self.assertIn("sql::tenant_quotas::acme", snap)
            self.assertNotIn("sql::tenant_quotas::globex", snap)
            tracker.close()


class TestDirectoryWireHeaderAndCoherence(unittest.TestCase):
    def test_block_header_wire_packing_and_sub_005pct_overhead(self) -> None:
        bloom = MESIKVBlockHeader.compute_bloom64({"py::config.py::RETRY_CAP", "sql::quotas::acme"})
        hdr = MESIKVBlockHeader(
            lease_epoch=42,
            block_id=7,
            token_count=128,
            rope_delta=-5,
            state=CoherenceState.TAINTED_STALE,
            hop_depth=2,
            max_taint=0.3125,
            granule_bloom=bloom,
        )
        raw = hdr.pack()
        self.assertEqual(len(raw), 32)
        unpacked = MESIKVBlockHeader.unpack(raw)
        self.assertEqual(unpacked.lease_epoch, 42)
        self.assertEqual(unpacked.block_id, 7)
        self.assertEqual(unpacked.token_count, 128)
        self.assertEqual(unpacked.rope_delta, -5)
        self.assertEqual(unpacked.state, CoherenceState.TAINTED_STALE)
        self.assertEqual(unpacked.hop_depth, 2)
        self.assertAlmostEqual(unpacked.max_taint, 0.3125, places=5)
        self.assertEqual(unpacked.granule_bloom, bloom)

        # Verify < 0.05% overhead across Qwen2.5-3B (L=36, H_kv=2), 7B (L=28, H_kv=4), and 14B (L=48, H_kv=8)
        for layers, kv_heads in [(36, 2), (28, 4), (48, 8)]:
            rep = MESIKVBlockHeader.memory_overhead_report(
                block_tokens=128,
                num_layers=layers,
                num_kv_heads=kv_heads,
                head_dim=128,
                dtype_bytes=2,
            )
            self.assertLess(float(rep["overhead_vs_full_block_pct"]), 0.05)
            self.assertLess(float(rep["overhead_vs_per_layer_pct"]), 0.05)

    def test_semantic_tool_cache_and_taint_gated_commit_multithreaded(self) -> None:
        d = MESIKVDirectory()
        d.register_resource("py::cfg.py::CAP", "cfg.py", "CAP", "CAP = 3")
        d.register_resource("py::cfg.py::BANNER", "cfg.py", "BANNER", "BANNER = 'v1'")

        d.cache_tool_read(
            tool_key="tool:read_cap",
            response_text="CAP = 3",
            read_set={"py::cfg.py::CAP"},
            query_text="please read CAP value from cfg.py",
        )
        # Paraphrased semantic query hits while SHARED
        hit = d.semantic_tool_cache.lookup("tool:other_key", query_text="fetch cfg.py CAP")
        self.assertIsNotNone(hit)
        assert hit is not None
        self.assertEqual(hit.response_text, "CAP = 3")

        # Agent acquires read lease snapshot
        _, snap = d.acquire_read_lease("agent_1", {"py::cfg.py::CAP", "py::cfg.py::BANNER"})

        # Concurrent writer mutates ONLY BANNER (clean w.r.t. agent_1's action block 9 which depends only on CAP)
        d.commit_granule_mutation("agent_2", "py::cfg.py::BANNER", "BANNER = 'v2'")
        taint_map = {
            "py::cfg.py::CAP": {9: 0.34},
            "py::cfg.py::BANNER": {9: 0.01},
        }
        v_clean = d.compare_and_validate_commit("agent_1", snap, [9], taint_by_granule=taint_map, tau_act=0.12)
        self.assertTrue(v_clean.allowed)

        # Now writer mutates CAP -> tool cache entry invalidates & agent_1's commit is blocked!
        d.commit_granule_mutation("agent_2", "py::cfg.py::CAP", "CAP = 10")
        self.assertIsNone(d.semantic_tool_cache.lookup("tool:other_key", query_text="fetch cfg.py CAP"))
        v_tainted = d.compare_and_validate_commit("agent_1", snap, [9], taint_by_granule=taint_map, tau_act=0.12)
        self.assertFalse(v_tainted.allowed)
        self.assertIn("py::cfg.py::CAP", v_tainted.stale_granules)
        self.assertEqual(v_tainted.tainted_blocks, (9,))

        # Concurrent thread stress check
        def worker(tid: int) -> bool:
            _, s = d.acquire_read_lease(f"w_{tid}", {"py::cfg.py::CAP"})
            res = d.compare_and_validate_commit(f"w_{tid}", s, [9], taint_by_granule=taint_map, tau_act=0.12)
            return res.allowed

        with ThreadPoolExecutor(max_workers=8) as pool:
            outcomes = list(pool.map(worker, range(32)))
        self.assertTrue(all(outcomes))


class TestOrderStatCalibrationAndHops(unittest.TestCase):
    def test_order_stat_suppresses_lag1_sink_and_single_head_outlier(self) -> None:
        # Simulate L=28, H=28 (784 heads) across M=10 blocks
        L, H, M = 28, 28, 10
        num_acc = torch.full((L, H, M, M), 0.01, dtype=torch.float32)
        den_acc = torch.ones((L, H, M), dtype=torch.float32)

        # Inject a positional lag-1 head (0, 0) that attends 0.50 to u-1 on EVERY block u
        for u in range(2, M):
            num_acc[0, 0, u, u - 1] = 0.50

        # Inject a single-head random outlier (1, 1) = 0.28 on clean distractor B5 <- B2
        num_acc[1, 1, 5, 2] = 0.28

        # Inject genuine multi-head semantic lookup on bridge B7 <- B2 (8 heads at 0.35)
        for h in range(8):
            num_acc[10, h, 7, 2] = 0.35

        I_raw = compute_calibrated_influence_matrix(num_acc, den_acc, M, calibration="raw_max")
        I_cal = compute_calibrated_influence_matrix(num_acc, den_acc, M, calibration="order_stat", quantile=0.995)

        # Raw max falsely flags B3<-B2 (lag-1 positional = 0.50) and B5<-B2 (1-head outlier = 0.28)
        self.assertGreater(float(I_raw[3, 2].item()), 0.45)
        self.assertGreater(float(I_raw[5, 2].item()), 0.25)

        # Order-stat calibration suppresses both B3<-B2 and B5<-B2 below 0.05 while keeping B7<-B2 > 0.25!
        self.assertLess(float(I_cal[3, 2].item()), 0.05)
        self.assertLess(float(I_cal[5, 2].item()), 0.05)
        self.assertGreater(float(I_cal[7, 2].item()), 0.25)

    def test_1hop_vs_multihop_transitive_taint(self) -> None:
        I_mat = torch.zeros((12, 12), dtype=torch.float32)
        # B2 -> B6 (0.35) -> B10 (0.55), while direct B2 -> B10 is only 0.03
        I_mat[6, 2] = 0.35
        I_mat[10, 2] = 0.03
        I_mat[10, 6] = 0.55

        t_1hop = compute_transitive_taint(I_mat, [2], max_hops=1)
        t_full = compute_transitive_taint(I_mat, [2], max_hops=None)

        self.assertAlmostEqual(t_1hop[6], 0.35, places=5)
        self.assertAlmostEqual(t_1hop[10], 0.03, places=5)  # Misses B10 at tau=0.12!
        self.assertAlmostEqual(t_full[10], 0.03 + 0.55 * 0.35, places=5)  # 0.2225 > 0.12!

    def test_rope_delta_homomorphism(self) -> None:
        torch.manual_seed(11)
        inv_freq = 1.0 / (1000000.0 ** (torch.arange(0, 64, 2, dtype=torch.float32) / 64.0))
        raw_k = torch.randn(1, 2, 16, 64, dtype=torch.float16)
        pos = torch.arange(100, 116, dtype=torch.float32).view(1, 1, 16, 1)
        emb = torch.cat([pos * inv_freq.view(1, 1, 1, -1)] * 2, dim=-1)
        k_cached = (raw_k.float() * emb.cos() + rotate_half(raw_k.float()) * emb.sin()).to(torch.float16)

        for delta in [-33, -1, 0, +7, +48]:
            emb_t = torch.cat([(pos + delta) * inv_freq.view(1, 1, 1, -1)] * 2, dim=-1)
            k_true = (raw_k.float() * emb_t.cos() + rotate_half(raw_k.float()) * emb_t.sin()).to(torch.float16)
            k_rot = apply_rope_delta(k_cached, inv_freq, delta)
            self.assertLess(float((k_true - k_rot).abs().max().item()), 5e-3)


class TestVLLMAndLMCacheHooks(unittest.TestCase):
    def test_vllm_prefix_salt_and_lmcache_and_http_middleware(self) -> None:
        d = MESIKVDirectory()
        d.register_resource("py::app.py::TIMEOUT", "app.py", "TIMEOUT", "TIMEOUT = 5")
        d.register_resource("py::app.py::LOGO", "app.py", "LOGO", "LOGO = 'x'")

        salter = MESIKVPrefixHashSalt(d)
        h_t1 = salter.compute_vllm_block_hash(0, [10, 20, 30], {"py::app.py::TIMEOUT"})

        # Mutate unrelated sibling symbol LOGO in same file -> TIMEOUT block hash MUST stay identical
        d.commit_granule_mutation("writer", "py::app.py::LOGO", "LOGO = 'y'")
        h_t2 = salter.compute_vllm_block_hash(0, [10, 20, 30], {"py::app.py::TIMEOUT"})
        self.assertEqual(h_t1, h_t2)

        # LMCache connector stores source block & tainted downstream block
        reconciled_calls: list[str] = []
        conn = LMCacheCoherentConnector(
            d,
            reconcile_callback=lambda k, hdr, raw: reconciled_calls.append(k) or b"reconciled_kv",
        )
        conn.put("blk_src", b"kv_src_bytes", "app.py", {"py::app.py::TIMEOUT"})
        conn.put(
            "blk_note",
            b"kv_note_bytes",
            "client.py",
            set(),
            taint_by_granule={"py::app.py::TIMEOUT": 0.42},
        )
        self.assertEqual(conn.get("blk_src").status, "HIT_SHARED")
        self.assertEqual(conn.get("blk_note").status, "HIT_SHARED")

        # Acquire HTTP headers before mutation
        mw = MESIKVHTTPMiddleware(d, default_tau_act=0.12)
        req_hdrs = mw.issue_read_headers("agent_a", {"py::app.py::TIMEOUT"})
        self.assertIn("X-MESIKV-Epoch", req_hdrs)
        self.assertIn("X-MESIKV-Granules", req_hdrs)

        # Mutate TIMEOUT -> vLLM hash rotates, blk_src becomes INVALID, blk_note becomes TAINTED_STALE, HTTP returns 409
        d.commit_granule_mutation("writer", "py::app.py::TIMEOUT", "TIMEOUT = 20", tau_kv=0.12)
        h_t3 = salter.compute_vllm_block_hash(0, [10, 20, 30], {"py::app.py::TIMEOUT"})
        self.assertNotEqual(h_t1, h_t3)

        self.assertEqual(conn.get("blk_src").status, "MISS_INVALID")
        note_lookup = conn.get("blk_note")
        self.assertEqual(note_lookup.status, "NEEDS_SURGICAL_RECONCILE")
        self.assertEqual(note_lookup.reconciled_payload, b"reconciled_kv")
        self.assertEqual(reconciled_calls, ["blk_note"])

        code, resp_hdrs, verdict = mw.validate_action_request(
            "agent_a",
            req_hdrs,
            action_block_ids=[5],
            taint_by_granule={"py::app.py::TIMEOUT": {5: 0.42}},
        )
        self.assertEqual(code, 409)
        self.assertEqual(resp_hdrs["X-MESIKV-Commit-Status"], "RECONCILE_REQUIRED")
        self.assertFalse(verdict.allowed)


if __name__ == "__main__":
    unittest.main()
