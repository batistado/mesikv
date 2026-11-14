#!/usr/bin/env python3
"""Unit tests for MESI-KV RoPE relative shifts, 3-Tier Directory leases, and Transitive Taint DAG (CPU-only)."""

from pathlib import Path
import sys
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "pilot"))
from mesi_kv_pilot import (  # noqa: E402
    CoherenceState,
    KVBlockDescriptor,
    MESIDirectory,
    apply_rope_delta,
    compute_transitive_taint,
    rotate_half,
)


class TestMESIKVCore(unittest.TestCase):
    def test_exact_rope_group_homomorphism(self) -> None:
        torch.manual_seed(7)
        head_dim = 128
        inv_freq = 1.0 / (1000000.0 ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        raw_k = torch.randn(1, 4, 32, head_dim, dtype=torch.float16)
        pos = torch.arange(50, 82, dtype=torch.float32).view(1, 1, 32, 1)
        freqs = pos * inv_freq.view(1, 1, 1, -1)
        emb = torch.cat([freqs, freqs], dim=-1)
        k_cached = (raw_k.float() * emb.cos() + rotate_half(raw_k.float()) * emb.sin()).to(torch.float16)

        for delta in [-29, -4, -1, 0, +1, +6, +42]:
            pos_new = pos + float(delta)
            emb_new = torch.cat([pos_new * inv_freq.view(1, 1, 1, -1)] * 2, dim=-1)
            k_expected = (raw_k.float() * emb_new.cos() + rotate_half(raw_k.float()) * emb_new.sin()).to(torch.float16)
            k_shifted = apply_rope_delta(k_cached, inv_freq, delta)
            max_err = float((k_expected - k_shifted).abs().max().item())
            self.assertLess(max_err, 5e-3, f"Failed for delta={delta}: max_err={max_err}")

    def test_transitive_taint_2hop_dag(self) -> None:
        # 5 blocks: B1 is source, B3 attends to B1 (0.40), B4 attends to B3 (0.60) and weakly to B1 (0.02), B2 is clean (0.01)
        I_mat = torch.zeros((5, 5), dtype=torch.float32)
        I_mat[2, 1] = 0.01
        I_mat[3, 1] = 0.40
        I_mat[4, 1] = 0.02
        I_mat[4, 3] = 0.60

        taint = compute_transitive_taint(I_mat, [1])
        self.assertAlmostEqual(taint[0], 0.0, places=5)
        self.assertAlmostEqual(taint[1], 0.0, places=5)
        self.assertAlmostEqual(taint[2], 0.01, places=5)
        self.assertAlmostEqual(taint[3], 0.40, places=5)
        self.assertAlmostEqual(taint[4], 0.02 + 0.60 * 0.40, places=5)  # 0.26 > 0.10 via 2-hop!

    def test_mesi_directory_invalidation(self) -> None:
        d = MESIDirectory()
        d.register_resource("cfg::CAP", "cfg.env", "CAP", "CAP=3")
        d.cache_tool_read("read_file:cfg.env", "CAP=3", {"cfg::CAP"})
        for idx in range(4):
            d.register_kv_block(
                KVBlockDescriptor(
                    block_idx=idx,
                    name=f"B{idx}",
                    role_type="source" if idx == 1 else "distractor",
                    token_ids=[1, 2, 3],
                    start=idx * 3,
                    end=(idx + 1) * 3,
                    src_span=(idx * 3, idx * 3 + 2),
                    qry_span=(idx * 3, idx * 3 + 3),
                    read_set={"cfg::CAP"} if idx == 1 else set(),
                )
            )
        I_mat = torch.zeros((4, 4), dtype=torch.float32)
        I_mat[2, 1] = 0.02  # clean distractor
        I_mat[3, 1] = 0.35  # tainted note

        d.mutate_resource_and_propagate("cfg::CAP", "CAP=9", I_mat, tau_kv=0.10)
        self.assertEqual(d.tool_cache["read_file:cfg.env"].state, CoherenceState.INVALID)
        self.assertEqual(d.kv_blocks[0].state, CoherenceState.SHARED)
        self.assertEqual(d.kv_blocks[1].state, CoherenceState.INVALID)
        self.assertEqual(d.kv_blocks[2].state, CoherenceState.SHARED)
        self.assertEqual(d.kv_blocks[3].state, CoherenceState.TAINTED_STALE)


if __name__ == "__main__":
    unittest.main()
