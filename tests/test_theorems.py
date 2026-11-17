#!/usr/bin/env python3
"""Fast CPU Unit Tests (< 2s) for MESI-KV Formal Mathematical Proofs & Model Checking."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import time
import unittest

REPO_ROOT = Path(__file__).resolve().parent.parent
THEORY_DIR = REPO_ROOT / "paper" / "theory"
RESULTS_JSON = REPO_ROOT / "paper" / "results" / "theory_verification.json"

if str(THEORY_DIR) not in sys.path:
    sys.path.insert(0, str(THEORY_DIR))

import verify_theorems_numerically as vt  # noqa: E402


class TestMESIKVTheorems(unittest.TestCase):
    """Unit test suite covering Proposition 1, Theorem 1, Corollary 1.1, Lemma 1, and Theorem 2."""

    def test_01_proposition_1_rope_homomorphism_and_fp16_bound(self) -> None:
        res = vt.verify_proposition_1(seed=2026)
        self.assertLess(res["fp64_max_key_l2_homomorphism_err"], 1e-12)
        self.assertLess(res["fp64_max_relative_attention_dot_err"], 1e-12)
        self.assertEqual(res["fp16_operator_bound_violations"], 0)
        self.assertLessEqual(res["fp16_max_ratio_to_sqrt2_u16_norm_bound"], 1.0)
        self.assertEqual(res["hf_fp16_coord_max_abs_err"], 0.00390625)
        self.assertEqual(res["binade_4_to_8_fp16_ulp"], 0.00390625)

    def test_02_theorem_1_and_corollary_1_1_fast_trajectories(self) -> None:
        res = vt.verify_theorem_1_and_corollary(num_trajectories=30, seed=2026)
        self.assertLess(res["layer_1_exact_zero_error_fp64"], 1e-13)
        self.assertLess(res["layer_1_interior_varlen_zero_error_fp64"], 1e-13)
        self.assertEqual(res["fp64_bound_violations"], 0)
        self.assertEqual(res["fp16_bound_violations"], 0)
        self.assertEqual(res["interior_varlen_fp64_violations"], 0)
        self.assertEqual(res["interior_varlen_fp16_violations"], 0)
        self.assertEqual(res["corollary_1_1"]["fp64_greedy_token_mismatch_violations"], 0)
        self.assertEqual(res["corollary_1_1"]["fp16_greedy_token_mismatch_violations"], 0)
        self.assertGreater(res["corollary_1_1"]["fp64_partial_recompute_certified_cases"], 0)

    def test_03_lemma_1_order_statistic_calibration(self) -> None:
        res = vt.verify_lemma_1_monte_carlo(num_trials=2_000, delta_target=0.05, seed=2026)
        scales = res["subgaussian_iid_scales"]
        self.assertLess(scales["Qwen2.5-3B"]["uncalibrated_tau_0_15_fpr"], scales["Qwen2.5-7B"]["uncalibrated_tau_0_15_fpr"])
        self.assertLess(
            scales["Qwen2.5-7B"]["uncalibrated_tau_0_15_fpr"], scales["Qwen2.5-Coder-14B"]["uncalibrated_tau_0_15_fpr"]
        )
        for model_name, stats in scales.items():
            self.assertLessEqual(stats["calibrated_exact_fpr"], 0.055, msg=f"FPR exceeded on {model_name}")
            self.assertLessEqual(stats["excess_influence_tilde_fpr"], 0.055, msg=f"Excess FPR exceeded on {model_name}")
        for model_name, stats in res["subgamma_correlated_scales"].items():
            self.assertLessEqual(stats["calibrated_subgamma_fpr"], 0.055, msg=f"Sub-Gamma FPR exceeded on {model_name}")

    def test_04_theorem_2_bfs_model_checker_and_mutants(self) -> None:
        safe = vt.bfs_model_check_mesikv(
            num_agents=2,
            max_epoch=2,
            enable_write_invalidate_fence=True,
            enable_cas_fill=True,
            enable_taint_gate_on_commit=True,
        )
        self.assertGreater(safe["reachable_states"], 2_000)
        self.assertEqual(safe["invariant_I1_violations"], 0)
        self.assertEqual(safe["invariant_I2_violations"], 0)
        self.assertEqual(safe["invariant_I3_deadlock_states"], 0)

        m1b = vt.bfs_model_check_mesikv(
            num_agents=2,
            max_epoch=1,
            enable_write_invalidate_fence=True,
            enable_cas_fill=False,
            enable_taint_gate_on_commit=True,
        )
        self.assertGreater(m1b["invariant_I1_violations"], 0)

        m2 = vt.bfs_model_check_mesikv(
            num_agents=2,
            max_epoch=1,
            enable_write_invalidate_fence=True,
            enable_cas_fill=True,
            enable_taint_gate_on_commit=False,
        )
        self.assertGreater(m2["invariant_I2_violations"], 0)

        self.assertEqual(vt.bfs_check_multigranule_lease_ordering(True)["deadlock_states"], 0)
        self.assertGreater(vt.bfs_check_multigranule_lease_ordering(False)["deadlock_states"], 0)

    def test_05_full_saved_telemetry_integrity(self) -> None:
        self.assertTrue(RESULTS_JSON.exists(), f"Missing {RESULTS_JSON}")
        payload = json.loads(RESULTS_JSON.read_text(encoding="utf-8"))
        self.assertTrue(payload["all_checks_passed"])
        self.assertEqual(payload["theorem_1_perturbation_and_corollary_1_1"]["num_trajectories"], 300)
        self.assertEqual(payload["theorem_1_perturbation_and_corollary_1_1"]["fp64_bound_violations"], 0)
        self.assertEqual(payload["theorem_1_perturbation_and_corollary_1_1"]["fp16_bound_violations"], 0)
        self.assertEqual(payload["theorem_1_perturbation_and_corollary_1_1"]["interior_varlen_fp64_violations"], 0)
        self.assertEqual(payload["theorem_1_perturbation_and_corollary_1_1"]["interior_varlen_fp16_violations"], 0)
        self.assertGreaterEqual(
            payload["theorem_2_distributed_mesi_kv_model_checking"]["mesikv_2_agents_epoch3"]["reachable_states"],
            10_000,
        )


if __name__ == "__main__":
    t0 = time.perf_counter()
    unittest.main()
