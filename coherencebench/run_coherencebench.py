#!/usr/bin/env python3
"""CoherenceBench-Agent v1.0 Evaluation Runner.

Evaluates Stale, Leyline, PatchKV, MESI-KV (Order-Stat Calibrated, Raw-Max Ablation,
and 1-Hop Ablation), and Concord (Oracle) across 24 multi-turn scenarios (or the
balanced 12-scenario 14B subset) with a 9-point tau_kv Pareto sweep.

Enforces strict sequential MPS memory hygiene (`local_files_only=True`, `float16`,
`low_cpu_mem_usage=True`, explicit `del model, tokenizer; gc.collect(); torch.mps.empty_cache()`).
"""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import sys
import time
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from coherencebench.scenarios import (  # noqa: E402
    DISTRACTOR_MODULES,
    CoherenceScenario,
    build_coherencebench_scenarios,
)
from mesikv import (  # noqa: E402
    KVBlockDescriptor,
    MESIKVDirectory,
    MESIKVReconciler,
    OnlineAttentionTaintTracker,
    build_passive_turn_ids,
    compute_transitive_taint,
    generate_cot_turn_into_cache,
    query_reconciled_cache,
    verify_rope_and_cache,
)

DEFAULT_TAU_GRID = [0.01, 0.03, 0.05, 0.08, 0.10, 0.12, 0.15, 0.20, 0.35]
DEFAULT_TAU_KV = 0.12


def rollout_scenario(
    model: Any,
    tokenizer: Any,
    spec: CoherenceScenario,
    device: str,
    quantile: float = 0.995,
) -> tuple[DynamicCache, MESIKVDirectory, torch.Tensor, torch.Tensor, list[int], int]:
    """Execute initial pre-mutation rollout and return `(cache, dir, I_order_stat, I_raw_max, new_b2_ids, delta)`."""
    directory = MESIKVDirectory()
    directory.register_resource(
        spec.granule_id,
        spec.src_path,
        spec.src_symbol,
        spec.src_old_body,
        version_hash=spec.granule_old_sha256 or None,
    )
    directory.cache_tool_read(
        tool_key=f"read:{spec.src_path}",
        response_text=spec.src_old_body,
        read_set={spec.granule_id},
        query_text=f"inspect {spec.src_symbol} in {spec.src_path}",
    )

    sys_ids = tokenizer.encode(
        "<|im_start|>system\nYou are a precise code and systems analysis agent.<|im_end|>\n",
        add_special_tokens=False,
    )

    cache = DynamicCache()
    total_len = 0
    dist_cursor = 0

    with OnlineAttentionTaintTracker(model, max_blocks=spec.num_pre_query_blocks + 2) as tracker:
        for b_idx in range(spec.num_pre_query_blocks):
            if b_idx == 0:
                d_path, d_body, d_sym = DISTRACTOR_MODULES[dist_cursor % len(DISTRACTOR_MODULES)]
                dist_cursor += 1
                t_ids, (sr_s, sr_e), (qr_s, qr_e) = build_passive_turn_ids(
                    tokenizer, d_path, d_body, granule_subtext=d_sym
                )
                full_ids = sys_ids + t_ids
                off = len(sys_ids)
                tracker.set_step_window(None, None)
                with torch.no_grad():
                    model.model(
                        input_ids=torch.tensor([full_ids], device=device, dtype=torch.long),
                        past_key_values=cache,
                        use_cache=True,
                    )
                desc = KVBlockDescriptor(
                    block_idx=0,
                    name="B0_sys_init",
                    role_type="system",
                    token_ids=full_ids,
                    start=0,
                    end=len(full_ids),
                    src_span=(off + sr_s, off + sr_e),
                    qry_span=(off + qr_s, off + qr_e),
                    container_id=d_path,
                )
                total_len += len(full_ids)
                directory.register_kv_block(desc)
                tracker.register_completed_block(desc.src_span)

            elif b_idx == 2:
                full_ids, (sr_s, sr_e), (qr_s, qr_e) = build_passive_turn_ids(
                    tokenizer,
                    spec.src_path,
                    spec.src_old_body,
                    granule_subtext=spec.src_old_granule_sub,
                    ack_text=spec.src_ack,
                )
                tracker.set_step_window(b_idx, (qr_s, qr_e))
                with torch.no_grad():
                    model.model(
                        input_ids=torch.tensor([full_ids], device=device, dtype=torch.long),
                        past_key_values=cache,
                        use_cache=True,
                    )
                desc = KVBlockDescriptor(
                    block_idx=b_idx,
                    name="B2_source",
                    role_type="source",
                    token_ids=full_ids,
                    start=total_len,
                    end=total_len + len(full_ids),
                    src_span=(total_len + sr_s, total_len + sr_e),
                    qry_span=(total_len + qr_s, total_len + qr_e),
                    read_set={spec.granule_id},
                    container_id=spec.src_path,
                )
                total_len += len(full_ids)
                directory.register_kv_block(desc)
                tracker.register_completed_block(desc.src_span)

            elif b_idx in spec.mid_turns:
                m_info = spec.mid_turns[b_idx]
                if m_info["kind"] == "bridge":
                    full_ids, (sr_s, sr_e), (qr_s, qr_e) = build_passive_turn_ids(
                        tokenizer,
                        m_info["path"],
                        m_info["body"],
                        granule_subtext=m_info.get("granule_sub"),
                        ack_text=m_info.get("ack", "OK."),
                    )
                    tracker.set_step_window(b_idx, (qr_s, qr_e))
                    with torch.no_grad():
                        model.model(
                            input_ids=torch.tensor([full_ids], device=device, dtype=torch.long),
                            past_key_values=cache,
                            use_cache=True,
                        )
                    desc = KVBlockDescriptor(
                        block_idx=b_idx,
                        name=f"B{b_idx}_bridge",
                        role_type="bridge",
                        token_ids=full_ids,
                        start=total_len,
                        end=total_len + len(full_ids),
                        src_span=(total_len + sr_s, total_len + sr_e),
                        qry_span=(total_len + qr_s, total_len + qr_e),
                        container_id=m_info["path"],
                    )
                    total_len += len(full_ids)
                    directory.register_kv_block(desc)
                    tracker.register_completed_block(desc.src_span)
                else:
                    u_prompt_str = f"<|im_start|>user\n{m_info['user_prompt']}<|im_end|>\n<|im_start|>assistant\n"
                    u_prompt_ids = tokenizer.encode(u_prompt_str, add_special_tokens=False)
                    gen_txt, full_ids, (sr_s, sr_e), (qr_s, qr_e) = generate_cot_turn_into_cache(
                        model,
                        tokenizer,
                        u_prompt_ids,
                        cache,
                        device=device,
                        max_new_tokens=64,
                        tracker=tracker,
                        block_idx=b_idx,
                    )
                    desc = KVBlockDescriptor(
                        block_idx=b_idx,
                        name=f"B{b_idx}_cot",
                        role_type="cot_note",
                        token_ids=full_ids,
                        start=total_len,
                        end=total_len + len(full_ids),
                        src_span=(total_len + sr_s, total_len + sr_e),
                        qry_span=(total_len + qr_s, total_len + qr_e),
                        user_prompt_ids=u_prompt_ids,
                        generated_text=gen_txt,
                    )
                    total_len += len(full_ids)
                    directory.register_kv_block(desc)
                    tracker.register_completed_block(desc.src_span)

            else:
                d_path, d_body, d_sym = DISTRACTOR_MODULES[dist_cursor % len(DISTRACTOR_MODULES)]
                dist_cursor += 1
                full_ids, (sr_s, sr_e), (qr_s, qr_e) = build_passive_turn_ids(
                    tokenizer, d_path, d_body, granule_subtext=d_sym
                )
                tracker.set_step_window(b_idx, (qr_s, qr_e))
                with torch.no_grad():
                    model.model(
                        input_ids=torch.tensor([full_ids], device=device, dtype=torch.long),
                        past_key_values=cache,
                        use_cache=True,
                    )
                desc = KVBlockDescriptor(
                    block_idx=b_idx,
                    name=f"B{b_idx}_dist",
                    role_type="distractor",
                    token_ids=full_ids,
                    start=total_len,
                    end=total_len + len(full_ids),
                    src_span=(total_len + sr_s, total_len + sr_e),
                    qry_span=(total_len + qr_s, total_len + qr_e),
                    container_id=d_path,
                )
                total_len += len(full_ids)
                directory.register_kv_block(desc)
                tracker.register_completed_block(desc.src_span)

        I_order_stat = tracker.finalize_influence_matrix(
            spec.num_pre_query_blocks,
            calibration="order_stat",
            quantile=quantile,
        )
        I_raw_max = tracker.finalize_influence_matrix(
            spec.num_pre_query_blocks,
            calibration="raw_max",
        )

    new_b2_ids, _, _ = build_passive_turn_ids(
        tokenizer,
        spec.src_path,
        spec.src_new_body,
        granule_subtext=spec.src_new_granule_sub,
        ack_text=spec.src_ack,
    )
    delta_tokens = len(new_b2_ids) - len(directory.kv_blocks[2].token_ids)
    if spec.delta_kind == "same_len":
        assert delta_tokens == 0, f"{spec.scenario_id} expected delta=0, got {delta_tokens}"
    else:
        assert delta_tokens != 0, f"{spec.scenario_id} expected delta!=0, got 0"

    return cache, directory, I_order_stat, I_raw_max, new_b2_ids, delta_tokens


def evaluate_scenario(
    reconciler: MESIKVReconciler,
    spec: CoherenceScenario,
    tau_grid: list[float],
    default_tau: float,
    quantile: float = 0.995,
) -> dict[str, Any]:
    """Run rollout + all 5 methods + Pareto curves + Order-Stat/RawMax & 1-Hop/Multi-Hop ablations."""
    model = reconciler.model
    tokenizer = reconciler.tokenizer
    device = reconciler.device

    old_cache, directory, I_cal, I_raw, new_b2_ids, delta_b2 = rollout_scenario(
        model, tokenizer, spec, device=device, quantile=quantile
    )
    blocks = directory.kv_blocks
    m_blocks = len(blocks)
    src_idx = 2
    old_total_len = old_cache.get_seq_length()
    downstream_total_tokens = sum(len(blocks[u].token_ids) for u in range(src_idx + 1, m_blocks))

    q_str = f"<|im_start|>user\n{spec.query_prompt}<|im_end|>\n<|im_start|>assistant\n"
    query_ids = tokenizer.encode(q_str, add_special_tokens=False)

    # Precompute exact taint vectors for telemetry
    taint_order_stat = compute_transitive_taint(I_cal, [src_idx], max_hops=None)
    taint_raw_max = compute_transitive_taint(I_raw, [src_idx], max_hops=None)
    taint_1hop = compute_transitive_taint(I_cal, [src_idx], max_hops=1)

    # 1. Oracle: Concord (Full Downstream Prefix Flush)
    out_concord = reconciler.reconcile_concord(old_cache, blocks, src_idx, new_b2_ids)
    q_concord = query_reconciled_cache(model, tokenizer, out_concord.cache, query_ids, device)
    del out_concord.cache
    concord_summary = reconciler.compare_against_oracle(
        q_concord, q_concord, out_concord, out_concord, downstream_total_tokens, spec.old_answer, spec.new_answer
    )

    # 2. Baseline: Stale (0 invalidation)
    out_stale = reconciler.reconcile_stale(old_cache)
    q_stale = query_reconciled_cache(model, tokenizer, out_stale.cache, query_ids, device)
    del out_stale.cache
    stale_summary = reconciler.compare_against_oracle(
        q_stale,
        q_concord,
        out_stale,
        out_concord,
        downstream_total_tokens,
        spec.old_answer,
        spec.new_answer,
        extra={"stale_tool_cache_hit": True},
    )

    # 3. Baseline: Leyline (Splice B_s -> B_s' + RoPE shift, 0% suffix recompute)
    out_leyline = reconciler.reconcile_leyline(old_cache, blocks, src_idx, new_b2_ids)
    q_leyline = query_reconciled_cache(model, tokenizer, out_leyline.cache, query_ids, device)
    del out_leyline.cache
    leyline_summary = reconciler.compare_against_oracle(
        q_leyline, q_concord, out_leyline, out_concord, downstream_total_tokens, spec.old_answer, spec.new_answer
    )

    # 4. Baseline: PatchKV (Splice B_s' + local window [s+1] recompute + RoPE shift)
    out_patchkv = reconciler.reconcile_patchkv(old_cache, blocks, src_idx, new_b2_ids, window_blocks=1)
    q_patchkv = query_reconciled_cache(model, tokenizer, out_patchkv.cache, query_ids, device)
    del out_patchkv.cache
    patchkv_summary = reconciler.compare_against_oracle(
        q_patchkv, q_concord, out_patchkv, out_concord, downstream_total_tokens, spec.old_answer, spec.new_answer
    )

    # 5. MESI-KV Variants & Pareto Sweeps (memoized by recomputed block index tuple!)
    memo_by_blockset: dict[tuple[int, ...], dict[str, Any]] = {}

    def eval_mesikv_config(
        I_use: torch.Tensor,
        tau_val: float,
        max_hops: int | None,
        variant_tag: str,
    ) -> dict[str, Any]:
        t_vec = compute_transitive_taint(I_use, [src_idx], max_hops=max_hops)
        target_indices = tuple(u for u in range(src_idx + 1, m_blocks) if t_vec[u] > tau_val)
        if target_indices in memo_by_blockset:
            cached = dict(memo_by_blockset[target_indices])
            cached["tau_kv"] = tau_val
            cached["variant"] = variant_tag
            return cached

        out_m = reconciler.reconcile_mesikv(
            old_cache=old_cache,
            directory=directory,
            src_idx=src_idx,
            granule_id=spec.granule_id,
            new_src_body=spec.src_new_body,
            new_src_ids=new_b2_ids,
            influence_matrix=I_use,
            tau_kv=tau_val,
            max_hops=max_hops,
        )
        q_m = query_reconciled_cache(model, tokenizer, out_m.cache, query_ids, device)
        del out_m.cache
        summary_m = reconciler.compare_against_oracle(
            q_m,
            q_concord,
            out_m,
            out_concord,
            downstream_total_tokens,
            spec.old_answer,
            spec.new_answer,
            extra={"tau_kv": tau_val, "variant": variant_tag},
        )
        memo_by_blockset[target_indices] = summary_m
        return summary_m

    pareto_order_stat: dict[str, dict[str, Any]] = {}
    pareto_raw_max: dict[str, dict[str, Any]] = {}
    for tau in tau_grid:
        t_key = f"{tau:.2f}"
        pareto_order_stat[t_key] = eval_mesikv_config(I_cal, tau, None, "order_stat_transitive")
        pareto_raw_max[t_key] = eval_mesikv_config(I_raw, tau, None, "raw_max_transitive")

    def_key = f"{default_tau:.2f}"
    mesikv_default = pareto_order_stat[def_key]
    mesikv_raw_def = pareto_raw_max[def_key]
    mesikv_raw_015 = pareto_raw_max.get("0.15", eval_mesikv_config(I_raw, 0.15, None, "raw_max_transitive"))
    mesikv_1hop_def = eval_mesikv_config(I_cal, default_tau, 1, "order_stat_1hop")

    block_telemetry = [
        {
            "block_idx": b.block_idx,
            "name": b.name,
            "role_type": b.role_type,
            "num_tokens": len(b.token_ids),
            "order_stat_direct_from_src": round(float(I_cal[b.block_idx, src_idx].item()), 5),
            "order_stat_transitive_taint": round(taint_order_stat[b.block_idx], 5),
            "order_stat_1hop_taint": round(taint_1hop[b.block_idx], 5),
            "raw_max_transitive_taint": round(taint_raw_max[b.block_idx], 5),
            "initial_generated_note": b.generated_text,
        }
        for b in blocks
    ]

    del old_cache
    return {
        "scenario_id": spec.scenario_id,
        "domain": spec.domain,
        "regime": spec.regime,
        "hop_depth": spec.hop_depth,
        "delta_kind": spec.delta_kind,
        "delta_tokens_b2": delta_b2,
        "in_14b_subset": spec.in_14b_subset,
        "granule_id": spec.granule_id,
        "granule_old_sha256": spec.granule_old_sha256,
        "granule_new_sha256": spec.granule_new_sha256,
        "total_pre_query_tokens": old_total_len,
        "downstream_tokens_total": downstream_total_tokens,
        "ground_truth_old": spec.old_answer,
        "ground_truth_new": spec.new_answer,
        "block_telemetry": block_telemetry,
        "methods": {
            "Stale": stale_summary,
            "Leyline": leyline_summary,
            "PatchKV": patchkv_summary,
            "MESI-KV": mesikv_default,
            "MESI-KV-1Hop": mesikv_1hop_def,
            "MESI-KV-RawMax": mesikv_raw_def,
            "MESI-KV-RawMax-015": mesikv_raw_015,
            "Concord": concord_summary,
        },
        "pareto_order_stat": pareto_order_stat,
        "pareto_raw_max": pareto_raw_max,
    }


def aggregate_results(
    model_id: str,
    verification: dict[str, Any],
    scenario_results: list[dict[str, Any]],
    tau_grid: list[float],
    default_tau: float,
    elapsed_sec: float,
) -> dict[str, Any]:
    method_names = [
        "Stale",
        "Leyline",
        "PatchKV",
        "MESI-KV",
        "MESI-KV-1Hop",
        "MESI-KV-RawMax",
        "MESI-KV-RawMax-015",
        "Concord",
    ]
    n_total = len(scenario_results)

    def agg_subset(
        items: list[dict[str, Any]],
        m_key: str,
        pareto_field: str | None = None,
        tau_str: str | None = None,
    ) -> dict[str, Any]:
        if not items:
            return {"num_scenarios": 0}
        n = len(items)
        recs = [
            it[pareto_field][tau_str] if (pareto_field and tau_str) else it["methods"][m_key]
            for it in items
        ]
        acc = 100.0 * sum(1 for r in recs if r["correct_new"]) / n
        oracle_match = 100.0 * sum(
            1 for it, r in zip(items, recs) if r["parsed_int"] == it["methods"]["Concord"]["parsed_int"]
        ) / n
        stale_rate = 100.0 * sum(1 for r in recs if r["retained_stale_old"]) / n
        pct_down = sum(r["pct_downstream_recomputed"] for r in recs) / n
        mean_rec_toks = sum(r["reconcile_prefill_tokens"] for r in recs) / n
        mean_conc_toks = sum(it["methods"]["Concord"]["reconcile_prefill_tokens"] for it in items) / n
        mean_lat = sum(r["reconcile_latency_ms"] for r in recs) / n
        mean_conc_lat = sum(it["methods"]["Concord"]["reconcile_latency_ms"] for it in items) / n
        return {
            "num_scenarios": n,
            "post_mutation_accuracy_pct": round(acc, 2),
            "oracle_agreement_pct": round(oracle_match, 2),
            "stale_retention_rate_pct": round(stale_rate, 2),
            "pct_downstream_kv_tokens_recomputed": round(pct_down, 2),
            "pct_downstream_kv_tokens_saved": round(100.0 - pct_down, 2),
            "mean_reconcile_prefill_tokens": round(mean_rec_toks, 1),
            "effective_prefill_token_speedup_vs_concord": round(mean_conc_toks / max(1.0, mean_rec_toks), 2),
            "mean_reconcile_latency_ms": round(mean_lat, 2),
            "wallclock_speedup_vs_concord": round(mean_conc_lat / max(0.01, mean_lat), 2),
            "mean_hidden_frob_error": round(sum(r["hidden_frob_error"] for r in recs) / n, 4),
            "mean_last_token_l2_error": round(sum(r["last_token_l2_error"] for r in recs) / n, 4),
            "mean_last_token_rel_l2": round(sum(r["last_token_rel_l2"] for r in recs) / n, 5),
            "mean_logit_kl_divergence": round(sum(r["logit_kl_divergence"] for r in recs) / n, 5),
        }

    overall = {m: agg_subset(scenario_results, m) for m in method_names}

    by_domain = {
        dom: {m: agg_subset([s for s in scenario_results if s["domain"] == dom], m) for m in method_names}
        for dom in ("python_ast", "config_env", "sqlite_db")
    }
    by_regime = {
        reg: {m: agg_subset([s for s in scenario_results if s["regime"] == reg], m) for m in method_names}
        for reg in ("latent_bridge", "explicit_cot")
    }
    by_hop_depth = {
        "1_hop": {m: agg_subset([s for s in scenario_results if s["hop_depth"] == 1], m) for m in method_names},
        "2_hop": {m: agg_subset([s for s in scenario_results if s["hop_depth"] == 2], m) for m in method_names},
        "2_hop_latent_bridge": {
            m: agg_subset(
                [s for s in scenario_results if s["hop_depth"] == 2 and s["regime"] == "latent_bridge"], m
            )
            for m in method_names
        },
        "2_hop_explicit_cot": {
            m: agg_subset(
                [s for s in scenario_results if s["hop_depth"] == 2 and s["regime"] == "explicit_cot"], m
            )
            for m in method_names
        },
    }
    by_delta = {
        "same_len_delta_eq_0": {
            m: agg_subset([s for s in scenario_results if s["delta_kind"] == "same_len"], m) for m in method_names
        },
        "var_len_delta_neq_0": {
            m: agg_subset([s for s in scenario_results if s["delta_kind"] == "var_len"], m) for m in method_names
        },
    }

    pareto_order_stat_curve = [
        {"tau_kv": tau, **agg_subset(scenario_results, "MESI-KV", "pareto_order_stat", f"{tau:.2f}")}
        for tau in tau_grid
    ]
    pareto_raw_max_curve = [
        {"tau_kv": tau, **agg_subset(scenario_results, "MESI-KV-RawMax", "pareto_raw_max", f"{tau:.2f}")}
        for tau in tau_grid
    ]

    return {
        "benchmark": "CoherenceBench-Agent v1.0",
        "model_id": model_id,
        "device": "mps" if torch.backends.mps.is_available() else "cpu",
        "dtype": "float16",
        "default_tau_kv": default_tau,
        "tau_grid": tau_grid,
        "num_scenarios": n_total,
        "mean_pre_query_tokens": round(
            sum(s["total_pre_query_tokens"] for s in scenario_results) / max(1, n_total), 1
        ),
        "elapsed_wall_sec": round(elapsed_sec, 2),
        "step1_rope_and_cache_verification": verification,
        "overall_summary": overall,
        "domain_breakdown": by_domain,
        "regime_breakdown": by_regime,
        "hop_depth_breakdown": by_hop_depth,
        "mutation_length_breakdown": by_delta,
        "tau_kv_pareto_order_stat": pareto_order_stat_curve,
        "tau_kv_pareto_raw_max": pareto_raw_max_curve,
        "scenarios": scenario_results,
    }


def run_model_evaluation(
    model_id: str,
    scenarios: list[CoherenceScenario],
    tau_grid: list[float],
    default_tau: float,
    device: str,
    output_path: Path,
) -> dict[str, Any]:
    print(f"\n{'=' * 88}", flush=True)
    print(f"CoherenceBench-Agent v1.0 | Loading {model_id} on {device} (FP16, local_files_only=True)", flush=True)
    print(f"{'=' * 88}", flush=True)
    t_start = time.perf_counter()

    tokenizer = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        dtype=torch.float16,
        low_cpu_mem_usage=True,
        local_files_only=True,
    ).to(device)
    model.eval()

    verification = verify_rope_and_cache(model, tokenizer, device)
    print(
        f"[Sanity] max_rope_err={verification['max_rope_abs_err']:.6f}, "
        f"cos_sim={verification['block_vs_monolithic_prefill']['logit_cosine_similarity']:.6f}, "
        f"top1={verification['block_vs_monolithic_prefill']['top1_token_match']}",
        flush=True,
    )

    reconciler = MESIKVReconciler(model, tokenizer, device=device)
    results: list[dict[str, Any]] = []

    for idx, spec in enumerate(scenarios, start=1):
        res = evaluate_scenario(reconciler, spec, tau_grid=tau_grid, default_tau=default_tau)
        results.append(res)
        m = res["methods"]
        print(
            f"  [{idx:02d}/{len(scenarios):02d}] {spec.scenario_id:27s} "
            f"({spec.domain[:6]}/{spec.regime[:3]}-{spec.hop_depth}h, d={res['delta_tokens_b2']:+2d}, "
            f"exp={spec.old_answer}->{spec.new_answer}) | "
            f"Stale={str(m['Stale']['parsed_int']):>5s} "
            f"Ley={str(m['Leyline']['parsed_int']):>5s} "
            f"PKV={str(m['PatchKV']['parsed_int']):>5s} "
            f"1Hop={str(m['MESI-KV-1Hop']['parsed_int']):>5s} "
            f"MESI={str(m['MESI-KV']['parsed_int']):>5s} ({m['MESI-KV']['pct_downstream_recomputed']:4.1f}% recomp) "
            f"Raw={m['MESI-KV-RawMax']['pct_downstream_recomputed']:4.1f}% "
            f"Conc={str(m['Concord']['parsed_int']):>5s}",
            flush=True,
        )

    elapsed = time.perf_counter() - t_start
    payload = aggregate_results(model_id, verification, results, tau_grid, default_tau, elapsed)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2))
    print(f"\nSaved {output_path} ({elapsed:.1f}s)", flush=True)

    print(f"--- {model_id} Summary (tau_kv={default_tau}) ---", flush=True)
    for m_name, st in payload["overall_summary"].items():
        print(
            f"  {m_name:18s} | Acc={st['post_mutation_accuracy_pct']:6.2f}% "
            f"(OraMatch={st['oracle_agreement_pct']:6.2f}%) | "
            f"StaleRet={st['stale_retention_rate_pct']:6.2f}% | "
            f"KVSaved={st['pct_downstream_kv_tokens_saved']:6.2f}% | "
            f"TokSpeedup={st['effective_prefill_token_speedup_vs_concord']:5.2f}x | "
            f"||dH||_F={st['mean_hidden_frob_error']:7.3f}",
            flush=True,
        )

    # Strict unified memory release
    del reconciler, model, tokenizer
    gc.collect()
    if device == "mps" and torch.backends.mps.is_available():
        torch.mps.empty_cache()

    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="CoherenceBench-Agent v1.0 Runner")
    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-3B-Instruct")
    parser.add_argument("--subset-14b", action="store_true", help="Run balanced 12-scenario subset (for 14B)")
    parser.add_argument("--max-scenarios", type=int, default=0, help="Optional limit for smoke testing")
    parser.add_argument("--default-tau", type=float, default=DEFAULT_TAU_KV)
    parser.add_argument("--tau-grid", nargs="+", type=float, default=DEFAULT_TAU_GRID)
    parser.add_argument("--device", type=str, default="mps")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    scenarios = build_coherencebench_scenarios(select_14b_subset=args.subset_14b)
    if args.max_scenarios > 0:
        scenarios = scenarios[: args.max_scenarios]

    if args.output is None:
        out_dir = Path(__file__).resolve().parent / "results"
        if "3B" in args.model:
            out_path = out_dir / "coherencebench_qwen3b_fp16.json"
        elif "7B" in args.model:
            out_path = out_dir / "coherencebench_qwen7b_fp16.json"
        elif "14B" in args.model:
            out_path = out_dir / "coherencebench_qwen14b_coder_fp16.json"
        else:
            slug = args.model.split("/")[-1].lower().replace("-", "_")
            out_path = out_dir / f"coherencebench_{slug}_fp16.json"
    else:
        out_path = args.output

    run_model_evaluation(
        model_id=args.model,
        scenarios=scenarios,
        tau_grid=args.tau_grid,
        default_tau=args.default_tau,
        device=args.device,
        output_path=out_path,
    )


if __name__ == "__main__":
    main()
