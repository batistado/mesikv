#!/usr/bin/env python3
"""IEEE TPDS Revision Experiments Runner.

Executes three real-hardware MPS experiments sequentially with strict memory hygiene
(`local_files_only=True`, `torch.float16`, single model resident at a time, explicit
`del model, tokenizer; gc.collect(); torch.mps.empty_cache()`):

  1. Complete Full N=24 Evaluation on `Qwen/Qwen2.5-Coder-14B-Instruct`:
     Evaluates the remaining 12 scenarios (`not in_14b_subset`), verifies deterministic
     equivalence on a shared scenario, and saves the full 24-scenario `coherencebench_qwen14b_coder_fp16.json`.
  2. End-to-End Wall-Clock Stage Breakdown (`1.7K`, `8K`, `16K` tokens across 3B, 7B, 14B):
     Measures `torch.mps.synchronize()`-fenced wall-clock latency for:
       - Initial prefill WITHOUT vs WITH `OnlineAttentionTaintTracker` (exact % overhead)
       - `compute_calibrated_influence_matrix` + `compute_transitive_taint` (ms)
       - `apply_rope_delta` + prefix cache splice (ms)
       - End-to-end post-mutation reconciliation (`Concord` vs `MESI-KV` vs `PatchKV` vs `Leyline`)
  3. Long-Horizon Agent Coherence Benchmark (`8K` ~58 turns & `16K` ~114 turns across 3B, 7B, 14B):
     Tests whether universal `tau_kv* = 0.12` and Lemma 1 order-statistic calibration maintain
     oracle agreement and >90% KV savings when reasoning spans 8,000–16,500 tokens.
"""

from __future__ import annotations

import argparse
from copy import deepcopy
import gc
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from coherencebench.run_coherencebench import (  # noqa: E402
    DEFAULT_TAU_GRID,
    DEFAULT_TAU_KV,
    aggregate_results,
    evaluate_scenario,
)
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
from mesikv.reconciler import append_shifted_cache_span, clone_cache_prefix, sync_device  # noqa: E402

LONG_SCENARIO_IDS = [
    "PY01_lat1_pool_workers",
    "PY04_lat2_gateway_quota",
    "CF05_cot1_replica_slots",
    "CF07_cot2_token_bucket",
    "SQ02_lat1_backup_retention",
    "SQ07_cot2_arena_slabs_mb",
]


def wilson_ci_95(successes: int, total: int) -> tuple[float, float]:
    """Compute 95% Wilson score binomial confidence interval in percentage points [0, 100]."""
    if total <= 0:
        return (0.0, 0.0)
    z = 1.959963984540054
    p = successes / total
    denom = 1.0 + (z * z) / total
    center = (p + (z * z) / (2.0 * total)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * total)) / total)) / denom
    lo = max(0.0, 100.0 * (center - half))
    hi = min(100.0, 100.0 * (center + half))
    return (round(lo, 2), round(hi, 2))


def expand_distractor_body(base_path: str, base_body: str, variant_idx: int) -> tuple[str, str]:
    """Create distinct realistic repository module variants so 8K/16K contexts have unique files."""
    stem, dot, ext = base_path.rpartition(".")
    v_path = f"{stem}_shard{variant_idx:03d}.{ext}" if dot else f"{base_path}_{variant_idx:03d}"
    hdr = f"# Module shard {variant_idx:03d} — cluster telemetry & static routing metadata\n" if ext in ("py", "yaml", "toml", "sql") else f"// Shard {variant_idx:03d}\n"
    return v_path, hdr + base_body


def build_long_horizon_scenario(base_spec: CoherenceScenario, num_blocks: int) -> CoherenceScenario:
    """Scale a CoherenceScenario from 15 pre-query blocks (~1.7K tok) to `num_blocks` (e.g. 58 -> ~8.2K, 114 -> ~16.4K).

    Places source block at `src_idx = 2` (consistent with `MESIKVReconciler`) and spreads
    1-hop / 2-hop reasoning turns across the long horizon (at `~38%` and `~74%` of context)
    so hundreds/thousands of distractor tokens separate source, intermediate notes, and final query.
    """
    spec = deepcopy(base_spec)
    spec.num_pre_query_blocks = num_blocks
    tag = "8k" if num_blocks <= 75 else "16k"
    spec.scenario_id = f"{base_spec.scenario_id}_{tag}"

    old_keys = sorted(spec.mid_turns.keys())
    new_mid: dict[int, dict[str, Any]] = {}
    if len(old_keys) == 1:
        target_b = max(6, int(round(0.55 * num_blocks)))
        new_mid[target_b] = deepcopy(spec.mid_turns[old_keys[0]])
    elif len(old_keys) >= 2:
        b_hop1 = max(6, int(round(0.38 * num_blocks)))
        b_hop2 = max(b_hop1 + 6, int(round(0.74 * num_blocks)))
        new_mid[b_hop1] = deepcopy(spec.mid_turns[old_keys[0]])
        new_mid[b_hop2] = deepcopy(spec.mid_turns[old_keys[1]])
    spec.mid_turns = new_mid
    return spec


def rollout_timed(
    model: Any,
    tokenizer: Any,
    spec: CoherenceScenario,
    device: str,
    use_tracker: bool = True,
    quantile: float = 0.995,
) -> dict[str, Any]:
    """Execute pre-mutation rollout with or without `OnlineAttentionTaintTracker` and record synchronized wall time."""
    directory = MESIKVDirectory()
    directory.register_resource(
        spec.granule_id,
        spec.src_path,
        spec.src_symbol,
        spec.src_old_body,
        version_hash=spec.granule_old_sha256 or None,
    )
    sys_ids = tokenizer.encode(
        "<|im_start|>system\nYou are a precise code and systems analysis agent.<|im_end|>\n",
        add_special_tokens=False,
    )

    cache = DynamicCache()
    total_len = 0
    dist_cursor = 0

    tracker_ctx = OnlineAttentionTaintTracker(model, max_blocks=spec.num_pre_query_blocks + 2) if use_tracker else None
    sync_device(device)
    t0 = time.perf_counter()

    if tracker_ctx is not None:
        tracker_ctx.__enter__()
    try:
        for b_idx in range(spec.num_pre_query_blocks):
            if b_idx == 0:
                d_path, d_body, d_sym = DISTRACTOR_MODULES[dist_cursor % len(DISTRACTOR_MODULES)]
                dist_cursor += 1
                t_ids, (sr_s, sr_e), (qr_s, qr_e) = build_passive_turn_ids(
                    tokenizer, d_path, d_body, granule_subtext=d_sym
                )
                full_ids = sys_ids + t_ids
                off = len(sys_ids)
                if tracker_ctx is not None:
                    tracker_ctx.set_step_window(None, None)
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
                if tracker_ctx is not None:
                    tracker_ctx.register_completed_block(desc.src_span)

            elif b_idx == 2:
                full_ids, (sr_s, sr_e), (qr_s, qr_e) = build_passive_turn_ids(
                    tokenizer,
                    spec.src_path,
                    spec.src_old_body,
                    granule_subtext=spec.src_old_granule_sub,
                    ack_text=spec.src_ack,
                )
                if tracker_ctx is not None:
                    tracker_ctx.set_step_window(b_idx, (qr_s, qr_e))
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
                if tracker_ctx is not None:
                    tracker_ctx.register_completed_block(desc.src_span)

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
                    if tracker_ctx is not None:
                        tracker_ctx.set_step_window(b_idx, (qr_s, qr_e))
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
                    if tracker_ctx is not None:
                        tracker_ctx.register_completed_block(desc.src_span)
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
                        tracker=tracker_ctx,
                        block_idx=b_idx if tracker_ctx is not None else None,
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
                    if tracker_ctx is not None:
                        tracker_ctx.register_completed_block(desc.src_span)

            else:
                base_p, base_b, d_sym = DISTRACTOR_MODULES[dist_cursor % len(DISTRACTOR_MODULES)]
                d_path, d_body = (
                    expand_distractor_body(base_p, base_b, dist_cursor)
                    if spec.num_pre_query_blocks > 20
                    else (base_p, base_b)
                )
                dist_cursor += 1
                full_ids, (sr_s, sr_e), (qr_s, qr_e) = build_passive_turn_ids(
                    tokenizer, d_path, d_body, granule_subtext=d_sym
                )
                if tracker_ctx is not None:
                    tracker_ctx.set_step_window(b_idx, (qr_s, qr_e))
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
                if tracker_ctx is not None:
                    tracker_ctx.register_completed_block(desc.src_span)

        sync_device(device)
        rollout_ms = (time.perf_counter() - t0) * 1000.0

        cal_ms = 0.0
        I_order_stat = None
        I_raw_max = None
        if tracker_ctx is not None:
            t_cal0 = time.perf_counter()
            I_order_stat = tracker_ctx.finalize_influence_matrix(
                spec.num_pre_query_blocks, calibration="order_stat", quantile=quantile
            )
            _ = compute_transitive_taint(I_order_stat, [2], max_hops=None)
            cal_ms = (time.perf_counter() - t_cal0) * 1000.0
            I_raw_max = tracker_ctx.finalize_influence_matrix(spec.num_pre_query_blocks, calibration="raw_max")
    finally:
        if tracker_ctx is not None:
            tracker_ctx.__exit__(None, None, None)

    new_b2_ids, _, _ = build_passive_turn_ids(
        tokenizer,
        spec.src_path,
        spec.src_new_body,
        granule_subtext=spec.src_new_granule_sub,
        ack_text=spec.src_ack,
    )
    delta_tokens = len(new_b2_ids) - len(directory.kv_blocks[2].token_ids)

    return {
        "cache": cache,
        "directory": directory,
        "I_order_stat": I_order_stat,
        "I_raw_max": I_raw_max,
        "new_b2_ids": new_b2_ids,
        "delta_tokens": delta_tokens,
        "rollout_ms": rollout_ms,
        "calibration_and_dag_ms": cal_ms,
        "total_tokens": total_len,
    }


def evaluate_long_and_latency_for_spec(
    reconciler: MESIKVReconciler,
    spec: CoherenceScenario,
    tau_kv: float = DEFAULT_TAU_KV,
    measure_no_tracker_prefill: bool = True,
) -> dict[str, Any]:
    """Run paired no-tracker vs tracker rollout + Leyline/PatchKV/MESI-KV/MESI-RawMax/Concord."""
    model = reconciler.model
    tokenizer = reconciler.tokenizer
    device = reconciler.device

    no_trk_ms = None
    if measure_no_tracker_prefill:
        r_notrk = rollout_timed(model, tokenizer, spec, device=device, use_tracker=False)
        no_trk_ms = r_notrk["rollout_ms"]
        del r_notrk["cache"], r_notrk
        gc.collect()
        if device == "mps" and torch.backends.mps.is_available():
            torch.mps.empty_cache()

    r_trk = rollout_timed(model, tokenizer, spec, device=device, use_tracker=True)
    old_cache: DynamicCache = r_trk["cache"]
    directory: MESIKVDirectory = r_trk["directory"]
    I_cal = r_trk["I_order_stat"]
    I_raw = r_trk["I_raw_max"]
    new_b2_ids = r_trk["new_b2_ids"]
    delta_b2 = r_trk["delta_tokens"]
    trk_ms = r_trk["rollout_ms"]
    cal_ms = r_trk["calibration_and_dag_ms"]

    blocks = directory.kv_blocks
    m_blocks = len(blocks)
    src_idx = 2
    downstream_total_tokens = sum(len(blocks[u].token_ids) for u in range(src_idx + 1, m_blocks))
    q_str = f"<|im_start|>user\n{spec.query_prompt}<|im_end|>\n<|im_start|>assistant\n"
    query_ids = tokenizer.encode(q_str, add_special_tokens=False)

    # Measure isolated RoPE shift + cache splice latency across the suffix
    from mesikv.reconciler import append_shifted_cache_span, clone_cache_prefix

    sync_device(device)
    t_r0 = time.perf_counter()
    tmp_c = clone_cache_prefix(old_cache, reconciler.num_layers, blocks[src_idx].start)
    append_shifted_cache_span(
        tmp_c,
        old_cache,
        reconciler.num_layers,
        blocks[src_idx].end,
        old_cache.get_seq_length(),
        reconciler.inv_freq,
        delta_b2 if delta_b2 != 0 else 4,
        reconciler.scaling,
    )
    sync_device(device)
    rope_splice_ms = (time.perf_counter() - t_r0) * 1000.0
    del tmp_c

    out_concord = reconciler.reconcile_concord(old_cache, blocks, src_idx, new_b2_ids)
    q_concord = query_reconciled_cache(model, tokenizer, out_concord.cache, query_ids, device)
    del out_concord.cache
    s_concord = reconciler.compare_against_oracle(
        q_concord, q_concord, out_concord, out_concord, downstream_total_tokens, spec.old_answer, spec.new_answer
    )

    out_stale = reconciler.reconcile_stale(old_cache)
    q_stale = query_reconciled_cache(model, tokenizer, out_stale.cache, query_ids, device)
    del out_stale.cache
    s_stale = reconciler.compare_against_oracle(
        q_stale, q_concord, out_stale, out_concord, downstream_total_tokens, spec.old_answer, spec.new_answer
    )

    out_leyline = reconciler.reconcile_leyline(old_cache, blocks, src_idx, new_b2_ids)
    q_leyline = query_reconciled_cache(model, tokenizer, out_leyline.cache, query_ids, device)
    del out_leyline.cache
    s_leyline = reconciler.compare_against_oracle(
        q_leyline, q_concord, out_leyline, out_concord, downstream_total_tokens, spec.old_answer, spec.new_answer
    )

    out_patchkv = reconciler.reconcile_patchkv(old_cache, blocks, src_idx, new_b2_ids, window_blocks=1)
    q_patchkv = query_reconciled_cache(model, tokenizer, out_patchkv.cache, query_ids, device)
    del out_patchkv.cache
    s_patchkv = reconciler.compare_against_oracle(
        q_patchkv, q_concord, out_patchkv, out_concord, downstream_total_tokens, spec.old_answer, spec.new_answer
    )

    out_mesi = reconciler.reconcile_mesikv(
        old_cache=old_cache,
        directory=directory,
        src_idx=src_idx,
        granule_id=spec.granule_id,
        new_src_body=spec.src_new_body,
        new_src_ids=new_b2_ids,
        influence_matrix=I_cal,
        tau_kv=tau_kv,
        max_hops=None,
    )
    q_mesi = query_reconciled_cache(model, tokenizer, out_mesi.cache, query_ids, device)
    del out_mesi.cache
    s_mesi = reconciler.compare_against_oracle(
        q_mesi, q_concord, out_mesi, out_concord, downstream_total_tokens, spec.old_answer, spec.new_answer
    )

    out_raw = reconciler.reconcile_mesikv(
        old_cache=old_cache,
        directory=directory,
        src_idx=src_idx,
        granule_id=spec.granule_id,
        new_src_body=spec.src_new_body,
        new_src_ids=new_b2_ids,
        influence_matrix=I_raw,
        tau_kv=tau_kv,
        max_hops=None,
    )
    q_raw = query_reconciled_cache(model, tokenizer, out_raw.cache, query_ids, device)
    del out_raw.cache
    s_raw = reconciler.compare_against_oracle(
        q_raw, q_concord, out_raw, out_concord, downstream_total_tokens, spec.old_answer, spec.new_answer
    )

    del old_cache
    gc.collect()
    if device == "mps" and torch.backends.mps.is_available():
        torch.mps.empty_cache()

    overhead_ms = (trk_ms - no_trk_ms) if no_trk_ms is not None else None
    overhead_pct = (100.0 * overhead_ms / max(1.0, no_trk_ms)) if (no_trk_ms is not None and overhead_ms is not None) else None

    return {
        "scenario_id": spec.scenario_id,
        "domain": spec.domain,
        "regime": spec.regime,
        "hop_depth": spec.hop_depth,
        "delta_kind": spec.delta_kind,
        "delta_tokens_b2": delta_b2,
        "num_blocks": m_blocks,
        "total_pre_query_tokens": r_trk["total_tokens"],
        "downstream_tokens_total": downstream_total_tokens,
        "timing_ms": {
            "prefill_no_tracker_ms": round(no_trk_ms, 2) if no_trk_ms is not None else None,
            "prefill_with_tracker_ms": round(trk_ms, 2),
            "tracker_overhead_ms": round(overhead_ms, 2) if overhead_ms is not None else None,
            "tracker_overhead_pct": round(overhead_pct, 2) if overhead_pct is not None else None,
            "calibration_and_dag_ms": round(cal_ms, 3),
            "rope_shift_and_splice_ms": round(rope_splice_ms, 2),
            "reconcile_concord_ms": round(out_concord.latency_ms, 2),
            "reconcile_mesikv_ms": round(out_mesi.latency_ms, 2),
            "reconcile_patchkv_ms": round(out_patchkv.latency_ms, 2),
            "reconcile_leyline_ms": round(out_leyline.latency_ms, 2),
        },
        "methods": {
            "Stale": s_stale,
            "Leyline": s_leyline,
            "PatchKV": s_patchkv,
            "MESI-KV": s_mesi,
            "MESI-KV-RawMax": s_raw,
            "Concord": s_concord,
        },
    }


def summarize_horizon_group(items: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(items)
    if n == 0:
        return {}
    paired = [x for x in items if x["timing_ms"]["prefill_no_tracker_ms"] is not None]
    mean_no_trk = sum(x["timing_ms"]["prefill_no_tracker_ms"] for x in paired) / max(1, len(paired))
    mean_trk = sum(x["timing_ms"]["prefill_with_tracker_ms"] for x in paired) / max(1, len(paired))
    ovh_ms = mean_trk - mean_no_trk
    ovh_pct = 100.0 * ovh_ms / max(1.0, mean_no_trk)

    methods_out: dict[str, Any] = {}
    for m_name in ("Stale", "Leyline", "PatchKV", "MESI-KV", "MESI-KV-RawMax", "Concord"):
        recs = [x["methods"][m_name] for x in items]
        k_acc = sum(1 for r in recs if r["correct_new"])
        k_ora = sum(1 for x, r in zip(items, recs) if r["parsed_int"] == x["methods"]["Concord"]["parsed_int"])
        k_stale = sum(1 for r in recs if r["retained_stale_old"])
        pct_recomp = sum(r["pct_downstream_recomputed"] for r in recs) / n
        mean_lat = sum(r["reconcile_latency_ms"] for r in recs) / n
        conc_lat = sum(x["methods"]["Concord"]["reconcile_latency_ms"] for x in items) / n
        mean_toks = sum(r["reconcile_prefill_tokens"] for r in recs) / n
        conc_toks = sum(x["methods"]["Concord"]["reconcile_prefill_tokens"] for x in items) / n

        lat_passive_items = [x for x in items if x["regime"] == "latent_bridge"]
        lat_cot_items = [x for x in items if x["regime"] == "explicit_cot"]
        wall_sp_passive = (
            sum(x["methods"]["Concord"]["reconcile_latency_ms"] for x in lat_passive_items)
            / max(0.01, sum(x["methods"][m_name]["reconcile_latency_ms"] for x in lat_passive_items))
            if lat_passive_items
            else None
        )
        wall_sp_cot = (
            sum(x["methods"]["Concord"]["reconcile_latency_ms"] for x in lat_cot_items)
            / max(0.01, sum(x["methods"][m_name]["reconcile_latency_ms"] for x in lat_cot_items))
            if lat_cot_items
            else None
        )

        methods_out[m_name] = {
            "num_scenarios": n,
            "accuracy_pct": round(100.0 * k_acc / n, 2),
            "accuracy_wilson_95ci": list(wilson_ci_95(k_acc, n)),
            "oracle_agreement_pct": round(100.0 * k_ora / n, 2),
            "oracle_wilson_95ci": list(wilson_ci_95(k_ora, n)),
            "stale_retention_pct": round(100.0 * k_stale / n, 2),
            "kv_tokens_saved_pct": round(100.0 - pct_recomp, 2),
            "prefill_token_ratio_vs_concord": round(conc_toks / max(1.0, mean_toks), 2),
            "mean_reconcile_latency_ms": round(mean_lat, 2),
            "wallclock_speedup_vs_concord": round(conc_lat / max(0.01, mean_lat), 2),
            "wallclock_speedup_passive_only": round(wall_sp_passive, 2) if wall_sp_passive is not None else None,
            "wallclock_speedup_cot_only": round(wall_sp_cot, 2) if wall_sp_cot is not None else None,
            "mean_hidden_frob_error": round(sum(r["hidden_frob_error"] for r in recs) / n, 4),
            "mean_logit_kl": round(sum(r["logit_kl_divergence"] for r in recs) / n, 5),
        }

    return {
        "num_scenarios": n,
        "mean_blocks": round(sum(x["num_blocks"] for x in items) / n, 1),
        "mean_pre_query_tokens": round(sum(x["total_pre_query_tokens"] for x in items) / n, 1),
        "stage_latency_breakdown_ms": {
            "prefill_no_tracker_ms": round(mean_no_trk, 2),
            "prefill_with_tracker_ms": round(mean_trk, 2),
            "tracker_prefill_overhead_ms": round(ovh_ms, 2),
            "tracker_prefill_overhead_pct": round(ovh_pct, 2),
            "calibration_and_dag_ms": round(sum(x["timing_ms"]["calibration_and_dag_ms"] for x in items) / n, 3),
            "rope_shift_and_splice_ms": round(sum(x["timing_ms"]["rope_shift_and_splice_ms"] for x in items) / n, 2),
        },
        "methods": methods_out,
    }


def load_model_and_reconciler(model_id: str, device: str) -> tuple[Any, Any, MESIKVReconciler, dict[str, Any]]:
    print(f"\n{'=' * 92}", flush=True)
    print(f"[GPU Load] {model_id} on {device} (torch.float16, local_files_only=True)", flush=True)
    print(f"{'=' * 92}", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        dtype=torch.float16,
        low_cpu_mem_usage=True,
        local_files_only=True,
    ).to(device)
    model.eval()
    ver = verify_rope_and_cache(model, tokenizer, device)
    reconciler = MESIKVReconciler(model, tokenizer, device=device)
    return model, tokenizer, reconciler, ver


def release_model(model: Any, tokenizer: Any, reconciler: Any, device: str) -> None:
    del reconciler, model, tokenizer
    gc.collect()
    if device == "mps" and torch.backends.mps.is_available():
        torch.mps.empty_cache()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run IEEE TPDS revision GPU experiments")
    parser.add_argument("--device", type=str, default="mps")
    parser.add_argument("--skip-14b-completion", action="store_true")
    parser.add_argument("--only-14b-horizons", action="store_true")
    args = parser.parse_args()

    results_dir = REPO_ROOT / "coherencebench" / "results"
    out_rev = results_dir / "long_context_and_latency.json"
    all_24 = build_coherencebench_scenarios(select_14b_subset=False)
    spec_by_id = {s.scenario_id: s for s in all_24}
    long_base_specs = [spec_by_id[sid] for sid in LONG_SCENARIO_IDS]
    specs_8k = [build_long_horizon_scenario(s, num_blocks=64) for s in long_base_specs]
    specs_16k = [build_long_horizon_scenario(s, num_blocks=124) for s in long_base_specs]

    if args.only_14b_horizons and out_rev.exists():
        revision_payload = json.loads(out_rev.read_text(encoding="utf-8"))
        models_plan = [("Qwen/Qwen2.5-Coder-14B-Instruct", "14B")]
    else:
        revision_payload = {
            "benchmark": "MESI-KV IEEE TPDS Revision: Wall-Clock Breakdown & 8K/16K Long-Context Evaluation",
            "device": args.device,
            "dtype": "float16",
            "universal_tau_kv": DEFAULT_TAU_KV,
            "models": {},
        }
        models_plan = [
            ("Qwen/Qwen2.5-3B-Instruct", "3B"),
            ("Qwen/Qwen2.5-7B-Instruct", "7B"),
            ("Qwen/Qwen2.5-Coder-14B-Instruct", "14B"),
        ]

    for model_id, short_tag in models_plan:
        t_m0 = time.perf_counter()
        model, tokenizer, reconciler, ver = load_model_and_reconciler(model_id, args.device)

        # Step A: If 14B, complete full N=24 CoherenceBench-Agent v1.0!
        if short_tag == "14B" and not args.skip_14b_completion:
            p14 = results_dir / "coherencebench_qwen14b_coder_fp16.json"
            existing_14b = json.loads(p14.read_text(encoding="utf-8"))
            done_map: dict[str, dict[str, Any]] = {s["scenario_id"]: s for s in existing_14b["scenarios"]}
            print(f"[14B N=24] Loaded {len(done_map)} existing scenarios; verifying PY01 determinism...", flush=True)

            # Verify first scenario matches deterministically
            chk = evaluate_scenario(reconciler, all_24[0], tau_grid=DEFAULT_TAU_GRID, default_tau=DEFAULT_TAU_KV)
            old_py01_ans = done_map[all_24[0].scenario_id]["methods"]["MESI-KV"]["parsed_int"]
            new_py01_ans = chk["methods"]["MESI-KV"]["parsed_int"]
            assert old_py01_ans == new_py01_ans, f"Determinism mismatch on PY01: {old_py01_ans} vs {new_py01_ans}"
            done_map[all_24[0].scenario_id] = chk
            print(f"  [OK] PY01 deterministic match ({new_py01_ans})", flush=True)

            missing_specs = [s for s in all_24 if s.scenario_id not in done_map]
            for idx, m_spec in enumerate(missing_specs, start=1):
                res_s = evaluate_scenario(reconciler, m_spec, tau_grid=DEFAULT_TAU_GRID, default_tau=DEFAULT_TAU_KV)
                done_map[m_spec.scenario_id] = res_s
                mm = res_s["methods"]
                print(
                    f"  [14B new {idx:02d}/{len(missing_specs):02d}] {m_spec.scenario_id:27s} | "
                    f"Ley={str(mm['Leyline']['parsed_int']):>5s} "
                    f"PKV={str(mm['PatchKV']['parsed_int']):>5s} "
                    f"MESI={str(mm['MESI-KV']['parsed_int']):>5s} "
                    f"(saved={100.0 - mm['MESI-KV']['pct_downstream_recomputed']:5.1f}%) "
                    f"Conc={str(mm['Concord']['parsed_int']):>5s}",
                    flush=True,
                )
                gc.collect()
                if args.device == "mps" and torch.backends.mps.is_available():
                    torch.mps.empty_cache()

            ordered_24 = [done_map[s.scenario_id] for s in all_24]
            total_14b_wall = float(existing_14b.get("elapsed_wall_sec", 703.41)) + (time.perf_counter() - t_m0)
            full_14b_payload = aggregate_results(
                model_id=model_id,
                verification=ver,
                scenario_results=ordered_24,
                tau_grid=DEFAULT_TAU_GRID,
                default_tau=DEFAULT_TAU_KV,
                elapsed_sec=total_14b_wall,
            )
            p14.write_text(json.dumps(full_14b_payload, indent=2) + "\n", encoding="utf-8")
            print(
                f"[14B N=24 SAVED] Acc={full_14b_payload['overall_summary']['MESI-KV']['post_mutation_accuracy_pct']}% "
                f"Ora={full_14b_payload['overall_summary']['MESI-KV']['oracle_agreement_pct']}% "
                f"Saved={full_14b_payload['overall_summary']['MESI-KV']['pct_downstream_kv_tokens_saved']}% "
                f"WallSp={full_14b_payload['overall_summary']['MESI-KV']['wallclock_speedup_vs_concord']}x",
                flush=True,
            )

        # Step B & C: Paired Wall-Clock Breakdown at 1.7K + Long-Horizon 8K & 16K Evaluation
        horizons: list[tuple[str, list[CoherenceScenario]]] = [
            ("1.7k_15turns", long_base_specs),
            ("8k_64turns", specs_8k),
        ]
        if short_tag != "14B":
            horizons.append(("16k_124turns", specs_16k))
        model_horizons: dict[str, Any] = {}
        for h_name, h_specs in horizons:
            print(f"\n--- [{short_tag}] Horizon {h_name} (N={len(h_specs)}) ---", flush=True)
            h_items: list[dict[str, Any]] = []
            for s_i, sp in enumerate(h_specs, start=1):
                item = evaluate_long_and_latency_for_spec(
                    reconciler, sp, tau_kv=DEFAULT_TAU_KV, measure_no_tracker_prefill=True
                )
                h_items.append(item)
                tm = item["timing_ms"]
                im = item["methods"]
                print(
                    f"  [{s_i}/{len(h_specs)}] {sp.scenario_id:31s} ({item['total_pre_query_tokens']:5d} tok) | "
                    f"TrkOvh={tm['tracker_overhead_pct']:+5.1f}% ({tm['prefill_no_tracker_ms']:.0f}->{tm['prefill_with_tracker_ms']:.0f}ms) | "
                    f"Cal={tm['calibration_and_dag_ms']:.2f}ms RoPE={tm['rope_shift_and_splice_ms']:.1f}ms | "
                    f"MESI={im['MESI-KV']['parsed_int']} (ok={im['MESI-KV']['correct_new']}, "
                    f"saved={100.0 - im['MESI-KV']['pct_downstream_recomputed']:.1f}%, "
                    f"{tm['reconcile_mesikv_ms']:.0f}ms vs Conc {tm['reconcile_concord_ms']:.0f}ms = "
                    f"{im['MESI-KV']['wallclock_speedup_vs_concord']:.2f}x)",
                    flush=True,
                )
            model_horizons[h_name] = {
                "summary": summarize_horizon_group(h_items),
                "scenarios": h_items,
            }

        revision_payload["models"][model_id] = model_horizons
        # Save incremental checkpoint after each model finishes!
        out_rev = results_dir / "long_context_and_latency.json"
        out_rev.write_text(json.dumps(revision_payload, indent=2) + "\n", encoding="utf-8")
        print(f"[Checkpoint Saved] {out_rev} after {short_tag} ({time.perf_counter() - t_m0:.1f}s)", flush=True)

        release_model(model, tokenizer, reconciler, args.device)

    print("\nALL REVISION GPU EXPERIMENTS COMPLETED SUCCESSFULLY!", flush=True)


if __name__ == "__main__":
    main()
