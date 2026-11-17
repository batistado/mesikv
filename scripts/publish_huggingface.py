#!/usr/bin/env python3
"""
Build & Publish MESI-KV Hugging Face Suite (`batistado` Namespace)
=================================================================
Publishes three interlinked, archival Hugging Face Hub repositories:

  1. Dataset : `https://huggingface.co/datasets/batistado/CoherenceBench-Agent`
       5 Dataset-Viewer configs (`trajectories`, `tasks`, `block_taint_dag`,
       `tau_pareto`, `multi_agent_leases`) + raw JSON telemetry + figures.
  2. Space   : `https://huggingface.co/spaces/batistado/MESI-KV-Explorer`
       Always-on, zero-cold-start Static HTML5 Interactive Explorer (`sdk: static`)
       featuring an interactive `tau_kv` Pareto & Theorem 1 chart, a 24-scenario
       16-turn Block Attention-Taint DAG & RoPE Splice inspector, and a 4-state
       `{S, M, T, I}` + `TC-CAS-Fill` multi-agent coherence simulator.
  3. Hub Repo: `https://huggingface.co/batistado/MESI-KV`
       Zero-training `mesikv` coherence directory, order-statistic taint tracker,
       relative RoPE splicer, and `vLLM`/`LMCache` connector package.
"""

from __future__ import annotations

import glob
import json
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List

from huggingface_hub import HfApi

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from coherencebench.scenarios import build_coherencebench_scenarios


def _write_jsonl(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def _load_cb_runs() -> List[Dict[str, Any]]:
    pattern = str(REPO_ROOT / "coherencebench" / "results" / "coherencebench_*.json")
    runs: List[Dict[str, Any]] = []
    for jf in sorted(glob.glob(pattern)):
        with open(jf, "r", encoding="utf-8") as f:
            data = json.load(f)
        data["_stem"] = Path(jf).stem
        runs.append(data)
    if not runs:
        raise FileNotFoundError(f"No CoherenceBench result JSONs found matching {pattern}")
    return runs


def build_dataset_staging(stage_dir: Path, username: str) -> Dict[str, Any]:
    """Populates `stage_dir` with HF Dataset-Viewer configs, raw JSONs, figures, and Dataset Card."""
    scenarios = build_coherencebench_scenarios(select_14b_subset=False)
    task_rows: List[Dict[str, Any]] = []
    for idx, sc in enumerate(scenarios):
        task_rows.append(
            {
                "scenario_index": idx,
                "scenario_id": sc.scenario_id,
                "domain": sc.domain,
                "regime": sc.regime,
                "hop_depth": int(sc.hop_depth),
                "delta_kind": sc.delta_kind,
                "in_14b_subset": bool(sc.in_14b_subset),
                "granule_id": sc.granule_id,
                "src_path": sc.src_path,
                "src_symbol": sc.src_symbol,
                "src_old_body": sc.src_old_body,
                "src_new_body": sc.src_new_body,
                "src_old_granule_sub": sc.src_old_granule_sub,
                "src_new_granule_sub": sc.src_new_granule_sub,
                "granule_old_sha256": sc.granule_old_sha256,
                "granule_new_sha256": sc.granule_new_sha256,
                "query_prompt": sc.query_prompt,
                "old_answer": int(sc.old_answer),
                "new_answer": int(sc.new_answer),
                "num_pre_query_blocks": int(sc.num_pre_query_blocks),
                "mid_turns_json": json.dumps(sc.mid_turns, ensure_ascii=False),
            }
        )
    _write_jsonl(stage_dir / "data" / "tasks" / "train.jsonl", task_rows)

    runs = _load_cb_runs()
    traj_rows: List[Dict[str, Any]] = []
    block_rows: List[Dict[str, Any]] = []
    pareto_rows: List[Dict[str, Any]] = []
    model_summaries: List[Dict[str, Any]] = []

    for run in runs:
        run_name = str(run["_stem"])
        model_id = str(run["model_id"])
        dtype_str = str(run["dtype"])
        model_summaries.append(
            {
                "run_name": run_name,
                "model_id": model_id,
                "num_scenarios": int(run["num_scenarios"]),
                "mean_pre_query_tokens": float(run["mean_pre_query_tokens"]),
                "default_tau_kv": float(run["default_tau_kv"]),
                "overall_summary": run["overall_summary"],
            }
        )

        for sc in run.get("scenarios", []):
            sid = str(sc["scenario_id"])
            dom = str(sc["domain"])
            reg = str(sc["regime"])
            hd = int(sc["hop_depth"])
            dk = str(sc["delta_kind"])
            dtok = int(sc["delta_tokens_b2"])
            tot_tok = int(sc["total_pre_query_tokens"])
            down_tok = int(sc["downstream_tokens_total"])

            for method_name, m in sc.get("methods", {}).items():
                traj_rows.append(
                    {
                        "run_name": run_name,
                        "model_id": model_id,
                        "dtype": dtype_str,
                        "scenario_id": sid,
                        "domain": dom,
                        "regime": reg,
                        "hop_depth": hd,
                        "delta_kind": dk,
                        "delta_tokens_b2": dtok,
                        "total_pre_query_tokens": tot_tok,
                        "downstream_tokens_total": down_tok,
                        "ground_truth_old": int(sc["ground_truth_old"]),
                        "ground_truth_new": int(sc["ground_truth_new"]),
                        "method": str(method_name),
                        "variant": str(m.get("variant", method_name)),
                        "tau_kv": float(m.get("tau_kv", run["default_tau_kv"]))
                        if m.get("tau_kv") is not None
                        else -1.0,
                        "answer_text": str(m.get("answer_text", "")),
                        "parsed_int": int(m["parsed_int"]) if m.get("parsed_int") is not None else -1,
                        "correct_new": bool(m["correct_new"]),
                        "retained_stale_old": bool(m["retained_stale_old"]),
                        "downstream_tokens_recomputed": int(m["downstream_tokens_recomputed"]),
                        "pct_downstream_recomputed": float(m["pct_downstream_recomputed"]),
                        "reconcile_prefill_tokens": int(m["reconcile_prefill_tokens"]),
                        "token_speedup_vs_concord": float(m["token_speedup_vs_concord"]),
                        "reconcile_latency_ms": float(m["reconcile_latency_ms"]),
                        "wallclock_speedup_vs_concord": float(m["wallclock_speedup_vs_concord"]),
                        "hidden_frob_error": float(m["hidden_frob_error"]),
                        "last_token_l2_error": float(m["last_token_l2_error"]),
                        "last_token_rel_l2": float(m["last_token_rel_l2"]),
                        "logit_kl_divergence": float(m["logit_kl_divergence"]),
                        "recomputed_block_indices_json": json.dumps(m.get("recomputed_block_indices", [])),
                    }
                )

            for b in sc.get("block_telemetry", []):
                block_rows.append(
                    {
                        "run_name": run_name,
                        "model_id": model_id,
                        "scenario_id": sid,
                        "domain": dom,
                        "regime": reg,
                        "hop_depth": hd,
                        "block_idx": int(b["block_idx"]),
                        "block_name": str(b["name"]),
                        "role_type": str(b["role_type"]),
                        "num_tokens": int(b["num_tokens"]),
                        "order_stat_direct_from_src": float(b["order_stat_direct_from_src"]),
                        "order_stat_transitive_taint": float(b["order_stat_transitive_taint"]),
                        "order_stat_1hop_taint": float(b["order_stat_1hop_taint"]),
                        "raw_max_transitive_taint": float(b["raw_max_transitive_taint"]),
                        "initial_generated_note": str(b.get("initial_generated_note") or ""),
                    }
                )

        for cal_mode, key in [
            ("order_stat", "tau_kv_pareto_order_stat"),
            ("raw_max", "tau_kv_pareto_raw_max"),
        ]:
            for prow in run.get(key, []):
                pareto_rows.append(
                    {
                        "run_name": run_name,
                        "model_id": model_id,
                        "dtype": dtype_str,
                        "calibration_mode": cal_mode,
                        "tau_kv": float(prow["tau_kv"]),
                        "num_scenarios": int(prow["num_scenarios"]),
                        "post_mutation_accuracy_pct": float(prow["post_mutation_accuracy_pct"]),
                        "oracle_agreement_pct": float(prow["oracle_agreement_pct"]),
                        "stale_retention_rate_pct": float(prow["stale_retention_rate_pct"]),
                        "pct_downstream_kv_tokens_recomputed": float(prow["pct_downstream_kv_tokens_recomputed"]),
                        "pct_downstream_kv_tokens_saved": float(prow["pct_downstream_kv_tokens_saved"]),
                        "mean_reconcile_prefill_tokens": float(prow["mean_reconcile_prefill_tokens"]),
                        "effective_prefill_token_speedup_vs_concord": float(
                            prow["effective_prefill_token_speedup_vs_concord"]
                        ),
                        "mean_reconcile_latency_ms": float(prow["mean_reconcile_latency_ms"]),
                        "wallclock_speedup_vs_concord": float(prow["wallclock_speedup_vs_concord"]),
                        "mean_hidden_frob_error": float(prow["mean_hidden_frob_error"]),
                        "mean_last_token_l2_error": float(prow["mean_last_token_l2_error"]),
                        "mean_last_token_rel_l2": float(prow["mean_last_token_rel_l2"]),
                        "mean_logit_kl_divergence": float(prow["mean_logit_kl_divergence"]),
                    }
                )

    _write_jsonl(stage_dir / "data" / "trajectories" / "train.jsonl", traj_rows)
    _write_jsonl(stage_dir / "data" / "block_taint_dag" / "train.jsonl", block_rows)
    _write_jsonl(stage_dir / "data" / "tau_pareto" / "train.jsonl", pareto_rows)

    ma_path = REPO_ROOT / "benchmarks" / "results" / "multi_agent_mesi_bench.json"
    ma_data = json.loads(ma_path.read_text(encoding="utf-8"))
    ma_rows: List[Dict[str, Any]] = []
    for p_key, by_mode in ma_data["results_by_concurrency"].items():
        for mode_name, entry in by_mode.items():
            lat = entry["directory_latency_us"]
            cnt = entry["raw_counters"]
            ma_rows.append(
                {
                    "concurrency_label": str(p_key),
                    "concurrency_agents": int(entry["concurrency_agents"]),
                    "mode": str(mode_name),
                    "num_operations": int(entry["num_operations"]),
                    "wall_time_ms": float(entry["wall_time_ms"]),
                    "throughput_ops_per_sec": float(entry["throughput_ops_per_sec"]),
                    "stale_semantic_tool_cache_hit_rate_pct": float(entry["stale_semantic_tool_cache_hit_rate_pct"]),
                    "stale_kv_pool_hit_rate_pct": float(entry["stale_kv_pool_hit_rate_pct"]),
                    "silent_tainted_action_commit_rate_pct": float(entry["silent_tainted_action_commit_rate_pct"]),
                    "false_positive_collateral_kv_eviction_rate_pct": float(
                        entry["false_positive_collateral_kv_eviction_rate_pct"]
                    ),
                    "false_blocked_clean_commit_rate_pct": float(entry["false_blocked_clean_commit_rate_pct"]),
                    "read_lease_p50_us": float(lat["read_lease_p50_us"]),
                    "read_lease_p99_us": float(lat["read_lease_p99_us"]),
                    "write_invalidate_p50_us": float(lat["write_invalidate_p50_us"]),
                    "write_invalidate_p99_us": float(lat["write_invalidate_p99_us"]),
                    "commit_validate_p50_us": float(lat["commit_validate_p50_us"]),
                    "commit_validate_p99_us": float(lat["commit_validate_p99_us"]),
                    "python_ast_scan_p50_us": float(lat["python_ast_scan_p50_us"]),
                    "sqlite_trigger_update_p50_us": float(lat["sqlite_trigger_update_p50_us"]),
                    "tool_cache_hits": int(cnt["tool_cache_hits"]),
                    "stale_tool_cache_hits": int(cnt["stale_tool_cache_hits"]),
                    "collateral_sibling_blocks_exposed": int(cnt["collateral_sibling_blocks_exposed"]),
                    "collateral_sibling_blocks_evicted": int(cnt["collateral_sibling_blocks_evicted"]),
                }
            )
    _write_jsonl(stage_dir / "data" / "multi_agent_leases" / "train.jsonl", ma_rows)

    lc_path = REPO_ROOT / "coherencebench" / "results" / "long_context_and_latency.json"
    lc_rows: List[Dict[str, Any]] = []
    if lc_path.exists():
        lc_data = json.loads(lc_path.read_text(encoding="utf-8"))
        for mid, m_horiz in lc_data.get("models", {}).items():
            for hk, hv in m_horiz.items():
                sm = hv["summary"]
                st = sm["stage_latency_breakdown_ms"]
                for m_name, mv in sm["methods"].items():
                    lc_rows.append(
                        {
                            "model_id": str(mid),
                            "horizon": str(hk),
                            "num_scenarios": int(sm["num_scenarios"]),
                            "mean_blocks": float(sm["mean_blocks"]),
                            "mean_pre_query_tokens": float(sm["mean_pre_query_tokens"]),
                            "tracker_prefill_overhead_pct": float(st["tracker_prefill_overhead_pct"]),
                            "calibration_and_dag_ms": float(st["calibration_and_dag_ms"]),
                            "rope_shift_and_splice_ms": float(st["rope_shift_and_splice_ms"]),
                            "method": str(m_name),
                            "accuracy_pct": float(mv["accuracy_pct"]),
                            "oracle_agreement_pct": float(mv["oracle_agreement_pct"]),
                            "kv_tokens_saved_pct": float(mv["kv_tokens_saved_pct"]),
                            "prefill_token_ratio_vs_concord": float(mv["prefill_token_ratio_vs_concord"]),
                            "mean_reconcile_latency_ms": float(mv["mean_reconcile_latency_ms"]),
                            "wallclock_speedup_vs_concord": float(mv["wallclock_speedup_vs_concord"]),
                        }
                    )
        if lc_rows:
            _write_jsonl(stage_dir / "data" / "long_horizon_scaling" / "train.jsonl", lc_rows)

    raw_dir = stage_dir / "raw_telemetry"
    raw_dir.mkdir(parents=True, exist_ok=True)
    for src in (
        list((REPO_ROOT / "coherencebench" / "results").glob("*.json"))
        + list((REPO_ROOT / "benchmarks" / "results").glob("*.json"))
        + list((REPO_ROOT / "pilot" / "results").glob("*.json"))
        + list((REPO_ROOT / "paper" / "results").glob("*.json"))
    ):
        shutil.copy2(src, raw_dir / src.name)

    fig_dir = stage_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    for asset in list((REPO_ROOT / "paper" / "figures").glob("*.png")) + list(
        (REPO_ROOT / "paper" / "figures").glob("*.pdf")
    ):
        shutil.copy2(asset, fig_dir / asset.name)

    summary_lines = []
    for ms in model_summaries:
        ov = ms["overall_summary"]
        mk = ov["MESI-KV"]
        pk = ov["PatchKV"]
        ll = ov["Leyline"]
        summary_lines.append(
            f"| `{ms['model_id']}` (`N={ms['num_scenarios']}`) | "
            f"{ll['oracle_agreement_pct']:.2f}% | {pk['oracle_agreement_pct']:.2f}% | "
            f"**{mk['oracle_agreement_pct']:.2f}%** | **{mk['pct_downstream_kv_tokens_saved']:.2f}%** "
            f"(`{mk['effective_prefill_token_speedup_vs_concord']:.2f}x` tok / `{mk['wallclock_speedup_vs_concord']:.2f}x` wall) |"
        )
    summary_table_md = "\n".join(summary_lines)

    lh_cfg_yaml = (
        "  - config_name: long_horizon_scaling\n"
        "    data_files:\n"
        "      - split: train\n"
        "        path: data/long_horizon_scaling/train.jsonl\n"
        if lc_rows
        else ""
    )

    dataset_card = f"""---
license: apache-2.0
pretty_name: "CoherenceBench-Agent: Multi-Turn Mutable-Workspace KV-Cache Coherence Benchmark"
task_categories:
  - question-answering
  - text-generation
language:
  - en
tags:
  - kv-cache
  - cache-coherence
  - llm-agents
  - vllm
  - lmcache
  - rope
  - surgical-invalidation
size_categories:
  - n<10K
models:
  - Qwen/Qwen2.5-3B-Instruct
  - Qwen/Qwen2.5-7B-Instruct
  - Qwen/Qwen2.5-Coder-14B-Instruct
configs:
  - config_name: trajectories
    default: true
    data_files:
      - split: train
        path: data/trajectories/train.jsonl
  - config_name: tasks
    data_files:
      - split: train
        path: data/tasks/train.jsonl
  - config_name: block_taint_dag
    data_files:
      - split: train
        path: data/block_taint_dag/train.jsonl
  - config_name: tau_pareto
    data_files:
      - split: train
        path: data/tau_pareto/train.jsonl
  - config_name: multi_agent_leases
    data_files:
      - split: train
        path: data/multi_agent_leases/train.jsonl
{lh_cfg_yaml}---

# CoherenceBench-Agent v1.0

**Official Benchmark Suite & Multi-Model Hardware Telemetry for [`MESI-KV`](https://github.com/batistado/mesikv)**  
*Interactive Explorer Space:* [`https://huggingface.co/spaces/{username}/MESI-KV-Explorer`](https://huggingface.co/spaces/{username}/MESI-KV-Explorer) | *Hub System Repo:* [`https://huggingface.co/{username}/MESI-KV`](https://huggingface.co/{username}/MESI-KV) | *GitHub:* [`https://github.com/batistado/mesikv`](https://github.com/batistado/mesikv)

`CoherenceBench-Agent` evaluates cross-layer KV-cache and semantic tool-cache coherence when external workspaces mutate mid-trajectory across **24 full-factorial 15–16-turn agent scenarios** (plus **8.5K and 16.5K long-horizon extensions**) spanning **Python AST modules**, **Microservice Config manifests**, and **Live SQLite operational tables with row-version triggers**, covering **1-hop and 2-hop transitive chains**, **Latent Symbol-Bridge vs. Explicit CoT Scratchpads**, and **Same-Length (`Delta = 0`) vs. Variable-Length (`Delta != 0`) RoPE mutations**.

![Architecture Overview](figures/fig1_architecture_overview.png)

## Verified Headline Summary (`tau_kv = 0.12`, Order-Statistic Calibrated)

| Model | `Leyline` Oracle Match | `PatchKV` Oracle Match | **`MESI-KV` Oracle Match** | **`MESI-KV` Downstream KV Saved (Tok / Wall)** |
| :--- | ---: | ---: | ---: | ---: |
{summary_table_md}

## Load Any Dataset Subset via `datasets`

```python
from datasets import load_dataset

# 1. Per-scenario x per-method accuracy, KV savings, Frobenius drift, and KL divergence
trajectories = load_dataset("{username}/CoherenceBench-Agent", "trajectories", split="train")

# 2. 24 full-factorial mutable-workspace tasks + ground-truth pre/post-mutation answers
tasks = load_dataset("{username}/CoherenceBench-Agent", "tasks", split="train")

# 3. Turn-by-turn direct & transitive attention-taint DAG profiles
taint = load_dataset("{username}/CoherenceBench-Agent", "block_taint_dag", split="train")

# 4. Accuracy-vs-KV-savings Pareto curves (Order-Stat calibrated vs. Raw Max)
pareto = load_dataset("{username}/CoherenceBench-Agent", "tau_pareto", split="train")

# 5. Concurrent multi-agent (P=1,2,4,8) lease safety, collateral isolation & us latency
leases = load_dataset("{username}/CoherenceBench-Agent", "multi_agent_leases", split="train")
```

## Preprint & Artifacts

- **Manuscript Preprint (12-page IEEE TPDS PDF):** [`paper/MESI-KV_IEEE_TPDS_Preprint.pdf`](paper/MESI-KV_IEEE_TPDS_Preprint.pdf)
- **System & Proofs Hub:** [`{username}/MESI-KV`](https://huggingface.co/{username}/MESI-KV)
- **Interactive Explorer:** [`{username}/MESI-KV-Explorer`](https://huggingface.co/spaces/{username}/MESI-KV-Explorer)
- **Source Code:** [`github.com/batistado/mesikv`](https://github.com/batistado/mesikv)

## Citation

```bibtex
@article{{syed2026mesikv,
  title   = {{{{MESI-KV}}: Cross-Layer Directory Coherence and Attention-Taint-Bounded Invalidation Across Mutable Workspaces, Semantic Tool Caches, and Disaggregated {{KV}} Pools}},
  author  = {{Syed, Mohammed Kamran and Rentala, Anudeep and Rahul, Somesh and Pai, Raghuram Malpe and Dara, Krishna Suman}},
  journal = {{IEEE Transactions on Parallel and Distributed Systems (TPDS)}},
  year    = {{2026}},
  url     = {{https://github.com/batistado/mesikv}}
}}
```
"""
    (stage_dir / "README.md").write_text(dataset_card, encoding="utf-8")

    pdf_src = REPO_ROOT / "paper" / "main.pdf"
    if pdf_src.exists():
        paper_dst = stage_dir / "paper"
        paper_dst.mkdir(parents=True, exist_ok=True)
        shutil.copy2(pdf_src, paper_dst / "MESI-KV_IEEE_TPDS_Preprint.pdf")

    return {
        "tasks": task_rows,
        "trajectories": traj_rows,
        "block_taint_dag": block_rows,
        "tau_pareto": pareto_rows,
        "multi_agent_leases": ma_rows,
        "model_summaries": model_summaries,
        "runs": runs,
        "multi_agent_raw": ma_data,
    }


def build_static_space_staging(space_dir: Path, bundles: Dict[str, Any], username: str) -> None:
    """Builds an instant-load Static HTML5 Space (`sdk: static`) with interactive telemetry."""
    space_dir.mkdir(parents=True, exist_ok=True)
    for png in (REPO_ROOT / "paper" / "figures").glob("*.png"):
        shutil.copy2(png, space_dir / png.name)

    pdf_src = REPO_ROOT / "paper" / "main.pdf"
    if pdf_src.exists():
        shutil.copy2(pdf_src, space_dir / "MESI-KV_IEEE_TPDS_Preprint.pdf")

    space_readme = f"""---
title: MESI-KV & CoherenceBench-Agent Explorer
emoji: 🧭
colorFrom: indigo
colorTo: green
sdk: static
pinned: true
license: apache-2.0
datasets:
  - {username}/CoherenceBench-Agent
models:
  - Qwen/Qwen2.5-3B-Instruct
  - Qwen/Qwen2.5-7B-Instruct
  - Qwen/Qwen2.5-Coder-14B-Instruct
short_description: Attention-taint-bounded KV cache coherence explorer
---

# MESI-KV & CoherenceBench-Agent Interactive Explorer

Always-on interactive explorer for **[MESI-KV](https://github.com/batistado/mesikv)**, **[IEEE TPDS Preprint (PDF)](MESI-KV_IEEE_TPDS_Preprint.pdf)**, and **[CoherenceBench-Agent](https://huggingface.co/datasets/{username}/CoherenceBench-Agent)**.
"""
    (space_dir / "README.md").write_text(space_readme, encoding="utf-8")

    # Compact per-scenario payload for interactive inspector
    compact_scenarios: Dict[str, List[Dict[str, Any]]] = {}
    for run in bundles["runs"]:
        mid = str(run["model_id"])
        sc_list = []
        for sc in run["scenarios"]:
            sc_list.append(
                {
                    "id": sc["scenario_id"],
                    "domain": sc["domain"],
                    "regime": sc["regime"],
                    "hop": sc["hop_depth"],
                    "delta": sc["delta_kind"],
                    "dtok": sc["delta_tokens_b2"],
                    "gt_old": sc["ground_truth_old"],
                    "gt_new": sc["ground_truth_new"],
                    "blocks": [
                        {
                            "idx": b["block_idx"],
                            "name": b["name"],
                            "role": b["role_type"],
                            "tok": b["num_tokens"],
                            "os_t": round(float(b["order_stat_transitive_taint"]), 4),
                            "os_1": round(float(b["order_stat_1hop_taint"]), 4),
                            "raw_t": round(float(b["raw_max_transitive_taint"]), 4),
                        }
                        for b in sc["block_telemetry"]
                    ],
                    "methods": {
                        mk: {
                            "ans": mv["answer_text"],
                            "ok": mv["correct_new"],
                            "stale": mv["retained_stale_old"],
                            "recomp_pct": round(float(mv["pct_downstream_recomputed"]), 1),
                            "frob": round(float(mv["hidden_frob_error"]), 2),
                        }
                        for mk, mv in sc["methods"].items()
                    },
                }
            )
        compact_scenarios[mid] = sc_list

    embedded_json = json.dumps(
        {
            "models": bundles["model_summaries"],
            "pareto": bundles["tau_pareto"],
            "scenarios": compact_scenarios,
            "multi_agent": bundles["multi_agent_leases"],
            "wire_overhead": bundles["multi_agent_raw"]["wire_header_memory_overhead"],
        },
        ensure_ascii=False,
    )

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>MESI-KV &amp; CoherenceBench-Agent Explorer</title>
<style>
  :root {{
    --bg: #0b1120; --card: #151e32; --border: #2b3854;
    --fg: #f8fafc; --muted: #94a3b8; --accent: #38bdf8; --green: #10b981; --orange: #f59e0b; --red: #ef4444; --purple: #c084fc;
  }}
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: var(--bg); color: var(--fg); line-height: 1.5; }}
  .wrap {{ max-width: 1200px; margin: 0 auto; padding: 24px 20px 60px; }}
  .hero {{ background: linear-gradient(135deg, #16223a 0%, #0b1120 100%); border: 1px solid var(--border); border-radius: 14px; padding: 24px 28px; margin-bottom: 20px; }}
  h1 {{ margin: 0 0 8px; font-size: 1.62rem; letter-spacing: -0.02em; }}
  .sub {{ color: var(--muted); font-size: 0.95rem; margin-bottom: 14px; }}
  .links a {{ display: inline-block; margin-right: 10px; margin-bottom: 6px; padding: 6px 12px; border-radius: 8px; background: #0a101d; border: 1px solid var(--border); color: var(--accent); text-decoration: none; font-size: 0.85rem; font-weight: 600; }}
  .links a:hover {{ border-color: var(--accent); }}
  .tabs {{ display: flex; gap: 8px; margin-bottom: 18px; flex-wrap: wrap; }}
  .tab-btn {{ padding: 10px 16px; border-radius: 9px; border: 1px solid var(--border); background: var(--card); color: var(--muted); cursor: pointer; font-weight: 600; font-size: 0.9rem; }}
  .tab-btn.active {{ background: var(--accent); color: #082f49; border-color: var(--accent); }}
  .panel {{ display: none; background: var(--card); border: 1px solid var(--border); border-radius: 14px; padding: 22px; }}
  .panel.active {{ display: block; }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 14px; margin-bottom: 18px; }}
  label {{ display: block; font-size: 0.82rem; color: var(--muted); margin-bottom: 5px; font-weight: 600; }}
  select, input[type=range] {{ width: 100%; }}
  select {{ background: #0b1120; color: var(--fg); border: 1px solid var(--border); padding: 8px 10px; border-radius: 8px; font-size: 0.9rem; }}
  .kpis {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(190px, 1fr)); gap: 12px; margin: 16px 0; }}
  .kpi {{ background: #0b1120; border: 1px solid var(--border); border-radius: 10px; padding: 13px; }}
  .kpi .v {{ font-size: 1.32rem; font-weight: 700; color: var(--green); }}
  .kpi .k {{ font-size: 0.76rem; color: var(--muted); text-transform: uppercase; letter-spacing: 0.04em; }}
  .two-col {{ display: grid; grid-template-columns: 1fr 1fr; gap: 16px; }}
  @media (max-width: 820px) {{ .two-col {{ grid-template-columns: 1fr; }} }}
  svg {{ width: 100%; height: auto; background: #0a101d; border: 1px solid var(--border); border-radius: 10px; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 0.84rem; margin-top: 12px; }}
  th, td {{ padding: 8px 10px; border-bottom: 1px solid var(--border); text-align: left; }}
  th {{ color: var(--muted); font-weight: 600; background: #0d1526; }}
  .pill {{ display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 0.75rem; font-weight: 700; }}
  .ok {{ background: rgba(16,185,129,0.2); color: #34d399; }}
  .bad {{ background: rgba(239,68,68,0.2); color: #f87171; }}
  .sim-btns {{ display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 14px; }}
  .sim-btn {{ padding: 8px 12px; border-radius: 8px; border: 1px solid var(--border); background: #0b1120; color: var(--fg); cursor: pointer; font-size: 0.84rem; font-weight: 600; }}
  .sim-btn:hover {{ border-color: var(--accent); }}
  pre {{ background: #090e1a; border: 1px solid var(--border); border-radius: 10px; padding: 12px; overflow-x: auto; font-size: 0.81rem; color: #e2e8f0; white-space: pre-wrap; }}
  .fig-grid img {{ width: 100%; border-radius: 10px; border: 1px solid var(--border); background: #fff; padding: 6px; margin-bottom: 16px; }}
</style>
</head>
<body>
<div class="wrap">
  <div class="hero">
    <h1>MESI-KV &amp; CoherenceBench-Agent Interactive Explorer</h1>
    <div class="sub">Cross-Layer Directory Coherence, Scale-Invariant Order-Statistic Attention Taint, and Closed-Form RoPE Surgical KV Reconciliation across <b>Qwen2.5-3B</b>, <b>7B</b>, and <b>Coder-14B</b>.</div>
    <div class="links">
      <a href="MESI-KV_IEEE_TPDS_Preprint.pdf" target="_blank">📄 IEEE TPDS Preprint (12-page PDF)</a>
      <a href="https://huggingface.co/datasets/{username}/CoherenceBench-Agent" target="_blank">📦 HF Dataset: CoherenceBench-Agent</a>
      <a href="https://huggingface.co/{username}/MESI-KV" target="_blank">⚡ HF Hub System &amp; Hooks</a>
      <a href="https://github.com/batistado/mesikv" target="_blank">💻 GitHub: batistado/mesikv</a>
    </div>
  </div>

  <div class="tabs">
    <button class="tab-btn active" onclick="showTab(0)">1. &tau;<sub>kv</sub> Pareto &amp; Theorem 1 Explorer</button>
    <button class="tab-btn" onclick="showTab(1)">2. 16-Turn Block Taint DAG &amp; Splice Inspector</button>
    <button class="tab-btn" onclick="showTab(2)">3. 4-State MESI-KV &amp; TC-CAS-Fill Simulator</button>
    <button class="tab-btn" onclick="showTab(3)">4. Publication Figures Gallery</button>
  </div>

  <div class="panel active" id="tab0">
    <div class="grid">
      <div>
        <label>Select Evaluated Model</label>
        <select id="selModel0" onchange="renderParetoTab()"></select>
      </div>
      <div>
        <label>Taint Calibration Variant</label>
        <select id="selCal0" onchange="renderParetoTab()">
          <option value="order_stat">Order-Statistic Calibrated (Lemma 1)</option>
          <option value="raw_max">Uncalibrated Raw Max (Baseline Ablation)</option>
        </select>
      </div>
      <div>
        <label>Operating Threshold &tau;<sub>kv</sub>: <span id="lblTau0">0.12</span></label>
        <input type="range" id="slTau0" min="0" max="8" step="1" value="5" oninput="renderParetoTab()">
      </div>
    </div>
    <div class="kpis" id="paretoKpis"></div>
    <div class="two-col">
      <div>
        <label>Accuracy-vs-Compute Pareto Frontier (Order-Stat vs. Raw Max)</label>
        <svg id="svgPareto" viewBox="0 0 520 300"></svg>
      </div>
      <div>
        <label>Theorem 1 Perturbation Bound: ||H&#770;<sub>T</sub> - H<sup>oracle</sup><sub>T</sub>||<sub>F</sub> vs. &tau;<sub>kv</sub></label>
        <svg id="svgThm1" viewBox="0 0 520 300"></svg>
      </div>
    </div>
  </div>

  <div class="panel" id="tab1">
    <div class="grid">
      <div>
        <label>Model Run</label>
        <select id="selModel1" onchange="populateScenarios1(); renderScenario1();"></select>
      </div>
      <div>
        <label>CoherenceBench-Agent Scenario (AST / Config / SQLite)</label>
        <select id="selScen1" onchange="renderScenario1()"></select>
      </div>
      <div>
        <label>Surgical Threshold &tau;<sub>kv</sub>: <span id="lblTau1">0.12</span></label>
        <input type="range" id="slTau1" min="0.02" max="0.45" step="0.02" value="0.12" oninput="renderScenario1()">
      </div>
    </div>
    <div id="scenMeta1" style="margin-bottom:12px;"></div>
    <svg id="svgBlocks1" viewBox="0 0 920 260"></svg>
    <div id="scenMethods1"></div>
  </div>

  <div class="panel" id="tab2">
    <div class="sim-btns">
      <button class="sim-btn" onclick="simStep('read_a')">Agent A: Acquire Shared Lease (S) + ToolCache Fill</button>
      <button class="sim-btn" onclick="simStep('async_start')">Agent B: Start In-Flight Async Tool Read (Epoch e)</button>
      <button class="sim-btn" onclick="simStep('write_begin')">Agent A: BeginWriteGranule (M, Write-Invalidate Fence)</button>
      <button class="sim-btn" onclick="simStep('async_finish')">Agent B: Finish Stale Async TC-CAS-Fill (Blocked!)</button>
      <button class="sim-btn" onclick="simStep('write_commit')">Agent A: CommitWriteGranule (e &rarr; e+1, Taint Downstream)</button>
      <button class="sim-btn" onclick="simStep('cav_fail')">Agent B: Attempt Action Commit (Blocked by CAV Gate!)</button>
      <button class="sim-btn" onclick="simStep('reconcile')">Agent B: SurgicalReconcile &amp; CAV Commit (Safe!)</button>
      <button class="sim-btn" onclick="simReset()">Reset Protocol State</button>
    </div>
    <div class="kpis" id="simKpis"></div>
    <pre id="simLog"></pre>
    <label style="margin-top:14px;">Measured Multi-Agent Directory Safety &amp; Latency Telemetry (500 Ops / Concurrency Level)</label>
    <div id="maTable"></div>
  </div>

  <div class="panel fig-grid" id="tab3">
    <img src="fig1_architecture_overview.png" alt="MESI-KV Architecture Overview">
    <img src="fig2_block_taint_profile.png" alt="Turn-by-Turn Transitive Block Taint Profile">
    <img src="fig3_accuracy_and_ablations.png" alt="Multi-Model Fidelity & Lemma 1 Savings">
    <img src="fig4_tau_pareto_and_theorem1.png" alt="Tau_kv Pareto & Theorem 1 Scaling">
    <img src="fig5_multi_agent_and_granules.png" alt="Multi-Agent Lease Safety & Sub-20us Latency">
  </div>
</div>

<script>
const DATA = {embedded_json};

function showTab(i) {{
  document.querySelectorAll('.tab-btn').forEach((b, idx) => b.classList.toggle('active', idx === i));
  document.querySelectorAll('.panel').forEach((p, idx) => p.classList.toggle('active', idx === i));
}}

function renderParetoTab() {{
  const mid = document.getElementById('selModel0').value;
  const cal = document.getElementById('selCal0').value;
  const rowsOS = DATA.pareto.filter(r => r.model_id === mid && r.calibration_mode === 'order_stat').sort((a,b) => a.tau_kv - b.tau_kv);
  const rowsRM = DATA.pareto.filter(r => r.model_id === mid && r.calibration_mode === 'raw_max').sort((a,b) => a.tau_kv - b.tau_kv);
  const active = cal === 'order_stat' ? rowsOS : rowsRM;
  const sl = document.getElementById('slTau0');
  sl.max = Math.max(0, active.length - 1);
  const idx = Math.min(parseInt(sl.value, 10), active.length - 1);
  const cur = active[idx];
  document.getElementById('lblTau0').textContent = cur.tau_kv.toFixed(2);

  document.getElementById('paretoKpis').innerHTML = `
    <div class="kpi"><div class="k">Oracle Agreement</div><div class="v">${{cur.oracle_agreement_pct.toFixed(1)}}%</div></div>
    <div class="kpi"><div class="k">Downstream KV Saved</div><div class="v" style="color:var(--accent)">${{cur.pct_downstream_kv_tokens_saved.toFixed(1)}}%</div></div>
    <div class="kpi"><div class="k">Prefill Token Speedup</div><div class="v">${{cur.effective_prefill_token_speedup_vs_concord.toFixed(2)}}x</div></div>
    <div class="kpi"><div class="k">Theorem 1 ||&Delta;H||<sub>F</sub></div><div class="v" style="color:var(--orange)">${{cur.mean_hidden_frob_error.toFixed(2)}}</div></div>
  `;

  const W = 520, H = 300, padL = 52, padR = 20, padT = 22, padB = 38;
  const xS = s => padL + (s / 100) * (W - padL - padR);
  const yA = a => H - padB - (a / 105) * (H - padT - padB);
  const yTicks = [0, 25, 50, 75, 100].map(v => `<line x1="${{padL}}" y1="${{yA(v)}}" x2="${{W-padR}}" y2="${{yA(v)}}" stroke="#1e293b"/><text x="${{padL-6}}" y="${{yA(v)+4}}" fill="#94a3b8" font-size="10" text-anchor="end">${{v}}%</text>`).join('');
  const pOS = rowsOS.map(r => `${{xS(r.pct_downstream_kv_tokens_saved).toFixed(1)}},${{yA(r.oracle_agreement_pct).toFixed(1)}}`).join(' ');
  const pRM = rowsRM.map(r => `${{xS(r.pct_downstream_kv_tokens_saved).toFixed(1)}},${{yA(r.oracle_agreement_pct).toFixed(1)}}`).join(' ');
  const cx = xS(cur.pct_downstream_kv_tokens_saved).toFixed(1), cy = yA(cur.oracle_agreement_pct).toFixed(1);
  document.getElementById('svgPareto').innerHTML = `
    ${{yTicks}}
    <polyline fill="none" stroke="#ef4444" stroke-width="2" stroke-dasharray="5,4" points="${{pRM}}"/>
    <polyline fill="none" stroke="#38bdf8" stroke-width="2.5" points="${{pOS}}"/>
    <circle cx="${{cx}}" cy="${{cy}}" r="6" fill="#10b981" stroke="#fff" stroke-width="1.5"/>
    <text x="${{padL+10}}" y="${{padT+12}}" fill="#38bdf8" font-size="11">&#9632; Order-Stat (Lemma 1)</text>
    <text x="${{padL+175}}" y="${{padT+12}}" fill="#ef4444" font-size="11">&#9632; Raw Max Ablation</text>
    <text x="${{W/2}}" y="${{H-8}}" fill="#94a3b8" font-size="11" text-anchor="middle">Downstream KV Tokens Saved (%)</text>
  `;

  const maxF = Math.max(10, ...rowsOS.map(r => r.mean_hidden_frob_error), ...rowsRM.map(r => r.mean_hidden_frob_error));
  const maxT = Math.max(0.35, ...rowsOS.map(r => r.tau_kv));
  const xT = t => padL + (t / maxT) * (W - padL - padR);
  const yF = f => H - padB - (f / (maxF * 1.08)) * (H - padT - padB);
  const fOS = rowsOS.map(r => `${{xT(r.tau_kv).toFixed(1)}},${{yF(r.mean_hidden_frob_error).toFixed(1)}}`).join(' ');
  const fGrid = [0, 0.25, 0.5, 0.75, 1.0].map(q => {{
    const val = (maxF * q);
    const yy = yF(val);
    return `<line x1="${{padL}}" y1="${{yy}}" x2="${{W-padR}}" y2="${{yy}}" stroke="#1e293b"/><text x="${{padL-6}}" y="${{yy+4}}" fill="#94a3b8" font-size="10" text-anchor="end">${{val.toFixed(0)}}</text>`;
  }}).join('');
  document.getElementById('svgThm1').innerHTML = `
    ${{fGrid}}
    <polyline fill="none" stroke="#c084fc" stroke-width="2.5" points="${{fOS}}"/>
    <circle cx="${{xT(cur.tau_kv).toFixed(1)}}" cy="${{yF(cur.mean_hidden_frob_error).toFixed(1)}}" r="6" fill="#f59e0b" stroke="#fff" stroke-width="1.5"/>
    <text x="${{W/2}}" y="${{H-8}}" fill="#94a3b8" font-size="11" text-anchor="middle">Threshold &tau;<sub>kv</sub> (Monotonic Theorem 1 Error)</text>
  `;
}}

function populateScenarios1() {{
  const mid = document.getElementById('selModel1').value;
  const sel = document.getElementById('selScen1');
  sel.innerHTML = '';
  (DATA.scenarios[mid] || []).forEach((s, i) => {{
    const o = document.createElement('option');
    o.value = i;
    o.textContent = `${{s.id}} [${{s.domain}} | ${{s.regime}} | ${{s.hop}}-hop | \u0394=${{s.dtok}}]`;
    sel.appendChild(o);
  }});
}}

function renderScenario1() {{
  const mid = document.getElementById('selModel1').value;
  const idx = parseInt(document.getElementById('selScen1').value || '0', 10);
  const tau = parseFloat(document.getElementById('slTau1').value);
  document.getElementById('lblTau1').textContent = tau.toFixed(2);
  const sc = (DATA.scenarios[mid] || [])[idx];
  if (!sc) return;

  const blocks = sc.blocks.filter(b => b.idx >= 2);
  const W = 920, H = 260, padL = 46, padR = 20, padT = 28, padB = 46;
  const maxV = Math.max(0.5, ...blocks.map(b => Math.max(b.os_t, b.raw_t)));
  const bw = (W - padL - padR) / blocks.length;
  const yOf = v => H - padB - (v / maxV) * (H - padT - padB);
  const yTau = yOf(tau);

  let bars = '';
  blocks.forEach((b, i) => {{
    const x = padL + i * bw + 4;
    const w = Math.max(8, bw - 8);
    const isSrc = b.idx === 2;
    const isTainted = isSrc || b.os_t > tau;
    const col = isSrc ? '#ef4444' : (isTainted ? '#f59e0b' : '#38bdf8');
    const bh = (H - padB) - yOf(b.os_t);
    bars += `<rect x="${{x}}" y="${{yOf(b.os_t)}}" width="${{w}}" height="${{Math.max(2, bh)}}" fill="${{col}}" rx="3"/>`;
    bars += `<circle cx="${{x + w/2}}" cy="${{yOf(b.raw_t)}}" r="3.5" fill="#c084fc"/>`;
    bars += `<text x="${{x + w/2}}" y="${{H - padB + 14}}" fill="#cbd5e1" font-size="10" text-anchor="middle">B${{b.idx}}</text>`;
    bars += `<text x="${{x + w/2}}" y="${{H - padB + 28}}" fill="#94a3b8" font-size="8.5" text-anchor="middle">${{b.role.slice(0,7)}}</text>`;
  }});
  document.getElementById('svgBlocks1').innerHTML = `
    <line x1="${{padL}}" y1="${{yTau}}" x2="${{W-padR}}" y2="${{yTau}}" stroke="#10b981" stroke-width="2" stroke-dasharray="6,4"/>
    <text x="${{W-padR-4}}" y="${{yTau-5}}" fill="#10b981" font-size="10.5" text-anchor="end">&tau;<sub>kv</sub> = ${{tau.toFixed(2)}}</text>
    ${{bars}}
    <text x="${{padL}}" y="16" fill="#f59e0b" font-size="11">&#9632; Recomputed (&gt; &tau;<sub>kv</sub>)</text>
    <text x="${{padL+175}}" y="16" fill="#38bdf8" font-size="11">&#9632; Retained + RoPE R<sub>&Delta;</sub> (&le; &tau;<sub>kv</sub>)</text>
    <text x="${{padL+395}}" y="16" fill="#c084fc" font-size="11">&#9679; Uncalibrated Raw Max</text>
  `;

  document.getElementById('scenMeta1').innerHTML =
    `<b>Scenario:</b> <code>${{sc.id}}</code> &nbsp;|&nbsp; <b>Old Truth:</b> <code>${{sc.gt_old}}</code> &rarr; <b>Mutated Truth:</b> <code>${{sc.gt_new}}</code> &nbsp;|&nbsp; <b>Source &Delta; Tokens:</b> <code>${{sc.dtok}}</code>`;

  const mOrder = ['Stale', 'Leyline', 'PatchKV', 'MESI-KV-1Hop', 'MESI-KV-RawMax', 'MESI-KV', 'Concord'];
  let tbl = '<table><tr><th>Method</th><th>Decoded Answer</th><th>Correct?</th><th>Stale Retained?</th><th>Downstream Recomp (%)</th><th>Hidden ||&Delta;H||<sub>F</sub></th></tr>';
  mOrder.forEach(m => {{
    const r = sc.methods[m];
    if (!r) return;
    tbl += `<tr><td><b>${{m}}</b></td><td><code>${{r.ans}}</code></td><td><span class="pill ${{r.ok ? 'ok' : 'bad'}}">${{r.ok ? 'MATCH' : 'MISS'}}</span></td><td>${{r.stale ? 'YES (POISONED)' : 'No'}}</td><td>${{r.recomp_pct}}%</td><td>${{r.frob}}</td></tr>`;
  }});
  tbl += '</table>';
  document.getElementById('scenMethods1').innerHTML = tbl;
}}

let sim = {{ epoch: 1, state: 'I', tcEpoch: 0, kvEpoch: 1, asyncSnap: null, taint: 0.0, staleHits: 0, blockedCas: 0, blockedCav: 0, safeCommits: 0, log: [] }};
function simRender() {{
  document.getElementById('simKpis').innerHTML = `
    <div class="kpi"><div class="k">Granule State</div><div class="v" style="color:var(--accent)">${{sim.state}} (epoch ${{sim.epoch}})</div></div>
    <div class="kpi"><div class="k">Stale Tool Hits</div><div class="v">${{sim.staleHits}}</div></div>
    <div class="kpi"><div class="k">Stale TC-CAS Blocked</div><div class="v" style="color:var(--orange)">${{sim.blockedCas}}</div></div>
    <div class="kpi"><div class="k">Poisoned Commits Blocked</div><div class="v" style="color:var(--purple)">${{sim.blockedCav}}</div></div>
    <div class="kpi"><div class="k">Safe CAV Commits</div><div class="v">${{sim.safeCommits}}</div></div>
  `;
  document.getElementById('simLog').textContent = sim.log.join('\\n') || 'Click protocol actions above to step through Theorem 2 transitions...';
}}
function simReset() {{
  sim = {{ epoch: 1, state: 'S', tcEpoch: 1, kvEpoch: 1, asyncSnap: null, taint: 0.84, staleHits: 0, blockedCas: 0, blockedCav: 0, safeCommits: 0, log: ['[INIT] Granule g at epoch e=1, state=S, downstream block B8 Taint(B8,g)=0.84.'] }};
  simRender();
}}
function simStep(act) {{
  if (act === 'read_a') {{
    sim.state = 'S'; sim.tcEpoch = sim.epoch;
    sim.log.push(`[READ] Agent A acquires Shared lease (state=S, e=${{sim.epoch}}), populates ToolCache@e=${{sim.tcEpoch}}.`);
  }} else if (act === 'async_start') {{
    sim.asyncSnap = sim.epoch;
    sim.log.push(`[ASYNC-BEGIN] Agent B starts external tool read snapshot at epoch e_snap=${{sim.asyncSnap}}.`);
  }} else if (act === 'write_begin') {{
    sim.state = 'M'; sim.epoch += 1; sim.tcEpoch = 0;
    sim.log.push(`[WRITE-FENCE] Agent A enters Modified-Pending (M): bumps epoch to e=${{sim.epoch}} and synchronously invalidates ToolCache BEFORE mutating workspace.`);
  }} else if (act === 'async_finish') {{
    if (sim.asyncSnap === null) {{ sim.log.push('[WARN] Start async read first.'); }}
    else if (sim.asyncSnap !== sim.epoch || sim.state === 'M') {{
      sim.blockedCas += 1;
      sim.log.push(`[TC-CAS-FILL BLOCKED] Agent B attempted to fill ToolCache with snapshot e=${{sim.asyncSnap}}, rejected because live epoch is e=${{sim.epoch}} (state=${{sim.state}}). Stale fill prevented!`);
    }} else {{
      sim.tcEpoch = sim.asyncSnap;
      sim.log.push(`[TC-CAS-FILL OK] Epoch matched e=${{sim.epoch}}; ToolCache filled.`);
    }}
  }} else if (act === 'write_commit') {{
    sim.state = 'T';
    sim.log.push(`[WRITE-COMMIT] Agent A commits mutation at e=${{sim.epoch}}; directory transitions to Tainted-Stale (T). Shared KV blocks still on e=${{sim.kvEpoch}}.`);
  }} else if (act === 'cav_fail') {{
    if (sim.kvEpoch < sim.epoch && sim.taint > 0.12) {{
      sim.blockedCav += 1;
      sim.log.push(`[CAV GATE BLOCKED] Agent B tried action commit with cached KV e=${{sim.kvEpoch}} < curr e=${{sim.epoch}} and Taint=${{sim.taint}} > tau_act. Surgical reconciliation required!`);
    }} else {{
      sim.safeCommits += 1;
      sim.log.push(`[CAV GATE PASS] Epochs coherent (e=${{sim.kvEpoch}} == e=${{sim.epoch}}); commit safe.`);
    }}
  }} else if (act === 'reconcile') {{
    sim.kvEpoch = sim.epoch; sim.state = 'S'; sim.safeCommits += 1;
    sim.log.push(`[RECONCILE + COMMIT] Agent B surgically recomputes B2' + B8 (RoPE-shifting clean distractors), advances KV epoch to e=${{sim.kvEpoch}}, passes CAV gate!`);
  }}
  simRender();
}}

// Populate selectors
const m0 = document.getElementById('selModel0');
const m1 = document.getElementById('selModel1');
DATA.models.forEach(m => {{
  [m0, m1].forEach(sel => {{
    const o = document.createElement('option');
    o.value = m.model_id;
    o.textContent = `${{m.model_id}} (N=${{m.num_scenarios}})`;
    sel.appendChild(o);
  }});
}});

// Render Multi-Agent table
let maHtml = '<table><tr><th>Concurrency</th><th>Mode</th><th>Stale Tool Hit</th><th>Poisoned Commit</th><th>Collateral Evict</th><th>Read p50 (&mu;s)</th><th>Write-Inv p99 (&mu;s)</th></tr>';
DATA.multi_agent.forEach(r => {{
  maHtml += `<tr><td>${{r.concurrency_label}}</td><td><b>${{r.mode}}</b></td><td>${{r.stale_semantic_tool_cache_hit_rate_pct}}%</td><td>${{r.silent_tainted_action_commit_rate_pct}}%</td><td>${{r.false_positive_collateral_kv_eviction_rate_pct}}%</td><td>${{r.read_lease_p50_us}}</td><td>${{r.write_invalidate_p99_us}}</td></tr>`;
}});
maHtml += '</table>';
document.getElementById('maTable').innerHTML = maHtml;

renderParetoTab();
populateScenarios1();
renderScenario1();
simReset();
</script>
</body>
</html>
"""
    (space_dir / "index.html").write_text(html, encoding="utf-8")


def build_hub_system_repo_staging(hub_dir: Path, bundles: Dict[str, Any], username: str) -> None:
    """Stages the `batistado/MESI-KV` Hub system/plugin repository."""
    hub_dir.mkdir(parents=True, exist_ok=True)
    pkg_dst = hub_dir / "mesikv"
    pkg_dst.mkdir(parents=True, exist_ok=True)
    for pyf in (REPO_ROOT / "mesikv").glob("*.py"):
        shutil.copy2(pyf, pkg_dst / pyf.name)

    ex_dst = hub_dir / "examples"
    ex_dst.mkdir(parents=True, exist_ok=True)
    for pyf in (REPO_ROOT / "examples").glob("*.py"):
        shutil.copy2(pyf, ex_dst / pyf.name)

    for fname in ("pyproject.toml", "LICENSE", "CITATION.cff"):
        src = REPO_ROOT / fname
        if src.exists():
            shutil.copy2(src, hub_dir / fname)

    for png in (REPO_ROOT / "paper" / "figures").glob("*.png"):
        shutil.copy2(png, hub_dir / png.name)

    pdf_src = REPO_ROOT / "paper" / "main.pdf"
    if pdf_src.exists():
        shutil.copy2(pdf_src, hub_dir / "MESI-KV_IEEE_TPDS_Preprint.pdf")

    hub_card = f"""---
license: apache-2.0
library_name: transformers
tags:
  - kv-cache
  - cache-coherence
  - llm-agents
  - vllm
  - lmcache
  - rope
  - surgical-invalidation
datasets:
  - {username}/CoherenceBench-Agent
base_model:
  - Qwen/Qwen2.5-3B-Instruct
  - Qwen/Qwen2.5-7B-Instruct
  - Qwen/Qwen2.5-Coder-14B-Instruct
---

# MESI-KV — Cross-Layer Directory Coherence & Attention-Taint-Bounded KV Invalidation

* **Manuscript Preprint (12-page IEEE TPDS PDF):** [`MESI-KV_IEEE_TPDS_Preprint.pdf`](MESI-KV_IEEE_TPDS_Preprint.pdf)
* **Benchmark Dataset:** [`{username}/CoherenceBench-Agent`](https://huggingface.co/datasets/{username}/CoherenceBench-Agent)
* **Interactive Explorer Space:** [`{username}/MESI-KV-Explorer`](https://huggingface.co/spaces/{username}/MESI-KV-Explorer)
* **Source Code & Proofs:** [`github.com/batistado/mesikv`](https://github.com/batistado/mesikv)

## Zero-Training Plug-and-Play Architecture

When external files, configs, or database rows mutate mid-trajectory, unmodified `CausalLM` caches fail silently—either keeping stale memoized Value (`V`) vectors (`Leyline` / `PatchKV`) or flushing 100% of downstream KV blocks (`Concord`). `MESI-KV` tracks **Python AST symbol**, **config key**, and **SQLite row-version** granules in a **4-state (`S, M, T, I`) Lease Directory**, accumulates **Order-Statistic Calibrated Attention Taint** in FP32 pre-scaled chunks, and surgically recomputes *only* mutated + tainted downstream blocks while rotating clean suffix blocks via closed-form $SO(2)$ relative RoPE shifts $R_\\Delta$.

![Accuracy and KV Savings](fig3_accuracy_and_ablations.png)

## Quick Install

```bash
pip install git+https://github.com/batistado/mesikv.git
```

## Citation

```bibtex
@article{{syed2026mesikv,
  title   = {{{{MESI-KV}}: Cross-Layer Directory Coherence and Attention-Taint-Bounded Invalidation Across Mutable Workspaces, Semantic Tool Caches, and Disaggregated {{KV}} Pools}},
  author  = {{Syed, Mohammed Kamran and Rentala, Anudeep and Rahul, Somesh and Pai, Raghuram Malpe and Dara, Krishna Suman}},
  journal = {{IEEE Transactions on Parallel and Distributed Systems (TPDS)}},
  year    = {{2026}},
  url     = {{https://github.com/batistado/mesikv}}
}}
```
"""
    (hub_dir / "README.md").write_text(hub_card, encoding="utf-8")


def main() -> int:
    api = HfApi()
    username = api.whoami()["name"]
    ds_repo_id = f"{username}/CoherenceBench-Agent"
    space_repo_id = f"{username}/MESI-KV-Explorer"
    hub_repo_id = f"{username}/MESI-KV"

    with tempfile.TemporaryDirectory(prefix="mesikv_hf_") as tmp:
        tmp_path = Path(tmp)
        ds_dir = tmp_path / "dataset"
        sp_dir = tmp_path / "space"
        hb_dir = tmp_path / "hub"

        bundles = build_dataset_staging(ds_dir, username=username)
        api.create_repo(repo_id=ds_repo_id, repo_type="dataset", private=False, exist_ok=True)
        api.upload_folder(
            repo_id=ds_repo_id,
            repo_type="dataset",
            folder_path=str(ds_dir),
            commit_message="Publish CoherenceBench-Agent v1.0 multi-model & multi-agent telemetry",
        )
        print(f"[1/3 SUCCESS] Dataset -> https://huggingface.co/datasets/{ds_repo_id}")

        build_static_space_staging(sp_dir, bundles, username=username)
        api.create_repo(
            repo_id=space_repo_id,
            repo_type="space",
            space_sdk="static",
            private=False,
            exist_ok=True,
        )
        api.upload_folder(
            repo_id=space_repo_id,
            repo_type="space",
            folder_path=str(sp_dir),
            commit_message="Publish interactive MESI-KV & CoherenceBench-Agent Static Explorer",
        )
        print(f"[2/3 SUCCESS] Space   -> https://huggingface.co/spaces/{space_repo_id}")

        build_hub_system_repo_staging(hb_dir, bundles, username=username)
        api.create_repo(repo_id=hub_repo_id, repo_type="model", private=False, exist_ok=True)
        api.upload_folder(
            repo_id=hub_repo_id,
            repo_type="model",
            folder_path=str(hb_dir),
            commit_message="Publish MESI-KV coherence directory, taint tracker, and vLLM/LMCache hooks",
        )
        print(f"[3/3 SUCCESS] Hub     -> https://huggingface.co/{hub_repo_id}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
