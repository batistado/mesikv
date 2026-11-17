#!/usr/bin/env python3
"""Generate publication-ready Markdown summary tables (`SUMMARY_TABLES.md`) from CoherenceBench-Agent JSON results."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any


def wilson_ci_95(pct: float, n: int) -> tuple[float, float]:
    if n <= 0:
        return (0.0, 0.0)
    k = int(round((pct / 100.0) * n))
    z = 1.959963984540054
    p = k / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / denom
    return (max(0.0, round(100.0 * (center - half), 1)), min(100.0, round(100.0 * (center + half), 1)))


def _fmt_method_table(summary_dict: dict[str, Any], methods: list[str]) -> list[str]:
    lines = [
        "| Method | Post-Mutation Acc (%) [95% CI] | Oracle Match (%) [95% CI] | Stale Ret. (%) | KV Saved (%) | Prefill Tok Ratio | Reconcile Lat (ms) | Wall Speedup | Mean `||dH||_F` | Mean KL |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for m in methods:
        if m not in summary_dict:
            continue
        s = summary_dict[m]
        n = int(s["num_scenarios"])
        acc_lo, acc_hi = wilson_ci_95(float(s["post_mutation_accuracy_pct"]), n)
        ora_lo, ora_hi = wilson_ci_95(float(s["oracle_agreement_pct"]), n)
        lines.append(
            f"| **{m}** | {s['post_mutation_accuracy_pct']:.2f} [{acc_lo:.1f}, {acc_hi:.1f}] | "
            f"{s['oracle_agreement_pct']:.2f} [{ora_lo:.1f}, {ora_hi:.1f}] | "
            f"{s['stale_retention_rate_pct']:.2f} | {s['pct_downstream_kv_tokens_saved']:.2f} | "
            f"{s['effective_prefill_token_speedup_vs_concord']:.2f}x | "
            f"{s['mean_reconcile_latency_ms']:.1f} | "
            f"{s['wallclock_speedup_vs_concord']:.2f}x | "
            f"{s['mean_hidden_frob_error']:.3f} | "
            f"{s['mean_logit_kl_divergence']:.4f} |"
        )
    return lines


def main() -> None:
    res_dir = Path(__file__).resolve().parent / "results"
    files = [
        ("Qwen2.5-3B-Instruct", res_dir / "coherencebench_qwen3b_fp16.json"),
        ("Qwen2.5-7B-Instruct", res_dir / "coherencebench_qwen7b_fp16.json"),
        ("Qwen2.5-Coder-14B-Instruct", res_dir / "coherencebench_qwen14b_coder_fp16.json"),
    ]

    loaded: list[tuple[str, dict[str, Any]]] = []
    for title, fp in files:
        if fp.exists():
            loaded.append((title, json.loads(fp.read_text(encoding="utf-8"))))

    if not loaded:
        raise FileNotFoundError(f"No CoherenceBench result JSONs found in {res_dir}")

    core_methods = ["Stale", "Leyline", "PatchKV", "MESI-KV", "Concord"]

    md: list[str] = [
        "# CoherenceBench-Agent v1.0 — Empirical Summary Tables",
        "",
        f"Universal Order-Statistic Taint Threshold: `tau_kv = {loaded[0][1]['default_tau_kv']}` (`FP16`, Apple M5 Pro `mps`).",
        "",
        "## 1. Main Head-to-Head Comparison Across Model Scales (with 95% Wilson CIs & Wall-Clock Latency)",
        "",
    ]

    for title, data in loaded:
        md.append(
            f"### {title} (`N = {data['num_scenarios']}` Scenarios, Mean Context = `{data['mean_pre_query_tokens']}` tokens)"
        )
        md.append("")
        md.extend(_fmt_method_table(data["overall_summary"], core_methods))
        md.append("")

    md.append("## 2. Ablation A: Order-Statistic Calibration vs. Raw Max (`L x H` Scale Invariance)")
    md.append("")
    md.append(
        "| Model (`L x H` Heads) | Variant | Acc (%) | Downstream KV Saved (%) | Prefill Tok Ratio | Wall Speedup | Mean `||dH||_F` |"
    )
    md.append("| :--- | :--- | ---: | ---: | ---: | ---: | ---: |")
    for _, data in loaded:
        mid = data["model_id"]
        for v_key, v_label in [
            ("MESI-KV", f"Order-Stat Calibrated (tau={data['default_tau_kv']:.2f})"),
            ("MESI-KV-RawMax", f"Raw Max_{'{l,h}'} (tau={data['default_tau_kv']:.2f})"),
            ("MESI-KV-RawMax-015", "Raw Max_{l,h} (tau=0.15)"),
        ]:
            s = data["overall_summary"][v_key]
            md.append(
                f"| `{mid}` | {v_label} | {s['post_mutation_accuracy_pct']:.2f} | "
                f"{s['pct_downstream_kv_tokens_saved']:.2f} | "
                f"{s['effective_prefill_token_speedup_vs_concord']:.2f}x | "
                f"{s['wallclock_speedup_vs_concord']:.2f}x | {s['mean_hidden_frob_error']:.3f} |"
            )
    md.append("")

    md.append("## 3. Ablation B: 1-Hop Direct Influence vs. Multi-Hop Transitive Taint DAG (on 2-Hop Chains)")
    md.append("")
    md.append(
        "| Model | Subset | 1-Hop Only Acc (%) | MESI-KV Transitive Acc (%) | Concord Oracle Acc (%) | MESI-KV KV Saved (%) |"
    )
    md.append("| :--- | :--- | ---: | ---: | ---: | ---: |")
    for _, data in loaded:
        mid = data["model_id"]
        for sub_key, sub_label in [
            ("2_hop", "All 2-Hop Scenarios"),
            ("2_hop_explicit_cot", "2-Hop Explicit CoT"),
            ("2_hop_latent_bridge", "2-Hop Latent Bridge"),
        ]:
            hd = data["hop_depth_breakdown"][sub_key]
            md.append(
                f"| `{mid}` | {sub_label} (`N={hd['MESI-KV']['num_scenarios']}`) | "
                f"{hd['MESI-KV-1Hop']['post_mutation_accuracy_pct']:.2f} | "
                f"{hd['MESI-KV']['post_mutation_accuracy_pct']:.2f} | "
                f"{hd['Concord']['post_mutation_accuracy_pct']:.2f} | "
                f"{hd['MESI-KV']['pct_downstream_kv_tokens_saved']:.2f} |"
            )
    md.append("")

    md.append("## 4. Domain & Signed-Length Shift Breakdown (`MESI-KV` vs. `PatchKV` vs. `Concord`)")
    md.append("")
    md.append("| Model | Stratum | PatchKV Acc (%) | MESI-KV Acc (%) | Concord Acc (%) | MESI-KV KV Saved (%) |")
    md.append("| :--- | :--- | ---: | ---: | ---: | ---: |")
    for _, data in loaded:
        mid = data["model_id"]
        for dom in ("python_ast", "config_env", "sqlite_db"):
            d_sub = data["domain_breakdown"][dom]
            md.append(
                f"| `{mid}` | Domain `{dom}` (`N={d_sub['MESI-KV']['num_scenarios']}`) | "
                f"{d_sub['PatchKV']['post_mutation_accuracy_pct']:.2f} | "
                f"{d_sub['MESI-KV']['post_mutation_accuracy_pct']:.2f} | "
                f"{d_sub['Concord']['post_mutation_accuracy_pct']:.2f} | "
                f"{d_sub['MESI-KV']['pct_downstream_kv_tokens_saved']:.2f} |"
            )
        for dk, dlbl in [
            ("same_len_delta_eq_0", "Same-Length (`Delta = 0`)"),
            ("var_len_delta_neq_0", "Variable-Length (`Delta != 0` RoPE)"),
        ]:
            m_sub = data["mutation_length_breakdown"][dk]
            md.append(
                f"| `{mid}` | {dlbl} (`N={m_sub['MESI-KV']['num_scenarios']}`) | "
                f"{m_sub['PatchKV']['post_mutation_accuracy_pct']:.2f} | "
                f"{m_sub['MESI-KV']['post_mutation_accuracy_pct']:.2f} | "
                f"{m_sub['Concord']['post_mutation_accuracy_pct']:.2f} | "
                f"{m_sub['MESI-KV']['pct_downstream_kv_tokens_saved']:.2f} |"
            )
    md.append("")

    lc_fp = res_dir / "long_context_and_latency.json"
    if lc_fp.exists():
        lc = json.loads(lc_fp.read_text(encoding="utf-8"))
        md.append("## 5. Wall-Clock Stage Breakdown & Long-Horizon (`1.7K` / `8.5K` / `16.5K` Tokens) Scaling")
        md.append("")
        md.append(
            "| Model | Horizon (Blocks / Mean Tok) | Prefill Ovh (%) | Cal+DAG (ms) | RoPE Splice (ms) | PatchKV Ora (%) | MESI-KV Ora (%) | MESI-KV Saved (%) | RawMax Saved (%) | Wall Speedup vs. Concord |"
        )
        md.append("| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for mid, m_horiz in lc.get("models", {}).items():
            for hk, hv in m_horiz.items():
                sm = hv["summary"]
                st = sm["stage_latency_breakdown_ms"]
                mm = sm["methods"]
                md.append(
                    f"| `{mid}` | `{hk}` (`{sm['mean_blocks']}` / `{sm['mean_pre_query_tokens']}`) | "
                    f"+{st['tracker_prefill_overhead_pct']:.1f}% | {st['calibration_and_dag_ms']:.2f} | "
                    f"{st['rope_shift_and_splice_ms']:.1f} | {mm['PatchKV']['oracle_agreement_pct']:.1f} | "
                    f"**{mm['MESI-KV']['oracle_agreement_pct']:.1f}** | **{mm['MESI-KV']['kv_tokens_saved_pct']:.2f}** | "
                    f"{mm['MESI-KV-RawMax']['kv_tokens_saved_pct']:.2f} | "
                    f"**{mm['MESI-KV']['wallclock_speedup_vs_concord']:.2f}x** (`{mm['MESI-KV']['mean_reconcile_latency_ms']:.0f}` vs `{mm['Concord']['mean_reconcile_latency_ms']:.0f}` ms) |"
                )
        md.append("")

    md.append("## 6. `tau_kv` Pareto Frontier (Order-Statistic Calibrated vs. Raw Max)")
    md.append("")
    for title, data in loaded:
        md.append(f"### {title}")
        md.append("")
        md.append(
            "| `tau_kv` | Order-Stat Acc (%) | Order-Stat KV Saved (%) | Tok Ratio | Wall Speedup | Raw-Max Acc (%) | Raw-Max KV Saved (%) |"
        )
        md.append("| ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for o_row, r_row in zip(data["tau_kv_pareto_order_stat"], data["tau_kv_pareto_raw_max"]):
            md.append(
                f"| {o_row['tau_kv']:.2f} | {o_row['post_mutation_accuracy_pct']:.2f} | "
                f"{o_row['pct_downstream_kv_tokens_saved']:.2f} | "
                f"{o_row['effective_prefill_token_speedup_vs_concord']:.2f}x | "
                f"{o_row['wallclock_speedup_vs_concord']:.2f}x | "
                f"{r_row['post_mutation_accuracy_pct']:.2f} | {r_row['pct_downstream_kv_tokens_saved']:.2f} |"
            )
        md.append("")

    out_md = res_dir / "SUMMARY_TABLES.md"
    out_md.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"Generated {out_md}")


if __name__ == "__main__":
    main()
