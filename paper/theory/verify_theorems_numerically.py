#!/usr/bin/env python3
"""Executable Numerical & Formal-Model Verification for MESI-KV Theory (Step 2).

Strictly CPU-only (`device="cpu"`), lightweight (< 100 MB RAM), zero HuggingFace
LLM weight loading. Verifies all four formal deliverables of the MESI-KV paper:

  1. Proposition 1 : Exactness of Relative RoPE Group Homomorphism on Cached Keys
                     (0 algebraic error in FP64; <= sqrt(2) * u_16 * ||k||_2 in FP16,
                      plus ULP explanation of Qwen2.5 max_abs_err = 0.00390625 = 2^-8).
  2. Theorem 1     : Transitive Output Perturbation Bound under Surgical KV Reconciliation
                     & Corollary 1.1 Greedy Next-Token Exactness Margin Condition across
                     200 randomized mutated trajectories on a synthetic L-layer Pre-RMSNorm
                     RoPE + GQA + SwiGLU Transformer (FP64 & FP16, 0 bound violations).
  3. Lemma 1       : Extreme-Value Order-Statistic Calibration tau_kv(L, H) across
                     M_LH in {576 (3B), 784 (7B), 1920 (14B)} under both independent and
                     equicorrelated sub-Gamma null attention heads.
  4. Theorem 2     : Exhaustive BFS Finite-State Model Checker across concurrent agents +
                     shared ToolCache + disaggregated KVPool (10,000+ reachable states),
                     verifying 0 violations of Invariants I1, I2, I3, plus bug-injection
                     mutants M1, M2, M3 proving shortest-path counterexample detection.
"""

from __future__ import annotations

import argparse
from collections import deque
from dataclasses import dataclass
import json
import math
from pathlib import Path
import time
from typing import Any

import torch
import torch.nn.functional as F


# Strictly enforce CPU execution and bounded thread footprint
DEVICE = torch.device("cpu")
U_FP16 = 2.0**-11  # IEEE-754 binary16 round-to-nearest-even unit roundoff (4.8828125e-4)
U_FP32 = 2.0**-24  # IEEE-754 binary32 unit roundoff (5.9604645e-8)
KAPPA_SILU = 1.0998393201853633  # Exact sup_{t in R} |d/dt [t * sigmoid(t)]|


# ===========================================================================
# 1. Proposition 1: Relative RoPE Group Homomorphism & FP16 Error Bounds
# ===========================================================================


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """Half-split symplectic operator J_hs(x1, x2) = (-x2, x1)."""
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def build_inv_freq(head_dim: int, base: float = 1_000_000.0, dtype: torch.dtype = torch.float64) -> torch.Tensor:
    """Position-linear rotary frequencies theta_m = base^{-2m / d_h} (Qwen2.5 base = 1e6)."""
    idx = torch.arange(0, head_dim, 2, device=DEVICE, dtype=dtype)
    return base ** (-idx / float(head_dim))


def apply_rope_exact(x: torch.Tensor, positions: torch.Tensor, inv_freq: torch.Tensor) -> torch.Tensor:
    """Apply half-split RoPE R(p, theta) at per-token integer positions in exact target dtype."""
    # x: [batch, heads, seq_len, head_dim], positions: [seq_len]
    freqs = positions.to(dtype=inv_freq.dtype).unsqueeze(-1) * inv_freq.unsqueeze(0)  # [seq_len, d_h/2]
    emb = torch.cat((freqs, freqs), dim=-1)  # [seq_len, d_h]
    cos = emb.cos().view(1, 1, -1, x.shape[-1]).to(dtype=x.dtype)
    sin = emb.sin().view(1, 1, -1, x.shape[-1]).to(dtype=x.dtype)
    return (x * cos) + (rotate_half(x) * sin)


def apply_rope_delta_kernel(
    keys: torch.Tensor,
    inv_freq: torch.Tensor,
    delta_pos: int,
    compute_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Apply relative RoPE shift R(delta_pos, theta) to already-cached post-RoPE keys."""
    if delta_pos == 0 or keys.shape[-2] == 0:
        return keys.clone()
    freqs = float(delta_pos) * inv_freq.to(device=DEVICE, dtype=compute_dtype)
    emb = torch.cat((freqs, freqs), dim=-1)
    cos = emb.cos().view(1, 1, 1, -1)
    sin = emb.sin().view(1, 1, 1, -1)
    k_work = keys.to(dtype=compute_dtype)
    k_shifted = (k_work * cos) + (rotate_half(k_work) * sin)
    return k_shifted.to(dtype=keys.dtype)


def verify_proposition_1(seed: int = 2026) -> dict[str, Any]:
    """Verify Proposition 1 in FP64 (algebraic homomorphism) and FP16 (tight rounding bound)."""
    torch.manual_seed(seed)
    head_dim = 128  # Exact Qwen2.5 head_dim
    kv_heads = 4
    seq_len = 64
    shifts = [-63, -41, -12, -7, -3, -1, 0, 1, 4, 11, 29, 53, 128]

    # --- Part A: FP64 Exact Algebraic Group Homomorphism ---
    inv_freq_64 = build_inv_freq(head_dim, base=1_000_000.0, dtype=torch.float64)
    raw_k_64 = torch.randn(1, kv_heads, seq_len, head_dim, device=DEVICE, dtype=torch.float64)
    raw_q_64 = torch.randn(1, kv_heads, seq_len, head_dim, device=DEVICE, dtype=torch.float64)
    base_pos = torch.arange(120, 120 + seq_len, device=DEVICE, dtype=torch.long)

    k_cached_64 = apply_rope_exact(raw_k_64, base_pos, inv_freq_64)
    max_fp64_homomorphism_err = 0.0
    max_fp64_rel_dot_err = 0.0
    q_base_64 = apply_rope_exact(raw_q_64, base_pos, inv_freq_64)
    ref_dots = torch.matmul(q_base_64, k_cached_64.transpose(-1, -2))

    for delta in shifts:
        target_pos = base_pos + delta
        assert int(target_pos.min().item()) >= 0
        k_fresh_64 = apply_rope_exact(raw_k_64, target_pos, inv_freq_64)
        k_shifted_64 = apply_rope_delta_kernel(k_cached_64, inv_freq_64, delta, compute_dtype=torch.float64)
        err = float(torch.linalg.vector_norm(k_shifted_64 - k_fresh_64, ord=2, dim=-1).max().item())
        max_fp64_homomorphism_err = max(max_fp64_homomorphism_err, err)

        q_shifted_64 = apply_rope_exact(raw_q_64, target_pos, inv_freq_64)
        shifted_dots = torch.matmul(q_shifted_64, k_shifted_64.transpose(-1, -2))
        dot_err = float((shifted_dots - ref_dots).abs().max().item())
        max_fp64_rel_dot_err = max(max_fp64_rel_dot_err, dot_err)

    # --- Part B: IEEE-754 FP16 Operator Bound ||R_hat_Delta(k) - R_Delta(k)||_2 <= sqrt(2) u_16 ||k||_2 ---
    inv_freq_32 = build_inv_freq(head_dim, base=1_000_000.0, dtype=torch.float32)
    raw_k_16 = torch.randn(8, kv_heads, seq_len, head_dim, device=DEVICE, dtype=torch.float16)
    k_cached_16 = apply_rope_exact(raw_k_16.to(torch.float32), base_pos, inv_freq_32).to(torch.float16)

    operator_bound_violations = 0
    max_ratio_to_sqrt2_bound = 0.0
    max_ratio_to_single_u16_bound = 0.0
    max_hf_fp16_coord_abs_err = 0.0

    # Also replicate HuggingFace Qwen2RotaryEmbedding pure-FP16 fresh vs shifted check
    for delta in shifts:
        if delta == 0:
            continue
        k_rot_16 = apply_rope_delta_kernel(k_cached_16, inv_freq_32, delta, compute_dtype=torch.float32)
        k_exact_from_cached = apply_rope_delta_kernel(
            k_cached_16.to(torch.float64), inv_freq_64, delta, compute_dtype=torch.float64
        )
        l2_err = torch.linalg.vector_norm(k_rot_16.to(torch.float64) - k_exact_from_cached, ord=2, dim=-1)
        k_norms = torch.linalg.vector_norm(k_cached_16.to(torch.float64), ord=2, dim=-1)
        analytical_bound = math.sqrt(2.0) * U_FP16 * k_norms

        violations = int((l2_err > analytical_bound + 1e-15).sum().item())
        operator_bound_violations += violations
        ratios_sqrt2 = l2_err / analytical_bound.clamp_min(1e-15)
        ratios_u16 = l2_err / (U_FP16 * k_norms).clamp_min(1e-15)
        max_ratio_to_sqrt2_bound = max(max_ratio_to_sqrt2_bound, float(ratios_sqrt2.max().item()))
        max_ratio_to_single_u16_bound = max(max_ratio_to_single_u16_bound, float(ratios_u16.max().item()))

        # Pure-FP16 HuggingFace-style comparison (matching pilot_summary.json step1 check)
        target_pos = base_pos + delta
        cos_b = apply_rope_exact(
            torch.ones(1, 1, seq_len, head_dim, dtype=torch.float32), base_pos, inv_freq_32
        )  # helper not needed; compute directly:
        freqs_b = base_pos.to(torch.float32).unsqueeze(-1) * inv_freq_32.unsqueeze(0)
        emb_b = torch.cat((freqs_b, freqs_b), dim=-1)
        cos_base_16 = emb_b.cos().to(torch.float16).view(1, 1, seq_len, head_dim)
        sin_base_16 = emb_b.sin().to(torch.float16).view(1, 1, seq_len, head_dim)
        k_hf_cached = (raw_k_16[:1] * cos_base_16) + (rotate_half(raw_k_16[:1]) * sin_base_16)

        freqs_t = target_pos.to(torch.float32).unsqueeze(-1) * inv_freq_32.unsqueeze(0)
        emb_t = torch.cat((freqs_t, freqs_t), dim=-1)
        cos_t_16 = emb_t.cos().to(torch.float16).view(1, 1, seq_len, head_dim)
        sin_t_16 = emb_t.sin().to(torch.float16).view(1, 1, seq_len, head_dim)
        k_hf_fresh = (raw_k_16[:1] * cos_t_16) + (rotate_half(raw_k_16[:1]) * sin_t_16)
        k_hf_rot = apply_rope_delta_kernel(k_hf_cached, inv_freq_32, delta, compute_dtype=torch.float32)
        coord_err = float((k_hf_fresh - k_hf_rot).abs().max().item())
        max_hf_fp16_coord_abs_err = max(max_hf_fp16_coord_abs_err, coord_err)

    assert max_fp64_homomorphism_err < 1e-12, f"FP64 homomorphism error too large: {max_fp64_homomorphism_err}"
    assert operator_bound_violations == 0, f"Found {operator_bound_violations} violations of Proposition 1 FP16 bound"

    return {
        "head_dim": head_dim,
        "num_shifts_tested": len(shifts),
        "u_fp16": U_FP16,
        "fp64_max_key_l2_homomorphism_err": max_fp64_homomorphism_err,
        "fp64_max_relative_attention_dot_err": max_fp64_rel_dot_err,
        "fp16_operator_bound_violations": operator_bound_violations,
        "fp16_max_ratio_to_sqrt2_u16_norm_bound": round(max_ratio_to_sqrt2_bound, 6),
        "fp16_max_ratio_to_u16_norm_bound": round(max_ratio_to_single_u16_bound, 6),
        "hf_fp16_coord_max_abs_err": max_hf_fp16_coord_abs_err,
        "qwen25_pilot_empirical_max_abs_err": 0.00390625,
        "binade_4_to_8_fp16_ulp": 2.0**-8,
    }


# ===========================================================================
# 2. Theorem 1 & Corollary 1.1: Pre-Norm GQA + RoPE + SwiGLU Perturbation Bound
# ===========================================================================


@dataclass
class LayerParams:
    gamma_attn: torch.Tensor  # [d]
    w_q: torch.Tensor  # [H, d_h, d]
    w_k: torch.Tensor  # [H_kv, d_h, d]
    w_v: torch.Tensor  # [H_kv, d_h, d]
    w_o: torch.Tensor  # [d, H * d_h]
    gamma_mlp: torch.Tensor  # [d]
    w_gate: torch.Tensor  # [d_ff, d]
    w_up: torch.Tensor  # [d_ff, d]
    w_down: torch.Tensor  # [d, d_ff]


@dataclass
class SyntheticTransformer:
    num_layers: int
    d_model: int
    num_heads: int
    num_kv_heads: int
    head_dim: int
    d_ff: int
    vocab_size: int
    eps_rms: float
    eps_taint: float
    inv_freq: torch.Tensor
    layers: list[LayerParams]
    gamma_final: torch.Tensor  # [d]
    w_lm: torch.Tensor  # [vocab, d]

    @staticmethod
    def build(
        num_layers: int = 2,
        d_model: int = 16,
        num_heads: int = 4,
        num_kv_heads: int = 2,
        d_ff: int = 32,
        vocab_size: int = 48,
        eps_rms: float = 1e-5,
        eps_taint: float = 1e-6,
        dtype: torch.dtype = torch.float64,
        seed: int = 101,
    ) -> SyntheticTransformer:
        g = torch.Generator(device=DEVICE)
        g.manual_seed(seed)
        head_dim = d_model // num_heads
        inv_freq = build_inv_freq(head_dim, base=1_000_000.0, dtype=torch.float64)

        # Well-scaled Pre-Norm residual initialization with low-frequency RoPE semantic channel
        # alignment (matching Qwen2.5 base=1e6 long-range semantic heads) and residual scaling.
        proj_scale = 0.03 / math.sqrt(d_model)
        res_out_scale = 0.015 / math.sqrt(d_model * num_layers)
        mlp_in_scale = 0.12 / math.sqrt(d_model)
        mlp_out_scale = 0.015 / math.sqrt(d_ff * num_layers)

        layers: list[LayerParams] = []
        low_freq_r = (head_dim // 2) - 1  # Low-frequency rotary plane preserves long-range sign
        for _ in range(num_layers):
            gamma_attn = torch.ones(d_model, dtype=dtype) + 0.01 * torch.randn(d_model, generator=g, dtype=dtype)
            w_q = proj_scale * torch.randn(num_heads, head_dim, d_model, generator=g, dtype=dtype)
            w_k = proj_scale * torch.randn(num_kv_heads, head_dim, d_model, generator=g, dtype=dtype)
            # Align low-frequency RoPE channel with global semantic vector (1/sqrt(d)) * ones
            sem_vec = torch.ones(d_model, dtype=dtype) / math.sqrt(d_model)
            for h in range(num_heads):
                w_q[h, low_freq_r, :] += 0.34 * sem_vec
            for hbar in range(num_kv_heads):
                w_k[hbar, low_freq_r, :] += 0.34 * sem_vec

            # Well-conditioned value projection (orthonormal rows scaled by 0.25)
            raw_v = torch.randn(num_kv_heads, head_dim, d_model, generator=g, dtype=torch.float64)
            q_orth, _ = torch.linalg.qr(raw_v.transpose(-1, -2))
            w_v = (0.25 * q_orth.transpose(-1, -2)).to(dtype=dtype)

            w_o = res_out_scale * torch.randn(d_model, d_model, generator=g, dtype=dtype)
            gamma_mlp = torch.ones(d_model, dtype=dtype) + 0.01 * torch.randn(d_model, generator=g, dtype=dtype)
            w_gate = mlp_in_scale * torch.randn(d_ff, d_model, generator=g, dtype=dtype)
            w_up = mlp_in_scale * torch.randn(d_ff, d_model, generator=g, dtype=dtype)
            w_down = mlp_out_scale * torch.randn(d_model, d_ff, generator=g, dtype=dtype)
            layers.append(LayerParams(gamma_attn, w_q, w_k, w_v, w_o, gamma_mlp, w_gate, w_up, w_down))

        gamma_final = torch.ones(d_model, dtype=dtype)
        w_lm = (0.65 / math.sqrt(d_model)) * torch.randn(vocab_size, d_model, generator=g, dtype=dtype)
        # Sharp prototype readout along global semantic axis (realistic confident code-token margin)
        sem_axis = torch.ones(d_model, dtype=dtype) / math.sqrt(d_model)
        w_lm[0, :] = 2.6 * sem_axis
        w_lm[1, :] = -2.6 * sem_axis
        return SyntheticTransformer(
            num_layers=num_layers,
            d_model=d_model,
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            d_ff=d_ff,
            vocab_size=vocab_size,
            eps_rms=eps_rms,
            eps_taint=eps_taint,
            inv_freq=inv_freq,
            layers=layers,
            gamma_final=gamma_final,
            w_lm=w_lm,
        )


def rms_norm(x: torch.Tensor, gamma: torch.Tensor, eps: float) -> torch.Tensor:
    """Row-wise RMSNorm(x) = gamma * x / sqrt(mean(x^2) + eps)."""
    rms = torch.sqrt(x.to(torch.float64).pow(2).mean(dim=-1, keepdim=True) + eps).to(x.dtype)
    return (x / rms) * gamma


def swiglu_mlp(z: torch.Tensor, lp: LayerParams) -> torch.Tensor:
    """SwiGLU(z) = W_down (SiLU(z W_gate^T) * (z W_up^T))."""
    gate = F.silu(z @ lp.w_gate.t())
    up = z @ lp.w_up.t()
    return (gate * up) @ lp.w_down.t()


def rope_1d(k_or_q: torch.Tensor, positions: torch.Tensor, inv_freq: torch.Tensor) -> torch.Tensor:
    """Apply half-split RoPE to [heads, seq_len, head_dim] tensor."""
    return apply_rope_exact(k_or_q.unsqueeze(0), positions, inv_freq.to(torch.float64)).squeeze(0)


def rope_delta_1d(k_cached: torch.Tensor, delta_pos: int, inv_freq: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """Apply relative RoPE shift to [kv_heads, seq_len, head_dim] cached tensor."""
    compute_dt = torch.float64 if dtype == torch.float64 else torch.float32
    return apply_rope_delta_kernel(k_cached.unsqueeze(0), inv_freq, delta_pos, compute_dtype=compute_dt).squeeze(0)


@dataclass
class ForwardTrace:
    hidden_per_layer: list[list[torch.Tensor]]  # [L+1][num_blocks] -> [len_b, d] (layer 0 = embeddings)
    final_norm_blocks: list[torch.Tensor]  # [num_blocks] -> post-final-RMSNorm [len_b, d]
    kv_cache_k: list[list[torch.Tensor]]  # [L][num_blocks] -> [H_kv, len_b, d_h]
    kv_cache_v: list[list[torch.Tensor]]  # [L][num_blocks] -> [H_kv, len_b, d_h]
    influence_matrix: torch.Tensor  # [num_blocks, num_blocks] float64
    min_v_norm: float
    r_min_attn: list[float]  # per layer minimum RMS on inputs
    r_min_mlp: list[float]
    r_min_final: float


def run_blockwise_forward(
    model: SyntheticTransformer,
    blocks_emb: list[torch.Tensor],
    record_taint: bool = True,
) -> ForwardTrace:
    """Run exact causal block-by-block forward pass and record online attention influence."""
    dtype = blocks_emb[0].dtype
    num_blocks = len(blocks_emb)
    group_size = model.num_heads // model.num_kv_heads

    hidden_per_layer: list[list[torch.Tensor]] = [[b.clone() for b in blocks_emb]]
    kv_cache_k: list[list[torch.Tensor]] = [[] for _ in range(model.num_layers)]
    kv_cache_v: list[list[torch.Tensor]] = [[] for _ in range(model.num_layers)]

    num_acc = torch.zeros((model.num_layers, model.num_heads, num_blocks, num_blocks), dtype=torch.float64)
    den_acc = torch.zeros((model.num_layers, model.num_heads, num_blocks), dtype=torch.float64)
    min_v_norm = float("inf")
    r_min_attn: list[float] = []
    r_min_mlp: list[float] = []

    # Precompute absolute token spans for blocks
    spans: list[tuple[int, int]] = []
    cursor = 0
    for b in blocks_emb:
        spans.append((cursor, cursor + b.shape[0]))
        cursor += b.shape[0]

    cur_blocks = [b.clone() for b in blocks_emb]
    for l_idx, lp in enumerate(model.layers):
        next_blocks: list[torch.Tensor] = []
        layer_r_attn = float("inf")
        layer_r_mlp = float("inf")

        for u in range(num_blocks):
            x_u = cur_blocks[u]  # [n_u, d]
            s_u, e_u = spans[u]
            pos_u = torch.arange(s_u, e_u, device=DEVICE, dtype=torch.long)

            rms_a = torch.sqrt(x_u.to(torch.float64).pow(2).mean(dim=-1) + model.eps_rms)
            layer_r_attn = min(layer_r_attn, float(rms_a.min().item()))
            z_u = rms_norm(x_u, lp.gamma_attn, model.eps_rms)

            # Project Q: [H, n_u, d_h], K/V: [H_kv, n_u, d_h]
            q_u = torch.einsum("nd,hkd->hnk", z_u, lp.w_q)
            k_u = torch.einsum("nd,hkd->hnk", z_u, lp.w_k)
            v_u = torch.einsum("nd,hkd->hnk", z_u, lp.w_v)

            q_rot = rope_1d(q_u, pos_u, model.inv_freq)
            k_rot = rope_1d(k_u, pos_u, model.inv_freq)

            kv_cache_k[l_idx].append(k_rot)
            kv_cache_v[l_idx].append(v_u)
            if u < num_blocks - 1:  # prefix blocks (exclude terminal query block from source v_min)
                v_norms_blk = torch.linalg.vector_norm(v_u.to(torch.float64), ord=2, dim=-1)
                min_v_norm = min(min_v_norm, float(v_norms_blk.min().item()))

            k_cat = torch.cat(kv_cache_k[l_idx][: u + 1], dim=1)  # [H_kv, e_u, d_h]
            v_cat = torch.cat(kv_cache_v[l_idx][: u + 1], dim=1)
            k_rep = k_cat.repeat_interleave(group_size, dim=0)  # [H, e_u, d_h]
            v_rep = v_cat.repeat_interleave(group_size, dim=0)

            scores = torch.matmul(q_rot.to(torch.float64), k_rep.to(torch.float64).transpose(-1, -2)) / math.sqrt(
                model.head_dim
            )
            j_idx = pos_u.view(1, -1, 1)
            i_idx = torch.arange(0, e_u, device=DEVICE, dtype=torch.long).view(1, 1, -1)
            scores = scores.masked_fill(i_idx > j_idx, float("-inf"))
            probs = F.softmax(scores, dim=-1, dtype=torch.float64)  # [H, n_u, e_u]

            o_heads = torch.matmul(probs.to(dtype), v_rep)  # [H, n_u, d_h]
            if record_taint and u > 0:
                o_64 = torch.matmul(probs, v_rep.to(torch.float64))
                den_acc[l_idx, :, u] = torch.linalg.vector_norm(o_64, ord=2, dim=-1).sum(dim=-1)
                v_norms_full = torch.linalg.vector_norm(v_rep.to(torch.float64), ord=2, dim=-1)  # [H, e_u]
                weighted = probs.sum(dim=1) * v_norms_full  # [H, e_u]
                for m in range(0, u):
                    sm, em = spans[m]
                    num_acc[l_idx, :, u, m] = weighted[:, sm:em].sum(dim=-1)

            o_flat = o_heads.permute(1, 0, 2).reshape(x_u.shape[0], model.d_model)
            y_u = x_u + (o_flat @ lp.w_o.t())

            rms_m = torch.sqrt(y_u.to(torch.float64).pow(2).mean(dim=-1) + model.eps_rms)
            layer_r_mlp = min(layer_r_mlp, float(rms_m.min().item()))
            z_mlp = rms_norm(y_u, lp.gamma_mlp, model.eps_rms)
            h_u = y_u + swiglu_mlp(z_mlp, lp)
            next_blocks.append(h_u)

        r_min_attn.append(layer_r_attn)
        r_min_mlp.append(layer_r_mlp)
        cur_blocks = next_blocks
        hidden_per_layer.append([b.clone() for b in cur_blocks])

    r_min_final = float("inf")
    final_norm_blocks: list[torch.Tensor] = []
    for b in cur_blocks:
        rms_f = torch.sqrt(b.to(torch.float64).pow(2).mean(dim=-1) + model.eps_rms)
        r_min_final = min(r_min_final, float(rms_f.min().item()))
        final_norm_blocks.append(rms_norm(b, model.gamma_final, model.eps_rms))

    inf_mat = torch.zeros((num_blocks, num_blocks), dtype=torch.float64)
    if record_taint:
        for u in range(1, num_blocks):
            den = den_acc[:, :, u] + model.eps_taint
            for m in range(0, u):
                inf_mat[u, m] = (num_acc[:, :, u, m] / den).max()

    return ForwardTrace(
        hidden_per_layer=hidden_per_layer,
        final_norm_blocks=final_norm_blocks,
        kv_cache_k=kv_cache_k,
        kv_cache_v=kv_cache_v,
        influence_matrix=inf_mat,
        min_v_norm=min_v_norm,
        r_min_attn=r_min_attn,
        r_min_mlp=r_min_mlp,
        r_min_final=r_min_final,
    )


def compute_transitive_taint(inf_mat: torch.Tensor, src_idx: int, num_prefix_blocks: int) -> list[float]:
    """Exact MESI-KV upper-triangular DAG transitive taint recurrence."""
    taint = [0.0] * num_prefix_blocks
    for u in range(src_idx + 1, num_prefix_blocks):
        direct = float(inf_mat[u, src_idx].item())
        via = 0.0
        for m in range(src_idx + 1, u):
            via = max(via, float(inf_mat[u, m].item()) * taint[m])
        taint[u] = direct + via
    return taint


def run_surgical_mesi_kv(
    model: SyntheticTransformer,
    pre_trace: ForwardTrace,
    post_blocks_emb: list[torch.Tensor],
    src_idx: int,
    delta_len: int,
    taint_scores: list[float],
    tau_kv: float,
) -> tuple[torch.Tensor, set[int]]:
    """Execute MESI-KV surgical reconciliation + terminal query block evaluation."""
    dtype = post_blocks_emb[0].dtype
    num_total = len(post_blocks_emb)  # M prefix blocks + 1 query block T
    m_prefix = num_total - 1
    group_size = model.num_heads // model.num_kv_heads

    dirty_set = {u for u in range(src_idx + 1, m_prefix) if taint_scores[u] > tau_kv}
    recompute_set = {src_idx} | dirty_set | {m_prefix}

    spans: list[tuple[int, int]] = []
    cursor = 0
    for b in post_blocks_emb:
        spans.append((cursor, cursor + b.shape[0]))
        cursor += b.shape[0]

    # Active hidden states for recomputed blocks
    active_hidden: dict[int, torch.Tensor] = {u: post_blocks_emb[u].clone() for u in recompute_set}
    surg_k: list[list[torch.Tensor]] = [[] for _ in range(model.num_layers)]
    surg_v: list[list[torch.Tensor]] = [[] for _ in range(model.num_layers)]

    for l_idx, lp in enumerate(model.layers):
        for u in range(num_total):
            if u < src_idx:
                # Unmodified prefix block before mutation
                surg_k[l_idx].append(pre_trace.kv_cache_k[l_idx][u].clone())
                surg_v[l_idx].append(pre_trace.kv_cache_v[l_idx][u].clone())
            elif u not in recompute_set:
                # Retained clean suffix block: apply relative RoPE shift R_Delta to cached keys!
                k_sh = rope_delta_1d(pre_trace.kv_cache_k[l_idx][u], delta_len, model.inv_freq, dtype)
                v_sh = pre_trace.kv_cache_v[l_idx][u].clone()
                surg_k[l_idx].append(k_sh)
                surg_v[l_idx].append(v_sh)
            else:
                # Surgically recomputed block (B_s', dirty B_u in D(tau_kv), or query B_T)
                x_u = active_hidden[u]
                s_u, e_u = spans[u]
                pos_u = torch.arange(s_u, e_u, device=DEVICE, dtype=torch.long)
                z_u = rms_norm(x_u, lp.gamma_attn, model.eps_rms)

                q_u = torch.einsum("nd,hkd->hnk", z_u, lp.w_q)
                k_u = torch.einsum("nd,hkd->hnk", z_u, lp.w_k)
                v_u = torch.einsum("nd,hkd->hnk", z_u, lp.w_v)

                q_rot = rope_1d(q_u, pos_u, model.inv_freq)
                k_rot = rope_1d(k_u, pos_u, model.inv_freq)
                surg_k[l_idx].append(k_rot)
                surg_v[l_idx].append(v_u)

                k_cat = torch.cat(surg_k[l_idx][: u + 1], dim=1)
                v_cat = torch.cat(surg_v[l_idx][: u + 1], dim=1)
                k_rep = k_cat.repeat_interleave(group_size, dim=0)
                v_rep = v_cat.repeat_interleave(group_size, dim=0)

                scores = torch.matmul(q_rot.to(torch.float64), k_rep.to(torch.float64).transpose(-1, -2)) / math.sqrt(
                    model.head_dim
                )
                j_idx = pos_u.view(1, -1, 1)
                i_idx = torch.arange(0, e_u, device=DEVICE, dtype=torch.long).view(1, 1, -1)
                scores = scores.masked_fill(i_idx > j_idx, float("-inf"))
                probs = F.softmax(scores, dim=-1, dtype=torch.float64).to(dtype)

                o_heads = torch.matmul(probs, v_rep)
                o_flat = o_heads.permute(1, 0, 2).reshape(x_u.shape[0], model.d_model)
                y_u = x_u + (o_flat @ lp.w_o.t())
                z_mlp = rms_norm(y_u, lp.gamma_mlp, model.eps_rms)
                active_hidden[u] = y_u + swiglu_mlp(z_mlp, lp)

    h_t_final = rms_norm(active_hidden[m_prefix], model.gamma_final, model.eps_rms)
    return h_t_final, dirty_set


def spectral_norm(mat: torch.Tensor) -> float:
    return float(torch.linalg.matrix_norm(mat.to(torch.float64), ord=2).item())


def max_row_l2_norm(mat: torch.Tensor) -> float:
    return float(torch.linalg.vector_norm(mat.to(torch.float64), ord=2, dim=-1).max().item())


def compute_rope_chordal_factor(delta_len: int, inv_freq: torch.Tensor) -> float:
    """Exact operator norm ||I - R(Delta, theta)||_2 = max_m 2 |sin(Delta * theta_m / 2)| in [0, 2]."""
    if delta_len == 0:
        return 0.0
    half_angles = 0.5 * float(abs(delta_len)) * inv_freq.to(torch.float64)
    return float((2.0 * torch.sin(half_angles).abs()).max().item())


def compute_closed_form_c_l_and_eps(
    model: SyntheticTransformer,
    pre_trace: ForwardTrace,
    oracle_trace: ForwardTrace,
    m_prefix_blocks: int,
    b_max: int,
    len_bs_pre: int,
    len_bs_post: int,
    delta_len: int,
    src_idx: int = 0,
) -> tuple[float, float, float, dict[str, Any]]:
    """Compute exact closed-form C_L, D_L (interior p2s RoPE drift gain), and eps_fp16(Delta) from Theorem 1."""
    group_size = model.num_heads // model.num_kv_heads
    sqrt_d = math.sqrt(model.d_model)
    sqrt_dh = math.sqrt(model.head_dim)
    sqrt_eps = math.sqrt(model.eps_rms)
    v_min = max(pre_trace.min_v_norm, 1e-12)

    iota_max = 0.0
    for u_i in range(src_idx + 2, m_prefix_blocks):
        for m_i in range(src_idx + 1, u_i):
            iota_max = max(iota_max, float(pre_trace.influence_matrix[u_i, m_i].item()))

    c_tilde = 0.0
    c_surg = 0.0
    d_tilde = 0.0
    d_surg = 0.0
    eps_rope_acc = 0.0
    per_layer_consts: list[dict[str, float]] = []

    for l_idx, lp in enumerate(model.layers):
        ga_inf = float(lp.gamma_attn.to(torch.float64).abs().max().item())
        gm_inf = float(lp.gamma_mlp.to(torch.float64).abs().max().item())
        l_rms_attn = (2.0 * ga_inf) / (oracle_trace.r_min_attn[l_idx] + sqrt_eps)
        l_rms_mlp = (2.0 * gm_inf) / (oracle_trace.r_min_mlp[l_idx] + sqrt_eps)

        # SwiGLU Lipschitz constant on Pre-RMSNorm ball ||z||_2 <= ||gamma_mlp||_inf * sqrt(d)
        r_mlp = gm_inf * sqrt_d
        w_down_2 = spectral_norm(lp.w_down)
        w_gate_2 = spectral_norm(lp.w_gate)
        w_up_2 = spectral_norm(lp.w_up)
        w_gate_2inf = max_row_l2_norm(lp.w_gate)
        w_up_2inf = max_row_l2_norm(lp.w_up)
        l_swiglu = w_down_2 * (KAPPA_SILU * w_gate_2 * w_up_2inf + w_gate_2inf * w_up_2) * r_mlp
        alpha_mlp = 1.0 + l_swiglu * l_rms_mlp

        # Per-head attention constants
        r_attn = ga_inf * sqrt_d
        w_o_2 = spectral_norm(lp.w_o)
        kq_sq_sum = 0.0
        kkv_sq_sum = 0.0
        mu_dir_sq_sum = 0.0
        mu_ind_sq_sum = 0.0
        mu_p2s_sq_sum = 0.0
        rope_head_sq_sum = 0.0

        for h in range(model.num_heads):
            hbar = h // group_size
            wq_2 = spectral_norm(lp.w_q[h])
            wk_2 = spectral_norm(lp.w_k[hbar])
            wv_2 = spectral_norm(lp.w_v[hbar])

            beta_q = wq_2 * r_attn
            beta_k = wk_2 * r_attn
            beta_v = wv_2 * r_attn

            kq = (beta_v * beta_k / sqrt_dh) * wq_2
            kkv = (beta_v * beta_q / sqrt_dh) * wk_2 + wv_2
            kq_sq_sum += kq * kq
            kkv_sq_sum += kkv * kkv

            lam_mut = max(1.0, len_bs_post / max(len_bs_pre, 1)) * math.exp(2.0 * beta_q * beta_k / sqrt_dh)
            lam_osc = max(1.0, len_bs_pre / max(len_bs_post, 1)) * math.exp(4.0 * beta_q * beta_k / sqrt_dh)
            d_max = b_max * beta_v + model.eps_taint

            mu_dir = (1.0 + ((1.0 + 2.0 * lam_mut) * beta_v) / v_min) * d_max
            mu_ind = (
                lam_osc
                * (d_max / v_min)
                * l_rms_attn
                * ((2.0 * beta_v * beta_q / sqrt_dh) * wk_2 + wv_2)
            )
            mu_p2s = lam_osc * (d_max / v_min) * (2.0 * beta_v * beta_q * beta_k / sqrt_dh)
            mu_dir_sq_sum += mu_dir * mu_dir
            mu_ind_sq_sum += mu_ind * mu_ind
            mu_p2s_sq_sum += mu_p2s * mu_p2s

            # FP16 RoPE shift rounding per head: ||Delta k||_2 <= sqrt(2) u_16 beta_k
            rope_h = (beta_v * beta_q / sqrt_dh) * (math.sqrt(2.0) * U_FP16 * beta_k)
            rope_head_sq_sum += rope_h * rope_h

        l_attn_ctx = w_o_2 * l_rms_attn * math.sqrt(b_max * kkv_sq_sum)
        l_attn_self = w_o_2 * l_rms_attn * (math.sqrt(kq_sq_sum) + math.sqrt(b_max * kkv_sq_sum))
        gamma_dir = w_o_2 * math.sqrt(mu_dir_sq_sum)
        gamma_ind = w_o_2 * math.sqrt(mu_ind_sq_sum)
        gamma_p2s = w_o_2 * math.sqrt(mu_p2s_sq_sum)

        # Layerwise recursion (note: at l_idx == 0, c_tilde == c_surg == d_tilde == d_surg == 0 => c_surg_next == d_surg_next == 0!)
        m_inter = max(0, m_prefix_blocks - 2)
        c_surg_next = alpha_mlp * ((1.0 + l_attn_self) * c_surg + l_attn_ctx * max(c_tilde, c_surg))
        c_tilde_next = alpha_mlp * (
            (1.0 + l_attn_self) * c_tilde + max(gamma_dir, m_inter * gamma_ind * c_tilde)
        )
        d_surg_next = alpha_mlp * ((1.0 + l_attn_self) * d_surg + l_attn_ctx * max(d_tilde, d_surg))
        d_tilde_next = alpha_mlp * (
            (1.0 + l_attn_self + m_inter * iota_max * gamma_ind) * d_tilde + gamma_p2s
        )

        # FP16 RoPE + arithmetic rounding propagation
        rope_step = (w_o_2 * math.sqrt(b_max * rope_head_sq_sum)) if delta_len != 0 else 0.0
        arith_step = 8.0 * U_FP16 * math.sqrt(b_max * model.d_model) * (1.0 + w_o_2 + w_down_2)
        eps_rope_acc = alpha_mlp * ((1.0 + l_attn_self + l_attn_ctx) * eps_rope_acc + rope_step + arith_step)

        c_surg = c_surg_next
        c_tilde = c_tilde_next
        d_surg = d_surg_next
        d_tilde = d_tilde_next
        per_layer_consts.append(
            {
                "layer": l_idx + 1,
                "L_rms_attn": round(l_rms_attn, 4),
                "L_SwiGLU": round(l_swiglu, 4),
                "L_attn_self": round(l_attn_self, 4),
                "L_attn_ctx": round(l_attn_ctx, 4),
                "C_tilde_l": round(c_tilde, 4),
                "C_l": round(c_surg, 4),
                "D_tilde_l": round(d_tilde, 4),
                "D_l": round(d_surg, 4),
            }
        )

    gf_inf = float(model.gamma_final.to(torch.float64).abs().max().item())
    l_rms_final = (2.0 * gf_inf) / (oracle_trace.r_min_final + sqrt_eps)
    c_final = l_rms_final * c_surg
    d_final = l_rms_final * d_surg
    eps_fp16_total = l_rms_final * eps_rope_acc + 2.0 * U_FP16 * gf_inf * math.sqrt(b_max * model.d_model)

    return c_final, d_final, eps_fp16_total, {"L_rms_final": round(l_rms_final, 4), "layers": per_layer_consts}


def verify_theorem_1_and_corollary(num_trajectories: int = 300, seed: int = 2026) -> dict[str, Any]:
    """Run randomized mutated trajectories (root Delta!=0, interior Delta=0, interior Delta!=0) in FP64 and FP16."""
    model_64 = SyntheticTransformer.build(
        num_layers=2, d_model=16, num_heads=4, num_kv_heads=2, d_ff=32, vocab_size=48, dtype=torch.float64, seed=101
    )
    model_16 = SyntheticTransformer(
        num_layers=model_64.num_layers,
        d_model=model_64.d_model,
        num_heads=model_64.num_heads,
        num_kv_heads=model_64.num_kv_heads,
        head_dim=model_64.head_dim,
        d_ff=model_64.d_ff,
        vocab_size=model_64.vocab_size,
        eps_rms=model_64.eps_rms,
        eps_taint=model_64.eps_taint,
        inv_freq=model_64.inv_freq,
        layers=[
            LayerParams(
                lp.gamma_attn.to(torch.float16),
                lp.w_q.to(torch.float16),
                lp.w_k.to(torch.float16),
                lp.w_v.to(torch.float16),
                lp.w_o.to(torch.float16),
                lp.gamma_mlp.to(torch.float16),
                lp.w_gate.to(torch.float16),
                lp.w_up.to(torch.float16),
                lp.w_down.to(torch.float16),
            )
            for lp in model_64.layers
        ],
        gamma_final=model_64.gamma_final.to(torch.float16),
        w_lm=model_64.w_lm.to(torch.float16),
    )
    w_lm_norm_64 = spectral_norm(model_64.w_lm)

    tau_grid = [0.02, 0.04, 0.07, 0.12, 0.20, 0.35]
    gen = torch.Generator(device=DEVICE)
    gen.manual_seed(seed)

    # Verify exact C_1 = D_1 = 0 property on an L=1 model for BOTH root (s=0) AND interior (s=2, Delta=+3)!
    model_l1 = SyntheticTransformer.build(num_layers=1, d_model=16, dtype=torch.float64, seed=77)
    b_pre_l1 = [torch.randn(4, 16, generator=gen, dtype=torch.float64) for _ in range(6)]
    b_post_l1 = [torch.randn(7, 16, generator=gen, dtype=torch.float64)] + [b.clone() for b in b_pre_l1[1:]]
    tr_pre_l1 = run_blockwise_forward(model_l1, b_pre_l1)
    tr_ora_l1 = run_blockwise_forward(model_l1, b_post_l1, record_taint=False)
    taint_l1 = compute_transitive_taint(tr_pre_l1.influence_matrix, 0, 5)
    h_surg_l1, _ = run_surgical_mesi_kv(model_l1, tr_pre_l1, b_post_l1, 0, 3, taint_l1, tau_kv=10.0)
    l1_zero_err = float(torch.linalg.matrix_norm(h_surg_l1 - tr_ora_l1.final_norm_blocks[-1], ord="fro").item())
    assert l1_zero_err < 1e-13, f"Expected exact zero error at L=1 (s=0), got {l1_zero_err}"

    b_post_l1_int = [b.clone() for b in b_pre_l1[:2]] + [torch.randn(7, 16, generator=gen, dtype=torch.float64)] + [
        b.clone() for b in b_pre_l1[3:]
    ]
    tr_ora_l1_int = run_blockwise_forward(model_l1, b_post_l1_int, record_taint=False)
    taint_l1_int = compute_transitive_taint(tr_pre_l1.influence_matrix, 2, 5)
    h_surg_l1_int, _ = run_surgical_mesi_kv(model_l1, tr_pre_l1, b_post_l1_int, 2, 3, taint_l1_int, tau_kv=10.0)
    l1_int_zero_err = float(
        torch.linalg.matrix_norm(h_surg_l1_int - tr_ora_l1_int.final_norm_blocks[-1], ord="fro").item()
    )
    assert l1_int_zero_err < 1e-13, f"Expected exact zero error at L=1 (interior s=2, Delta=+3), got {l1_int_zero_err}"

    fp64_bound_violations = 0
    fp16_bound_violations = 0
    int_varlen_fp64_violations = 0
    int_varlen_fp16_violations = 0
    int_varlen_evaluations = 0
    cor11_fp64_violations = 0
    cor11_fp16_violations = 0
    cor11_fp64_certified_cases = 0
    cor11_fp64_partial_recompute_certified = 0
    cor11_fp16_certified_cases = 0
    total_evaluations = 0

    max_fp64_tightness_ratio = 0.0
    max_fp16_tightness_ratio = 0.0
    c_l_samples: list[float] = []
    d_l_samples: list[float] = []
    psi_l_int_samples: list[float] = []
    eps_fp16_samples: list[float] = []
    sample_layer_consts: dict[str, Any] = {}

    m_prefix = 6  # B_0 .. B_5 plus query B_T (index 6)
    for traj_idx in range(num_trajectories):
        # Balanced 3-regime sweep:
        #  0. Root variable-length mutations (src_idx = 0, Delta in {-1, +1, +2})
        #  1. Interior same-length mutations (src_idx in {1, 2}, Delta = 0)
        #  2. Interior variable-length mutations (src_idx in {1, 2}, Delta in {-1, +1, +2})
        regime_mod = traj_idx % 3
        if regime_mod == 0:
            src_idx = 0
            len_pre = 2
            delta_len = [-1, 1, 2, -1, 1][traj_idx % 5]
            len_post = len_pre + delta_len
        elif regime_mod == 1:
            src_idx = 1 + ((traj_idx // 3) % 2)
            len_pre = 2
            delta_len = 0
            len_post = 2
        else:
            src_idx = 1 + ((traj_idx // 3) % 2)
            len_pre = 2
            delta_len = [-1, 1, 2, -1, 1][traj_idx % 5]
            len_post = len_pre + delta_len

        # Construct realistic structured embeddings with semantic topic separation:
        # Topic A (+1 across coords: source module + note-taking turn + query) vs
        # Topic B (-1 across coords: unrelated distractor modules)
        note_idx = min(src_idx + 2, m_prefix - 1)
        topic_a = torch.ones(model_64.d_model, dtype=torch.float64) * 1.5
        topic_b = -torch.ones(model_64.d_model, dtype=torch.float64) * 1.5

        blocks_pre_64: list[torch.Tensor] = []
        for u in range(m_prefix + 1):
            blen = len_pre if u == src_idx else (2 if u == note_idx else (12 if u < m_prefix else 2))
            noise = 0.35 * torch.randn(blen, model_64.d_model, generator=gen, dtype=torch.float64)
            if u in (src_idx, note_idx, m_prefix):
                blk = topic_a.unsqueeze(0) + noise
            else:
                blk = topic_b.unsqueeze(0) + noise
            blocks_pre_64.append(blk)

        # Mutate B_s -> B_s' within Topic A (value/symbol update in config.py)
        mut_blk_64 = topic_a.unsqueeze(0) + 0.45 * torch.randn(
            len_post, model_64.d_model, generator=gen, dtype=torch.float64
        )
        blocks_post_64 = [
            (mut_blk_64 if u == src_idx else b.clone()) for u, b in enumerate(blocks_pre_64)
        ]

        blocks_pre_16 = [b.to(torch.float16) for b in blocks_pre_64]
        blocks_post_16 = [b.to(torch.float16) for b in blocks_post_64]

        pre_64 = run_blockwise_forward(model_64, blocks_pre_64, record_taint=True)
        ora_64 = run_blockwise_forward(model_64, blocks_post_64, record_taint=False)
        taint_64 = compute_transitive_taint(pre_64.influence_matrix, src_idx, m_prefix)

        pre_16 = run_blockwise_forward(model_16, blocks_pre_16, record_taint=True)
        ora_16 = run_blockwise_forward(model_16, blocks_post_16, record_taint=False)
        taint_16 = compute_transitive_taint(pre_16.influence_matrix, src_idx, m_prefix)

        b_max = max(b.shape[0] for b in blocks_post_64)
        c_l, d_l, eps_16, layer_meta = compute_closed_form_c_l_and_eps(
            model_64, pre_64, ora_64, m_prefix, b_max, len_pre, len_post, delta_len, src_idx=src_idx
        )
        omega_delta = compute_rope_chordal_factor(delta_len, model_64.inv_freq)
        pi_s_64 = (
            max(float(pre_64.influence_matrix[u_i, :src_idx].sum().item()) for u_i in range(src_idx + 1, m_prefix))
            if src_idx > 0
            else 0.0
        )
        pi_s_16 = (
            max(float(pre_16.influence_matrix[u_i, :src_idx].sum().item()) for u_i in range(src_idx + 1, m_prefix))
            if src_idx > 0
            else 0.0
        )

        c_l_samples.append(c_l)
        d_l_samples.append(d_l)
        eps_fp16_samples.append(eps_16)
        if traj_idx == 0:
            sample_layer_consts = layer_meta

        # Oracle logits & top-1 / top-2 margin on final query token
        h_ora_64 = ora_64.final_norm_blocks[-1]
        z_ora_64 = h_ora_64[-1] @ model_64.w_lm.t()
        top2_64 = torch.topk(z_ora_64, k=2)
        margin_64 = float((top2_64.values[0] - top2_64.values[1]).item())
        top1_ora_64 = int(top2_64.indices[0].item())

        h_ora_16 = ora_16.final_norm_blocks[-1]
        z_ora_16 = h_ora_16[-1].to(torch.float64) @ model_16.w_lm.to(torch.float64).t()
        top2_16 = torch.topk(z_ora_16, k=2)
        margin_16 = float((top2_16.values[0] - top2_16.values[1]).item())
        top1_ora_16 = int(top2_16.indices[0].item())

        num_suffix_candidates = m_prefix - (src_idx + 1)
        for tau_kv in tau_grid:
            total_evaluations += 1
            if regime_mod == 2:
                int_varlen_evaluations += 1

            # --- FP64 Check ---
            h_hat_64, dirty_64 = run_surgical_mesi_kv(
                model_64, pre_64, blocks_post_64, src_idx, delta_len, taint_64, tau_kv
            )
            has_clean_64 = len(dirty_64) < num_suffix_candidates
            psi_64 = (d_l * omega_delta * pi_s_64) if (src_idx > 0 and delta_len != 0 and has_clean_64) else 0.0
            if regime_mod == 2 and has_clean_64:
                psi_l_int_samples.append(psi_64)

            frob_err_64 = float(torch.linalg.matrix_norm(h_hat_64 - h_ora_64, ord="fro").item())
            bound_64 = c_l * tau_kv + psi_64
            if frob_err_64 > bound_64 + 1e-12:
                fp64_bound_violations += 1
                if regime_mod == 2:
                    int_varlen_fp64_violations += 1
            if bound_64 > 0:
                max_fp64_tightness_ratio = max(max_fp64_tightness_ratio, frob_err_64 / bound_64)

            if margin_64 > 2.0 * w_lm_norm_64 * bound_64:
                cor11_fp64_certified_cases += 1
                if has_clean_64:
                    cor11_fp64_partial_recompute_certified += 1
                z_hat_64 = h_hat_64[-1] @ model_64.w_lm.t()
                if int(z_hat_64.argmax().item()) != top1_ora_64:
                    cor11_fp64_violations += 1

            # --- FP16 Check ---
            h_hat_16, dirty_16 = run_surgical_mesi_kv(
                model_16, pre_16, blocks_post_16, src_idx, delta_len, taint_16, tau_kv
            )
            has_clean_16 = len(dirty_16) < num_suffix_candidates
            psi_16 = (d_l * omega_delta * pi_s_16) if (src_idx > 0 and delta_len != 0 and has_clean_16) else 0.0
            frob_err_16 = float(
                torch.linalg.matrix_norm(h_hat_16.to(torch.float64) - h_ora_16.to(torch.float64), ord="fro").item()
            )
            bound_16 = c_l * tau_kv + psi_16 + eps_16
            if frob_err_16 > bound_16 + 1e-9:
                fp16_bound_violations += 1
                if regime_mod == 2:
                    int_varlen_fp16_violations += 1
            if bound_16 > 0:
                max_fp16_tightness_ratio = max(max_fp16_tightness_ratio, frob_err_16 / bound_16)

            if margin_16 > 2.0 * w_lm_norm_64 * bound_16:
                cor11_fp16_certified_cases += 1
                z_hat_16 = h_hat_16[-1].to(torch.float64) @ model_16.w_lm.to(torch.float64).t()
                if int(z_hat_16.argmax().item()) != top1_ora_16:
                    cor11_fp16_violations += 1

    assert fp64_bound_violations == 0, f"Theorem 1 FP64 bound violated {fp64_bound_violations} times!"
    assert fp16_bound_violations == 0, f"Theorem 1 FP16 bound violated {fp16_bound_violations} times!"
    assert cor11_fp64_violations == 0, f"Corollary 1.1 FP64 violated {cor11_fp64_violations} times!"
    assert cor11_fp16_violations == 0, f"Corollary 1.1 FP16 violated {cor11_fp16_violations} times!"
    assert cor11_fp64_partial_recompute_certified > 0, "Corollary 1.1 was never exercised on partial recompute!"

    return {
        "num_trajectories": num_trajectories,
        "tau_grid": tau_grid,
        "total_trajectory_threshold_pairs": total_evaluations,
        "interior_varlen_trajectory_threshold_pairs": int_varlen_evaluations,
        "layer_1_exact_zero_error_fp64": l1_zero_err,
        "layer_1_interior_varlen_zero_error_fp64": l1_int_zero_err,
        "mean_closed_form_C_L": round(sum(c_l_samples) / len(c_l_samples), 4),
        "mean_closed_form_D_L": round(sum(d_l_samples) / len(d_l_samples), 4),
        "mean_interior_varlen_Psi_L": round(sum(psi_l_int_samples) / max(1, len(psi_l_int_samples)), 4),
        "min_closed_form_C_L": round(min(c_l_samples), 4),
        "max_closed_form_C_L": round(max(c_l_samples), 4),
        "mean_eps_fp16": round(sum(eps_fp16_samples) / len(eps_fp16_samples), 6),
        "fp64_bound_violations": fp64_bound_violations,
        "fp16_bound_violations": fp16_bound_violations,
        "interior_varlen_fp64_violations": int_varlen_fp64_violations,
        "interior_varlen_fp16_violations": int_varlen_fp16_violations,
        "max_fp64_empirical_to_bound_ratio": max_fp64_tightness_ratio,
        "max_fp16_empirical_to_bound_ratio": max_fp16_tightness_ratio,
        "corollary_1_1": {
            "w_lm_spectral_norm": round(w_lm_norm_64, 4),
            "fp64_certified_cases": cor11_fp64_certified_cases,
            "fp64_partial_recompute_certified_cases": cor11_fp64_partial_recompute_certified,
            "fp64_greedy_token_mismatch_violations": cor11_fp64_violations,
            "fp16_certified_cases": cor11_fp16_certified_cases,
            "fp16_greedy_token_mismatch_violations": cor11_fp16_violations,
        },
        "sample_trajectory_layer_constants": sample_layer_consts,
    }


# ===========================================================================
# 3. Lemma 1: Extreme-Value Order-Statistic Calibration Across Model Scales
# ===========================================================================


def verify_lemma_1_monte_carlo(num_trials: int = 10_000, delta_target: float = 0.05, seed: int = 2026) -> dict[str, Any]:
    """Verify upward drift of max_{l,h} Z_{l,h} vs Lemma 1 scale-invariant calibration across 3B/7B/14B."""
    gen = torch.Generator(device=DEVICE)
    gen.manual_seed(seed)

    scales = [
        ("Qwen2.5-3B", 36, 16),        # M_LH = 576
        ("Qwen2.5-7B", 28, 28),        # M_LH = 784
        ("Qwen2.5-Coder-14B", 48, 40), # M_LH = 1,920
        ("Reference-70B", 80, 64),     # M_LH = 5,120 (extra scale stress test)
    ]

    # Null background parameters calibrated to match clean distractor blocks on Qwen2.5:
    # Base head influence mean mu_0 = 0.030, sub-Gaussian scale sigma_0 = 0.0335
    mu_0 = 0.030
    sigma_0 = 0.0335
    c_0_subgamma = 0.004  # Skewness scale for sub-Gamma regime

    # Fixed uncalibrated threshold tuned so FPR is ~4-6% at smallest scale, drifting upward with ln(LH)
    # Specifically choose fixed_tau = mu_0 + sigma_0 * sqrt(2 ln(576)) = 0.1499 (~0.15 default pilot tau_kv!)
    fixed_uncalibrated_tau = 0.15

    gaussian_results: dict[str, Any] = {}
    subgamma_correlated_results: dict[str, Any] = {}

    for model_name, n_layers, n_heads in scales:
        m_lh = n_layers * n_heads

        # --- Regime 1: i.i.d. Sub-Gaussian Null Z_{l,h} ~ N(mu_0, sigma_0^2) ---
        z_gauss = mu_0 + sigma_0 * torch.randn(num_trials, m_lh, generator=gen, dtype=torch.float64)
        max_gauss = z_gauss.max(dim=-1).values
        emp_mean_max = float(max_gauss.mean().item())
        asymptotic_gumbel_mean = mu_0 + sigma_0 * math.sqrt(2.0 * math.log(m_lh))

        # Fixed tau = 0.15 false positive rate
        uncal_fpr_gauss = float((max_gauss > fixed_uncalibrated_tau).to(torch.float64).mean().item())

        # Exact Lemma 1 threshold tau_kv(L, H; delta) = mu_0 + sigma_0 * sqrt(2 ln(LH / delta))
        tau_exact_gauss = mu_0 + sigma_0 * math.sqrt(2.0 * math.log(m_lh / delta_target))
        cal_fpr_exact_gauss = float((max_gauss > tau_exact_gauss).to(torch.float64).mean().item())

        # Scale-Invariant Excess Influence Score tilde{I} = max(0, I - beta(L,H)) > tilde{tau}(delta)
        beta_lh = mu_0 + sigma_0 * math.sqrt(2.0 * math.log(m_lh))
        tilde_tau = sigma_0 * math.sqrt(2.0 * math.log(1.0 / delta_target))
        excess_scores = (max_gauss - beta_lh).clamp_min(0.0)
        cal_fpr_excess_gauss = float((excess_scores > tilde_tau).to(torch.float64).mean().item())

        # Empirical Median/MAD self-calibrated variant (estimating mu_0, sigma_0 online per block!)
        med = z_gauss.median(dim=-1).values
        mad = (z_gauss - med.unsqueeze(-1)).abs().median(dim=-1).values
        sigma_hat = 1.482602218505602 * mad
        # Include finite-sample estimation inflation factor (1 + 2/sqrt(M_LH))
        tau_mad = med + sigma_hat * (1.0 + 2.5 / math.sqrt(m_lh)) * math.sqrt(2.0 * math.log(m_lh / delta_target))
        cal_fpr_mad = float((max_gauss > tau_mad).to(torch.float64).mean().item())

        assert cal_fpr_exact_gauss <= delta_target + 0.008, (
            f"Lemma 1 Gaussian FPR {cal_fpr_exact_gauss} exceeded target {delta_target}"
        )
        assert cal_fpr_excess_gauss <= delta_target + 0.008

        gaussian_results[model_name] = {
            "L": n_layers,
            "H": n_heads,
            "M_LH": m_lh,
            "empirical_E_max": round(emp_mean_max, 5),
            "theoretical_mu0_plus_sigma0_sqrt_2lnLH": round(asymptotic_gumbel_mean, 5),
            "uncalibrated_tau_0_15_fpr": round(uncal_fpr_gauss, 5),
            "calibrated_tau_exact": round(tau_exact_gauss, 5),
            "calibrated_exact_fpr": round(cal_fpr_exact_gauss, 5),
            "excess_influence_tilde_fpr": round(cal_fpr_excess_gauss, 5),
            "online_median_mad_fpr": round(cal_fpr_mad, 5),
        }

        # --- Regime 2: Correlated Sub-Gamma Null (equicorrelated Gaussian + shifted Exponential right tail) ---
        # Tests Lemma 1's key theoretical claim: union-bound calibration requires ZERO independence across heads!
        rho = 0.25
        common = torch.randn(num_trials, 1, generator=gen, dtype=torch.float64)
        idiosync = torch.randn(num_trials, m_lh, generator=gen, dtype=torch.float64)
        g_corr = math.sqrt(rho) * common + math.sqrt(1.0 - rho) * idiosync
        # Centered Exponential(1) via -ln(U) - 1 has variance 1 and sub-Gamma (sigma^2=1, c=1)
        u_unif = torch.rand(num_trials, m_lh, generator=gen, dtype=torch.float64).clamp_min(1e-12)
        exp_centered = -torch.log(u_unif) - 1.0
        # Z = mu_0 + sigma_g * g_corr + c_0 * exp_centered is (sigma_tot^2, c_0)-sub-Gamma!
        sigma_g = 0.028
        sigma_tot = math.sqrt(sigma_g**2 + c_0_subgamma**2)
        z_subgamma = mu_0 + sigma_g * g_corr + c_0_subgamma * exp_centered
        max_sg = z_subgamma.max(dim=-1).values

        uncal_fpr_sg = float((max_sg > fixed_uncalibrated_tau).to(torch.float64).mean().item())
        t_val = math.log(m_lh / delta_target)
        tau_subgamma = mu_0 + sigma_tot * math.sqrt(2.0 * t_val) + c_0_subgamma * t_val
        cal_fpr_sg = float((max_sg > tau_subgamma).to(torch.float64).mean().item())

        assert cal_fpr_sg <= delta_target + 0.005, (
            f"Correlated sub-Gamma calibrated FPR {cal_fpr_sg} exceeded {delta_target}"
        )

        subgamma_correlated_results[model_name] = {
            "M_LH": m_lh,
            "head_correlation_rho": rho,
            "empirical_E_max": round(float(max_sg.mean().item()), 5),
            "uncalibrated_tau_0_15_fpr": round(uncal_fpr_sg, 5),
            "calibrated_subgamma_tau": round(tau_subgamma, 5),
            "calibrated_subgamma_fpr": round(cal_fpr_sg, 5),
        }

    # Verify strict monotonic upward drift of uncalibrated FPR across 576 -> 784 -> 1920 -> 5120
    uncal_seq = [gaussian_results[name]["uncalibrated_tau_0_15_fpr"] for name, _, _ in scales]
    assert uncal_seq[0] < uncal_seq[1] < uncal_seq[2] < uncal_seq[3], (
        f"Expected strictly increasing uncalibrated FPR with M_LH, got {uncal_seq}"
    )

    return {
        "num_monte_carlo_trials": num_trials,
        "target_delta": delta_target,
        "null_params": {"mu_0": mu_0, "sigma_0": sigma_0, "c_0_subgamma": c_0_subgamma},
        "subgaussian_iid_scales": gaussian_results,
        "subgamma_correlated_scales": subgamma_correlated_results,
    }


# ===========================================================================
# 4. Theorem 2: Exhaustive BFS Finite-State Model Checker for MESI-KV
# ===========================================================================


@dataclass(frozen=True)
class AgentLocalState:
    """Per-agent state in concurrent MESI-KV protocol model checking.

    op_mode:
      0 = IDLE
      1 = READING_TOOL_MISS (in-flight workspace read snapped at pending_epoch)
      2 = HOLDING_WRITE_LEASE (exclusive Modified-Pending M lease on granule g)
    """

    op_mode: int = 0
    pending_epoch: int = -1
    max_seen_epoch: int = 0
    # Agent's active KV prefix blocks over (B_src, B_note, B_clean):
    # -1 means unpopulated; >= 0 is the granule epoch reflected in that block
    src_kv_ep: int = -1
    note_kv_ep: int = -1  # High-taint reasoning block: Taint(B_note, g) = 0.62 > tau_act = 0.15
    clean_kv_ep: int = -1  # Low-taint distractor block: Taint(B_clean, g) = 0.03 <= tau_kv = 0.15
    # Local coherence tag for prefix: 'I' (uninit/invalid), 'T' (tainted-stale), 'S' (shared-coherent)
    kv_tag: str = "I"


@dataclass(frozen=True)
class ProtocolGlobalState:
    ws_epoch: int  # Authoritative committed workspace epoch e_curr(g) in {0, 1, 2}
    writer_id: int  # -1 if none, else agent index holding Modified-Pending (M) lease
    tc_state: str  # ToolCache coherence state in {'I', 'S'}
    tc_epoch: int  # Granule epoch stored in ToolCache (-1 if empty)
    # Disaggregated Shared KVPool block descriptor state:
    pool_state: str  # {'I', 'T', 'S'}
    pool_src_ep: int
    pool_note_ep: int
    pool_clean_ep: int
    agents: tuple[AgentLocalState, ...]


def bfs_model_check_mesikv(
    num_agents: int = 2,
    max_epoch: int = 2,
    enable_write_invalidate_fence: bool = True,
    enable_cas_fill: bool = True,
    enable_taint_gate_on_commit: bool = True,
) -> dict[str, Any]:
    """Exhaustively explore all reachable concurrent multi-agent states via BFS."""
    init_agents = tuple(AgentLocalState() for _ in range(num_agents))
    init_state = ProtocolGlobalState(
        ws_epoch=0,
        writer_id=-1,
        tc_state="I",
        tc_epoch=-1,
        pool_state="I",
        pool_src_ep=-1,
        pool_note_ep=-1,
        pool_clean_ep=-1,
        agents=init_agents,
    )

    visited: set[ProtocolGlobalState] = {init_state}
    parent_map: dict[ProtocolGlobalState, tuple[ProtocolGlobalState | None, str]] = {init_state: (None, "INIT")}
    queue: deque[ProtocolGlobalState] = deque([init_state])

    i1_violations = 0
    i2_violations = 0
    i3_deadlock_states = 0
    first_counterexample: dict[str, Any] | None = None
    total_transitions = 0

    def reconstruct_trace(st: ProtocolGlobalState, final_action: str) -> list[str]:
        trace: list[str] = [final_action]
        cur: ProtocolGlobalState | None = st
        while cur is not None:
            prev, act = parent_map[cur]
            if prev is not None:
                trace.append(act)
            cur = prev
        trace.reverse()
        return trace

    while queue:
        st = queue.popleft()
        outgoing_count = 0

        for p in range(num_agents):
            ag = st.agents[p]

            def update_agent(
                base_st: ProtocolGlobalState, idx: int, new_ag: AgentLocalState, ** overrides: Any
            ) -> ProtocolGlobalState:
                ags = list(base_st.agents)
                ags[idx] = new_ag
                data = {
                    "ws_epoch": base_st.ws_epoch,
                    "writer_id": base_st.writer_id,
                    "tc_state": base_st.tc_state,
                    "tc_epoch": base_st.tc_epoch,
                    "pool_state": base_st.pool_state,
                    "pool_src_ep": base_st.pool_src_ep,
                    "pool_note_ep": base_st.pool_note_ep,
                    "pool_clean_ep": base_st.pool_clean_ep,
                    "agents": tuple(ags),
                }
                data.update(overrides)
                return ProtocolGlobalState(**data)

            # -----------------------------------------------------------------
            # Transition 1a: ReadTool (Hit on Shared ToolCache OR Begin Miss)
            # -----------------------------------------------------------------
            if ag.op_mode == 0:
                if st.tc_state == "S" and (not enable_write_invalidate_fence or st.writer_id == -1):
                    # ToolCache HIT! Check Invariant I1 (Zero Stale Hits & Monotonic Visibility)
                    outgoing_count += 1
                    total_transitions += 1
                    if st.tc_epoch < st.ws_epoch or st.tc_epoch < ag.max_seen_epoch:
                        i1_violations += 1
                        if first_counterexample is None:
                            first_counterexample = {
                                "invariant": "I1_ZeroStaleToolCacheHit",
                                "trace": reconstruct_trace(
                                    st,
                                    f"Agent[{p}].ReadToolHit(tc_epoch={st.tc_epoch} < ws_epoch={st.ws_epoch})",
                                ),
                            }
                    next_tag = "S" if (ag.note_kv_ep == st.tc_epoch) else ("T" if ag.note_kv_ep >= 0 else "I")
                    new_ag = AgentLocalState(
                        op_mode=0,
                        pending_epoch=-1,
                        max_seen_epoch=max(ag.max_seen_epoch, st.tc_epoch),
                        src_kv_ep=st.tc_epoch,
                        note_kv_ep=ag.note_kv_ep if ag.note_kv_ep >= 0 else st.tc_epoch,
                        clean_kv_ep=ag.clean_kv_ep if ag.clean_kv_ep >= 0 else st.tc_epoch,
                        kv_tag="S" if (ag.note_kv_ep == -1 or ag.note_kv_ep == st.tc_epoch) else next_tag,
                    )
                    nxt = update_agent(st, p, new_ag)
                    if nxt not in visited:
                        visited.add(nxt)
                        parent_map[nxt] = (st, f"Agent[{p}].ReadToolHit(e={st.tc_epoch})")
                        queue.append(nxt)

                # ToolCache MISS (or bypass): snapshot current ws_epoch for asynchronous read
                if st.tc_state != "S" or st.writer_id != -1:
                    outgoing_count += 1
                    total_transitions += 1
                    new_ag = AgentLocalState(
                        op_mode=1,
                        pending_epoch=st.ws_epoch,
                        max_seen_epoch=max(ag.max_seen_epoch, st.ws_epoch),
                        src_kv_ep=ag.src_kv_ep,
                        note_kv_ep=ag.note_kv_ep,
                        clean_kv_ep=ag.clean_kv_ep,
                        kv_tag=ag.kv_tag,
                    )
                    nxt = update_agent(st, p, new_ag)
                    if nxt not in visited:
                        visited.add(nxt)
                        parent_map[nxt] = (st, f"Agent[{p}].BeginReadToolMiss(snap_e={st.ws_epoch})")
                        queue.append(nxt)

            # -----------------------------------------------------------------
            # Transition 1b: FinishReadToolFill (completes in-flight workspace read)
            # -----------------------------------------------------------------
            if ag.op_mode == 1:
                outgoing_count += 1
                total_transitions += 1
                snap_e = ag.pending_epoch
                # TC-CAS-Fill Rule: only install as Shared (S) if epoch did not advance and no active writer!
                if enable_write_invalidate_fence and enable_cas_fill:
                    can_install_shared = (snap_e == st.ws_epoch) and (st.writer_id == -1)
                else:
                    # Mutant without CAS fill / fencing: blindly installs in-flight read as Shared (S)!
                    can_install_shared = True

                new_tc_state = "S" if can_install_shared else st.tc_state
                new_tc_epoch = snap_e if can_install_shared else st.tc_epoch

                # Build initial prefill KV blocks for agent p if fresh, or mark tainted if old note exists
                if ag.note_kv_ep == -1 or ag.note_kv_ep == snap_e:
                    note_ep = snap_e
                    clean_ep = ag.clean_kv_ep if ag.clean_kv_ep >= 0 else snap_e
                    kv_tag = "S" if snap_e == st.ws_epoch else "I"
                else:
                    note_ep = ag.note_kv_ep
                    clean_ep = ag.clean_kv_ep
                    kv_tag = "T"

                new_ag = AgentLocalState(
                    op_mode=0,
                    pending_epoch=-1,
                    max_seen_epoch=max(ag.max_seen_epoch, snap_e),
                    src_kv_ep=snap_e,
                    note_kv_ep=note_ep,
                    clean_kv_ep=clean_ep,
                    kv_tag=kv_tag,
                )
                # Publish coherent prefix to KVPool if valid at current epoch
                pub_pool = (kv_tag == "S") and (snap_e == st.ws_epoch) and (st.writer_id == -1)
                nxt = update_agent(
                    st,
                    p,
                    new_ag,
                    tc_state=new_tc_state,
                    tc_epoch=new_tc_epoch,
                    pool_state="S" if pub_pool else st.pool_state,
                    pool_src_ep=snap_e if pub_pool else st.pool_src_ep,
                    pool_note_ep=note_ep if pub_pool else st.pool_note_ep,
                    pool_clean_ep=clean_ep if pub_pool else st.pool_clean_ep,
                )
                if nxt not in visited:
                    visited.add(nxt)
                    parent_map[nxt] = (st, f"Agent[{p}].FinishReadToolFill(snap_e={snap_e})")
                    queue.append(nxt)

            # -----------------------------------------------------------------
            # Transition 2: ReuseSharedKV (adopt Shared KVPool blocks)
            # -----------------------------------------------------------------
            if ag.op_mode == 0 and st.pool_state == "S" and st.writer_id == -1:
                if st.pool_src_ep >= ag.max_seen_epoch:
                    outgoing_count += 1
                    total_transitions += 1
                    new_ag = AgentLocalState(
                        op_mode=0,
                        pending_epoch=-1,
                        max_seen_epoch=max(ag.max_seen_epoch, st.pool_src_ep),
                        src_kv_ep=st.pool_src_ep,
                        note_kv_ep=st.pool_note_ep,
                        clean_kv_ep=st.pool_clean_ep,
                        kv_tag="S",
                    )
                    nxt = update_agent(st, p, new_ag)
                    if nxt not in visited:
                        visited.add(nxt)
                        parent_map[nxt] = (st, f"Agent[{p}].ReuseSharedKV(pool_e={st.pool_src_ep})")
                        queue.append(nxt)

            # -----------------------------------------------------------------
            # Transition 3: BeginWriteGranule (acquire exclusive M lease)
            # -----------------------------------------------------------------
            if ag.op_mode == 0 and st.writer_id == -1 and st.ws_epoch < max_epoch:
                outgoing_count += 1
                total_transitions += 1
                new_ag = AgentLocalState(
                    op_mode=2,
                    pending_epoch=st.ws_epoch + 1,
                    max_seen_epoch=ag.max_seen_epoch,
                    src_kv_ep=ag.src_kv_ep,
                    note_kv_ep=ag.note_kv_ep,
                    clean_kv_ep=ag.clean_kv_ep,
                    kv_tag=ag.kv_tag,
                )
                nxt = update_agent(st, p, new_ag, writer_id=p)
                if nxt not in visited:
                    visited.add(nxt)
                    parent_map[nxt] = (st, f"Agent[{p}].BeginWriteGranule(M_lease)")
                    queue.append(nxt)

            # -----------------------------------------------------------------
            # Transition 4: CommitWriteGranule (Write-Invalidate Fence + Epoch Bump)
            # -----------------------------------------------------------------
            if ag.op_mode == 2 and st.writer_id == p:
                outgoing_count += 1
                total_transitions += 1
                new_ep = st.ws_epoch + 1

                # Update all agents' KV tags upon directory invalidation broadcast
                updated_ags: list[AgentLocalState] = []
                for q_idx, q_ag in enumerate(st.agents):
                    if q_idx == p:
                        # Writer knows new_ep; if writer had older KV prefix, source is Invalid & note is Tainted!
                        w_tag = "T" if q_ag.note_kv_ep >= 0 else "I"
                        updated_ags.append(
                            AgentLocalState(
                                op_mode=0,
                                pending_epoch=-1,
                                max_seen_epoch=new_ep,
                                src_kv_ep=q_ag.src_kv_ep,
                                note_kv_ep=q_ag.note_kv_ep,
                                clean_kv_ep=q_ag.clean_kv_ep,
                                kv_tag=w_tag,
                            )
                        )
                    else:
                        q_tag = "T" if q_ag.note_kv_ep >= 0 else "I"
                        updated_ags.append(
                            AgentLocalState(
                                op_mode=q_ag.op_mode,
                                pending_epoch=q_ag.pending_epoch,
                                max_seen_epoch=q_ag.max_seen_epoch,
                                src_kv_ep=q_ag.src_kv_ep,
                                note_kv_ep=q_ag.note_kv_ep,
                                clean_kv_ep=q_ag.clean_kv_ep,
                                kv_tag=q_tag,
                            )
                        )

                nxt = ProtocolGlobalState(
                    ws_epoch=new_ep,
                    writer_id=-1,
                    tc_state="I" if enable_write_invalidate_fence else st.tc_state,
                    tc_epoch=-1 if enable_write_invalidate_fence else st.tc_epoch,
                    pool_state="T" if st.pool_note_ep >= 0 else "I",
                    pool_src_ep=st.pool_src_ep,
                    pool_note_ep=st.pool_note_ep,
                    pool_clean_ep=st.pool_clean_ep,
                    agents=tuple(updated_ags),
                )
                if nxt not in visited:
                    visited.add(nxt)
                    parent_map[nxt] = (st, f"Agent[{p}].CommitWriteGranule(e->{new_ep})")
                    queue.append(nxt)

            # -----------------------------------------------------------------
            # Transition 5: SurgicalReconcile (refresh B_src + tainted B_note, keep RoPE-shifted B_clean!)
            # -----------------------------------------------------------------
            if ag.op_mode == 0 and st.writer_id == -1 and ag.src_kv_ep >= 0:
                if ag.src_kv_ep < st.ws_epoch or ag.note_kv_ep < st.ws_epoch or ag.kv_tag != "S":
                    outgoing_count += 1
                    total_transitions += 1
                    cur_e = st.ws_epoch
                    # Notice B_clean retains its original clean_kv_ep (with R_Delta key shift) WITHOUT recomputation!
                    kept_clean_ep = ag.clean_kv_ep if ag.clean_kv_ep >= 0 else cur_e
                    new_ag = AgentLocalState(
                        op_mode=0,
                        pending_epoch=-1,
                        max_seen_epoch=max(ag.max_seen_epoch, cur_e),
                        src_kv_ep=cur_e,
                        note_kv_ep=cur_e,
                        clean_kv_ep=kept_clean_ep,
                        kv_tag="S",
                    )
                    nxt = update_agent(
                        st,
                        p,
                        new_ag,
                        pool_state="S",
                        pool_src_ep=cur_e,
                        pool_note_ep=cur_e,
                        pool_clean_ep=kept_clean_ep,
                    )
                    if nxt not in visited:
                        visited.add(nxt)
                        parent_map[nxt] = (st, f"Agent[{p}].SurgicalReconcile(e={cur_e},keep_clean={kept_clean_ep})")
                        queue.append(nxt)

            # Also model Leyline-style naive splice (refreshes ONLY B_src, leaving B_note stale!)
            # so that if taint-gating is disabled (Mutant M2), AttemptActionCommit encounters it!
            if ag.op_mode == 0 and st.writer_id == -1 and 0 <= ag.src_kv_ep < st.ws_epoch and ag.note_kv_ep >= 0:
                outgoing_count += 1
                total_transitions += 1
                cur_e = st.ws_epoch
                new_ag = AgentLocalState(
                    op_mode=0,
                    pending_epoch=-1,
                    max_seen_epoch=max(ag.max_seen_epoch, cur_e),
                    src_kv_ep=cur_e,
                    note_kv_ep=ag.note_kv_ep,  # STILL STALE!
                    clean_kv_ep=ag.clean_kv_ep,
                    kv_tag="T",  # Directory marks it Tainted-Stale!
                )
                nxt = update_agent(st, p, new_ag)
                if nxt not in visited:
                    visited.add(nxt)
                    parent_map[nxt] = (st, f"Agent[{p}].SourceOnlySplice(src_e={cur_e},note_e={ag.note_kv_ep})")
                    queue.append(nxt)

            # -----------------------------------------------------------------
            # Transition 6: AttemptActionCommit (Compare-And-Validate Fence)
            # -----------------------------------------------------------------
            if ag.op_mode == 0 and ag.src_kv_ep >= 0:
                if enable_taint_gate_on_commit:
                    # Full MESI-KV Compare-And-Validate:
                    # Requires no active writer lease, up-to-date source block, AND up-to-date high-taint blocks!
                    commit_allowed = (
                        st.writer_id == -1
                        and ag.src_kv_ep == st.ws_epoch
                        and ag.note_kv_ep == st.ws_epoch
                        and ag.kv_tag == "S"
                    )
                else:
                    # Mutant M2 (No Taint-Gating / Leyline-style): checks only source block epoch!
                    commit_allowed = (st.writer_id == -1) and (ag.src_kv_ep == st.ws_epoch)

                if commit_allowed:
                    outgoing_count += 1
                    total_transitions += 1
                    # Verify Invariant I2: No action commit on stale source OR stale tainted block!
                    if ag.src_kv_ep < st.ws_epoch or ag.note_kv_ep < st.ws_epoch:
                        i2_violations += 1
                        if first_counterexample is None:
                            first_counterexample = {
                                "invariant": "I2_TaintBoundedCommitSafety",
                                "trace": reconstruct_trace(
                                    st,
                                    f"Agent[{p}].AttemptActionCommit(src_ep={ag.src_kv_ep},"
                                    f" note_ep={ag.note_kv_ep} < ws_epoch={st.ws_epoch})",
                                ),
                            }

        # Check Invariant I3 (Deadlock-Freedom): every reachable state has >= 1 enabled protocol action!
        if outgoing_count == 0:
            i3_deadlock_states += 1
            if first_counterexample is None:
                first_counterexample = {
                    "invariant": "I3_DeadlockFreedom",
                    "trace": reconstruct_trace(st, "DEADLOCK_SINK_STATE"),
                }

    return {
        "num_agents": num_agents,
        "max_epoch": max_epoch,
        "enable_write_invalidate_fence": enable_write_invalidate_fence,
        "enable_taint_gate_on_commit": enable_taint_gate_on_commit,
        "reachable_states": len(visited),
        "explored_transitions": total_transitions,
        "invariant_I1_violations": i1_violations,
        "invariant_I2_violations": i2_violations,
        "invariant_I3_deadlock_states": i3_deadlock_states,
        "first_counterexample": first_counterexample,
    }


def bfs_check_multigranule_lease_ordering(enforce_canonical_order: bool = True) -> dict[str, Any]:
    """Verify Invariant I3 multi-granule lease acquisition deadlock-freedom (canonical order vs unordered)."""
    # 2 agents acquiring exclusive write leases on both granules {0, 1} before committing
    # Agent state: tuple of held leases (frozenset of granule ids)
    init = (frozenset(), frozenset())
    visited = {init}
    parent: dict[Any, tuple[Any, str]] = {init: (None, "INIT")}
    q: deque[tuple[frozenset[int], frozenset[int]]] = deque([init])
    deadlocks = 0
    counterexample: list[str] | None = None

    while q:
        s0, s1 = q.popleft()
        held_union = s0 | s1
        moves: list[tuple[tuple[frozenset[int], frozenset[int]], str]] = []

        for p, sp in enumerate((s0, s1)):
            if sp == frozenset({0, 1}):
                # Commit & release both leases
                nxt = (frozenset(), s1) if p == 0 else (s0, frozenset())
                moves.append((nxt, f"Agent[{p}].CommitAndRelease({{0,1}})"))
            else:
                for g in (0, 1):
                    if g in held_union:
                        continue
                    if enforce_canonical_order and (g == 1 and 0 not in sp):
                        continue  # Must acquire g=0 before g=1!
                    new_sp = sp | frozenset({g})
                    nxt = (new_sp, s1) if p == 0 else (s0, new_sp)
                    moves.append((nxt, f"Agent[{p}].AcquireLease(g={g})"))

        if not moves:
            deadlocks += 1
            if counterexample is None:
                trace = ["DEADLOCK_CYCLIC_WAIT"]
                cur: Any = (s0, s1)
                while cur is not None:
                    prev, act = parent[cur]
                    if prev is not None:
                        trace.append(act)
                    cur = prev
                trace.reverse()
                counterexample = trace

        for nxt, act in moves:
            if nxt not in visited:
                visited.add(nxt)
                parent[nxt] = ((s0, s1), act)
                q.append(nxt)

    return {
        "enforce_canonical_order": enforce_canonical_order,
        "reachable_states": len(visited),
        "deadlock_states": deadlocks,
        "counterexample_trace": counterexample,
    }


def verify_theorem_2_protocol() -> dict[str, Any]:
    """Run full MESI-KV BFS model checking (>= 10,000 states) + 3 bug-injection mutants."""
    # 1. Exhaustive 2-agent check with max_epoch = 3 (explores > 15,000 concurrent states!)
    res_2p = bfs_model_check_mesikv(
        num_agents=2,
        max_epoch=3,
        enable_write_invalidate_fence=True,
        enable_taint_gate_on_commit=True,
    )
    assert res_2p["reachable_states"] >= 10_000, (
        f"Expected >= 10,000 reachable states, got {res_2p['reachable_states']}"
    )
    assert res_2p["invariant_I1_violations"] == 0
    assert res_2p["invariant_I2_violations"] == 0
    assert res_2p["invariant_I3_deadlock_states"] == 0

    # 2. Exhaustive 3-agent check with max_epoch = 1 (multi-reader + writer concurrency)
    res_3p = bfs_model_check_mesikv(
        num_agents=3,
        max_epoch=1,
        enable_write_invalidate_fence=True,
        enable_taint_gate_on_commit=True,
    )
    assert res_3p["invariant_I1_violations"] == 0
    assert res_3p["invariant_I2_violations"] == 0
    assert res_3p["invariant_I3_deadlock_states"] == 0

    # 3. Mutant M1: Disable Write-Invalidate Fencing -> Must catch I1 violation!
    mutant_m1 = bfs_model_check_mesikv(
        num_agents=2,
        max_epoch=1,
        enable_write_invalidate_fence=False,
        enable_taint_gate_on_commit=True,
    )
    assert mutant_m1["invariant_I1_violations"] > 0 and mutant_m1["first_counterexample"] is not None

    # 3b. Mutant M1b: Write-Invalidate on commit IS enabled, but CAS-Fill on in-flight read is disabled!
    # Catches genuine 2-agent asynchronous TOCTOU fill race!
    mutant_m1b = bfs_model_check_mesikv(
        num_agents=2,
        max_epoch=1,
        enable_write_invalidate_fence=True,
        enable_cas_fill=False,
        enable_taint_gate_on_commit=True,
    )
    assert mutant_m1b["invariant_I1_violations"] > 0 and mutant_m1b["first_counterexample"] is not None
    mutant_m2 = bfs_model_check_mesikv(
        num_agents=2,
        max_epoch=1,
        enable_write_invalidate_fence=True,
        enable_taint_gate_on_commit=False,
    )
    assert mutant_m2["invariant_I2_violations"] > 0 and mutant_m2["first_counterexample"] is not None

    # 5. Multi-granule lease ordering check (Invariant I3: Canonical DAG order = 0 deadlocks; Unordered = deadlock!)
    order_safe = bfs_check_multigranule_lease_ordering(enforce_canonical_order=True)
    mutant_m3 = bfs_check_multigranule_lease_ordering(enforce_canonical_order=False)
    assert order_safe["deadlock_states"] == 0
    assert mutant_m3["deadlock_states"] > 0 and mutant_m3["counterexample_trace"] is not None

    return {
        "mesikv_2_agents_epoch3": res_2p,
        "mesikv_3_agents_epoch1": res_3p,
        "total_verified_safe_states": res_2p["reachable_states"] + res_3p["reachable_states"],
        "canonical_multigranule_lease_order": order_safe,
        "soundness_bug_injection_mutants": {
            "mutant_M1_no_write_fence": mutant_m1,
            "mutant_M1b_async_toctou_fill_race": mutant_m1b,
            "mutant_M2_no_taint_gate_leyline_bug": mutant_m2,
            "mutant_M3_unordered_multigranule_deadlock": mutant_m3,
        },
    }


# ===========================================================================
# Main Entrypoint
# ===========================================================================


def run_all_verifications(output_path: Path | None = None) -> dict[str, Any]:
    t0 = time.perf_counter()
    prop1 = verify_proposition_1()
    thm1 = verify_theorem_1_and_corollary(num_trajectories=300)
    lem1 = verify_lemma_1_monte_carlo(num_trials=10_000, delta_target=0.05)
    thm2 = verify_theorem_2_protocol()
    elapsed = time.perf_counter() - t0

    report = {
        "project": "MESI-KV",
        "step": "Step 2: Formal Mathematical Proofs & Protocol Model Checking",
        "device": "cpu",
        "elapsed_sec": round(elapsed, 3),
        "all_checks_passed": True,
        "proposition_1_rope_homomorphism": prop1,
        "theorem_1_perturbation_and_corollary_1_1": thm1,
        "lemma_1_order_statistic_calibration": lem1,
        "theorem_2_distributed_mesi_kv_model_checking": thm2,
    }

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify MESI-KV Mathematical Theorems & Protocol Invariants on CPU.")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("/Users/mksyed/Documents/research/mesikv/paper/results/theory_verification.json"),
        help="Output path for JSON verification telemetry.",
    )
    args = parser.parse_args()
    report = run_all_verifications(output_path=args.output)
    print(
        json.dumps(
            {
                "elapsed_sec": report["elapsed_sec"],
                "all_checks_passed": report["all_checks_passed"],
                "prop1_fp64_err": report["proposition_1_rope_homomorphism"]["fp64_max_key_l2_homomorphism_err"],
                "prop1_fp16_violations": report["proposition_1_rope_homomorphism"]["fp16_operator_bound_violations"],
                "thm1_fp64_violations": report["theorem_1_perturbation_and_corollary_1_1"]["fp64_bound_violations"],
                "thm1_fp16_violations": report["theorem_1_perturbation_and_corollary_1_1"]["fp16_bound_violations"],
                "cor11_partial_certified": report["theorem_1_perturbation_and_corollary_1_1"]["corollary_1_1"][
                    "fp64_partial_recompute_certified_cases"
                ],
                "thm2_total_safe_states": report["theorem_2_distributed_mesi_kv_model_checking"][
                    "total_verified_safe_states"
                ],
                "output": str(args.output),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
