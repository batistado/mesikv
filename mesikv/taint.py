"""Online Attention-Taint Tracking, Order-Statistic Calibration, and Transitive Taint DAG.

Implements:
  1. `OnlineAttentionTaintTracker`: Zero-extra-pass per-layer FP32 pre-scaled Q-K block
     influence accumulation without materializing O(L * H * N^2) attention matrices.
  2. `compute_calibrated_influence_matrix`: Order-statistic background-subtracted and
     extreme-value-scaled block influence (`calibration="order_stat"` vs `"raw_max"`),
     aligning clean-block noise floors across model scales (3B / 7B / 14B+).
  3. `compute_transitive_taint`: Sparse upper-triangular DAG propagation supporting
     both full multi-hop fixed-point (`max_hops=None`) and 1-hop ablation (`max_hops=1`).
"""

from __future__ import annotations

import math
from typing import Any, Literal

import torch
import torch.nn.functional as F
from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb, repeat_kv

CalibrationMode = Literal["order_stat", "raw_max"]


def compute_calibrated_influence_matrix(
    num_acc: torch.Tensor,
    den_acc: torch.Tensor,
    num_blocks: int,
    calibration: CalibrationMode = "order_stat",
    quantile: float = 0.995,
    ref_num_heads: int = 576,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Compute block-to-block direct influence matrix I(B_u <- B_s) of shape [M, M].

    Args:
        num_acc: Numerator accumulator of shape [L, H, max_blocks, max_blocks].
        den_acc: Denominator accumulator of shape [L, H, max_blocks].
        num_blocks: Active number of trajectory blocks M.
        calibration:
            - `"raw_max"`: Raw `max_{l, h} R[l, h, u, s]` from Phase 0/1 pilot.
            - `"order_stat"`: Subtracts per-head row-median background (global sink heads)
              and per-head lag-median background (RoPE local recency heads at lag d = u - s),
              then evaluates the `quantile` order statistic across L*H heads scaled by
              sub-Gaussian extreme-value factor `min(1, sqrt(ln(ref_num_heads) / ln(L*H)))`.
        quantile: Order-statistic quantile over `(l, h)` pairs (default `0.995`).
        ref_num_heads: Reference `L * H` head count (`576` for Qwen2.5-3B `36 x 16`).
        eps: Numerical stabilizer for denominator norms.
    """
    num_layers, num_heads = int(num_acc.shape[0]), int(num_acc.shape[1])
    lh_total = num_layers * num_heads

    # Compute raw per-(layer, head) ratios R[l, h, u, s] for 0 <= s < u < num_blocks
    na = num_acc[:, :, :num_blocks, :num_blocks].to(torch.float32)
    da = den_acc[:, :, :num_blocks].to(torch.float32).unsqueeze(-1) + eps
    R = torch.tril(na / da, diagonal=-1)

    if calibration == "raw_max":
        return R.amax(dim=(0, 1))

    if calibration != "order_stat":
        raise ValueError(f"Unsupported calibration mode: {calibration!r}")

    I_mat = torch.zeros((num_blocks, num_blocks), dtype=torch.float32)

    # 1. Per-(l, h, d) lag-median recency floor across non-system block transitions (s >= 1)
    lag_bg_mat = torch.zeros((num_layers, num_heads, num_blocks), dtype=torch.float32)
    has_lag_bg = torch.zeros((num_blocks,), dtype=torch.bool)
    for d in range(1, num_blocks):
        if num_blocks - (d + 1) >= 4:
            u_idx = torch.arange(d + 1, num_blocks, dtype=torch.long)
            lag_bg_mat[:, :, d] = R[:, :, u_idx, u_idx - d].median(dim=-1).values
            has_lag_bg[d] = True

    # 2. Sub-Gaussian extreme-value width/depth normalization factor
    if lh_total > ref_num_heads and ref_num_heads > 1:
        ev_scale = math.sqrt(math.log(float(ref_num_heads)) / math.log(float(lh_total)))
    else:
        ev_scale = 1.0

    # 3. Vectorized row-median + lag-median background subtraction and order-statistic pooling
    use_q = lh_total >= 32 and 0.0 < quantile < 1.0
    for u in range(1, num_blocks):
        if u - 1 >= 3:
            row_bg = R[:, :, u, 1:u].median(dim=-1).values  # [L, H]
        else:
            row_bg = torch.zeros((num_layers, num_heads), dtype=torch.float32)

        if u == 1:
            bg_all = row_bg.unsqueeze(-1)  # [L, H, 1]
        else:
            d_vec = u - torch.arange(1, u, dtype=torch.long)
            row_exp = row_bg.unsqueeze(-1).expand(num_layers, num_heads, u - 1)
            lag_sub = lag_bg_mat[:, :, d_vec]
            mask = has_lag_bg[d_vec].view(1, 1, u - 1)
            bg_rest = torch.where(mask, torch.maximum(row_exp, lag_sub), row_exp)
            bg_all = torch.cat([row_bg.unsqueeze(-1), bg_rest], dim=-1)  # [L, H, u]

        excess = (R[:, :, u, :u] - bg_all).clamp(min=0.0).reshape(lh_total, u)
        if use_q:
            I_mat[u, :u] = torch.quantile(excess, quantile, dim=0) * ev_scale
        else:
            I_mat[u, :u] = excess.amax(dim=0) * ev_scale

    return I_mat


def compute_transitive_taint(
    influence_matrix: torch.Tensor,
    source_blocks: list[int],
    max_hops: int | None = None,
) -> list[float]:
    """Compute transitive taint over the upper-triangular block DAG.

    When `max_hops is None` (default full DAG fixed-point):
        Taint(B_u, g) = max_{s in source_blocks} (
            I(B_u <- B_s) + max_{s < m < u} I(B_u <- B_m) * Taint(B_m, g)
        )
    When `max_hops == 1` (1-hop ablation):
        Taint^{(1)}(B_u, g) = max_{s in source_blocks} I(B_u <- B_s)
    When `max_hops == k` (k >= 2):
        Propagates up to `k` directed edges in the upper-triangular block DAG.
    """
    m_blocks = int(influence_matrix.shape[0])
    if not source_blocks or m_blocks == 0:
        return [0.0] * m_blocks

    if max_hops is not None and max_hops < 1:
        raise ValueError(f"max_hops must be >= 1 or None, got {max_hops}")

    if max_hops is None:
        taint = [0.0] * m_blocks
        for u in range(m_blocks):
            best = 0.0
            for s in source_blocks:
                if u <= s:
                    continue
                direct = float(influence_matrix[u, s].item())
                via_mid = 0.0
                for m in range(s + 1, u):
                    cand = float(influence_matrix[u, m].item()) * taint[m]
                    if cand > via_mid:
                        via_mid = cand
                total = direct + via_mid
                if total > best:
                    best = total
            taint[u] = best
        return taint

    # Bounded-hop dynamic programming: dp[h][u] = taint at block u using <= h hops
    dp = [0.0] * m_blocks
    for u in range(m_blocks):
        best_1 = 0.0
        for s in source_blocks:
            if u > s:
                val = float(influence_matrix[u, s].item())
                if val > best_1:
                    best_1 = val
        dp[u] = best_1

    for _hop in range(2, max_hops + 1):
        next_dp = list(dp)
        for u in range(m_blocks):
            best = next_dp[u]
            for s in source_blocks:
                if u <= s:
                    continue
                direct = float(influence_matrix[u, s].item())
                via_mid = 0.0
                for m in range(s + 1, u):
                    cand = float(influence_matrix[u, m].item()) * dp[m]
                    if cand > via_mid:
                        via_mid = cand
                total = direct + via_mid
                if total > best:
                    best = total
            next_dp[u] = best
        dp = next_dp
    return dp


class OnlineAttentionTaintTracker:
    """Zero-extra-pass per-layer attention influence tracker during rollout prefill & decode.

    Uses pre-scaled FP32 queries (`q.float() * attn_mod.scaling`) prior to Q-K matmul to
    prevent Layer-0 large `q_proj` bias FP16 overflow on Qwen2/Qwen2.5 architectures, and
    reduces block-level norms immediately so `[L, H, N, N]` attention matrices are never retained.
    """

    def __init__(self, model: Any, max_blocks: int = 32, eps: float = 1e-6) -> None:
        self.model = model
        self.num_layers = int(model.config.num_hidden_layers)
        self.num_heads = int(model.config.num_attention_heads)
        self.num_kv_groups = self.num_heads // int(model.config.num_key_value_heads)
        self.max_blocks = max_blocks
        self.eps = eps

        self.num_acc = torch.zeros(
            (self.num_layers, self.num_heads, max_blocks, max_blocks + 1),
            dtype=torch.float32,
        )
        self.den_acc = torch.zeros(
            (self.num_layers, self.num_heads, max_blocks),
            dtype=torch.float32,
        )
        self.completed_src_spans: list[tuple[int, int]] = []
        self._tok_bucket_cpu = torch.full((32768,), max_blocks, dtype=torch.long)
        self._tok_bucket_dev: torch.Tensor | None = None
        self._bucket_dirty: bool = True

        self.active_block_idx: int | None = None
        self.active_qry_rel_slice: tuple[int, int] | None = None
        self._orig_forwards: dict[int, Any] = {}

    def __enter__(self) -> OnlineAttentionTaintTracker:
        for l_idx, layer in enumerate(self.model.model.layers):
            self._orig_forwards[l_idx] = layer.self_attn.forward
            layer.self_attn.forward = self._make_wrapped_forward(layer.self_attn, l_idx)
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        for l_idx, layer in enumerate(self.model.model.layers):
            if l_idx in self._orig_forwards:
                layer.self_attn.forward = self._orig_forwards[l_idx]
        self._orig_forwards.clear()

    def set_step_window(
        self,
        block_idx: int | None,
        qry_rel_slice: tuple[int, int] | None = None,
    ) -> None:
        self.active_block_idx = block_idx
        self.active_qry_rel_slice = qry_rel_slice

    def register_completed_block(self, src_span: tuple[int, int]) -> None:
        s_idx = len(self.completed_src_spans)
        self.completed_src_spans.append(src_span)
        s_start, s_end = src_span
        if s_end > self._tok_bucket_cpu.shape[0]:
            new_cap = max(s_end * 2, 65536)
            grown = torch.full((new_cap,), self.max_blocks, dtype=torch.long)
            grown[: self._tok_bucket_cpu.shape[0]] = self._tok_bucket_cpu
            self._tok_bucket_cpu = grown
        if s_idx < self.max_blocks and s_end > s_start:
            self._tok_bucket_cpu[s_start:s_end] = s_idx
            self._bucket_dirty = True
        self.active_block_idx = None
        self.active_qry_rel_slice = None

    def finalize_influence_matrix(
        self,
        num_blocks: int,
        calibration: CalibrationMode = "order_stat",
        quantile: float = 0.995,
        ref_num_heads: int = 576,
    ) -> torch.Tensor:
        return compute_calibrated_influence_matrix(
            num_acc=self.num_acc[:, :, :, : self.max_blocks].detach().cpu(),
            den_acc=self.den_acc.detach().cpu(),
            num_blocks=num_blocks,
            calibration=calibration,
            quantile=quantile,
            ref_num_heads=ref_num_heads,
            eps=self.eps,
        )

    def _make_wrapped_forward(self, attn_mod: Any, layer_idx: int) -> Any:
        orig_fn = self._orig_forwards[layer_idx]
        tracker = self

        def wrapped_forward(
            hidden_states: torch.Tensor,
            position_embeddings: tuple[torch.Tensor, torch.Tensor],
            attention_mask: torch.Tensor | None,
            past_key_values: Any = None,
            **kwargs: Any,
        ) -> Any:
            u = tracker.active_block_idx
            if u is None or u == 0 or past_key_values is None:
                return orig_fn(
                    hidden_states,
                    position_embeddings=position_embeddings,
                    attention_mask=attention_mask,
                    past_key_values=past_key_values,
                    **kwargs,
                )

            q_len = int(hidden_states.shape[1])
            rel_s, rel_e = (
                tracker.active_qry_rel_slice
                if tracker.active_qry_rel_slice is not None
                else (0, q_len)
            )

            attn_out_proj, attn_weights = orig_fn(
                hidden_states,
                position_embeddings=position_embeddings,
                attention_mask=attention_mask,
                past_key_values=past_key_values,
                **kwargs,
            )

            if rel_e <= rel_s:
                return attn_out_proj, attn_weights

            h_sub = hidden_states[:, rel_s:rel_e, :]
            sub_shape = (*h_sub.shape[:-1], -1, attn_mod.head_dim)
            q = attn_mod.q_proj(h_sub).view(sub_shape).transpose(1, 2)
            cos, sin = position_embeddings
            q_rot, _ = apply_rotary_pos_emb(q, q[:, :1], cos[:, rel_s:rel_e, :], sin[:, rel_s:rel_e, :])

            k_full = past_key_values.layers[layer_idx].keys  # [1, H_kv, cur_len, D]
            v_full = past_key_values.layers[layer_idx].values
            cur_len = int(k_full.shape[-2])
            step_start_abs = cur_len - q_len
            dev = q_rot.device

            if tracker.num_acc.device != dev:
                tracker.num_acc = tracker.num_acc.to(dev)
                tracker.den_acc = tracker.den_acc.to(dev)
            if tracker._tok_bucket_dev is None or tracker._tok_bucket_dev.device != dev or tracker._bucket_dirty or tracker._tok_bucket_dev.shape[0] < cur_len:
                if cur_len > tracker._tok_bucket_cpu.shape[0]:
                    grown = torch.full((cur_len * 2,), tracker.max_blocks, dtype=torch.long)
                    grown[: tracker._tok_bucket_cpu.shape[0]] = tracker._tok_bucket_cpu
                    tracker._tok_bucket_cpu = grown
                tracker._tok_bucket_dev = tracker._tok_bucket_cpu.to(dev)
                tracker._bucket_dirty = False

            # Pre-scale query in FP32 to prevent Layer-0 q_proj bias FP16 overflow
            q_sub = q_rot.to(torch.float32) * float(attn_mod.scaling)
            k_rep = repeat_kv(k_full, tracker.num_kv_groups).to(torch.float32)
            v_rep = repeat_kv(v_full, tracker.num_kv_groups).to(torch.float32)

            scores = torch.matmul(q_sub, k_rep.transpose(-1, -2))
            if (rel_e - rel_s) > 1 or step_start_abs + rel_e < cur_len:
                j_abs = torch.arange(
                    step_start_abs + rel_s,
                    step_start_abs + rel_e,
                    device=dev,
                ).view(-1, 1)
                i_abs = torch.arange(0, cur_len, device=dev).view(1, -1)
                scores = scores.masked_fill(i_abs > j_abs, float("-inf"))
            probs = F.softmax(scores, dim=-1, dtype=torch.float32)

            o_sub = torch.matmul(probs, v_rep)
            den_step = torch.linalg.vector_norm(o_sub, ord=2, dim=-1).sum(dim=-1).squeeze(0)
            tracker.den_acc[layer_idx, :, u] += den_step

            a_sum = probs.squeeze(0).sum(dim=1)  # [H, cur_len]
            v_norms = torch.linalg.vector_norm(v_rep.squeeze(0), ord=2, dim=-1)  # [H, cur_len]
            weighted = a_sum * v_norms

            idx = tracker._tok_bucket_dev[:cur_len].unsqueeze(0).expand(weighted.shape[0], -1)
            tracker.num_acc[layer_idx, :, u, :].scatter_add_(1, idx, weighted)

            return attn_out_proj, attn_weights

        return wrapped_forward
