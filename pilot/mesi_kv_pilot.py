#!/usr/bin/env python3
"""MESI-KV Phase 0/1 Go/No-Go Pilot Benchmark.

Evaluates Cross-Layer Directory Coherence and Attention-Taint-Bounded KV-Cache
Invalidation on multi-turn coding, configuration, and SQL trajectories across
Qwen/Qwen2.5-3B-Instruct and Qwen/Qwen2.5-7B-Instruct (Apple Silicon MPS, FP16).

Methods Compared:
  1. Stale   : Stale KV cache + Stale Semantic ToolCache (no invalidation)
  2. Leyline : In-place source splice (B_s -> B_s') + exact RoPE key shift R_Delta (0% suffix recompute)
  3. PatchKV : In-place source splice + RoPE shift + local dirty neighbor window [s, s+1] recompute
  4. MESI-KV : 3-tier directory invalidation + transitive taint DAG ({B_u : Taint(B_u, g) > tau_kv}) + RoPE shift
  5. Concord : Full downstream prefix flush & replay/re-prefill from B_s' onward (Oracle)
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from enum import Enum
import gc
import hashlib
import json
from pathlib import Path
import re
import time
from typing import Any

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache
from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb, repeat_kv


# ---------------------------------------------------------------------------
# 1. Exact Closed-Form Relative RoPE Rotation & DynamicCache Utilities
# ---------------------------------------------------------------------------


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """Half-split orthogonal rotation convention used by Qwen2RotaryEmbedding."""
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rope_delta(
    keys: torch.Tensor,
    inv_freq: torch.Tensor,
    delta_pos: int,
    attention_scaling: float = 1.0,
) -> torch.Tensor:
    """Apply closed-form relative RoPE shift R_{delta_pos} to cached post-RoPE keys.

    Because 2D RoPE rotations satisfy R_{p + delta} = R_{delta} R_p, rotating an
    already-cached post-RoPE key k(p) by delta_pos recovers k(p + delta_pos)
    without requiring pre-RoPE hidden states.

    Args:
        keys: Cached post-RoPE keys of shape [batch, kv_heads, seq_len, head_dim].
        inv_freq: Rotary inverse frequencies of shape [head_dim // 2].
        delta_pos: Signed integer position shift (new_pos - old_pos).
        attention_scaling: Rotary scaling factor (1.0 for standard Qwen2 RoPE).
    """
    if delta_pos == 0 or keys.shape[-2] == 0:
        return keys.clone()
    freqs = float(delta_pos) * inv_freq.to(device=keys.device, dtype=torch.float32)
    emb = torch.cat((freqs, freqs), dim=-1)  # [head_dim]
    cos = (emb.cos() * attention_scaling).view(1, 1, 1, -1)
    sin = (emb.sin() * attention_scaling).view(1, 1, 1, -1)
    k_fp32 = keys.to(torch.float32)
    k_shifted = (k_fp32 * cos) + (rotate_half(k_fp32) * sin)
    return k_shifted.to(dtype=keys.dtype)


def extract_token_ids(encoded: Any) -> list[int]:
    """Normalize Tensor / list / BatchEncoding outputs from tokenizer calls."""
    if isinstance(encoded, torch.Tensor):
        return encoded.view(-1).tolist()
    if isinstance(encoded, list):
        return [int(x) for x in (encoded[0] if (encoded and isinstance(encoded[0], list)) else encoded)]
    if hasattr(encoded, "input_ids"):
        ids = encoded["input_ids"]
        if isinstance(ids, torch.Tensor):
            return ids.view(-1).tolist()
        return [int(x) for x in (ids[0] if (ids and isinstance(ids[0], list)) else ids)]
    raise TypeError(f"Unsupported encoded output type: {type(encoded)}")


def clone_cache_prefix(cache: DynamicCache, num_layers: int, end_pos: int) -> DynamicCache:
    """Create a new DynamicCache holding a deep copy of [0, end_pos) across all layers."""
    out = DynamicCache()
    for l in range(num_layers):
        k = cache.layers[l].keys[:, :, :end_pos, :].clone()
        v = cache.layers[l].values[:, :, :end_pos, :].clone()
        out.update(k, v, l)
    return out


def append_shifted_cache_span(
    dst_cache: DynamicCache,
    src_cache: DynamicCache,
    num_layers: int,
    start_pos: int,
    end_pos: int,
    inv_freq: torch.Tensor,
    delta_pos: int,
    attention_scaling: float = 1.0,
) -> None:
    """Append cached span [start_pos, end_pos) from src_cache into dst_cache with RoPE shift delta_pos."""
    if end_pos <= start_pos:
        return
    for l in range(num_layers):
        k_span = src_cache.layers[l].keys[:, :, start_pos:end_pos, :]
        v_span = src_cache.layers[l].values[:, :, start_pos:end_pos, :].clone()
        k_shifted = apply_rope_delta(k_span, inv_freq, delta_pos, attention_scaling)
        dst_cache.update(k_shifted, v_span, l)


def sync_device(device: str) -> None:
    if device == "mps" and torch.backends.mps.is_available():
        torch.mps.synchronize()
    elif device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()


def verify_rope_and_cache(model: AutoModelForCausalLM, tokenizer: AutoTokenizer, device: str) -> dict[str, Any]:
    """Step 1 numerical sanity check for relative RoPE shift and block-by-block DynamicCache equivalence."""
    rotary_emb = model.model.rotary_emb
    inv_freq = rotary_emb.inv_freq
    scaling = float(getattr(rotary_emb, "attention_scaling", 1.0))
    head_dim = getattr(model.config, "head_dim", model.config.hidden_size // model.config.num_attention_heads)
    kv_heads = model.config.num_key_value_heads

    torch.manual_seed(2026)
    raw_k = torch.randn(1, kv_heads, 64, head_dim, device=device, dtype=torch.float16)
    base_pos = torch.arange(120, 184, device=device).unsqueeze(0)
    cos_base, sin_base = rotary_emb(raw_k, base_pos)
    k_cached = (raw_k * cos_base.unsqueeze(1)) + (rotate_half(raw_k) * sin_base.unsqueeze(1))

    rope_shift_checks: dict[str, dict[str, float]] = {}
    max_overall_rope_err = 0.0
    for delta in [-41, -7, -3, -1, 0, +1, +4, +11, +53]:
        target_pos = base_pos + delta
        cos_t, sin_t = rotary_emb(raw_k, target_pos)
        k_fresh = (raw_k * cos_t.unsqueeze(1)) + (rotate_half(raw_k) * sin_t.unsqueeze(1))
        k_rot = apply_rope_delta(k_cached, inv_freq, delta, scaling)
        diff = (k_fresh - k_rot).abs()
        max_err = float(diff.max().item())
        mean_err = float(diff.mean().item())
        max_overall_rope_err = max(max_overall_rope_err, max_err)
        rope_shift_checks[str(delta)] = {"max_abs_err": max_err, "mean_abs_err": mean_err}
        if max_err >= 5e-3:
            raise AssertionError(f"RoPE delta={delta} max_abs_err={max_err:.6f} exceeded 5e-3 threshold")

    # Verify chat-template additivity & 100% block-by-block prefill vs monolithic prefill
    messages = [
        {"role": "system", "content": "You are a precise code inspection agent."},
        {"role": "user", "content": "File config.env:\nRETRY_CAP = 5\nBACKOFF_SEC = 3"},
        {"role": "assistant", "content": "Recorded config.env."},
        {"role": "user", "content": "File timeout.py:\nTOTAL_WAIT = RETRY_CAP * BACKOFF_SEC"},
        {"role": "assistant", "content": "Recorded timeout.py."},
        {"role": "user", "content": "What is TOTAL_WAIT? Reply with ONLY the integer:"},
    ]
    full_ids = extract_token_ids(tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True))
    prefix_ids = extract_token_ids(tokenizer.apply_chat_template(messages[:-1], tokenize=True, add_generation_prompt=False))
    assert full_ids[: len(prefix_ids)] == prefix_ids, "Chat template prefix additivity violated"

    inp = torch.tensor([full_ids], device=device, dtype=torch.long)
    with torch.no_grad():
        out_mono = model(input_ids=inp, use_cache=True)
    mono_logits = out_mono.logits[0, -1, :].float()
    mono_cache = out_mono.past_key_values

    # Partition into 5 blocks and run 100% block-by-block
    cuts = [0, 14, 35, 52, len(prefix_ids), len(full_ids)]
    blk_cache = DynamicCache()
    with torch.no_grad():
        for a, b in zip(cuts[:-1], cuts[1:]):
            out_blk = model(input_ids=inp[:, a:b], past_key_values=blk_cache, use_cache=True)
    blk_logits = out_blk.logits[0, -1, :].float()

    max_k_diff = max(
        float((mono_cache.layers[l].keys - blk_cache.layers[l].keys).abs().max().item())
        for l in range(model.config.num_hidden_layers)
    )
    max_v_diff = max(
        float((mono_cache.layers[l].values - blk_cache.layers[l].values).abs().max().item())
        for l in range(model.config.num_hidden_layers)
    )
    max_logit_diff = float((mono_logits - blk_logits).abs().max().item())
    logit_cos_sim = float(F.cosine_similarity(mono_logits.unsqueeze(0), blk_logits.unsqueeze(0)).item())
    top1_match = bool(int(mono_logits.argmax().item()) == int(blk_logits.argmax().item()))
    assert top1_match and logit_cos_sim > 0.9999, "Block-by-block prefill failed equivalence check"

    return {
        "max_rope_abs_err": max_overall_rope_err,
        "rope_shift_checks": rope_shift_checks,
        "block_vs_monolithic_prefill": {
            "max_key_abs_diff_fp16": max_k_diff,
            "max_val_abs_diff_fp16": max_v_diff,
            "max_logit_abs_diff": max_logit_diff,
            "logit_cosine_similarity": logit_cos_sim,
            "top1_token_match": top1_match,
        },
    }


# ---------------------------------------------------------------------------
# 2. 3-Tier Resource-to-KV Lease Directory & Online Attention-Taint Tracker
# ---------------------------------------------------------------------------


class CoherenceState(str, Enum):
    SHARED = "S"
    MODIFIED_PENDING = "M"
    TAINTED_STALE = "T"
    INVALID = "I"


@dataclass
class ResourceGranule:
    granule_id: str
    file_path: str
    symbol_name: str
    version_hash: str
    payload_text: str


@dataclass
class ToolCacheEntry:
    tool_key: str
    response_text: str
    read_set: set[str]
    version_snapshot: dict[str, str]
    state: CoherenceState = CoherenceState.SHARED


@dataclass
class KVBlockDescriptor:
    block_idx: int
    name: str
    role_type: str  # 'system', 'distractor', 'source', 'bridge', 'cot_note'
    token_ids: list[int]
    start: int
    end: int
    src_span: tuple[int, int]  # absolute [s_start, s_end) payload span for outgoing influence
    qry_span: tuple[int, int]  # absolute [q_start, q_end) content span for incoming influence
    read_set: set[str] = field(default_factory=set)
    user_prompt_ids: list[int] | None = None  # populated for active 'cot_note' blocks
    generated_text: str | None = None
    state: CoherenceState = CoherenceState.SHARED
    taint_score: float = 0.0


class MESIDirectory:
    """3-Tier Resource-to-KV Coherence Directory across Workspace, ToolCache, and KV Blocks."""

    def __init__(self) -> None:
        self.resources: dict[str, ResourceGranule] = {}
        self.tool_cache: dict[str, ToolCacheEntry] = {}
        self.kv_blocks: list[KVBlockDescriptor] = []

    @staticmethod
    def _sha256(text: str) -> str:
        return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]

    def register_resource(self, granule_id: str, file_path: str, symbol_name: str, payload_text: str) -> ResourceGranule:
        gran = ResourceGranule(
            granule_id=granule_id,
            file_path=file_path,
            symbol_name=symbol_name,
            version_hash=self._sha256(payload_text),
            payload_text=payload_text,
        )
        self.resources[granule_id] = gran
        return gran

    def cache_tool_read(self, tool_key: str, response_text: str, read_set: set[str]) -> None:
        snap = {gid: self.resources[gid].version_hash for gid in read_set if gid in self.resources}
        self.tool_cache[tool_key] = ToolCacheEntry(
            tool_key=tool_key,
            response_text=response_text,
            read_set=set(read_set),
            version_snapshot=snap,
            state=CoherenceState.SHARED,
        )

    def register_kv_block(self, desc: KVBlockDescriptor) -> None:
        self.kv_blocks.append(desc)

    def mutate_resource_and_propagate(
        self,
        granule_id: str,
        new_payload_text: str,
        influence_matrix: torch.Tensor,
        tau_kv: float,
    ) -> list[float]:
        """Invalidate mutated source resource across ToolCache & KV blocks and propagate transitive taint."""
        gran = self.resources[granule_id]
        gran.payload_text = new_payload_text
        gran.version_hash = self._sha256(new_payload_text)

        # Tier 2: Invalidate semantic tool cache entries reading granule_id
        for entry in self.tool_cache.values():
            if granule_id in entry.read_set:
                entry.state = CoherenceState.INVALID

        # Tier 3: Identify source KV blocks reading granule_id and compute transitive taint DAG
        source_indices = [b.block_idx for b in self.kv_blocks if granule_id in b.read_set]
        taint_scores = compute_transitive_taint(influence_matrix, source_indices)

        for b in self.kv_blocks:
            b.taint_score = taint_scores[b.block_idx]
            if b.block_idx in source_indices:
                b.state = CoherenceState.INVALID
            elif b.taint_score > tau_kv:
                b.state = CoherenceState.TAINTED_STALE
            else:
                b.state = CoherenceState.SHARED

        return taint_scores


def compute_transitive_taint(influence_matrix: torch.Tensor, source_blocks: list[int]) -> list[float]:
    """Compute exact upper-triangular DAG transitive taint:
    Taint(B_u, g) = max_{B_s : g in R(B_s)} ( I(B_u <- B_s) + max_{s < m < u} I(B_u <- B_m) * Taint(B_m, g) )
    """
    m_blocks = influence_matrix.shape[0]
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


class OnlineAttentionTaintTracker:
    """Zero-extra-pass per-layer attention influence tracker during rollout prefill & decode.

    Accumulates numerator sum_{j in B_u} sum_{i in B_s} A_{j,i}^{(l,h)} ||V_i^{(l,h)}||_2
    and denominator sum_{j in B_u} ||O_j^{(l,h)}||_2 + eps per (layer, head) without
    ever storing [L, H, N, N] attention tensors in memory.
    """

    def __init__(self, model: AutoModelForCausalLM, max_blocks: int = 24, eps: float = 1e-6) -> None:
        self.model = model
        self.num_layers = model.config.num_hidden_layers
        self.num_heads = model.config.num_attention_heads
        self.num_kv_groups = self.num_heads // model.config.num_key_value_heads
        self.max_blocks = max_blocks
        self.eps = eps

        self.num_acc = torch.zeros((self.num_layers, self.num_heads, max_blocks, max_blocks), dtype=torch.float32)
        self.den_acc = torch.zeros((self.num_layers, self.num_heads, max_blocks), dtype=torch.float32)
        self.completed_src_spans: list[tuple[int, int]] = []

        self.active_block_idx: int | None = None
        self.active_qry_rel_slice: tuple[int, int] | None = None  # relative slice within current forward's hidden_states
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

    def set_step_window(self, block_idx: int | None, qry_rel_slice: tuple[int, int] | None = None) -> None:
        self.active_block_idx = block_idx
        self.active_qry_rel_slice = qry_rel_slice

    def register_completed_block(self, src_span: tuple[int, int]) -> None:
        self.completed_src_spans.append(src_span)
        self.active_block_idx = None
        self.active_qry_rel_slice = None

    def finalize_influence_matrix(self, num_blocks: int) -> torch.Tensor:
        I_mat = torch.zeros((num_blocks, num_blocks), dtype=torch.float32)
        for u in range(1, num_blocks):
            den = self.den_acc[:, :, u] + self.eps  # [L, H]
            for s in range(0, u):
                ratios = self.num_acc[:, :, u, s] / den
                I_mat[u, s] = ratios.max()
        return I_mat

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

            q_len = hidden_states.shape[1]
            rel_s, rel_e = tracker.active_qry_rel_slice if tracker.active_qry_rel_slice is not None else (0, q_len)

            input_shape = hidden_states.shape[:-1]
            hidden_shape = (*input_shape, -1, attn_mod.head_dim)
            q = attn_mod.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
            cos, sin = position_embeddings
            q_rot, _ = apply_rotary_pos_emb(q, q[:, :1], cos, sin)

            attn_out_proj, attn_weights = orig_fn(
                hidden_states,
                position_embeddings=position_embeddings,
                attention_mask=attention_mask,
                past_key_values=past_key_values,
                **kwargs,
            )

            if rel_e <= rel_s:
                return attn_out_proj, attn_weights

            k_full = past_key_values.layers[layer_idx].keys  # [1, H_kv, cur_len, D]
            v_full = past_key_values.layers[layer_idx].values
            cur_len = k_full.shape[-2]
            step_start_abs = cur_len - q_len

            q_sub = q_rot[:, :, rel_s:rel_e, :].to(torch.float32) * float(attn_mod.scaling)  # [1, H, sub_len, D]
            k_rep = repeat_kv(k_full, tracker.num_kv_groups).to(torch.float32)  # [1, H, cur_len, D]
            v_rep = repeat_kv(v_full, tracker.num_kv_groups).to(torch.float32)

            scores = torch.matmul(q_sub, k_rep.transpose(-1, -2))
            if q_len > 1:
                j_abs = torch.arange(step_start_abs + rel_s, step_start_abs + rel_e, device=scores.device).view(-1, 1)
                i_abs = torch.arange(0, cur_len, device=scores.device).view(1, -1)
                scores = scores.masked_fill(i_abs > j_abs, float("-inf"))
            probs = F.softmax(scores, dim=-1, dtype=torch.float32)  # [1, H, sub_len, cur_len]

            o_sub = torch.matmul(probs, v_rep)  # [1, H, sub_len, D]
            den_step = torch.linalg.vector_norm(o_sub, ord=2, dim=-1).sum(dim=-1).squeeze(0).cpu()  # [H]
            tracker.den_acc[layer_idx, :, u] += den_step

            a_sum = probs.squeeze(0).sum(dim=1)  # [H, cur_len]
            v_norms = torch.linalg.vector_norm(v_rep.squeeze(0), ord=2, dim=-1)  # [H, cur_len]
            weighted = a_sum * v_norms  # [H, cur_len]

            for s, (s_start, s_end) in enumerate(tracker.completed_src_spans):
                if s >= u or s_end <= s_start:
                    continue
                num_step = weighted[:, s_start:s_end].sum(dim=-1).cpu()
                tracker.num_acc[layer_idx, :, u, s] += num_step

            return attn_out_proj, attn_weights

        return wrapped_forward


# ---------------------------------------------------------------------------
# 3. Realistic 20-Trajectory Suite (10 Latent Symbol-Bridge + 10 Explicit CoT)
# ---------------------------------------------------------------------------


DISTRACTOR_MODULES: list[tuple[str, str, str]] = [
    (
        "src/logging/json_formatter.py",
        "import json\nimport logging\n\n"
        "class StructuredLogFormatter(logging.Formatter):\n"
        "    TIMESTAMP_LAYOUT = '%Y-%m-%dT%H:%M:%SZ'\n"
        "    REDACTED_HEADERS = frozenset({'authorization', 'cookie', 'x-session-token'})\n"
        "    TRUNCATION_SUFFIX = '...[log_line_truncated]'\n\n"
        "    def format(self, record: logging.LogRecord) -> str:\n"
        "        payload = {\n"
        "            'level': record.levelname,\n"
        "            'logger': record.name,\n"
        "            'message': record.getMessage(),\n"
        "            'module': record.module,\n"
        "        }\n"
        "        return json.dumps(payload, sort_keys=True)\n",
        "TIMESTAMP_LAYOUT = '%Y-%m-%dT%H:%M:%SZ'",
    ),
    (
        "web/styles/design_tokens.ts",
        "export interface SurfacePalette {\n"
        "  readonly brandPrimaryHex: string;\n"
        "  readonly neutralCanvasHex: string;\n"
        "  readonly cardShadowCss: string;\n"
        "  readonly fontStackSans: string;\n"
        "}\n\n"
        "export const LIGHT_SURFACE_PALETTE: SurfacePalette = {\n"
        "  brandPrimaryHex: '#1A73E8',\n"
        "  neutralCanvasHex: '#F8F9FA',\n"
        "  cardShadowCss: 'rgba(0, 0, 0, 0.08)',\n"
        "  fontStackSans: 'Inter, system-ui, -apple-system, sans-serif',\n"
        "};\n",
        "brandPrimaryHex: '#1A73E8'",
    ),
    (
        "ops/readiness_probe.go",
        "package ops\n\n"
        "import (\n"
        "\t\"net/http\"\n"
        "\t\"strings\"\n"
        ")\n\n"
        "const HealthEndpointPath = \"/internal/readyz\"\n"
        "const ExpectedComponentState = \"SERVING\"\n\n"
        "func CheckUpstreamBanner(headerVal string, status string) bool {\n"
        "\tif status != \"HTTP_OK\" {\n"
        "\t\treturn false\n"
        "\t}\n"
        "\treturn strings.Contains(headerVal, ExpectedComponentState)\n"
        "}\n",
        "const HealthEndpointPath = \"/internal/readyz\"",
    ),
    (
        "docker/Dockerfile.ingest",
        "FROM python:slim-bookworm AS base_image\n"
        "WORKDIR /opt/mesh_ingest\n"
        "ENV PYTHONDONTWRITEBYTECODE=true\n"
        "ENV PYTHONUNBUFFERED=true\n"
        "RUN groupadd -r ingestgrp && useradd -r -g ingestgrp ingestusr\n"
        "COPY wheels/ /tmp/wheels/\n"
        "RUN pip install --no-index --find-links=/tmp/wheels mesh-ingest-service\n"
        "USER ingestusr\n"
        "ENTRYPOINT [\"python\", \"-m\", \"mesh_ingest.daemon\"]\n",
        "WORKDIR /opt/mesh_ingest",
    ),
    (
        "metrics/prometheus_scrape.yaml",
        "scrape_configs:\n"
        "  - job_name: mesh_control_plane\n"
        "    scheme: https\n"
        "    metrics_path: /metrics/openmetrics\n"
        "    honor_labels: true\n"
        "    tls_config:\n"
        "      ca_file: /etc/certs/internal_root_ca.pem\n"
        "      insecure_skip_verify: false\n"
        "    relabel_configs:\n"
        "      - source_labels: [__meta_kubernetes_namespace]\n"
        "        target_label: k8s_namespace\n",
        "metrics_path: /metrics/openmetrics",
    ),
    (
        "auth/oidc_verifier.py",
        "from typing import Sequence\n\n"
        "TRUSTED_OIDC_ISSUERS: tuple[str, ...] = (\n"
        "    'https://accounts.corp.internal',\n"
        "    'https://workload-idp.corp.internal',\n"
        ")\n"
        "REQUIRED_JWS_FAMILY = 'ECDSA_P256'\n"
        "AUDIENCE_PREFIX = 'spiffe://corp.internal/ns/'\n\n"
        "def validate_token_claims(issuer: str, alg: str, audiences: Sequence[str]) -> bool:\n"
        "    if alg != REQUIRED_JWS_FAMILY or issuer not in TRUSTED_OIDC_ISSUERS:\n"
        "        return False\n"
        "    return any(aud.startswith(AUDIENCE_PREFIX) for aud in audiences)\n",
        "REQUIRED_JWS_FAMILY = 'ECDSA_P256'",
    ),
    (
        "db/migrations/audit_archive.sql",
        "-- Migration: create partial index on non-purged compliance events\n"
        "CREATE INDEX CONCURRENTLY IF NOT EXISTS idx_compliance_ledger_actor_ts\n"
        "ON audit_schema.compliance_ledger (organization_slug, recorded_at DESC, action_verb)\n"
        "WHERE purged_at IS NULL AND legal_hold_flag = TRUE;\n\n"
        "COMMENT ON INDEX audit_schema.idx_compliance_ledger_actor_ts IS\n"
        "    'Supports descending cursor pagination for tenant compliance exports';\n",
        "idx_compliance_ledger_actor_ts",
    ),
    (
        "cache/eviction_policy.py",
        "from collections import OrderedDict\n"
        "from typing import Generic, TypeVar\n\n"
        "K = TypeVar('K')\n"
        "V = TypeVar('V')\n\n"
        "class SegmentedLruRing(Generic[K, V]):\n"
        "    POLICY_IDENTIFIER = 'segmented_lru_protected'\n\n"
        "    def __init__(self) -> None:\n"
        "        self._probationary: OrderedDict[K, V] = OrderedDict()\n"
        "        self._protected: OrderedDict[K, V] = OrderedDict()\n\n"
        "    def clear_all(self) -> None:\n"
        "        self._probationary.clear()\n"
        "        self._protected.clear()\n",
        "POLICY_IDENTIFIER = 'segmented_lru_protected'",
    ),
    (
        "cli/command_flags.py",
        "import argparse\n\n"
        "def build_diagnostics_cli() -> argparse.ArgumentParser:\n"
        "    parser = argparse.ArgumentParser(\n"
        "        prog='meshdiag',\n"
        "        description='Inspect control-plane topology and certificate state',\n"
        "    )\n"
        "    parser.add_argument('--verbose', action='store_true', help='Emit debug trace logs')\n"
        "    parser.add_argument('--dry-run', action='store_true', help='Validate without mutating state')\n"
        "    parser.add_argument('--output', choices=('table', 'yaml', 'jsonl'), default='table')\n"
        "    return parser\n",
        "prog='meshdiag'",
    ),
    (
        "ci/ruff_config.toml",
        "[tool.ruff]\n"
        "target-platform = 'linux_aarch64'\n"
        "respect-gitignore = true\n\n"
        "[tool.ruff.lint]\n"
        "select = ['E', 'F', 'I', 'B', 'SIM', 'UP']\n"
        "ignore = ['ANN']\n\n"
        "[tool.ruff.lint.isort]\n"
        "force-sort-within-sections = true\n"
        "combine-as-imports = true\n\n"
        "[tool.ruff.format]\n"
        "quote-style = 'single'\n"
        "indent-style = 'space'\n",
        "target-platform = 'linux_aarch64'",
    ),
    (
        "notify/slack_template.json",
        "{\n"
        "  \"channel\": \"#sre-deploy-feed\",\n"
        "  \"username\": \"release-herald-bot\",\n"
        "  \"icon_emoji\": \":satellite:\",\n"
        "  \"unfurl_links\": false,\n"
        "  \"unfurl_media\": false,\n"
        "  \"footer_label\": \"automated-pipeline-notification\"\n"
        "}\n",
        "\"channel\": \"#sre-deploy-feed\"",
    ),
    (
        "web/middleware/cors_headers.ts",
        "export const ALLOWED_CORS_METHODS: readonly string[] = [\n"
        "  'GET',\n"
        "  'POST',\n"
        "  'PUT',\n"
        "  'PATCH',\n"
        "  'DELETE',\n"
        "];\n\n"
        "export const EXPOSED_RESPONSE_HEADERS: readonly string[] = [\n"
        "  'X-Request-Trace-Id',\n"
        "  'X-Upstream-Cluster',\n"
        "  'X-Content-Type-Options',\n"
        "];\n",
        "'X-Request-Trace-Id'",
    ),
]


@dataclass
class TrajectorySpec:
    traj_id: str
    regime: str  # 'latent_bridge' or 'explicit_cot'
    domain: str
    delta_kind: str  # 'same_len' or 'var_len'
    granule_id: str
    src_path: str
    src_symbol: str
    src_old_body: str
    src_new_body: str
    src_old_granule_sub: str
    src_new_granule_sub: str
    mid_turns: dict[int, dict[str, Any]]  # turn_idx -> bridge or cot spec
    query_prompt: str
    old_answer: int
    new_answer: int
    num_pre_query_blocks: int = 15
    src_ack: str = "OK."


def build_trajectory_suite() -> list[TrajectorySpec]:
    """Construct all 20 realistic 15-16 turn trajectories (10 Latent Bridge + 10 Explicit CoT)."""
    suite: list[TrajectorySpec] = []

    # ------------------------------------------------------------------
    # REGIME 1: 10 Latent Symbol-Bridge Trajectories (Pure Passive Re-Prefill)
    # ------------------------------------------------------------------
    latent_defs = [
        # L01: API Gateway Rate-Limit Policy (same_len, Delta=0)
        (
            "L01_gateway_quota", "coding", "same_len",
            "config/runtime.env", "ACTIVE_SLOT",
            "ACTIVE_SLOT = 'slot_b'\n",
            "ACTIVE_SLOT = 'slot_c'\n",
            "ACTIVE_SLOT = 'slot_b'", "ACTIVE_SLOT = 'slot_c'",
            "Recorded ACTIVE_SLOT.",
            8, "router/slot_policy.py",
            "from config.runtime import ACTIVE_SLOT\n"
            "SLOT_TO_POLICY = {'slot_a': 'pol_jade', 'slot_b': 'pol_amber', 'slot_c': 'pol_cobalt', 'slot_d': 'pol_onyx'}\n"
            "RESOLVED_POLICY = SLOT_TO_POLICY[ACTIVE_SLOT]\n",
            "RESOLVED_POLICY = SLOT_TO_POLICY[ACTIVE_SLOT]",
            "Recorded RESOLVED_POLICY.",
            13, "gateway/quota_limits.py",
            "from router.slot_policy import RESOLVED_POLICY\n"
            "POLICY_TO_QUOTA = {'pol_jade': 34, 'pol_amber': 76, 'pol_cobalt': 148, 'pol_onyx': 290}\n"
            "INGRESS_QUOTA = POLICY_TO_QUOTA[RESOLVED_POLICY]\n",
            "INGRESS_QUOTA = POLICY_TO_QUOTA[RESOLVED_POLICY]",
            "Recorded INGRESS_QUOTA.",
            "Give RESOLVED_POLICY and the integer INGRESS_QUOTA in the exact format `RESOLVED_POLICY=name, INGRESS_QUOTA=number` (one line only, no explanation):",
            76, 148,
        ),
        # L02: PostgreSQL Connection Pool Sizing (var_len, Delta > 0)
        (
            "L02_pgbouncer_conns", "sql_config", "var_len",
            "db/cluster_mode.env", "DB_MODE",
            "DB_MODE = 'mode_b'\n",
            "# batch window\nDB_MODE = 'mode_c'\n",
            "DB_MODE = 'mode_b'", "DB_MODE = 'mode_c'",
            "Recorded DB_MODE.",
            7, "db/pool_profile.py",
            "from db.cluster_mode import DB_MODE\n"
            "MODE_TO_TIER = {'mode_a': 'tier_bronze', 'mode_b': 'tier_silver', 'mode_c': 'tier_gold', 'mode_d': 'tier_platinum'}\n"
            "RESOLVED_TIER = MODE_TO_TIER[DB_MODE]\n",
            "RESOLVED_TIER = MODE_TO_TIER[DB_MODE]",
            "Recorded RESOLVED_TIER.",
            12, "db/pgbouncer_limits.py",
            "from db.pool_profile import RESOLVED_TIER\n"
            "TIER_TO_CONNS = {'tier_bronze': 28, 'tier_silver': 64, 'tier_gold': 180, 'tier_platinum': 320}\n"
            "MAX_DB_CONNS = TIER_TO_CONNS[RESOLVED_TIER]\n",
            "MAX_DB_CONNS = TIER_TO_CONNS[RESOLVED_TIER]",
            "Recorded MAX_DB_CONNS.",
            "Give RESOLVED_TIER and the integer MAX_DB_CONNS in the exact format `RESOLVED_TIER=name, MAX_DB_CONNS=number` (one line only, no explanation):",
            64, 180,
        ),
        # L03: Billing Tax Basis-Points Jurisdiction (same_len, Delta=0)
        (
            "L03_billing_tax_bps", "sql", "same_len",
            "billing/region.env", "TAX_ZONE",
            "TAX_ZONE = 'zone_b'\n",
            "TAX_ZONE = 'zone_c'\n",
            "TAX_ZONE = 'zone_b'", "TAX_ZONE = 'zone_c'",
            "Recorded TAX_ZONE.",
            8, "billing/schedule_mapper.py",
            "from billing.region import TAX_ZONE\n"
            "ZONE_TO_SCHED = {'zone_a': 'sched_low', 'zone_b': 'sched_mid', 'zone_c': 'sched_high', 'zone_d': 'sched_top'}\n"
            "TAX_SCHED = ZONE_TO_SCHED[TAX_ZONE]\n",
            "TAX_SCHED = ZONE_TO_SCHED[TAX_ZONE]",
            "Recorded TAX_SCHED.",
            13, "billing/ledger_rates.py",
            "from billing.schedule_mapper import TAX_SCHED\n"
            "SCHED_TO_BPS = {'sched_low': 45, 'sched_mid': 75, 'sched_high': 135, 'sched_top': 215}\n"
            "ACTIVE_TAX_BPS = SCHED_TO_BPS[TAX_SCHED]\n",
            "ACTIVE_TAX_BPS = SCHED_TO_BPS[TAX_SCHED]",
            "Recorded ACTIVE_TAX_BPS.",
            "Give TAX_SCHED and the integer ACTIVE_TAX_BPS in the exact format `TAX_SCHED=name, ACTIVE_TAX_BPS=number` (one line only, no explanation):",
            75, 135,
        ),
        # L04: Stream Consumer Fetch Partition Batch (var_len, Delta < 0)
        (
            "L04_stream_fetch_batch", "config", "var_len",
            "stream/consumer.env", "STREAM_FLAG",
            "# Legacy fallback comment removed\nSTREAM_FLAG = 'flag_c'\n",
            "STREAM_FLAG = 'flag_b'\n",
            "STREAM_FLAG = 'flag_c'", "STREAM_FLAG = 'flag_b'",
            "Recorded STREAM_FLAG.",
            7, "stream/driver_preset.py",
            "from stream.consumer import STREAM_FLAG\n"
            "FLAG_TO_PRESET = {'flag_a': 'pre_eco', 'flag_b': 'pre_std', 'flag_c': 'pre_fast', 'flag_d': 'pre_max'}\n"
            "ACTIVE_PRESET = FLAG_TO_PRESET[STREAM_FLAG]\n",
            "ACTIVE_PRESET = FLAG_TO_PRESET[STREAM_FLAG]",
            "Recorded ACTIVE_PRESET.",
            12, "stream/fetcher_cfg.py",
            "from stream.driver_preset import ACTIVE_PRESET\n"
            "PRESET_TO_BATCH = {'pre_eco': 64, 'pre_std': 256, 'pre_fast': 768, 'pre_max': 1536}\n"
            "FETCH_BATCH_CAP = PRESET_TO_BATCH[ACTIVE_PRESET]\n",
            "FETCH_BATCH_CAP = PRESET_TO_BATCH[ACTIVE_PRESET]",
            "Recorded FETCH_BATCH_CAP.",
            "Give ACTIVE_PRESET and the integer FETCH_BATCH_CAP in the exact format `ACTIVE_PRESET=name, FETCH_BATCH_CAP=number` (one line only, no explanation):",
            768, 256,
        ),
        # L05: Sharding Consistent-Hash Virtual Nodes (same_len, Delta=0)
        (
            "L05_shard_vnodes", "coding", "same_len",
            "cache/topology.env", "RING_KEY",
            "RING_KEY = 'ring_b'\n",
            "RING_KEY = 'ring_c'\n",
            "RING_KEY = 'ring_b'", "RING_KEY = 'ring_c'",
            "Recorded RING_KEY.",
            8, "cache/hash_strategy.py",
            "from cache.topology import RING_KEY\n"
            "RING_TO_STRAT = {'ring_a': 'strat_lean', 'ring_b': 'strat_even', 'ring_c': 'strat_wide', 'ring_d': 'strat_full'}\n"
            "HASH_STRAT = RING_TO_STRAT[RING_KEY]\n",
            "HASH_STRAT = RING_TO_STRAT[RING_KEY]",
            "Recorded HASH_STRAT.",
            13, "cache/shard_router.py",
            "from cache.hash_strategy import HASH_STRAT\n"
            "STRAT_TO_VNODES = {'strat_lean': 32, 'strat_even': 128, 'strat_wide': 384, 'strat_full': 896}\n"
            "VNODE_COUNT = STRAT_TO_VNODES[HASH_STRAT]\n",
            "VNODE_COUNT = STRAT_TO_VNODES[HASH_STRAT]",
            "Recorded VNODE_COUNT.",
            "Give HASH_STRAT and the integer VNODE_COUNT in the exact format `HASH_STRAT=name, VNODE_COUNT=number` (one line only, no explanation):",
            128, 384,
        ),
        # L06: gRPC Deadline Budget by SLA Class (var_len, Delta > 0)
        (
            "L06_grpc_deadline_ms", "coding", "var_len",
            "rpc/sla_tier.env", "SLA_CODE",
            "SLA_CODE = 'sla_b'\n",
            "# enterprise\nSLA_CODE = 'sla_c'\n",
            "SLA_CODE = 'sla_b'", "SLA_CODE = 'sla_c'",
            "Recorded SLA_CODE.",
            7, "rpc/qos_class.py",
            "from rpc.sla_tier import SLA_CODE\n"
            "SLA_TO_SPEED = {'sla_a': 'speed_slow', 'sla_b': 'speed_normal', 'sla_c': 'speed_fast', 'sla_d': 'speed_instant'}\n"
            "RESOLVED_SPEED = SLA_TO_SPEED[SLA_CODE]\n",
            "RESOLVED_SPEED = SLA_TO_SPEED[SLA_CODE]",
            "Recorded RESOLVED_SPEED.",
            12, "rpc/channel_options.py",
            "from rpc.qos_class import RESOLVED_SPEED\n"
            "SPEED_TO_MS = {'speed_slow': 920, 'speed_normal': 540, 'speed_fast': 240, 'speed_instant': 110}\n"
            "DEADLINE_MS = SPEED_TO_MS[RESOLVED_SPEED]\n",
            "DEADLINE_MS = SPEED_TO_MS[RESOLVED_SPEED]",
            "Recorded DEADLINE_MS.",
            "Give RESOLVED_SPEED and the integer DEADLINE_MS in the exact format `RESOLVED_SPEED=name, DEADLINE_MS=number` (one line only, no explanation):",
            540, 240,
        ),
        # L07: Storage LSM Compaction IOPS Throttle (same_len, Delta=0)
        (
            "L07_compaction_iops", "config", "same_len",
            "storage/disk.env", "DISK_CODE",
            "DISK_CODE = 'disk_b'\n",
            "DISK_CODE = 'disk_c'\n",
            "DISK_CODE = 'disk_b'", "DISK_CODE = 'disk_c'",
            "Recorded DISK_CODE.",
            8, "storage/io_scheduler.py",
            "from storage.disk import DISK_CODE\n"
            "DISK_TO_SCHED = {'disk_a': 'io_calm', 'disk_b': 'io_steady', 'disk_c': 'io_brisk', 'disk_d': 'io_peak'}\n"
            "IO_SCHED = DISK_TO_SCHED[DISK_CODE]\n",
            "IO_SCHED = DISK_TO_SCHED[DISK_CODE]",
            "Recorded IO_SCHED.",
            13, "storage/lsm_compactor.py",
            "from storage.io_scheduler import IO_SCHED\n"
            "SCHED_TO_IOPS = {'io_calm': 45, 'io_steady': 160, 'io_brisk': 620, 'io_peak': 1400}\n"
            "COMPACT_IOPS = SCHED_TO_IOPS[IO_SCHED]\n",
            "COMPACT_IOPS = SCHED_TO_IOPS[IO_SCHED]",
            "Recorded COMPACT_IOPS.",
            "Give IO_SCHED and the integer COMPACT_IOPS in the exact format `IO_SCHED=name, COMPACT_IOPS=number` (one line only, no explanation):",
            160, 620,
        ),
        # L08: CI Build Sandbox Memory Ceiling (var_len, Delta < 0)
        (
            "L08_sandbox_mem_mb", "config", "var_len",
            "ci/runner.env", "RUNNER_KEY",
            "# Legacy fallback comment removed\nRUNNER_KEY = 'run_c'\n",
            "RUNNER_KEY = 'run_b'\n",
            "RUNNER_KEY = 'run_c'", "RUNNER_KEY = 'run_b'",
            "Recorded RUNNER_KEY.",
            7, "ci/cgroup_profile.py",
            "from ci.runner import RUNNER_KEY\n"
            "RUN_TO_CG = {'run_a': 'cg_tiny', 'run_b': 'cg_base', 'run_c': 'cg_plus', 'run_d': 'cg_huge'}\n"
            "CGROUP_CLASS = RUN_TO_CG[RUNNER_KEY]\n",
            "CGROUP_CLASS = RUN_TO_CG[RUNNER_KEY]",
            "Recorded CGROUP_CLASS.",
            12, "ci/sandbox_exec.py",
            "from ci.cgroup_profile import CGROUP_CLASS\n"
            "CG_TO_MB = {'cg_tiny': 1024, 'cg_base': 4096, 'cg_plus': 16384, 'cg_huge': 32768}\n"
            "SANDBOX_MB = CG_TO_MB[CGROUP_CLASS]\n",
            "SANDBOX_MB = CG_TO_MB[CGROUP_CLASS]",
            "Recorded SANDBOX_MB.",
            "Give CGROUP_CLASS and the integer SANDBOX_MB in the exact format `CGROUP_CLASS=name, SANDBOX_MB=number` (one line only, no explanation):",
            16384, 4096,
        ),
        # L09: Vector Index HNSW ef_search Recall Mode (same_len, Delta=0)
        (
            "L09_hnsw_ef_search", "coding", "same_len",
            "search/index.env", "RECALL_KEY",
            "RECALL_KEY = 'rec_b'\n",
            "RECALL_KEY = 'rec_c'\n",
            "RECALL_KEY = 'rec_b'", "RECALL_KEY = 'rec_c'",
            "Recorded RECALL_KEY.",
            8, "search/ann_tuner.py",
            "from search.index import RECALL_KEY\n"
            "REC_TO_BEAM = {'rec_a': 'beam_low', 'rec_b': 'beam_mid', 'rec_c': 'beam_high', 'rec_d': 'beam_max'}\n"
            "BEAM_CLASS = REC_TO_BEAM[RECALL_KEY]\n",
            "BEAM_CLASS = REC_TO_BEAM[RECALL_KEY]",
            "Recorded BEAM_CLASS.",
            13, "search/hnsw_query.py",
            "from search.ann_tuner import BEAM_CLASS\n"
            "BEAM_TO_EF = {'beam_low': 24, 'beam_mid': 64, 'beam_high': 192, 'beam_max': 512}\n"
            "HNSW_EF_VAL = BEAM_TO_EF[BEAM_CLASS]\n",
            "HNSW_EF_VAL = BEAM_TO_EF[BEAM_CLASS]",
            "Recorded HNSW_EF_VAL.",
            "Give BEAM_CLASS and the integer HNSW_EF_VAL in the exact format `BEAM_CLASS=name, HNSW_EF_VAL=number` (one line only, no explanation):",
            64, 192,
        ),
        # L10: SQL Dead-Letter Queue Retention Hours (var_len, Delta > 0)
        (
            "L10_dlq_retention_hrs", "sql", "var_len",
            "events/dlq_tier.env", "DLQ_TAG",
            "DLQ_TAG = 'tag_b'\n",
            "# compliance\nDLQ_TAG = 'tag_c'\n",
            "DLQ_TAG = 'tag_b'", "DLQ_TAG = 'tag_c'",
            "Recorded DLQ_TAG.",
            7, "events/dlq_policy.py",
            "from events.dlq_tier import DLQ_TAG\n"
            "TAG_TO_RET = {'tag_a': 'ret_short', 'tag_b': 'ret_norm', 'tag_c': 'ret_long', 'tag_d': 'ret_perm'}\n"
            "RET_CLASS = TAG_TO_RET[DLQ_TAG]\n",
            "RET_CLASS = TAG_TO_RET[DLQ_TAG]",
            "Recorded RET_CLASS.",
            12, "events/dlq_sweeper.py",
            "from events.dlq_policy import RET_CLASS\n"
            "RET_TO_HRS = {'ret_short': 12, 'ret_norm': 48, 'ret_long': 168, 'ret_perm': 720}\n"
            "DLQ_MAX_HRS = RET_TO_HRS[RET_CLASS]\n",
            "DLQ_MAX_HRS = RET_TO_HRS[RET_CLASS]",
            "Recorded DLQ_MAX_HRS.",
            "Give RET_CLASS and the integer DLQ_MAX_HRS in the exact format `RET_CLASS=name, DLQ_MAX_HRS=number` (one line only, no explanation):",
            48, 168,
        ),
    ]

    for (
        tid, dom, dkind, spath, ssym, sold, snew, gold, gnew, s_ack,
        t1_idx, t1_path, t1_body, t1_gran, t1_ack,
        t2_idx, t2_path, t2_body, t2_gran, t2_ack,
        q_prompt, old_ans, new_ans,
    ) in latent_defs:
        suite.append(
            TrajectorySpec(
                traj_id=tid,
                regime="latent_bridge",
                domain=dom,
                delta_kind=dkind,
                granule_id=f"{spath}::{ssym}",
                src_path=spath,
                src_symbol=ssym,
                src_old_body=sold,
                src_new_body=snew,
                src_old_granule_sub=gold,
                src_new_granule_sub=gnew,
                src_ack=s_ack,
                mid_turns={
                    t1_idx: {"kind": "bridge", "path": t1_path, "body": t1_body, "granule_sub": t1_gran, "ack": t1_ack},
                    t2_idx: {"kind": "bridge", "path": t2_path, "body": t2_body, "granule_sub": t2_gran, "ack": t2_ack},
                },
                query_prompt=q_prompt,
                old_answer=old_ans,
                new_answer=new_ans,
                num_pre_query_blocks=15,
            )
        )

    # ------------------------------------------------------------------
    # REGIME 2: 10 Explicit CoT Note-Taking / Scratchpad Trajectories
    #   - C01..C05: 1-hop live-decoded scratchpad note at Turn 8
    #   - C06..C10: 2-hop live-decoded scratchpad notes at Turn 6 & Turn 11
    # ------------------------------------------------------------------
    cot_1hop_defs = [
        (
            "C01_cot1_retry_wait", "coding", "same_len",
            "config/retry.env", "RETRY_CAP",
            "SERVICE_ID = \"billing-gw\"\nRETRY_CAP = 3\nBACKOFF_SEC = 4\n",
            "SERVICE_ID = \"billing-gw\"\nRETRY_CAP = 8\nBACKOFF_SEC = 4\n",
            "RETRY_CAP = 3", "RETRY_CAP = 8",
            "File `gateway/timeout.py` defines `MAX_WAIT_SEC = RETRY_CAP * BACKOFF_SEC` using `config/retry.env`. "
            "Show the multiplication and state `MAX_WAIT_SEC = <integer>` in one short line.",
            "From the note recorded above, what is the exact integer value of `MAX_WAIT_SEC`? Reply with ONLY the integer:",
            12, 32,
        ),
        (
            "C02_cot1_cluster_nodes", "config", "var_len",
            "cluster/topology.env", "SHARD_COUNT",
            "REGION_TAG = \"us-east\"\nSHARD_COUNT = 4\nREPLICAS_PER_SHARD = 3\n",
            "# Expanded shard topology\nREGION_TAG = \"us-east\"\nSHARD_COUNT = 12\nREPLICAS_PER_SHARD = 3\n",
            "SHARD_COUNT = 4", "SHARD_COUNT = 12",
            "File `cluster/capacity.py` defines `TOTAL_DATA_NODES = SHARD_COUNT * REPLICAS_PER_SHARD` using `cluster/topology.env`. "
            "Show the multiplication and state `TOTAL_DATA_NODES = <integer>` in one short line.",
            "From the note recorded above, what is the exact integer value of `TOTAL_DATA_NODES`? Reply with ONLY the integer:",
            12, 36,
        ),
        (
            "C03_cot1_unit_charge", "sql", "same_len",
            "billing/fees.sql", "BASE_FEE_CENTS",
            "CURRENCY = \"USD\"\nBASE_FEE_CENTS = 20\nSURCHARGE_CENTS = 15\n",
            "CURRENCY = \"USD\"\nBASE_FEE_CENTS = 50\nSURCHARGE_CENTS = 15\n",
            "BASE_FEE_CENTS = 20", "BASE_FEE_CENTS = 50",
            "File `billing/checkout.py` defines `UNIT_CHARGE_CENTS = BASE_FEE_CENTS + SURCHARGE_CENTS` using `billing/fees.sql`. "
            "Show the addition and state `UNIT_CHARGE_CENTS = <integer>` in one short line.",
            "From the note recorded above, what is the exact integer value of `UNIT_CHARGE_CENTS`? Reply with ONLY the integer:",
            35, 65,
        ),
        (
            "C04_cot1_inflight_jobs", "coding", "var_len",
            "worker/pool.toml", "WORKER_THREADS",
            "# Deprecated warmup comment removed after tuning\nPOOL_NAME = \"async-io\"\nWORKER_THREADS = 6\nQUEUE_PER_THREAD = 5\n",
            "POOL_NAME = \"async-io\"\nWORKER_THREADS = 11\nQUEUE_PER_THREAD = 5\n",
            "WORKER_THREADS = 6", "WORKER_THREADS = 11",
            "File `worker/dispatcher.py` defines `MAX_INFLIGHT_JOBS = WORKER_THREADS * QUEUE_PER_THREAD` using `worker/pool.toml`. "
            "Show the multiplication and state `MAX_INFLIGHT_JOBS = <integer>` in one short line.",
            "From the note recorded above, what is the exact integer value of `MAX_INFLIGHT_JOBS`? Reply with ONLY the integer:",
            30, 55,
        ),
        (
            "C05_cot1_sql_prefetch", "sql", "same_len",
            "db/storage_params.sql", "SQL_PAGE_KB",
            "WAL_SYNC_MODE = \"fsync\"\nSQL_PAGE_KB = 8\nPREFETCH_PAGES = 10\n",
            "WAL_SYNC_MODE = \"fsync\"\nSQL_PAGE_KB = 4\nPREFETCH_PAGES = 10\n",
            "SQL_PAGE_KB = 8", "SQL_PAGE_KB = 4",
            "File `db/buffer_mgr.py` defines `PREFETCH_BUFFER_KB = SQL_PAGE_KB * PREFETCH_PAGES` using `db/storage_params.sql`. "
            "Show the multiplication and state `PREFETCH_BUFFER_KB = <integer>` in one short line.",
            "From the note recorded above, what is the exact integer value of `PREFETCH_BUFFER_KB`? Reply with ONLY the integer:",
            80, 40,
        ),
    ]

    for tid, dom, dkind, spath, ssym, sold, snew, gold, gnew, b8_prompt, q_prompt, old_ans, new_ans in cot_1hop_defs:
        suite.append(
            TrajectorySpec(
                traj_id=tid,
                regime="explicit_cot",
                domain=dom,
                delta_kind=dkind,
                granule_id=f"{spath}::{ssym}",
                src_path=spath,
                src_symbol=ssym,
                src_old_body=sold,
                src_new_body=snew,
                src_old_granule_sub=gold,
                src_new_granule_sub=gnew,
                mid_turns={
                    8: {"kind": "cot_note", "user_prompt": b8_prompt},
                },
                query_prompt=q_prompt,
                old_answer=old_ans,
                new_answer=new_ans,
                num_pre_query_blocks=14,
            )
        )

    cot_2hop_defs = [
        (
            "C06_cot2_watchdog_sec", "coding", "var_len",
            "config/limits.env", "RETRY_CAP",
            "CLIENT_MODE = \"strict\"\nRETRY_CAP = 2\n",
            "# Raised retry cap for flaky WAN link\nCLIENT_MODE = \"strict\"\nRETRY_CAP = 6\n",
            "RETRY_CAP = 2", "RETRY_CAP = 6",
            "File `core/attempts.py` defines `TOTAL_ATTEMPTS = RETRY_CAP + 1` from `config/limits.env`. "
            "Compute `TOTAL_ATTEMPTS` and state the exact integer in one concise sentence.",
            "File `gateway/watchdog.py` defines `WATCHDOG_SEC = TOTAL_ATTEMPTS * 5` using `TOTAL_ATTEMPTS` recorded earlier. "
            "Compute `WATCHDOG_SEC` and state the exact integer in one concise sentence.",
            "What is the exact integer value of `WATCHDOG_SEC`? Reply with ONLY the integer:",
            15, 35,
        ),
        (
            "C07_cot2_reserved_sockets", "coding", "same_len",
            "runtime/cpu.env", "CORE_COUNT",
            "NUMA_PINNING = \"on\"\nCORE_COUNT = 4\n",
            "NUMA_PINNING = \"on\"\nCORE_COUNT = 8\n",
            "CORE_COUNT = 4", "CORE_COUNT = 8",
            "File `runtime/threads.py` defines `IO_THREADS = CORE_COUNT * 2` from `runtime/cpu.env`. "
            "Compute `IO_THREADS` and state the exact integer in one concise sentence.",
            "File `runtime/sockets.py` defines `RESERVED_SOCKETS = IO_THREADS + 10` using `IO_THREADS` recorded earlier. "
            "Compute `RESERVED_SOCKETS` and state the exact integer in one concise sentence.",
            "What is the exact integer value of `RESERVED_SOCKETS`? Reply with ONLY the integer:",
            18, 26,
        ),
        (
            "C08_cot2_token_bucket", "config", "var_len",
            "quota/credits.toml", "BASE_CREDITS",
            "# Legacy burst floor comment cleaned up\nENFORCE_QUOTA = true\nBASE_CREDITS = 5\n",
            "ENFORCE_QUOTA = true\nBASE_CREDITS = 12\n",
            "BASE_CREDITS = 5", "BASE_CREDITS = 12",
            "File `quota/tier.py` defines `BURST_CREDITS = BASE_CREDITS + 3` from `quota/credits.toml`. "
            "Compute `BURST_CREDITS` and state the exact integer in one concise sentence.",
            "File `quota/bucket.py` defines `TOKEN_BUCKET_SIZE = BURST_CREDITS * 10` using `BURST_CREDITS` recorded earlier. "
            "Compute `TOKEN_BUCKET_SIZE` and state the exact integer in one concise sentence.",
            "What is the exact integer value of `TOKEN_BUCKET_SIZE`? Reply with ONLY the integer:",
            80, 150,
        ),
        (
            "C09_cot2_max_consumers", "config", "same_len",
            "kafka/broker.env", "PARTITION_FACTOR",
            "COMPRESSION = \"lz4\"\nPARTITION_FACTOR = 3\n",
            "COMPRESSION = \"lz4\"\nPARTITION_FACTOR = 7\n",
            "PARTITION_FACTOR = 3", "PARTITION_FACTOR = 7",
            "File `kafka/topic.py` defines `TOPIC_PARTITIONS = PARTITION_FACTOR * 2` from `kafka/broker.env`. "
            "Compute `TOPIC_PARTITIONS` and state the exact integer in one concise sentence.",
            "File `kafka/group.py` defines `MAX_CONSUMERS = TOPIC_PARTITIONS + 4` using `TOPIC_PARTITIONS` recorded earlier. "
            "Compute `MAX_CONSUMERS` and state the exact integer in one concise sentence.",
            "What is the exact integer value of `MAX_CONSUMERS`? Reply with ONLY the integer:",
            10, 18,
        ),
        (
            "C10_cot2_arena_mb", "sql_config", "var_len",
            "cache/segments.env", "CACHE_SEGMENTS",
            "ALLOCATOR = \"jemalloc\"\nCACHE_SEGMENTS = 4\n",
            "# High-memory node configuration\nALLOCATOR = \"jemalloc\"\nCACHE_SEGMENTS = 10\n",
            "CACHE_SEGMENTS = 4", "CACHE_SEGMENTS = 10",
            "File `cache/arena.py` defines `ACTIVE_SLABS = CACHE_SEGMENTS + 2` from `cache/segments.env`. "
            "Compute `ACTIVE_SLABS` and state the exact integer in one concise sentence.",
            "File `cache/memory.py` defines `ARENA_SIZE_MB = ACTIVE_SLABS * 4` using `ACTIVE_SLABS` recorded earlier. "
            "Compute `ARENA_SIZE_MB` and state the exact integer in one concise sentence.",
            "What is the exact integer value of `ARENA_SIZE_MB`? Reply with ONLY the integer:",
            24, 48,
        ),
    ]

    for tid, dom, dkind, spath, ssym, sold, snew, gold, gnew, p6, p11, q_prompt, old_ans, new_ans in cot_2hop_defs:
        suite.append(
            TrajectorySpec(
                traj_id=tid,
                regime="explicit_cot",
                domain=dom,
                delta_kind=dkind,
                granule_id=f"{spath}::{ssym}",
                src_path=spath,
                src_symbol=ssym,
                src_old_body=sold,
                src_new_body=snew,
                src_old_granule_sub=gold,
                src_new_granule_sub=gnew,
                mid_turns={
                    6: {"kind": "cot_note", "user_prompt": p6},
                    11: {"kind": "cot_note", "user_prompt": p11},
                },
                query_prompt=q_prompt,
                old_answer=old_ans,
                new_answer=new_ans,
                num_pre_query_blocks=15,
            )
        )

    return suite


# ---------------------------------------------------------------------------
# 4. Turn Tokenization, Live Rollout, and 5-Method Reconciliation Engine
# ---------------------------------------------------------------------------


def build_passive_turn_ids(
    tokenizer: AutoTokenizer,
    file_path: str,
    file_body: str,
    granule_subtext: str | None = None,
    ack_text: str = "OK.",
) -> tuple[list[int], tuple[int, int], tuple[int, int]]:
    """Format a passive file-inspection turn and return (full_ids, rel_src_span, rel_qry_span)."""
    u_prefix = "<|im_start|>user\n"
    header = f"File {file_path}:\n"
    u_suffix = "<|im_end|>\n<|im_start|>assistant\n"
    a_suffix = "<|im_end|>\n"

    ids_u_pre = tokenizer.encode(u_prefix, add_special_tokens=False)
    ids_hdr = tokenizer.encode(header, add_special_tokens=False)
    ids_u_suf = tokenizer.encode(u_suffix, add_special_tokens=False)
    ids_ack = tokenizer.encode(ack_text, add_special_tokens=False)
    ids_a_suf = tokenizer.encode(a_suffix, add_special_tokens=False)

    target_sub = granule_subtext if (granule_subtext is not None and granule_subtext in file_body) else file_body
    before, after = file_body.split(target_sub, 1)
    ids_before = tokenizer.encode(before, add_special_tokens=False)
    ids_target = tokenizer.encode(target_sub, add_special_tokens=False)
    ids_after = tokenizer.encode(after, add_special_tokens=False)
    ids_body = ids_before + ids_target + ids_after

    body_start = len(ids_u_pre) + len(ids_hdr)
    body_end = body_start + len(ids_body)
    src_rel_start = body_start + len(ids_before)
    src_rel_end = src_rel_start + len(ids_target)

    full_ids = ids_u_pre + ids_hdr + ids_body + ids_u_suf + ids_ack + ids_a_suf
    qry_rel_end = len(full_ids) - len(ids_a_suf)
    return full_ids, (src_rel_start, src_rel_end), (body_start, qry_rel_end)


def generate_cot_turn_into_cache(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    user_prompt_ids: list[int],
    cache: DynamicCache,
    device: str,
    max_new_tokens: int = 44,
    tracker: OnlineAttentionTaintTracker | None = None,
    block_idx: int | None = None,
) -> tuple[str, list[int], tuple[int, int], tuple[int, int]]:
    """Prefill user_prompt_ids, greedy-decode assistant CoT scratchpad note, and close turn with <|im_end|>\\n."""
    stop_ids = {tokenizer.eos_token_id, tokenizer.convert_tokens_to_ids("<|im_end|>")}
    closer_ids = tokenizer.encode("<|im_end|>\n", add_special_tokens=False)
    u_pre_len = len(tokenizer.encode("<|im_start|>user\n", add_special_tokens=False))
    u_suf_len = len(tokenizer.encode("<|im_end|>\n<|im_start|>assistant\n", add_special_tokens=False))

    if tracker is not None and block_idx is not None:
        tracker.set_step_window(block_idx, (u_pre_len, len(user_prompt_ids) - u_suf_len))

    inp = torch.tensor([user_prompt_ids], device=device, dtype=torch.long)
    gen_ids: list[int] = []
    with torch.no_grad():
        out = model.model(input_ids=inp, past_key_values=cache, use_cache=True)
        logits = model.lm_head(out.last_hidden_state[:, -1:, :])[:, 0, :]
        next_tok = int(logits.argmax(dim=-1).item())

        if tracker is not None and block_idx is not None:
            tracker.set_step_window(block_idx, (0, 1))

        while len(gen_ids) < max_new_tokens and next_tok not in stop_ids:
            gen_ids.append(next_tok)
            step_inp = torch.tensor([[next_tok]], device=device, dtype=torch.long)
            step_out = model.model(input_ids=step_inp, past_key_values=cache, use_cache=True)
            step_logits = model.lm_head(step_out.last_hidden_state)
            next_tok = int(step_logits[0, -1, :].argmax(dim=-1).item())

        if tracker is not None:
            tracker.set_step_window(None, None)
        model.model(
            input_ids=torch.tensor([closer_ids], device=device, dtype=torch.long),
            past_key_values=cache,
            use_cache=True,
        )

    full_ids = user_prompt_ids + gen_ids + closer_ids
    src_rel = (len(user_prompt_ids), len(user_prompt_ids) + len(gen_ids))
    qry_rel = (u_pre_len, len(user_prompt_ids) + len(gen_ids))
    text = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
    return text, full_ids, src_rel, qry_rel


def rollout_initial_trajectory(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    spec: TrajectorySpec,
    device: str,
) -> tuple[DynamicCache, MESIDirectory, torch.Tensor, list[int], int]:
    """Execute initial pre-mutation rollout, populating DynamicCache, MESIDirectory, and Influence Matrix."""
    directory = MESIDirectory()
    directory.register_resource(spec.granule_id, spec.src_path, spec.src_symbol, spec.src_old_body)
    directory.cache_tool_read(f"read_file:{spec.src_path}", spec.src_old_body, {spec.granule_id})

    sys_ids = tokenizer.encode(
        "<|im_start|>system\nYou are a precise code analysis agent.<|im_end|>\n",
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
                )
                total_len += len(full_ids)
                directory.register_kv_block(desc)
                tracker.register_completed_block(desc.src_span)

        I_mat = tracker.finalize_influence_matrix(spec.num_pre_query_blocks)

    new_b2_ids, _, _ = build_passive_turn_ids(
        tokenizer,
        spec.src_path,
        spec.src_new_body,
        granule_subtext=spec.src_new_granule_sub,
        ack_text=spec.src_ack,
    )
    delta_tokens = len(new_b2_ids) - len(directory.kv_blocks[2].token_ids)
    if spec.delta_kind == "same_len":
        assert delta_tokens == 0, f"{spec.traj_id} expected delta=0, got {delta_tokens}"
    else:
        assert delta_tokens != 0, f"{spec.traj_id} expected delta!=0, got 0"

    return cache, directory, I_mat, new_b2_ids, delta_tokens


def parse_integer_answer(text: str) -> int | None:
    matches = re.findall(r"-?\d+", text.replace(",", ""))
    if not matches:
        return None
    return int(matches[-1])


def query_reconciled_cache(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    cache: DynamicCache,
    query_ids: list[int],
    device: str,
    max_new_tokens: int = 32,
) -> dict[str, Any]:
    """Run final Turn-16 query against cloned cache; return answer, hidden states, and logits."""
    c_run = clone_cache_prefix(cache, model.config.num_hidden_layers, cache.get_seq_length())
    inp = torch.tensor([query_ids], device=device, dtype=torch.long)
    stop_ids = {tokenizer.eos_token_id, tokenizer.convert_tokens_to_ids("<|im_end|>")}

    with torch.no_grad():
        out = model.model(input_ids=inp, past_key_values=c_run, use_cache=True)
        h_query_block = out.last_hidden_state[0].detach().to(torch.float32).cpu()  # [|B_M|, D]
        h_last = h_query_block[-1]  # [D]
        logits_last = model.lm_head(out.last_hidden_state[:, -1:, :])[0, 0].detach().to(torch.float32).cpu()  # [V]

        gen_ids: list[int] = []
        next_tok = int(logits_last.argmax(dim=-1).item())
        while len(gen_ids) < max_new_tokens and next_tok not in stop_ids:
            gen_ids.append(next_tok)
            if len(gen_ids) >= max_new_tokens:
                break
            step_out = model.model(
                input_ids=torch.tensor([[next_tok]], device=device, dtype=torch.long),
                past_key_values=c_run,
                use_cache=True,
            )
            step_logits = model.lm_head(step_out.last_hidden_state)
            next_tok = int(step_logits[0, -1, :].argmax(dim=-1).item())

    ans_text = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
    return {
        "answer_text": ans_text,
        "parsed_int": parse_integer_answer(ans_text),
        "h_query_block": h_query_block,
        "h_last": h_last,
        "logits_last": logits_last,
    }


def reconcile_and_evaluate_trajectory(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    spec: TrajectorySpec,
    tau_grid: list[float],
    default_tau: float,
    device: str,
) -> dict[str, Any]:
    """Run rollout + evaluate Stale, Leyline, PatchKV, MESI-KV (across tau_grid), and Concord."""
    num_layers = model.config.num_hidden_layers
    inv_freq = model.model.rotary_emb.inv_freq
    scaling = float(getattr(model.model.rotary_emb, "attention_scaling", 1.0))

    old_cache, directory, I_mat, new_b2_ids, delta_b2 = rollout_initial_trajectory(model, tokenizer, spec, device)
    blocks = directory.kv_blocks
    m_blocks = len(blocks)
    src_idx = 2
    old_total_len = old_cache.get_seq_length()
    downstream_total_tokens = sum(len(blocks[u].token_ids) for u in range(src_idx + 1, m_blocks))

    q_str = f"<|im_start|>user\n{spec.query_prompt}<|im_end|>\n<|im_start|>assistant\n"
    query_ids = tokenizer.encode(q_str, add_special_tokens=False)

    # Propagate taint once to record exact block taint vector (monotonic wrt tau_kv)
    taint_scores = directory.mutate_resource_and_propagate(spec.granule_id, spec.src_new_body, I_mat, default_tau)

    # ------------------------------------------------------------------
    # Oracle 5: Concord (Full downstream prefix flush & batched replay from B_s')
    # ------------------------------------------------------------------
    sync_device(device)
    t0 = time.perf_counter()
    c_concord = clone_cache_prefix(old_cache, num_layers, blocks[src_idx].start)
    concord_recomp_down = 0
    passive_buf: list[int] = list(new_b2_ids)
    concord_cot_notes: dict[int, str] = {}
    for u in range(src_idx + 1, m_blocks):
        if blocks[u].role_type == "cot_note":
            if passive_buf:
                with torch.no_grad():
                    model.model(
                        input_ids=torch.tensor([passive_buf], device=device, dtype=torch.long),
                        past_key_values=c_concord,
                        use_cache=True,
                    )
                passive_buf = []
            note_txt, new_cot_ids, _, _ = generate_cot_turn_into_cache(
                model, tokenizer, blocks[u].user_prompt_ids or [], c_concord, device=device, max_new_tokens=64
            )
            concord_cot_notes[u] = note_txt
            concord_recomp_down += len(new_cot_ids)
        else:
            passive_buf.extend(blocks[u].token_ids)
            concord_recomp_down += len(blocks[u].token_ids)
    if passive_buf:
        with torch.no_grad():
            model.model(
                input_ids=torch.tensor([passive_buf], device=device, dtype=torch.long),
                past_key_values=c_concord,
                use_cache=True,
            )
    sync_device(device)
    concord_ms = (time.perf_counter() - t0) * 1000.0
    concord_q = query_reconciled_cache(model, tokenizer, c_concord, query_ids, device)
    concord_reconcile_tokens = len(new_b2_ids) + concord_recomp_down

    def summarize_eval(
        q_res: dict[str, Any],
        recomp_down_toks: int,
        reconcile_toks: int,
        lat_ms: float,
        extra: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        h_frob = float(torch.linalg.norm(q_res["h_query_block"] - concord_q["h_query_block"]).item())
        h_last_l2 = float(torch.linalg.norm(q_res["h_last"] - concord_q["h_last"]).item())
        h_oracle_norm = float(torch.linalg.norm(concord_q["h_last"]).item()) + 1e-8
        log_p_ora = F.log_softmax(concord_q["logits_last"].to(torch.float64), dim=-1)
        log_p_hat = F.log_softmax(q_res["logits_last"].to(torch.float64), dim=-1)
        kl_div = float(F.kl_div(log_p_hat, log_p_ora, log_target=True, reduction="sum").clamp(min=0.0).item())
        parsed = q_res["parsed_int"]
        res = {
            "answer_text": q_res["answer_text"],
            "parsed_int": parsed,
            "correct_new": bool(parsed == spec.new_answer),
            "retained_stale_old": bool(parsed == spec.old_answer),
            "downstream_tokens_recomputed": recomp_down_toks,
            "downstream_tokens_total": downstream_total_tokens,
            "pct_downstream_recomputed": 100.0 * recomp_down_toks / max(1, downstream_total_tokens),
            "reconcile_prefill_tokens": reconcile_toks,
            "token_speedup_vs_concord": concord_reconcile_tokens / max(1, reconcile_toks),
            "reconcile_latency_ms": lat_ms,
            "wallclock_speedup_vs_concord": concord_ms / max(0.01, lat_ms),
            "hidden_frob_error": h_frob,
            "last_token_l2_error": h_last_l2,
            "last_token_rel_l2": h_last_l2 / h_oracle_norm,
            "logit_kl_divergence": kl_div,
        }
        if extra:
            res.update(extra)
        return res

    # ------------------------------------------------------------------
    # Baseline 1: Stale (0 invalidation, stale KV + stale ToolCache hit)
    # ------------------------------------------------------------------
    stale_q = query_reconciled_cache(model, tokenizer, old_cache, query_ids, device)
    stale_summary = summarize_eval(stale_q, 0, 0, 0.01, {"stale_tool_cache_hit": True})

    # ------------------------------------------------------------------
    # Baseline 2: Leyline (Splice B_s -> B_s' + RoPE shift R_Delta, 0% suffix recompute)
    # ------------------------------------------------------------------
    sync_device(device)
    t0 = time.perf_counter()
    c_leyline = clone_cache_prefix(old_cache, num_layers, blocks[src_idx].start)
    with torch.no_grad():
        model.model(
            input_ids=torch.tensor([new_b2_ids], device=device, dtype=torch.long),
            past_key_values=c_leyline,
            use_cache=True,
        )
    append_shifted_cache_span(
        c_leyline, old_cache, num_layers, blocks[src_idx].end, old_total_len, inv_freq, delta_b2, scaling
    )
    sync_device(device)
    leyline_ms = (time.perf_counter() - t0) * 1000.0
    leyline_q = query_reconciled_cache(model, tokenizer, c_leyline, query_ids, device)
    leyline_summary = summarize_eval(leyline_q, 0, len(new_b2_ids), leyline_ms)
    del c_leyline

    # ------------------------------------------------------------------
    # Baseline 3: PatchKV (Splice B_s -> B_s' + local neighbor B_{s+1} recompute + RoPE shift)
    # ------------------------------------------------------------------
    sync_device(device)
    t0 = time.perf_counter()
    c_patchkv = clone_cache_prefix(old_cache, num_layers, blocks[src_idx].start)
    neighbor_ids = blocks[src_idx + 1].token_ids
    with torch.no_grad():
        model.model(
            input_ids=torch.tensor([new_b2_ids + neighbor_ids], device=device, dtype=torch.long),
            past_key_values=c_patchkv,
            use_cache=True,
        )
    append_shifted_cache_span(
        c_patchkv, old_cache, num_layers, blocks[src_idx + 1].end, old_total_len, inv_freq, delta_b2, scaling
    )
    sync_device(device)
    patchkv_ms = (time.perf_counter() - t0) * 1000.0
    patchkv_q = query_reconciled_cache(model, tokenizer, c_patchkv, query_ids, device)
    patchkv_summary = summarize_eval(
        patchkv_q, len(neighbor_ids), len(new_b2_ids) + len(neighbor_ids), patchkv_ms
    )
    del c_patchkv

    # ------------------------------------------------------------------
    # Method 4: MESI-KV across tau_kv Pareto grid (with contiguous clean-span slicing)
    # ------------------------------------------------------------------
    memo_by_blockset: dict[tuple[int, ...], dict[str, Any]] = {}

    def run_mesikv_for_tau(tau_val: float) -> dict[str, Any]:
        directory.mutate_resource_and_propagate(spec.granule_id, spec.src_new_body, I_mat, tau_val)
        recomputed_indices = [u for u in range(src_idx + 1, m_blocks) if blocks[u].state == CoherenceState.TAINTED_STALE]
        key_tuple = tuple(recomputed_indices)
        if key_tuple in memo_by_blockset:
            cached_res = dict(memo_by_blockset[key_tuple])
            cached_res["tau_kv"] = tau_val
            return cached_res

        sync_device(device)
        t_start = time.perf_counter()
        c_mesi = clone_cache_prefix(old_cache, num_layers, blocks[src_idx].start)

        cum_delta = delta_b2
        recomp_down_tokens = 0
        redecoded_notes: dict[int, str] = {}

        # Batch contiguous tainted passive blocks immediately adjacent to B_s' if any
        u = src_idx + 1
        init_passive = list(new_b2_ids)
        while u < m_blocks and blocks[u].state == CoherenceState.TAINTED_STALE and blocks[u].role_type != "cot_note":
            init_passive.extend(blocks[u].token_ids)
            recomp_down_tokens += len(blocks[u].token_ids)
            u += 1
        with torch.no_grad():
            model.model(
                input_ids=torch.tensor([init_passive], device=device, dtype=torch.long),
                past_key_values=c_mesi,
                use_cache=True,
            )

        while u < m_blocks:
            if blocks[u].state == CoherenceState.SHARED:
                # Coalesce contiguous clean (SHARED) blocks into a single vectorized RoPE-shift slice
                clean_start = blocks[u].start
                clean_end = blocks[u].end
                u += 1
                while u < m_blocks and blocks[u].state == CoherenceState.SHARED:
                    clean_end = blocks[u].end
                    u += 1
                append_shifted_cache_span(
                    c_mesi, old_cache, num_layers, clean_start, clean_end, inv_freq, cum_delta, scaling
                )
            else:
                if blocks[u].role_type == "cot_note":
                    note_txt, new_cot_ids, _, _ = generate_cot_turn_into_cache(
                        model, tokenizer, blocks[u].user_prompt_ids or [], c_mesi, device=device, max_new_tokens=64
                    )
                    redecoded_notes[u] = note_txt
                    recomp_down_tokens += len(new_cot_ids)
                    cum_delta += len(new_cot_ids) - len(blocks[u].token_ids)
                    u += 1
                else:
                    # Coalesce contiguous tainted passive blocks
                    tainted_passive_ids = list(blocks[u].token_ids)
                    recomp_down_tokens += len(blocks[u].token_ids)
                    u += 1
                    while (
                        u < m_blocks
                        and blocks[u].state == CoherenceState.TAINTED_STALE
                        and blocks[u].role_type != "cot_note"
                    ):
                        tainted_passive_ids.extend(blocks[u].token_ids)
                        recomp_down_tokens += len(blocks[u].token_ids)
                        u += 1
                    with torch.no_grad():
                        model.model(
                            input_ids=torch.tensor([tainted_passive_ids], device=device, dtype=torch.long),
                            past_key_values=c_mesi,
                            use_cache=True,
                        )

        sync_device(device)
        mesi_ms = (time.perf_counter() - t_start) * 1000.0
        mesi_q = query_reconciled_cache(model, tokenizer, c_mesi, query_ids, device)
        del c_mesi
        res_tau = summarize_eval(
            mesi_q,
            recomp_down_tokens,
            len(new_b2_ids) + recomp_down_tokens,
            mesi_ms,
            {
                "tau_kv": tau_val,
                "recomputed_block_indices": recomputed_indices,
                "redecoded_cot_notes": redecoded_notes,
            },
        )
        memo_by_blockset[key_tuple] = res_tau
        return res_tau

    pareto_by_tau: dict[str, dict[str, Any]] = {}
    for tau in tau_grid:
        pareto_by_tau[f"{tau:.2f}"] = run_mesikv_for_tau(tau)

    default_key = f"{default_tau:.2f}"
    mesikv_default = pareto_by_tau[default_key]
    concord_summary = summarize_eval(
        concord_q,
        concord_recomp_down,
        concord_reconcile_tokens,
        concord_ms,
        {"redecoded_cot_notes": concord_cot_notes},
    )

    block_telemetry = [
        {
            "block_idx": b.block_idx,
            "name": b.name,
            "role_type": b.role_type,
            "num_tokens": len(b.token_ids),
            "direct_influence_from_src": float(I_mat[b.block_idx, src_idx].item()),
            "transitive_taint": taint_scores[b.block_idx],
            "initial_generated_note": b.generated_text,
        }
        for b in blocks
    ]

    del old_cache, c_concord
    return {
        "traj_id": spec.traj_id,
        "regime": spec.regime,
        "domain": spec.domain,
        "delta_kind": spec.delta_kind,
        "delta_tokens_b2": delta_b2,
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
            "Concord": concord_summary,
        },
        "pareto_sweep": pareto_by_tau,
    }


# ---------------------------------------------------------------------------
# 5. Aggregation, Reporting & Main Orchestrator
# ---------------------------------------------------------------------------


def aggregate_model_results(
    model_id: str,
    verification: dict[str, Any],
    traj_results: list[dict[str, Any]],
    tau_grid: list[float],
    default_tau: float,
    elapsed_sec: float,
) -> dict[str, Any]:
    method_names = ["Stale", "Leyline", "PatchKV", "MESI-KV", "Concord"]
    n_total = len(traj_results)

    def agg_subset(items: list[dict[str, Any]], m_key: str, from_pareto: str | None = None) -> dict[str, Any]:
        n = max(1, len(items))
        recs = [it["pareto_sweep"][from_pareto] if from_pareto else it["methods"][m_key] for it in items]
        acc = 100.0 * sum(1 for r in recs if r["correct_new"]) / n
        stale_rate = 100.0 * sum(1 for r in recs if r["retained_stale_old"]) / n
        pct_down = sum(r["pct_downstream_recomputed"] for r in recs) / n
        mean_reconcile_toks = sum(r["reconcile_prefill_tokens"] for r in recs) / n
        mean_concord_toks = sum(it["methods"]["Concord"]["reconcile_prefill_tokens"] for it in items) / n
        mean_lat_ms = sum(r["reconcile_latency_ms"] for r in recs) / n
        mean_concord_ms = sum(it["methods"]["Concord"]["reconcile_latency_ms"] for it in items) / n
        return {
            "num_trajectories": len(items),
            "post_mutation_accuracy_pct": round(acc, 2),
            "stale_retention_rate_pct": round(stale_rate, 2),
            "pct_downstream_kv_tokens_recomputed": round(pct_down, 2),
            "pct_downstream_kv_tokens_saved": round(100.0 - pct_down, 2),
            "mean_reconcile_prefill_tokens": round(mean_reconcile_toks, 1),
            "effective_prefill_token_speedup_vs_concord": round(mean_concord_toks / max(1.0, mean_reconcile_toks), 2),
            "mean_reconcile_latency_ms": round(mean_lat_ms, 2),
            "wallclock_speedup_vs_concord": round(mean_concord_ms / max(0.01, mean_lat_ms), 2),
            "mean_hidden_frob_error": round(sum(r["hidden_frob_error"] for r in recs) / n, 4),
            "mean_last_token_l2_error": round(sum(r["last_token_l2_error"] for r in recs) / n, 4),
            "mean_last_token_rel_l2": round(sum(r["last_token_rel_l2"] for r in recs) / n, 5),
            "mean_logit_kl_divergence": round(sum(r["logit_kl_divergence"] for r in recs) / n, 5),
        }

    latent_items = [t for t in traj_results if t["regime"] == "latent_bridge"]
    cot_items = [t for t in traj_results if t["regime"] == "explicit_cot"]
    same_len_items = [t for t in traj_results if t["delta_kind"] == "same_len"]
    var_len_items = [t for t in traj_results if t["delta_kind"] == "var_len"]

    overall_methods = {m: agg_subset(traj_results, m) for m in method_names}
    by_regime = {
        "latent_bridge": {m: agg_subset(latent_items, m) for m in method_names},
        "explicit_cot": {m: agg_subset(cot_items, m) for m in method_names},
    }
    by_delta_kind = {
        "same_len_delta_eq_0": {m: agg_subset(same_len_items, m) for m in method_names},
        "var_len_delta_neq_0": {m: agg_subset(var_len_items, m) for m in method_names},
    }

    pareto_curve = []
    for tau in tau_grid:
        t_key = f"{tau:.2f}"
        entry = {"tau_kv": tau, **agg_subset(traj_results, "MESI-KV", from_pareto=t_key)}
        pareto_curve.append(entry)

    return {
        "model_id": model_id,
        "default_tau_kv": default_tau,
        "num_trajectories": n_total,
        "mean_pre_query_tokens": round(sum(t["total_pre_query_tokens"] for t in traj_results) / max(1, n_total), 1),
        "elapsed_wall_sec": round(elapsed_sec, 2),
        "step1_rope_and_cache_verification": verification,
        "overall_summary": overall_methods,
        "regime_breakdown": by_regime,
        "mutation_length_breakdown": by_delta_kind,
        "tau_kv_pareto_sweep": pareto_curve,
        "trajectories": traj_results,
    }


def run_for_model(
    model_id: str,
    suite: list[TrajectorySpec],
    tau_grid: list[float],
    default_tau: float,
    device: str,
    verify_only: bool = False,
) -> dict[str, Any]:
    print(f"\n{'=' * 78}\nLoading {model_id} on {device} (FP16, local_files_only=True)\n{'=' * 78}", flush=True)
    t_model_start = time.perf_counter()

    tokenizer = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        dtype=torch.float16,
        local_files_only=True,
    ).to(device)
    model.eval()

    verification = verify_rope_and_cache(model, tokenizer, device)
    print(
        f"[Step 1 Sanity] max_rope_abs_err={verification['max_rope_abs_err']:.6f} (<5e-3), "
        f"logit_cos_sim={verification['block_vs_monolithic_prefill']['logit_cosine_similarity']:.6f}, "
        f"top1_match={verification['block_vs_monolithic_prefill']['top1_token_match']}",
        flush=True,
    )

    if verify_only:
        del model, tokenizer
        gc.collect()
        if device == "mps":
            torch.mps.empty_cache()
        return {"model_id": model_id, "verification": verification}

    traj_results: list[dict[str, Any]] = []
    for idx, spec in enumerate(suite, start=1):
        res = reconcile_and_evaluate_trajectory(model, tokenizer, spec, tau_grid, default_tau, device)
        traj_results.append(res)
        m = res["methods"]
        print(
            f"  [{idx:02d}/{len(suite):02d}] {spec.traj_id:24s} ({spec.regime[:6]}, d={res['delta_tokens_b2']:+d}, "
            f"toks={res['total_pre_query_tokens']:4d}, exp={spec.old_answer}->{spec.new_answer}) | "
            f"Stale={str(m['Stale']['parsed_int']):>5s} "
            f"Ley={str(m['Leyline']['parsed_int']):>5s} "
            f"PKV={str(m['PatchKV']['parsed_int']):>5s} "
            f"MESI={str(m['MESI-KV']['parsed_int']):>5s} ({m['MESI-KV']['pct_downstream_recomputed']:4.1f}% down) "
            f"Conc={str(m['Concord']['parsed_int']):>5s}",
            flush=True,
        )

    elapsed = time.perf_counter() - t_model_start
    summary = aggregate_model_results(model_id, verification, traj_results, tau_grid, default_tau, elapsed)

    print(f"\n--- {model_id} Overall Summary (tau_kv={default_tau}) ---")
    for m_name, stats in summary["overall_summary"].items():
        print(
            f"  {m_name:8s} | Acc={stats['post_mutation_accuracy_pct']:6.2f}% | "
            f"StaleRet={stats['stale_retention_rate_pct']:6.2f}% | "
            f"DownRecomp={stats['pct_downstream_kv_tokens_recomputed']:6.2f}% | "
            f"TokSpeedup={stats['effective_prefill_token_speedup_vs_concord']:5.2f}x | "
            f"Lat={stats['mean_reconcile_latency_ms']:6.1f}ms ({stats['wallclock_speedup_vs_concord']:5.2f}x) | "
            f"||dH||_F={stats['mean_hidden_frob_error']:7.3f} | KL={stats['mean_logit_kl_divergence']:7.4f}",
            flush=True,
        )

    # Explicitly release unified memory before loading next model
    del model, tokenizer
    gc.collect()
    if device == "mps" and torch.backends.mps.is_available():
        torch.mps.empty_cache()

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="MESI-KV Phase 0/1 Go/No-Go Pilot")
    parser.add_argument(
        "--models",
        nargs="+",
        default=["Qwen/Qwen2.5-3B-Instruct", "Qwen/Qwen2.5-7B-Instruct"],
        help="HuggingFace model IDs to evaluate sequentially",
    )
    parser.add_argument(
        "--tau-grid",
        nargs="+",
        type=float,
        default=[0.01, 0.03, 0.05, 0.08, 0.10, 0.15, 0.20, 0.30, 0.50],
        help="Taint threshold grid for Pareto sweep",
    )
    parser.add_argument("--default-tau", type=float, default=0.15, help="Default tau_kv for head-to-head table")
    parser.add_argument("--device", type=str, default="mps", help="Compute device (mps, cuda, cpu)")
    parser.add_argument("--max-trajs", type=int, default=0, help="Optional cap on trajectories for smoke tests")
    parser.add_argument("--verify-only", action="store_true", help="Run only Step 1 RoPE & cache sanity check")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "results",
        help="Directory for JSON result artifacts",
    )
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    suite = build_trajectory_suite()
    if args.max_trajs > 0:
        suite = suite[: args.max_trajs]

    all_model_summaries: dict[str, Any] = {}
    for model_id in args.models:
        res = run_for_model(
            model_id=model_id,
            suite=suite,
            tau_grid=args.tau_grid,
            default_tau=args.default_tau,
            device=args.device,
            verify_only=args.verify_only,
        )
        all_model_summaries[model_id] = res
        if not args.verify_only:
            if "3B" in model_id:
                out_path = args.output_dir / "mesikv_qwen3b_pilot.json"
            elif "7B" in model_id:
                out_path = args.output_dir / "mesikv_qwen7b_pilot.json"
            else:
                slug = model_id.split("/")[-1].lower().replace("-", "_")
                out_path = args.output_dir / f"mesikv_{slug}_pilot.json"
            out_path.write_text(json.dumps(res, indent=2))
            print(f"Saved {out_path}", flush=True)

    if not args.verify_only and len(all_model_summaries) > 0:
        for existing_file in sorted(args.output_dir.glob("mesikv_qwen*_pilot.json")):
            try:
                loaded = json.loads(existing_file.read_text())
                m_name = loaded.get("model_id")
                if m_name and m_name not in all_model_summaries:
                    all_model_summaries[m_name] = loaded
            except Exception:
                pass
        combined = {
            "project": "MESI-KV",
            "phase": "Phase 0/1 Go/No-Go Pilot",
            "device": args.device,
            "dtype": "float16",
            "default_tau_kv": args.default_tau,
            "tau_grid": args.tau_grid,
            "num_trajectories_per_model": len(suite),
            "models": {
                m_id: {
                    "mean_pre_query_tokens": m_res["mean_pre_query_tokens"],
                    "elapsed_wall_sec": m_res["elapsed_wall_sec"],
                    "step1_rope_and_cache_verification": m_res["step1_rope_and_cache_verification"],
                    "overall_summary": m_res["overall_summary"],
                    "regime_breakdown": m_res["regime_breakdown"],
                    "mutation_length_breakdown": m_res["mutation_length_breakdown"],
                    "tau_kv_pareto_sweep": m_res["tau_kv_pareto_sweep"],
                }
                for m_id, m_res in all_model_summaries.items()
            },
        }
        summary_path = args.output_dir / "pilot_summary.json"
        summary_path.write_text(json.dumps(combined, indent=2))
        print(f"\nSaved combined summary to {summary_path}", flush=True)


if __name__ == "__main__":
    main()
