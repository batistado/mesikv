"""Surgical KV-Cache Reconciliation Engine with Closed-Form Relative RoPE Shifts.

Provides `MESIKVReconciler` and low-level `DynamicCache` splice primitives supporting:
  - `Stale`   : Zero invalidation (retains stale KV cache and stale semantic tool cache)
  - `Leyline` : In-place source splice (B_s -> B_s') + closed-form RoPE shift R_Delta (0% suffix recompute)
  - `PatchKV` : In-place source splice + local neighbor window [s, s+1] recompute + RoPE shift
  - `MESI-KV` : Directory invalidation + transitive taint DAG ({B_u : Taint > tau_kv}) + RoPE shift
                (configurable `calibration="order_stat" | "raw_max"` and `max_hops=None | 1`)
  - `Concord` : Full downstream prefix flush & replay from B_s' onward (Oracle)
"""

from __future__ import annotations

from dataclasses import dataclass
import re
import time
from typing import Any

import torch
import torch.nn.functional as F
from transformers import DynamicCache

from mesikv.directory import CoherenceState, KVBlockDescriptor, MESIKVDirectory
from mesikv.taint import CalibrationMode, OnlineAttentionTaintTracker


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """Half-split orthogonal rotation convention used by Qwen2/Llama RotaryEmbedding."""
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rope_delta(
    keys: torch.Tensor,
    inv_freq: torch.Tensor,
    delta_pos: int,
    attention_scaling: float = 1.0,
) -> torch.Tensor:
    """Apply closed-form relative RoPE shift R_{delta_pos} to cached post-RoPE keys in FP32.

    Exploits SO(2)^{d/2} group homomorphism R_{p + delta} = R_{delta} R_p so cached
    post-RoPE keys k(p) are rotated directly to k(p + delta_pos) without pre-RoPE states.
    """
    if delta_pos == 0 or keys.shape[-2] == 0:
        return keys.clone()
    freqs = float(delta_pos) * inv_freq.to(device=keys.device, dtype=torch.float32)
    emb = torch.cat((freqs, freqs), dim=-1)
    cos = (emb.cos() * attention_scaling).view(1, 1, 1, -1)
    sin = (emb.sin() * attention_scaling).view(1, 1, 1, -1)
    k_fp32 = keys.to(torch.float32)
    k_shifted = (k_fp32 * cos) + (rotate_half(k_fp32) * sin)
    return k_shifted.to(dtype=keys.dtype)


def extract_token_ids(encoded: Any) -> list[int]:
    """Normalize Tensor / list / BatchEncoding outputs from HuggingFace tokenizers."""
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
    """Return a new `DynamicCache` holding a deep copy of `[0, end_pos)` across all layers."""
    out = DynamicCache()
    for l_idx in range(num_layers):
        k = cache.layers[l_idx].keys[:, :, :end_pos, :].clone()
        v = cache.layers[l_idx].values[:, :, :end_pos, :].clone()
        out.update(k, v, l_idx)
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
    """Append cached span `[start_pos, end_pos)` from `src_cache` into `dst_cache` with RoPE shift."""
    if end_pos <= start_pos:
        return
    for l_idx in range(num_layers):
        k_span = src_cache.layers[l_idx].keys[:, :, start_pos:end_pos, :]
        v_span = src_cache.layers[l_idx].values[:, :, start_pos:end_pos, :].clone()
        k_shifted = apply_rope_delta(k_span, inv_freq, delta_pos, attention_scaling)
        dst_cache.update(k_shifted, v_span, l_idx)


def sync_device(device: str) -> None:
    if device == "mps" and torch.backends.mps.is_available():
        torch.mps.synchronize()
    elif device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()


def verify_rope_and_cache(model: Any, tokenizer: Any, device: str) -> dict[str, Any]:
    """Run closed-form RoPE homomorphism and block-by-block DynamicCache equivalence sanity checks."""
    rotary_emb = model.model.rotary_emb
    inv_freq = rotary_emb.inv_freq
    scaling = float(getattr(rotary_emb, "attention_scaling", 1.0))
    head_dim = getattr(model.config, "head_dim", model.config.hidden_size // model.config.num_attention_heads)
    kv_heads = int(model.config.num_key_value_heads)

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


def build_passive_turn_ids(
    tokenizer: Any,
    file_path: str,
    file_body: str,
    granule_subtext: str | None = None,
    ack_text: str = "OK.",
) -> tuple[list[int], tuple[int, int], tuple[int, int]]:
    """Tokenize a passive workspace observation turn and locate `(src_rel_span, qry_rel_span)`."""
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
    src_rel_start = body_start + len(ids_before)
    src_rel_end = src_rel_start + len(ids_target)

    full_ids = ids_u_pre + ids_hdr + ids_body + ids_u_suf + ids_ack + ids_a_suf
    qry_rel_end = len(full_ids) - len(ids_a_suf)
    return full_ids, (src_rel_start, src_rel_end), (body_start, qry_rel_end)


def generate_cot_turn_into_cache(
    model: Any,
    tokenizer: Any,
    user_prompt_ids: list[int],
    cache: DynamicCache,
    device: str,
    max_new_tokens: int = 64,
    tracker: OnlineAttentionTaintTracker | None = None,
    block_idx: int | None = None,
) -> tuple[str, list[int], tuple[int, int], tuple[int, int]]:
    """Prefill `user_prompt_ids`, greedy-decode assistant CoT note into `cache`, and close turn."""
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


def parse_integer_answer(text: str) -> int | None:
    matches = re.findall(r"-?\d+", text.replace(",", ""))
    if not matches:
        return None
    return int(matches[-1])


def query_reconciled_cache(
    model: Any,
    tokenizer: Any,
    cache: DynamicCache,
    query_ids: list[int],
    device: str,
    max_new_tokens: int = 32,
) -> dict[str, Any]:
    """Evaluate a query turn against a cloned prefix of `cache` and return answer, hidden states & logits."""
    c_run = clone_cache_prefix(cache, model.config.num_hidden_layers, cache.get_seq_length())
    inp = torch.tensor([query_ids], device=device, dtype=torch.long)
    stop_ids = {tokenizer.eos_token_id, tokenizer.convert_tokens_to_ids("<|im_end|>")}

    with torch.no_grad():
        out = model.model(input_ids=inp, past_key_values=c_run, use_cache=True)
        h_query_block = out.last_hidden_state[0].detach().to(torch.float32).cpu()
        h_last = h_query_block[-1]
        logits_last = model.lm_head(out.last_hidden_state[:, -1:, :])[0, 0].detach().to(torch.float32).cpu()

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
    del c_run
    return {
        "answer_text": ans_text,
        "parsed_int": parse_integer_answer(ans_text),
        "h_query_block": h_query_block,
        "h_last": h_last,
        "logits_last": logits_last,
    }


@dataclass
class ReconcileOutcome:
    cache: DynamicCache
    recomputed_block_indices: list[int]
    recomputed_downstream_tokens: int
    total_reconcile_prefill_tokens: int
    latency_ms: float
    redecoded_cot_notes: dict[int, str]


class MESIKVReconciler:
    """Reusable reconciliation engine across Stale, Leyline, PatchKV, MESI-KV, and Concord."""

    def __init__(self, model: Any, tokenizer: Any, device: str = "mps") -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        self.num_layers = int(model.config.num_hidden_layers)
        self.inv_freq = model.model.rotary_emb.inv_freq
        self.scaling = float(getattr(model.model.rotary_emb, "attention_scaling", 1.0))

    def reconcile_stale(self, old_cache: DynamicCache) -> ReconcileOutcome:
        cloned = clone_cache_prefix(old_cache, self.num_layers, old_cache.get_seq_length())
        return ReconcileOutcome(
            cache=cloned,
            recomputed_block_indices=[],
            recomputed_downstream_tokens=0,
            total_reconcile_prefill_tokens=0,
            latency_ms=0.01,
            redecoded_cot_notes={},
        )

    def reconcile_leyline(
        self,
        old_cache: DynamicCache,
        blocks: list[KVBlockDescriptor],
        src_idx: int,
        new_src_ids: list[int],
    ) -> ReconcileOutcome:
        """Splice `B_s -> B_s'` and apply relative RoPE rotation to `[B_{s+1}, ...)` with 0% suffix recompute."""
        old_total_len = old_cache.get_seq_length()
        delta = len(new_src_ids) - len(blocks[src_idx].token_ids)
        sync_device(self.device)
        t0 = time.perf_counter()
        c_out = clone_cache_prefix(old_cache, self.num_layers, blocks[src_idx].start)
        with torch.no_grad():
            self.model.model(
                input_ids=torch.tensor([new_src_ids], device=self.device, dtype=torch.long),
                past_key_values=c_out,
                use_cache=True,
            )
        append_shifted_cache_span(
            c_out, old_cache, self.num_layers, blocks[src_idx].end, old_total_len, self.inv_freq, delta, self.scaling
        )
        sync_device(self.device)
        lat_ms = (time.perf_counter() - t0) * 1000.0
        return ReconcileOutcome(
            cache=c_out,
            recomputed_block_indices=[],
            recomputed_downstream_tokens=0,
            total_reconcile_prefill_tokens=len(new_src_ids),
            latency_ms=lat_ms,
            redecoded_cot_notes={},
        )

    def reconcile_patchkv(
        self,
        old_cache: DynamicCache,
        blocks: list[KVBlockDescriptor],
        src_idx: int,
        new_src_ids: list[int],
        window_blocks: int = 1,
    ) -> ReconcileOutcome:
        """Splice `B_s'` + recompute local neighbor window `[s+1 .. s+window_blocks]`, RoPE-shifting the rest."""
        old_total_len = old_cache.get_seq_length()
        m_blocks = len(blocks)
        end_blk = min(m_blocks - 1, src_idx + window_blocks)
        delta_src = len(new_src_ids) - len(blocks[src_idx].token_ids)

        sync_device(self.device)
        t0 = time.perf_counter()
        c_out = clone_cache_prefix(old_cache, self.num_layers, blocks[src_idx].start)

        cum_delta = delta_src
        recomp_down = 0
        redecoded: dict[int, str] = {}
        buf: list[int] = list(new_src_ids)
        for u in range(src_idx + 1, end_blk + 1):
            if blocks[u].role_type == "cot_note":
                if buf:
                    with torch.no_grad():
                        self.model.model(
                            input_ids=torch.tensor([buf], device=self.device, dtype=torch.long),
                            past_key_values=c_out,
                            use_cache=True,
                        )
                    buf = []
                txt, new_ids, _, _ = generate_cot_turn_into_cache(
                    self.model, self.tokenizer, blocks[u].user_prompt_ids or [], c_out, self.device, max_new_tokens=64
                )
                redecoded[u] = txt
                recomp_down += len(new_ids)
                cum_delta += len(new_ids) - len(blocks[u].token_ids)
            else:
                buf.extend(blocks[u].token_ids)
                recomp_down += len(blocks[u].token_ids)
        if buf:
            with torch.no_grad():
                self.model.model(
                    input_ids=torch.tensor([buf], device=self.device, dtype=torch.long),
                    past_key_values=c_out,
                    use_cache=True,
                )

        append_shifted_cache_span(
            c_out, old_cache, self.num_layers, blocks[end_blk].end, old_total_len, self.inv_freq, cum_delta, self.scaling
        )
        sync_device(self.device)
        lat_ms = (time.perf_counter() - t0) * 1000.0
        return ReconcileOutcome(
            cache=c_out,
            recomputed_block_indices=list(range(src_idx + 1, end_blk + 1)),
            recomputed_downstream_tokens=recomp_down,
            total_reconcile_prefill_tokens=len(new_src_ids) + recomp_down,
            latency_ms=lat_ms,
            redecoded_cot_notes=redecoded,
        )

    def reconcile_concord(
        self,
        old_cache: DynamicCache,
        blocks: list[KVBlockDescriptor],
        src_idx: int,
        new_src_ids: list[int],
    ) -> ReconcileOutcome:
        """Full downstream prefix flush & replay from `B_s'` onward (Concord / Oracle)."""
        m_blocks = len(blocks)
        sync_device(self.device)
        t0 = time.perf_counter()
        c_out = clone_cache_prefix(old_cache, self.num_layers, blocks[src_idx].start)
        recomp_down = 0
        passive_buf: list[int] = list(new_src_ids)
        redecoded: dict[int, str] = {}

        for u in range(src_idx + 1, m_blocks):
            if blocks[u].role_type == "cot_note":
                if passive_buf:
                    with torch.no_grad():
                        self.model.model(
                            input_ids=torch.tensor([passive_buf], device=self.device, dtype=torch.long),
                            past_key_values=c_out,
                            use_cache=True,
                        )
                    passive_buf = []
                txt, new_ids, _, _ = generate_cot_turn_into_cache(
                    self.model, self.tokenizer, blocks[u].user_prompt_ids or [], c_out, self.device, max_new_tokens=64
                )
                redecoded[u] = txt
                recomp_down += len(new_ids)
            else:
                passive_buf.extend(blocks[u].token_ids)
                recomp_down += len(blocks[u].token_ids)

        if passive_buf:
            with torch.no_grad():
                self.model.model(
                    input_ids=torch.tensor([passive_buf], device=self.device, dtype=torch.long),
                    past_key_values=c_out,
                    use_cache=True,
                )
        sync_device(self.device)
        lat_ms = (time.perf_counter() - t0) * 1000.0
        return ReconcileOutcome(
            cache=c_out,
            recomputed_block_indices=list(range(src_idx + 1, m_blocks)),
            recomputed_downstream_tokens=recomp_down,
            total_reconcile_prefill_tokens=len(new_src_ids) + recomp_down,
            latency_ms=lat_ms,
            redecoded_cot_notes=redecoded,
        )

    def reconcile_mesikv(
        self,
        old_cache: DynamicCache,
        directory: MESIKVDirectory,
        src_idx: int,
        granule_id: str,
        new_src_body: str,
        new_src_ids: list[int],
        influence_matrix: torch.Tensor,
        tau_kv: float = 0.12,
        max_hops: int | None = None,
    ) -> ReconcileOutcome:
        """Surgical taint-bounded reconciliation over `{B_u : Taint(B_u, g) > tau_kv}` with vectorized RoPE shifts."""
        blocks = directory.kv_blocks
        m_blocks = len(blocks)
        directory.mutate_resource_and_propagate(
            granule_id=granule_id,
            new_payload_text=new_src_body,
            influence_matrix=influence_matrix,
            tau_kv=tau_kv,
            max_hops=max_hops,
        )
        recomputed_indices = [u for u in range(src_idx + 1, m_blocks) if blocks[u].state == CoherenceState.TAINTED_STALE]

        sync_device(self.device)
        t0 = time.perf_counter()
        c_mesi = clone_cache_prefix(old_cache, self.num_layers, blocks[src_idx].start)

        cum_delta = len(new_src_ids) - len(blocks[src_idx].token_ids)
        recomp_down = 0
        redecoded: dict[int, str] = {}

        u = src_idx + 1
        init_passive = list(new_src_ids)
        while u < m_blocks and blocks[u].state == CoherenceState.TAINTED_STALE and blocks[u].role_type != "cot_note":
            init_passive.extend(blocks[u].token_ids)
            recomp_down += len(blocks[u].token_ids)
            u += 1
        with torch.no_grad():
            self.model.model(
                input_ids=torch.tensor([init_passive], device=self.device, dtype=torch.long),
                past_key_values=c_mesi,
                use_cache=True,
            )

        while u < m_blocks:
            if blocks[u].state == CoherenceState.SHARED:
                clean_start = blocks[u].start
                clean_end = blocks[u].end
                blocks[u].rope_delta_pending = cum_delta
                u += 1
                while u < m_blocks and blocks[u].state == CoherenceState.SHARED:
                    clean_end = blocks[u].end
                    blocks[u].rope_delta_pending = cum_delta
                    u += 1
                append_shifted_cache_span(
                    c_mesi, old_cache, self.num_layers, clean_start, clean_end, self.inv_freq, cum_delta, self.scaling
                )
            else:
                if blocks[u].role_type == "cot_note":
                    txt, new_ids, _, _ = generate_cot_turn_into_cache(
                        self.model, self.tokenizer, blocks[u].user_prompt_ids or [], c_mesi, self.device, max_new_tokens=64
                    )
                    redecoded[u] = txt
                    recomp_down += len(new_ids)
                    cum_delta += len(new_ids) - len(blocks[u].token_ids)
                    u += 1
                else:
                    tainted_passive_ids = list(blocks[u].token_ids)
                    recomp_down += len(blocks[u].token_ids)
                    u += 1
                    while (
                        u < m_blocks
                        and blocks[u].state == CoherenceState.TAINTED_STALE
                        and blocks[u].role_type != "cot_note"
                    ):
                        tainted_passive_ids.extend(blocks[u].token_ids)
                        recomp_down += len(blocks[u].token_ids)
                        u += 1
                    with torch.no_grad():
                        self.model.model(
                            input_ids=torch.tensor([tainted_passive_ids], device=self.device, dtype=torch.long),
                            past_key_values=c_mesi,
                            use_cache=True,
                        )

        sync_device(self.device)
        lat_ms = (time.perf_counter() - t0) * 1000.0
        return ReconcileOutcome(
            cache=c_mesi,
            recomputed_block_indices=recomputed_indices,
            recomputed_downstream_tokens=recomp_down,
            total_reconcile_prefill_tokens=len(new_src_ids) + recomp_down,
            latency_ms=lat_ms,
            redecoded_cot_notes=redecoded,
        )

    @staticmethod
    def compare_against_oracle(
        candidate_q: dict[str, Any],
        oracle_q: dict[str, Any],
        outcome: ReconcileOutcome,
        oracle_outcome: ReconcileOutcome,
        downstream_total_tokens: int,
        expected_old: int,
        expected_new: int,
        extra: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        h_frob = float(torch.linalg.norm(candidate_q["h_query_block"] - oracle_q["h_query_block"]).item())
        h_last_l2 = float(torch.linalg.norm(candidate_q["h_last"] - oracle_q["h_last"]).item())
        h_oracle_norm = float(torch.linalg.norm(oracle_q["h_last"]).item()) + 1e-8
        log_p_ora = F.log_softmax(oracle_q["logits_last"].to(torch.float64), dim=-1)
        log_p_hat = F.log_softmax(candidate_q["logits_last"].to(torch.float64), dim=-1)
        kl_div = float(F.kl_div(log_p_hat, log_p_ora, log_target=True, reduction="sum").clamp(min=0.0).item())
        parsed = candidate_q["parsed_int"]
        res: dict[str, Any] = {
            "answer_text": candidate_q["answer_text"],
            "parsed_int": parsed,
            "correct_new": bool(parsed == expected_new),
            "retained_stale_old": bool(parsed == expected_old),
            "downstream_tokens_recomputed": outcome.recomputed_downstream_tokens,
            "downstream_tokens_total": downstream_total_tokens,
            "pct_downstream_recomputed": 100.0 * outcome.recomputed_downstream_tokens / max(1, downstream_total_tokens),
            "reconcile_prefill_tokens": outcome.total_reconcile_prefill_tokens,
            "token_speedup_vs_concord": oracle_outcome.total_reconcile_prefill_tokens / max(1, outcome.total_reconcile_prefill_tokens),
            "reconcile_latency_ms": outcome.latency_ms,
            "wallclock_speedup_vs_concord": oracle_outcome.latency_ms / max(0.01, outcome.latency_ms),
            "hidden_frob_error": h_frob,
            "last_token_l2_error": h_last_l2,
            "last_token_rel_l2": h_last_l2 / h_oracle_norm,
            "logit_kl_divergence": kl_div,
            "recomputed_block_indices": outcome.recomputed_block_indices,
        }
        if outcome.redecoded_cot_notes:
            res["redecoded_cot_notes"] = outcome.redecoded_cot_notes
        if extra:
            res.update(extra)
        return res
