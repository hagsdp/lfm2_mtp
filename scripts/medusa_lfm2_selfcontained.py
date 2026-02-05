#!/usr/bin/env python3
"""
Self-contained Medusa-LFM2 prototype (step-by-step checks).

Goal:
- Build MedusaLfm2Model(Lfm2ForCausalLM)
- Integrate Medusa utilities progressively, with assertions & shape checks.
- Start correct (safe replay + slow verify), then optimize later.

Works with:
- base LFM2 model checkpoint folder
- medusa_head.safetensors (trained Medusa heads)

Example:
python medusa_lfm2_selfcontained.py \
  --model_dir /home/.../checkpoints/lfm2_medusa_heads/3369/checkpoint-3125 \
  --medusa_head_path /home/.../checkpoints/lfm2_medusa_heads/3369/medusa_head.safetensors \
  --check forward
"""

import copy

import os
import json
import time
import inspect
import runpy
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from safetensors.torch import load_file as safe_load_file

from transformers import AutoTokenizer
from transformers.models.lfm2.modeling_lfm2 import Lfm2ForCausalLM
from transformers.models.lfm2.modeling_lfm2 import Lfm2HybridConvCache



# -------------------------
# Constants
# -------------------------
TOPK = 10  # placeholder; must match training of heads if baked into choices


# -------------------------
# Utils (from your pasted code)
# -------------------------
def _is_tensor(x: Any) -> bool:
    return torch.is_tensor(x)


def _tensor_info(x: torch.Tensor) -> str:
    return f"shape={tuple(x.shape)} dtype={x.dtype} device={x.device}"


def _print_tensor(name: str, x: Any) -> None:
    if _is_tensor(x):
        print(f"  - {name}: {_tensor_info(x)}")
    else:
        print(f"  - {name}: {type(x).__name__}")


def _print_cache_summary(pkv: Any, tag: str, max_layers: int = 4) -> None:
    print(f"\n[CACHE] {tag}")
    print(f"  - type: {type(pkv)}")
    if not isinstance(pkv, Lfm2HybridConvCache):
        return

    # common metadata (if present)
    for name in [
        "max_batch_size",
        "max_cache_len",
        "_max_cache_len",
        "cache_position",
        "_cache_position",
        "seen_tokens",
        "_seen_tokens",
    ]:
        if hasattr(pkv, name):
            try:
                val = getattr(pkv, name)
                if _is_tensor(val):
                    print(f"  - {name}: {_tensor_info(val)}")
                else:
                    print(f"  - {name}: {val!r}")
            except Exception:
                pass

    key_cache = getattr(pkv, "key_cache", None)
    value_cache = getattr(pkv, "value_cache", None)
    conv_cache = getattr(pkv, "conv_cache", None)

    if isinstance(key_cache, (list, tuple)):
        non_empty_k = [i for i, k in enumerate(key_cache) if _is_tensor(k) and k.numel() > 0]
        print(f"  - key_cache layers: {len(key_cache)} (non-empty: {len(non_empty_k)})")
        for i in non_empty_k[:max_layers]:
            _print_tensor(f"key_cache[{i}]", key_cache[i])
    if isinstance(value_cache, (list, tuple)):
        non_empty_v = [i for i, v in enumerate(value_cache) if _is_tensor(v) and v.numel() > 0]
        print(f"  - value_cache layers: {len(value_cache)} (non-empty: {len(non_empty_v)})")
        for i in non_empty_v[:max_layers]:
            _print_tensor(f"value_cache[{i}]", value_cache[i])
    if isinstance(conv_cache, (list, tuple)):
        non_empty_c = [i for i, c in enumerate(conv_cache) if _is_tensor(c) and c.numel() > 0]
        print(f"  - conv_cache layers: {len(conv_cache)} (non-empty: {len(non_empty_c)})")
        for i in non_empty_c[:max_layers]:
            _print_tensor(f"conv_cache[{i}]", conv_cache[i])


def _reset_conv_patch_timing(model: Any) -> None:
    """Reset timing counters populated by patch_lfm2_conv_chunk()."""
    layers = list(getattr(getattr(model, "model", None), "layers", []))
    for layer in layers:
        conv = getattr(layer, "conv", None)
        if conv is None:
            continue
        if hasattr(conv, "_conv_patch_timing"):
            conv._conv_patch_timing = {
                "calls": 0,
                "t_total": 0.0,
                "t_apply_mask": 0.0,
                "t_in_proj": 0.0,
                "t_split_mul": 0.0,
                "t_prepare_single": 0.0,
                "t_prepare_chunk": 0.0,
                "t_state_update": 0.0,
                "t_to_cast": 0.0,
                "t_single_token": 0.0,
                "t_chunk_equiv": 0.0,
                "t_cache_copy": 0.0,
                "t_conv_out_pack": 0.0,
                "t_store_steps": 0.0,
                "t_prefill_conv": 0.0,
                "t_post_proj": 0.0,
            }


def _print_conv_patch_timing(model: Any, label: str) -> None:
    """Print aggregate timing counters from patched LFM2 conv layers."""
    totals = {
        "calls": 0.0,
        "t_total": 0.0,
        "t_apply_mask": 0.0,
        "t_in_proj": 0.0,
        "t_split_mul": 0.0,
        "t_prepare_single": 0.0,
        "t_prepare_chunk": 0.0,
        "t_state_update": 0.0,
        "t_to_cast": 0.0,
        "t_single_token": 0.0,
        "t_chunk_equiv": 0.0,
        "t_cache_copy": 0.0,
        "t_conv_out_pack": 0.0,
        "t_store_steps": 0.0,
        "t_prefill_conv": 0.0,
        "t_post_proj": 0.0,
    }
    layers = list(getattr(getattr(model, "model", None), "layers", []))
    for layer in layers:
        conv = getattr(layer, "conv", None)
        d = getattr(conv, "_conv_patch_timing", None) if conv is not None else None
        if not isinstance(d, dict):
            continue
        for k in totals:
            totals[k] += float(d.get(k, 0.0))
    if totals["calls"] <= 0:
        return
    explained = (
        totals["t_apply_mask"]
        + totals["t_in_proj"]
        + totals["t_split_mul"]
        + totals["t_prepare_single"]
        + totals["t_prepare_chunk"]
        + totals["t_state_update"]
        + totals["t_to_cast"]
        + totals["t_single_token"]
        + totals["t_chunk_equiv"]
        + totals["t_cache_copy"]
        + totals["t_conv_out_pack"]
        + totals["t_store_steps"]
        + totals["t_prefill_conv"]
        + totals["t_post_proj"]
    )
    other = max(0.0, totals["t_total"] - explained)
    print(
        f"  - {label} conv patch timing (s): total={totals['t_total']:.4f} "
        f"apply_mask={totals['t_apply_mask']:.4f} in_proj={totals['t_in_proj']:.4f} "
        f"split_mul={totals['t_split_mul']:.4f} prep_single={totals['t_prepare_single']:.4f} "
        f"prep_chunk={totals['t_prepare_chunk']:.4f} state_update={totals['t_state_update']:.4f} "
        f"to_cast={totals['t_to_cast']:.4f} single_token={totals['t_single_token']:.4f} "
        f"chunk_equiv={totals['t_chunk_equiv']:.4f} cache_copy={totals['t_cache_copy']:.4f} "
        f"conv_out_pack={totals['t_conv_out_pack']:.4f} store_steps={totals['t_store_steps']:.4f} "
        f"prefill_conv={totals['t_prefill_conv']:.4f} "
        f"post_proj={totals['t_post_proj']:.4f} other={other:.4f} "
        f"calls={int(totals['calls'])}"
    )


def _validate_medusa_choices(medusa_choices: List[List[int]], num_heads: int, topk: int) -> None:
    if not medusa_choices:
        raise ValueError("medusa_choices must be non-empty.")
    max_depth = 0
    max_choice = -1
    for path in medusa_choices:
        if not path:
            raise ValueError("Each medusa choice path must be non-empty.")
        for v in path:
            if not isinstance(v, int):
                raise ValueError(f"medusa choice contains non-int token index: {v!r}")
            if v < 0:
                raise ValueError(f"medusa choice contains negative token index: {v}")
            max_choice = max(max_choice, v)
        max_depth = max(max_depth, len(path))
    if max_depth > int(num_heads):
        raise ValueError(
            f"medusa_choices depth {max_depth} exceeds medusa_num_heads {num_heads}. "
            "Choose a smaller preset or retrain with more heads."
        )
    if max_choice >= int(topk):
        raise ValueError(
            f"medusa_choices index {max_choice} exceeds TOPK-1={topk - 1}. "
            "Update TOPK or use a compatible preset."
        )


def pad_path(path: List[int], length: int, pad_value: int = -2) -> List[int]:
    return path + [pad_value] * (length - len(path))


def generate_medusa_buffers(medusa_choices, device="cuda"):
    """
    Same logic as your utils. Returns:
      medusa_attn_mask:    [1,1,L,L]
      tree_indices:        [L]
      medusa_position_ids: [L]
      retrieve_indices:    [X, D+1]
    """
    sorted_medusa_choices = sorted(medusa_choices, key=lambda x: (len(x), x))
    medusa_len = len(sorted_medusa_choices) + 1

    depth_counts = []
    prev_depth = 0
    for path in sorted_medusa_choices:
        depth = len(path)
        if depth != prev_depth:
            depth_counts.append(0)
        depth_counts[depth - 1] += 1
        prev_depth = depth

    medusa_attn_mask = torch.eye(medusa_len, medusa_len)
    medusa_attn_mask[:, 0] = 1

    start = 0
    for i in range(len(depth_counts)):
        for j in range(depth_counts[i]):
            cur_medusa_choice = sorted_medusa_choices[start + j]
            if len(cur_medusa_choice) == 1:
                continue
            ancestor_idx = []
            for c in range(len(cur_medusa_choice) - 1):
                ancestor_idx.append(sorted_medusa_choices.index(cur_medusa_choice[: c + 1]) + 1)
            medusa_attn_mask[j + start + 1, ancestor_idx] = 1
        start += depth_counts[i]

    medusa_tree_indices = torch.zeros(medusa_len, dtype=torch.long)
    medusa_tree_indices[0] = 0
    start = 0
    for i in range(len(depth_counts)):
        for j in range(depth_counts[i]):
            cur_medusa_choice = sorted_medusa_choices[start + j]
            medusa_tree_indices[start + j + 1] = cur_medusa_choice[-1] + TOPK * i + 1
        start += depth_counts[i]

    medusa_position_ids = torch.zeros(medusa_len, dtype=torch.long)
    start = 0
    for i in range(len(depth_counts)):
        medusa_position_ids[start + 1 : start + depth_counts[i] + 1] = i + 1
        start += depth_counts[i]

    retrieve_indices_nest = []
    retrieve_paths = []
    for i in range(len(sorted_medusa_choices)):
        cur_medusa_choice = sorted_medusa_choices[-i - 1]
        retrieve_indice = []
        if cur_medusa_choice in retrieve_paths:
            continue
        else:
            for c in range(len(cur_medusa_choice)):
                retrieve_indice.append(sorted_medusa_choices.index(cur_medusa_choice[: c + 1]))
                retrieve_paths.append(cur_medusa_choice[: c + 1])
        retrieve_indices_nest.append(retrieve_indice)

    max_length = max([len(x) for x in retrieve_indices_nest])
    retrieve_indices = [pad_path(path, max_length) for path in retrieve_indices_nest]
    retrieve_indices = torch.tensor(retrieve_indices, dtype=torch.long)
    retrieve_indices = retrieve_indices + 1
    retrieve_indices = torch.cat(
        [torch.zeros((retrieve_indices.shape[0], 1), dtype=torch.long), retrieve_indices], dim=1
    )

    medusa_buffers = {
        "medusa_attn_mask": medusa_attn_mask.unsqueeze(0).unsqueeze(0),
        "tree_indices": medusa_tree_indices,
        "medusa_position_ids": medusa_position_ids,
        "retrieve_indices": retrieve_indices,
    }

    medusa_buffers = {
        k: (v.clone().to(device) if isinstance(v, torch.Tensor) else torch.tensor(v, device=device))
        for k, v in medusa_buffers.items()
    }
    return medusa_buffers

def load_medusa_heads(self, medusa_head_path: str, strict: bool = True):
    sd = safe_load_file(medusa_head_path)

    # Case A: file saved as "medusa_head.0.0.linear.weight"
    if any(k.startswith("medusa_head.") for k in sd.keys()):
        sd = {k[len("medusa_head."):]: v for k, v in sd.items() if k.startswith("medusa_head.")}

    # Case B: file saved as "0.0.linear.weight" already -> keep it
    missing, unexpected = self.medusa_head.load_state_dict(sd, strict=strict)

    print("[load_medusa_heads] missing:", missing)
    print("[load_medusa_heads] unexpected:", unexpected)


    

def get_nucleus_one_token(logit, temperature, top_p):
    if top_p >= 1:
        return torch.multinomial(F.softmax(logit / temperature, dim=-1), 1)
    logit = logit / temperature
    probs = torch.softmax(logit, dim=-1)
    sorted_logits, sorted_indices = torch.sort(probs, descending=True)
    cum_probs = torch.cumsum(sorted_logits, dim=-1)
    sorted_indices_to_remove = cum_probs > top_p
    sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
    sorted_indices_to_remove[..., 0] = 0
    indices_to_remove = sorted_indices_to_remove.scatter(dim=1, index=sorted_indices, src=sorted_indices_to_remove)
    logit[indices_to_remove] = float("-inf")
    sampled_tokens = torch.multinomial(F.softmax(logit, dim=-1), 1)
    return sampled_tokens


def get_typical_one_token(logit, temperature, posterior_threshold, posterior_alpha):
    logit = logit / temperature
    probs = torch.softmax(logit, dim=-1)
    entropy = -torch.sum(probs * torch.log(probs + 1e-5), dim=-1)
    threshold = torch.minimum(
        torch.ones_like(entropy) * posterior_threshold,
        torch.exp(-entropy) * posterior_alpha,
    )
    indices_to_remove = probs < threshold.unsqueeze(-1)
    logit[indices_to_remove] = float("-inf")
    sampled_tokens = torch.multinomial(F.softmax(logit, dim=-1), 1)
    return sampled_tokens


def _streaming_conv_step(cache: torch.Tensor, x_t: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None = None):
    """
    Single-step streaming conv update.

    Args:
        cache:  [B, H, L] rolling cache (L=conv_L_cache)
        x_t:    [B, H]    new input at time t
        weight: [H, 1, L] depthwise FIR kernel (per-channel)
        bias:   [H] or None
    Returns:
        y_t:    [B, H]
        cache_new: [B, H, L]
    """
    window = torch.cat([cache[:, :, 1:], x_t.unsqueeze(-1)], dim=-1)  # [B,H,L]
    y_t = (window * weight.squeeze(1)).sum(dim=-1)
    if bias is not None:
        y_t = y_t + bias
    return y_t, window



def _chunk_conv_equivalent(cache: torch.Tensor, x_chunk: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None = None):
    """
    Chunked FIR conv equivalent to sequential streaming updates.

    Args:
        cache:   [B, H, L]
        x_chunk: [B, T, H]
        weight:  [H, 1, L]
        bias:    [H] or None
    Returns:
        y_chunk: [B, T, H]
        cache_new: [B, H, L]
    """
    B, H, L = cache.shape
    T = x_chunk.shape[1]
    window = torch.cat([cache, x_chunk.transpose(1, 2)], dim=-1)  # [B,H,L+T]
    windows = window.unfold(dimension=2, size=L, step=1)
    windows_t = windows[:, :, 1 : T + 1, :]  # [B,H,T,L]
    y = (windows_t * weight.squeeze(1).unsqueeze(0).unsqueeze(2)).sum(dim=-1)  # [B,H,T]
    y = y.permute(0, 2, 1).contiguous()  # [B,T,H]
    if bias is not None:
        y = y + bias.view(1, 1, -1)
    cache_new = window[:, :, -L:]
    return y, cache_new


def _chunk_conv_equivalent_opt(cache, x_chunk, weight, bias=None):
    """
    Optimized variant with same interface as _chunk_conv_equivalent.
    Returns [B,T,H] to stay drop-in compatible.
    """
    B, H, L = cache.shape
    T = x_chunk.shape[1]
    window = torch.cat([cache, x_chunk.transpose(1, 2)], dim=-1)  # [B,H,L+T]
    windows = window.unfold(2, L, 1)                              # [B,H,T+1,L]
    windows_t = windows[:, :, 1:T+1, :]                           # [B,H,T,L]
    y_bht = (windows_t * weight.squeeze(1)[None, :, None, :]).sum(dim=-1)  # [B,H,T]
    if bias is not None:
        y_bht = y_bht + bias.view(1, -1, 1)
    cache_new = window[:, :, -L:]
    return y_bht.permute(0, 2, 1).contiguous(), cache_new


def _chunk_conv_equivalent_bht(
    cache: torch.Tensor,
    bx_chunk_bht: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    return_steps: bool = False,
):
    """
    Layout-optimized chunk FIR path.
    Args:
      cache:         [B,H,L]
      bx_chunk_bht:  [B,H,T]   (same layout as Bx)
      weight:        [H,1,L]
    Returns:
      y_bht:         [B,H,T]
      cache_new:     [B,H,L]
      cache_steps:   [B,T,H,L] (optional, when return_steps=True)
    """
    B, H, L = cache.shape
    T = bx_chunk_bht.shape[2]
    window = torch.cat([cache, bx_chunk_bht], dim=-1)  # [B,H,L+T]
    windows = window.unfold(2, L, 1)                   # [B,H,T+1,L]
    windows_t = windows[:, :, 1 : T + 1, :]            # [B,H,T,L]
    y_bht = (windows_t * weight.squeeze(1)[None, :, None, :]).sum(dim=-1)  # [B,H,T]
    if bias is not None:
        y_bht = y_bht + bias.view(1, -1, 1)
    cache_new = window[:, :, -L:]
    if return_steps:
        cache_steps = windows_t.permute(0, 2, 1, 3).contiguous()  # [B,T,H,L]
        return y_bht, cache_new, cache_steps
    return y_bht, cache_new

def check_conv_chunk_equivalence(
    model,
    device: str,
    T: int = 5,
    warmup: int = 3,
    iters: int = 10,
    paths: int = 4,
    check_isolation: bool = True,
):
    """
    Validate chunked FIR conv == streaming conv for a depthwise kernel.
    This is a math check and does not modify model behavior.
    """
    print("\n[CHECK] conv chunk equivalence (depthwise FIR)")
    conv_layer = None
    for layer in getattr(model.model, "layers", []):
        if hasattr(layer, "conv"):
            conv_layer = layer.conv
            break
    if conv_layer is None:
        print("  - Could not locate conv layer; skipping.")
        return

    weight = None
    bias = None
    if hasattr(conv_layer, "conv") and hasattr(conv_layer.conv, "weight"):
        weight = conv_layer.conv.weight
        bias = getattr(conv_layer.conv, "bias", None)
    elif hasattr(conv_layer, "weight"):
        weight = conv_layer.weight
        bias = getattr(conv_layer, "bias", None)

    if weight is None:
        print("  - Could not find conv weight; skipping.")
        return

    if weight.dim() != 3 or weight.shape[1] != 1:
        print(f"  - Unexpected conv weight shape: {tuple(weight.shape)}; skipping.")
        return

    H, _, L = weight.shape
    B = 1
    T = int(T)
    weight = weight.to(device)
    if bias is not None:
        bias = bias.to(device)

    cache = torch.randn(B, H, L, device=device, dtype=weight.dtype)
    x_chunk = torch.randn(B, T, H, device=device, dtype=weight.dtype)

    if paths > 1:
        cache = cache.repeat(paths, 1, 1)
        x_chunk = x_chunk.repeat(paths, 1, 1)

    cache_s = cache.clone()
    ys = []
    for t in range(T):
        y_t, cache_s = _streaming_conv_step(cache_s, x_chunk[:, t, :], weight, bias)
        ys.append(y_t)
    y_stream = torch.stack(ys, dim=1)

    y_chunk, _ = _chunk_conv_equivalent(cache, x_chunk, weight, bias)

    max_diff = (y_stream - y_chunk).abs().max().item()
    print(f"  - cache shape: {tuple(cache.shape)}")
    print(f"  - x_chunk shape: {tuple(x_chunk.shape)}")
    print(f"  - weight shape: {tuple(weight.shape)}")
    print(f"  - y_stream shape: {tuple(y_stream.shape)}")
    print(f"  - y_chunk  shape: {tuple(y_chunk.shape)}")
    print(f"  - max |stream-chunk| = {max_diff}")

    if check_isolation and paths > 1:
        cache_iso = torch.randn(paths, H, L, device=device, dtype=weight.dtype)
        x_iso = torch.randn(paths, T, H, device=device, dtype=weight.dtype)
        y_batched, _ = _chunk_conv_equivalent(cache_iso, x_iso, weight, bias)
        y_list = []
        for p in range(paths):
            y_p, _ = _chunk_conv_equivalent(cache_iso[p : p + 1], x_iso[p : p + 1], weight, bias)
            y_list.append(y_p)
        y_stacked = torch.cat(y_list, dim=0)
        max_iso = (y_batched - y_stacked).abs().max().item()
        print(f"  - path isolation max |batched-perpath| = {max_iso}")

    def _sync():
        if device.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.synchronize()

    for _ in range(warmup):
        cache_s = cache.clone()
        for t in range(T):
            _, cache_s = _streaming_conv_step(cache_s, x_chunk[:, t, :], weight, bias)
        _chunk_conv_equivalent(cache, x_chunk, weight, bias)
    _sync()

    t0 = time.perf_counter()
    for _ in range(iters):
        cache_s = cache.clone()
        for t in range(T):
            _, cache_s = _streaming_conv_step(cache_s, x_chunk[:, t, :], weight, bias)
    _sync()
    t1 = time.perf_counter()

    t2 = time.perf_counter()
    for _ in range(iters):
        _chunk_conv_equivalent(cache, x_chunk, weight, bias)
    _sync()
    t3 = time.perf_counter()

    stream_ms = (t1 - t0) * 1000 / max(iters, 1)
    chunk_ms = (t3 - t2) * 1000 / max(iters, 1)
    print(f"  - streaming avg: {stream_ms:.4f} ms (T={T}, iters={iters}, paths={paths})")
    print(f"  - chunk     avg: {chunk_ms:.4f} ms (T={T}, iters={iters}, paths={paths})")


def patch_lfm2_conv_chunk(model) -> None:
    """
    Monkeypatch LFM2 short conv to use chunk-equivalent FIR when seqlen>1.
    This is an experimental correctness patch for single-pass verification.
    """
    try:
        from transformers.models.lfm2.modeling_lfm2 import apply_mask_to_padding_states
    except Exception as exc:
        print(f"[patch_lfm2_conv_chunk] Could not import apply_mask_to_padding_states: {exc}")
        return

    def _patched_slow_forward(self, hidden_states=None, past_key_values=None, cache_position=None, attention_mask=None, **kwargs):
        sync_timing = bool(getattr(self, "_conv_patch_sync_timing", False))
        sync_device = hidden_states.device if torch.is_tensor(hidden_states) else None

        def _maybe_sync():
            if not sync_timing:
                return
            if sync_device is not None and str(sync_device).startswith("cuda") and torch.cuda.is_available():
                torch.cuda.synchronize(sync_device)

        _maybe_sync()
        t_total0 = time.perf_counter()
        d = getattr(self, "_conv_patch_timing", None)
        if not isinstance(d, dict):
            d = {
                "calls": 0,
                "t_total": 0.0,
                "t_apply_mask": 0.0,
                "t_in_proj": 0.0,
                "t_split_mul": 0.0,
                "t_prepare_single": 0.0,
                "t_prepare_chunk": 0.0,
                "t_state_update": 0.0,
                "t_to_cast": 0.0,
                "t_single_token": 0.0,
                "t_chunk_equiv": 0.0,
                "t_cache_copy": 0.0,
                "t_conv_out_pack": 0.0,
                "t_store_steps": 0.0,
                "t_prefill_conv": 0.0,
                "t_post_proj": 0.0,
            }
            self._conv_patch_timing = d

        x = hidden_states
        seqlen = x.shape[1]
        _maybe_sync()
        t0 = time.perf_counter()
        x = apply_mask_to_padding_states(x, attention_mask)
        _maybe_sync()
        d["t_apply_mask"] += float(time.perf_counter() - t0)
        _maybe_sync()
        t0 = time.perf_counter()
        BCx = self.in_proj(x).transpose(-1, -2)
        _maybe_sync()
        d["t_in_proj"] += float(time.perf_counter() - t0)
        _maybe_sync()
        t0 = time.perf_counter()
        B, C, x = BCx.chunk(3, dim=-2)
        Bx = B * x  # [B,H,T]
        _maybe_sync()
        d["t_split_mul"] += float(time.perf_counter() - t0)

        if past_key_values is not None and cache_position is not None and cache_position[0] > 0:
            if seqlen == 1:
                _maybe_sync()
                t1 = time.perf_counter()
                conv_state_cache = past_key_values.conv_cache[self.layer_idx]
                cache_position_ = cache_position.clamp(0, self.L_cache - 1)
                conv_state = conv_state_cache.roll(shifts=-1, dims=-1)
                _maybe_sync()
                d["t_state_update"] += float(time.perf_counter() - t1)
                _maybe_sync()
                t_to = time.perf_counter()
                if Bx.device != conv_state.device or Bx.dtype != conv_state.dtype:
                    Bx_w = Bx.to(device=conv_state.device, dtype=conv_state.dtype)
                else:
                    Bx_w = Bx
                _maybe_sync()
                d["t_to_cast"] += float(time.perf_counter() - t_to)
                _maybe_sync()
                t1 = time.perf_counter()
                conv_state[:, :, cache_position_] = Bx_w
                _maybe_sync()
                d["t_prepare_single"] += float(time.perf_counter() - t1)
                _maybe_sync()
                t1 = time.perf_counter()
                w = self.conv.weight[:, 0, :]
                _maybe_sync()
                d["t_single_token"] += float(time.perf_counter() - t1)
                _maybe_sync()
                t_to = time.perf_counter()
                if w.device != conv_state.device or w.dtype != conv_state.dtype:
                    w = w.to(device=conv_state.device, dtype=conv_state.dtype)
                _maybe_sync()
                d["t_to_cast"] += float(time.perf_counter() - t_to)
                _maybe_sync()
                t1 = time.perf_counter()
                conv_out = torch.sum(conv_state * w, dim=-1)
                if self.bias:
                    b = self.conv.bias
                    _maybe_sync()
                    t_to = time.perf_counter()
                    if b.device != conv_out.device or b.dtype != conv_out.dtype:
                        b = b.to(device=conv_out.device, dtype=conv_out.dtype)
                    _maybe_sync()
                    d["t_to_cast"] += float(time.perf_counter() - t_to)
                    conv_out += b
                conv_out = conv_out.unsqueeze(-1)
                _maybe_sync()
                d["t_single_token"] += float(time.perf_counter() - t1)
                _maybe_sync()
                t_to = time.perf_counter()
                if conv_out.device != C.device or conv_out.dtype != C.dtype:
                    conv_out = conv_out.to(device=C.device, dtype=C.dtype)
                _maybe_sync()
                d["t_to_cast"] += float(time.perf_counter() - t_to)
                _maybe_sync()
                t1 = time.perf_counter()
                conv_state_cache.copy_(conv_state)
                _maybe_sync()
                d["t_cache_copy"] += float(time.perf_counter() - t1)
            else:
                _maybe_sync()
                t1 = time.perf_counter()
                conv_state = past_key_values.conv_cache[self.layer_idx]
                store_steps = bool(getattr(self, "_conv_patch_store_steps", True))
                conv_chunk_impl = str(getattr(self, "_conv_chunk_impl", "baseline"))
                conv_state_orig = conv_state.clone() if store_steps else None
                if torch.is_tensor(conv_state) and conv_state.dim() == 4:
                    # If a per-step conv cache slipped into conv_cache, take the last step.
                    # Expected shape: [B,T,H,L] -> [B,H,L]
                    conv_state = conv_state[:, -1]
                _maybe_sync()
                d["t_prepare_chunk"] += float(time.perf_counter() - t1)
                _maybe_sync()
                t_to = time.perf_counter()
                if conv_chunk_impl == "layout_opt":
                    bx_chunk = Bx
                else:
                    bx_chunk = Bx.transpose(1, 2)
                if bx_chunk.device != conv_state.device or bx_chunk.dtype != conv_state.dtype:
                    bx_chunk = bx_chunk.to(device=conv_state.device, dtype=conv_state.dtype)
                weight = self.conv.weight
                if weight.device != conv_state.device or weight.dtype != conv_state.dtype:
                    weight = weight.to(device=conv_state.device, dtype=conv_state.dtype)
                bias = self.conv.bias if self.bias else None
                if bias is not None and (bias.device != conv_state.device or bias.dtype != conv_state.dtype):
                    bias = bias.to(device=conv_state.device, dtype=conv_state.dtype)
                _maybe_sync()
                d["t_to_cast"] += float(time.perf_counter() - t_to)
                _maybe_sync()
                t1 = time.perf_counter()
                if conv_chunk_impl == "layout_opt":
                    y_bht, new_state = _chunk_conv_equivalent_bht(conv_state, bx_chunk, weight, bias)
                else:
                    y_chunk, new_state = _chunk_conv_equivalent(conv_state, bx_chunk, weight, bias)
                _maybe_sync()
                d["t_chunk_equiv"] += float(time.perf_counter() - t1)
                _maybe_sync()
                t1 = time.perf_counter()
                past_key_values.conv_cache[self.layer_idx].copy_(new_state)
                _maybe_sync()
                d["t_cache_copy"] += float(time.perf_counter() - t1)
                if conv_chunk_impl == "layout_opt":
                    conv_out = y_bht
                else:
                    _maybe_sync()
                    t1 = time.perf_counter()
                    conv_out = y_chunk.permute(0, 2, 1).contiguous()  # [B,H,T]
                    _maybe_sync()
                    d["t_conv_out_pack"] += float(time.perf_counter() - t1)
                _maybe_sync()
                t_to = time.perf_counter()
                if conv_out.device != C.device or conv_out.dtype != C.dtype:
                    conv_out = conv_out.to(device=C.device, dtype=C.dtype)
                _maybe_sync()
                d["t_to_cast"] += float(time.perf_counter() - t_to)

                # Store per-step conv cache states for single-pass selection.
                if store_steps:
                    try:
                        _maybe_sync()
                        t2 = time.perf_counter()
                        _maybe_sync()
                        t_to = time.perf_counter()
                        Bx_steps = Bx if (Bx.device == conv_state_orig.device and Bx.dtype == conv_state_orig.dtype) else Bx.to(device=conv_state_orig.device, dtype=conv_state_orig.dtype)
                        _maybe_sync()
                        d["t_to_cast"] += float(time.perf_counter() - t_to)
                        window = torch.cat([conv_state_orig, Bx_steps], dim=-1)  # [B,H,L+T]
                        windows = window.unfold(dimension=2, size=self.L_cache, step=1)
                        cache_steps = windows[:, :, 1 : seqlen + 1, :].permute(0, 2, 1, 3).contiguous()  # [B,T,H,L]
                        if not hasattr(past_key_values, "_conv_cache_steps") or past_key_values._conv_cache_steps is None:
                            past_key_values._conv_cache_steps = [None] * int(self._lfm2_num_layers)
                        past_key_values._conv_cache_steps[self.layer_idx] = cache_steps
                        past_key_values._conv_cache_steps_len = int(seqlen)
                        _maybe_sync()
                        d["t_store_steps"] += float(time.perf_counter() - t2)
                    except Exception:
                        pass
        else:
            if past_key_values is not None:
                if Bx.shape[-1] >= self.L_cache:
                    conv_state = Bx[..., -self.L_cache :].contiguous()
                else:
                    conv_state = nn.functional.pad(Bx, (self.L_cache - Bx.shape[-1], 0))
                _maybe_sync()
                t1 = time.perf_counter()
                past_key_values.conv_cache[self.layer_idx].copy_(conv_state)
                _maybe_sync()
                d["t_cache_copy"] += float(time.perf_counter() - t1)
            _maybe_sync()
            t1 = time.perf_counter()
            conv_out = self.conv(Bx)[..., :seqlen]
            _maybe_sync()
            d["t_prefill_conv"] += float(time.perf_counter() - t1)

        _maybe_sync()
        t1 = time.perf_counter()
        y = C * conv_out
        y = y.transpose(-1, -2).contiguous()
        y = self.out_proj(y)
        _maybe_sync()
        d["t_post_proj"] += float(time.perf_counter() - t1)
        d["calls"] += 1
        _maybe_sync()
        d["t_total"] += float(time.perf_counter() - t_total0)
        return y

    layers = list(getattr(model.model, "layers", []))
    for layer_idx, layer in enumerate(layers):
        if hasattr(layer, "conv"):
            conv = layer.conv
            conv.layer_idx = layer_idx
            conv._lfm2_num_layers = len(layers)
            conv._conv_patch_timing = {
                "calls": 0,
                "t_total": 0.0,
                "t_apply_mask": 0.0,
                "t_in_proj": 0.0,
                "t_split_mul": 0.0,
                "t_prepare_single": 0.0,
                "t_prepare_chunk": 0.0,
                "t_state_update": 0.0,
                "t_to_cast": 0.0,
                "t_single_token": 0.0,
                "t_chunk_equiv": 0.0,
                "t_cache_copy": 0.0,
                "t_conv_out_pack": 0.0,
                "t_store_steps": 0.0,
                "t_prefill_conv": 0.0,
                "t_post_proj": 0.0,
            }
            conv._conv_patch_store_steps = bool(getattr(model, "_conv_patch_store_steps", True))
            conv._conv_patch_sync_timing = bool(getattr(model, "_conv_patch_sync_timing", False))
            conv._conv_chunk_impl = str(getattr(model, "_conv_chunk_impl", "baseline"))
            conv.slow_forward = _patched_slow_forward.__get__(conv, conv.__class__)
            conv.forward = conv.slow_forward

    steps_mode = "on" if bool(getattr(model, "_conv_patch_store_steps", True)) else "off"
    impl_mode = str(getattr(model, "_conv_chunk_impl", "baseline"))
    print(f"[patch_lfm2_conv_chunk] Patched LFM2 conv to chunk-equivalent FIR for seqlen>1 (store_steps={steps_mode}, impl={impl_mode}).")


def patch_lfm2_conv_chunk_alt(model) -> None:
    """
    Alternative conv patch:
      - uses BHT chunk path directly (no transpose in/out on chunk branch)
      - can reuse unfolded windows to emit cache steps without re-cat/re-unfold
    """
    try:
        from transformers.models.lfm2.modeling_lfm2 import apply_mask_to_padding_states
    except Exception as exc:
        print(f"[patch_lfm2_conv_chunk_alt] Could not import apply_mask_to_padding_states: {exc}")
        return

    def _patched_slow_forward(self, hidden_states=None, past_key_values=None, cache_position=None, attention_mask=None, **kwargs):
        sync_timing = bool(getattr(self, "_conv_patch_sync_timing", False))
        sync_device = hidden_states.device if torch.is_tensor(hidden_states) else None

        def _maybe_sync():
            if not sync_timing:
                return
            if sync_device is not None and str(sync_device).startswith("cuda") and torch.cuda.is_available():
                torch.cuda.synchronize(sync_device)

        _maybe_sync()
        t_total0 = time.perf_counter()
        d = getattr(self, "_conv_patch_timing", None)
        if not isinstance(d, dict):
            d = {
                "calls": 0,
                "t_total": 0.0,
                "t_apply_mask": 0.0,
                "t_in_proj": 0.0,
                "t_split_mul": 0.0,
                "t_prepare_single": 0.0,
                "t_prepare_chunk": 0.0,
                "t_state_update": 0.0,
                "t_to_cast": 0.0,
                "t_single_token": 0.0,
                "t_chunk_equiv": 0.0,
                "t_cache_copy": 0.0,
                "t_conv_out_pack": 0.0,
                "t_store_steps": 0.0,
                "t_prefill_conv": 0.0,
                "t_post_proj": 0.0,
            }
            self._conv_patch_timing = d

        x = hidden_states
        seqlen = x.shape[1]
        _maybe_sync()
        t0 = time.perf_counter()
        x = apply_mask_to_padding_states(x, attention_mask)
        _maybe_sync()
        d["t_apply_mask"] += float(time.perf_counter() - t0)
        _maybe_sync()
        t0 = time.perf_counter()
        BCx = self.in_proj(x).transpose(-1, -2)
        _maybe_sync()
        d["t_in_proj"] += float(time.perf_counter() - t0)
        _maybe_sync()
        t0 = time.perf_counter()
        B, C, x = BCx.chunk(3, dim=-2)
        Bx = B * x  # [B,H,T]
        _maybe_sync()
        d["t_split_mul"] += float(time.perf_counter() - t0)

        if past_key_values is not None and cache_position is not None and cache_position[0] > 0:
            if seqlen == 1:
                _maybe_sync()
                t1 = time.perf_counter()
                conv_state_cache = past_key_values.conv_cache[self.layer_idx]
                cache_position_ = cache_position.clamp(0, self.L_cache - 1)
                conv_state = conv_state_cache.roll(shifts=-1, dims=-1)
                _maybe_sync()
                d["t_state_update"] += float(time.perf_counter() - t1)
                _maybe_sync()
                t_to = time.perf_counter()
                if Bx.device != conv_state.device or Bx.dtype != conv_state.dtype:
                    Bx_w = Bx.to(device=conv_state.device, dtype=conv_state.dtype)
                else:
                    Bx_w = Bx
                _maybe_sync()
                d["t_to_cast"] += float(time.perf_counter() - t_to)
                _maybe_sync()
                t1 = time.perf_counter()
                conv_state[:, :, cache_position_] = Bx_w
                _maybe_sync()
                d["t_prepare_single"] += float(time.perf_counter() - t1)
                _maybe_sync()
                t1 = time.perf_counter()
                w = self.conv.weight[:, 0, :]
                _maybe_sync()
                d["t_single_token"] += float(time.perf_counter() - t1)
                _maybe_sync()
                t_to = time.perf_counter()
                if w.device != conv_state.device or w.dtype != conv_state.dtype:
                    w = w.to(device=conv_state.device, dtype=conv_state.dtype)
                _maybe_sync()
                d["t_to_cast"] += float(time.perf_counter() - t_to)
                _maybe_sync()
                t1 = time.perf_counter()
                conv_out = torch.sum(conv_state * w, dim=-1)
                if self.bias:
                    b = self.conv.bias
                    _maybe_sync()
                    t_to = time.perf_counter()
                    if b.device != conv_out.device or b.dtype != conv_out.dtype:
                        b = b.to(device=conv_out.device, dtype=conv_out.dtype)
                    _maybe_sync()
                    d["t_to_cast"] += float(time.perf_counter() - t_to)
                    conv_out += b
                conv_out = conv_out.unsqueeze(-1)
                _maybe_sync()
                d["t_single_token"] += float(time.perf_counter() - t1)
                _maybe_sync()
                t_to = time.perf_counter()
                if conv_out.device != C.device or conv_out.dtype != C.dtype:
                    conv_out = conv_out.to(device=C.device, dtype=C.dtype)
                _maybe_sync()
                d["t_to_cast"] += float(time.perf_counter() - t_to)
                _maybe_sync()
                t1 = time.perf_counter()
                conv_state_cache.copy_(conv_state)
                _maybe_sync()
                d["t_cache_copy"] += float(time.perf_counter() - t1)
            else:
                _maybe_sync()
                t1 = time.perf_counter()
                conv_state = past_key_values.conv_cache[self.layer_idx]
                store_steps = bool(getattr(self, "_conv_patch_store_steps", True))
                if torch.is_tensor(conv_state) and conv_state.dim() == 4:
                    # If a per-step conv cache slipped into conv_cache, take the last step.
                    # Expected shape: [B,T,H,L] -> [B,H,L]
                    conv_state = conv_state[:, -1]
                _maybe_sync()
                d["t_prepare_chunk"] += float(time.perf_counter() - t1)

                _maybe_sync()
                t_to = time.perf_counter()
                bx_chunk_bht = Bx
                if bx_chunk_bht.device != conv_state.device or bx_chunk_bht.dtype != conv_state.dtype:
                    bx_chunk_bht = bx_chunk_bht.to(device=conv_state.device, dtype=conv_state.dtype)
                weight = self.conv.weight
                if weight.device != conv_state.device or weight.dtype != conv_state.dtype:
                    weight = weight.to(device=conv_state.device, dtype=conv_state.dtype)
                bias = self.conv.bias if self.bias else None
                if bias is not None and (bias.device != conv_state.device or bias.dtype != conv_state.dtype):
                    bias = bias.to(device=conv_state.device, dtype=conv_state.dtype)
                _maybe_sync()
                d["t_to_cast"] += float(time.perf_counter() - t_to)

                _maybe_sync()
                t1 = time.perf_counter()
                if store_steps:
                    y_bht, new_state, cache_steps = _chunk_conv_equivalent_bht(
                        conv_state,
                        bx_chunk_bht,
                        weight,
                        bias,
                        return_steps=True,
                    )
                else:
                    y_bht, new_state = _chunk_conv_equivalent_bht(
                        conv_state,
                        bx_chunk_bht,
                        weight,
                        bias,
                        return_steps=False,
                    )
                    cache_steps = None
                _maybe_sync()
                d["t_chunk_equiv"] += float(time.perf_counter() - t1)

                _maybe_sync()
                t1 = time.perf_counter()
                past_key_values.conv_cache[self.layer_idx].copy_(new_state)
                _maybe_sync()
                d["t_cache_copy"] += float(time.perf_counter() - t1)

                conv_out = y_bht  # [B,H,T], no packing needed
                _maybe_sync()
                t_to = time.perf_counter()
                if conv_out.device != C.device or conv_out.dtype != C.dtype:
                    conv_out = conv_out.to(device=C.device, dtype=C.dtype)
                _maybe_sync()
                d["t_to_cast"] += float(time.perf_counter() - t_to)

                if store_steps and cache_steps is not None:
                    try:
                        _maybe_sync()
                        t2 = time.perf_counter()
                        if not hasattr(past_key_values, "_conv_cache_steps") or past_key_values._conv_cache_steps is None:
                            past_key_values._conv_cache_steps = [None] * int(self._lfm2_num_layers)
                        past_key_values._conv_cache_steps[self.layer_idx] = cache_steps
                        past_key_values._conv_cache_steps_len = int(seqlen)
                        _maybe_sync()
                        d["t_store_steps"] += float(time.perf_counter() - t2)
                    except Exception:
                        pass
        else:
            if past_key_values is not None:
                if Bx.shape[-1] >= self.L_cache:
                    conv_state = Bx[..., -self.L_cache :].contiguous()
                else:
                    conv_state = nn.functional.pad(Bx, (self.L_cache - Bx.shape[-1], 0))
                _maybe_sync()
                t1 = time.perf_counter()
                past_key_values.conv_cache[self.layer_idx].copy_(conv_state)
                _maybe_sync()
                d["t_cache_copy"] += float(time.perf_counter() - t1)
            _maybe_sync()
            t1 = time.perf_counter()
            conv_out = self.conv(Bx)[..., :seqlen]
            _maybe_sync()
            d["t_prefill_conv"] += float(time.perf_counter() - t1)

        _maybe_sync()
        t1 = time.perf_counter()
        y = C * conv_out
        y = y.transpose(-1, -2).contiguous()
        y = self.out_proj(y)
        _maybe_sync()
        d["t_post_proj"] += float(time.perf_counter() - t1)
        d["calls"] += 1
        _maybe_sync()
        d["t_total"] += float(time.perf_counter() - t_total0)
        return y

    layers = list(getattr(model.model, "layers", []))
    for layer_idx, layer in enumerate(layers):
        if hasattr(layer, "conv"):
            conv = layer.conv
            conv.layer_idx = layer_idx
            conv._lfm2_num_layers = len(layers)
            conv._conv_patch_timing = {
                "calls": 0,
                "t_total": 0.0,
                "t_apply_mask": 0.0,
                "t_in_proj": 0.0,
                "t_split_mul": 0.0,
                "t_prepare_single": 0.0,
                "t_prepare_chunk": 0.0,
                "t_state_update": 0.0,
                "t_to_cast": 0.0,
                "t_single_token": 0.0,
                "t_chunk_equiv": 0.0,
                "t_cache_copy": 0.0,
                "t_conv_out_pack": 0.0,
                "t_store_steps": 0.0,
                "t_prefill_conv": 0.0,
                "t_post_proj": 0.0,
            }
            conv._conv_patch_store_steps = bool(getattr(model, "_conv_patch_store_steps", True))
            conv._conv_patch_sync_timing = bool(getattr(model, "_conv_patch_sync_timing", False))
            conv._conv_chunk_impl = "bht_steps"
            conv.slow_forward = _patched_slow_forward.__get__(conv, conv.__class__)
            conv.forward = conv.slow_forward

    steps_mode = "on" if bool(getattr(model, "_conv_patch_store_steps", True)) else "off"
    print(
        "[patch_lfm2_conv_chunk_alt] Patched LFM2 conv with BHT+steps chunk path "
        f"for seqlen>1 (store_steps={steps_mode})."
    )


def apply_lfm2_conv_chunk_patch(model) -> None:
    """Apply selected conv patch variant."""
    variant = str(getattr(model, "_conv_chunk_patch_variant", "alt")).strip().lower()
    if variant in {"current", "baseline"}:
        patch_lfm2_conv_chunk(model)
        return
    if variant in {"alt", "improved"}:
        patch_lfm2_conv_chunk_alt(model)
        return
    raise ValueError(f"Unsupported --conv_chunk_patch_variant={variant!r}. Use one of: current, alt.")


def generate_candidates(
    medusa_logits,
    logits,
    tree_indices,
    retrieve_indices,
    temperature=0.0,
    posterior_threshold=0.3,
    posterior_alpha=0.09,
    top_p=0.8,
    sampling="typical",
    fast=False,
):
    """
    Returns:
      cart_candidates: [X, L]
      tree_candidates: [1, medusa_len]
    """
    # Base next token
    if temperature == 0 or fast:
        # logits: [1,1,V] or [1,T,V]; use last position distribution
        base_next = torch.argmax(logits[:, -1, :], dim=-1)  # [1]
        candidates_logit = base_next
    else:
        if sampling == "typical":
            candidates_logit = get_typical_one_token(
                logits[:, -1, :], temperature, posterior_threshold, posterior_alpha
            ).squeeze(0)
        elif sampling == "nucleus":
            candidates_logit = get_nucleus_one_token(logits[:, -1, :], temperature, top_p).squeeze(0)
        else:
            raise NotImplementedError

    candidates_logit = candidates_logit.view(1)  # [1]

    # Medusa per-head TOPK (expects medusa_logits [H,1,T,V])
    # Take last position
    medusa_topk = torch.topk(medusa_logits[:, 0, -1, :], TOPK, dim=-1).indices  # [H, TOPK]

    # Flatten: [1 + H*TOPK]
    candidates_pool = torch.cat([candidates_logit, medusa_topk.reshape(-1)], dim=-1)

    tree_candidates = candidates_pool[tree_indices]  # [medusa_len]
    tree_candidates_ext = torch.cat(
        [tree_candidates, torch.zeros((1,), dtype=torch.long, device=tree_candidates.device)], dim=0
    )
    cart_candidates = tree_candidates_ext[retrieve_indices]  # [X, L]
    tree_candidates = tree_candidates.unsqueeze(0)  # [1, medusa_len]
    return cart_candidates, tree_candidates


def evaluate_posterior(
    logits,  # [X, L, V]
    candidates,  # [X, L]
    temperature,
    posterior_threshold=0.3,
    posterior_alpha=0.09,
    top_p=0.8,
    sampling="typical",
    fast=True,
):
    """
    Greedy mode: accept as long as candidate tokens match argmax of model logits.
    Note: candidates[:,0] is NOT checked here by design (Medusa assumes token0 anchored externally).
    """
    if temperature == 0:
        posterior_mask = (candidates[:, 1:] == torch.argmax(logits[:, :-1, :], dim=-1)).int()
        accept_lengths = torch.cumprod(posterior_mask, dim=1).sum(dim=1)  # [X]
        accept_length = int(accept_lengths.max().item())
        if accept_length == 0:
            best = int(0)
        else:
            best = int(torch.argmax(accept_lengths).item())
        return best, accept_length

    # sampling-based path (kept from your code)
    posterior_prob = torch.softmax(logits[:, :-1, :] / temperature, dim=-1)
    candidates_prob = torch.gather(posterior_prob, dim=-1, index=candidates[:, 1:].unsqueeze(-1)).squeeze(-1)
    posterior_entropy = -torch.sum(posterior_prob * torch.log(posterior_prob + 1e-5), dim=-1)
    threshold = torch.minimum(
        torch.ones_like(posterior_entropy) * posterior_threshold,
        torch.exp(-posterior_entropy) * posterior_alpha,
    )
    posterior_mask = candidates_prob > threshold
    accept_lengths = torch.cumprod(posterior_mask, dim=1).sum(dim=1)

    accept_length = int(accept_lengths.max().item())
    if accept_length == 0:
        best = int(0)
    else:
        best_candidates = torch.where(accept_lengths == accept_length)[0]
        likelihood = torch.sum(torch.log(candidates_prob[best_candidates, :accept_length] + 1e-12), dim=-1)
        best = int(best_candidates[torch.argmax(likelihood)].item())
    return best, accept_length


# -------------------------
# Medusa heads
# -------------------------
class ResBlock(nn.Module):
    def __init__(self, hidden_size: int):
        super().__init__()
        self.linear = nn.Linear(hidden_size, hidden_size)
        torch.nn.init.zeros_(self.linear.weight)
        self.act = nn.SiLU()

    def forward(self, x):
        return x + self.act(self.linear(x))


class MedusaLfm2Model(Lfm2ForCausalLM):
    """
    LFM2 + Medusa heads.

    forward(medusa_forward=False): behaves like normal HF model forward
    forward(medusa_forward=True): returns (medusa_logits, outputs, logits)
        medusa_logits: [H,B,T,V]
        logits:        [B,T,V]
    """

    def __init__(self, config):
        super().__init__(config)

        self.medusa_num_heads = getattr(config, "medusa_num_heads", 2)
        self.medusa_num_layers = getattr(config, "medusa_num_layers", 1)

        hidden = config.hidden_size

        self.medusa_head = nn.ModuleList(
            [
                nn.Sequential(
                    *[ResBlock(hidden) for _ in range(self.medusa_num_layers)],
                    nn.Linear(hidden, hidden, bias=False),
                )
                for _ in range(self.medusa_num_heads)
            ]
        )


    def _clone_lfm2_cache(self, pkv: "Lfm2HybridConvCache") -> "Lfm2HybridConvCache":
        """
        Deep-clone an Lfm2HybridConvCache so it can be safely mutated without touching the original.
        Does NOT change batch size.
        """
        device = pkv.conv_cache[0].device
        dtype = getattr(pkv, "_dtype", pkv.conv_cache[0].dtype)

        pkv_new = Lfm2HybridConvCache(
            config=self.config,
            max_batch_size=pkv.max_batch_size,
            dtype=dtype,
            device=device,
        )

        # clone attention caches
        pkv_new.key_cache = [k.clone() if torch.is_tensor(k) else k for k in pkv.key_cache]
        pkv_new.value_cache = [v.clone() if torch.is_tensor(v) else v for v in pkv.value_cache]

        # clone conv caches
        pkv_new.conv_cache = [c.clone() for c in pkv.conv_cache]

        self._copy_cache_metadata(pkv, pkv_new, row_idx=None, repeat_batch=False)
        return pkv_new


    def _clone_lfm2_cache_1(self, pkv):
        """
        Clone cache for slow verifier. This ensures each candidate verification starts from identical prefix state.
        """
        if isinstance(pkv, Lfm2HybridConvCache):
            return self._clone_lfm2_cache(pkv)
        return copy.deepcopy(pkv)


    def _repeat_lfm2_cache(self, pkv: "Lfm2HybridConvCache", X: int) -> "Lfm2HybridConvCache":
        """
        Build a new Lfm2HybridConvCache of batch size X by duplicating batch-0 state.
        This avoids reorder_cache() which can fail if some layer cache tensors are odd-shaped.
        """
        assert isinstance(pkv, Lfm2HybridConvCache)

        # Choose dtype/device from existing cache
        dtype = getattr(pkv, "_dtype", pkv.conv_cache[0].dtype)
        device0 = pkv.conv_cache[0].device

        # Create a fresh cache container with the correct batch capacity
        pkv_rep = Lfm2HybridConvCache(
            config=self.config,
            max_batch_size=X,
            dtype=dtype,
            device=device0,
        )

        key_rep = []
        value_rep = []

        for layer_idx, (k, v) in enumerate(zip(pkv.key_cache, pkv.value_cache)):
            # empty cache layer → keep empty
            if not torch.is_tensor(k) or k.numel() == 0:
                key_rep.append(k)
                value_rep.append(v)
                continue

            # k/v should be [B, heads, seq, dim] for attention layers
            if k.dim() != 4:
                raise RuntimeError(
                    f"[repeat_cache] Unexpected key_cache dim at layer {layer_idx}: "
                    f"shape={tuple(k.shape)}"
                )

            # take only batch0 and duplicate to X
            k0 = k[:1].contiguous()
            v0 = v[:1].contiguous()
            key_rep.append(k0.repeat(X, 1, 1, 1).contiguous())
            value_rep.append(v0.repeat(X, 1, 1, 1).contiguous())

        # conv cache exists for every layer and is shaped [max_batch_size, hidden, conv_L_cache]
        conv_rep = []
        for layer_idx, c in enumerate(pkv.conv_cache):
            if not torch.is_tensor(c) or c.numel() == 0:
                conv_rep.append(c)
                continue

            if c.dim() != 3:
                raise RuntimeError(
                    f"[repeat_cache] Unexpected conv_cache dim at layer {layer_idx}: "
                    f"shape={tuple(c.shape)}"
                )

            c0 = c[:1].contiguous()
            conv_rep.append(c0.repeat(X, 1, 1).contiguous())

        pkv_rep.key_cache = key_rep
        pkv_rep.value_cache = value_rep
        pkv_rep.conv_cache = conv_rep

        self._copy_cache_metadata(pkv, pkv_rep, row_idx=None, repeat_batch=True)
        return pkv_rep

    def _select_lfm2_cache_row(self, pkv: "Lfm2HybridConvCache", row_idx: int) -> "Lfm2HybridConvCache":
        """
        Select a single batch row from an Lfm2HybridConvCache and return a new cache with batch size 1.
        """
        assert isinstance(pkv, Lfm2HybridConvCache)
        row_idx = int(row_idx)

        dtype = getattr(pkv, "_dtype", pkv.conv_cache[0].dtype)
        device0 = pkv.conv_cache[0].device

        pkv_sel = Lfm2HybridConvCache(
            config=self.config,
            max_batch_size=1,
            dtype=dtype,
            device=device0,
        )

        key_sel = []
        value_sel = []
        for k, v in zip(pkv.key_cache, pkv.value_cache):
            if not torch.is_tensor(k) or k.numel() == 0:
                key_sel.append(k)
                value_sel.append(v)
                continue
            key_sel.append(k[row_idx : row_idx + 1].contiguous())
            value_sel.append(v[row_idx : row_idx + 1].contiguous())

        conv_sel = []
        for c in pkv.conv_cache:
            if not torch.is_tensor(c) or c.numel() == 0:
                conv_sel.append(c)
                continue
            conv_sel.append(c[row_idx : row_idx + 1].contiguous())

        pkv_sel.key_cache = key_sel
        pkv_sel.value_cache = value_sel
        pkv_sel.conv_cache = conv_sel
        self._copy_cache_metadata(pkv, pkv_sel, row_idx=row_idx, repeat_batch=False)
        return pkv_sel

    @staticmethod
    def _clone_cache_meta_value(val: Any, src_batch: Optional[int], dst_batch: Optional[int], row_idx: Optional[int], repeat_batch: bool):
        """
        Clone cache metadata safely. If val is a tensor with batch dimension, select row or repeat row0.
        """
        if torch.is_tensor(val):
            if val.dim() > 0 and src_batch is not None and val.size(0) == src_batch:
                if row_idx is not None:
                    return val[row_idx : row_idx + 1].contiguous().clone()
                if repeat_batch and dst_batch is not None:
                    base = val[:1].contiguous()
                    reps = [dst_batch] + [1] * (val.dim() - 1)
                    return base.repeat(*reps).contiguous()
            return val.clone()
        if isinstance(val, (list, tuple)):
            out = []
            for v in val:
                out.append(MedusaLfm2Model._clone_cache_meta_value(v, src_batch, dst_batch, row_idx, repeat_batch))
            return type(val)(out)
        if isinstance(val, (int, float, bool, str)):
            return val
        try:
            return copy.deepcopy(val)
        except Exception:
            return val

    @staticmethod
    def _copy_cache_metadata(src: Any, dst: Any, row_idx: Optional[int], repeat_batch: bool) -> None:
        """
        Copy non-cache metadata from src -> dst, with optional batch selection/repeat.
        """
        if src is None or dst is None:
            return

        src_batch = getattr(src, "max_batch_size", None)
        dst_batch = getattr(dst, "max_batch_size", None)

        # Prefer explicit fields that are often used in HF caches
        meta_fields = [
            "cache_position",
            "_cache_position",
            "seen_tokens",
            "_seen_tokens",
            "_seen_tokens_by_layer",
            "max_cache_len",
            "_max_cache_len",
            "_dtype",
            "_device",
        ]

        for name in meta_fields:
            if not hasattr(src, name) or not hasattr(dst, name):
                continue
            if name in {"key_cache", "value_cache", "conv_cache"}:
                continue
            try:
                val = getattr(src, name)
                cloned = MedusaLfm2Model._clone_cache_meta_value(val, src_batch, dst_batch, row_idx, repeat_batch)
                setattr(dst, name, cloned)
            except Exception:
                pass

        # Copy simple public attributes (ints/bools/str) that are not cache tensors
        for name in dir(src):
            if name.startswith("_"):
                continue
            if name in {"key_cache", "value_cache", "conv_cache"}:
                continue
            if hasattr(dst, name):
                continue
            try:
                val = getattr(src, name)
            except Exception:
                continue
            if isinstance(val, (int, float, bool, str)):
                try:
                    setattr(dst, name, val)
                except Exception:
                    pass

    def _attention_layer_indices(self) -> List[int]:
        """
        Heuristic: use config.layer_types if available, else fall back to non-empty key_cache indices.
        """
        layer_types = getattr(self.config, "layer_types", None)
        if isinstance(layer_types, (list, tuple)) and layer_types:
            return [i for i, t in enumerate(layer_types) if "attention" in str(t)]
        # fallback
        indices: List[int] = []
        try:
            pkv = getattr(self, "_last_pkv", None)
            if isinstance(pkv, Lfm2HybridConvCache):
                for i, k in enumerate(pkv.key_cache):
                    if torch.is_tensor(k) and k.numel() > 0:
                        indices.append(i)
        except Exception:
            pass
        return indices

    def _conv_layer_indices(self) -> List[int]:
        """
        Heuristic: use config.layer_types if available to locate conv layers.
        """
        layer_types = getattr(self.config, "layer_types", None)
        if isinstance(layer_types, (list, tuple)) and layer_types:
            return [i for i, t in enumerate(layer_types) if "conv" in str(t)]
        return []

    @staticmethod
    def _cache_num_bytes(pkv) -> int:
        """
        Rough size in bytes for cache tensors.
        """
        total = 0
        if isinstance(pkv, Lfm2HybridConvCache):
            for t in pkv.key_cache + pkv.value_cache + pkv.conv_cache:
                if torch.is_tensor(t):
                    total += t.numel() * t.element_size()
        return int(total)

    def _trim_lfm2_attention_cache(self, pkv: "Lfm2HybridConvCache", target_len: int) -> None:
        """
        Trim attention KV cache seq dimension to target_len in-place.
        """
        if not isinstance(pkv, Lfm2HybridConvCache):
            return
        target_len = int(target_len)
        for i in range(len(pkv.key_cache)):
            k = pkv.key_cache[i]
            v = pkv.value_cache[i]
            if not torch.is_tensor(k) or k.numel() == 0:
                continue
            if k.dim() != 4:
                continue
            if k.size(2) > target_len:
                pkv.key_cache[i] = k[:, :, :target_len, :].contiguous()
            if torch.is_tensor(v) and v.numel() > 0 and v.dim() == 4 and v.size(2) > target_len:
                pkv.value_cache[i] = v[:, :, :target_len, :].contiguous()


    @staticmethod
    def _normalize_position_ids(position_ids, input_ids):
        if position_ids is None:
            return None
        if position_ids.dim() == 1:
            position_ids = position_ids.unsqueeze(0)
        if input_ids is not None and position_ids.size(0) != input_ids.size(0):
            position_ids = position_ids.expand(input_ids.size(0), -1)
        position_ids = position_ids.to(device=input_ids.device).long()
        return position_ids

    def _infer_medusa_layout_from_state(self, sd: Dict[str, torch.Tensor]) -> Tuple[int, int]:
        """
        Infer (num_heads, num_layers) from checkpoint keys.
        """
        head_ids: set[int] = set()
        resblock_ids: dict[int, set[int]] = {}
        linear_ids: dict[int, set[int]] = {}
        for k in sd.keys():
            parts = k.split(".")
            if parts[0] == "medusa_head":
                parts = parts[1:]
            if len(parts) < 3:
                continue
            try:
                h = int(parts[0])
                l = int(parts[1])
            except ValueError:
                continue
            head_ids.add(h)
            resblock_ids.setdefault(h, set())
            linear_ids.setdefault(h, set())
            if "linear" in parts[2:]:
                resblock_ids[h].add(l)
            else:
                linear_ids[h].add(l)
        if not head_ids:
            return int(getattr(self, "medusa_num_heads", 2)), int(getattr(self, "medusa_num_layers", 1))
        inferred_layers: list[int] = []
        for h in sorted(head_ids):
            if resblock_ids.get(h):
                inferred_layers.append(max(resblock_ids[h]) + 1)
            elif linear_ids.get(h):
                inferred_layers.append(max(linear_ids[h]))
        num_layers = max(inferred_layers) if inferred_layers else int(getattr(self, "medusa_num_layers", 1))
        num_heads = max(head_ids) + 1
        return num_heads, num_layers

    def _rebuild_medusa_heads(self, num_heads: int, num_layers: int) -> None:
        hidden = self.config.hidden_size
        self.medusa_num_heads = int(num_heads)
        self.medusa_num_layers = int(num_layers)
        self.medusa_head = nn.ModuleList(
            [
                nn.Sequential(
                    *[ResBlock(hidden) for _ in range(self.medusa_num_layers)],
                    nn.Linear(hidden, hidden, bias=False),
                )
                for _ in range(self.medusa_num_heads)
            ]
        )
        for head in self.medusa_head:
            last = head[-1]
            nn.init.eye_(last.weight)
            last.weight.data += 1e-3 * torch.randn_like(last.weight)
        try:
            ref = self.lm_head.weight
            self.medusa_head.to(device=ref.device, dtype=ref.dtype)
        except Exception:
            pass

    def load_medusa_heads(self, medusa_head_path: str, strict: bool = False):
        """
        Loads only medusa_head weights from a safetensors file.
        Rebuilds heads if checkpoint layout differs.
        """
        sd = safe_load_file(medusa_head_path)
        medusa_sd = {k: v for k, v in sd.items() if k.startswith("medusa_head.")}
        if len(medusa_sd) == 0:
            medusa_sd = sd

        num_heads, num_layers = self._infer_medusa_layout_from_state(medusa_sd)
        if num_heads != getattr(self, "medusa_num_heads", None) or num_layers != getattr(self, "medusa_num_layers", None):
            print(f"[load_medusa_heads] rebuilding heads: heads={num_heads} layers={num_layers}")
            self._rebuild_medusa_heads(num_heads=num_heads, num_layers=num_layers)

        if any(k.startswith("medusa_head.") for k in medusa_sd.keys()):
            remapped = {k[len("medusa_head."):]: v for k, v in medusa_sd.items() if k.startswith("medusa_head.")}
        else:
            remapped = medusa_sd

        missing, unexpected = self.medusa_head.load_state_dict(remapped, strict=strict)
        print("[load_medusa_heads] missing:", missing)
        print("[load_medusa_heads] unexpected:", unexpected)

    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        past_key_values=None,
        position_ids=None,
        use_cache=True,
        output_hidden_states=True,
        medusa_forward=False,
        return_dict=True,
        **kwargs,
    ):
        position_ids = self._normalize_position_ids(position_ids, input_ids)

        if not medusa_forward:
            return super().forward(
                input_ids=input_ids,
                attention_mask=attention_mask,
                past_key_values=past_key_values,
                position_ids=position_ids,
                use_cache=use_cache,
                output_hidden_states=output_hidden_states,
                return_dict=return_dict,
                **kwargs,
            )

        outputs = super().forward(
            input_ids=input_ids,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            position_ids=position_ids,
            use_cache=use_cache,
            output_hidden_states=True,
            return_dict=True,
            **kwargs,
        )

        logits = outputs.logits                 # [B,T,V]
        hs = outputs.hidden_states[-1]          # [B,T,H]

        head_h = torch.stack([head(hs) for head in self.medusa_head], dim=0)  # [H,B,T,H]
        W = self.lm_head.weight
        medusa_logits = F.linear(head_h, W)     # [H,B,T,V]
        return medusa_logits, outputs, logits

    def _prefill(self, input_ids):
        """
        One forward pass on prompt. Returns:
          logits_last:        [1,1,V]
          medusa_logits_last: [H,1,1,V]
          pkv
        """
        device = input_ids.device
        attn_mask = torch.ones_like(input_ids, dtype=torch.long, device=device)

        medusa_logits, outputs, logits = self(
            input_ids=input_ids,
            attention_mask=attn_mask,
            past_key_values=None,
            use_cache=True,
            medusa_forward=True,
            return_dict=True,
        )

        logits_last = logits[:, -1:, :].contiguous()                   # [1,1,V]
        medusa_last = medusa_logits[:, :, -1:, :].contiguous()         # [H,1,1,V]
        self._last_pkv = outputs.past_key_values
        return medusa_last, logits_last, outputs.past_key_values

    @torch.inference_mode()
    def _verify_candidates_slow(self, prefix_len, candidates, past_key_values):
        device = candidates.device
        X, L = candidates.shape
        logits_list = []

        full_attn = torch.ones((1, prefix_len + L), dtype=torch.long, device=device)
        cache_pos = torch.arange(prefix_len, prefix_len + L, device=device)

        for x in range(X):
            seq = candidates[x].view(1, -1)  # [1,L]
            pos = torch.arange(prefix_len, prefix_len + L, device=device).view(1, -1)

            pkv_local = self._clone_lfm2_cache_1(past_key_values)  # fresh copy

            out = super(MedusaLfm2Model, self).forward(
                input_ids=seq,
                attention_mask=full_attn,
                past_key_values=pkv_local,
                position_ids=pos,
                cache_position=cache_pos,
                use_cache=True,
                output_hidden_states=False,
                return_dict=True,
            )
            logits_list.append(out.logits[0])

        return torch.stack(logits_list, dim=0)  # [X,L,V]


    @torch.inference_mode()
    def _verify_candidates_slow_with_cache(self, prefix_len, candidates, past_key_values, return_medusa_logits: bool = False):
        """
        Slow verification that also returns per-candidate caches.
        Returns:
            logits: [X, L, V]
            caches: list of past_key_values (len X)
            medusa_logits: [H, X, L, V] (optional)
        """
        device = candidates.device
        X, L = candidates.shape
        logits_list = []
        cache_list = []
        medusa_list = []

        full_attn = torch.ones((1, prefix_len + L), dtype=torch.long, device=device)
        cache_pos = torch.arange(prefix_len, prefix_len + L, device=device)

        for x in range(X):
            seq = candidates[x].view(1, -1)  # [1,L]
            pos = torch.arange(prefix_len, prefix_len + L, device=device).view(1, -1)

            pkv_local = self._clone_lfm2_cache_1(past_key_values)  # fresh copy

            if return_medusa_logits:
                medusa_logits, out, logits = self(
                    input_ids=seq,
                    attention_mask=full_attn,
                    past_key_values=pkv_local,
                    position_ids=pos,
                    cache_position=cache_pos,
                    use_cache=True,
                    output_hidden_states=True,
                    medusa_forward=True,
                    return_dict=True,
                )
                logits_list.append(logits[0])
                cache_list.append(out.past_key_values)
                medusa_list.append(medusa_logits[:, 0])
            else:
                out = super(MedusaLfm2Model, self).forward(
                    input_ids=seq,
                    attention_mask=full_attn,
                    past_key_values=pkv_local,
                    position_ids=pos,
                    cache_position=cache_pos,
                    use_cache=True,
                    output_hidden_states=False,
                    return_dict=True,
                )
                logits_list.append(out.logits[0])
                cache_list.append(out.past_key_values)

        logits_tree = torch.stack(logits_list, dim=0)
        if return_medusa_logits:
            medusa_tree = torch.stack(medusa_list, dim=1)  # [H,X,L,V]
            return logits_tree, cache_list, medusa_tree
        return logits_tree, cache_list  # [X,L,V], list

    @torch.inference_mode()
    def _verify_candidates_slow_with_hidden_states(self, prefix_len, candidates, past_key_values):
        """
        Slow verification that returns per-candidate hidden states (for diagnostics).
        Returns:
            logits: [X, L, V]
            hidden_states: list of tuples (len X), each tuple len = num_layers+1, each tensor [1, L, H]
        """
        device = candidates.device
        X, L = candidates.shape
        logits_list = []
        hs_list = []

        full_attn = torch.ones((1, prefix_len + L), dtype=torch.long, device=device)
        cache_pos = torch.arange(prefix_len, prefix_len + L, device=device)

        for x in range(X):
            seq = candidates[x].view(1, -1)  # [1,L]
            pos = torch.arange(prefix_len, prefix_len + L, device=device).view(1, -1)

            pkv_local = self._clone_lfm2_cache_1(past_key_values)  # fresh copy

            out = super(MedusaLfm2Model, self).forward(
                input_ids=seq,
                attention_mask=full_attn,
                past_key_values=pkv_local,
                position_ids=pos,
                cache_position=cache_pos,
                use_cache=True,
                output_hidden_states=True,
                return_dict=True,
            )
            logits_list.append(out.logits[0])
            hs_list.append(out.hidden_states)

        logits_tree = torch.stack(logits_list, dim=0)
        return logits_tree, hs_list




    @torch.inference_mode()
    def _verify_candidates_batched(
        self,
        prefix_len: int,
        candidates: torch.Tensor,      # [X, L]
        past_key_values,
        return_cache: bool = False,
        return_medusa_logits: bool = False,
        return_hidden_states: bool = False,
    ):
        """
        Fast verification in ONE forward pass.
        Returns logits and optionally cache + medusa logits.
        """
        device = candidates.device
        X, L = candidates.shape

        pos = torch.arange(prefix_len, prefix_len + L, device=device).view(1, -1).expand(X, -1)
        attn = torch.ones((X, prefix_len + L), dtype=torch.long, device=device)
        cache_pos = torch.arange(prefix_len, prefix_len + L, device=device)

        pkv = past_key_values
        if isinstance(pkv, Lfm2HybridConvCache):
            pkv_rep = self._repeat_lfm2_cache(pkv, X)
        elif isinstance(pkv, (tuple, list)):
            pkv_rep = self._repeat_past_key_values_legacy(pkv, X)
        elif hasattr(pkv, "batch_repeat_interleave"):
            pkv_rep = pkv.batch_repeat_interleave(X)
        else:
            raise TypeError(
                f"Unsupported past_key_values type for batched verify: {type(pkv)}.\n"
                f"Add a repetition rule for this cache class."
            )

        if return_medusa_logits:
            medusa_logits, outputs, logits = self(
                input_ids=candidates,
                attention_mask=attn,
                past_key_values=pkv_rep,
                position_ids=pos,
                cache_position=cache_pos,
                use_cache=True,
                output_hidden_states=True,
                medusa_forward=True,
                return_dict=True,
            )
            if return_cache:
                return logits, outputs.past_key_values, medusa_logits
            return logits, None, medusa_logits
        else:
            out = super(MedusaLfm2Model, self).forward(
                input_ids=candidates,
                attention_mask=attn,
                past_key_values=pkv_rep,
                position_ids=pos,
                cache_position=cache_pos,
                use_cache=True,
                output_hidden_states=bool(return_hidden_states),
                return_dict=True,
            )
            if return_cache:
                if return_hidden_states:
                    return out.logits, out.past_key_values, out.hidden_states
                return out.logits, out.past_key_values
            if return_hidden_states:
                return out.logits, None, out.hidden_states
            return out.logits

    @staticmethod
    def _repeat_past_key_values_legacy(pkv, X: int):
        """
        Repeat a legacy-style pkv (tuple/list of layers, each layer=(k,v,...)) along batch dimension.
        """
        out = []
        for layer in pkv:
            layer_out = []
            for t in layer:
                if torch.is_tensor(t):
                    reps = [X] + [1] * (t.dim() - 1)
                    layer_out.append(t.repeat(*reps))
                else:
                    layer_out.append(t)
            out.append(tuple(layer_out))
        return tuple(out)




    @torch.inference_mode()
    def medusa_generate(
        self,
        input_ids: torch.Tensor,
        medusa_choices: List[List[int]],
        temperature: float = 0.0,
        posterior_threshold: float = 0.09,
        posterior_alpha: float = 0.3,
        top_p: float = 0.8,
        sampling: str = "typical",
        fast: bool = True,
        max_steps: int = 128,
        max_new_tokens: Optional[int] = 64,
        eos_token_id: Optional[int] = None,
        debug: bool = False,
        cache_strategy: str = "replay",
        return_stats: bool = False,
        verify_mode: str = "batched",
        replay_mode: str = "chunk",
        single_pass_cache: bool = True,
        debug_diffs: bool = False,
        gate_enable: bool = False,
        gate_top1: float = 0.0,
        gate_entropy: float = 1e9,
        gate_skip_medusa: bool = False,
    ) -> torch.Tensor:
        """
        Medusa generation with configurable verification and replay.
        """
        assert input_ids.dim() == 2 and input_ids.size(0) == 1, "Batch size must be 1."
        device = input_ids.device
        if cache_strategy not in {"replay", "probe_branch_cache"}:
            raise ValueError(f"Unsupported cache_strategy={cache_strategy}")
        if verify_mode not in {"batched", "slow"}:
            raise ValueError(f"Unsupported verify_mode={verify_mode}")
        if replay_mode not in {"chunk", "token"}:
            raise ValueError(f"Unsupported replay_mode={replay_mode}")
        if single_pass_cache:
            if verify_mode not in {"batched", "slow"}:
                raise ValueError("single_pass_cache requires verify_mode in {'batched','slow'}")
            if cache_strategy != "probe_branch_cache":
                raise ValueError("single_pass_cache requires cache_strategy='probe_branch_cache'")

        if eos_token_id is None:
            eos_token_id = getattr(self.config, "eos_token_id", None)

        prompt_len = int(input_ids.shape[1])
        input_ids = input_ids.clone()

        # Validate medusa choices against model head count and TOPK.
        _validate_medusa_choices(medusa_choices, num_heads=self.medusa_num_heads, topk=TOPK)

        buffers = generate_medusa_buffers(medusa_choices, device=device)
        depth1_choices = [c for c in medusa_choices if len(c) == 1]
        buffers_depth1 = None
        if depth1_choices:
            _validate_medusa_choices(depth1_choices, num_heads=self.medusa_num_heads, topk=TOPK)
            buffers_depth1 = generate_medusa_buffers(depth1_choices, device=device)
        t0_prefill = time.perf_counter()
        medusa_logits, logits, pkv = self._prefill(input_ids)
        t1_prefill = time.perf_counter()
        print(type(pkv))
        if debug:
            print(f"[debug] prompt_len={prompt_len} input_ids shape={tuple(input_ids.shape)}")
            for k, v in buffers.items():
                _print_tensor(f"buffers[{k}]", v)
            _print_tensor("logits", logits)
            _print_tensor("medusa_logits", medusa_logits)
            _print_cache_summary(pkv, tag="prefill cache", max_layers=3)

        stats: Dict[str, Any] | None = None
        if return_stats:
            stats = {
                "steps": 0,
                "accepted_lengths": [],
                "candidates_X": [],
                "candidates_L": [],
                "gate_used_depth1": [],
                "gate_avg_top1": [],
                "gate_avg_entropy": [],
                "t_verify_s": 0.0,
                "t_replay_s": 0.0,
                "t_prefill_s": float(t1_prefill - t0_prefill),
                "t_draft_s": 0.0,
                "t_select_s": 0.0,
                "cache_bytes_batched": [],
                "cache_bytes_best_row": [],
            }

        steps = 0
        while steps < int(max_steps):
            steps += 1
            if max_new_tokens is not None:
                gen_so_far = int(input_ids.shape[1] - prompt_len)
                if gen_so_far >= int(max_new_tokens):
                    break

            prefix_len = int(input_ids.shape[1])

            t0_draft = time.perf_counter()
            use_depth1 = False
            skip_medusa = False
            avg_top1 = None
            avg_entropy = None
            if gate_enable:
                # medusa_logits: [H,1,1,V] or [1,H,1,V]
                ml = medusa_logits
                if ml.dim() == 4 and ml.shape[0] != self.medusa_num_heads:
                    # assume [B,H,T,V]
                    ml = ml.permute(1, 0, 2, 3).contiguous()
                if ml.dim() == 4 and ml.shape[0] == self.medusa_num_heads:
                    head_logits = ml[:, 0, 0, :]  # [H, V]
                    probs = torch.softmax(head_logits.float(), dim=-1)
                    top1 = probs.max(dim=-1).values
                    entropy = -(probs * (probs.clamp_min(1e-12).log())).sum(dim=-1)
                    avg_top1 = float(top1.mean().item())
                    avg_entropy = float(entropy.mean().item())
                    if (avg_top1 < gate_top1) or (avg_entropy > gate_entropy):
                        if gate_skip_medusa:
                            skip_medusa = True
                        else:
                            use_depth1 = True if buffers_depth1 is not None else False

            if skip_medusa:
                tok = base_next.view(1, 1)
                input_ids = torch.cat([input_ids, tok], dim=-1)
                prefix_len = int(input_ids.shape[1])
                # advance cache/logits with one greedy token
                attn_mask = torch.ones((1, prefix_len), dtype=torch.long, device=device)
                pos = torch.tensor([[prefix_len - 1]], device=device, dtype=torch.long)
                medusa_logits_step, outputs_step, logits_step = self(
                    input_ids=tok,
                    attention_mask=attn_mask,
                    past_key_values=pkv,
                    position_ids=pos,
                    cache_position=pos.view(-1),
                    use_cache=True,
                    medusa_forward=True,
                    return_dict=True,
                )
                pkv = outputs_step.past_key_values
                logits = logits_step[:, -1:, :].contiguous()
                medusa_logits = medusa_logits_step[:, :, -1:, :].contiguous()
                if stats is not None:
                    stats["steps"] = int(steps)
                    stats["accepted_lengths"].append(1)
                    stats["candidates_X"].append(0)
                    stats["candidates_L"].append(0)
                    stats["gate_used_depth1"].append(int(1))
                    stats["gate_avg_top1"].append(avg_top1)
                    stats["gate_avg_entropy"].append(avg_entropy)
                if debug:
                    print(f"[gate] skip medusa at step {steps} (avg_top1={avg_top1:.4f}, avg_entropy={avg_entropy:.4f})")
                continue

            buffers_used = buffers_depth1 if use_depth1 and buffers_depth1 is not None else buffers

            candidates, tree_candidates = generate_candidates(
                medusa_logits=medusa_logits,
                logits=logits,
                tree_indices=buffers_used["tree_indices"],
                retrieve_indices=buffers_used["retrieve_indices"],
                temperature=temperature,
                posterior_threshold=posterior_threshold,
                posterior_alpha=posterior_alpha,
                top_p=top_p,
                sampling=sampling,
                fast=fast,
            )
            t1_draft = time.perf_counter()
            if stats is not None:
                stats["t_draft_s"] += float(t1_draft - t0_draft)
                stats["gate_used_depth1"].append(int(1 if use_depth1 else 0))
                stats["gate_avg_top1"].append(avg_top1)
                stats["gate_avg_entropy"].append(avg_entropy)
            X, L = candidates.shape
            if debug:
                print(f"[debug] candidates: X={X} L={L}")
                print(f"[debug] candidates[0][:8]={candidates[0, : min(8, L)].tolist()}")

            base_next = torch.argmax(logits[0, 0, :], dim=-1)
            candidates[:, 0] = base_next

            pkv_batched = None
            medusa_logits_tree = None
            t0_verify = time.perf_counter()
            if verify_mode == "slow":
                if cache_strategy == "probe_branch_cache" and single_pass_cache:
                    logits_tree, caches_slow, medusa_logits_tree = self._verify_candidates_slow_with_cache(
                        prefix_len, candidates, pkv, return_medusa_logits=True
                    )
                else:
                    logits_tree = self._verify_candidates_slow(prefix_len, candidates, pkv)
            else:
                if cache_strategy == "probe_branch_cache":
                    logits_tree, pkv_batched, medusa_logits_tree = self._verify_candidates_batched(
                        prefix_len, candidates, pkv, return_cache=True, return_medusa_logits=True
                    )
                else:
                    logits_tree = self._verify_candidates_batched(prefix_len, candidates, pkv)
            t1_verify = time.perf_counter()
            if stats is not None:
                stats["t_verify_s"] += float(t1_verify - t0_verify)
            if debug and steps == 1:
                _print_tensor("logits_tree", logits_tree)
                if pkv_batched is not None:
                    _print_cache_summary(pkv_batched, tag="batched verify cache", max_layers=2)
            if debug_diffs and verify_mode == "batched":
                # Compare batched verifier logits to slow verifier logits for this step.
                t0_diff = time.perf_counter()
                logits_tree_slow = self._verify_candidates_slow(prefix_len, candidates, pkv)
                diff = (logits_tree - logits_tree_slow).abs()
                max_diff = float(diff.max().item())
                mean_diff = float(diff.mean().item())
                argmax_idx = int(diff.view(-1).argmax().item())
                Xd, Ld, Vd = diff.shape
                x = argmax_idx // (Ld * Vd)
                rem = argmax_idx % (Ld * Vd)
                l = rem // Vd
                v = rem % Vd
                print(
                    f"[debug_diffs step {steps}] max={max_diff:.6f} mean={mean_diff:.6f} "
                    f"at x={x} l={l} v={v}"
                )
                t1_diff = time.perf_counter()
                if stats is not None:
                    stats.setdefault("t_debug_diff_s", 0.0)
                    stats["t_debug_diff_s"] += float(t1_diff - t0_diff)

            t0_select = time.perf_counter()
            best_idx, accept_len = evaluate_posterior(
                logits=logits_tree,
                candidates=candidates,
                temperature=temperature,
                posterior_threshold=posterior_threshold,
                posterior_alpha=posterior_alpha,
                top_p=top_p,
                sampling=sampling,
                fast=fast,
            )
            t1_select = time.perf_counter()
            if stats is not None:
                stats["t_select_s"] += float(t1_select - t0_select)

            accepted_now = int(accept_len + 1)
            accepted = candidates[best_idx, :accepted_now].contiguous()

            if eos_token_id is not None:
                eos_hits = (accepted == int(eos_token_id)).nonzero(as_tuple=False)
                if eos_hits.numel() > 0:
                    cut = int(eos_hits[0].item()) + 1
                    accepted = accepted[:cut]
                    accepted_now = int(accepted.numel())

            if cache_strategy == "probe_branch_cache" and pkv_batched is not None and isinstance(pkv_batched, Lfm2HybridConvCache):
                try:
                    bytes_batched = self._cache_num_bytes(pkv_batched)
                    pkv_best = self._select_lfm2_cache_row(pkv_batched, int(best_idx))
                    self._trim_lfm2_attention_cache(pkv_best, prefix_len + accepted_now)
                    bytes_best = self._cache_num_bytes(pkv_best)
                    if stats is not None:
                        stats["cache_bytes_batched"].append(int(bytes_batched))
                        stats["cache_bytes_best_row"].append(int(bytes_best))
                except Exception as exc:
                    if debug:
                        print(f"[probe_branch_cache] cache probe failed: {exc}")

            if stats is not None:
                stats["steps"] = int(steps)
                stats["accepted_lengths"].append(int(accepted_now))
                stats["candidates_X"].append(int(X))
                stats["candidates_L"].append(int(L))

            input_ids = torch.cat([input_ids, accepted.view(1, -1)], dim=-1)

            if single_pass_cache:
                if verify_mode == "slow" and cache_strategy == "probe_branch_cache":
                    pkv = caches_slow[int(best_idx)]
                    if accepted_now < L and hasattr(pkv, "_conv_cache_steps") and pkv._conv_cache_steps is not None:
                        for li, step_cache in enumerate(pkv._conv_cache_steps):
                            if step_cache is None:
                                continue
                            if step_cache.dim() == 4:
                                step_cache = step_cache[0]
                            if step_cache.size(0) <= accepted_now - 1:
                                continue
                            sel = step_cache[accepted_now - 1]
                            pkv.conv_cache[li] = sel.unsqueeze(0).to(
                                device=pkv.conv_cache[li].device, dtype=pkv.conv_cache[li].dtype
                            )
                    self._trim_lfm2_attention_cache(pkv, prefix_len + accepted_now)
                    logits = logits_tree[best_idx : best_idx + 1, accept_len : accept_len + 1, :].contiguous()
                    if medusa_logits_tree is not None:
                        medusa_logits = medusa_logits_tree[:, best_idx : best_idx + 1, accept_len : accept_len + 1, :].contiguous()
                    else:
                        tok = accepted[-1].view(1, 1)
                        abs_pos = prefix_len + accepted_now - 1
                        attn_mask = torch.ones((1, abs_pos + 1), dtype=torch.long, device=device)
                        pos = torch.tensor([[abs_pos]], device=device, dtype=torch.long)
                        medusa_logits_step, outputs_step, logits_step = self(
                            input_ids=tok,
                            attention_mask=attn_mask,
                            past_key_values=pkv,
                            position_ids=pos,
                            cache_position=pos.view(-1),
                            use_cache=True,
                            medusa_forward=True,
                            return_dict=True,
                        )
                        pkv = outputs_step.past_key_values
                        logits = logits_step[:, -1:, :].contiguous()
                        medusa_logits = medusa_logits_step[:, :, -1:, :].contiguous()
                else:
                    use_steps = False
                    steps_len = None
                    if isinstance(pkv_batched, Lfm2HybridConvCache) and hasattr(pkv_batched, "_conv_cache_steps"):
                        use_steps = pkv_batched._conv_cache_steps is not None
                        steps_len = getattr(pkv_batched, "_conv_cache_steps_len", None)
                    if use_steps and steps_len is not None and steps_len < accepted_now:
                        use_steps = False
                    if accepted_now < L and not use_steps:
                        if debug:
                            print(f"[single_pass_cache] accept_len {accepted_now} < L {L}: replaying accepted tokens")
                        t_replay0 = time.perf_counter()
                        attn_mask = torch.ones((1, prefix_len + accepted_now), dtype=torch.long, device=device)
                        pos = torch.arange(prefix_len, prefix_len + accepted_now, device=device).view(1, -1)
                        medusa_logits_step, outputs_step, logits_step = self(
                            input_ids=accepted.view(1, -1),
                            attention_mask=attn_mask,
                            past_key_values=pkv,
                            position_ids=pos,
                            cache_position=pos.view(-1),
                            use_cache=True,
                            medusa_forward=True,
                            return_dict=True,
                        )
                        pkv = outputs_step.past_key_values
                        logits = logits_step[:, -1:, :].contiguous()
                        medusa_logits = medusa_logits_step[:, :, -1:, :].contiguous()
                        t_replay1 = time.perf_counter()
                        if stats is not None:
                            stats["t_replay_s"] += float(t_replay1 - t_replay0)
                    else:
                        if not isinstance(pkv_batched, Lfm2HybridConvCache):
                            raise RuntimeError("single_pass_cache: pkv_batched missing or wrong type")
                        pkv = self._select_lfm2_cache_row(pkv_batched, int(best_idx))
                        if accepted_now < L and use_steps:
                            for li, step_cache in enumerate(pkv_batched._conv_cache_steps):
                                if step_cache is None:
                                    continue
                                sel = step_cache[int(best_idx), accepted_now - 1]
                                pkv.conv_cache[li] = sel.unsqueeze(0).to(
                                    device=pkv.conv_cache[li].device, dtype=pkv.conv_cache[li].dtype
                                )
                        self._trim_lfm2_attention_cache(pkv, prefix_len + accepted_now)
                        logits = logits_tree[best_idx : best_idx + 1, accept_len : accept_len + 1, :].contiguous()
                        if medusa_logits_tree is not None:
                            medusa_logits = medusa_logits_tree[:, best_idx : best_idx + 1, accept_len : accept_len + 1, :].contiguous()
                        else:
                            tok = accepted[-1].view(1, 1)
                            abs_pos = prefix_len + accepted_now - 1
                            attn_mask = torch.ones((1, abs_pos + 1), dtype=torch.long, device=device)
                            pos = torch.tensor([[abs_pos]], device=device, dtype=torch.long)
                            medusa_logits_step, outputs_step, logits_step = self(
                                input_ids=tok,
                                attention_mask=attn_mask,
                                past_key_values=pkv,
                                position_ids=pos,
                                cache_position=pos.view(-1),
                                use_cache=True,
                                medusa_forward=True,
                                return_dict=True,
                            )
                            pkv = outputs_step.past_key_values
                            logits = logits_step[:, -1:, :].contiguous()
                            medusa_logits = medusa_logits_step[:, :, -1:, :].contiguous()
            else:
                t0_replay = time.perf_counter()
                if accepted_now > 0:
                    if replay_mode == "chunk":
                        attn_mask = torch.ones((1, prefix_len + accepted_now), dtype=torch.long, device=device)
                        pos = torch.arange(prefix_len, prefix_len + accepted_now, device=device).view(1, -1)
                        medusa_logits_step, outputs_step, logits_step = self(
                            input_ids=accepted.view(1, -1),
                            attention_mask=attn_mask,
                            past_key_values=pkv,
                            position_ids=pos,
                            cache_position=pos.view(-1),
                            use_cache=True,
                            medusa_forward=True,
                            return_dict=True,
                        )
                        pkv = outputs_step.past_key_values
                        logits = logits_step[:, -1:, :].contiguous()
                        medusa_logits = medusa_logits_step[:, :, -1:, :].contiguous()
                    else:
                        for i in range(int(accepted_now)):
                            tok = accepted[i].view(1, 1)
                            abs_pos = prefix_len + i
                            attn_mask = torch.ones((1, abs_pos + 1), dtype=torch.long, device=device)
                            pos = torch.tensor([[abs_pos]], device=device, dtype=torch.long)
                            medusa_logits_step, outputs_step, logits_step = self(
                                input_ids=tok,
                                attention_mask=attn_mask,
                                past_key_values=pkv,
                                position_ids=pos,
                                cache_position=pos.view(-1),
                                use_cache=True,
                                medusa_forward=True,
                                return_dict=True,
                            )
                            pkv = outputs_step.past_key_values
                            logits = logits_step[:, -1:, :].contiguous()
                            medusa_logits = medusa_logits_step[:, :, -1:, :].contiguous()

                t1_replay = time.perf_counter()
                if stats is not None:
                    stats["t_replay_s"] += float(t1_replay - t0_replay)

            if debug:
                print(f"[step {steps}] best={best_idx} accept={accepted_now} total_len={input_ids.shape[1]}")

            if eos_token_id is not None and accepted_now > 0 and int(accepted[-1].item()) == int(eos_token_id):
                break

        if stats is not None:
            accepted_total = int(sum(stats["accepted_lengths"]))
            steps_total = int(stats["steps"])
            stats["accepted_total"] = accepted_total
            stats["avg_accept_len"] = float(accepted_total / max(steps_total, 1))
            stats["avg_X"] = float(sum(stats["candidates_X"]) / max(steps_total, 1))
            stats["avg_L"] = float(sum(stats["candidates_L"]) / max(steps_total, 1))
            if stats["cache_bytes_batched"]:
                stats["avg_cache_batched_mb"] = float(
                    sum(stats["cache_bytes_batched"]) / max(len(stats["cache_bytes_batched"]), 1) / (1024 * 1024)
                )
                stats["avg_cache_best_row_mb"] = float(
                    sum(stats["cache_bytes_best_row"]) / max(len(stats["cache_bytes_best_row"]), 1) / (1024 * 1024)
                )
            return input_ids, stats
        return input_ids

def check_verify_batched_matches_slow(model, tokenizer, prompt, device):
    print("\n[CHECK] batched verification matches slow verification")

    choices = [[0], [1], [2]]
    _validate_medusa_choices(choices, num_heads=model.medusa_num_heads, topk=TOPK)
    buf = generate_medusa_buffers(choices, device=device)

    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    input_ids = inputs["input_ids"]
    print(f"  - prompt: {prompt!r}")
    _print_tensor("input_ids", input_ids)

    medusa_last, logits_last, pkv = model._prefill(input_ids)
    _print_cache_summary(pkv, tag="prefill cache", max_layers=3)

    cart, _ = generate_candidates(
        medusa_logits=medusa_last,
        logits=logits_last,
        tree_indices=buf["tree_indices"],
        retrieve_indices=buf["retrieve_indices"],
        temperature=0.0,
        fast=True,
    )

    prefix_len = int(input_ids.shape[1])

    slow = model._verify_candidates_slow(prefix_len, cart, pkv)         # [X,L,V]
    batched = model._verify_candidates_batched(prefix_len, cart, pkv)   # [X,L,V]

    max_diff = (slow - batched).abs().max().item()
    print("max |slow-batched| =", max_diff)
    if max_diff < 1e-2:
        print("✅ Batched verifier matches slow verifier.")
    else:
        print("⚠️  Batched verifier differs from slow verifier for LFM2.")
        print("    This suggests the batched cache path is not equivalent.")
        print("    Proceeding with slow verification for correctness.")
    return max_diff


def check_verify_compare(model, tokenizer, prompt, device):
    """
    Compare batched vs slow verification with timing and diff stats.
    """
    print("\n[CHECK] batched vs slow verification (timed)")
    choices = get_medusa_choices(
        getattr(model, "_medusa_choices_preset", "small"),
        getattr(model, "_medusa_choices_custom_path", None),
    )
    _validate_medusa_choices(choices, num_heads=model.medusa_num_heads, topk=TOPK)
    buf = generate_medusa_buffers(choices, device=device)

    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    input_ids = inputs["input_ids"]
    print(f"  - prompt: {prompt!r}")
    _print_tensor("input_ids", input_ids)

    medusa_last, logits_last, pkv = model._prefill(input_ids)
    _print_cache_summary(pkv, tag="prefill cache", max_layers=3)

    cart, _ = generate_candidates(
        medusa_logits=medusa_last,
        logits=logits_last,
        tree_indices=buf["tree_indices"],
        retrieve_indices=buf["retrieve_indices"],
        temperature=0.0,
        fast=True,
    )
    prefix_len = int(input_ids.shape[1])

    t0 = time.perf_counter()
    slow = model._verify_candidates_slow(prefix_len, cart, pkv)
    t1 = time.perf_counter()
    batched = model._verify_candidates_batched(prefix_len, cart, pkv)
    t2 = time.perf_counter()

    diff = (slow - batched).abs()
    print(f"  - slow time (s):   {t1 - t0:.4f}")
    print(f"  - batch time (s):  {t2 - t1:.4f}")
    print(f"  - max |slow-batch| = {float(diff.max().item()):.6f}")
    print(f"  - mean |slow-batch| = {float(diff.mean().item()):.6f}")

    # Compare chosen outputs for slow vs batched using the same posterior rule (greedy).
    best_s, acc_s = evaluate_posterior(
        logits=slow,
        candidates=cart,
        temperature=0.0,
        posterior_threshold=0.3,
        posterior_alpha=0.09,
        top_p=0.8,
        sampling="typical",
        fast=True,
    )
    best_b, acc_b = evaluate_posterior(
        logits=batched,
        candidates=cart,
        temperature=0.0,
        posterior_threshold=0.3,
        posterior_alpha=0.09,
        top_p=0.8,
        sampling="typical",
        fast=True,
    )
    accepted_s = cart[best_s, : acc_s + 1]
    accepted_b = cart[best_b, : acc_b + 1]
    print(f"  - slow best={best_s} accept={acc_s + 1} tokens={accepted_s.tolist()}")
    print(f"  - batch best={best_b} accept={acc_b + 1} tokens={accepted_b.tolist()}")
    print(f"  - slow text:  {tokenizer.decode(accepted_s, skip_special_tokens=True)!r}")
    print(f"  - batch text: {tokenizer.decode(accepted_b, skip_special_tokens=True)!r}")

    # Baseline greedy generate (longer length for easier comparison)
    try:
        baseline_len = max(int(cart.shape[1]) * 2, 64)
        t0g = time.perf_counter()
        gen = model.generate(
            input_ids=input_ids,
            max_new_tokens=int(baseline_len),
            do_sample=False,
            use_cache=True,
        )
        t1g = time.perf_counter()
        gen_new = gen[0, input_ids.shape[1] :]
        print(f"  - baseline greedy time (s): {t1g - t0g:.4f}")
        if t1g > t0g:
            print(f"  - baseline greedy tokens/s: {gen_new.numel() / (t1g - t0g):.2f}")
        print(f"  - baseline greedy (len={gen_new.numel()}): {tokenizer.decode(gen_new, skip_special_tokens=True)!r}")
    except Exception as e:
        print(f"  - baseline greedy failed: {type(e).__name__}: {e}")

    # Medusa generate comparison (slow vs batched verify) for longer output
    try:
        gen_len = 64
        _reset_conv_patch_timing(model)
        t0s = time.perf_counter()
        out_s, stats_s = model.medusa_generate(
            input_ids=input_ids,
            medusa_choices=choices,
            temperature=0.0,
            max_new_tokens=gen_len,
            verify_mode="slow",
            cache_strategy="replay",
            single_pass_cache=False,
            return_stats=True,
            gate_enable=getattr(model, "_gate_enable", False),
            gate_top1=getattr(model, "_gate_top1", 0.0),
            gate_entropy=getattr(model, "_gate_entropy", 1e9),
            gate_skip_medusa=getattr(model, "_gate_skip_medusa", False),
        )
        t1s = time.perf_counter()
        _print_conv_patch_timing(model, label="medusa slow")
        _reset_conv_patch_timing(model)
        t0b = time.perf_counter()
        out_b, stats_b = model.medusa_generate(
            input_ids=input_ids,
            medusa_choices=choices,
            temperature=0.0,
            max_new_tokens=gen_len,
            verify_mode="batched",
            cache_strategy="replay",
            single_pass_cache=False,
            return_stats=True,
            gate_enable=getattr(model, "_gate_enable", False),
            gate_top1=getattr(model, "_gate_top1", 0.0),
            gate_entropy=getattr(model, "_gate_entropy", 1e9),
            gate_skip_medusa=getattr(model, "_gate_skip_medusa", False),
        )
        t1b = time.perf_counter()
        _print_conv_patch_timing(model, label="medusa batch")
        txt_s = tokenizer.decode(out_s[0, input_ids.shape[1] :], skip_special_tokens=True)
        txt_b = tokenizer.decode(out_b[0, input_ids.shape[1] :], skip_special_tokens=True)
        toks_s = int(out_s.shape[1] - input_ids.shape[1])
        toks_b = int(out_b.shape[1] - input_ids.shape[1])
        print(f"  - medusa slow time (s):   {t1s - t0s:.4f}")
        print(f"  - medusa batch time (s):  {t1b - t0b:.4f}")
        if t1s > t0s:
            print(f"  - medusa slow tokens/s:   {toks_s / (t1s - t0s):.2f}")
        if t1b > t0b:
            print(f"  - medusa batch tokens/s:  {toks_b / (t1b - t0b):.2f}")
        print(f"  - medusa slow text:  {txt_s!r}")
        print(f"  - medusa batch text: {txt_b!r}")
        if stats_s is not None:
            print(
                f"  - medusa slow tokens: {stats_s.get('accepted_total', None)} "
                f"steps: {stats_s.get('steps', None)} avg_accept_len: {stats_s.get('avg_accept_len', None)}"
            )
            print(
                f"  - medusa slow timing (s): prefill={stats_s.get('t_prefill_s'):.4f} "
                f"draft={stats_s.get('t_draft_s'):.4f} verify={stats_s.get('t_verify_s'):.4f} "
                f"select={stats_s.get('t_select_s'):.4f} replay={stats_s.get('t_replay_s'):.4f}"
            )
            if stats_s.get("accepted_lengths") is not None:
                print(f"  - medusa slow accepted_lengths: {stats_s.get('accepted_lengths')}")
            if stats_s.get("gate_used_depth1") is not None:
                used = [int(x) for x in stats_s.get("gate_used_depth1") if x is not None]
                if len(used) > 0:
                    frac = 100.0 * sum(used) / max(len(used), 1)
                    print(f"  - medusa slow gate depth1 ratio: {frac:.1f}% ({sum(used)}/{len(used)})")
                avg_top1 = stats_s.get("gate_avg_top1")
                avg_entropy = stats_s.get("gate_avg_entropy")
                if isinstance(avg_top1, list) and len(avg_top1) > 0:
                    vals = [v for v in avg_top1 if v is not None]
                    if vals:
                        print(f"  - medusa slow gate avg top1: {sum(vals)/len(vals):.4f}")
                if isinstance(avg_entropy, list) and len(avg_entropy) > 0:
                    vals = [v for v in avg_entropy if v is not None]
                    if vals:
                        print(f"  - medusa slow gate avg entropy: {sum(vals)/len(vals):.4f}")
        if stats_b is not None:
            print(
                f"  - medusa batch tokens: {stats_b.get('accepted_total', None)} "
                f"steps: {stats_b.get('steps', None)} avg_accept_len: {stats_b.get('avg_accept_len', None)}"
            )
            print(
                f"  - medusa batch timing (s): prefill={stats_b.get('t_prefill_s'):.4f} "
                f"draft={stats_b.get('t_draft_s'):.4f} verify={stats_b.get('t_verify_s'):.4f} "
                f"select={stats_b.get('t_select_s'):.4f} replay={stats_b.get('t_replay_s'):.4f}"
            )
            if stats_b.get("accepted_lengths") is not None:
                print(f"  - medusa batch accepted_lengths: {stats_b.get('accepted_lengths')}")
            if stats_b.get("gate_used_depth1") is not None:
                used = [int(x) for x in stats_b.get("gate_used_depth1") if x is not None]
                if len(used) > 0:
                    frac = 100.0 * sum(used) / max(len(used), 1)
                    print(f"  - medusa batch gate depth1 ratio: {frac:.1f}% ({sum(used)}/{len(used)})")
                avg_top1 = stats_b.get("gate_avg_top1")
                avg_entropy = stats_b.get("gate_avg_entropy")
                if isinstance(avg_top1, list) and len(avg_top1) > 0:
                    vals = [v for v in avg_top1 if v is not None]
                    if vals:
                        print(f"  - medusa batch gate avg top1: {sum(vals)/len(vals):.4f}")
                if isinstance(avg_entropy, list) and len(avg_entropy) > 0:
                    vals = [v for v in avg_entropy if v is not None]
                    if vals:
                        print(f"  - medusa batch gate avg entropy: {sum(vals)/len(vals):.4f}")

        # Single-pass cache (no replay): probe_branch_cache + select best row
        _reset_conv_patch_timing(model)
        t0p = time.perf_counter()
        out_p, stats_p = model.medusa_generate(
            input_ids=input_ids,
            medusa_choices=choices,
            temperature=0.0,
            max_new_tokens=gen_len,
            verify_mode="batched",
            cache_strategy="probe_branch_cache",
            single_pass_cache=True,
            return_stats=True,
            gate_enable=getattr(model, "_gate_enable", False),
            gate_top1=getattr(model, "_gate_top1", 0.0),
            gate_entropy=getattr(model, "_gate_entropy", 1e9),
            gate_skip_medusa=getattr(model, "_gate_skip_medusa", False),
        )
        t1p = time.perf_counter()
        txt_p = tokenizer.decode(out_p[0, input_ids.shape[1] :], skip_special_tokens=True)
        toks_p = int(out_p.shape[1] - input_ids.shape[1])
        print(f"  - medusa single-pass time (s): {t1p - t0p:.4f}")
        if t1p > t0p:
            print(f"  - medusa single-pass tokens/s: {toks_p / (t1p - t0p):.2f}")
        print(f"  - medusa single-pass text: {txt_p!r}")
        _print_conv_patch_timing(model, label="medusa single-pass")
        if stats_p is not None:
            print(
                f"  - medusa single-pass tokens: {stats_p.get('accepted_total', None)} "
                f"steps: {stats_p.get('steps', None)} avg_accept_len: {stats_p.get('avg_accept_len', None)}"
            )
            print(
                f"  - medusa single-pass timing (s): prefill={stats_p.get('t_prefill_s'):.4f} "
                f"draft={stats_p.get('t_draft_s'):.4f} verify={stats_p.get('t_verify_s'):.4f} "
                f"select={stats_p.get('t_select_s'):.4f} replay={stats_p.get('t_replay_s'):.4f}"
            )
            if stats_p.get("accepted_lengths") is not None:
                print(f"  - medusa single-pass accepted_lengths: {stats_p.get('accepted_lengths')}")
            if stats_p.get("gate_used_depth1") is not None:
                used = [int(x) for x in stats_p.get("gate_used_depth1") if x is not None]
                if len(used) > 0:
                    frac = 100.0 * sum(used) / max(len(used), 1)
                    print(f"  - medusa single-pass gate depth1 ratio: {frac:.1f}% ({sum(used)}/{len(used)})")
                avg_top1 = stats_p.get("gate_avg_top1")
                avg_entropy = stats_p.get("gate_avg_entropy")
                if isinstance(avg_top1, list) and len(avg_top1) > 0:
                    vals = [v for v in avg_top1 if v is not None]
                    if vals:
                        print(f"  - medusa single-pass gate avg top1: {sum(vals)/len(vals):.4f}")
                if isinstance(avg_entropy, list) and len(avg_entropy) > 0:
                    vals = [v for v in avg_entropy if v is not None]
                    if vals:
                        print(f"  - medusa single-pass gate avg entropy: {sum(vals)/len(vals):.4f}")

        # Optional comparison: same single-pass run with gate disabled
        if getattr(model, "_gate_compare", False) and getattr(model, "_gate_enable", False):
            try:
                t0g = time.perf_counter()
                out_g0, stats_g0 = model.medusa_generate(
                    input_ids=input_ids,
                    medusa_choices=choices,
                    temperature=0.0,
                    max_new_tokens=gen_len,
                    verify_mode="batched",
                    cache_strategy="probe_branch_cache",
                    single_pass_cache=True,
                    return_stats=True,
                    gate_enable=False,
                    gate_top1=0.0,
                    gate_entropy=1e9,
                    gate_skip_medusa=False,
                )
                t1g = time.perf_counter()
                toks_g0 = int(out_g0.shape[1] - input_ids.shape[1])
                print("  - gate compare (single-pass): no-gate")
                print(f"    time (s): {t1g - t0g:.4f}")
                if t1g > t0g:
                    print(f"    tokens/s: {toks_g0 / (t1g - t0g):.2f}")
                if stats_g0 is not None:
                    print(
                        f"    steps: {stats_g0.get('steps')} avg_accept_len: {stats_g0.get('avg_accept_len')}"
                    )
            except Exception as e:
                print(f"  - gate compare failed: {type(e).__name__}: {e}")
            # Per-layer timing breakdown (baseline vs verify)
            try:
                def _time_layers(run_fn):
                    layer_times = {}
                    hooks = []
                    # Ensure GPU timing is accurate.
                    if torch.cuda.is_available():
                        torch.cuda.synchronize()

                    for li, layer in enumerate(getattr(model.model, "layers", [])):
                        layer_type = "attn" if hasattr(layer, "self_attn") else "conv"
                        start_key = f"_{li}_start"

                        def _pre_hook(mod, inp, layer_type=layer_type, start_key=start_key):
                            if torch.cuda.is_available():
                                torch.cuda.synchronize()
                            layer_times[start_key] = time.perf_counter()

                        def _post_hook(mod, inp, out, layer_type=layer_type, start_key=start_key):
                            if torch.cuda.is_available():
                                torch.cuda.synchronize()
                            end = time.perf_counter()
                            start = layer_times.get(start_key, end)
                            layer_times.setdefault(layer_type, 0.0)
                            layer_times[layer_type] += (end - start)

                        hooks.append(layer.register_forward_pre_hook(_pre_hook))
                        hooks.append(layer.register_forward_hook(_post_hook))

                    try:
                        run_fn()
                    finally:
                        for h in hooks:
                            h.remove()
                    return layer_times

                def _baseline_step():
                    _ = model.generate(
                        input_ids=input_ids,
                        max_new_tokens=1,
                        do_sample=False,
                        use_cache=True,
                    )

                def _verify_step():
                    _ = model._verify_candidates_batched(prefix_len, cart, pkv)

                t_base = _time_layers(_baseline_step)
                t_ver = _time_layers(_verify_step)

                print(f"  - layer timing baseline: attn={t_base.get('attn',0.0):.6f}s conv={t_base.get('conv',0.0):.6f}s")
                print(f"  - layer timing verify:   attn={t_ver.get('attn',0.0):.6f}s conv={t_ver.get('conv',0.0):.6f}s")
            except Exception as e:
                print(f"  - layer timing failed: {type(e).__name__}: {e}")
    except Exception as e:
        print(f"  - medusa generate compare failed: {type(e).__name__}: {e}")


@torch.inference_mode()
def check_verify_vs_full(model, tokenizer, prompt, device, max_candidates: int = 3):
    """
    Compare slow verify logits (cache path) vs full forward logits (no cache)
    for the same prompt+candidate sequences.
    """
    print("\n[CHECK] slow verify vs full forward logits")
    choices = get_medusa_choices(
        getattr(model, "_medusa_choices_preset", "small"),
        getattr(model, "_medusa_choices_custom_path", None),
    )
    _validate_medusa_choices(choices, num_heads=model.medusa_num_heads, topk=TOPK)
    buf = generate_medusa_buffers(choices, device=device)

    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    input_ids = inputs["input_ids"]
    print(f"  - prompt: {prompt!r}")
    _print_tensor("input_ids", input_ids)

    medusa_last, logits_last, pkv = model._prefill(input_ids)
    cart, _ = generate_candidates(
        medusa_logits=medusa_last,
        logits=logits_last,
        tree_indices=buf["tree_indices"],
        retrieve_indices=buf["retrieve_indices"],
        temperature=0.0,
        fast=True,
    )
    if cart.shape[0] > max_candidates:
        cart = cart[:max_candidates]
    X, L = cart.shape
    print(f"  - candidates: X={X} L={L}")

    prefix_len = int(input_ids.shape[1])
    logits_slow = model._verify_candidates_slow(prefix_len, cart, pkv)  # [X,L,V]

    max_diffs = []
    mean_diffs = []
    for i in range(X):
        seq = torch.cat([input_ids, cart[i : i + 1]], dim=1)
        attn = torch.ones_like(seq, dtype=torch.long, device=device)
        out = model(
            input_ids=seq,
            attention_mask=attn,
            use_cache=False,
            medusa_forward=False,
            return_dict=True,
        )
        logits_full = out.logits[:, -L:, :].contiguous()  # [1,L,V]
        diff = (logits_full - logits_slow[i : i + 1]).abs()
        max_diffs.append(float(diff.max().item()))
        mean_diffs.append(float(diff.mean().item()))
        if i == 0:
            print(f"  - sample[0] max |full-slow| = {max_diffs[-1]:.6f}")
            print(f"  - sample[0] mean |full-slow| = {mean_diffs[-1]:.6f}")
    if max_diffs:
        print(f"  - avg max |full-slow| = {sum(max_diffs) / len(max_diffs):.6f}")
        print(f"  - avg mean |full-slow| = {sum(mean_diffs) / len(mean_diffs):.6f}")


@torch.inference_mode()
def check_verify_vs_full_layerwise(model, tokenizer, prompt, device, max_candidates: int = 1, max_layers: int = 12):
    """
    Compare full forward vs cache-based slow verify *per-layer* for the same prompt+candidate.
    This pinpoints the first layer where divergence begins.
    """
    print("\n[CHECK] slow verify vs full forward (layerwise)")
    choices = get_medusa_choices(
        getattr(model, "_medusa_choices_preset", "small"),
        getattr(model, "_medusa_choices_custom_path", None),
    )
    _validate_medusa_choices(choices, num_heads=model.medusa_num_heads, topk=TOPK)
    buf = generate_medusa_buffers(choices, device=device)

    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    input_ids = inputs["input_ids"]
    print(f"  - prompt: {prompt!r}")
    _print_tensor("input_ids", input_ids)

    medusa_last, logits_last, pkv = model._prefill(input_ids)
    cart, _ = generate_candidates(
        medusa_logits=medusa_last,
        logits=logits_last,
        tree_indices=buf["tree_indices"],
        retrieve_indices=buf["retrieve_indices"],
        temperature=0.0,
        fast=True,
    )
    if cart.shape[0] > max_candidates:
        cart = cart[:max_candidates]
    X, L = cart.shape
    print(f"  - candidates: X={X} L={L}")

    # Compare only first candidate by default
    cand = cart[:1]
    seq = torch.cat([input_ids, cand], dim=1)
    attn_full = torch.ones_like(seq, dtype=torch.long, device=device)

    # Full forward
    out_full = model(
        input_ids=seq,
        attention_mask=attn_full,
        use_cache=False,
        medusa_forward=False,
        output_hidden_states=True,
        return_dict=True,
    )
    hs_full = out_full.hidden_states

    # Cache-based slow verify path: feed only candidate tokens + past cache
    prefix_len = int(input_ids.shape[1])
    pos = torch.arange(prefix_len, prefix_len + L, device=device).view(1, -1)
    attn_cache = torch.ones((1, prefix_len + L), dtype=torch.long, device=device)
    out_cache = model(
        input_ids=cand,
        attention_mask=attn_cache,
        past_key_values=model._clone_lfm2_cache_1(pkv),
        position_ids=pos,
        cache_position=pos[0],
        use_cache=True,
        medusa_forward=False,
        output_hidden_states=True,
        return_dict=True,
    )
    hs_cache = out_cache.hidden_states

    num_layers = min(len(hs_full), len(hs_cache), max_layers + 1)
    for li in range(num_layers):
        hf = hs_full[li][:, -L:, :]  # [1,L,H]
        hc = hs_cache[li]  # [1,L,H]
        diff = (hf - hc).abs()
        max_diff = float(diff.max().item())
        mean_diff = float(diff.mean().item())
        layer_type = None
        if li > 0 and li - 1 < len(getattr(model.config, "layer_types", [])):
            layer_type = str(model.config.layer_types[li - 1])
        print(f"  - layer {li:02d} ({layer_type or 'emb'}): max={max_diff:.6f} mean={mean_diff:.6f}")


@torch.inference_mode()
def check_single_pass_vs_replay_layerwise(model, tokenizer, prompt, device, max_layers: int = 12):
    """
    Compare single-pass cache selection vs replay cache by running one extra token
    and comparing per-layer hidden states/logits.
    """
    print("\n[CHECK] single-pass cache vs replay (layerwise)")
    choices = get_medusa_choices(
        getattr(model, "_medusa_choices_preset", "small"),
        getattr(model, "_medusa_choices_custom_path", None),
    )
    _validate_medusa_choices(choices, num_heads=model.medusa_num_heads, topk=TOPK)
    buf = generate_medusa_buffers(choices, device=device)

    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    input_ids = inputs["input_ids"]
    print(f"  - prompt: {prompt!r}")
    _print_tensor("input_ids", input_ids)

    medusa_last, logits_last, pkv = model._prefill(input_ids)

    candidates, _ = generate_candidates(
        medusa_logits=medusa_last,
        logits=logits_last,
        tree_indices=buf["tree_indices"],
        retrieve_indices=buf["retrieve_indices"],
        temperature=0.0,
        fast=True,
    )
    # anchor base next token
    base_next = torch.argmax(logits_last[0, 0, :], dim=-1)
    candidates[:, 0] = base_next
    X, L = candidates.shape
    prefix_len = int(input_ids.shape[1])
    print(f"  - candidates: X={X} L={L}")

    logits_tree, pkv_batched = model._verify_candidates_batched(
        prefix_len, candidates, pkv, return_cache=True, return_medusa_logits=False
    )
    best_idx, accept_len = evaluate_posterior(
        logits=logits_tree,
        candidates=candidates,
        temperature=0.0,
        posterior_threshold=0.3,
        posterior_alpha=0.09,
        top_p=0.8,
        sampling="typical",
        fast=True,
    )
    accepted_now = int(accept_len + 1)
    accepted = candidates[best_idx, :accepted_now].contiguous()
    print(f"  - best={best_idx} accept={accepted_now} tokens={accepted.tolist()}")

    # Build replay cache (safe)
    attn_mask = torch.ones((1, prefix_len + accepted_now), dtype=torch.long, device=device)
    pos = torch.arange(prefix_len, prefix_len + accepted_now, device=device).view(1, -1)
    out_replay = model(
        input_ids=accepted.view(1, -1),
        attention_mask=attn_mask,
        past_key_values=model._clone_lfm2_cache_1(pkv),
        position_ids=pos,
        cache_position=pos.view(-1),
        use_cache=True,
        medusa_forward=False,
        return_dict=True,
        output_hidden_states=False,
    )
    pkv_replay = out_replay.past_key_values

    # Build single-pass cache selection
    pkv_sel = model._select_lfm2_cache_row(pkv_batched, int(best_idx))
    use_steps = hasattr(pkv_batched, "_conv_cache_steps") and pkv_batched._conv_cache_steps is not None
    steps_len = getattr(pkv_batched, "_conv_cache_steps_len", None)
    if accepted_now < L and use_steps and steps_len is not None and steps_len >= accepted_now:
        for li, step_cache in enumerate(pkv_batched._conv_cache_steps):
            if step_cache is None:
                continue
            sel = step_cache[int(best_idx), accepted_now - 1]
            pkv_sel.conv_cache[li] = sel.unsqueeze(0).to(
                device=pkv_sel.conv_cache[li].device, dtype=pkv_sel.conv_cache[li].dtype
            )
    model._trim_lfm2_attention_cache(pkv_sel, prefix_len + accepted_now)

    # Compare conv cache alignment for step selection (accepted_now-1 vs accepted_now)
    if use_steps and steps_len is not None and accepted_now < L:
        print("  - conv cache step alignment check")
        for li, step_cache in enumerate(pkv_batched._conv_cache_steps):
            if step_cache is None:
                continue
            if li >= len(pkv_replay.conv_cache):
                break
            replay_cc = pkv_replay.conv_cache[li]
            if replay_cc is None or not torch.is_tensor(replay_cc):
                continue
            # Compare step index accepted_now-1
            idx0 = max(0, accepted_now - 1)
            sel0 = step_cache[int(best_idx), idx0].unsqueeze(0).to(
                device=replay_cc.device, dtype=replay_cc.dtype
            )
            d0 = (replay_cc - sel0).abs().max().item()
            # Compare step index accepted_now (if exists)
            d1 = None
            if accepted_now < step_cache.shape[1]:
                sel1 = step_cache[int(best_idx), accepted_now].unsqueeze(0).to(
                    device=replay_cc.device, dtype=replay_cc.dtype
                )
                d1 = (replay_cc - sel1).abs().max().item()
            if li < 8:
                print(f"    - conv layer {li:02d}: diff(step=acc-1)={d0:.6f} diff(step=acc)={d1 if d1 is not None else 'n/a'}")

    # One extra token step to compare hidden states
    next_logits = logits_tree[best_idx : best_idx + 1, accept_len : accept_len + 1, :]
    next_tok = torch.argmax(next_logits[0, 0], dim=-1).view(1, 1)
    abs_pos = prefix_len + accepted_now
    attn_mask2 = torch.ones((1, abs_pos + 1), dtype=torch.long, device=device)
    pos2 = torch.tensor([[abs_pos]], device=device, dtype=torch.long)

    out_replay2 = model(
        input_ids=next_tok,
        attention_mask=attn_mask2,
        past_key_values=pkv_replay,
        position_ids=pos2,
        cache_position=pos2.view(-1),
        use_cache=True,
        medusa_forward=False,
        return_dict=True,
        output_hidden_states=True,
    )
    out_sel2 = model(
        input_ids=next_tok,
        attention_mask=attn_mask2,
        past_key_values=pkv_sel,
        position_ids=pos2,
        cache_position=pos2.view(-1),
        use_cache=True,
        medusa_forward=False,
        return_dict=True,
        output_hidden_states=True,
    )

    hs_replay = out_replay2.hidden_states
    hs_sel = out_sel2.hidden_states
    num_layers = min(len(hs_replay), len(hs_sel), max_layers + 1)
    for li in range(num_layers):
        hr = hs_replay[li]
        hs = hs_sel[li]
        diff = (hr - hs).abs()
        max_diff = float(diff.max().item())
        mean_diff = float(diff.mean().item())
        layer_type = None
        if li > 0 and li - 1 < len(getattr(model.config, "layer_types", [])):
            layer_type = str(model.config.layer_types[li - 1])
        print(f"  - layer {li:02d} ({layer_type or 'emb'}): max={max_diff:.6f} mean={mean_diff:.6f}")
def check_single_pass_equivalence(model, tokenizer, prompt, device):
    """
    Compare batched single-pass verification vs per-path slow verification.
    Reports logits/cache diffs and timing.
    """
    print("\n[CHECK] single-pass equivalence (batched vs per-path)")
    choices = [[0], [1], [2]]
    _validate_medusa_choices(choices, num_heads=model.medusa_num_heads, topk=TOPK)
    buf = generate_medusa_buffers(choices, device=device)

    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    input_ids = inputs["input_ids"]
    print(f"  - prompt: {prompt!r}")
    _print_tensor("input_ids", input_ids)
    prefix_len = int(input_ids.shape[1])

    medusa_last, logits_last, pkv = model._prefill(input_ids)
    _print_cache_summary(pkv, tag="prefill cache", max_layers=3)
    cart, _ = generate_candidates(
        medusa_logits=medusa_last,
        logits=logits_last,
        tree_indices=buf["tree_indices"],
        retrieve_indices=buf["retrieve_indices"],
        temperature=0.0,
        fast=True,
    )
    X, L = cart.shape
    print(f"  - candidates shape: {tuple(cart.shape)} (X={X}, L={L})")

    t0 = time.perf_counter()
    logits_batched, pkv_batched = model._verify_candidates_batched(
        prefix_len, cart, pkv, return_cache=True
    )
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()
    t1 = time.perf_counter()

    t2 = time.perf_counter()
    logits_slow, caches_slow = model._verify_candidates_slow_with_cache(prefix_len, cart, pkv)
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()
    t3 = time.perf_counter()

    logit_diff = (logits_batched - logits_slow).abs().max().item()
    print(f"  - logits max |batched-slow| = {logit_diff}")
    print(f"  - batched time: {(t1 - t0)*1000:.3f} ms")
    print(f"  - slow time:    {(t3 - t2)*1000:.3f} ms")

    if isinstance(pkv_batched, Lfm2HybridConvCache):
        _print_cache_summary(pkv_batched, tag="batched verify cache", max_layers=2)
        if caches_slow:
            _print_cache_summary(caches_slow[0], tag="slow cache[0]", max_layers=2)
        max_kv = 0.0
        max_conv = 0.0
        for i in range(X):
            pkv_row = model._select_lfm2_cache_row(pkv_batched, int(i))
            pkv_ref = caches_slow[i]
            if not isinstance(pkv_ref, Lfm2HybridConvCache):
                continue
            for li in model._attention_layer_indices():
                if li >= len(pkv_row.key_cache):
                    continue
                k_row = pkv_row.key_cache[li]
                k_ref = pkv_ref.key_cache[li]
                v_row = pkv_row.value_cache[li]
                v_ref = pkv_ref.value_cache[li]
                if torch.is_tensor(k_row) and torch.is_tensor(k_ref) and k_row.numel() > 0:
                    max_kv = max(max_kv, (k_row - k_ref).abs().max().item())
                if torch.is_tensor(v_row) and torch.is_tensor(v_ref) and v_row.numel() > 0:
                    max_kv = max(max_kv, (v_row - v_ref).abs().max().item())
            for c_row, c_ref in zip(pkv_row.conv_cache, pkv_ref.conv_cache):
                if torch.is_tensor(c_row) and torch.is_tensor(c_ref) and c_row.numel() > 0:
                    max_conv = max(max_conv, (c_row - c_ref).abs().max().item())
        print(f"  - cache KV max |batched-row - slow| = {max_kv}")
        print(f"  - cache conv max |batched-row - slow| = {max_conv}")
    else:
        print("  - batched cache is not Lfm2HybridConvCache; skip cache diff")


@torch.inference_mode()
def check_layer_type_logit_diffs(model, tokenizer, prompt, device):
    """
    Diagnostic: compare per-layer logits (attention vs conv layers) for batched vs slow verify.
    Uses last-position logits for each layer output.
    """
    print("\n[CHECK] layer-type logit diffs (batched vs slow, last position)")
    choices = get_medusa_choices(
        getattr(model, "_medusa_choices_preset", "small"),
        getattr(model, "_medusa_choices_custom_path", None),
    )
    _validate_medusa_choices(choices, num_heads=model.medusa_num_heads, topk=TOPK)
    print(f"  - choices: count={len(choices)} max_depth={max(len(c) for c in choices)} TOPK={TOPK}")

    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    input_ids = inputs["input_ids"]
    print(f"  - prompt: {prompt!r}")
    _print_tensor("input_ids", input_ids)

    medusa_last, logits_last, pkv = model._prefill(input_ids)
    _print_cache_summary(pkv, tag="prefill cache", max_layers=2)

    buf = generate_medusa_buffers(choices, device=device)
    cart, _ = generate_candidates(
        medusa_logits=medusa_last,
        logits=logits_last,
        tree_indices=buf["tree_indices"],
        retrieve_indices=buf["retrieve_indices"],
        temperature=0.0,
        fast=True,
    )
    prefix_len = int(input_ids.shape[1])

    # Batched verify with hidden states
    logits_batched, _, hs_batched = model._verify_candidates_batched(
        prefix_len, cart, pkv, return_hidden_states=True
    )

    # Slow verify with hidden states per candidate
    logits_slow, hs_slow_list = model._verify_candidates_slow_with_hidden_states(prefix_len, cart, pkv)

    diff_logits = (logits_batched - logits_slow).abs().max().item()
    print(f"  - logits max |batched-slow| = {diff_logits}")

    attn_layers = model._attention_layer_indices()
    conv_layers = model._conv_layer_indices()
    W = model.lm_head.weight

    def _layer_logit_diff(layer_idx: int) -> Tuple[float, float]:
        if layer_idx + 1 >= len(hs_batched):
            return 0.0, 0.0
        hb = hs_batched[layer_idx + 1][:, -1, :]
        lb = F.linear(hb, W)
        ls = []
        for hs in hs_slow_list:
            if layer_idx + 1 >= len(hs):
                continue
            hs_last = hs[layer_idx + 1][:, -1, :]
            ls.append(F.linear(hs_last, W))
        if not ls:
            return 0.0, 0.0
        ls = torch.cat(ls, dim=0)
        d = (lb - ls).abs()
        return float(d.max().item()), float(d.mean().item())

    def _summarize(name: str, layers: List[int]) -> None:
        if not layers:
            print(f"  - {name}: none")
            return
        max_diffs = []
        for li in layers:
            mx, mn = _layer_logit_diff(li)
            max_diffs.append((mx, mn, li))
        max_diffs.sort(reverse=True, key=lambda x: x[0])
        top = max_diffs[:4]
        avg_max = sum(x[0] for x in max_diffs) / max(len(max_diffs), 1)
        avg_mean = sum(x[1] for x in max_diffs) / max(len(max_diffs), 1)
        print(f"  - {name}: layers={len(layers)} avg_max={avg_max:.6f} avg_mean={avg_mean:.6f}")
        for mx, mn, li in top:
            print(f"    - layer {li}: max={mx:.6f} mean={mn:.6f}")

    _summarize("attention", attn_layers)
    _summarize("conv", conv_layers)


@torch.inference_mode()
def check_conv_cache_batched_vs_slow(
    model,
    tokenizer,
    prompt,
    device,
    max_candidates: int = 3,
    max_layers: int = 3,
):
    """
    Compare batched conv-cache update vs sequential (slow) update using the same Bx stream.
    This isolates the conv path from the rest of the model.
    """
    print("\n[CHECK] conv cache batched vs slow (isolated)")
    choices = [[0], [1], [2]]
    _validate_medusa_choices(choices, num_heads=model.medusa_num_heads, topk=TOPK)

    # Collect conv layer indices
    conv_indices = []
    for li, layer in enumerate(getattr(model.model, "layers", [])):
        if hasattr(layer, "conv"):
            conv_indices.append(li)
    if not conv_indices:
        print("  - No conv layers found; skipping.")
        return
    conv_indices = conv_indices[:max_layers]

    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    input_ids = inputs["input_ids"]
    medusa_last, logits_last, pkv = model._prefill(input_ids)

    buf = generate_medusa_buffers(choices, device=device)
    candidates, _ = generate_candidates(
        medusa_logits=medusa_last,
        logits=logits_last,
        tree_indices=buf["tree_indices"],
        retrieve_indices=buf["retrieve_indices"],
        temperature=0.0,
        fast=True,
    )
    if candidates.shape[0] > max_candidates:
        candidates = candidates[:max_candidates]
    X, L = candidates.shape
    print(f"  - candidates: X={X} L={L}")

    # Build Bx stream from the conv layer itself
    # Use the conv layer's in_proj to get Bx (B*x).
    attn_mask = torch.ones((X, input_ids.shape[1] + L), dtype=torch.long, device=device)
    attn_mask_chunk = torch.ones((X, L), dtype=torch.long, device=device)
    attn_mask_chunk = torch.ones((X, L), dtype=torch.long, device=device)
    attn_mask_chunk = torch.ones((X, L), dtype=torch.long, device=device)
    attn_mask_chunk = torch.ones((X, L), dtype=torch.long, device=device)
    pos = torch.arange(input_ids.shape[1], input_ids.shape[1] + L, device=device).view(1, -1).expand(X, -1)
    attn_mask_chunk = torch.ones((X, L), dtype=torch.long, device=device)

    # Run forward to obtain hidden_states; use the hidden_states for the conv layer input.
    out = model(
        input_ids=candidates,
        attention_mask=attn_mask,
        past_key_values=model._repeat_lfm2_cache(pkv, X),
        position_ids=pos,
        cache_position=pos[0],
        use_cache=True,
        output_hidden_states=True,
        medusa_forward=False,
        return_dict=True,
    )
    def _sync():
        if device.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.synchronize()

    for conv_idx in conv_indices:
        conv_layer = model.model.layers[conv_idx].conv
        if hasattr(conv_layer, "conv") and hasattr(conv_layer.conv, "weight"):
            weight = conv_layer.conv.weight
            bias = getattr(conv_layer.conv, "bias", None)
        else:
            weight = conv_layer.weight
            bias = getattr(conv_layer, "bias", None)
        if weight is None:
            print(f"  - layer {conv_idx}: missing conv weight; skipping.")
            continue

        x = out.hidden_states[conv_idx]  # [X, L, H]
        B, T, H = x.shape
        print(f"\n  - conv layer idx: {conv_idx}")
        print(f"    - hs_in: {tuple(x.shape)}")
        BCx = conv_layer.in_proj(x).transpose(-1, -2)
        Bp, C, xproj = BCx.chunk(3, dim=-2)
        Bx = Bp * xproj  # [B,H,T]
        print(f"    - Bx: {tuple(Bx.shape)}")

        conv_cache = pkv.conv_cache[conv_idx][:1].repeat(X, 1, 1).contiguous()
        print(f"    - conv_cache (prefix): {tuple(conv_cache.shape)}")

        _sync()
        t0 = time.perf_counter()
        _, cache_batched = _chunk_conv_equivalent(conv_cache, Bx.transpose(1, 2), weight, bias)
        _sync()
        t1 = time.perf_counter()

        # Sequential update per candidate
        cache_seq_list = []
        _sync()
        t2 = time.perf_counter()
        for i in range(X):
            cache_i = conv_cache[i : i + 1].clone()
            for t in range(L):
                _, cache_i = _streaming_conv_step(cache_i, Bx[i : i + 1, :, t], weight, bias)
            cache_seq_list.append(cache_i)
        cache_seq = torch.cat(cache_seq_list, dim=0)
        _sync()
        t3 = time.perf_counter()

        max_cache = (cache_batched - cache_seq).abs().max().item()
        print(f"    - conv_cache max |batched-seq| = {max_cache}")
        print(f"    - cache_batched: {tuple(cache_batched.shape)} cache_seq: {tuple(cache_seq.shape)}")
        print(f"    - cache_batched[0,0,:]={cache_batched[0,0,:].tolist()}")
        print(f"    - cache_seq[0,0,:]={cache_seq[0,0,:].tolist()}")
        print(f"    - batched time: {(t1 - t0)*1000:.3f} ms")
        print(f"    - seq time:     {(t3 - t2)*1000:.3f} ms")

def check_cache_flow_diagram(model, tokenizer, prompt, device):
    """
    Print a diagram-style summary of cache tensor flow and shapes.
    Uses one prefill and one verify step to show actual shapes.
    """
    print("\n[CHECK] cache flow diagram (shapes + flow)")
    choices = get_medusa_choices(
        getattr(model, "_medusa_choices_preset", "small"),
        getattr(model, "_medusa_choices_custom_path", None),
    )
    _validate_medusa_choices(choices, num_heads=model.medusa_num_heads, topk=TOPK)
    max_depth = max(len(c) for c in choices)
    print(f"  - choices: count={len(choices)} max_depth={max_depth} TOPK={TOPK}")

    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    input_ids = inputs["input_ids"]
    prompt_len = int(input_ids.shape[1])
    print(f"  - prompt: {prompt!r}")
    _print_tensor("input_ids", input_ids)
    try:
        toks = tokenizer.convert_ids_to_tokens(input_ids[0].tolist())
        print(f"  - tokens: {toks}")
    except Exception:
        pass

    medusa_last, logits_last, pkv = model._prefill(input_ids)
    _print_cache_summary(pkv, tag="prefill cache", max_layers=2)

    buf = generate_medusa_buffers(choices, device=device)
    cart, _ = generate_candidates(
        medusa_logits=medusa_last,
        logits=logits_last,
        tree_indices=buf["tree_indices"],
        retrieve_indices=buf["retrieve_indices"],
        temperature=0.0,
        fast=True,
    )
    X, L = cart.shape
    print(f"  - candidates: X={X} L={L} (from retrieve_indices {tuple(buf['retrieve_indices'].shape)})")

    # One batched verify pass to show shapes after candidate extension
    logits_batched, pkv_batched = model._verify_candidates_batched(
        prompt_len, cart, pkv, return_cache=True
    )
    _print_tensor("logits_batched", logits_batched)
    _print_cache_summary(pkv_batched, tag="batched verify cache", max_layers=2)

    # Diagram-style description
    H = int(getattr(model.config, "hidden_size", 0) or 0)
    kv = int(getattr(model.config, "num_key_value_heads", 0) or 0)
    Lconv = int(getattr(model.config, "conv_L_cache", 0) or 0)
    head_dim = int(H // max(int(getattr(model.config, "num_attention_heads", 1)), 1))

    print("\n[DIAGRAM] LFM2 per-layer flow (attention + conv)")
    print("  prompt (B=1,T=prompt_len) -> prefill")
    print("    input_ids:          [B,T]")
    print("    embedding lookup:   [B,T,H]")
    print("")
    print("    attention layer i:")
    print("      input:            [B,T,H]")
    print("      Q:                [B, num_heads, T, head_dim]")
    print(f"      K,V:              [B, kv_heads={kv}, T, head_dim={head_dim}]")
    print("      key_cache[i]:     [B, kv_heads, T, head_dim]")
    print("      value_cache[i]:   [B, kv_heads, T, head_dim]")
    print("      attention out:    [B,T,H]")
    print("")
    print("    conv layer i:")
    print("      input:            [B,T,H]")
    print("      in_proj:          [B,T,3H] -> split to B,C,x then Bx = B*x")
    print("      Bx:               [B,H,T]")
    print(f"      conv_cache[i]:    [B,H,Lconv={Lconv}]  (rolling window)")
    print("      depthwise FIR:    [H,1,Lconv]  (per-channel kernel)")
    print("      conv_out:         [B,H,T] -> transpose -> [B,T,H]")
    print("      out_proj:         [B,T,H]")
    print("")
    print("  verify (batched, X candidates):")
    print("    input_ids:          [X,L]")
    print("    attention cache:    [X, kv_heads, prompt_len+L, head_dim]")
    print("    conv cache:         [X, H, Lconv]")

    layer_types = getattr(model.config, "layer_types", None)
    if isinstance(layer_types, (list, tuple)) and layer_types:
        print("\n[DIAGRAM] LFM2 layer types + cache usage (first 10 layers)")
        for i in range(min(10, len(layer_types))):
            lt = str(layer_types[i])
            if "attention" in lt:
                cache_note = "KV cache active (key_cache/value_cache)"
            elif "conv" in lt:
                cache_note = "conv cache active (conv_cache)"
            else:
                cache_note = "unknown cache usage"
            print(f"  - layer {i:02d}: {lt:15s} -> {cache_note}")
        if len(layer_types) > 10:
            print("  - ... remaining layers follow the same pattern from layer_types")

    print("\n[DIAGRAM] Llama-style (attention-only) flow (generic)")
    print("  prompt (B=1,T=prompt_len) -> prefill")
    print("    input_ids:          [B,T]")
    print("    embedding lookup:   [B,T,H]")
    print("")
    print("    attention layer i (no conv):")
    print("      input:            [B,T,H]")
    print("      Q:                [B, num_heads, T, head_dim]")
    print("      K,V:              [B, kv_heads, T, head_dim]")
    print("      key_cache[i]:     [B, kv_heads, T, head_dim]")
    print("      value_cache[i]:   [B, kv_heads, T, head_dim]")
    print("      attention out:    [B,T,H]")
    print("")
    print("  verify (batched, X candidates):")
    print("    input_ids:          [X,L]")
    print("    attention cache:    [X, kv_heads, prompt_len+L, head_dim]")
    print("    (no conv cache)")

    print("\n[DIAGRAM] Llama KV cache interleaving (generic)")
    print("  - For each attention layer i:")
    print("      key_cache[i]:   [B, kv_heads, T, head_dim]")
    print("      value_cache[i]: [B, kv_heads, T, head_dim]")
    print("  - All layers are attention, so caches are dense (no gaps).")
    print("  - In LFM2, caches are sparse because conv layers do not populate KV.")

@torch.inference_mode()
def check_layerwise_batched_vs_slow(model, tokenizer, prompt, device, max_candidates: int = 3, max_layers: int = 12):
    """
    Compare batched vs sequential forward pass layer-by-layer to find first divergence.
    """
    print("\n[CHECK] layerwise batched vs slow (full forward)")
    choices = [[0], [1], [2]]
    _validate_medusa_choices(choices, num_heads=model.medusa_num_heads, topk=TOPK)

    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    input_ids = inputs["input_ids"]
    medusa_last, logits_last, pkv = model._prefill(input_ids)

    buf = generate_medusa_buffers(choices, device=device)
    candidates, _ = generate_candidates(
        medusa_logits=medusa_last,
        logits=logits_last,
        tree_indices=buf["tree_indices"],
        retrieve_indices=buf["retrieve_indices"],
        temperature=0.0,
        fast=True,
    )
    if candidates.shape[0] > max_candidates:
        candidates = candidates[:max_candidates]
    X, L = candidates.shape
    print(f"  - candidates: X={X} L={L}")

    attn_mask = torch.ones((X, input_ids.shape[1] + L), dtype=torch.long, device=device)
    attn_mask_chunk = torch.ones((X, L), dtype=torch.long, device=device)
    pos = torch.arange(input_ids.shape[1], input_ids.shape[1] + L, device=device).view(1, -1).expand(X, -1)

    # Batched forward with hidden states
    out_b = model(
        input_ids=candidates,
        attention_mask=attn_mask,
        past_key_values=model._repeat_lfm2_cache(pkv, X),
        position_ids=pos,
        cache_position=pos[0],
        use_cache=True,
        output_hidden_states=True,
        medusa_forward=False,
        return_dict=True,
    )
    hs_b = out_b.hidden_states  # tuple len = num_layers+1

    # Slow forward per candidate, store hidden states
    hs_s_list = []
    for i in range(X):
        pkv_local = model._clone_lfm2_cache_1(pkv)
        out_s = model(
            input_ids=candidates[i : i + 1],
            attention_mask=attn_mask[i : i + 1],
            past_key_values=pkv_local,
            position_ids=pos[i : i + 1],
            cache_position=pos[0],
            use_cache=True,
            output_hidden_states=True,
            medusa_forward=False,
            return_dict=True,
        )
        hs_s_list.append(out_s.hidden_states)

    # Compare layer-by-layer
    num_layers = min(len(hs_b), max_layers + 1)
    for li in range(num_layers):
        hb = hs_b[li]  # [X, L, H] for li>0; embeddings at li=0
        hs_concat = torch.cat([hs_s_list[i][li] for i in range(X)], dim=0)
        diff = (hb - hs_concat).abs()
        max_diff = float(diff.max().item())
        mean_diff = float(diff.mean().item())
        layer_type = None
        if li > 0 and li - 1 < len(getattr(model.config, "layer_types", [])):
            layer_type = str(model.config.layer_types[li - 1])
        print(f"  - layer {li:02d} ({layer_type or 'emb'}): max={max_diff:.6f} mean={mean_diff:.6f}")


@torch.inference_mode()
def check_conv_internal_batched_vs_slow(
    model,
    tokenizer,
    prompt,
    device,
    max_candidates: int = 3,
    conv_layer_idx: Optional[int] = None,
):
    """
    Instrument conv layer 0 to print cache_position, conv_cache before/after, and Bx slice
    for batched vs slow verification.
    """
    print("\n[CHECK] conv internal batched vs slow (instrumented)")
    choices = [[0], [1], [2]]
    _validate_medusa_choices(choices, num_heads=model.medusa_num_heads, topk=TOPK)

    # Grab specified conv layer (or first if not provided)
    conv_idx = None
    conv = None
    conv_indices = [li for li, layer in enumerate(getattr(model.model, "layers", [])) if hasattr(layer, "conv")]
    if conv_layer_idx is not None:
        if conv_layer_idx not in conv_indices:
            print(f"  - conv layer idx {conv_layer_idx} is not a conv layer; available: {conv_indices[:8]}...")
            return
        conv_idx = conv_layer_idx
        conv = model.model.layers[conv_idx].conv
    else:
        for li in conv_indices:
            conv_idx = li
            conv = model.model.layers[conv_idx].conv
            break
    if conv_idx is None:
        print("  - No conv layer found; skipping.")
        return

    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    input_ids = inputs["input_ids"]
    medusa_last, logits_last, pkv = model._prefill(input_ids)

    buf = generate_medusa_buffers(choices, device=device)
    candidates, _ = generate_candidates(
        medusa_logits=medusa_last,
        logits=logits_last,
        tree_indices=buf["tree_indices"],
        retrieve_indices=buf["retrieve_indices"],
        temperature=0.0,
        fast=True,
    )
    if candidates.shape[0] > max_candidates:
        candidates = candidates[:max_candidates]
    X, L = candidates.shape
    print(f"  - candidates: X={X} L={L}")
    print(f"  - conv layer idx: {conv_idx}")

    # monkeypatch conv forward to print details
    orig_forward = conv.forward
    orig_slow_forward = getattr(conv, "slow_forward", None)

    def _patched_forward(self, hidden_states=None, past_key_values=None, cache_position=None, attention_mask=None, **kwargs):
        seqlen = hidden_states.shape[1]
        tag = "batched" if hidden_states.shape[0] > 1 else "slow"
        print(f"\n  [conv {tag}] seqlen={seqlen} cache_position={cache_position.tolist() if cache_position is not None else None}")
        if past_key_values is not None and hasattr(past_key_values, "conv_cache"):
            cc = past_key_values.conv_cache[self.layer_idx]
            print(f"    conv_cache before: {tuple(cc.shape)} cc[0,0,:]={cc[0,0,:].tolist()}")
        # Call the original slow_forward if available to avoid recursion
        target = orig_slow_forward if orig_slow_forward is not None else orig_forward
        # Call with positional args to match Lfm2ShortConv.slow_forward signature
        out = target(hidden_states, past_key_values, cache_position, attention_mask, **kwargs)
        if torch.is_tensor(out):
            print(f"    conv_out: {tuple(out.shape)} out[0,0,:4]={out[0,0,:4].tolist()}")
        if past_key_values is not None and hasattr(past_key_values, "conv_cache"):
            cc = past_key_values.conv_cache[self.layer_idx]
            print(f"    conv_cache after:  {tuple(cc.shape)} cc[0,0,:]={cc[0,0,:].tolist()}")
        return out

    conv.forward = _patched_forward.__get__(conv, conv.__class__)
    conv.slow_forward = conv.forward

    # Batched verify
    attn_mask = torch.ones((X, input_ids.shape[1] + L), dtype=torch.long, device=device)
    attn_mask_chunk = torch.ones((X, L), dtype=torch.long, device=device)
    pos = torch.arange(input_ids.shape[1], input_ids.shape[1] + L, device=device).view(1, -1).expand(X, -1)
    _ = model(
        input_ids=candidates,
        attention_mask=attn_mask,
        past_key_values=model._repeat_lfm2_cache(pkv, X),
        position_ids=pos,
        cache_position=pos[0],
        use_cache=True,
        output_hidden_states=False,
        medusa_forward=False,
        return_dict=True,
    )

    # Slow verify (first candidate only)
    _ = model(
        input_ids=candidates[:1],
        attention_mask=attn_mask[:1],
        past_key_values=model._clone_lfm2_cache_1(pkv),
        position_ids=pos[:1],
        cache_position=pos[0],
        use_cache=True,
        output_hidden_states=False,
        medusa_forward=False,
        return_dict=True,
    )

    # restore
    conv.forward = orig_forward
    if orig_slow_forward is not None:
        conv.slow_forward = orig_slow_forward


@torch.inference_mode()
def check_conv_same_input_equiv(model, tokenizer, prompt, device, conv_layer_idx: int = 0, max_candidates: int = 3):
    """
    Feed identical hidden_states into conv layer (batched vs sequential) and compare outputs.
    This isolates conv kernel batch-equivalence from hidden-state divergence.
    """
    print("\n[CHECK] conv same-input equivalence (batched vs sequential)")
    # Select conv layer
    conv_indices = [li for li, layer in enumerate(getattr(model.model, "layers", [])) if hasattr(layer, "conv")]
    if conv_layer_idx not in conv_indices:
        print(f"  - conv layer idx {conv_layer_idx} is not a conv layer; available: {conv_indices[:8]}...")
        return
    conv = model.model.layers[conv_layer_idx].conv

    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    input_ids = inputs["input_ids"]
    medusa_last, logits_last, pkv = model._prefill(input_ids)

    buf = generate_medusa_buffers([[0], [1], [2]], device=device)
    candidates, _ = generate_candidates(
        medusa_logits=medusa_last,
        logits=logits_last,
        tree_indices=buf["tree_indices"],
        retrieve_indices=buf["retrieve_indices"],
        temperature=0.0,
        fast=True,
    )
    if candidates.shape[0] > max_candidates:
        candidates = candidates[:max_candidates]
    X, L = candidates.shape

    attn_mask = torch.ones((X, input_ids.shape[1] + L), dtype=torch.long, device=device)
    attn_mask_chunk = torch.ones((X, L), dtype=torch.long, device=device)
    pos = torch.arange(input_ids.shape[1], input_ids.shape[1] + L, device=device).view(1, -1).expand(X, -1)

    # Get hidden_states for this layer from a batched forward (use as shared input)
    out = model(
        input_ids=candidates,
        attention_mask=attn_mask,
        past_key_values=model._repeat_lfm2_cache(pkv, X),
        position_ids=pos,
        cache_position=pos[0],
        use_cache=True,
        output_hidden_states=True,
        medusa_forward=False,
        return_dict=True,
    )
    hs = out.hidden_states[conv_layer_idx].clone()  # [X, L, H]
    print(f"  - hs input: {tuple(hs.shape)}")

    # Batched conv on identical inputs
    pkv_rep = model._repeat_lfm2_cache(pkv, X)
    out_b = conv(hs, pkv_rep, pos[0], attn_mask_chunk)
    out_b = out_b.detach()

    # Sequential conv on identical inputs
    outs = []
    for i in range(X):
        pkv_local = model._clone_lfm2_cache_1(pkv)
        out_s = conv(hs[i : i + 1], pkv_local, pos[0], attn_mask_chunk[i : i + 1])
        outs.append(out_s.detach())
    out_s = torch.cat(outs, dim=0)

    diff = (out_b - out_s).abs()
    print(f"  - conv_out max |batched-seq| = {float(diff.max().item()):.6f}")
    print(f"  - conv_out mean |batched-seq| = {float(diff.mean().item()):.6f}")
    print(f"  - out_b[0,0,:4]={out_b[0,0,:4].tolist()}")
    print(f"  - out_s[0,0,:4]={out_s[0,0,:4].tolist()}")

    def _cast_lfm2_cache(cache, dtype):
        if hasattr(cache, "key_cache"):
            for i, t in enumerate(cache.key_cache):
                if t is not None:
                    cache.key_cache[i] = t.to(dtype)
        if hasattr(cache, "value_cache"):
            for i, t in enumerate(cache.value_cache):
                if t is not None:
                    cache.value_cache[i] = t.to(dtype)
        if hasattr(cache, "conv_cache"):
            for i, t in enumerate(cache.conv_cache):
                if t is not None:
                    cache.conv_cache[i] = t.to(dtype)
        return cache

    # Repeat in float32 to check numerical sensitivity
    orig_conv_dtype = next(conv.parameters()).dtype if any(True for _ in conv.parameters()) else None
    conv.to(torch.float32)
    hs_f32 = hs.float()
    pkv_rep_f32 = _cast_lfm2_cache(model._repeat_lfm2_cache(pkv, X), torch.float32)
    out_b32 = conv(hs_f32, pkv_rep_f32, pos[0], attn_mask_chunk)
    out_b32 = out_b32.detach()

    outs32 = []
    for i in range(X):
        pkv_local32 = _cast_lfm2_cache(model._clone_lfm2_cache_1(pkv), torch.float32)
        out_s32 = conv(hs_f32[i : i + 1], pkv_local32, pos[0], attn_mask_chunk[i : i + 1])
        outs32.append(out_s32.detach())
    out_s32 = torch.cat(outs32, dim=0)

    diff32 = (out_b32 - out_s32).abs()
    print(f"  - conv_out fp32 max |batched-seq| = {float(diff32.max().item()):.6f}")
    print(f"  - conv_out fp32 mean |batched-seq| = {float(diff32.mean().item()):.6f}")
    print(f"  - out_b32[0,0,:4]={out_b32[0,0,:4].tolist()}")
    print(f"  - out_s32[0,0,:4]={out_s32[0,0,:4].tolist()}")
    if orig_conv_dtype is not None:
        conv.to(orig_conv_dtype)


@torch.inference_mode()
def check_conv_same_input_sweep(model, tokenizer, prompt, device, max_candidates: int = 3, max_layers: Optional[int] = None):
    """
    Run conv same-input equivalence across all conv layers (or first N) and report fp16/fp32 diffs.
    """
    print("\n[CHECK] conv same-input sweep (batched vs sequential)")
    # Force deterministic kernels for this sweep to isolate algorithmic vs numeric divergence
    det_prev = torch.are_deterministic_algorithms_enabled()
    cudnn_det_prev = torch.backends.cudnn.deterministic
    tf32_matmul_prev = torch.backends.cuda.matmul.allow_tf32
    tf32_cudnn_prev = torch.backends.cudnn.allow_tf32
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    conv_indices = [li for li, layer in enumerate(getattr(model.model, "layers", [])) if hasattr(layer, "conv")]
    if max_layers is not None:
        conv_indices = conv_indices[:max_layers]
    if not conv_indices:
        print("  - no conv layers found")
        return

    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    input_ids = inputs["input_ids"]
    medusa_last, logits_last, pkv = model._prefill(input_ids)

    buf = generate_medusa_buffers([[0], [1], [2]], device=device)
    candidates, _ = generate_candidates(
        medusa_logits=medusa_last,
        logits=logits_last,
        tree_indices=buf["tree_indices"],
        retrieve_indices=buf["retrieve_indices"],
        temperature=0.0,
        fast=True,
    )
    if candidates.shape[0] > max_candidates:
        candidates = candidates[:max_candidates]
    X, L = candidates.shape

    attn_mask = torch.ones((X, input_ids.shape[1] + L), dtype=torch.long, device=device)
    attn_mask_chunk = torch.ones((X, L), dtype=torch.long, device=device)
    pos = torch.arange(input_ids.shape[1], input_ids.shape[1] + L, device=device).view(1, -1).expand(X, -1)

    out = model(
        input_ids=candidates,
        attention_mask=attn_mask,
        past_key_values=model._repeat_lfm2_cache(pkv, X),
        position_ids=pos,
        cache_position=pos[0],
        use_cache=True,
        output_hidden_states=True,
        medusa_forward=False,
        return_dict=True,
    )
    hs_all = out.hidden_states

    def _cast_lfm2_cache(cache, dtype):
        if hasattr(cache, "key_cache"):
            for i, t in enumerate(cache.key_cache):
                if t is not None:
                    cache.key_cache[i] = t.to(dtype)
        if hasattr(cache, "value_cache"):
            for i, t in enumerate(cache.value_cache):
                if t is not None:
                    cache.value_cache[i] = t.to(dtype)
        if hasattr(cache, "conv_cache"):
            for i, t in enumerate(cache.conv_cache):
                if t is not None:
                    cache.conv_cache[i] = t.to(dtype)
        return cache

    for conv_idx in conv_indices:
        conv = model.model.layers[conv_idx].conv
        hs = hs_all[conv_idx].clone()
        print(f"  - conv layer {conv_idx:02d} hs={tuple(hs.shape)}")

        # fp16/whatever conv dtype
        pkv_rep = model._repeat_lfm2_cache(pkv, X)
        out_b = conv(hs, pkv_rep, pos[0], attn_mask_chunk).detach()
        outs = []
        for i in range(X):
            pkv_local = model._clone_lfm2_cache_1(pkv)
            outs.append(conv(hs[i : i + 1], pkv_local, pos[0], attn_mask_chunk[i : i + 1]).detach())
        out_s = torch.cat(outs, dim=0)
        diff = (out_b - out_s).abs()
        print(f"    - fp16 max |b-s| = {float(diff.max().item()):.6f} mean = {float(diff.mean().item()):.6f}")

        # fp32 pass
        orig_conv_dtype = next(conv.parameters()).dtype if any(True for _ in conv.parameters()) else None
        conv.to(torch.float32)
        hs_f32 = hs.float()
        pkv_rep_f32 = _cast_lfm2_cache(model._repeat_lfm2_cache(pkv, X), torch.float32)
        out_b32 = conv(hs_f32, pkv_rep_f32, pos[0], attn_mask_chunk).detach()
        outs32 = []
        for i in range(X):
            pkv_local32 = _cast_lfm2_cache(model._clone_lfm2_cache_1(pkv), torch.float32)
            outs32.append(conv(hs_f32[i : i + 1], pkv_local32, pos[0], attn_mask_chunk[i : i + 1]).detach())
        out_s32 = torch.cat(outs32, dim=0)
        diff32 = (out_b32 - out_s32).abs()
        print(f"    - fp32 max |b-s| = {float(diff32.max().item()):.6f} mean = {float(diff32.mean().item()):.6f}")
        if orig_conv_dtype is not None:
            conv.to(orig_conv_dtype)

    # Restore determinism settings
    torch.use_deterministic_algorithms(det_prev)
    torch.backends.cudnn.deterministic = cudnn_det_prev
    torch.backends.cuda.matmul.allow_tf32 = tf32_matmul_prev
    torch.backends.cudnn.allow_tf32 = tf32_cudnn_prev


@torch.inference_mode()
def check_attention_same_input_equiv(model, tokenizer, prompt, device, attn_layer_idx: Optional[int] = None, max_candidates: int = 3):
    """
    Feed identical hidden_states into attention module (batched vs sequential) and compare outputs.
    Best-effort: uses layer.full_attention/self_attn/attention/attn if present.
    """
    print("\n[CHECK] attention same-input equivalence (batched vs sequential)")
    attn_indices = model._attention_layer_indices()
    if not attn_indices:
        print("  - no attention layers found")
        return
    if attn_layer_idx is None:
        attn_layer_idx = attn_indices[0]
    if attn_layer_idx not in attn_indices:
        print(f"  - layer {attn_layer_idx} is not attention; available: {attn_indices[:8]}...")
        return
    layer = model.model.layers[attn_layer_idx]
    attn_mod = None
    for name in ("full_attention", "self_attn", "attention", "attn"):
        if hasattr(layer, name):
            attn_mod = getattr(layer, name)
            break
    if attn_mod is None:
        print(f"  - attention module not found on layer {attn_layer_idx}")
        return

    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    input_ids = inputs["input_ids"]
    medusa_last, logits_last, pkv = model._prefill(input_ids)

    buf = generate_medusa_buffers([[0], [1], [2]], device=device)
    candidates, _ = generate_candidates(
        medusa_logits=medusa_last,
        logits=logits_last,
        tree_indices=buf["tree_indices"],
        retrieve_indices=buf["retrieve_indices"],
        temperature=0.0,
        fast=True,
    )
    if candidates.shape[0] > max_candidates:
        candidates = candidates[:max_candidates]
    X, L = candidates.shape

    attn_mask = torch.ones((X, input_ids.shape[1] + L), dtype=torch.long, device=device)
    pos = torch.arange(input_ids.shape[1], input_ids.shape[1] + L, device=device).view(1, -1).expand(X, -1)

    out = model(
        input_ids=candidates,
        attention_mask=attn_mask,
        past_key_values=model._repeat_lfm2_cache(pkv, X),
        position_ids=pos,
        cache_position=pos[0],
        use_cache=True,
        output_hidden_states=True,
        medusa_forward=False,
        return_dict=True,
    )
    hs = out.hidden_states[attn_layer_idx].clone()
    print(f"  - attn layer idx: {attn_layer_idx}")
    print(f"  - hs input: {tuple(hs.shape)}")

    try:
        pkv_rep = model._repeat_lfm2_cache(pkv, X)
        out_b = attn_mod(hs, pkv_rep, pos[0], attn_mask)
        out_b = out_b.detach()
        outs = []
        for i in range(X):
            pkv_local = model._clone_lfm2_cache_1(pkv)
            outs.append(attn_mod(hs[i : i + 1], pkv_local, pos[0], attn_mask[i : i + 1]).detach())
        out_s = torch.cat(outs, dim=0)
        diff = (out_b - out_s).abs()
        print(f"  - attn_out max |batched-seq| = {float(diff.max().item()):.6f}")
        print(f"  - attn_out mean |batched-seq| = {float(diff.mean().item()):.6f}")
    except Exception as e:
        print(f"  - attention same-input failed: {type(e).__name__}: {e}")
def check_medusa_single_pass(model, tokenizer, prompt, device):
    """
    Run Medusa with single-pass cache select (no replay).
    Requires patched conv chunk path for correctness.
    """
    print("\n[CHECK] medusa single-pass (no replay)")
    choices = get_medusa_choices(
        getattr(model, "_medusa_choices_preset", "small"),
        getattr(model, "_medusa_choices_custom_path", None),
    )
    _validate_medusa_choices(choices, num_heads=model.medusa_num_heads, topk=TOPK)
    max_depth = max(len(c) for c in choices)
    print(f"  - choices: count={len(choices)} max_depth={max_depth} TOPK={TOPK}")
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    input_ids = inputs["input_ids"]
    print(f"  - prompt: {prompt!r}")
    _print_tensor("input_ids", input_ids)
    prompt_len = int(input_ids.shape[1])

    t0 = time.perf_counter()
    out_ids, stats = model.medusa_generate(
        input_ids,
        medusa_choices=choices,
        temperature=0.0,
        max_new_tokens=32,
        debug=True,
        debug_diffs=getattr(model, "_debug_diffs", False),
        cache_strategy="probe_branch_cache",
        return_stats=True,
        verify_mode="batched",
        replay_mode="chunk",
        single_pass_cache=True,
        gate_enable=getattr(model, "_gate_enable", False),
        gate_top1=getattr(model, "_gate_top1", 0.0),
        gate_entropy=getattr(model, "_gate_entropy", 1e9),
        gate_skip_medusa=getattr(model, "_gate_skip_medusa", False),
    )
    t1 = time.perf_counter()
    dt = float(t1 - t0)
    gen_tokens = int(out_ids.shape[1] - prompt_len)
    print(f"  - time (s): {dt:.4f}")
    print(f"  - generated tokens: {gen_tokens}")
    if dt > 0:
        print(f"  - tokens/s: {gen_tokens / dt:.2f}")
    _format_stats("medusa single-pass", stats, prompt_len, out_ids)
    gen = tokenizer.decode(out_ids[0, prompt_len:], skip_special_tokens=True)
    print(f"  - output: {gen[:160]!r}")

    print("\n[MEDUSA] single-pass + slow verify (no replay)")
    t0b = time.perf_counter()
    out_ids_b, stats_b = model.medusa_generate(
        input_ids,
        medusa_choices=choices,
        temperature=0.0,
        max_new_tokens=32,
        debug=False,
        debug_diffs=getattr(model, "_debug_diffs", False),
        cache_strategy="probe_branch_cache",
        return_stats=True,
        verify_mode="slow",
        replay_mode="chunk",
        single_pass_cache=True,
        gate_enable=getattr(model, "_gate_enable", False),
        gate_top1=getattr(model, "_gate_top1", 0.0),
        gate_entropy=getattr(model, "_gate_entropy", 1e9),
        gate_skip_medusa=getattr(model, "_gate_skip_medusa", False),
    )
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()
    t1b = time.perf_counter()
    dtb = float(t1b - t0b)
    gen_tokens_b = int(out_ids_b.shape[1] - prompt_len)
    print(f"  - time (s): {dtb:.4f}")
    print(f"  - generated tokens: {gen_tokens_b}")
    if dtb > 0:
        print(f"  - tokens/s: {gen_tokens_b / dtb:.2f}")
    _format_stats("medusa single-pass slow-verify", stats_b, prompt_len, out_ids_b)
    gen_b = tokenizer.decode(out_ids_b[0, prompt_len:], skip_special_tokens=True)
    print(f"  - output: {gen_b[:160]!r}")

    # Baseline greedy for comparison (same prompt, same max_new_tokens)
    print("\n[BASELINE] greedy generate() timing")
    t2 = time.perf_counter()
    base_ids = model.generate(
        input_ids=input_ids,
        max_new_tokens=32,
        do_sample=False,
        use_cache=True,
    )
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()
    t3 = time.perf_counter()
    base_dt = float(t3 - t2)
    base_tokens = int(base_ids.shape[1] - prompt_len)
    print(f"  - time (s): {base_dt:.4f}")
    print(f"  - generated tokens: {base_tokens}")
    if base_dt > 0:
        print(f"  - tokens/s: {base_tokens / base_dt:.2f}")
    base_text = tokenizer.decode(base_ids[0, prompt_len:], skip_special_tokens=True)
    print(f"  - output: {base_text[:160]!r}")

    # Medusa replay (safe) for correctness comparison
    print("\n[MEDUSA] replay (safe) timing")
    t4 = time.perf_counter()
    replay_ids, replay_stats = model.medusa_generate(
        input_ids,
        medusa_choices=choices,
        temperature=0.0,
        max_new_tokens=32,
        debug=False,
        debug_diffs=getattr(model, "_debug_diffs", False),
        cache_strategy="replay",
        return_stats=True,
        verify_mode="slow",
        replay_mode="chunk",
        single_pass_cache=False,
        gate_enable=getattr(model, "_gate_enable", False),
        gate_top1=getattr(model, "_gate_top1", 0.0),
        gate_entropy=getattr(model, "_gate_entropy", 1e9),
        gate_skip_medusa=getattr(model, "_gate_skip_medusa", False),
    )
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()
    t5 = time.perf_counter()
    replay_dt = float(t5 - t4)
    replay_tokens = int(replay_ids.shape[1] - prompt_len)
    print(f"  - time (s): {replay_dt:.4f}")
    print(f"  - generated tokens: {replay_tokens}")
    if replay_dt > 0:
        print(f"  - tokens/s: {replay_tokens / replay_dt:.2f}")
    _format_stats("medusa replay", replay_stats, prompt_len, replay_ids)
    replay_text = tokenizer.decode(replay_ids[0, prompt_len:], skip_special_tokens=True)
    print(f"  - output: {replay_text[:160]!r}")


def _format_stats(tag: str, stats: Dict[str, Any] | None, prompt_len: int, out_ids: torch.Tensor) -> None:
    if stats is None:
        return
    print(f"\n[STATS] {tag}")
    print(f"  - generated tokens: {int(out_ids.shape[1] - prompt_len)}")
    print(f"  - steps: {stats.get('steps')}")
    print(f"  - avg accept len: {stats.get('avg_accept_len')}")
    print(f"  - avg candidates X: {stats.get('avg_X')}")
    print(f"  - avg candidates L: {stats.get('avg_L')}")
    print(f"  - verify time (s): {stats.get('t_verify_s'):.4f}" if stats.get("t_verify_s") is not None else "  - verify time (s): n/a")
    print(f"  - replay time (s): {stats.get('t_replay_s'):.4f}" if stats.get("t_replay_s") is not None else "  - replay time (s): n/a")
    if stats.get("t_debug_diff_s") is not None:
        print(f"  - debug diff time (s): {stats.get('t_debug_diff_s'):.4f}")
    if stats.get("avg_cache_batched_mb") is not None:
        print(f"  - avg batched cache (MB): {stats.get('avg_cache_batched_mb'):.3f}")
    if stats.get("avg_cache_best_row_mb") is not None:
        print(f"  - avg best-row cache (MB): {stats.get('avg_cache_best_row_mb'):.3f}")
    if stats.get("accepted_lengths") is not None:
        print(f"  - accepted_lengths: {stats.get('accepted_lengths')}")
    if stats.get("gate_used_depth1") is not None:
        used = [int(x) for x in stats.get("gate_used_depth1") if x is not None]
        if len(used) > 0:
            frac = 100.0 * sum(used) / max(len(used), 1)
            print(f"  - gate depth1 ratio: {frac:.1f}% ({sum(used)}/{len(used)})")
        avg_top1 = stats.get("gate_avg_top1")
        avg_entropy = stats.get("gate_avg_entropy")
        if isinstance(avg_top1, list) and len(avg_top1) > 0:
            vals = [v for v in avg_top1 if v is not None]
            if vals:
                print(f"  - gate avg top1: {sum(vals)/len(vals):.4f}")
        if isinstance(avg_entropy, list) and len(avg_entropy) > 0:
            vals = [v for v in avg_entropy if v is not None]
            if vals:
                print(f"  - gate avg entropy: {sum(vals)/len(vals):.4f}")

# -------------------------
# Step-by-step checks
# -------------------------
def check_forward(model: MedusaLfm2Model, tokenizer: AutoTokenizer, prompt: str):
    print("\n[CHECK] forward(medusa_forward=True)")
    print(f"  - prompt: {prompt!r}")
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    input_ids = inputs["input_ids"]
    _print_tensor("input_ids", input_ids)

    attn = torch.ones_like(input_ids, dtype=torch.long, device=model.device)
    medusa_logits, outputs, logits = model(
        input_ids=input_ids,
        attention_mask=attn,
        use_cache=True,
        medusa_forward=True,
        return_dict=True,
    )

    print("logits:", tuple(logits.shape), "expected [B,T,V]")
    print("medusa_logits:", tuple(medusa_logits.shape), "expected [H,B,T,V]")
    assert logits.dim() == 3
    assert medusa_logits.dim() == 4
    assert medusa_logits.shape[1] == logits.shape[0]
    _print_cache_summary(outputs.past_key_values, tag="forward cache", max_layers=3)


def check_buffers(device: str):
    print("\n[CHECK] generate_medusa_buffers()")
    choices = [[0], [1], [2], [0, 0], [0, 1], [0, 0, 0], [0, 0, 1]]
    _validate_medusa_choices(choices, num_heads=3, topk=TOPK)
    buf = generate_medusa_buffers(choices, device=device)
    for k, v in buf.items():
        print(k, tuple(v.shape))
    assert buf["tree_indices"].dim() == 1
    assert buf["retrieve_indices"].dim() == 2


def check_candidates(model: MedusaLfm2Model, tokenizer: AutoTokenizer, prompt: str, device: str):
    print("\n[CHECK] generate_candidates()")
    choices = [[0], [1], [2], [0, 0], [0, 1], [0, 0, 0], [0, 0, 1]]
    _validate_medusa_choices(choices, num_heads=model.medusa_num_heads, topk=TOPK)
    buf = generate_medusa_buffers(choices, device=device)

    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    input_ids = inputs["input_ids"]
    medusa_last, logits_last, pkv = model._prefill(input_ids)
    print(f"  - prompt: {prompt!r}")
    _print_tensor("input_ids", input_ids)
    _print_tensor("logits_last", logits_last)
    _print_tensor("medusa_last", medusa_last)
    _print_cache_summary(pkv, tag="prefill cache", max_layers=3)

    cart, tree = generate_candidates(
        medusa_logits=medusa_last,
        logits=logits_last,
        tree_indices=buf["tree_indices"],
        retrieve_indices=buf["retrieve_indices"],
        temperature=0.0,
        fast=True,
    )
    print("cart_candidates:", tuple(cart.shape), "expected [X,L]")
    print("tree_candidates:", tuple(tree.shape), "expected [1,medusa_len]")
    assert cart.dim() == 2
    assert tree.dim() == 2
    print(f"  - cart[0][:8] = {cart[0, : min(8, cart.shape[1])].tolist()}")


def check_verify(model: MedusaLfm2Model, tokenizer: AutoTokenizer, prompt: str, device: str):
    print("\n[CHECK] slow verification shapes")
    choices = [[0], [1], [2], [0, 0], [0, 1], [0, 0, 0], [0, 0, 1]]
    _validate_medusa_choices(choices, num_heads=model.medusa_num_heads, topk=TOPK)
    buf = generate_medusa_buffers(choices, device=device)

    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    input_ids = inputs["input_ids"]
    print(f"  - prompt: {prompt!r}")
    _print_tensor("input_ids", input_ids)
    medusa_last, logits_last, pkv = model._prefill(input_ids)
    _print_cache_summary(pkv, tag="prefill cache", max_layers=3)

    cart, tree = generate_candidates(
        medusa_logits=medusa_last,
        logits=logits_last,
        tree_indices=buf["tree_indices"],
        retrieve_indices=buf["retrieve_indices"],
        temperature=0.0,
        fast=True,
    )
    prefix_len = int(input_ids.shape[1])
    logits_tree = model._verify_candidates_slow(prefix_len, cart, pkv)
    print("logits_tree:", tuple(logits_tree.shape), "expected [X,L,V]")
    assert logits_tree.dim() == 3
    assert logits_tree.shape[0] == cart.shape[0]
    assert logits_tree.shape[1] == cart.shape[1]


def check_generate(model: MedusaLfm2Model, tokenizer: AutoTokenizer, prompt: str, device: str):
    print("\n[CHECK] medusa_generate() end-to-end (safe replay)")
    choices = [[0], [1], [2], [0, 0], [0, 1], [0, 0, 0], [0, 0, 1]]
    _validate_medusa_choices(choices, num_heads=model.medusa_num_heads, topk=TOPK)
    print(f"  - choices: count={len(choices)} max_depth={max(len(c) for c in choices)} TOPK={TOPK}")
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    print(f"  - prompt: {prompt!r}")
    _print_tensor("input_ids", inputs["input_ids"])
    out_ids = model.medusa_generate(
        inputs["input_ids"],
        medusa_choices=choices,
        temperature=0.0,
        max_new_tokens=20,
        debug=True,
        gate_enable=getattr(model, "_gate_enable", False),
        gate_top1=getattr(model, "_gate_top1", 0.0),
        gate_entropy=getattr(model, "_gate_entropy", 1e9),
        gate_skip_medusa=getattr(model, "_gate_skip_medusa", False),
    )
    gen = out_ids[0, inputs["input_ids"].shape[1] :]
    print("generated:", tokenizer.decode(gen, skip_special_tokens=True))


def check_medusa_head_info(medusa_head_path: str):
    print("\n[CHECK] medusa head checkpoint info")
    sd = safe_load_file(medusa_head_path)
    keys = sorted(sd.keys())
    print(f"  - num keys: {len(keys)}")
    print(f"  - first 10 keys: {keys[:10]}")
    print(f"  - last 10 keys: {keys[-10:]}")
    heads = set()
    per_head_layers = {}
    for k in keys:
        if k.startswith("medusa_head."):
            k2 = k[len("medusa_head.") :]
        else:
            k2 = k
        parts = k2.split(".")
        if len(parts) >= 2 and parts[0].isdigit() and parts[1].isdigit():
            h = int(parts[0])
            l = int(parts[1])
            heads.add(h)
            per_head_layers.setdefault(h, set()).add(l)
    print(f"  - inferred heads: {sorted(heads)} (count={len(heads)})")
    print(f"  - per-head layer indices: { {h: sorted(list(v)) for h, v in per_head_layers.items()} }")


def get_medusa_choices(preset: str, custom_path: Optional[str] = None) -> List[List[int]]:
    """
    Preset Medusa choices (tree paths).
    small: depth1 only (X=3, L=2)
    medium: depth1 + depth2 (X=12, L=3)
    large: depth1 + depth2 + depth3 (X=39, L=4)
    custom: load from a python/json file (e.g. plots/.../best_medusa_choices.py)
    """
    preset = (preset or "small").lower()
    if preset == "small":
        return [[0], [1], [2]]
    if preset == "medium":
        choices = [[0], [1], [2]]
        for a in range(3):
            for b in range(3):
                choices.append([a, b])
        return choices
    if preset == "large":
        choices = [[0], [1], [2]]
        for a in range(3):
            for b in range(3):
                choices.append([a, b])
        for a in range(3):
            for b in range(3):
                for c in range(3):
                    choices.append([a, b, c])
        return choices
    if preset == "custom":
        path = custom_path or "plots/medusa_tree_calibration/best_medusa_choices.py"
        if not os.path.exists(path):
            raise ValueError(
                f"Custom medusa choices file not found: {path}. "
                "Run calibrate_medusa_choices.py first or pass --medusa_choices_custom_path."
            )

        if path.endswith(".json"):
            with open(path, "r") as f:
                payload = json.load(f)
            if isinstance(payload, dict):
                if "MEDUSA_CHOICES" in payload:
                    choices = payload["MEDUSA_CHOICES"]
                elif "choices" in payload:
                    choices = payload["choices"]
                else:
                    raise ValueError(
                        f"JSON custom choices file {path} must contain 'MEDUSA_CHOICES' or 'choices'."
                    )
            else:
                choices = payload
        else:
            data = runpy.run_path(path)
            if "MEDUSA_CHOICES" not in data:
                raise ValueError(
                    f"Python custom choices file {path} must define MEDUSA_CHOICES."
                )
            choices = data["MEDUSA_CHOICES"]

        if not isinstance(choices, (list, tuple)):
            raise ValueError(
                f"Custom medusa choices in {path} must be a list/tuple, got {type(choices).__name__}."
            )
        out: List[List[int]] = []
        for row in choices:
            if not isinstance(row, (list, tuple)):
                raise ValueError(
                    f"Each custom medusa path in {path} must be list/tuple, got {type(row).__name__}."
                )
            out.append([int(x) for x in row])
        return out
    raise ValueError(f"Unknown medusa_choices preset: {preset}")


# -------------------------
# CLI
# -------------------------
def main():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--model_dir", type=str, required=True)
    parser.add_argument(
        "--medusa_head_path",
        type=str,
        default="checkpoints/lfm2_medusa_heads/3389/medusa_head.safetensors",
    )
    parser.add_argument("--prompt", type=str, default="Write a short poem about silicon chips.")
    parser.add_argument("--local_files_only", action="store_true", default=True)
    parser.add_argument("--check", type=str, default="forward",
                        choices=[
                            "forward",
                            "buffers",
                            "candidates",
                            "verify",
                            "verify_batched",
                            "verify_compare",
                            "verify_vs_full",
                            "verify_vs_full_layerwise",
                            "single_pass_vs_replay_layerwise",
                            "generate",
                            "medusa_head_info",
                            "conv_chunk",
                            "single_pass",
                            "single_pass_patched",
                            "medusa_single_pass",
                            "layer_diffs",
                            "cache_diagram",
                            "conv_cache_equiv",
                            "layerwise_full",
                            "conv_internal",
                            "conv_same_input",
                            "conv_same_input_sweep",
                            "attn_same_input",
                        ])
    parser.add_argument("--conv_chunk_T", type=int, default=5)
    parser.add_argument("--conv_chunk_paths", type=int, default=1)
    parser.add_argument("--conv_chunk_iters", type=int, default=10)
    parser.add_argument("--conv_internal_layer", type=int, default=None, help="Conv layer index to instrument in conv_internal")
    parser.add_argument(
        "--deterministic",
        action="store_true",
        help="Enable deterministic kernels (requires CUBLAS_WORKSPACE_CONFIG for CUDA >= 10.2).",
    )
    parser.add_argument(
        "--conv_chunk_patch",
        action="store_true",
        help="Patch LFM2 conv to chunk-equivalent FIR for seqlen>1 (correctness for cache-based verify).",
    )
    parser.add_argument(
        "--no_conv_patch_store_steps",
        action="store_true",
        help="Disable storing per-step conv cache states in the conv patch (can speed verify, may force replay when accept_len<L).",
    )
    parser.add_argument(
        "--conv_patch_sync_timing",
        action="store_true",
        help="Synchronize CUDA around conv patch timing buckets (more accurate attribution, much slower).",
    )
    parser.add_argument(
        "--conv_chunk_impl",
        type=str,
        default="baseline",
        choices=["baseline", "layout_opt"],
        help="Conv chunk implementation used by patch_lfm2_conv_chunk.",
    )
    parser.add_argument(
        "--conv_chunk_patch_variant",
        type=str,
        default="alt",
        choices=["current", "alt"],
        help="Conv patch function variant: current (existing) or alt (BHT+steps optimization).",
    )
    parser.add_argument(
        "--no_conv_chunk_patch",
        action="store_true",
        help="Disable conv chunk patch (debug only).",
    )
    parser.add_argument(
        "--prompt_template",
        type=str,
        default=None,
        help="Optional prompt template. Use {prompt} placeholder. Example: 'Instruction:\\n{prompt}\\nResponse:\\n'",
    )
    parser.add_argument(
        "--prompt_ultrachat",
        action="store_true",
        help="Use a prompt from UltraChat dataset (local file in repo).",
    )
    parser.add_argument(
        "--ultrachat_path",
        type=str,
        default="ultrachat_5k.json",
        help="Path to UltraChat JSON (list of conversations).",
    )
    parser.add_argument(
        "--ultrachat_index",
        type=int,
        default=0,
        help="Conversation index to use from UltraChat dataset.",
    )
    parser.add_argument(
        "--debug_diffs",
        action="store_true",
        help="When using batched verify, compare to slow verify at each step and print max/mean diffs.",
    )
    parser.add_argument(
        "--gate_enable",
        action="store_true",
        help="Enable simple gating to reduce Medusa tree depth based on head confidence.",
    )
    parser.add_argument(
        "--gate_top1",
        type=float,
        default=0.0,
        help="Gate threshold on average head top-1 probability (use depth-1 if below).",
    )
    parser.add_argument(
        "--gate_entropy",
        type=float,
        default=1e9,
        help="Gate threshold on average head entropy (use depth-1 if above).",
    )
    parser.add_argument(
        "--gate_skip_medusa",
        action="store_true",
        help="When gate fires, skip Medusa and fall back to greedy 1-token step.",
    )
    parser.add_argument(
        "--gate_compare",
        action="store_true",
        help="When gate is enabled, also run a non-gated single-pass run for timing comparison.",
    )
    parser.add_argument(
        "--medusa_choices_preset",
        type=str,
        default="small",
        choices=["small", "medium", "large", "custom"],
        help="Preset for medusa choices: small/medium/large/custom",
    )
    parser.add_argument(
        "--medusa_choices_custom_path",
        type=str,
        default="plots/medusa_tree_calibration/best_medusa_choices.py",
        help="Path used when --medusa_choices_preset custom (python file with MEDUSA_CHOICES, or json).",
    )
    args = parser.parse_args()

    det_prev = None
    cudnn_det_prev = None
    tf32_matmul_prev = None
    tf32_cudnn_prev = None
    if args.deterministic:
        if "CUBLAS_WORKSPACE_CONFIG" not in os.environ:
            print("⚠️  --deterministic set but CUBLAS_WORKSPACE_CONFIG is not set.")
            print("   Example: CUBLAS_WORKSPACE_CONFIG=:4096:8 python ... --deterministic")
        det_prev = torch.are_deterministic_algorithms_enabled()
        cudnn_det_prev = torch.backends.cudnn.deterministic
        tf32_matmul_prev = torch.backends.cuda.matmul.allow_tf32
        tf32_cudnn_prev = torch.backends.cudnn.allow_tf32
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.deterministic = True
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32

    print(f"Loading base model from: {args.model_dir}")
    model = MedusaLfm2Model.from_pretrained(
        args.model_dir,
        torch_dtype=dtype,
        device_map="auto" if device == "cuda" else None,
        local_files_only=args.local_files_only,
    )
    model.eval()

    tokenizer = AutoTokenizer.from_pretrained(
        args.model_dir,
        local_files_only=args.local_files_only,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    if args.medusa_head_path is not None:
        print(f"Loading medusa heads from: {args.medusa_head_path}")
        model.load_medusa_heads(args.medusa_head_path, strict=False)
        print(f"[medusa_head] heads={model.medusa_num_heads} layers={model.medusa_num_layers}")
    model._medusa_choices_preset = args.medusa_choices_preset
    model._medusa_choices_custom_path = args.medusa_choices_custom_path
    model._gate_enable = bool(args.gate_enable)
    model._gate_top1 = float(args.gate_top1)
    model._gate_entropy = float(args.gate_entropy)
    model._gate_skip_medusa = bool(args.gate_skip_medusa)
    model._gate_compare = bool(args.gate_compare)
    model._debug_diffs = bool(args.debug_diffs)
    model._conv_patch_store_steps = not bool(args.no_conv_patch_store_steps)
    model._conv_patch_sync_timing = bool(args.conv_patch_sync_timing)
    model._conv_chunk_impl = str(args.conv_chunk_impl)
    model._conv_chunk_patch_variant = str(args.conv_chunk_patch_variant)

    # Override prompt from UltraChat if requested
    if args.prompt_ultrachat:
        try:
            with open(args.ultrachat_path, "r") as f:
                data = json.load(f)
            if not isinstance(data, list) or not data:
                raise ValueError("UltraChat JSON should be a non-empty list")
            convo = data[int(args.ultrachat_index) % len(data)]
            if not isinstance(convo, list):
                raise ValueError("UltraChat conversation entry should be a list of turns")
            user_turn = None
            for turn in convo:
                if isinstance(turn, dict) and turn.get("role") == "user":
                    user_turn = turn.get("content")
                    break
            if not user_turn:
                raise ValueError("No user turn found in selected UltraChat conversation")
            args.prompt = user_turn
            print(f"[prompt] Using UltraChat index={args.ultrachat_index} from {args.ultrachat_path}")
        except Exception as exc:
            print(f"⚠️  Failed to load UltraChat prompt: {exc}")
    elif args.check == "verify_compare":
        # Use a dataset-aligned prompt by default for the main comparison check.
        try:
            with open("ultrachat_5k.json", "r") as f:
                data = json.load(f)
            convo = data[0] if isinstance(data, list) and data else None
            if isinstance(convo, list):
                for turn in convo:
                    if isinstance(turn, dict) and turn.get("role") == "user":
                        args.prompt = turn.get("content")
                        print("[prompt] Using UltraChat default prompt (index=0)")
                        break
        except Exception:
            pass

    # Apply prompt template if provided
    if args.prompt_template:
        if "{prompt}" not in args.prompt_template:
            print("⚠️  --prompt_template missing {prompt} placeholder; using raw prompt.")
        else:
            args.prompt = args.prompt_template.format(prompt=args.prompt)

    # Default to conv chunk patch unless explicitly disabled
    if not args.no_conv_chunk_patch:
        apply_lfm2_conv_chunk_patch(model)

    if args.check == "forward":
        check_forward(model, tokenizer, args.prompt)
    elif args.check == "buffers":
        check_buffers(device=device)
    elif args.check == "candidates":
        check_candidates(model, tokenizer, args.prompt, device=device)
    elif args.check == "verify":
        check_verify(model, tokenizer, args.prompt, device=device)
    elif args.check == "verify_batched":
        check_verify_batched_matches_slow(model, tokenizer, args.prompt, device=device)
    elif args.check == "verify_compare":
        check_verify_compare(model, tokenizer, args.prompt, device=device)
    elif args.check == "verify_vs_full":
        check_verify_vs_full(model, tokenizer, args.prompt, device=device)
    elif args.check == "verify_vs_full_layerwise":
        check_verify_vs_full_layerwise(model, tokenizer, args.prompt, device=device)
    elif args.check == "single_pass_vs_replay_layerwise":
        check_single_pass_vs_replay_layerwise(model, tokenizer, args.prompt, device=device)
    elif args.check == "generate":
        check_generate(model, tokenizer, args.prompt, device=device)
    elif args.check == "medusa_head_info":
        if args.medusa_head_path is None:
            raise ValueError("--check medusa_head_info requires --medusa_head_path")
        check_medusa_head_info(args.medusa_head_path)
    elif args.check == "conv_chunk":
        check_conv_chunk_equivalence(
            model,
            device=device,
            T=args.conv_chunk_T,
            paths=args.conv_chunk_paths,
            iters=args.conv_chunk_iters,
        )
    elif args.check == "single_pass":
        check_single_pass_equivalence(model, tokenizer, args.prompt, device=device)
    elif args.check == "single_pass_patched":
        apply_lfm2_conv_chunk_patch(model)
        check_single_pass_equivalence(model, tokenizer, args.prompt, device=device)
    elif args.check == "medusa_single_pass":
        apply_lfm2_conv_chunk_patch(model)
        check_medusa_single_pass(model, tokenizer, args.prompt, device=device)
    elif args.check == "layer_diffs":
        check_layer_type_logit_diffs(model, tokenizer, args.prompt, device=device)
    elif args.check == "cache_diagram":
        check_cache_flow_diagram(model, tokenizer, args.prompt, device=device)
    elif args.check == "conv_cache_equiv":
        check_conv_cache_batched_vs_slow(model, tokenizer, args.prompt, device=device)
    elif args.check == "layerwise_full":
        check_layerwise_batched_vs_slow(model, tokenizer, args.prompt, device=device)
    elif args.check == "conv_internal":
        check_conv_internal_batched_vs_slow(
            model,
            tokenizer,
            args.prompt,
            device=device,
            conv_layer_idx=args.conv_internal_layer,
        )
    elif args.check == "conv_same_input":
        check_conv_same_input_equiv(model, tokenizer, args.prompt, device=device, conv_layer_idx=args.conv_internal_layer or 0)
    elif args.check == "conv_same_input_sweep":
        check_conv_same_input_sweep(model, tokenizer, args.prompt, device=device)
    elif args.check == "attn_same_input":
        check_attention_same_input_equiv(model, tokenizer, args.prompt, device=device, attn_layer_idx=args.conv_internal_layer)

    if args.deterministic and det_prev is not None:
        torch.use_deterministic_algorithms(det_prev)
        torch.backends.cudnn.deterministic = cudnn_det_prev
        torch.backends.cuda.matmul.allow_tf32 = tf32_matmul_prev
        torch.backends.cudnn.allow_tf32 = tf32_cudnn_prev

    print("\nDone.")


if __name__ == "__main__":
    main()
