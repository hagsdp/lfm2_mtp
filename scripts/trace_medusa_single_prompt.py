#!/usr/bin/env python3
"""
Trace Medusa acceptance decisions for a single prompt and compare against greedy baseline.

This script reuses logic from scripts/medusa_lfm2_selfcontained.py and adds verbose
step-by-step tracing:
- drafter candidates and candidate-path metadata
- evaluate_posterior acceptance masks/lengths
- chosen best row + accepted tokens
- per-token compare vs baseline greedy continuation
- optional verify-logits vs full-forward-logits diff on chosen row

Example:
python3 scripts/trace_medusa_single_prompt.py \
  --model_dir models/LFM2-2.6B \
  --medusa_head_path checkpoints/lfm2_medusa_heads/3389/medusa_head.safetensors \
  --medusa_choices_preset custom \
  --medusa_choices_custom_path plots/medusa_tree_calibration/best_medusa_choices1.py \
  --prompt_ultrachat --ultrachat_path summarization_cnn_dm_2k.json --ultrachat_index 61 \
  --conv_chunk_patch --conv_chunk_impl baseline --conv_chunk_patch_variant current \
  --max_new_tokens 64 \
  --rows_to_print 10 \
  --print_text \
  --compare_full_forward \
  --json_out out/traces/trace_idx61_current.json
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
from transformers import AutoTokenizer

import medusa_lfm2_selfcontained as msc


def _fmt_text(text: str, max_chars: int = 80) -> str:
    s = text.replace("\n", "\\n")
    if max_chars > 0 and len(s) > max_chars:
        return s[: max_chars - 3] + "..."
    return s


def _token_repr(tokenizer: AutoTokenizer, token_id: int) -> str:
    piece = tokenizer.decode([int(token_id)], skip_special_tokens=False)
    return _fmt_text(repr(piece), max_chars=120)


def _topk_from_logits(logits_1d: torch.Tensor, k: int) -> List[Dict[str, Any]]:
    probs = torch.softmax(logits_1d.float(), dim=-1)
    k = max(1, min(int(k), int(probs.shape[-1])))
    vals, idx = torch.topk(probs, k=k, dim=-1)
    out: List[Dict[str, Any]] = []
    for p, i in zip(vals.tolist(), idx.tolist()):
        out.append({"token_id": int(i), "prob": float(p)})
    return out


def _attach_token_text(tokenizer: AutoTokenizer, topk_rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for row in topk_rows:
        item = dict(row)
        item["token_text"] = _token_repr(tokenizer, int(item["token_id"]))
        out.append(item)
    return out


def _load_prompt(args: argparse.Namespace) -> str:
    prompt = args.prompt
    if args.prompt_ultrachat:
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
        prompt = user_turn
    if args.prompt_template:
        if "{prompt}" not in args.prompt_template:
            print("[warn] --prompt_template missing {prompt}; using raw prompt.")
        else:
            prompt = args.prompt_template.format(prompt=prompt)
    return prompt


def _candidate_path_info(
    retrieve_indices_row: torch.Tensor,
    sorted_choices: List[List[int]],
) -> Dict[str, Any]:
    chain: List[List[int]] = []
    for raw in retrieve_indices_row.tolist():
        ridx = int(raw)
        if ridx <= 0:
            continue
        idx0 = ridx - 1
        if 0 <= idx0 < len(sorted_choices):
            chain.append(sorted_choices[idx0])
    final_path = chain[-1] if chain else []
    return {"chain": chain, "final_path": final_path}


def _greedy_accept_debug(logits_tree: torch.Tensor, candidates: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    For temperature=0 path in evaluate_posterior:
      posterior_mask = (candidates[:,1:] == argmax(logits[:,:-1,:]))
      accept_lengths = cumprod(mask).sum(-1)
    Returns:
      pred_next: [X, L-1]
      posterior_mask: [X, L-1] int
      accept_lengths: [X]
    """
    X, L = candidates.shape
    if L <= 1:
        pred_next = torch.empty((X, 0), dtype=torch.long, device=candidates.device)
        posterior_mask = torch.empty((X, 0), dtype=torch.int32, device=candidates.device)
        accept_lengths = torch.zeros((X,), dtype=torch.long, device=candidates.device)
        return pred_next, posterior_mask, accept_lengths

    pred_next = torch.argmax(logits_tree[:, :-1, :], dim=-1)
    posterior_mask = (candidates[:, 1:] == pred_next).int()
    accept_lengths = torch.cumprod(posterior_mask, dim=1).sum(dim=1)
    return pred_next, posterior_mask, accept_lengths


def _ensure_parent(path: Optional[str]) -> Optional[Path]:
    if not path:
        return None
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def _top2_margin_info(logits_1d: torch.Tensor, tokenizer: Optional[AutoTokenizer] = None) -> Dict[str, Any]:
    probs = torch.softmax(logits_1d.float(), dim=-1)
    vals, idx = torch.topk(probs, k=2, dim=-1)
    p1 = float(vals[0].item())
    p2 = float(vals[1].item())
    t1 = int(idx[0].item())
    t2 = int(idx[1].item())
    out: Dict[str, Any] = {
        "top1_token": t1,
        "top2_token": t2,
        "top1_prob": p1,
        "top2_prob": p2,
        "prob_gap": float(p1 - p2),
    }
    if tokenizer is not None:
        out["top1_text"] = _token_repr(tokenizer, t1)
        out["top2_text"] = _token_repr(tokenizer, t2)
    return out


def _topk_with_logits(logits_1d: torch.Tensor, k: int, tokenizer: Optional[AutoTokenizer] = None) -> List[Dict[str, Any]]:
    l = logits_1d.float()
    probs = torch.softmax(l, dim=-1)
    k = max(1, min(int(k), int(l.shape[-1])))
    vals, idx = torch.topk(l, k=k, dim=-1)
    out: List[Dict[str, Any]] = []
    for lv, ti in zip(vals.tolist(), idx.tolist()):
        ti_i = int(ti)
        row: Dict[str, Any] = {
            "token_id": ti_i,
            "logit": float(lv),
            "prob": float(probs[ti_i].item()),
        }
        if tokenizer is not None:
            row["token_text"] = _token_repr(tokenizer, ti_i)
        out.append(row)
    return out


def _token_probe_stats(
    logits_1d: torch.Tensor,
    token_ids: List[int],
    tokenizer: Optional[AutoTokenizer] = None,
) -> List[Dict[str, Any]]:
    if not token_ids:
        return []
    l = logits_1d.float()
    probs = torch.softmax(l, dim=-1)
    vocab = int(l.shape[-1])
    idx_ar = torch.arange(vocab, device=l.device)
    out: List[Dict[str, Any]] = []
    for tid in token_ids:
        ti = int(tid)
        if ti < 0 or ti >= vocab:
            continue
        tv = l[ti]
        greater = int((l > tv).sum().item())
        equal_smaller = int(((l == tv) & (idx_ar < ti)).sum().item())
        rank = int(greater + equal_smaller + 1)
        row: Dict[str, Any] = {
            "token_id": ti,
            "logit": float(tv.item()),
            "prob": float(probs[ti].item()),
            "rank": rank,
        }
        if tokenizer is not None:
            row["token_text"] = _token_repr(tokenizer, ti)
        out.append(row)
    return out


def _layer_type_name(model: msc.MedusaLfm2Model, layer_idx: int) -> str:
    lt = getattr(model.config, "layer_types", None)
    if isinstance(lt, list) and 0 <= layer_idx < len(lt):
        try:
            return str(lt[layer_idx])
        except Exception:
            return "unknown"
    return "unknown"


def _tensor_diff_stats(a: Any, b: Any) -> Dict[str, Any]:
    if not (torch.is_tensor(a) and torch.is_tensor(b)):
        return {"present": False}
    if int(a.numel()) == 0 or int(b.numel()) == 0:
        return {"present": False}
    if tuple(a.shape) != tuple(b.shape):
        return {
            "present": True,
            "shape_mismatch": True,
            "shape_a": list(a.shape),
            "shape_b": list(b.shape),
        }
    d = (a - b).abs()
    return {
        "present": True,
        "shape_mismatch": False,
        "shape": list(a.shape),
        "max_abs": float(d.max().item()),
        "mean_abs": float(d.mean().item()),
    }


def _cache_layer_diff_rows(
    model: msc.MedusaLfm2Model,
    pkv_fast: Any,
    pkv_ref: Any,
    max_layers: int = 0,
) -> List[Dict[str, Any]]:
    if not (hasattr(pkv_fast, "key_cache") and hasattr(pkv_ref, "key_cache")):
        return []
    n_layers = min(
        len(getattr(pkv_fast, "key_cache", [])),
        len(getattr(pkv_ref, "key_cache", [])),
        len(getattr(pkv_fast, "value_cache", [])),
        len(getattr(pkv_ref, "value_cache", [])),
        len(getattr(pkv_fast, "conv_cache", [])),
        len(getattr(pkv_ref, "conv_cache", [])),
    )
    if max_layers and max_layers > 0:
        n_layers = min(n_layers, int(max_layers))
    rows: List[Dict[str, Any]] = []
    for li in range(int(n_layers)):
        k_stats = _tensor_diff_stats(pkv_fast.key_cache[li], pkv_ref.key_cache[li])
        v_stats = _tensor_diff_stats(pkv_fast.value_cache[li], pkv_ref.value_cache[li])
        c_stats = _tensor_diff_stats(pkv_fast.conv_cache[li], pkv_ref.conv_cache[li])
        attn_max = None
        if k_stats.get("present") and (not k_stats.get("shape_mismatch")):
            attn_max = float(k_stats["max_abs"])
        if v_stats.get("present") and (not v_stats.get("shape_mismatch")):
            vv = float(v_stats["max_abs"])
            attn_max = vv if attn_max is None else max(attn_max, vv)
        conv_max = None
        if c_stats.get("present") and (not c_stats.get("shape_mismatch")):
            conv_max = float(c_stats["max_abs"])
        rows.append(
            {
                "layer": int(li),
                "layer_type": _layer_type_name(model, li),
                "attn_k": k_stats,
                "attn_v": v_stats,
                "conv": c_stats,
                "attn_max_abs": attn_max,
                "conv_max_abs": conv_max,
            }
        )
    return rows


def _build_fast_handoff_cache_debug(
    model: msc.MedusaLfm2Model,
    *,
    pkv: Any,
    pkv_batched: Any,
    accepted: torch.Tensor,
    best_idx: int,
    accepted_now: int,
    L: int,
    prefix_len: int,
    replay_mode: str,
    device: torch.device,
) -> Tuple[Optional[Any], str]:
    """
    Build the cache that the normal fast path would carry to the next step,
    but without mutating live state.
    """
    if not isinstance(pkv_batched, msc.Lfm2HybridConvCache):
        return None, "pkv_batched_unavailable"

    use_steps = False
    steps_len = None
    if hasattr(pkv_batched, "_conv_cache_steps"):
        use_steps = pkv_batched._conv_cache_steps is not None
        steps_len = getattr(pkv_batched, "_conv_cache_steps_len", None)
    if use_steps and steps_len is not None and int(steps_len) < int(accepted_now):
        use_steps = False

    if int(accepted_now) < int(L) and not use_steps:
        # Mirrors fallback replay path.
        pkv_dbg = model._clone_lfm2_cache_1(pkv)
        if replay_mode == "chunk":
            attn_mask = torch.ones((1, prefix_len + accepted_now), dtype=torch.long, device=device)
            pos = torch.arange(prefix_len, prefix_len + accepted_now, device=device).view(1, -1)
            _, out_step, _ = model(
                input_ids=accepted.view(1, -1),
                attention_mask=attn_mask,
                past_key_values=pkv_dbg,
                position_ids=pos,
                cache_position=pos.view(-1),
                use_cache=True,
                medusa_forward=True,
                return_dict=True,
            )
            return out_step.past_key_values, "replay_chunk_fallback"

        for i in range(int(accepted_now)):
            tok = accepted[i].view(1, 1)
            abs_pos = prefix_len + i
            attn_mask = torch.ones((1, abs_pos + 1), dtype=torch.long, device=device)
            pos = torch.tensor([[abs_pos]], device=device, dtype=torch.long)
            _, out_step, _ = model(
                input_ids=tok,
                attention_mask=attn_mask,
                past_key_values=pkv_dbg,
                position_ids=pos,
                cache_position=pos.view(-1),
                use_cache=True,
                medusa_forward=True,
                return_dict=True,
            )
            pkv_dbg = out_step.past_key_values
        return pkv_dbg, "replay_token_fallback"

    pkv_fast = model._select_lfm2_cache_row(pkv_batched, int(best_idx))
    if int(accepted_now) < int(L) and use_steps:
        for li, step_cache in enumerate(pkv_batched._conv_cache_steps):
            if step_cache is None:
                continue
            sel = step_cache[int(best_idx), int(accepted_now) - 1]
            pkv_fast.conv_cache[li] = sel.unsqueeze(0).to(
                device=pkv_fast.conv_cache[li].device,
                dtype=pkv_fast.conv_cache[li].dtype,
            )
        mode = "row_select_step_cache"
    else:
        mode = "row_select_final_cache"
    model._trim_lfm2_attention_cache(pkv_fast, prefix_len + accepted_now)
    return pkv_fast, mode


@torch.inference_mode()
def trace_one_prompt(
    model: msc.MedusaLfm2Model,
    tokenizer: AutoTokenizer,
    prompt: str,
    args: argparse.Namespace,
) -> Dict[str, Any]:
    device = model.device
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    input_ids0 = inputs["input_ids"]
    prompt_len = int(input_ids0.shape[1])
    summary_only = bool(args.summary_only)
    handoff_boundary_recompute = bool(args.handoff_boundary_recompute)
    risky_one_token_confirm = bool(args.risky_one_token_confirm)
    risky_prob_gap = float(args.risky_prob_gap)
    risky_chunk_recompute = bool(args.risky_chunk_recompute)
    risky_chunk_prob_gap = float(args.risky_chunk_prob_gap)
    risky_chunk_exact_mode = str(args.risky_chunk_exact_mode)
    risky_spec0_confirm = bool(args.risky_spec0_confirm)
    risky_spec0_prob_gap = float(args.risky_spec0_prob_gap)
    risky_spec0_force_truncate_gap = float(args.risky_spec0_force_truncate_gap)
    risky_spec0_exact_mode = str(args.risky_spec0_exact_mode)
    risky_spec0_refit_prefill = bool(args.risky_spec0_refit_prefill)
    risky_spec0_refit_incremental = bool(args.risky_spec0_refit_incremental)
    cache_diff_debug = bool(args.cache_diff_debug)
    source_debug = bool(args.source_debug)
    source_debug_full_forward = bool(args.source_debug_full_forward)
    source_debug_topk = int(args.source_debug_topk)
    source_debug_token_ids: List[int] = []
    if str(args.source_debug_token_ids).strip():
        for p in str(args.source_debug_token_ids).split(","):
            s = p.strip()
            if not s:
                continue
            source_debug_token_ids.append(int(s))

    # Baseline greedy reference
    t_baseline0 = time.perf_counter()
    baseline_ids = model.generate(
        input_ids=input_ids0,
        max_new_tokens=int(args.max_new_tokens),
        do_sample=False,
        use_cache=True,
    )
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t_baseline1 = time.perf_counter()
    baseline_new = baseline_ids[0, prompt_len:].contiguous()
    baseline_text = tokenizer.decode(baseline_new, skip_special_tokens=True)
    print(f"[baseline] new_tokens={int(baseline_new.numel())}")
    print(f"[baseline] time_s={(t_baseline1 - t_baseline0):.4f} toks_s={(int(baseline_new.numel()) / max(t_baseline1 - t_baseline0, 1e-9)):.2f}")
    print(f"[baseline] text={_fmt_text(baseline_text, max_chars=280)}")

    medusa_choices = msc.get_medusa_choices(args.medusa_choices_preset, args.medusa_choices_custom_path)
    msc._validate_medusa_choices(medusa_choices, num_heads=model.medusa_num_heads, topk=msc.TOPK)
    sorted_choices = sorted(medusa_choices, key=lambda x: (len(x), x))
    buffers = msc.generate_medusa_buffers(medusa_choices, device=device)

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t_medusa0 = time.perf_counter()
    out_ids = input_ids0.clone()
    medusa_logits, logits, pkv = model._prefill(out_ids)

    trace_steps: List[Dict[str, Any]] = []
    first_divergence: Optional[Dict[str, Any]] = None
    boundary_recompute_calls = 0
    boundary_recompute_time_s = 0.0
    risky_confirm_calls = 0
    risky_confirm_time_s = 0.0
    risky_confirm_skipped = 0
    risky_chunk_recompute_calls = 0
    risky_chunk_recompute_time_s = 0.0
    risky_chunk_exact_full_forward_calls = 0
    risky_chunk_exact_full_forward_time_s = 0.0
    spec0_confirm_calls = 0
    spec0_confirm_time_s = 0.0
    spec0_confirm_skipped = 0
    spec0_truncate_count = 0
    spec0_force_truncate_count = 0
    spec0_refit_calls = 0
    spec0_refit_time_s = 0.0
    spec0_refit_incr_calls = 0
    spec0_refit_incr_time_s = 0.0
    spec0_exact_full_forward_calls = 0
    spec0_exact_full_forward_time_s = 0.0
    cache_diff_observations = 0
    cache_diff_max_attn = 0.0
    cache_diff_max_conv = 0.0

    for step in range(1, int(args.max_steps) + 1):
        gen_so_far = int(out_ids.shape[1] - prompt_len)
        if gen_so_far >= int(args.max_new_tokens):
            break
        prefix_len = int(out_ids.shape[1])

        candidates, _ = msc.generate_candidates(
            medusa_logits=medusa_logits,
            logits=logits,
            tree_indices=buffers["tree_indices"],
            retrieve_indices=buffers["retrieve_indices"],
            temperature=float(args.temperature),
            posterior_threshold=float(args.posterior_threshold),
            posterior_alpha=float(args.posterior_alpha),
            top_p=float(args.top_p),
            sampling=str(args.sampling),
            fast=bool(args.fast),
        )
        base_next = torch.argmax(logits[0, 0, :], dim=-1)
        candidates[:, 0] = base_next
        X, L = candidates.shape

        if args.verify_mode == "batched":
            logits_tree, pkv_batched, medusa_logits_tree = model._verify_candidates_batched(
                prefix_len,
                candidates,
                pkv,
                return_cache=True,
                return_medusa_logits=True,
            )
            caches_slow = None
        else:
            logits_tree, caches_slow, medusa_logits_tree = model._verify_candidates_slow_with_cache(
                prefix_len,
                candidates,
                pkv,
                return_medusa_logits=True,
            )
            pkv_batched = None

        pred_next, posterior_mask, accept_lengths = _greedy_accept_debug(logits_tree, candidates)
        best_idx, accept_len = msc.evaluate_posterior(
            logits=logits_tree,
            candidates=candidates,
            temperature=float(args.temperature),
            posterior_threshold=float(args.posterior_threshold),
            posterior_alpha=float(args.posterior_alpha),
            top_p=float(args.top_p),
            sampling=str(args.sampling),
            fast=bool(args.fast),
        )
        accepted_now = int(accept_len + 1)
        accepted = candidates[int(best_idx), :accepted_now].contiguous()

        eos_token_id = args.eos_token_id if args.eos_token_id is not None else getattr(model.config, "eos_token_id", None)
        if eos_token_id is not None:
            eos_hits = (accepted == int(eos_token_id)).nonzero(as_tuple=False)
            if eos_hits.numel() > 0:
                cut = int(eos_hits[0].item()) + 1
                accepted = accepted[:cut]
                accepted_now = int(accepted.numel())

        handoff_logits_override: Optional[torch.Tensor] = None
        handoff_medusa_override: Optional[torch.Tensor] = None
        handoff_cache_override = None
        handoff_boundary_applied = False
        handoff_boundary_reason: Optional[str] = None
        risky_confirm_applied = False
        risky_confirm_reason: Optional[str] = None
        cache_diff_rows: Optional[List[Dict[str, Any]]] = None
        spec0_margin: Optional[Dict[str, Any]] = None
        spec0_risky = False
        spec0_confirm_applied = False
        spec0_confirm_match: Optional[bool] = None
        spec0_confirm_reason: Optional[str] = None
        spec0_confirm_source: Optional[str] = None
        spec0_exact_margin: Optional[Dict[str, Any]] = None
        spec0_truncated = False
        source_debug_entry: Optional[Dict[str, Any]] = None

        # Optional guard for the first speculative token (accepted[1]), predicted by verify_logits[row,pos=0].
        if accepted_now > 1:
            spec0_margin = _top2_margin_info(logits_tree[int(best_idx), 0, :], tokenizer=tokenizer)
            spec0_risky = bool(
                risky_spec0_confirm
                and (risky_spec0_prob_gap > 0.0)
                and (float(spec0_margin["prob_gap"]) <= risky_spec0_prob_gap)
            )
            if spec0_risky:
                t_sp0 = time.perf_counter()
                pkv_for_confirm = model._clone_lfm2_cache_1(pkv)
                if risky_spec0_refit_incremental:
                    t_refit_i0 = time.perf_counter()
                    attn_prompt = torch.ones_like(input_ids0, dtype=torch.long, device=device)
                    medusa_i, out_i, logits_i = model(
                        input_ids=input_ids0,
                        attention_mask=attn_prompt,
                        past_key_values=None,
                        use_cache=True,
                        medusa_forward=True,
                        return_dict=True,
                    )
                    pkv_incr = out_i.past_key_values
                    gen_prefix = out_ids[0, prompt_len:prefix_len]
                    for ii in range(int(gen_prefix.numel())):
                        tok_i = gen_prefix[ii].view(1, 1)
                        abs_i = prompt_len + ii
                        attn_i = torch.ones((1, abs_i + 1), dtype=torch.long, device=device)
                        pos_i = torch.tensor([[abs_i]], device=device, dtype=torch.long)
                        medusa_i, out_i, logits_i = model(
                            input_ids=tok_i,
                            attention_mask=attn_i,
                            past_key_values=pkv_incr,
                            position_ids=pos_i,
                            cache_position=pos_i.view(-1),
                            use_cache=True,
                            medusa_forward=True,
                            return_dict=True,
                        )
                        pkv_incr = out_i.past_key_values
                    if torch.cuda.is_available():
                        torch.cuda.synchronize()
                    spec0_refit_incr_time_s += float(time.perf_counter() - t_refit_i0)
                    spec0_refit_incr_calls += 1
                    pkv_for_confirm = pkv_incr
                elif risky_spec0_refit_prefill:
                    t_refit0 = time.perf_counter()
                    _, _, pkv_refit = model._prefill(out_ids)
                    if torch.cuda.is_available():
                        torch.cuda.synchronize()
                    spec0_refit_time_s += float(time.perf_counter() - t_refit0)
                    spec0_refit_calls += 1
                    pkv_for_confirm = pkv_refit

                tok0 = accepted[0].view(1, 1)
                abs_pos0 = prefix_len
                attn0 = torch.ones((1, abs_pos0 + 1), dtype=torch.long, device=device)
                pos0 = torch.tensor([[abs_pos0]], device=device, dtype=torch.long)
                medusa_sp0, out_sp0, logits_sp0 = model(
                    input_ids=tok0,
                    attention_mask=attn0,
                    past_key_values=pkv_for_confirm,
                    position_ids=pos0,
                    cache_position=pos0.view(-1),
                    use_cache=True,
                    medusa_forward=True,
                    return_dict=True,
                )
                logits_spec0_exact = logits_sp0[0, -1, :]
                if risky_spec0_exact_mode == "full_forward":
                    t_ff0 = time.perf_counter()
                    seq_ff = torch.cat([out_ids, tok0], dim=1)
                    attn_ff = torch.ones_like(seq_ff, dtype=torch.long, device=device)
                    out_ff = model(
                        input_ids=seq_ff,
                        attention_mask=attn_ff,
                        use_cache=False,
                        medusa_forward=False,
                        return_dict=True,
                    )
                    logits_spec0_exact = out_ff.logits[0, -1, :]
                    if torch.cuda.is_available():
                        torch.cuda.synchronize()
                    spec0_exact_full_forward_time_s += float(time.perf_counter() - t_ff0)
                    spec0_exact_full_forward_calls += 1
                    spec0_confirm_source = "full_forward"
                else:
                    spec0_confirm_source = "cache"

                exact_tok1 = int(torch.argmax(logits_spec0_exact, dim=-1).item())
                cand_tok1 = int(accepted[1].item())
                spec0_exact_margin = _top2_margin_info(logits_spec0_exact, tokenizer=tokenizer)
                spec0_confirm_applied = True
                spec0_confirm_match = bool(exact_tok1 == cand_tok1)
                spec0_confirm_reason = "match" if spec0_confirm_match else "mismatch_truncate_to_1"
                force_truncate = bool(
                    (risky_spec0_force_truncate_gap > 0.0)
                    and (spec0_exact_margin is not None)
                    and (float(spec0_exact_margin["prob_gap"]) <= risky_spec0_force_truncate_gap)
                )
                if force_truncate and spec0_confirm_match:
                    spec0_confirm_reason = "near_tie_truncate_to_1"
                if (not spec0_confirm_match) or force_truncate:
                    accepted = accepted[:1].contiguous()
                    accepted_now = 1
                    accept_len = 0
                    if risky_spec0_exact_mode == "full_forward":
                        handoff_logits_override = logits_spec0_exact.view(1, 1, -1).contiguous()
                    else:
                        handoff_logits_override = logits_sp0[:, -1:, :].contiguous()
                    handoff_medusa_override = medusa_sp0[:, :, -1:, :].contiguous()
                    handoff_cache_override = out_sp0.past_key_values
                    spec0_truncated = True
                    spec0_truncate_count += 1
                    if force_truncate and spec0_confirm_match:
                        spec0_force_truncate_count += 1
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                spec0_confirm_time_s += float(time.perf_counter() - t_sp0)
                spec0_confirm_calls += 1

                if cache_diff_debug and isinstance(pkv_batched, msc.Lfm2HybridConvCache):
                    try:
                        use_steps0 = hasattr(pkv_batched, "_conv_cache_steps") and pkv_batched._conv_cache_steps is not None
                        pkv_fast0 = model._select_lfm2_cache_row(pkv_batched, int(best_idx))
                        if use_steps0:
                            for li, step_cache in enumerate(pkv_batched._conv_cache_steps):
                                if step_cache is None:
                                    continue
                                sel = step_cache[int(best_idx), 0]
                                pkv_fast0.conv_cache[li] = sel.unsqueeze(0).to(
                                    device=pkv_fast0.conv_cache[li].device, dtype=pkv_fast0.conv_cache[li].dtype
                                )
                        model._trim_lfm2_attention_cache(pkv_fast0, prefix_len + 1)
                        cache_diff_rows = _cache_layer_diff_rows(
                            model,
                            pkv_fast=pkv_fast0,
                            pkv_ref=out_sp0.past_key_values,
                            max_layers=int(args.cache_diff_max_layers),
                        )
                        if cache_diff_rows:
                            cache_diff_observations += 1
                            for rr in cache_diff_rows:
                                am = rr.get("attn_max_abs")
                                cm = rr.get("conv_max_abs")
                                if am is not None:
                                    cache_diff_max_attn = max(cache_diff_max_attn, float(am))
                                if cm is not None:
                                    cache_diff_max_conv = max(cache_diff_max_conv, float(cm))
                    except Exception:
                        pass
        handoff_seed_fast = logits_tree[int(best_idx) : int(best_idx) + 1, int(accept_len) : int(accept_len) + 1, :].contiguous()
        seed_margin = _top2_margin_info(handoff_seed_fast[0, 0, :], tokenizer=tokenizer)
        risky_boundary = bool(
            risky_one_token_confirm
            and (risky_prob_gap > 0.0)
            and (float(seed_margin["prob_gap"]) <= risky_prob_gap)
            and (accepted_now > 0)
        )
        risky_chunk_boundary = bool(
            risky_chunk_recompute
            and (risky_chunk_prob_gap > 0.0)
            and (float(seed_margin["prob_gap"]) <= risky_chunk_prob_gap)
            and (accepted_now > 0)
        )

        if (not spec0_truncated) and risky_chunk_boundary:
            t_br0 = time.perf_counter()
            seq_br = candidates[int(best_idx) : int(best_idx) + 1, :accepted_now]
            pos_br = torch.arange(prefix_len, prefix_len + accepted_now, device=device).view(1, -1)
            attn_br = torch.ones((1, prefix_len + accepted_now), dtype=torch.long, device=device)
            medusa_br, out_br, logits_br = model(
                input_ids=seq_br,
                attention_mask=attn_br,
                past_key_values=model._clone_lfm2_cache_1(pkv),
                position_ids=pos_br,
                cache_position=pos_br.view(-1),
                use_cache=True,
                medusa_forward=True,
                return_dict=True,
            )
            handoff_logits_override = logits_br[:, -1:, :].contiguous()
            if risky_chunk_exact_mode == "full_forward":
                t_ff0 = time.perf_counter()
                seq_ff = torch.cat([out_ids, seq_br], dim=1)
                attn_ff = torch.ones_like(seq_ff, dtype=torch.long, device=device)
                out_ff = model(
                    input_ids=seq_ff,
                    attention_mask=attn_ff,
                    use_cache=False,
                    medusa_forward=False,
                    return_dict=True,
                )
                handoff_logits_override = out_ff.logits[:, -1:, :].contiguous()
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                risky_chunk_exact_full_forward_time_s += float(time.perf_counter() - t_ff0)
                risky_chunk_exact_full_forward_calls += 1
            handoff_medusa_override = medusa_br[:, :, -1:, :].contiguous()
            handoff_cache_override = out_br.past_key_values
            handoff_boundary_applied = True
            handoff_boundary_reason = "risky_chunk"
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            dt_br = float(time.perf_counter() - t_br0)
            risky_chunk_recompute_time_s += dt_br
            risky_chunk_recompute_calls += 1
        elif (not spec0_truncated) and handoff_boundary_recompute and accepted_now > 0:
            t_br0 = time.perf_counter()
            seq_br = candidates[int(best_idx) : int(best_idx) + 1, :accepted_now]
            pos_br = torch.arange(prefix_len, prefix_len + accepted_now, device=device).view(1, -1)
            attn_br = torch.ones((1, prefix_len + accepted_now), dtype=torch.long, device=device)
            medusa_br, out_br, logits_br = model(
                input_ids=seq_br,
                attention_mask=attn_br,
                past_key_values=model._clone_lfm2_cache_1(pkv),
                position_ids=pos_br,
                cache_position=pos_br.view(-1),
                use_cache=True,
                medusa_forward=True,
                return_dict=True,
            )
            handoff_logits_override = logits_br[:, -1:, :].contiguous()
            handoff_medusa_override = medusa_br[:, :, -1:, :].contiguous()
            handoff_cache_override = out_br.past_key_values
            handoff_boundary_applied = True
            handoff_boundary_reason = "always_on"
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            boundary_recompute_time_s += float(time.perf_counter() - t_br0)
            boundary_recompute_calls += 1
        elif (not spec0_truncated) and risky_boundary:
            if not (args.single_pass_cache and args.verify_mode == "batched"):
                risky_confirm_reason = "requires_single_pass_cache_and_batched_verify"
                risky_confirm_skipped += 1
            elif not isinstance(pkv_batched, msc.Lfm2HybridConvCache):
                risky_confirm_reason = "pkv_batched_unavailable"
                risky_confirm_skipped += 1
            else:
                use_steps = False
                steps_len = None
                if hasattr(pkv_batched, "_conv_cache_steps"):
                    use_steps = pkv_batched._conv_cache_steps is not None
                    steps_len = getattr(pkv_batched, "_conv_cache_steps_len", None)
                if use_steps and steps_len is not None and steps_len < accepted_now:
                    use_steps = False

                if accepted_now > 1 and not use_steps:
                    risky_confirm_reason = "no_step_cache_for_pre_last_state"
                    risky_confirm_skipped += 1
                else:
                    t_cf0 = time.perf_counter()

                    # Fast path cache that would be used without confirm (for diagnostics).
                    pkv_fast = model._select_lfm2_cache_row(pkv_batched, int(best_idx))
                    if accepted_now < L and use_steps:
                        for li, step_cache in enumerate(pkv_batched._conv_cache_steps):
                            if step_cache is None:
                                continue
                            sel = step_cache[int(best_idx), accepted_now - 1]
                            pkv_fast.conv_cache[li] = sel.unsqueeze(0).to(
                                device=pkv_fast.conv_cache[li].device, dtype=pkv_fast.conv_cache[li].dtype
                            )
                    model._trim_lfm2_attention_cache(pkv_fast, prefix_len + accepted_now)

                    # Build pre-last-token cache and recompute exactly one token at boundary.
                    if accepted_now == 1:
                        pkv_pre = model._clone_lfm2_cache_1(pkv)
                    else:
                        pkv_pre = model._select_lfm2_cache_row(pkv_batched, int(best_idx))
                        if use_steps:
                            pre_idx = accepted_now - 2
                            for li, step_cache in enumerate(pkv_batched._conv_cache_steps):
                                if step_cache is None:
                                    continue
                                sel = step_cache[int(best_idx), pre_idx]
                                pkv_pre.conv_cache[li] = sel.unsqueeze(0).to(
                                    device=pkv_pre.conv_cache[li].device, dtype=pkv_pre.conv_cache[li].dtype
                                )
                        model._trim_lfm2_attention_cache(pkv_pre, prefix_len + accepted_now - 1)

                    tok_last = accepted[accepted_now - 1].view(1, 1)
                    abs_pos = prefix_len + accepted_now - 1
                    attn_mask = torch.ones((1, abs_pos + 1), dtype=torch.long, device=device)
                    pos = torch.tensor([[abs_pos]], device=device, dtype=torch.long)
                    medusa_cf, out_cf, logits_cf = model(
                        input_ids=tok_last,
                        attention_mask=attn_mask,
                        past_key_values=pkv_pre,
                        position_ids=pos,
                        cache_position=pos.view(-1),
                        use_cache=True,
                        medusa_forward=True,
                        return_dict=True,
                    )
                    handoff_logits_override = logits_cf[:, -1:, :].contiguous()
                    handoff_medusa_override = medusa_cf[:, :, -1:, :].contiguous()
                    handoff_cache_override = out_cf.past_key_values
                    risky_confirm_applied = True
                    risky_confirm_reason = "applied"
                    if torch.cuda.is_available():
                        torch.cuda.synchronize()
                    risky_confirm_time_s += float(time.perf_counter() - t_cf0)
                    risky_confirm_calls += 1

                    if cache_diff_debug:
                        cache_diff_rows = _cache_layer_diff_rows(
                            model,
                            pkv_fast=pkv_fast,
                            pkv_ref=out_cf.past_key_values,
                            max_layers=int(args.cache_diff_max_layers),
                        )
                        if cache_diff_rows:
                            cache_diff_observations += 1
                            for rr in cache_diff_rows:
                                am = rr.get("attn_max_abs")
                                cm = rr.get("conv_max_abs")
                                if am is not None:
                                    cache_diff_max_attn = max(cache_diff_max_attn, float(am))
                                if cm is not None:
                                    cache_diff_max_conv = max(cache_diff_max_conv, float(cm))

        if source_debug and accepted_now > 0:
            try:
                seq_dbg = candidates[int(best_idx) : int(best_idx) + 1, :accepted_now]
                pos_dbg = torch.arange(prefix_len, prefix_len + accepted_now, device=device).view(1, -1)
                attn_dbg = torch.ones((1, prefix_len + accepted_now), dtype=torch.long, device=device)
                medusa_dbg, out_dbg, logits_dbg = model(
                    input_ids=seq_dbg,
                    attention_mask=attn_dbg,
                    past_key_values=model._clone_lfm2_cache_1(pkv),
                    position_ids=pos_dbg,
                    cache_position=pos_dbg.view(-1),
                    use_cache=True,
                    medusa_forward=True,
                    return_dict=True,
                )
                seed_fast_used = handoff_logits_override if handoff_logits_override is not None else handoff_seed_fast
                seed_exact_cache = logits_dbg[:, -1:, :].contiguous()
                d_se = (seed_fast_used - seed_exact_cache).abs()
                arg_fast = int(torch.argmax(seed_fast_used[0, 0, :], dim=-1).item())
                arg_exact = int(torch.argmax(seed_exact_cache[0, 0, :], dim=-1).item())
                baseline_next_tok = None
                next_off = int(gen_so_far + accepted_now)
                if next_off < int(baseline_new.numel()):
                    baseline_next_tok = int(baseline_new[next_off].item())

                source_debug_entry = {
                    "seed_fast_top2": _top2_margin_info(seed_fast_used[0, 0, :], tokenizer=tokenizer),
                    "seed_exact_cache_top2": _top2_margin_info(seed_exact_cache[0, 0, :], tokenizer=tokenizer),
                    "seed_fast_topk": _topk_with_logits(seed_fast_used[0, 0, :], source_debug_topk, tokenizer=tokenizer),
                    "seed_exact_cache_topk": _topk_with_logits(seed_exact_cache[0, 0, :], source_debug_topk, tokenizer=tokenizer),
                    "seed_fast_vs_exact_cache": {
                        "max_abs": float(d_se.max().item()),
                        "mean_abs": float(d_se.mean().item()),
                        "argmax_fast": int(arg_fast),
                        "argmax_exact_cache": int(arg_exact),
                        "argmax_match": bool(arg_fast == arg_exact),
                    },
                    "baseline_next_token": baseline_next_tok,
                    "fast_matches_baseline_next": (None if baseline_next_tok is None else bool(arg_fast == baseline_next_tok)),
                    "exact_cache_matches_baseline_next": (None if baseline_next_tok is None else bool(arg_exact == baseline_next_tok)),
                }
                if source_debug_token_ids:
                    source_debug_entry["seed_fast_token_probe"] = _token_probe_stats(
                        seed_fast_used[0, 0, :], source_debug_token_ids, tokenizer=tokenizer
                    )
                    source_debug_entry["seed_exact_cache_token_probe"] = _token_probe_stats(
                        seed_exact_cache[0, 0, :], source_debug_token_ids, tokenizer=tokenizer
                    )

                pkv_fast_dbg, fast_mode = _build_fast_handoff_cache_debug(
                    model,
                    pkv=pkv,
                    pkv_batched=pkv_batched,
                    accepted=accepted,
                    best_idx=int(best_idx),
                    accepted_now=int(accepted_now),
                    L=int(L),
                    prefix_len=int(prefix_len),
                    replay_mode=str(args.replay_mode),
                    device=device,
                )
                source_debug_entry["fast_cache_mode"] = fast_mode

                if pkv_fast_dbg is not None:
                    crows_dbg = _cache_layer_diff_rows(
                        model,
                        pkv_fast=pkv_fast_dbg,
                        pkv_ref=out_dbg.past_key_values,
                        max_layers=int(args.cache_diff_max_layers),
                    )
                    source_debug_entry["cache_diff_rows"] = crows_dbg
                    top_attn_dbg = sorted(
                        [r for r in crows_dbg if r.get("attn_max_abs") is not None],
                        key=lambda r: float(r["attn_max_abs"]),
                        reverse=True,
                    )[:3]
                    top_conv_dbg = sorted(
                        [r for r in crows_dbg if r.get("conv_max_abs") is not None],
                        key=lambda r: float(r["conv_max_abs"]),
                        reverse=True,
                    )[:3]
                    source_debug_entry["cache_diff_top_attn"] = [
                        (int(r["layer"]), str(r["layer_type"]), float(r["attn_max_abs"])) for r in top_attn_dbg
                    ]
                    source_debug_entry["cache_diff_top_conv"] = [
                        (int(r["layer"]), str(r["layer_type"]), float(r["conv_max_abs"])) for r in top_conv_dbg
                    ]

                if source_debug_full_forward:
                    seq_ff_dbg = torch.cat([out_ids, seq_dbg], dim=1)
                    attn_ff_dbg = torch.ones_like(seq_ff_dbg, dtype=torch.long, device=device)
                    out_ff_dbg = model(
                        input_ids=seq_ff_dbg,
                        attention_mask=attn_ff_dbg,
                        use_cache=False,
                        medusa_forward=False,
                        return_dict=True,
                    )
                    seed_ff = out_ff_dbg.logits[:, -1:, :].contiguous()
                    d_sf = (seed_fast_used - seed_ff).abs()
                    d_ef = (seed_exact_cache - seed_ff).abs()
                    arg_ff = int(torch.argmax(seed_ff[0, 0, :], dim=-1).item())
                    source_debug_entry["seed_full_forward_top2"] = _top2_margin_info(seed_ff[0, 0, :], tokenizer=tokenizer)
                    source_debug_entry["seed_full_forward_topk"] = _topk_with_logits(
                        seed_ff[0, 0, :], source_debug_topk, tokenizer=tokenizer
                    )
                    source_debug_entry["seed_fast_vs_full_forward"] = {
                        "max_abs": float(d_sf.max().item()),
                        "mean_abs": float(d_sf.mean().item()),
                        "argmax_fast": int(arg_fast),
                        "argmax_full_forward": int(arg_ff),
                        "argmax_match": bool(arg_fast == arg_ff),
                    }
                    source_debug_entry["seed_exact_cache_vs_full_forward"] = {
                        "max_abs": float(d_ef.max().item()),
                        "mean_abs": float(d_ef.mean().item()),
                        "argmax_exact_cache": int(arg_exact),
                        "argmax_full_forward": int(arg_ff),
                        "argmax_match": bool(arg_exact == arg_ff),
                    }
                    if source_debug_token_ids:
                        source_debug_entry["seed_full_forward_token_probe"] = _token_probe_stats(
                            seed_ff[0, 0, :], source_debug_token_ids, tokenizer=tokenizer
                        )
                    source_debug_entry["full_forward_matches_baseline_next"] = (
                        None if baseline_next_tok is None else bool(arg_ff == baseline_next_tok)
                    )
            except Exception as e:
                source_debug_entry = {"error": str(e)}

        baseline_seg = baseline_new[gen_so_far : gen_so_far + accepted_now]
        compare_len = min(int(baseline_seg.numel()), accepted_now)
        mismatch_offset = None
        for i in range(compare_len):
            if int(accepted[i].item()) != int(baseline_seg[i].item()):
                mismatch_offset = i
                break
        if mismatch_offset is None and compare_len < accepted_now:
            mismatch_offset = compare_len
        step_match = mismatch_offset is None and compare_len == accepted_now

        if not summary_only:
            base_top = _attach_token_text(tokenizer, _topk_from_logits(logits[0, 0, :], int(args.print_topk)))
            print(
                f"\n[step {step}] prefix_len={prefix_len} gen_so_far={gen_so_far} "
                f"X={X} L={L} best={best_idx} accept={accepted_now} match_baseline={'yes' if step_match else 'no'} "
                f"boundary_recompute={'yes' if handoff_boundary_applied else 'no'} "
                f"boundary_reason={handoff_boundary_reason if handoff_boundary_reason is not None else 'n/a'} "
                f"risky_confirm={'yes' if risky_confirm_applied else 'no'} "
                f"spec0_confirm={'yes' if spec0_confirm_applied else 'no'}"
            )
            if spec0_margin is not None:
                print(
                    "  spec0_seed_top2="
                    f"({spec0_margin['top1_token']}, {spec0_margin['top1_prob']:.5f}, {spec0_margin.get('top1_text','')}) "
                    f"vs ({spec0_margin['top2_token']}, {spec0_margin['top2_prob']:.5f}, {spec0_margin.get('top2_text','')}) "
                    f"prob_gap={spec0_margin['prob_gap']:.6f} risky={'yes' if spec0_risky else 'no'} "
                    f"reason={spec0_confirm_reason if spec0_confirm_reason is not None else 'n/a'} "
                    f"source={spec0_confirm_source if spec0_confirm_source is not None else 'n/a'} "
                    f"match={spec0_confirm_match if spec0_confirm_match is not None else 'n/a'}"
                )
            if spec0_exact_margin is not None:
                print(
                    "  spec0_exact_top2="
                    f"({spec0_exact_margin['top1_token']}, {spec0_exact_margin['top1_prob']:.5f}, {spec0_exact_margin.get('top1_text','')}) "
                    f"vs ({spec0_exact_margin['top2_token']}, {spec0_exact_margin['top2_prob']:.5f}, {spec0_exact_margin.get('top2_text','')}) "
                    f"prob_gap={spec0_exact_margin['prob_gap']:.6f}"
                )
            print(
                "  handoff_seed_top2="
                f"({seed_margin['top1_token']}, {seed_margin['top1_prob']:.5f}, {seed_margin.get('top1_text','')}) "
                f"vs ({seed_margin['top2_token']}, {seed_margin['top2_prob']:.5f}, {seed_margin.get('top2_text','')}) "
                f"prob_gap={seed_margin['prob_gap']:.6f} risky={'yes' if risky_boundary else 'no'} "
                f"reason={risky_confirm_reason if risky_confirm_reason is not None else 'n/a'}"
            )
            if source_debug_entry is not None:
                sfe = source_debug_entry.get("seed_fast_vs_exact_cache")
                bnext = source_debug_entry.get("baseline_next_token")
                if isinstance(sfe, dict):
                    print(
                        "  source_debug_seed_fast_vs_exact="
                        f"max_abs={float(sfe.get('max_abs', 0.0)):.6f} "
                        f"mean_abs={float(sfe.get('mean_abs', 0.0)):.6f} "
                        f"arg_fast={sfe.get('argmax_fast')} arg_exact={sfe.get('argmax_exact_cache')} "
                        f"match={sfe.get('argmax_match')}"
                    )
                if bnext is not None:
                    print(
                        "  source_debug_next_token="
                        f"baseline={bnext} fast_match={source_debug_entry.get('fast_matches_baseline_next')} "
                        f"exact_match={source_debug_entry.get('exact_cache_matches_baseline_next')}"
                    )
                if source_debug_entry.get("cache_diff_top_attn"):
                    print(f"  source_debug_cache_top_attn={source_debug_entry.get('cache_diff_top_attn')}")
                if source_debug_entry.get("cache_diff_top_conv"):
                    print(f"  source_debug_cache_top_conv={source_debug_entry.get('cache_diff_top_conv')}")
                if source_debug_entry.get("seed_fast_vs_full_forward") is not None:
                    sff = source_debug_entry["seed_fast_vs_full_forward"]
                    print(
                        "  source_debug_seed_fast_vs_full="
                        f"max_abs={float(sff.get('max_abs', 0.0)):.6f} "
                        f"mean_abs={float(sff.get('mean_abs', 0.0)):.6f} "
                        f"arg_fast={sff.get('argmax_fast')} arg_full={sff.get('argmax_full_forward')} "
                        f"match={sff.get('argmax_match')}"
                    )
                if source_debug_entry.get("seed_fast_token_probe"):
                    pf = source_debug_entry["seed_fast_token_probe"]
                    pe = source_debug_entry.get("seed_exact_cache_token_probe") or []
                    pp = source_debug_entry.get("seed_full_forward_token_probe") or []
                    def _fmt_probe(rows: List[Dict[str, Any]]) -> List[Any]:
                        return [
                            (
                                int(r.get("token_id")),
                                round(float(r.get("logit", 0.0)), 6),
                                round(float(r.get("prob", 0.0)), 8),
                                int(r.get("rank", -1)),
                                r.get("token_text"),
                            )
                            for r in rows
                        ]
                    print(f"  source_debug_probe_fast={_fmt_probe(pf)}")
                    print(f"  source_debug_probe_exact={_fmt_probe(pe)}")
                    if pp:
                        print(f"  source_debug_probe_full={_fmt_probe(pp)}")
            print(
                f"  base_next={int(base_next.item())} tok={_token_repr(tokenizer, int(base_next.item()))} "
                f"topk={[ (r['token_id'], round(r['prob'], 4), r['token_text']) for r in base_top ]}"
            )
            if cache_diff_rows:
                top_attn = sorted(
                    [r for r in cache_diff_rows if r.get("attn_max_abs") is not None],
                    key=lambda r: float(r["attn_max_abs"]),
                    reverse=True,
                )[:3]
                top_conv = sorted(
                    [r for r in cache_diff_rows if r.get("conv_max_abs") is not None],
                    key=lambda r: float(r["conv_max_abs"]),
                    reverse=True,
                )[:3]
                if top_attn:
                    print(
                        "  cache_diff_top_attn="
                        f"{[(int(r['layer']), r['layer_type'], float(r['attn_max_abs'])) for r in top_attn]}"
                    )
                if top_conv:
                    print(
                        "  cache_diff_top_conv="
                        f"{[(int(r['layer']), r['layer_type'], float(r['conv_max_abs'])) for r in top_conv]}"
                    )

            head_count_print = min(int(args.max_heads_print), int(medusa_logits.shape[0]))
            for h in range(head_count_print):
                med_top = _attach_token_text(tokenizer, _topk_from_logits(medusa_logits[h, 0, 0, :], int(args.print_topk)))
                print(
                    f"  head[{h}] topk={[ (r['token_id'], round(r['prob'], 4), r['token_text']) for r in med_top ]}"
                )

            order = torch.argsort(accept_lengths, descending=True)
            rows_to_print = min(int(args.rows_to_print), int(X))
            print("  candidate rows (sorted by accept_length):")
            for rank in range(rows_to_print):
                ridx = int(order[rank].item())
                row_tokens = candidates[ridx].tolist()
                row_info = _candidate_path_info(buffers["retrieve_indices"][ridx], sorted_choices)
                row_accept = int(accept_lengths[ridx].item()) + 1
                print(
                    f"    row={ridx:3d} accept={row_accept:2d} "
                    f"path={row_info['final_path']} tokens={row_tokens}"
                )

            print("  chosen row token trace:")
            pos_print = min(int(args.positions_to_print), accepted_now)
            for p in range(pos_print):
                tok = int(accepted[p].item())
                tok_txt = _token_repr(tokenizer, tok)
                if p == 0:
                    pred_tok = int(base_next.item())
                    pred_prob = float(torch.softmax(logits[0, 0, :].float(), dim=-1)[tok].item())
                    src = "base_logits@prefix"
                else:
                    pred_tok = int(pred_next[int(best_idx), p - 1].item())
                    pred_prob = float(torch.softmax(logits_tree[int(best_idx), p - 1, :].float(), dim=-1)[tok].item())
                    src = f"verify_logits[row={best_idx},pos={p-1}]"
                baseline_tok = int(baseline_seg[p].item()) if p < int(baseline_seg.numel()) else None
                baseline_txt = _token_repr(tokenizer, baseline_tok) if baseline_tok is not None else "<none>"
                print(
                    f"    pos={p:2d} tok={tok:6d} txt={tok_txt} "
                    f"pred={pred_tok:6d} prob={pred_prob:.5f} src={src} "
                    f"baseline={baseline_tok if baseline_tok is not None else 'n/a'} baseline_txt={baseline_txt}"
                )

        full_forward_diff: Optional[Dict[str, Any]] = None
        if args.compare_full_forward:
            seq = torch.cat([out_ids, candidates[int(best_idx) : int(best_idx) + 1]], dim=1)
            attn = torch.ones_like(seq, dtype=torch.long, device=device)
            out_full = model(
                input_ids=seq,
                attention_mask=attn,
                use_cache=False,
                medusa_forward=False,
                return_dict=True,
            )
            logits_full = out_full.logits[:, -L:, :].contiguous()
            diff = (logits_full - logits_tree[int(best_idx) : int(best_idx) + 1]).abs()
            argmax_verify = torch.argmax(logits_tree[int(best_idx)], dim=-1)
            argmax_full = torch.argmax(logits_full[0], dim=-1)
            argmax_mismatch_pos = (argmax_verify != argmax_full).nonzero(as_tuple=False).view(-1).tolist()
            full_forward_diff = {
                "max_abs": float(diff.max().item()),
                "mean_abs": float(diff.mean().item()),
                "argmax_mismatch_positions": [int(x) for x in argmax_mismatch_pos],
            }
            if not summary_only:
                print(
                    "  verify_vs_full(chosen_row): "
                    f"max_abs={full_forward_diff['max_abs']:.6f} "
                    f"mean_abs={full_forward_diff['mean_abs']:.6f} "
                    f"argmax_mismatch_pos={full_forward_diff['argmax_mismatch_positions']}"
                )

        if not summary_only:
            step_entry: Dict[str, Any] = {
                "step": int(step),
                "prefix_len": int(prefix_len),
                "gen_so_far": int(gen_so_far),
                "X": int(X),
                "L": int(L),
                "best_idx": int(best_idx),
                "accept_len_from_posterior": int(accept_len),
                "accepted_now": int(accepted_now),
                "accepted_tokens": [int(x) for x in accepted.tolist()],
                "accepted_text": tokenizer.decode(accepted, skip_special_tokens=False),
                "base_next_token": int(base_next.item()),
                "accept_lengths": [int(x) for x in accept_lengths.tolist()],
                "posterior_mask_rows": posterior_mask.tolist(),
                "candidate_rows": [],
                "compare_len": int(compare_len),
                "step_match_baseline": bool(step_match),
                "mismatch_offset": (None if mismatch_offset is None else int(mismatch_offset)),
                "baseline_segment": [int(x) for x in baseline_seg.tolist()],
                "full_forward_diff": full_forward_diff,
                "handoff_boundary_recompute": bool(handoff_boundary_applied),
                "handoff_boundary_reason": handoff_boundary_reason,
                "risky_chunk_boundary": bool(risky_chunk_boundary),
                "risky_chunk_recompute": bool(handoff_boundary_reason == "risky_chunk"),
                "risky_boundary": bool(risky_boundary),
                "risky_seed_margin": seed_margin,
                "risky_one_token_confirm": bool(risky_confirm_applied),
                "risky_confirm_reason": risky_confirm_reason,
                "risky_spec0": bool(spec0_risky),
                "risky_spec0_margin": spec0_margin,
                "risky_spec0_confirm": bool(spec0_confirm_applied),
                "risky_spec0_confirm_match": spec0_confirm_match,
                "risky_spec0_reason": spec0_confirm_reason,
                "risky_spec0_confirm_source": spec0_confirm_source,
                "risky_spec0_exact_margin": spec0_exact_margin,
                "risky_spec0_truncated": bool(spec0_truncated),
                "cache_diff_rows": cache_diff_rows,
                "source_debug": source_debug_entry,
            }

            for ridx in range(X):
                row_info = _candidate_path_info(buffers["retrieve_indices"][ridx], sorted_choices)
                step_entry["candidate_rows"].append(
                    {
                        "row_idx": int(ridx),
                        "tokens": [int(x) for x in candidates[ridx].tolist()],
                        "accept_len_plus1": int(accept_lengths[ridx].item() + 1),
                        "path_final": row_info["final_path"],
                        "path_chain": row_info["chain"],
                    }
                )

            trace_steps.append(step_entry)
        if (not step_match) and first_divergence is None:
            first_divergence = {
                "step": int(step),
                "gen_offset": int(gen_so_far + int(mismatch_offset if mismatch_offset is not None else 0)),
                "mismatch_offset_in_step": (None if mismatch_offset is None else int(mismatch_offset)),
                "accepted_tokens": [int(x) for x in accepted.tolist()],
                "baseline_segment": [int(x) for x in baseline_seg.tolist()],
            }

        out_ids = torch.cat([out_ids, accepted.view(1, -1)], dim=-1)

        # Advance cache/logits/medusa_logits, mirroring medusa_generate update logic.
        if (handoff_boundary_applied or risky_confirm_applied or spec0_truncated) and handoff_cache_override is not None:
            pkv = handoff_cache_override
            assert handoff_logits_override is not None
            assert handoff_medusa_override is not None
            logits = handoff_logits_override
            medusa_logits = handoff_medusa_override
        elif args.single_pass_cache:
            if args.verify_mode == "slow":
                assert caches_slow is not None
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
                model._trim_lfm2_attention_cache(pkv, prefix_len + accepted_now)
                logits = logits_tree[int(best_idx) : int(best_idx) + 1, int(accept_len) : int(accept_len) + 1, :].contiguous()
                medusa_logits = medusa_logits_tree[
                    :,
                    int(best_idx) : int(best_idx) + 1,
                    int(accept_len) : int(accept_len) + 1,
                    :,
                ].contiguous()
            else:
                assert medusa_logits_tree is not None
                use_steps = False
                steps_len = None
                if isinstance(pkv_batched, msc.Lfm2HybridConvCache) and hasattr(pkv_batched, "_conv_cache_steps"):
                    use_steps = pkv_batched._conv_cache_steps is not None
                    steps_len = getattr(pkv_batched, "_conv_cache_steps_len", None)
                if use_steps and steps_len is not None and steps_len < accepted_now:
                    use_steps = False

                if accepted_now < L and not use_steps:
                    # Fallback replay when step caches are unavailable.
                    if args.replay_mode == "chunk":
                        attn_mask = torch.ones((1, prefix_len + accepted_now), dtype=torch.long, device=device)
                        pos = torch.arange(prefix_len, prefix_len + accepted_now, device=device).view(1, -1)
                        medusa_logits_step, outputs_step, logits_step = model(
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
                            medusa_logits_step, outputs_step, logits_step = model(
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
                    if not isinstance(pkv_batched, msc.Lfm2HybridConvCache):
                        raise RuntimeError("single_pass_cache requires Lfm2HybridConvCache from batched verify.")
                    pkv = model._select_lfm2_cache_row(pkv_batched, int(best_idx))
                    if accepted_now < L and use_steps:
                        for li, step_cache in enumerate(pkv_batched._conv_cache_steps):
                            if step_cache is None:
                                continue
                            sel = step_cache[int(best_idx), accepted_now - 1]
                            pkv.conv_cache[li] = sel.unsqueeze(0).to(
                                device=pkv.conv_cache[li].device, dtype=pkv.conv_cache[li].dtype
                            )
                    model._trim_lfm2_attention_cache(pkv, prefix_len + accepted_now)
                    logits = logits_tree[int(best_idx) : int(best_idx) + 1, int(accept_len) : int(accept_len) + 1, :].contiguous()
                    medusa_logits = medusa_logits_tree[
                        :,
                        int(best_idx) : int(best_idx) + 1,
                        int(accept_len) : int(accept_len) + 1,
                        :,
                    ].contiguous()
        else:
            # Safe replay mode.
            if args.replay_mode == "chunk":
                attn_mask = torch.ones((1, prefix_len + accepted_now), dtype=torch.long, device=device)
                pos = torch.arange(prefix_len, prefix_len + accepted_now, device=device).view(1, -1)
                medusa_logits_step, outputs_step, logits_step = model(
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
                    medusa_logits_step, outputs_step, logits_step = model(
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

        if args.stop_on_first_divergence and first_divergence is not None:
            print("\n[trace] stopping early on first divergence.")
            break
        if eos_token_id is not None and accepted_now > 0 and int(accepted[-1].item()) == int(eos_token_id):
            print("\n[trace] hit EOS.")
            break

    medusa_new = out_ids[0, prompt_len:].contiguous()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t_medusa1 = time.perf_counter()
    medusa_text = tokenizer.decode(medusa_new, skip_special_tokens=True)
    print(f"\n[medusa] new_tokens={int(medusa_new.numel())}")
    print(f"[medusa] time_s={(t_medusa1 - t_medusa0):.4f} toks_s={(int(medusa_new.numel()) / max(t_medusa1 - t_medusa0, 1e-9)):.2f}")
    print(f"[medusa] text={_fmt_text(medusa_text, max_chars=280)}")
    print(f"[compare] exact_match={bool(torch.equal(medusa_new, baseline_new[: medusa_new.numel()])) and int(medusa_new.numel()) == int(baseline_new.numel())}")
    if first_divergence is not None:
        print(
            f"[compare] first_divergence step={first_divergence['step']} "
            f"gen_offset={first_divergence['gen_offset']} "
            f"step_offset={first_divergence['mismatch_offset_in_step']}"
        )

    return {
        "prompt": prompt,
        "prompt_len": int(prompt_len),
        "settings": {
            "verify_mode": args.verify_mode,
            "single_pass_cache": bool(args.single_pass_cache),
            "replay_mode": args.replay_mode,
            "conv_chunk_impl": str(args.conv_chunk_impl),
            "conv_chunk_patch_variant": str(args.conv_chunk_patch_variant),
            "temperature": float(args.temperature),
            "posterior_threshold": float(args.posterior_threshold),
            "posterior_alpha": float(args.posterior_alpha),
            "top_p": float(args.top_p),
            "sampling": args.sampling,
            "fast": bool(args.fast),
            "max_new_tokens": int(args.max_new_tokens),
            "handoff_boundary_recompute": bool(handoff_boundary_recompute),
            "risky_one_token_confirm": bool(risky_one_token_confirm),
            "risky_prob_gap": float(risky_prob_gap),
            "risky_chunk_recompute": bool(risky_chunk_recompute),
            "risky_chunk_prob_gap": float(risky_chunk_prob_gap),
            "risky_chunk_exact_mode": str(risky_chunk_exact_mode),
            "risky_spec0_confirm": bool(risky_spec0_confirm),
            "risky_spec0_prob_gap": float(risky_spec0_prob_gap),
            "risky_spec0_force_truncate_gap": float(risky_spec0_force_truncate_gap),
            "risky_spec0_exact_mode": str(risky_spec0_exact_mode),
            "risky_spec0_refit_prefill": bool(risky_spec0_refit_prefill),
            "risky_spec0_refit_incremental": bool(risky_spec0_refit_incremental),
            "cache_diff_debug": bool(cache_diff_debug),
            "cache_diff_max_layers": int(args.cache_diff_max_layers),
            "source_debug": bool(source_debug),
            "source_debug_full_forward": bool(source_debug_full_forward),
            "source_debug_topk": int(source_debug_topk),
            "source_debug_token_ids": [int(x) for x in source_debug_token_ids],
            "summary_only": bool(args.summary_only),
        },
        "timing": {
            "baseline_s": float(t_baseline1 - t_baseline0),
            "baseline_toks_s": float(int(baseline_new.numel()) / max(t_baseline1 - t_baseline0, 1e-9)),
            "medusa_s": float(t_medusa1 - t_medusa0),
            "medusa_toks_s": float(int(medusa_new.numel()) / max(t_medusa1 - t_medusa0, 1e-9)),
        },
        "boundary_recompute_stats": {
            "calls": int(boundary_recompute_calls),
            "time_s": float(boundary_recompute_time_s),
            "time_share_pct": float(100.0 * boundary_recompute_time_s / max((t_medusa1 - t_medusa0), 1e-9)),
        },
        "risky_confirm_stats": {
            "calls": int(risky_confirm_calls),
            "skipped": int(risky_confirm_skipped),
            "time_s": float(risky_confirm_time_s),
            "time_share_pct": float(100.0 * risky_confirm_time_s / max((t_medusa1 - t_medusa0), 1e-9)),
        },
        "risky_chunk_recompute_stats": {
            "calls": int(risky_chunk_recompute_calls),
            "time_s": float(risky_chunk_recompute_time_s),
            "time_share_pct": float(100.0 * risky_chunk_recompute_time_s / max((t_medusa1 - t_medusa0), 1e-9)),
            "exact_full_forward_calls": int(risky_chunk_exact_full_forward_calls),
            "exact_full_forward_time_s": float(risky_chunk_exact_full_forward_time_s),
        },
        "risky_spec0_confirm_stats": {
            "calls": int(spec0_confirm_calls),
            "skipped": int(spec0_confirm_skipped),
            "truncations": int(spec0_truncate_count),
            "force_truncations": int(spec0_force_truncate_count),
            "time_s": float(spec0_confirm_time_s),
            "time_share_pct": float(100.0 * spec0_confirm_time_s / max((t_medusa1 - t_medusa0), 1e-9)),
            "refit_prefill_calls": int(spec0_refit_calls),
            "refit_prefill_time_s": float(spec0_refit_time_s),
            "refit_incremental_calls": int(spec0_refit_incr_calls),
            "refit_incremental_time_s": float(spec0_refit_incr_time_s),
            "exact_full_forward_calls": int(spec0_exact_full_forward_calls),
            "exact_full_forward_time_s": float(spec0_exact_full_forward_time_s),
        },
        "cache_diff_stats": {
            "observations": int(cache_diff_observations),
            "max_attn_abs": float(cache_diff_max_attn),
            "max_conv_abs": float(cache_diff_max_conv),
        },
        "baseline": {
            "tokens": [int(x) for x in baseline_new.tolist()],
            "text": baseline_text,
        },
        "medusa": {
            "tokens": [int(x) for x in medusa_new.tolist()],
            "text": medusa_text,
        },
        "first_divergence": first_divergence,
        "steps": trace_steps,
    }


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser()
    p.add_argument("--model_dir", type=str, required=True)
    p.add_argument("--medusa_head_path", type=str, default="checkpoints/lfm2_medusa_heads/3389/medusa_head.safetensors")
    p.add_argument("--local_files_only", action="store_true", default=True)

    p.add_argument("--prompt", type=str, default="Write a short poem about silicon chips.")
    p.add_argument("--prompt_template", type=str, default=None)
    p.add_argument("--prompt_ultrachat", action="store_true")
    p.add_argument("--ultrachat_path", type=str, default="ultrachat_5k.json")
    p.add_argument("--ultrachat_index", type=int, default=0)

    p.add_argument("--medusa_choices_preset", type=str, default="small", choices=["small", "medium", "large", "custom"])
    p.add_argument("--medusa_choices_custom_path", type=str, default="plots/medusa_tree_calibration/best_medusa_choices.py")

    p.add_argument("--verify_mode", type=str, default="batched", choices=["batched", "slow"])
    p.add_argument("--cache_strategy", type=str, default="probe_branch_cache", choices=["probe_branch_cache", "replay"])
    p.add_argument("--replay_mode", type=str, default="chunk", choices=["chunk", "token"])
    p.add_argument("--single_pass_cache", dest="single_pass_cache", action="store_true")
    p.add_argument("--no_single_pass_cache", dest="single_pass_cache", action="store_false")
    p.set_defaults(single_pass_cache=True)

    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--posterior_threshold", type=float, default=0.09)
    p.add_argument("--posterior_alpha", type=float, default=0.3)
    p.add_argument("--top_p", type=float, default=0.8)
    p.add_argument("--sampling", type=str, default="typical", choices=["typical", "nucleus"])
    p.add_argument("--fast", action="store_true", default=True)
    p.add_argument("--max_steps", type=int, default=128)
    p.add_argument("--max_new_tokens", type=int, default=64)
    p.add_argument("--eos_token_id", type=int, default=None)

    p.add_argument("--conv_chunk_patch", action="store_true")
    p.add_argument("--no_conv_chunk_patch", action="store_true")
    p.add_argument("--no_conv_patch_store_steps", action="store_true")
    p.add_argument("--conv_patch_sync_timing", action="store_true")
    p.add_argument("--conv_chunk_impl", type=str, default="baseline", choices=["baseline", "layout_opt"])
    p.add_argument("--conv_chunk_patch_variant", type=str, default="alt", choices=["current", "alt"])

    p.add_argument("--rows_to_print", type=int, default=8)
    p.add_argument("--positions_to_print", type=int, default=8)
    p.add_argument("--print_topk", type=int, default=5)
    p.add_argument("--max_heads_print", type=int, default=4)
    p.add_argument("--print_text", action="store_true")
    p.add_argument("--summary_only", action="store_true", help="Suppress per-step trace printing and omit step traces from JSON.")
    p.add_argument("--stop_on_first_divergence", action="store_true")
    p.add_argument("--compare_full_forward", action="store_true")
    p.add_argument(
        "--handoff_boundary_recompute",
        action="store_true",
        help="Recompute only chosen-row accepted chunk at handoff boundary and use refreshed seed logits/cache.",
    )
    p.add_argument(
        "--risky_one_token_confirm",
        action="store_true",
        help="On risky boundaries, recompute exactly one boundary token using selected-row pre-last cache.",
    )
    p.add_argument(
        "--risky_prob_gap",
        type=float,
        default=0.0,
        help="Risk trigger threshold on handoff top1-top2 probability gap (e.g., 0.01).",
    )
    p.add_argument(
        "--risky_chunk_recompute",
        action="store_true",
        help="On risky boundaries, recompute chosen accepted chunk from canonical pre-step cache and use refreshed handoff.",
    )
    p.add_argument(
        "--risky_chunk_prob_gap",
        type=float,
        default=0.0,
        help="Risk trigger threshold for --risky_chunk_recompute on handoff top1-top2 probability gap.",
    )
    p.add_argument(
        "--risky_chunk_exact_mode",
        type=str,
        default="cache",
        choices=["cache", "full_forward"],
        help="Handoff seed source for risky chunk recompute: cache recompute logits or full-forward exact logits.",
    )
    p.add_argument(
        "--risky_spec0_confirm",
        action="store_true",
        help="On risky first-speculative token boundaries, do one-token exact confirm and truncate on mismatch.",
    )
    p.add_argument(
        "--risky_spec0_prob_gap",
        type=float,
        default=0.0,
        help="Risk trigger threshold on verify_logits[row,pos=0] top1-top2 probability gap.",
    )
    p.add_argument(
        "--risky_spec0_force_truncate_gap",
        type=float,
        default=0.0,
        help="If exact one-token confirm still has <= this top1-top2 prob gap, truncate accepted length to 1.",
    )
    p.add_argument(
        "--risky_spec0_exact_mode",
        type=str,
        default="cache",
        choices=["cache", "full_forward"],
        help="Exactness source for risky spec0 confirm: cache one-token forward or full-forward over out_ids+tok0.",
    )
    p.add_argument(
        "--risky_spec0_refit_prefill",
        action="store_true",
        help="Before risky spec0 confirm, rebuild canonical prefix cache via prefill(out_ids).",
    )
    p.add_argument(
        "--risky_spec0_refit_incremental",
        action="store_true",
        help="Before risky spec0 confirm, rebuild canonical prefix cache by token-by-token replay from prompt.",
    )
    p.add_argument(
        "--cache_diff_debug",
        action="store_true",
        help="When risky confirm is applied, compare selected-row cache vs recomputed boundary cache per layer.",
    )
    p.add_argument(
        "--cache_diff_max_layers",
        type=int,
        default=24,
        help="Max layers to include in per-layer cache diff output (0 means all).",
    )
    p.add_argument(
        "--source_debug",
        action="store_true",
        help="Passive diagnostics: compare fast handoff seed/cache against canonical chosen-chunk recompute per step.",
    )
    p.add_argument(
        "--source_debug_full_forward",
        action="store_true",
        help="When --source_debug is enabled, also compute full-forward handoff seed diagnostics (slow).",
    )
    p.add_argument(
        "--source_debug_topk",
        type=int,
        default=5,
        help="Top-k size (with raw logits) saved in source debug for handoff seeds.",
    )
    p.add_argument(
        "--source_debug_token_ids",
        type=str,
        default="",
        help="Comma-separated token IDs to probe in source debug seed distributions, e.g. '7376,7305'.",
    )
    p.add_argument("--json_out", type=str, default=None)
    return p


def main() -> None:
    args = build_parser().parse_args()

    if args.cache_strategy != "probe_branch_cache" and args.single_pass_cache:
        raise ValueError("single_pass_cache requires --cache_strategy probe_branch_cache.")
    if args.temperature != 0.0:
        print("[warn] This tracer is most useful with --temperature 0.0 (greedy acceptance).")
    if float(args.risky_prob_gap) < 0.0:
        raise ValueError("--risky_prob_gap must be >= 0.")
    if float(args.risky_chunk_prob_gap) < 0.0:
        raise ValueError("--risky_chunk_prob_gap must be >= 0.")
    if float(args.risky_spec0_prob_gap) < 0.0:
        raise ValueError("--risky_spec0_prob_gap must be >= 0.")
    if float(args.risky_spec0_force_truncate_gap) < 0.0:
        raise ValueError("--risky_spec0_force_truncate_gap must be >= 0.")
    if int(args.source_debug_topk) <= 0:
        raise ValueError("--source_debug_topk must be > 0.")
    if args.risky_one_token_confirm and float(args.risky_prob_gap) <= 0.0:
        print("[warn] --risky_one_token_confirm enabled but --risky_prob_gap<=0: no boundaries will trigger.")
    if args.risky_chunk_recompute and float(args.risky_chunk_prob_gap) <= 0.0:
        print("[warn] --risky_chunk_recompute enabled but --risky_chunk_prob_gap<=0: no boundaries will trigger.")
    if (not args.risky_chunk_recompute) and args.risky_chunk_exact_mode != "cache":
        print("[warn] --risky_chunk_exact_mode has no effect unless --risky_chunk_recompute is enabled.")
    if args.risky_spec0_confirm and float(args.risky_spec0_prob_gap) <= 0.0:
        print("[warn] --risky_spec0_confirm enabled but --risky_spec0_prob_gap<=0: no boundaries will trigger.")
    if args.handoff_boundary_recompute and args.risky_chunk_recompute:
        print("[warn] both boundary recompute modes enabled; risky chunk recompute takes precedence on triggered steps.")
    if args.risky_spec0_refit_prefill and args.risky_spec0_refit_incremental:
        print("[warn] both spec0 refit modes enabled; using --risky_spec0_refit_incremental precedence.")
    if args.cache_diff_debug and not (args.risky_one_token_confirm or args.risky_spec0_confirm):
        print("[warn] --cache_diff_debug is most useful with --risky_one_token_confirm or --risky_spec0_confirm.")
    if args.source_debug_full_forward and not args.source_debug:
        print("[warn] --source_debug_full_forward has no effect unless --source_debug is enabled.")

    prompt = _load_prompt(args)
    if args.print_text:
        print(f"[prompt] {_fmt_text(prompt, max_chars=800)}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32

    print(f"Loading model: {args.model_dir}")
    model = msc.MedusaLfm2Model.from_pretrained(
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

    if args.medusa_head_path:
        print(f"Loading medusa heads: {args.medusa_head_path}")
        model.load_medusa_heads(args.medusa_head_path, strict=False)
        print(f"[medusa_head] heads={model.medusa_num_heads} layers={model.medusa_num_layers}")

    model._conv_patch_store_steps = not bool(args.no_conv_patch_store_steps)
    model._conv_patch_sync_timing = bool(args.conv_patch_sync_timing)
    model._conv_chunk_impl = str(args.conv_chunk_impl)
    model._conv_chunk_patch_variant = str(args.conv_chunk_patch_variant)

    if not args.no_conv_chunk_patch:
        msc.apply_lfm2_conv_chunk_patch(model)

    trace = trace_one_prompt(model, tokenizer, prompt, args)

    out_path = _ensure_parent(args.json_out)
    if out_path is not None:
        with open(out_path, "w") as f:
            json.dump(trace, f, indent=2)
        print(f"[trace] wrote json: {out_path}")


if __name__ == "__main__":
    main()
