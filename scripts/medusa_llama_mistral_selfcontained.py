#!/usr/bin/env python3
"""
Self-contained Medusa prototype for Llama/Mistral (attention-only) models.

Purpose:
- Provide a comparison script to LFM2 Medusa, using standard KV caches.
- Verify batched vs slow verification equivalence.
- Run a single-pass Medusa loop (batched verify) and compare to slow/replay.
"""

import copy
import time
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer


# -------------------------
# Constants
# -------------------------
TOPK = 10


# -------------------------
# Utils (similar to LFM2 script)
# -------------------------
def pad_path(path: List[int], length: int, pad_value: int = -2) -> List[int]:
    return path + [pad_value] * (length - len(path))


def generate_medusa_buffers(medusa_choices, device="cuda"):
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
    if temperature == 0 or fast:
        base_next = torch.argmax(logits[:, -1, :], dim=-1)  # [1]
        candidates_logit = base_next
    else:
        probs = torch.softmax(logits[:, -1, :] / temperature, dim=-1)
        if sampling == "typical":
            entropy = -torch.sum(probs * torch.log(probs + 1e-5), dim=-1)
            threshold = torch.minimum(
                torch.ones_like(entropy) * posterior_threshold,
                torch.exp(-entropy) * posterior_alpha,
            )
            mask = probs < threshold.unsqueeze(-1)
            logit = logits[:, -1, :].clone()
            logit[mask] = float("-inf")
            candidates_logit = torch.multinomial(torch.softmax(logit, dim=-1), 1).squeeze(0)
        else:
            candidates_logit = torch.multinomial(probs, 1).squeeze(0)

    candidates_logit = candidates_logit.view(1)

    medusa_topk = torch.topk(medusa_logits[:, 0, -1, :], TOPK, dim=-1).indices
    candidates_pool = torch.cat([candidates_logit, medusa_topk.reshape(-1)], dim=-1)
    tree_candidates = candidates_pool[tree_indices]
    tree_candidates_ext = torch.cat(
        [tree_candidates, torch.zeros((1,), dtype=torch.long, device=tree_candidates.device)], dim=0
    )
    cart_candidates = tree_candidates_ext[retrieve_indices]
    tree_candidates = tree_candidates.unsqueeze(0)
    return cart_candidates, tree_candidates


def evaluate_posterior(
    logits,
    candidates,
    temperature,
    posterior_threshold=0.3,
    posterior_alpha=0.09,
    top_p=0.8,
    sampling="typical",
    fast=True,
):
    if temperature == 0:
        posterior_mask = (candidates[:, 1:] == torch.argmax(logits[:, :-1, :], dim=-1)).int()
        accept_lengths = torch.cumprod(posterior_mask, dim=1).sum(dim=1)
        accept_length = int(accept_lengths.max().item())
        best = int(torch.argmax(accept_lengths).item()) if accept_length > 0 else 0
        return best, accept_length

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


def _validate_medusa_choices(medusa_choices: List[List[int]], num_heads: int, topk: int) -> None:
    if not medusa_choices:
        raise ValueError("medusa_choices must be non-empty.")
    max_depth = 0
    max_choice = -1
    for path in medusa_choices:
        if not path:
            raise ValueError("Each medusa choice path must be non-empty.")
        for v in path:
            if not isinstance(v, int) or v < 0:
                raise ValueError(f"Invalid medusa choice index: {v!r}")
            max_choice = max(max_choice, v)
        max_depth = max(max_depth, len(path))
    if max_depth > int(num_heads):
        raise ValueError(
            f"medusa_choices depth {max_depth} exceeds medusa_num_heads {num_heads}."
        )
    if max_choice >= int(topk):
        raise ValueError(
            f"medusa_choices index {max_choice} exceeds TOPK-1={topk - 1}."
        )


def _print_tensor(name: str, x: Any) -> None:
    if torch.is_tensor(x):
        print(f"  - {name}: shape={tuple(x.shape)} dtype={x.dtype} device={x.device}")
    else:
        print(f"  - {name}: {type(x).__name__}")


def _print_pkv_summary(pkv: Any, tag: str, max_layers: int = 4) -> None:
    print(f"\n[CACHE] {tag}")
    print(f"  - type: {type(pkv)}")
    if not isinstance(pkv, (tuple, list)):
        return
    print(f"  - layers: {len(pkv)}")
    for i, layer in enumerate(pkv[:max_layers]):
        if not isinstance(layer, (tuple, list)) or len(layer) < 2:
            print(f"  - layer {i}: {type(layer).__name__}")
            continue
        k, v = layer[0], layer[1]
        if torch.is_tensor(k):
            _print_tensor(f"key_cache[{i}]", k)
        if torch.is_tensor(v):
            _print_tensor(f"value_cache[{i}]", v)


def _repeat_past_key_values_legacy(pkv, X: int):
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


def _clone_pkv(pkv):
    return copy.deepcopy(pkv)


# -------------------------
# Medusa wrapper for Llama/Mistral
# -------------------------
class MedusaCausalLM(nn.Module):
    def __init__(self, base_model, medusa_num_heads: int, medusa_num_layers: int):
        super().__init__()
        self.base_model = base_model
        self.config = base_model.config
        self.medusa_num_heads = int(medusa_num_heads)
        self.medusa_num_layers = int(medusa_num_layers)

        hidden = self.config.hidden_size
        vocab = self.config.vocab_size
        self.medusa_head = nn.ModuleList(
            [
                nn.Sequential(
                    *[ResBlock(hidden) for _ in range(self.medusa_num_layers)],
                    nn.Linear(hidden, vocab, bias=False),
                )
                for _ in range(self.medusa_num_heads)
            ]
        )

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
        if not medusa_forward:
            return self.base_model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                past_key_values=past_key_values,
                position_ids=position_ids,
                use_cache=use_cache,
                output_hidden_states=output_hidden_states,
                return_dict=return_dict,
                **kwargs,
            )

        outputs = self.base_model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            position_ids=position_ids,
            use_cache=use_cache,
            output_hidden_states=True,
            return_dict=True,
            **kwargs,
        )

        logits = outputs.logits
        hs = outputs.hidden_states[-1]
        medusa_logits = torch.stack([head(hs) for head in self.medusa_head], dim=0)
        return medusa_logits, outputs, logits

    def _prefill(self, input_ids):
        attn_mask = torch.ones_like(input_ids, dtype=torch.long, device=input_ids.device)
        medusa_logits, outputs, logits = self(
            input_ids=input_ids,
            attention_mask=attn_mask,
            past_key_values=None,
            use_cache=True,
            medusa_forward=True,
            return_dict=True,
        )
        logits_last = logits[:, -1:, :].contiguous()
        medusa_last = medusa_logits[:, :, -1:, :].contiguous()
        return medusa_last, logits_last, outputs.past_key_values

    @torch.inference_mode()
    def _verify_candidates_slow(self, prefix_len, candidates, past_key_values):
        device = candidates.device
        X, L = candidates.shape
        logits_list = []

        full_attn = torch.ones((1, prefix_len + L), dtype=torch.long, device=device)
        cache_pos = torch.arange(prefix_len, prefix_len + L, device=device)

        for x in range(X):
            seq = candidates[x].view(1, -1)
            pos = torch.arange(prefix_len, prefix_len + L, device=device).view(1, -1)
            pkv_local = _clone_pkv(past_key_values)

            out = self.base_model(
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

        return torch.stack(logits_list, dim=0)

    @torch.inference_mode()
    def _verify_candidates_batched(self, prefix_len, candidates, past_key_values):
        device = candidates.device
        X, L = candidates.shape

        pos = torch.arange(prefix_len, prefix_len + L, device=device).view(1, -1).expand(X, -1)
        attn = torch.ones((X, prefix_len + L), dtype=torch.long, device=device)
        cache_pos = torch.arange(prefix_len, prefix_len + L, device=device)

        pkv_rep = _repeat_past_key_values_legacy(past_key_values, X)
        out = self.base_model(
            input_ids=candidates,
            attention_mask=attn,
            past_key_values=pkv_rep,
            position_ids=pos,
            cache_position=cache_pos,
            use_cache=True,
            output_hidden_states=False,
            return_dict=True,
        )
        return out.logits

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
        verify_mode: str = "batched",
        return_stats: bool = False,
        debug_diffs: bool = False,
    ):
        assert input_ids.dim() == 2 and input_ids.size(0) == 1
        device = input_ids.device
        if verify_mode not in {"batched", "slow"}:
            raise ValueError("verify_mode must be 'batched' or 'slow'")

        if eos_token_id is None:
            eos_token_id = getattr(self.config, "eos_token_id", None)

        prompt_len = int(input_ids.shape[1])
        input_ids = input_ids.clone()

        buffers = generate_medusa_buffers(medusa_choices, device=device)
        medusa_logits, logits, pkv = self._prefill(input_ids)

        stats: Dict[str, Any] | None = None
        if return_stats:
            stats = {
                "steps": 0,
                "accepted_lengths": [],
                "candidates_X": [],
                "candidates_L": [],
                "t_verify_s": 0.0,
                "t_debug_diff_s": 0.0,
            }

        steps = 0
        while steps < int(max_steps):
            steps += 1
            if max_new_tokens is not None:
                gen_so_far = int(input_ids.shape[1] - prompt_len)
                if gen_so_far >= int(max_new_tokens):
                    break

            prefix_len = int(input_ids.shape[1])

            candidates, _ = generate_candidates(
                medusa_logits=medusa_logits,
                logits=logits,
                tree_indices=buffers["tree_indices"],
                retrieve_indices=buffers["retrieve_indices"],
                temperature=temperature,
                posterior_threshold=posterior_threshold,
                posterior_alpha=posterior_alpha,
                top_p=top_p,
                sampling=sampling,
                fast=fast,
            )
            X, L = candidates.shape

            base_next = torch.argmax(logits[0, 0, :], dim=-1)
            candidates[:, 0] = base_next

            t0_verify = time.perf_counter()
            if verify_mode == "slow":
                logits_tree = self._verify_candidates_slow(prefix_len, candidates, pkv)
            else:
                logits_tree = self._verify_candidates_batched(prefix_len, candidates, pkv)
            t1_verify = time.perf_counter()

            if stats is not None:
                stats["t_verify_s"] += float(t1_verify - t0_verify)

            if debug_diffs and verify_mode == "batched":
                t0d = time.perf_counter()
                logits_tree_slow = self._verify_candidates_slow(prefix_len, candidates, pkv)
                diff = (logits_tree - logits_tree_slow).abs()
                max_diff = float(diff.max().item())
                mean_diff = float(diff.mean().item())
                print(f"[debug_diffs step {steps}] max={max_diff:.6f} mean={mean_diff:.6f}")
                t1d = time.perf_counter()
                if stats is not None:
                    stats["t_debug_diff_s"] += float(t1d - t0d)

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

            accepted_now = int(accept_len + 1)
            accepted = candidates[best_idx, :accepted_now].contiguous()

            if eos_token_id is not None:
                eos_hits = (accepted == int(eos_token_id)).nonzero(as_tuple=False)
                if eos_hits.numel() > 0:
                    cut = int(eos_hits[0].item()) + 1
                    accepted = accepted[:cut]
                    accepted_now = int(accepted.numel())

            if stats is not None:
                stats["steps"] = int(steps)
                stats["accepted_lengths"].append(int(accepted_now))
                stats["candidates_X"].append(int(X))
                stats["candidates_L"].append(int(L))

            input_ids = torch.cat([input_ids, accepted.view(1, -1)], dim=-1)

            # replay accepted tokens to update pkv/logits/medusa_logits
            attn_mask = torch.ones((1, prefix_len + accepted_now), dtype=torch.long, device=device)
            pos = torch.arange(prefix_len, prefix_len + accepted_now, device=device).view(1, -1)
            medusa_logits_step, outputs_step, logits_step = self(
                input_ids=accepted.view(1, -1),
                attention_mask=attn_mask,
                past_key_values=pkv,
                position_ids=pos,
                use_cache=True,
                medusa_forward=True,
                return_dict=True,
            )
            pkv = outputs_step.past_key_values
            logits = logits_step[:, -1:, :].contiguous()
            medusa_logits = medusa_logits_step[:, :, -1:, :].contiguous()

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
            return input_ids, stats
        return input_ids


class ResBlock(nn.Module):
    def __init__(self, hidden_size: int):
        super().__init__()
        self.linear = nn.Linear(hidden_size, hidden_size)
        torch.nn.init.zeros_(self.linear.weight)
        self.act = nn.SiLU()

    def forward(self, x):
        return x + self.act(self.linear(x))


# -------------------------
# Checks
# -------------------------
def check_verify_batched_matches_slow(model, tokenizer, prompt, device):
    print("\n[CHECK] batched verification matches slow verification (llama/mistral)")
    choices = [[0], [1], [2]]
    _validate_medusa_choices(choices, num_heads=model.medusa_num_heads, topk=TOPK)
    buf = generate_medusa_buffers(choices, device=device)

    inputs = tokenizer(prompt, return_tensors="pt").to(model.base_model.device)
    input_ids = inputs["input_ids"]
    print(f"  - prompt: {prompt!r}")
    _print_tensor("input_ids", input_ids)

    medusa_last, logits_last, pkv = model._prefill(input_ids)
    _print_pkv_summary(pkv, tag="prefill cache", max_layers=3)

    cart, _ = generate_candidates(
        medusa_logits=medusa_last,
        logits=logits_last,
        tree_indices=buf["tree_indices"],
        retrieve_indices=buf["retrieve_indices"],
        temperature=0.0,
        fast=True,
    )

    prefix_len = int(input_ids.shape[1])
    slow = model._verify_candidates_slow(prefix_len, cart, pkv)
    batched = model._verify_candidates_batched(prefix_len, cart, pkv)

    max_diff = (slow - batched).abs().max().item()
    print(f"max |slow-batched| = {max_diff}")
    if max_diff < 1e-3:
        print("✅ Batched verifier matches slow verifier.")
    else:
        print("⚠️  Batched verifier differs from slow verifier.")


def check_medusa_single_pass(model, tokenizer, prompt, device, medusa_choices):
    print("\n[CHECK] medusa single-pass (llama/mistral)")
    inputs = tokenizer(prompt, return_tensors="pt").to(model.base_model.device)
    input_ids = inputs["input_ids"]
    prompt_len = int(input_ids.shape[1])

    t0 = time.perf_counter()
    out_ids, stats = model.medusa_generate(
        input_ids,
        medusa_choices=medusa_choices,
        temperature=0.0,
        max_new_tokens=32,
        debug=True,
        verify_mode="batched",
        return_stats=True,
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


def _format_stats(tag: str, stats: Dict[str, Any] | None, prompt_len: int, out_ids: torch.Tensor) -> None:
    if stats is None:
        return
    print(f"\n[STATS] {tag}")
    print(f"  - generated tokens: {int(out_ids.shape[1] - prompt_len)}")
    print(f"  - steps: {stats.get('steps')}")
    print(f"  - avg accept len: {stats.get('avg_accept_len')}")
    print(f"  - avg candidates X: {stats.get('avg_X')}")
    print(f"  - avg candidates L: {stats.get('avg_L')}")
    if stats.get("t_verify_s") is not None:
        print(f"  - verify time (s): {stats.get('t_verify_s'):.4f}")
    if stats.get("t_debug_diff_s") is not None:
        print(f"  - debug diff time (s): {stats.get('t_debug_diff_s'):.4f}")


def get_medusa_choices(preset: str) -> List[List[int]]:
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
    raise ValueError(f"Unknown medusa_choices preset: {preset}")


def main():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--model_dir", type=str, required=True)
    parser.add_argument("--prompt", type=str, default="Write a short poem about silicon chips.")
    parser.add_argument("--local_files_only", action="store_true", default=True)
    parser.add_argument(
        "--check",
        type=str,
        default="verify_batched",
        choices=["verify_batched", "medusa_single_pass"],
    )
    parser.add_argument(
        "--medusa_choices_preset",
        type=str,
        default="small",
        choices=["small", "medium", "large"],
    )
    parser.add_argument("--medusa_num_heads", type=int, default=3)
    parser.add_argument("--medusa_num_layers", type=int, default=2)
    parser.add_argument("--debug_diffs", action="store_true")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32

    print(f"Loading base model from: {args.model_dir}")
    cfg = AutoConfig.from_pretrained(args.model_dir, local_files_only=args.local_files_only)
    base = AutoModelForCausalLM.from_pretrained(
        args.model_dir,
        torch_dtype=dtype,
        device_map="auto" if device == "cuda" else None,
        local_files_only=args.local_files_only,
    )
    base.eval()

    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=args.local_files_only)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = MedusaCausalLM(base, args.medusa_num_heads, args.medusa_num_layers).to(base.device)
    model.eval()

    choices = get_medusa_choices(args.medusa_choices_preset)
    _validate_medusa_choices(choices, num_heads=model.medusa_num_heads, topk=TOPK)

    if args.check == "verify_batched":
        check_verify_batched_matches_slow(model, tokenizer, args.prompt, device=device)
    elif args.check == "medusa_single_pass":
        check_medusa_single_pass(model, tokenizer, args.prompt, device=device, medusa_choices=choices)

    print("\nDone.")


if __name__ == "__main__":
    main()
