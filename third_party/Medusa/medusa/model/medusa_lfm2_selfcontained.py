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

import os
import time
import inspect
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from safetensors.torch import load_file as safe_load_file

from transformers import AutoTokenizer
from transformers.models.lfm2.modeling_lfm2 import Lfm2ForCausalLM


# -------------------------
# Constants
# -------------------------
TOPK = 10  # placeholder; must match training of heads if baked into choices


# -------------------------
# Utils (from your pasted code)
# -------------------------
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

    def load_medusa_heads(self, medusa_head_path: str, strict: bool = False):
        """
        Loads only medusa_head weights from a safetensors file.
        """
        sd = safe_load_file(medusa_head_path)
        # Many checkpoints store only medusa_head.* keys; but just in case:
        medusa_sd = {k: v for k, v in sd.items() if k.startswith("medusa_head.")}
        if len(medusa_sd) == 0:
            # fallback: try load all
            medusa_sd = sd

        missing, unexpected = self.load_state_dict(medusa_sd, strict=strict)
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
        return medusa_last, logits_last, outputs.past_key_values

    @torch.inference_mode()
    def _verify_candidates_slow(
        self,
        prefix_len: int,
        candidates: torch.Tensor,         # [X,L]
        past_key_values,
    ) -> torch.Tensor:
        """
        Correct but slow verifier for LFM2:
        For each candidate path, run base model forward on its tokens with the prefix cache.
        Returns logits_tree: [X, L, V]
          where logits_tree[x, t] is distribution after consuming candidates[x, t]
          (i.e. predicts token t+1 along that candidate; last t predicts next after final token).
        """
        device = candidates.device
        X, L = candidates.shape
        logits_list = []

        # full attention mask length = prefix_len + L
        full_attn = torch.ones((1, prefix_len + L), dtype=torch.long, device=device)

        for x in range(X):
            seq = candidates[x].view(1, -1)  # [1,L]
            pos = torch.arange(prefix_len, prefix_len + L, device=device).view(1, -1)

            # Run model on candidate tokens using prefix cache
            medusa_logits_step, outputs_step, logits_step = self(
                input_ids=seq,
                attention_mask=full_attn,
                past_key_values=past_key_values,
                position_ids=pos,
                use_cache=False,          # verification doesn't need updated cache
                medusa_forward=True,
                return_dict=True,
            )
            # logits_step: [1,L,V] -> keep [L,V]
            logits_list.append(logits_step[0])

        logits_tree = torch.stack(logits_list, dim=0)  # [X,L,V]
        return logits_tree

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
    ) -> torch.Tensor:
        """
        Step-by-step Medusa generation for LFM2 (safe replay version):
        - draft candidates
        - slow verify candidates with base model (correctness first)
        - posterior acceptance
        - commit accepted tokens
        - replay accepted tokens once to update cache + next logits

        This is the version you can trust while building/validating.
        """
        assert input_ids.dim() == 2 and input_ids.size(0) == 1, "Batch size must be 1."
        device = input_ids.device

        if eos_token_id is None:
            eos_token_id = getattr(self.config, "eos_token_id", None)

        prompt_len = int(input_ids.shape[1])
        input_ids = input_ids.clone()

        # Buffers
        buffers = generate_medusa_buffers(medusa_choices, device=device)

        # Prefill
        medusa_logits, logits, pkv = self._prefill(input_ids)

        steps = 0
        while steps < int(max_steps):
            steps += 1

            if max_new_tokens is not None:
                gen_so_far = int(input_ids.shape[1] - prompt_len)
                if gen_so_far >= int(max_new_tokens):
                    break

            prefix_len = int(input_ids.shape[1])

            # Propose
            candidates, tree_candidates = generate_candidates(
                medusa_logits=medusa_logits,   # [H,1,1,V]
                logits=logits,                 # [1,1,V]
                tree_indices=buffers["tree_indices"],
                retrieve_indices=buffers["retrieve_indices"],
                temperature=temperature,
                posterior_threshold=posterior_threshold,
                posterior_alpha=posterior_alpha,
                top_p=top_p,
                sampling=sampling,
                fast=fast,
            )
            # candidates: [X,L]
            X, L = candidates.shape

            # HARD ANCHOR token0 to base greedy next-token (safety)
            base_next = torch.argmax(logits[0, 0, :], dim=-1)
            candidates[:, 0] = base_next

            # Verify (slow but correct)
            logits_tree = self._verify_candidates_slow(prefix_len, candidates, pkv)  # [X,L,V]

            # Posterior decision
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
            accepted = candidates[best_idx, :accepted_now].contiguous()  # [accepted_now]

            # EOS trimming
            if eos_token_id is not None:
                eos_hits = (accepted == int(eos_token_id)).nonzero(as_tuple=False)
                if eos_hits.numel() > 0:
                    cut = int(eos_hits[0].item()) + 1
                    accepted = accepted[:cut]
                    accepted_now = int(accepted.numel())

            # Commit tokens
            input_ids = torch.cat([input_ids, accepted.view(1, -1)], dim=-1)

            # Replay accepted tokens to advance cache safely
            # (This is your correctness-first cache strategy)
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
            logits = logits_step[:, -1:, :].contiguous()                    # [1,1,V]
            medusa_logits = medusa_logits_step[:, :, -1:, :].contiguous()   # [H,1,1,V]

            if debug:
                print(f"[step {steps}] best={best_idx} accept={accepted_now} total_len={input_ids.shape[1]}")

            # stop if EOS produced
            if eos_token_id is not None and accepted_now > 0 and int(accepted[-1].item()) == int(eos_token_id):
                break

        return input_ids


# -------------------------
# Step-by-step checks
# -------------------------
def check_forward(model: MedusaLfm2Model, tokenizer: AutoTokenizer, prompt: str):
    print("\n[CHECK] forward(medusa_forward=True)")
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    input_ids = inputs["input_ids"]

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


def check_buffers(device: str):
    print("\n[CHECK] generate_medusa_buffers()")
    choices = [[0], [1], [2], [0, 0], [0, 1], [0, 0, 0], [0, 0, 1]]
    buf = generate_medusa_buffers(choices, device=device)
    for k, v in buf.items():
        print(k, tuple(v.shape))
    assert buf["tree_indices"].dim() == 1
    assert buf["retrieve_indices"].dim() == 2


def check_candidates(model: MedusaLfm2Model, tokenizer: AutoTokenizer, prompt: str, device: str):
    print("\n[CHECK] generate_candidates()")
    choices = [[0], [1], [2], [0, 0], [0, 1], [0, 0, 0], [0, 0, 1]]
    buf = generate_medusa_buffers(choices, device=device)

    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    input_ids = inputs["input_ids"]
    medusa_last, logits_last, pkv = model._prefill(input_ids)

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


def check_verify(model: MedusaLfm2Model, tokenizer: AutoTokenizer, prompt: str, device: str):
    print("\n[CHECK] slow verification shapes")
    choices = [[0], [1], [2], [0, 0], [0, 1], [0, 0, 0], [0, 0, 1]]
    buf = generate_medusa_buffers(choices, device=device)

    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    input_ids = inputs["input_ids"]
    medusa_last, logits_last, pkv = model._prefill(input_ids)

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
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    out_ids = model.medusa_generate(
        inputs["input_ids"],
        medusa_choices=choices,
        temperature=0.0,
        max_new_tokens=20,
        debug=True,
    )
    gen = out_ids[0, inputs["input_ids"].shape[1] :]
    print("generated:", tokenizer.decode(gen, skip_special_tokens=True))


# -------------------------
# CLI
# -------------------------
def main():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--model_dir", type=str, required=True)
    parser.add_argument("--medusa_head_path", type=str, default=None)
    parser.add_argument("--prompt", type=str, default="Write a short poem about silicon chips.")
    parser.add_argument("--local_files_only", action="store_true", default=True)
    parser.add_argument("--check", type=str, default="forward",
                        choices=["forward", "buffers", "candidates", "verify", "generate"])
    args = parser.parse_args()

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

    # Run chosen check
    if args.check == "forward":
        check_forward(model, tokenizer, args.prompt)
    elif args.check == "buffers":
        check_buffers(device=device)
    elif args.check == "candidates":
        check_candidates(model, tokenizer, args.prompt, device=device)
    elif args.check == "verify":
        check_verify(model, tokenizer, args.prompt, device=device)
    elif args.check == "generate":
        check_generate(model, tokenizer, args.prompt, device=device)

    print("\nDone.")


if __name__ == "__main__":
    main()
