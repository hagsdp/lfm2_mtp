import time
import torch
import torch.nn as nn

import inspect

import torch.nn.functional as F
from transformers.models.lfm2.modeling_lfm2 import Lfm2ForCausalLM
from .utils import (
    generate_medusa_buffers,
    generate_candidates,
    tree_decoding,
    evaluate_posterior,
    # add anything else you actually use
)
from typing import Any, Dict, List, Optional

class ResBlock(nn.Module):
    def __init__(self, hidden_size):
        super().__init__()
        self.linear = nn.Linear(hidden_size, hidden_size)
        torch.nn.init.zeros_(self.linear.weight)
        self.act = nn.SiLU()

    def forward(self, x):
        return x + self.act(self.linear(x))

class MedusaLfm2Model(Lfm2ForCausalLM):
    """
    Medusa wrapper for LFM2 that:
      - uses LFM2 native cache objects (e.g., Lfm2HybridConvCache)
      - adds Medusa heads on top of the last hidden state
      - projects Medusa head outputs to vocab using the base lm_head weights
      - returns shapes compatible with Medusa utils:
          medusa_logits: [num_heads, B, T, V]
          logits:        [B, T, V]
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
        # Initialize heads near zero
        for head in self.medusa_head:
            last = head[-1]
            nn.init.eye_(last.weight)
            last.weight.data += 1e-3 * torch.randn_like(last.weight)

    @property
    def base_model(self):
        # LFM2ForCausalLM is its own base model in this context
        return self

    def _to_xtv(self, logits, X: int):
        # expected [X, T, V]
        if logits.dim() != 3:
            raise ValueError(f"logits must be 3D, got {logits.shape}")

        # already [X, T, V]
        if logits.shape[0] == X:
            return logits.contiguous()

        # sometimes [T, X, V]
        if logits.shape[1] == X:
            return logits.permute(1, 0, 2).contiguous()

        raise ValueError(f"Can't normalize logits shape {logits.shape} for X={X}")


    def _to_hxtv(self, medusa_logits, X: int):
        # expected [H, X, T, V]
        if medusa_logits.dim() != 4:
            raise ValueError(f"medusa_logits must be 4D, got {medusa_logits.shape}")

        H = len(self.medusa_head)

        # [H, X, T, V]
        if medusa_logits.shape[0] == H and medusa_logits.shape[1] == X:
            return medusa_logits.contiguous()

        # [X, H, T, V] -> [H, X, T, V]
        if medusa_logits.shape[0] == X and medusa_logits.shape[1] == H:
            return medusa_logits.permute(1, 0, 2, 3).contiguous()

        # [H, T, X, V] -> [H, X, T, V]  (rare but safe)
        if medusa_logits.shape[0] == H and medusa_logits.shape[2] == X:
            return medusa_logits.permute(0, 2, 1, 3).contiguous()

        # [T, H, X, V] -> [H, X, T, V]  (rare but safe)
        if medusa_logits.shape[1] == H and medusa_logits.shape[2] == X:
            return medusa_logits.permute(1, 2, 0, 3).contiguous()

        raise ValueError(f"Can't normalize medusa_logits shape {medusa_logits.shape} for H={H}, X={X}")



    def _normalize_position_ids(self, position_ids, input_ids, kwargs):
        # LFM2 expects position_ids as [B, T] and integer dtype.
        if position_ids is None:
            position_ids = kwargs.pop("position_ids", None)

        if position_ids is not None:
            if position_ids.dim() == 1:
                position_ids = position_ids.unsqueeze(0)  # [T] -> [1, T]
            if input_ids is not None and position_ids.size(0) != input_ids.size(0):
                position_ids = position_ids.expand(input_ids.size(0), -1)
            if input_ids is not None:
                position_ids = position_ids.to(device=input_ids.device)
            position_ids = position_ids.long()

        return position_ids

    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        past_key_values=None,
        position_ids=None,
        use_cache=True,
        output_hidden_states=True,
        medusa_forward=False,
        return_dict=None,
        **kwargs,
    ):
        # Avoid passing return_dict twice (generate() passes it)
        if return_dict is None:
            return_dict = kwargs.pop("return_dict", True)
        else:
            kwargs.pop("return_dict", None)

        # Fix position_ids shape for LFM2
        position_ids = self._normalize_position_ids(position_ids, input_ids, kwargs)

        # Normal HF behavior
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

        # Medusa behavior: must return (medusa_logits, outputs, logits)
        outputs = super().forward(
            input_ids=input_ids,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            position_ids=position_ids,
            use_cache=use_cache,
            output_hidden_states=True,   # force hidden states for medusa heads
            return_dict=True,            # ensure outputs.hidden_states exists
            **kwargs,
        )

        logits = outputs.logits                # [B, T, V]
        hs = outputs.hidden_states[-1]         # [B, T, H]

        # head_h: [Hh, B, T, H]
        head_h = torch.stack([head(hs) for head in self.medusa_head], dim=0)

        # Project using base lm_head weights: [Hh, B, T, V]
        W = self.lm_head.weight
        medusa_logits = F.linear(head_h, W)

        # IMPORTANT: return heads-first for Medusa utils
        # medusa_logits: [H, B, T, V]
        return medusa_logits, outputs, logits



    def _medusa_prefill(self, input_ids, past_key_values=None):
        # Always build a proper attention mask
        attn_mask = torch.ones_like(input_ids, dtype=torch.long, device=input_ids.device)

        medusa_logits, outputs, logits = self(
            input_ids=input_ids,
            attention_mask=attn_mask,
            past_key_values=past_key_values,
            use_cache=True,
            output_hidden_states=True,
            medusa_forward=True,
            return_dict=True,
        )

        # Shapes expected by Medusa utils:
        # medusa_logits: [H, B, T, V]
        # logits:        [B, T, V]
        return medusa_logits, logits, outputs.past_key_values




    @torch.inference_mode()
    def medusa_generate(
        self,
        input_ids,
        medusa_choices,
        temperature: float = 0.0,
        posterior_threshold: float = 0.09,
        posterior_alpha: float = 0.3,
        top_p: float = 0.8,
        sampling: str = "typical",
        fast: bool = True,
        max_steps: int = 128,
        max_new_tokens: int | None = None,
        eos_token_id: int | None = None,
        return_metrics: bool = False,
    ):
        # ---- helpers ----
        def _call(fn, **kwargs):
            """
            Call a function with kwargs, filtering to what the function accepts.
            Falls back to positional calling if keyword-call fails.
            """
            sig = inspect.signature(fn)
            params = sig.parameters

            filtered = {k: v for k, v in kwargs.items() if k in params}

            # If it supports **kwargs, great
            has_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
            if has_varkw:
                return fn(**filtered)

            # Try keyword call first
            try:
                return fn(**filtered)
            except TypeError:
                # Fallback: build positional args in signature order
                args = []
                for p in params.values():
                    if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD):
                        if p.name in filtered:
                            args.append(filtered[p.name])
                        elif p.default is inspect._empty:
                            raise
                return fn(*args)

        def _build_buffers(medusa_choices, device):
            """
            Try common buffer builders. Many Medusa versions return either:
            - (tree_indices, retrieve_indices, medusa_position_ids, ...)
            - dict with keys: tree_indices/retrieve_indices/medusa_position_ids
            """
            for name in ("generate_medusa_buffers", "prepare_medusa_buffers", "get_medusa_buffers", "build_medusa_buffers"):
                fn = globals().get(name, None)
                if fn is None:
                    continue

                sig = inspect.signature(fn)
                if "device" in sig.parameters:
                    out = fn(medusa_choices, device=device)
                else:
                    out = fn(medusa_choices)

                # dict form
                if isinstance(out, dict):
                    if "tree_indices" in out and "retrieve_indices" in out:
                        tree_indices = out["tree_indices"]
                        retrieve_indices = out["retrieve_indices"]
                        medusa_position_ids = out.get("medusa_position_ids", None)
                        return tree_indices, retrieve_indices, medusa_position_ids

                # tuple/list form
                if isinstance(out, (tuple, list)) and len(out) >= 2:
                    tree_indices = out[0]
                    retrieve_indices = out[1]
                    medusa_position_ids = out[2] if len(out) >= 3 else None
                    return tree_indices, retrieve_indices, medusa_position_ids

            raise RuntimeError(
                "Could not find a medusa buffer builder that returns tree_indices/retrieve_indices. "
                "Search your utils.py for the function that constructs retrieve_indices from medusa_choices."
            )


        # ---- start ----
        assert input_ids.dim() == 2 and input_ids.size(0) == 1, "This implementation assumes batch size 1."

        input_ids = input_ids.clone()
        device = input_ids.device

        if eos_token_id is None:
            eos_token_id = getattr(self.config, "eos_token_id", None)

        prompt_len = int(input_ids.shape[1])

        # Precompute tree buffers ONCE
        tree_indices, retrieve_indices, medusa_pos_base = _build_buffers(medusa_choices, device)

        if hasattr(tree_indices, "to"):
            tree_indices = tree_indices.to(device)
        if hasattr(retrieve_indices, "to"):
            retrieve_indices = retrieve_indices.to(device)
        if medusa_pos_base is not None and hasattr(medusa_pos_base, "to"):
            medusa_pos_base = medusa_pos_base.to(device)

        # Prefill once
        medusa_logits_full, logits_full, past_key_values = self._medusa_prefill(input_ids, past_key_values=None)

        # We only need the last position logits to propose next tokens
        # logits: [B,T,V] -> [B,1,V]
        logits = logits_full[:, -1:, :].contiguous()
        # medusa_logits: [H,B,T,V] -> [H,B,1,V]
        medusa_logits = medusa_logits_full[:, :, -1:, :].contiguous()

        steps = 0
        accepted_total = 0
        proposed_total = 0
        rejected_steps = 0

        t0 = time.perf_counter()

        for _ in range(int(max_steps)):
            # hard stop by max_new_tokens (apples-to-apples with baseline)
            if max_new_tokens is not None:
                gen_so_far = int(input_ids.shape[1] - prompt_len)
                if gen_so_far >= int(max_new_tokens):
                    break

            # 1) propose candidates
            # Expect: candidates shape [X, L] (tokens to append)
            cand_out = _call(
                generate_candidates,
                logits=logits,
                medusa_logits=medusa_logits,
                tree_indices=tree_indices,
                retrieve_indices=retrieve_indices,
                temperature=temperature,
                top_p=top_p,
                sampling=sampling,
                fast=fast,
            )

            # Handle common return patterns
            if isinstance(cand_out, tuple) and len(cand_out) >= 2:
                candidates, tree_candidates = cand_out[0], cand_out[1]
            else:
                raise RuntimeError("generate_candidates() did not return (candidates, tree_candidates) as expected.")

            X = int(candidates.shape[0])
            cand_len = int(candidates.shape[1])
            proposed_total += cand_len

            # 2) score candidates with tree decoding
            # Your error shows tree_decoding requires input_ids and retrieve_indices.

            medusa_position_ids = None
            if medusa_pos_base is not None:
                base_len = int(input_ids.shape[1])  # current sequence length before appending
                medusa_position_ids = medusa_pos_base + base_len

            td_out = _call(
                tree_decoding,
                model=self,
                input_ids=input_ids,
                tree_candidates=tree_candidates,
                candidates=candidates,
                past_key_values=past_key_values,
                retrieve_indices=retrieve_indices,
                tree_indices=tree_indices,
                medusa_position_ids=medusa_position_ids,   # <<< ADD THIS
            )

            # Common patterns: (medusa_logits_tree, logits_tree, outputs) or (medusa_logits_tree, logits_tree, past_kv)
            if isinstance(td_out, tuple) and len(td_out) == 3:
                medusa_logits_tree, logits_tree, third = td_out
                outputs = third
            else:
                raise RuntimeError("tree_decoding() did not return 3 items as expected.")

            # Normalize shapes
            logits_tree = self._to_xtv(logits_tree, X)                   # [X, T, V]
            medusa_logits_tree = self._to_hxtv(medusa_logits_tree, X)    # [H, X, T, V]

            # Update cache object
            past_key_values = getattr(outputs, "past_key_values", outputs)

            # 3) accept / reject using posterior test
            post_out = _call(
                evaluate_posterior,
                logits=logits_tree,
                candidates=candidates,
                temperature=temperature,
                posterior_threshold=posterior_threshold,
                posterior_alpha=posterior_alpha,
                top_p=top_p,
                sampling=sampling,
            )

            # Common: (best_candidate, accept_length)
            if isinstance(post_out, tuple) and len(post_out) >= 2:
                best_candidate, accept_length = int(post_out[0]), int(post_out[1])
            else:
                raise RuntimeError("evaluate_posterior() did not return (best_candidate, accept_length).")

            steps += 1
            accepted_now = int(accept_length + 1)  # accept_length==0 means accept 1 token

            # Clamp accepted so we don't exceed max_new_tokens
            if max_new_tokens is not None:
                gen_so_far = int(input_ids.shape[1] - prompt_len)
                remaining = int(max_new_tokens) - gen_so_far
                if remaining <= 0:
                    break
                accepted_now = min(accepted_now, remaining)

            accepted_total += accepted_now
            if accept_length == 0:
                rejected_steps += 1

            # Append accepted tokens
            accepted = candidates[best_candidate, :accepted_now]  # [accepted_now]
            input_ids = torch.cat([input_ids, accepted.unsqueeze(0)], dim=-1)

            # Crop cache if supported (your LFM2 cache supports crop)
            if past_key_values is not None and hasattr(past_key_values, "crop"):
                past_key_values.crop(input_ids.shape[1])

            # Prepare next-step logits from the accepted last token position
            last_pos = accepted_now - 1
            logits = logits_tree[best_candidate:best_candidate+1, last_pos:last_pos+1, :].contiguous()  # [1,1,V]
            medusa_logits = medusa_logits_tree[:, best_candidate:best_candidate+1, last_pos:last_pos+1, :].contiguous()  # [H,1,1,V]

            # EOS stop (optional)
            if eos_token_id is not None:
                gen_part = input_ids[0, prompt_len:]
                if (gen_part == eos_token_id).any().item():
                    break

        elapsed = max(time.perf_counter() - t0, 1e-9)
        gen_tokens = int(input_ids.shape[1] - prompt_len)

        metrics = {
            "steps": int(steps),
            "accepted_total": int(accepted_total),
            "proposed_total": int(proposed_total),
            "rejected_steps": int(rejected_steps),
            "avg_accept": float(accepted_total / max(steps, 1)),
            "accept_frac": float(accepted_total / max(proposed_total, 1)),
            "reject_pct": float(100.0 * rejected_steps / max(steps, 1)),
            "tok_s": float(gen_tokens / elapsed),
        }

        return (input_ids, metrics) if return_metrics else input_ids
