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
        lossless_greedy: bool | None = None,   # if True at temp=0 -> exact baseline behavior
        debug: bool = False,
    ):
        import inspect
        import time
        import torch

        # -------------------------
        # helpers
        # -------------------------
        def _call(fn, **kwargs):
            """Call fn with only args it accepts."""
            sig = inspect.signature(fn)
            params = sig.parameters
            filtered = {k: v for k, v in kwargs.items() if k in params}
            return fn(**filtered)

        def _unpack_buffers(buf_out):
            """
            generate_medusa_buffers(...) might return:
            - (tree_indices, retrieve_indices)
            - (tree_indices, retrieve_indices, medusa_position_ids)
            - (tree_indices, retrieve_indices, medusa_position_ids, ...)
            """
            if isinstance(buf_out, dict):
                tree_indices = buf_out["tree_indices"]
                retrieve_indices = buf_out["retrieve_indices"]
                medusa_pos_base = buf_out.get("medusa_position_ids", None)
                return tree_indices, retrieve_indices, medusa_pos_base

            if isinstance(buf_out, (tuple, list)):
                if len(buf_out) < 2:
                    raise ValueError("generate_medusa_buffers returned too few values.")
                tree_indices = buf_out[0]
                retrieve_indices = buf_out[1]
                medusa_pos_base = buf_out[2] if len(buf_out) >= 3 else None
                return tree_indices, retrieve_indices, medusa_pos_base

            raise TypeError(f"Unexpected generate_medusa_buffers output type: {type(buf_out)}")

        def _advance_with_base_model(
            prefix_len: int,
            new_tokens_1d: torch.Tensor,
            past_key_values,
        ):
            """
            Update cache + next logits by doing a REAL sequential forward pass on the committed tokens.
            This avoids all the LFM2 cache branch-selection issues completely.
            """
            new_len = int(new_tokens_1d.numel())
            if new_len == 0:
                return past_key_values, None, None

            # absolute positions exactly like baseline generation
            position_ids = torch.arange(prefix_len, prefix_len + new_len, device=device).unsqueeze(0)

            # attention mask must cover full context length
            attn_mask = torch.ones((1, prefix_len + new_len), dtype=torch.long, device=device)

            medusa_logits_step, outputs_step, logits_step = self(
                input_ids=new_tokens_1d.view(1, -1),
                attention_mask=attn_mask,
                past_key_values=past_key_values,
                position_ids=position_ids,
                use_cache=True,
                output_hidden_states=True,
                medusa_forward=True,
                return_dict=True,
            )

            pkv_next = outputs_step.past_key_values
            logits_next = logits_step[:, -1:, :].contiguous()                    # [1,1,V]
            medusa_logits_next = medusa_logits_step[:, :, -1:, :].contiguous()   # [H,1,1,V]
            return pkv_next, logits_next, medusa_logits_next

        # -------------------------
        # start
        # -------------------------
        assert input_ids.dim() == 2 and input_ids.size(0) == 1, "Assumes batch size=1."

        input_ids = input_ids.clone()
        device = input_ids.device

        if eos_token_id is None:
            eos_token_id = getattr(self.config, "eos_token_id", None)

        prompt_len = int(input_ids.shape[1])

        # if temperature==0 and lossless_greedy not specified -> default to lossless greedy
        if lossless_greedy is None:
            lossless_greedy = (float(temperature) == 0.0)

        # ✅ If you want GUARANTEED baseline-equal output in greedy mode:
        # this bypasses Medusa speculation completely.
        if lossless_greedy and float(temperature) == 0.0:
            attn_mask = torch.ones_like(input_ids, dtype=torch.long, device=device)
            out = self.generate(
                input_ids=input_ids,
                attention_mask=attn_mask,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                top_p=1.0,
            )
            return out

        # buffers (robust unpack)
        buf_out = generate_medusa_buffers(medusa_choices, device=device)
        tree_indices, retrieve_indices, medusa_pos_base = _unpack_buffers(buf_out)

        if hasattr(tree_indices, "to"):
            tree_indices = tree_indices.to(device)
        if hasattr(retrieve_indices, "to"):
            retrieve_indices = retrieve_indices.to(device)
        if medusa_pos_base is not None and hasattr(medusa_pos_base, "to"):
            medusa_pos_base = medusa_pos_base.to(device)

        # prefill prefix cache + logits
        medusa_logits_full, logits_full, past_key_values = self._medusa_prefill(input_ids, past_key_values=None)
        logits = logits_full[:, -1:, :].contiguous()                    # [1,1,V]
        medusa_logits = medusa_logits_full[:, :, -1:, :].contiguous()   # [H,1,1,V]

        steps = 0
        accepted_total = 0
        proposed_total = 0
        rejected_steps = 0

        accept_steps = []
        accepted_token_ids = []
        best_candidates = []
        t_tree = 0.0
        t_adv  = 0.0

        if return_metrics:
            metrics = {
                "accept_steps": [],
                "accepted_token_ids": [],
                "best_candidates": [],
            }

        t0 = time.perf_counter()

        for _ in range(int(max_steps)):
            if max_new_tokens is not None:
                gen_so_far = int(input_ids.shape[1] - prompt_len)
                if gen_so_far >= int(max_new_tokens):
                    break
            metrics = None
            if return_metrics:
                metrics = {
                    "accept_steps": [],
                    "accepted_token_ids": [],
                    "best_candidates": [],
                    "tree_ms": [],          # optional if you time tree decoding
                }
            
            prefix_len = int(input_ids.shape[1])

            # 1) propose candidates (medusa draft)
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

            if not (isinstance(cand_out, (tuple, list)) and len(cand_out) >= 2):
                raise RuntimeError("generate_candidates() must return (candidates, tree_candidates).")

            candidates, tree_candidates = cand_out[0], cand_out[1]

            X = int(candidates.shape[0])
            L = int(candidates.shape[1])
            proposed_total += L

            # ✅ CRITICAL: candidate[*,0] MUST be base greedy token
            # because evaluate_posterior() NEVER verifies candidates[:,0]
            base_next_token = torch.argmax(logits[0, 0, :], dim=-1)
            candidates[:, 0] = base_next_token

            if isinstance(tree_candidates, torch.Tensor):
                # only anchor if same shape
                if tree_candidates.shape == candidates.shape:
                    tree_candidates[:, 0] = base_next_token

            # 2) tree verification with base model (score candidate continuations)
            # IMPORTANT: pass medusa_pos_base RELATIVE, let tree_decoding offset it

            # ---- tree decoding timing ----
            t0 = time.perf_counter()
            td_out = _call(
                tree_decoding,
                model=self,
                tree_candidates=tree_candidates,
                past_key_values=past_key_values,
                medusa_position_ids=medusa_pos_base,
                input_ids=input_ids,
                retrieve_indices=retrieve_indices,
                tree_indices=tree_indices,
            )
            t_tree += time.perf_counter() - t0

            if not (isinstance(td_out, (tuple, list)) and len(td_out) == 3):
                raise RuntimeError("tree_decoding() must return (medusa_logits_tree, logits_tree, outputs_or_cache).")

            medusa_logits_tree, logits_tree, third = td_out

            logits_tree = self._to_xtv(logits_tree, X)                 # [X,T,V]
            medusa_logits_tree = self._to_hxtv(medusa_logits_tree, X)   # [H,X,T,V]

            # ---- posterior accept/reject ----
            post_out = _call(
                evaluate_posterior,
                logits=logits_tree,
                candidates=candidates,
                temperature=temperature,
                posterior_threshold=posterior_threshold,
                posterior_alpha=posterior_alpha,
                top_p=top_p,
                sampling=sampling,
                fast=fast,
            )

            if not (isinstance(post_out, (tuple, list)) and len(post_out) >= 2):
                raise RuntimeError("evaluate_posterior() must return (best_candidate, accept_length).")

            best_candidate = int(post_out[0])
            accept_length  = int(post_out[1])         # AFTER token0
            accepted_now   = int(accept_length + 1)   # includes token0

            steps += 1
            if accept_length == 0:
                rejected_steps += 1

            # ---- clamp for max_new_tokens ----
            if max_new_tokens is not None:
                gen_so_far = int(input_ids.shape[1] - prompt_len)
                remaining = int(max_new_tokens) - gen_so_far
                if remaining <= 0:
                    break
                accepted_now = min(accepted_now, remaining)

            accepted = candidates[best_candidate, :accepted_now].contiguous()

            # ---- EOS trimming (optional) ----
            if eos_token_id is not None:
                eos_hits = (accepted == int(eos_token_id)).nonzero(as_tuple=False)
                if eos_hits.numel() > 0:
                    cut = int(eos_hits[0].item()) + 1
                    accepted = accepted[:cut]
                    accepted_now = int(accepted.numel())

            # ---- record metrics ONCE ----
            if return_metrics:
                metrics["accept_steps"].append(int(accepted_now))
                metrics["accepted_token_ids"].append(accepted.tolist())
                metrics["best_candidates"].append(int(best_candidate))

            # ---- commit tokens ----
            input_ids = torch.cat([input_ids, accepted.view(1, -1)], dim=-1)
            accepted_total += accepted_now

            # ---- advance base model timing ----
            t0 = time.perf_counter()
            past_key_values, logits, medusa_logits = _advance_with_base_model(
                prefix_len=prefix_len,
                new_tokens_1d=accepted,
                past_key_values=past_key_values,
            )
            t_adv += time.perf_counter() - t0

            # EOS stop
            if eos_token_id is not None and accepted_now > 0 and int(accepted[-1].item()) == int(eos_token_id):
                break


        summary = {
            "steps": int(steps),
            "accepted_total": int(accepted_total),
            "proposed_total": int(proposed_total),
            "rejected_steps": int(rejected_steps),
            "avg_accept": float(accepted_total / max(steps, 1)),
            "accept_frac": float(accepted_total / max(proposed_total, 1)),
            "reject_pct": float(100.0 * rejected_steps / max(steps, 1)),
            "t_tree": float(t_tree),
            "t_adv": float(t_adv),
        }

        if return_metrics:
            metrics.update(summary)
            return input_ids, metrics
        else:
            return input_ids

