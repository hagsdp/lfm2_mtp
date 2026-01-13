import time
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.models.lfm2.modeling_lfm2 import Lfm2ForCausalLM
from .utils import *

# These imports assume you have the medusa package structure or local files
from .utils import *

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
        temperature=0.0,
        posterior_threshold=0.09,
        posterior_alpha=0.3,
        top_p=0.8,
        sampling="typical",
        fast=True,
        max_steps=128,
        eos_token_id=None,
        return_metrics=False,
    ):
        assert input_ids.shape[0] == 1, "This medusa_generate expects batch size 1"
        input_ids = input_ids.clone()

        if eos_token_id is None:
            eos_token_id = getattr(self.config, "eos_token_id", None)

        # buffers (cached)
        if hasattr(self, "medusa_choices") and self.medusa_choices == medusa_choices:
            medusa_buffers = self.medusa_buffers
        else:
            medusa_buffers = generate_medusa_buffers(medusa_choices, device=input_ids.device)
            self.medusa_buffers = medusa_buffers
            self.medusa_choices = medusa_choices

        past_key_values = None
        reset_medusa_mode(self)

        # Prefill (heads-first medusa_logits)
        medusa_logits, logits, past_key_values = self._medusa_prefill(input_ids, past_key_values)

        prompt_len = input_ids.shape[1]

        # ---- metrics ----
        import time
        steps = 0
        accepted_total = 0
        proposed_total = 0
        rejected_steps = 0
        t0 = time.perf_counter()

        for _ in range(max_steps):
            # Propose candidate continuations from current step logits
            candidates, tree_candidates = generate_candidates(
                medusa_logits,                 # [H, 1, t, V] typically
                logits,                        # [1, t, V] typically
                medusa_buffers["tree_indices"],
                medusa_buffers["retrieve_indices"],
                temperature,
                posterior_threshold,
                posterior_alpha,
                top_p,
                sampling,
                fast,
            )
            # candidates: [X, cand_len]
            X = int(candidates.shape[0])
            cand_len = int(candidates.shape[1])
            proposed_total += cand_len

            # Decode full candidate tree with the actual model + cache
            # IMPORTANT: do this BEFORE evaluate_posterior
            medusa_logits_tree, logits_tree, outputs = tree_decoding(
                self,
                tree_candidates,
                past_key_values,
                medusa_buffers["medusa_position_ids"],
                input_ids,
                medusa_buffers["retrieve_indices"],
            )

            # Ensure shapes match Medusa utils expectations
            # logits_tree should be [X, T, V]
            logits_tree = self._to_xtv(logits_tree, X)

            # medusa_logits_tree should be [H, X, T, V]
            medusa_logits_tree = self._to_hxtv(medusa_logits_tree, X)

            # Decide which candidate wins and how many tokens to accept
            best_candidate, accept_length = evaluate_posterior(
                logits_tree,
                candidates,
                temperature,
                posterior_threshold,
                posterior_alpha,
                top_p,
                sampling,
                fast,
            )

            steps += 1
            accepted_now = int(accept_length + 1)     # base token + accepted speculative tokens
            accepted_total += accepted_now
            if accept_length == 0:
                rejected_steps += 1

            # Append accepted tokens to sequence
            accepted = candidates[best_candidate, :accepted_now]
            input_ids = torch.cat([input_ids, accepted.unsqueeze(0)], dim=-1)

            # Update cache from decoded tree
            past_key_values = outputs.past_key_values
            if past_key_values is not None and hasattr(past_key_values, "crop"):
                past_key_values.crop(input_ids.shape[1])

            # Prepare next-step logits:
            # keep the winning candidate and the position corresponding to last accepted token
            logits = logits_tree[best_candidate:best_candidate+1, accept_length:accept_length+1, :]  # [1,1,V]
            medusa_logits = medusa_logits_tree[:, best_candidate:best_candidate+1, accept_length:accept_length+1, :]  # [H,1,1,V]

            # EOS stop
            if eos_token_id is not None:
                gen_part = input_ids[0, prompt_len:]
                if (gen_part == eos_token_id).any().item():
                    break

        elapsed = max(time.perf_counter() - t0, 1e-9)
        metrics = {
            "steps": steps,
            "accepted_total": accepted_total,        # total accepted tokens (includes base token each step)
            "proposed_total": proposed_total,        # total proposed tokens across steps
            "rejected_steps": rejected_steps,        # steps where accept_length == 0
            "avg_accept": accepted_total / max(steps, 1),
            "accept_frac": accepted_total / max(proposed_total, 1),
            "reject_pct": 100.0 * rejected_steps / max(steps, 1),
            "tok_s": (input_ids.shape[1] - prompt_len) / elapsed,
        }

        if return_metrics:
            return input_ids, metrics
        return input_ids
