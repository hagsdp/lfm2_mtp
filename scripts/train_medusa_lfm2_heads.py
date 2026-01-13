import os
import json
import math
import time
import copy
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn
from torch.nn import functional as F
from torch.utils.data import Dataset

import transformers
from transformers import AutoConfig, AutoTokenizer, Trainer, TrainerCallback
from transformers.trainer_pt_utils import LabelSmoother
from safetensors.torch import save_file
from transformers.utils.logging import disable_progress_bar

# Disable tqdm to keep logs clean on Slurm
disable_progress_bar()

# --- IMPORTS FROM YOUR PACKAGE ---
# Ensure this matches your file structure
try:
    from medusa.model.medusa_model_new import MedusaLfm2Model
except ImportError:
    # Fallback if running from a different directory depth
    import sys
    sys.path.append(os.path.abspath("."))
    from medusa.model.medusa_model_new import MedusaLfm2Model

IGNORE_TOKEN_ID = LabelSmoother.ignore_index

def load_json(path: str) -> List[Any]:
    with open(path, "r") as f:
        return json.load(f)

# -------------------------
# Args
# -------------------------
@dataclass
class ModelArguments:
    model_name_or_path: str = field(default="./models/LFM2-2.6B")
    torch_dtype: str = field(default="bfloat16")

@dataclass
class DataArguments:
    data_path: str = field(default="sharegpt_clean.json")
    eval_data_path: Optional[str] = field(default=None)

@dataclass
class TrainingArguments(transformers.TrainingArguments):
    model_max_length: int = field(default=2048)
    medusa_num_heads: int = field(default=2)
    medusa_num_layers: int = field(default=1)
    # Note: We will force logging_steps in main() to avoid config ambiguity

# -------------------------
# Utilities: Data
# -------------------------
def normalize_conversation(example: Any) -> List[Dict[str, str]]:
    if isinstance(example, list) and all(isinstance(x, dict) for x in example):
        if "role" in example[0] and "content" in example[0]:
            return example
    if isinstance(example, dict):
        if "messages" in example:
            return example["messages"]
        if "conversations" in example:
            msgs = []
            for turn in example["conversations"]:
                frm = turn.get("from", "")
                val = turn.get("value", "")
                if frm in ("human", "user"):
                    role = "user"
                elif frm in ("gpt", "assistant"):
                    role = "assistant"
                else:
                    role = frm or "user"
                msgs.append({"role": role, "content": val})
            return msgs
    raise ValueError("Unrecognized conversation format in dataset item.")

class ChatSupervisedDataset(Dataset):
    def __init__(self, raw: List[Any], tokenizer, max_len: int):
        self.raw = raw
        self.tokenizer = tokenizer
        self.max_len = max_len
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

    def __len__(self):
        return len(self.raw)

    def _encode_chat(self, msgs, padding: bool):
        return self.tokenizer.apply_chat_template(
            msgs,
            tokenize=True,
            return_tensors="pt",
            truncation=True,
            max_length=self.max_len,
            padding="max_length" if padding else False,
            return_dict=True,
        )

    def _build_assistant_mask(self, msgs) -> torch.Tensor:
        mask = torch.zeros(self.max_len, dtype=torch.bool)
        for i, m in enumerate(msgs):
            if m.get("role") != "assistant":
                continue
            prefix = msgs[: i + 1]
            empty_prefix = copy.deepcopy(prefix)
            empty_prefix[-1]["content"] = ""
            
            enc_empty = self._encode_chat(empty_prefix, padding=False)
            enc_full  = self._encode_chat(prefix, padding=False)
            
            L0 = int(enc_empty["input_ids"].shape[1])
            L1 = int(enc_full["input_ids"].shape[1])
            
            L0 = max(0, min(L0, self.max_len))
            L1 = max(0, min(L1, self.max_len))
            if L1 > L0:
                mask[L0:L1] = True
        return mask

    def __getitem__(self, idx) -> Dict[str, torch.Tensor]:
        msgs = normalize_conversation(self.raw[idx])
        enc = self._encode_chat(msgs, padding=True)
        input_ids = enc["input_ids"][0]
        attention_mask = enc["attention_mask"][0]
        labels = input_ids.clone()
        
        assistant_mask = self._build_assistant_mask(msgs).to(input_ids.device)
        labels[~assistant_mask] = IGNORE_TOKEN_ID
        labels[attention_mask == 0] = IGNORE_TOKEN_ID

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
        }

# -------------------------
# Custom Callback (EVALUATION LOGGING)
# -------------------------
import os, json, time
import torch
from transformers import TrainerCallback

import os
import json
import time
import torch
from transformers import TrainerCallback


class MedusaGenEvalCallback(TrainerCallback):
    def __init__(
        self,
        tokenizer,
        prompts,
        every_steps: int | None = 20,     # run every N optimizer steps
        every_logs: int | None = None,    # OR run every N log events
        max_new_tokens: int = 128,
        medusa_choices=None,
        posterior_threshold: float = 0.09,
        posterior_alpha: float = 0.3,
        top_p: float = 0.8,
        sampling: str = "typical",
        output_file: str = "medusa_eval_log.jsonl",
        verbose: bool = True,
    ):
        self.tokenizer = tokenizer
        self.prompts = prompts
        self.every_steps = every_steps
        self.every_logs = every_logs
        self.max_new_tokens = max_new_tokens
        self.medusa_choices = medusa_choices
        self.posterior_threshold = posterior_threshold
        self.posterior_alpha = posterior_alpha
        self.top_p = top_p
        self.sampling = sampling
        self.output_file = output_file
        self.verbose = verbose

        self._log_count = 0

    def _is_rank0(self, state) -> bool:
        # works for HF Trainer state
        return bool(getattr(state, "is_world_process_zero", True))

    def _unwrap(self, model):
        # DDP / DataParallel / FSDP commonly expose .module
        return model.module if hasattr(model, "module") else model

    def _sync(self, device):
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    def _force_kv_cache(self, model, enabled: bool = True):
        """
        Force cache behavior consistently for both baseline generate() and medusa_generate().
        Returns a restoration closure.
        """
        m = self._unwrap(model)

        old_cfg_uc = getattr(m.config, "use_cache", None)
        old_gen_uc = None
        if hasattr(m, "generation_config") and m.generation_config is not None:
            old_gen_uc = getattr(m.generation_config, "use_cache", None)

        # set
        if old_cfg_uc is not None:
            m.config.use_cache = enabled
        if hasattr(m, "generation_config") and m.generation_config is not None and old_gen_uc is not None:
            m.generation_config.use_cache = enabled

        def restore():
            if old_cfg_uc is not None:
                m.config.use_cache = old_cfg_uc
            if hasattr(m, "generation_config") and m.generation_config is not None and old_gen_uc is not None:
                m.generation_config.use_cache = old_gen_uc

        return restore

    @torch.inference_mode()
    def _run_eval(self, args, state, model):
        if self.medusa_choices is None:
            return

        model = self._unwrap(model)
        device = next(model.parameters()).device

        # Save & force cache ON for fair throughput comparison
        restore_cache = self._force_kv_cache(model, enabled=True)

        # Save & restore train/eval mode
        was_training = model.training
        model.eval()

        if self.verbose:
            print(f"\n[MedusaCallback] Eval @ global_step={state.global_step}", flush=True)

        # Aggregate tokens/time for robust tps (token-weighted)
        base_tokens_total = 0
        base_time_total = 0.0

        medusa_tokens_total = 0
        medusa_time_total = 0.0

        # --- NEW: token/step-weighted aggregation for acceptance metrics ---
        accepted_total_sum = 0          # sum over prompts
        proposed_total_sum = 0          # sum over prompts
        rejected_steps_sum = 0          # sum over prompts
        steps_sum = 0                   # sum over prompts

        # Fallback lists if medusa_generate doesn't return totals yet
        avg_accept_list = []
        accept_frac_list = []
        reject_pct_list = []

        try:
            for p in self.prompts:
                try:
                    inputs = self.tokenizer(p, return_tensors="pt")
                    inputs = {k: v.to(device) for k, v in inputs.items()}
                    prompt_len = int(inputs["input_ids"].shape[1])

                    # 1) Baseline generate (cache forced ON via config)
                    self._sync(device)
                    t0 = time.perf_counter()
                    out = model.generate(
                        **inputs,
                        do_sample=False,
                        max_new_tokens=self.max_new_tokens,
                    )
                    self._sync(device)
                    dt = max(time.perf_counter() - t0, 1e-9)
                    gen_tokens = int(out.shape[1] - prompt_len)

                    base_tokens_total += gen_tokens
                    base_time_total += dt

                    # 2) Medusa generate (cache forced ON via config + medusa uses cache internally)
                    self._sync(device)
                    t1 = time.perf_counter()
                    out2, m = model.medusa_generate(
                        inputs["input_ids"],
                        medusa_choices=self.medusa_choices,
                        max_steps=self.max_new_tokens,
                        posterior_threshold=self.posterior_threshold,
                        posterior_alpha=self.posterior_alpha,
                        top_p=self.top_p,
                        sampling=self.sampling,
                        return_metrics=True,
                    )
                    self._sync(device)
                    dt2 = max(time.perf_counter() - t1, 1e-9)
                    gen_tokens2 = int(out2.shape[1] - prompt_len)

                    medusa_tokens_total += gen_tokens2
                    medusa_time_total += dt2

                    # --- NEW: weighted acceptance aggregation if totals exist ---
                    if isinstance(m, dict) and (
                        "accepted_total" in m and "proposed_total" in m and "rejected_steps" in m and "steps" in m
                    ):
                        accepted_total_sum += int(m.get("accepted_total", 0))
                        proposed_total_sum += int(m.get("proposed_total", 0))
                        rejected_steps_sum += int(m.get("rejected_steps", 0))
                        steps_sum += int(m.get("steps", 0))
                    else:
                        # Fallback to old per-prompt averaging
                        avg_accept_list.append(float(m.get("avg_accept", 0.0)))
                        accept_frac_list.append(float(m.get("accept_frac", 0.0)))
                        reject_pct_list.append(float(m.get("reject_pct", 0.0)))

                except Exception as e:
                    # Don't kill training because eval failed on one prompt
                    print(f"[MedusaCallback] prompt eval failed: {repr(e)}", flush=True)
                    continue

            # --- TPS / speedup (already token-weighted) ---
            base_tps = (base_tokens_total / max(base_time_total, 1e-9)) if base_time_total > 0 else 0.0
            medusa_tps = (medusa_tokens_total / max(medusa_time_total, 1e-9)) if medusa_time_total > 0 else 0.0
            speedup = (medusa_tps / max(base_tps, 1e-9)) if base_tps > 0 else 0.0

            # --- Acceptance metrics ---
            # Prefer token/step-weighted (aggregated totals). If not available, fall back.
            if steps_sum > 0 and proposed_total_sum > 0:
                avg_accept = accepted_total_sum / max(steps_sum, 1)
                accept_frac = accepted_total_sum / max(proposed_total_sum, 1)
                reject_pct = 100.0 * rejected_steps_sum / max(steps_sum, 1)
            else:
                avg_accept = sum(avg_accept_list) / max(len(avg_accept_list), 1)
                accept_frac = sum(accept_frac_list) / max(len(accept_frac_list), 1)
                reject_pct = sum(reject_pct_list) / max(len(reject_pct_list), 1)

            eval_metrics = {
                "step": int(state.global_step),
                "speedup": float(speedup),
                "base_tps": float(base_tps),
                "medusa_tps": float(medusa_tps),
                "avg_accept": float(avg_accept),
                "accept_frac": float(accept_frac),
                "reject_pct": float(reject_pct),

                # Optional: log totals when available (helps debugging + later analysis)
                "accepted_total": int(accepted_total_sum) if steps_sum > 0 else None,
                "proposed_total": int(proposed_total_sum) if steps_sum > 0 else None,
                "rejected_steps": int(rejected_steps_sum) if steps_sum > 0 else None,
                "steps_total": int(steps_sum) if steps_sum > 0 else None,

                "timestamp": float(time.time()),
            }

            os.makedirs(args.output_dir, exist_ok=True)
            log_path = os.path.join(args.output_dir, self.output_file)
            with open(log_path, "a", buffering=1) as f:
                f.write(json.dumps(eval_metrics) + "\n")
                f.flush()
                os.fsync(f.fileno())

            if self.verbose:
                extra = ""
                if steps_sum > 0:
                    extra = f"\n  totals: accepted={accepted_total_sum} proposed={proposed_total_sum} steps={steps_sum} rejected_steps={rejected_steps_sum}"
                print(
                    f"[MedusaCallback] wrote: {log_path}\n"
                    f"  speedup={speedup:.3f} | base={base_tps:.2f} tok/s | medusa={medusa_tps:.2f} tok/s\n"
                    f"  avg_accept={avg_accept:.3f} | accept_frac={accept_frac:.3f} | reject_pct={reject_pct:.2f}"
                    f"{extra}",
                    flush=True,
                )

        finally:
            # Restore cache config + training mode no matter what
            restore_cache()
            if was_training:
                model.train()


    def on_step_end(self, args, state, control, **kwargs):
        if not self._is_rank0(state):
            return control
        if self.every_steps is None:
            return control

        if state.global_step > 0 and (state.global_step % self.every_steps) == 0:
            model = kwargs.get("model", None)
            if model is not None:
                self._run_eval(args, state, model)
        return control

    def on_log(self, args, state, control, logs=None, **kwargs):
        if not self._is_rank0(state):
            return control
        if self.every_logs is None:
            return control

        self._log_count += 1
        if (self._log_count % self.every_logs) == 0:
            model = kwargs.get("model", None)
            if model is not None:
                self._run_eval(args, state, model)
        return control

    def on_train_end(self, args, state, control, **kwargs):
        if not self._is_rank0(state):
            return control
        model = kwargs.get("model", None)
        if model is not None:
            if self.verbose:
                print("[MedusaCallback] FINAL eval at train end", flush=True)
            self._run_eval(args, state, model)
        return control


        
# -------------------------
# Custom Trainer (Fixes Log Flooding & Shape Errors)
# -------------------------
class MedusaTrainer(Trainer):
    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        input_ids = inputs["input_ids"]
        attention_mask = inputs.get("attention_mask", None)
        labels = inputs.get("labels", None)

        if labels is None:
            raise KeyError("Batch has no 'labels'.")

        medusa_logits, outputs, base_logits = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            use_cache=False,
            output_hidden_states=True,
            medusa_forward=True,
        )

        # normalize model output for loss code: [H,B,T,V] -> [B,H,T,V]
        if medusa_logits.dim() == 4 and medusa_logits.shape[0] == self.args.medusa_num_heads:
            medusa_logits = medusa_logits.permute(1, 0, 2, 3).contiguous()

        # --- SHAPE FIX: Ensure 4D shape [Batch, Heads, Time, Vocab] ---
        if medusa_logits.dim() != 4:
             # Just in case model didn't permute, we catch it here.
             # If model already returns [B, H, T, V], this passes.
             B_in = input_ids.size(0)
             if medusa_logits.shape[1] == B_in:
                 medusa_logits = medusa_logits.permute(1, 0, 2, 3).contiguous()
             elif medusa_logits.shape[0] != B_in:
                 raise ValueError(f"Medusa logits shape mismatch: {medusa_logits.shape}, Expected B={B_in}")
        
        B, H, T, V = medusa_logits.shape

        loss_fct_sum = torch.nn.CrossEntropyLoss(ignore_index=IGNORE_TOKEN_ID, reduction="sum")
        total_loss_sum = medusa_logits.new_zeros(())
        head_token_total = 0

        # --- LOG FLOOD FIX ---
        # Only compute detailed logging stats if we are on a logging step.
        should_log = (self.state.global_step % self.args.logging_steps == 0)
        
        logs = {}
        if should_log:
             with torch.no_grad():
                assistant_tokens = int(labels.ne(IGNORE_TOKEN_ID).sum().item())
                total_tokens = int(attention_mask.sum().item()) if attention_mask is not None else int(labels.numel())
                logs["assistant_tokens"] = assistant_tokens
                logs["assistant_frac"] = assistant_tokens / max(total_tokens, 1)

        for i in range(H):
            shift = 2 + i
            if T <= shift:
                continue

            logits_i = medusa_logits[:, i, : T - shift, :]   # [B, L, V]
            labels_i = labels[:, shift:T]                    # [B, L]

            if logits_i.shape[1] != labels_i.shape[1]:
                L = min(logits_i.shape[1], labels_i.shape[1])
                logits_i = logits_i[:, :L, :]
                labels_i = labels_i[:, :L]

            # We calculate this mask for normalization
            with torch.no_grad():
                m = labels_i.ne(IGNORE_TOKEN_ID)
                # Count tokens if we need accurate denominator OR logging
                tokens_i = int(m.sum().item())
            
            head_token_total += tokens_i

            # Standard Loss Calculation
            loss_i_sum = loss_fct_sum(logits_i.float().reshape(-1, V), labels_i.reshape(-1))
            total_loss_sum = total_loss_sum + loss_i_sum

            # Only add detail logs if needed
            if should_log:
                logs[f"medusa{i}_loss"] = float((loss_i_sum / max(tokens_i, 1)).detach().cpu())
                with torch.no_grad():
                    if tokens_i > 0:
                        flat_labels = labels_i[m]
                        flat_logits = logits_i[m]
                        pred1 = flat_logits.argmax(dim=-1)
                        logs[f"medusa{i}_top1"] = (pred1 == flat_labels).float().mean().item()

        denom = max(int(head_token_total), 1)
        total_loss = total_loss_sum / denom

        if should_log:
            logs["head_tokens_total"] = denom
            
            # Base model sanity check (optional)
            with torch.no_grad():
                if hasattr(base_logits, "shape") and base_logits.dim() == 3 and T > 1:
                    base_pred = base_logits[:, :-1, :].argmax(dim=-1)
                    base_tgt = labels[:, 1:]
                    m = base_tgt.ne(IGNORE_TOKEN_ID)
                    if m.any():
                        logs["base_top1"] = (base_pred[m] == base_tgt[m]).float().mean().item()

            self.log(logs)

        return (total_loss, medusa_logits) if return_outputs else total_loss

def get_mc_sim_7b_63():
    return [[0], [0, 0], [1], [0, 1], [2], [0, 0, 0], [1, 0], [0, 2], [3], [0, 3], [4], [0, 4], [2, 0], [0, 5], [0, 0, 1], [5], [0, 6], [6], [0, 7], [0, 1, 0], [1, 1], [7], [0, 8], [0, 0, 2], [3, 0], [0, 9], [8], [9], [1, 0, 0], [0, 2, 0], [1, 2], [0, 0, 3], [4, 0], [2, 1], [0, 0, 4], [0, 0, 5], [0, 0, 0, 0], [0, 1, 1], [0, 0, 6], [0, 3, 0], [5, 0], [1, 3], [0, 0, 7], [0, 0, 8], [0, 0, 9], [6, 0], [0, 4, 0], [1, 4], [7, 0], [0, 1, 2], [2, 0, 0], [3, 1], [2, 2], [8, 0], [0, 5, 0], [1, 5], [1, 0, 1], [0, 2, 1], [9, 0], [0, 6, 0], [0, 0, 0, 1], [1, 6], [0, 7, 0]]

# -------------------------
# Main
# -------------------------
def main():
    print(">>> Starting Training Script", flush=True)
    parser = transformers.HfArgumentParser((ModelArguments, DataArguments, TrainingArguments))
    model_args, data_args, training_args = parser.parse_args_into_dataclasses()

    # --- FORCED LOGGING SETTING ---
    # This guarantees the trainer doesn't log every step regardless of config files
    training_args.logging_steps = 50 
    training_args.disable_tqdm = True
    training_args.remove_unused_columns = False
    
    cfg = AutoConfig.from_pretrained(model_args.model_name_or_path)
    cfg.medusa_num_heads = training_args.medusa_num_heads
    cfg.medusa_num_layers = training_args.medusa_num_layers
    cfg.use_cache = False

    tok = AutoTokenizer.from_pretrained(
        model_args.model_name_or_path,
        model_max_length=training_args.model_max_length,
        padding_side="right",
        use_fast=True,
    )
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    dtype = torch.bfloat16 if model_args.torch_dtype == "bfloat16" else torch.float16

    print(">>> Loading Model", flush=True)
    try:
        model = MedusaLfm2Model.from_pretrained(
            model_args.model_name_or_path,
            config=cfg,
            dtype=dtype,
        )
    except TypeError:
        model = MedusaLfm2Model.from_pretrained(
            model_args.model_name_or_path,
            config=cfg,
            torch_dtype=dtype,
        )

    for name, p in model.named_parameters():
        p.requires_grad = name.startswith("medusa_head")

    print(">>> Loading Data", flush=True)
    train_raw = load_json(data_args.data_path)
    train_ds = ChatSupervisedDataset(train_raw, tok, training_args.model_max_length)

    eval_ds = None
    if data_args.eval_data_path:
        eval_raw = load_json(data_args.eval_data_path)
        eval_ds = ChatSupervisedDataset(eval_raw, tok, training_args.model_max_length)

    trainer = MedusaTrainer(
        model=model,
        args=training_args,
        processing_class=tok,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
    )

    prompts = [
        "Explain speculative decoding in one paragraph.",
        "Write 5 bullet points about transformers.",
        "Tell me a story about a wolf and sheep.",
        "Give me an idea for a cocktail recipe that is mild and sweet.",
    ]

    trainer.add_callback(
        MedusaGenEvalCallback(
            tokenizer=tok,
            prompts=prompts,
            every_steps=5,               # you’re using 5 now
            max_new_tokens=128,
            medusa_choices=get_mc_sim_7b_63(),
            output_file="medusa_eval_log.jsonl",
        )
    )

    print(">>> Starting Train Loop", flush=True)
    trainer.train()

    print(">>> Saving Model", flush=True)
    os.makedirs(training_args.output_dir, exist_ok=True)
    medusa_meta = {
        "base_model_name_or_path": model_args.model_name_or_path,
        "medusa_num_heads": training_args.medusa_num_heads,
        "medusa_num_layers": training_args.medusa_num_layers,
        "version": "lfm2-medusa-v1",
    }
    with open(os.path.join(training_args.output_dir, "medusa_config.json"), "w") as f:
        json.dump(medusa_meta, f, indent=2)

    tok.save_pretrained(training_args.output_dir)
    medusa_sd = model.medusa_head.state_dict()
    save_file(medusa_sd, os.path.join(training_args.output_dir, "medusa_head.safetensors"))
    print(f"Saved medusa heads to: {training_args.output_dir}/medusa_head.safetensors")

if __name__ == "__main__":
    main()