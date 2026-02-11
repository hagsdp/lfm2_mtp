"""
Medusa head training script for LFM2 model.

This script fine-tunes Medusa heads (speculative decoding heads) on top of a frozen
LFM2 base model using a chat-based supervised learning approach.

Key stages:
  1. Load configuration and arguments
  2. Load and prepare datasets
  3. Load model and freeze base parameters
  4. Set up trainer with custom callbacks
  5. Train and evaluate
"""
from __future__ import annotations

import os
import json
import time
import copy
import random
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Mapping, Union

import torch
import torch.nn as nn
from torch.nn import functional as F
from torch.utils.data import Dataset

import transformers
from transformers import AutoConfig, AutoTokenizer, Trainer, TrainerCallback
from transformers.trainer_pt_utils import LabelSmoother
from safetensors.torch import save_file
from transformers.utils.logging import disable_progress_bar
from datasets import load_dataset
import mlflow

# Disable tqdm to keep logs clean on Slurm
disable_progress_bar()

# --- Local imports ---
import os, sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
MEDUSA_DIR = os.path.join(ROOT, "third_party", "Medusa")

if os.path.isdir(MEDUSA_DIR):
    sys.path.insert(0, MEDUSA_DIR)

from medusa.model.medusa_model_new import MedusaLfm2Model


# ============================================================================
# CONFIGURATION CONSTANTS
# ============================================================================
# Dataset configuration
DATASET_NAME = "HuggingFaceH4/ultrachat_200k"
DATASET_TRAIN_SIZE = 200000 # was 18000
DATASET_VAL_SIZE = 256
EVAL_PROMPT_SIZE = 32
EVAL_PROMPT_SEED = 42

# Medusa configuration
MEDUSA_CHOICES_LITE = [[0], [1], [2], [0, 0], [0, 1]]
MEDUSA_CHOICES_STANDARD = [[0], [0, 0], [1], [0, 1], [2], [0, 0, 0], [1, 0], [0, 2]]
MEDUSA_CHOICES_3HEADS = [[0], [0, 0], [1], [0, 1], [2], [0, 0, 0], [1, 0], [0, 2], [3], [0, 3], [4], [0, 4]]

# Eval callback settings
EVAL_EVERY_STEPS = 20
EVAL_OUTPUT_FILE = "medusa_eval_log.jsonl"

# Trainer settings
LOGGING_STEPS = 20
TRAINER_DISABLE_TQDM = True

IGNORE_TOKEN_ID = LabelSmoother.ignore_index


# ============================================================================
# UTILITY FUNCTIONS
# ============================================================================
def row_to_prompt(messages: List[Dict[str, str]], tokenizer) -> str:
    """Convert chat messages to prompt string with generation marker."""
    last_user = max(i for i, m in enumerate(messages) if m.get("role") == "user")
    ctx = messages[: last_user + 1]
    return tokenizer.apply_chat_template(ctx, tokenize=False, add_generation_prompt=True)


def build_eval_prompts(dataset, tokenizer, n: int = 256, seed: int = 42) -> List[str]:
    """Extract evaluation prompts from dataset."""
    rng = random.Random(seed)
    idxs = list(range(len(dataset)))
    rng.shuffle(idxs)

    prompts = []
    for i in idxs:
        msgs = dataset[i].get("messages", None)
        if not isinstance(msgs, list):
            continue
        if not any(m.get("role") == "user" for m in msgs):
            continue
        try:
            prompts.append(row_to_prompt(msgs, tokenizer))
        except Exception:
            continue
        if len(prompts) >= n:
            break

    if len(prompts) == 0:
        raise RuntimeError("Failed to build any eval prompts from the dataset.")
    return prompts


def load_chat_datasets(dataset_name: str, train_size: int, val_size: int):
    """Load and subsample chat datasets."""
    print(f">>> Loading dataset: {dataset_name}", flush=True)
    train_hf = load_dataset(dataset_name, split="train_sft")
    val_hf = load_dataset(dataset_name, split="test_sft")
    
    train_hf = train_hf.select(range(min(train_size, len(train_hf))))
    val_hf = val_hf.select(range(min(val_size, len(val_hf))))
    
    print(f">>> Train size: {len(train_hf)}, Val size: {len(val_hf)}", flush=True)
    return train_hf, val_hf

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

    enable_gen_eval: bool = field(
        default=False,
        metadata={"help": "Enable Medusa generation evaluation callback"},
    )

    medusa_num_heads: int = field(default=2)
    medusa_num_layers: int = field(default=2)

    # new: capacity knobs
    medusa_mlp_ratio: int = field(default=1)  # 1 = disabled, 2/4 adds width
    medusa_vocab_bias: bool = field(default=True)

    # new: eval knobs
    eval_every_steps: int = field(default=20)
    eval_prompt_size: int = field(default=32)
    posterior_threshold: float = field(default=0.09)
    posterior_alpha: float = field(default=0.3)

    medusa_choices_preset: str = field(default="lite")  # lite/standard
    medusa_loss_decay: float = field(
        default=0.8,
        metadata={"help": "Per-head loss weight decay lambda_k = medusa_loss_decay^k."},
    )
    # mlflow logging
    enable_mlflow: bool = field(
        default=False,
        metadata={"help": "Enable MLflow logging of params and metrics."},
    )
    mlflow_experiment: str = field(
        default="lfm2-medusa",
        metadata={"help": "MLflow experiment name."},
    )
    mlflow_run_name: Optional[str] = field(
        default=None,
        metadata={"help": "Optional MLflow run name."},
    )
    mlflow_tracking_uri: Optional[str] = field(
        default=None,
        metadata={"help": "Optional MLflow tracking URI. If unset, MLflow default is used."},
    )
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



# expects these to exist in your file, as in your current setup:
# IGNORE_TOKEN_ID = -100
# def normalize_conversation(x): ...


class ChatSupervisedDataset(Dataset):
    """
    Works with:
      - a Python list of samples (your current JSON-loaded list)
      - a HuggingFace `datasets.Dataset` split (e.g., ultrachat_200k train_sft/test_sft)

    Each sample can be:
      - {"messages": [{"role": "...", "content": "..."}, ...], ...}
      - ShareGPT-ish variants using keys: conversations/conversation, or msg keys: from/value/text
      - already-a-list-of-messages
    """

    def __init__(self, raw: Any, tokenizer, max_len: int):
        self.raw = raw
        self.tokenizer = tokenizer
        self.max_len = int(max_len)

        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

    def __len__(self) -> int:
        return len(self.raw)

    # ---------- helpers to accept HF datasets / schema variants ----------

    def _extract_messages(self, sample: Any) -> List[Dict[str, str]]:
        """
        Returns a normalized list of {"role": str, "content": str}.
        """
        msgs: Any = None

        # If user already has a normalize_conversation, prefer it (keeps behavior consistent)
        try:
            # normalize_conversation should handle dict/list; if it fails, we fallback below
            msgs = normalize_conversation(sample)
        except Exception:
            msgs = None

        if msgs is None:
            if isinstance(sample, Mapping):
                if isinstance(sample.get("messages"), list):
                    msgs = sample["messages"]
                elif isinstance(sample.get("conversations"), list):
                    msgs = sample["conversations"]
                elif isinstance(sample.get("conversation"), list):
                    msgs = sample["conversation"]
                elif "prompt" in sample and ("response" in sample or "answer" in sample):
                    # fallback for prompt/response style samples
                    resp = sample.get("response", sample.get("answer", ""))
                    msgs = [
                        {"role": "user", "content": str(sample["prompt"])},
                        {"role": "assistant", "content": str(resp)},
                    ]
                else:
                    raise KeyError(
                        "Sample dict does not contain messages/conversations/conversation "
                        "or prompt+response keys."
                    )
            elif isinstance(sample, list):
                msgs = sample
            else:
                raise TypeError(f"Unsupported sample type: {type(sample)}")

        # Normalize per-message schema
        norm: List[Dict[str, str]] = []
        for m in msgs:
            if not isinstance(m, Mapping):
                continue
            role = m.get("role", m.get("from", m.get("speaker", None)))
            content = m.get("content", m.get("value", m.get("text", "")))

            if role is None:
                # last-resort: assume alternating user/assistant (not ideal, but avoids crash)
                role = "user"

            role = str(role).strip()
            content = "" if content is None else str(content)

            # HF UltraChat uses role in {"system","user","assistant"}
            # Keep unknown roles but map common variants
            role_map = {
                "human": "user",
                "gpt": "assistant",
                "bot": "assistant",
            }
            role = role_map.get(role.lower(), role.lower())

            norm.append({"role": role, "content": content})

        return norm

    def _encode_chat(self, msgs: List[Dict[str, str]], padding: bool):
        # Important: keep truncation/max_length consistent with training setup
        return self.tokenizer.apply_chat_template(
            msgs,
            tokenize=True,
            return_tensors="pt",
            truncation=True,
            max_length=self.max_len,
            padding="max_length" if padding else False,
            return_dict=True,
        )

    def _build_assistant_mask(self, msgs: List[Dict[str, str]]) -> torch.Tensor:
        """
        Build a token mask over the (truncated) sequence where assistant content tokens are True.
        Uses the "empty assistant then full assistant" boundary trick you already used.
        """
        mask = torch.zeros(self.max_len, dtype=torch.bool)

        for i, m in enumerate(msgs):
            if m.get("role") != "assistant":
                continue

            prefix = msgs[: i + 1]
            empty_prefix = copy.deepcopy(prefix)
            empty_prefix[-1]["content"] = ""

            enc_empty = self._encode_chat(empty_prefix, padding=False)
            enc_full = self._encode_chat(prefix, padding=False)

            L0 = int(enc_empty["input_ids"].shape[1])
            L1 = int(enc_full["input_ids"].shape[1])

            # clamp to [0, max_len]
            L0 = max(0, min(L0, self.max_len))
            L1 = max(0, min(L1, self.max_len))

            if L1 > L0:
                mask[L0:L1] = True

        return mask

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        sample = self.raw[idx]
        msgs = self._extract_messages(sample)

        enc = self._encode_chat(msgs, padding=True)
        input_ids = enc["input_ids"][0]         # [T]
        attention_mask = enc["attention_mask"][0]  # [T]
        labels = input_ids.clone()

        assistant_mask = self._build_assistant_mask(msgs).to(input_ids.device)

        # Only compute loss on assistant tokens (and never on padding)
        labels[~assistant_mask] = IGNORE_TOKEN_ID
        labels[attention_mask == 0] = IGNORE_TOKEN_ID

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
        }


# ============================================================================
# IMPORT EXTERNAL CALLBACK (refactored into separate module)
# ============================================================================
from eval_callback import MedusaGenEvalCallback


# -------------------------
# Custom Trainer (Fixes Log Flooding & Shape Errors)
# -------------------------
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
        head_weight_total = 0.0

        # --- LOG FLOOD FIX ---
        # Only compute detailed logging stats if we are on a logging step.
        should_log = (self.state.global_step % self.args.logging_steps == 0)
        
        logs = {}
        total_top1_correct = 0
        total_top1_tokens = 0
        if should_log:
             with torch.no_grad():
                logs["step"] = int(self.state.global_step)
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

            # Standard Loss Calculation (weighted per head)
            # Avoid fp32 materialization to reduce peak memory.
            loss_i_sum = loss_fct_sum(logits_i.reshape(-1, V), labels_i.reshape(-1))
            head_weight = float(self.args.medusa_loss_decay) ** i
            total_loss_sum = total_loss_sum + (loss_i_sum * head_weight)
            head_weight_total += head_weight * max(tokens_i, 0)

            # Only add detail logs if needed
            if should_log:
                logs[f"medusa{i}_loss"] = float((loss_i_sum / max(tokens_i, 1)).detach().cpu())
                logs[f"medusa{i}_weight"] = float(head_weight)
                with torch.no_grad():
                    if tokens_i > 0:
                        flat_labels = labels_i[m]
                        flat_logits = logits_i[m]
                        pred1 = flat_logits.argmax(dim=-1)
                        correct = (pred1 == flat_labels).sum().item()
                        logs[f"medusa{i}_top1"] = correct / tokens_i
                        total_top1_correct += correct
                        total_top1_tokens += tokens_i

        denom = max(int(head_token_total), 1)
        if head_weight_total > 0:
            total_loss = total_loss_sum / head_weight_total
        else:
            total_loss = total_loss_sum / denom

        if should_log:
            logs["head_tokens_total"] = denom
            if total_top1_tokens > 0:
                logs["medusa_top1"] = total_top1_correct / total_top1_tokens
            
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


class MLflowLoggingCallback(TrainerCallback):
    def __init__(self, training_args: TrainingArguments, run_cfg: Dict[str, Any]):
        self.training_args = training_args
        self.run_cfg = run_cfg
        self._active = False

    def _start_run(self):
        if self._active:
            return
        if self.training_args.mlflow_tracking_uri:
            mlflow.set_tracking_uri(self.training_args.mlflow_tracking_uri)
        mlflow.set_experiment(self.training_args.mlflow_experiment)
        # Guard against an already-active run (e.g., reused process or previous crash).
        try:
            active = mlflow.active_run()
            if active is not None:
                mlflow.end_run()
        except Exception:
            pass
        mlflow.start_run(run_name=self.training_args.mlflow_run_name)
        self._active = True

        # Params (flattened)
        params = {}
        params.update({f"model.{k}": v for k, v in self.run_cfg["model_args"].items()})
        params.update({f"data.{k}": v for k, v in self.run_cfg["data_args"].items()})
        params.update({f"train.{k}": v for k, v in self.run_cfg["training_args"].items()})
        params.update({f"const.{k}": v for k, v in self.run_cfg["constants"].items()})

        # Avoid huge params
        for k, v in list(params.items()):
            if isinstance(v, (list, dict)) and len(str(v)) > 512:
                params[k] = str(v)[:512] + "..."
        mlflow.log_params(params)

        # Tags
        try:
            import subprocess
            git_sha = subprocess.check_output(
                ["git", "rev-parse", "--short", "HEAD"],
                cwd=ROOT,
            ).decode().strip()
            mlflow.set_tag("git_sha", git_sha)
        except Exception:
            pass

    def on_train_begin(self, args, state, control, **kwargs):
        if not self.training_args.enable_mlflow:
            return
        self._start_run()

    def on_log(self, args, state, control, logs=None, **kwargs):
        if not self.training_args.enable_mlflow:
            return
        if not self._active:
            self._start_run()
        if logs:
            mlflow.log_metrics(logs, step=int(state.global_step))

    def on_evaluate(self, args, state, control, metrics=None, **kwargs):
        if not self.training_args.enable_mlflow:
            return
        if not self._active:
            self._start_run()
        if metrics:
            mlflow.log_metrics(metrics, step=int(state.global_step))

    def on_train_end(self, args, state, control, **kwargs):
        if self._active:
            mlflow.end_run()
            self._active = False

# ============================================================================
# HELPER: Get Medusa choices (future: load from config)
# ============================================================================
def get_medusa_choices(preset: str = "lite") -> List[List[int]]:
    """Get Medusa tree choices by preset name."""
    presets = {
        "lite": MEDUSA_CHOICES_LITE,
        "standard": MEDUSA_CHOICES_STANDARD,
        "3heads": MEDUSA_CHOICES_3HEADS,
    }
    return presets.get(preset, MEDUSA_CHOICES_LITE)


# ============================================================================
# MAIN TRAINING FUNCTION
# ============================================================================
def main():
    """
    Main training entry point.
    
    Flow:
    1. Parse CLI arguments
    2. Load datasets
    3. Load model & tokenizer
    4. Setup training
    5. Train & evaluate
    """
    print(">>> Starting Medusa Head Training", flush=True)
    


    # Parse args
    parser = transformers.HfArgumentParser((ModelArguments, DataArguments, TrainingArguments))
    model_args, data_args, training_args = parser.parse_args_into_dataclasses()

    # Override fixed settings
    training_args.logging_steps = LOGGING_STEPS
    training_args.disable_tqdm = TRAINER_DISABLE_TQDM
    training_args.remove_unused_columns = False
    
    # Load model config
    print(">>> Loading Model Config", flush=True)
    cfg = AutoConfig.from_pretrained(model_args.model_name_or_path)
    cfg.medusa_num_heads = training_args.medusa_num_heads
    cfg.medusa_num_layers = training_args.medusa_num_layers
    cfg.medusa_mlp_ratio = training_args.medusa_mlp_ratio
    cfg.medusa_vocab_bias = training_args.medusa_vocab_bias
    cfg.use_cache = False

    os.makedirs(training_args.output_dir, exist_ok=True)

    run_cfg = {
        "model_args": vars(model_args),
        "data_args": vars(data_args),
        "training_args": training_args.to_dict(),
        "constants": {
            "DATASET_NAME": DATASET_NAME,
            "DATASET_TRAIN_SIZE": DATASET_TRAIN_SIZE,
            "DATASET_VAL_SIZE": DATASET_VAL_SIZE,
            "EVAL_OUTPUT_FILE": EVAL_OUTPUT_FILE,
        },
        "slurm": {
            "job_id": os.environ.get("SLURM_JOB_ID"),
            "job_name": os.environ.get("SLURM_JOB_NAME"),
            "node": os.environ.get("SLURMD_NODENAME"),
        },
    }

    with open(os.path.join(training_args.output_dir, "run_config.json"), "w") as f:
        json.dump(run_cfg, f, indent=2)

    # Load tokenizer
    print(">>> Loading Tokenizer", flush=True)
    tok = AutoTokenizer.from_pretrained(
        model_args.model_name_or_path,
        model_max_length=training_args.model_max_length,
        padding_side="right",
        use_fast=True,
    )
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    # Load model
    print(">>> Loading MedusaLfm2Model", flush=True)
    dtype = torch.bfloat16 if model_args.torch_dtype == "bfloat16" else torch.float16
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

    # Freeze base, keep medusa_head trainable
    trainable_count = 0
    for name, p in model.named_parameters():
        if name.startswith("medusa_head"):
            p.requires_grad = True
            trainable_count += 1
        else:
            p.requires_grad = False
    print(f">>> Trainable parameters: {trainable_count} (medusa_head only)", flush=True)

    # Enable gradient checkpointing to reduce memory usage
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()
        print(">>> Gradient checkpointing enabled", flush=True)

    # Load datasets
    print(">>> Loading Datasets", flush=True)
    train_hf, val_hf = load_chat_datasets(DATASET_NAME, DATASET_TRAIN_SIZE, DATASET_VAL_SIZE)
    train_ds = ChatSupervisedDataset(train_hf, tok, training_args.model_max_length)
    eval_ds = ChatSupervisedDataset(val_hf, tok, training_args.model_max_length)

    # Setup trainer
    trainer = MedusaTrainer(
        model=model,
        args=training_args,
        processing_class=tok,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
    )
    if training_args.enable_mlflow:
        trainer.add_callback(MLflowLoggingCallback(training_args, run_cfg))

    # Build eval prompts
    print(">>> Building Evaluation Prompts", flush=True)
    prompts = build_eval_prompts(
        val_hf,
        tok,
        n=EVAL_PROMPT_SIZE,
        seed=EVAL_PROMPT_SEED,
    )

    # Add eval callback
    choices = get_medusa_choices(training_args.medusa_choices_preset)

    if training_args.enable_gen_eval:
        print(">>> Adding MedusaGenEvalCallback", flush=True)
        trainer.add_callback(
            MedusaGenEvalCallback(
                tokenizer=tok,
                prompts=prompts,
                every_steps=training_args.eval_every_steps,
                max_new_tokens=128,
                medusa_choices=choices,
                posterior_threshold=training_args.posterior_threshold,
                posterior_alpha=training_args.posterior_alpha,
                output_file=EVAL_OUTPUT_FILE,
                verbose=True,
            )
        )
    else:
        print(">>> Callback disabled", flush=True)


    # Train
    print(">>> Starting Training Loop", flush=True)
    trainer.train()

    # Save
    print(">>> Saving Model & Config", flush=True)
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
    
    print(">>> Training complete!", flush=True)
    print(f"Saved medusa heads to: {training_args.output_dir}/medusa_head.safetensors")

if __name__ == "__main__":
    main()
