"""
Evaluation callback for Medusa generation during training.

Periodically evaluates Medusa generation performance (speedup, acceptance rates)
and logs metrics to JSON and MLflow.
"""
import json
import os
import time
from typing import Dict, List, Optional
import torch
from transformers import TrainerCallback
from transformers.trainer_pt_utils import LabelSmoother


class MedusaGenEvalCallback(TrainerCallback):
    """
    Evaluate Medusa generation metrics at regular intervals during training.
    
    Compares baseline (greedy) generation vs Medusa generation for throughput,
    token acceptance rates, and rejection percentages.
    """

    def __init__(
        self,
        tokenizer,
        prompts: List[str],
        every_steps: int = 20,
        max_new_tokens: int = 128,
        medusa_choices: List[List[int]] = None,
        posterior_threshold: float = 0.02,
        posterior_alpha: float = 0.05,
        top_p: float = 0.8,
        sampling: str = "greedy",
        output_file: str = "medusa_eval_log.jsonl",
        verbose: bool = True,
    ):
        """
        Args:
            tokenizer: Chat-aware tokenizer
            prompts: List of evaluation prompts
            every_steps: Run eval every N training steps
            max_new_tokens: Max tokens per generation
            medusa_choices: Tree choices for Medusa decoding
            posterior_threshold: Acceptance threshold
            posterior_alpha: Entropy scaling factor
            top_p: Top-p sampling threshold
            sampling: 'greedy' or 'typical'
            output_file: Path for JSON eval log
            verbose: Print eval results
        """
        self.tokenizer = tokenizer
        self.prompts = prompts
        self.every_steps = every_steps
        self.max_new_tokens = max_new_tokens
        self.medusa_choices = medusa_choices or [[0], [1], [2], [0, 0], [0, 1]]
        self.posterior_threshold = posterior_threshold
        self.posterior_alpha = posterior_alpha
        self.top_p = top_p
        self.sampling = sampling
        self.output_file = output_file
        self.verbose = verbose

    def _is_rank0(self, state) -> bool:
        """Check if this is rank 0 (for distributed training)."""
        return bool(getattr(state, "is_world_process_zero", True))

    def _unwrap(self, model):
        """Unwrap DDP/DataParallel wrappers."""
        return model.module if hasattr(model, "module") else model

    @torch.inference_mode()
    def _run_eval(self, args, state, model):
        """Run a single evaluation pass."""
        m = self._unwrap(model)
        device = next(m.parameters()).device

        # Save/restore training mode
        was_training = m.training
        m.eval()

        if self.verbose:
            print(f"\n[MedusaEval] @ global_step={state.global_step}", flush=True)

        base_tokens = 0.0
        base_time = 0.0
        medusa_tokens = 0.0
        medusa_time = 0.0

        accepted_total = 0
        proposed_total = 0
        rejected_steps = 0
        steps_total = 0

        try:
            for prompt in self.prompts:
                try:
                    inputs = self.tokenizer(prompt, return_tensors="pt")
                    inputs = {k: v.to(device) for k, v in inputs.items()}
                    prompt_len = int(inputs["input_ids"].shape[1])

                    # Baseline generation
                    t0 = time.perf_counter()
                    out_base = m.generate(
                        **inputs,
                        do_sample=False,
                        max_new_tokens=self.max_new_tokens,
                        min_new_tokens=self.max_new_tokens,
                    )
                    dt_base = max(time.perf_counter() - t0, 1e-9)
                    tokens_base = int(out_base.shape[1] - prompt_len)
                    base_tokens += tokens_base
                    base_time += dt_base

                    # Medusa generation
                    t1 = time.perf_counter()
                    out_medusa, metrics = m.medusa_generate(
                        inputs["input_ids"],
                        medusa_choices=self.medusa_choices,
                        max_new_tokens=self.max_new_tokens,
                        temperature=0.0,
                        sampling="greedy",
                        return_metrics=True,
                    )
                    dt_medusa = max(time.perf_counter() - t1, 1e-9)
                    tokens_medusa = int(out_medusa.shape[1] - prompt_len)
                    medusa_tokens += tokens_medusa
                    medusa_time += dt_medusa

                    # Accumulate metrics
                    if isinstance(metrics, dict):
                        accepted_total += int(metrics.get("accepted_total", 0))
                        proposed_total += int(metrics.get("proposed_total", 0))
                        rejected_steps += int(metrics.get("rejected_steps", 0))
                        steps_total += int(metrics.get("steps", 0))

                except Exception as e:
                    if self.verbose:
                        print(f"[MedusaEval] prompt failed: {e}", flush=True)
                    continue

            # Compute aggregate metrics
            base_tps = base_tokens / max(base_time, 1e-9)
            medusa_tps = medusa_tokens / max(medusa_time, 1e-9)
            speedup = medusa_tps / max(base_tps, 1e-9)

            if steps_total > 0 and proposed_total > 0:
                avg_accept = accepted_total / max(steps_total, 1)
                accept_frac = accepted_total / max(proposed_total, 1)
                reject_pct = 100.0 * rejected_steps / max(steps_total, 1)
            else:
                avg_accept = accept_frac = reject_pct = 0.0

            eval_metrics = {
                "step": int(state.global_step),
                "speedup": float(speedup),
                "base_tps": float(base_tps),
                "medusa_tps": float(medusa_tps),
                "avg_accept": float(avg_accept),
                "accept_frac": float(accept_frac),
                "reject_pct": float(reject_pct),
                "accepted_total": int(accepted_total) if steps_total > 0 else None,
                "proposed_total": int(proposed_total) if steps_total > 0 else None,
                "steps_total": int(steps_total),
                "timestamp": float(time.time()),
            }

            # Log to file
            os.makedirs(args.output_dir, exist_ok=True)
            log_path = os.path.join(args.output_dir, self.output_file)
            with open(log_path, "a", buffering=1) as f:
                f.write(json.dumps(eval_metrics) + "\n")
                f.flush()
                os.fsync(f.fileno())

            if self.verbose:
                print(
                    f"[MedusaEval] speedup={speedup:.3f} | "
                    f"base={base_tps:.2f} tok/s | medusa={medusa_tps:.2f} tok/s | "
                    f"avg_accept={avg_accept:.3f} | accept_frac={accept_frac:.3f} | "
                    f"reject_pct={reject_pct:.2f}",
                    flush=True,
                )

            # Log to MLflow if active
            try:
                import mlflow
                if mlflow.active_run() is not None:
                    mlflow.log_metrics(
                        {k: v for k, v in eval_metrics.items() if isinstance(v, (int, float))},
                        step=int(state.global_step),
                    )
            except Exception:
                pass

        finally:
            if was_training:
                m.train()

    def on_step_end(self, args, state, control, **kwargs):
        """Called at end of training step."""
        if not self._is_rank0(state):
            return control
        if self.every_steps is None or state.global_step == 0:
            return control

        if state.global_step % self.every_steps == 0:
            model = kwargs.get("model", None)
            if model is not None:
                self._run_eval(args, state, model)
        return control

    def on_train_end(self, args, state, control, **kwargs):
        """Called at end of training."""
        if not self._is_rank0(state):
            return control
        model = kwargs.get("model", None)
        if model is not None and self.verbose:
            print("[MedusaEval] Final eval at train end", flush=True)
            self._run_eval(args, state, model)
        return control
