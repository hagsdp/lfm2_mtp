#!/usr/bin/env python3
"""
Analyze Medusa head runs across multiple jobs.

- Reads run_config.json per run for config + data size.
- Reads trainer_state.json (latest checkpoint) for loss + per-head top1.
- Reads medusa_eval_log.jsonl (or logs fallback) for speedup/accept metrics.
- Computes per-window averages (default 50 steps) for top1.
- Counts head params and compares to base model capacity.
- Optional: runs timing passes using medusa_lfm2_selfcontained.

Outputs JSON + plots into a new folder under out/.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import statistics
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

ROOT = Path(__file__).resolve().parent.parent

DEFAULT_RUNS = [3369, 3380, 3389, 3390]


# ----------------------------
# Utilities
# ----------------------------

def _read_json(path: Path) -> Dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _write_json(path: Path, payload: Dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, sort_keys=True)


def _parse_runs(raw: str) -> List[int]:
    runs: List[int] = []
    for part in raw.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            start_s, end_s = part.split("-", 1)
            start = int(start_s)
            end = int(end_s)
            runs.extend(list(range(start, end + 1)))
        else:
            runs.append(int(part))
    return runs


def _find_latest_checkpoint(run_dir: Path) -> Optional[Path]:
    best_step = None
    best_path = None
    for child in run_dir.iterdir():
        if not child.is_dir():
            continue
        if not child.name.startswith("checkpoint-"):
            continue
        try:
            step = int(child.name.split("-", 1)[1])
        except ValueError:
            continue
        if best_step is None or step > best_step:
            best_step = step
            best_path = child
    return best_path


def _detect_head_indices(log_history: Iterable[Dict]) -> List[int]:
    indices = set()
    for entry in log_history:
        for key in entry.keys():
            m = re.match(r"medusa(\d+)_top1$", key)
            if m:
                indices.add(int(m.group(1)))
    return sorted(indices)


def _extract_head_entries(log_history: Iterable[Dict], head_indices: List[int]) -> List[Dict]:
    head_keys = [f"medusa{i}_top1" for i in head_indices]
    loss_keys = [f"medusa{i}_loss" for i in head_indices]
    entries = []
    for entry in log_history:
        if not isinstance(entry, dict):
            continue
        if "step" not in entry:
            continue
        if not any(k in entry for k in head_keys):
            continue
        row = {
            "step": int(entry.get("step", 0)),
            "epoch": entry.get("epoch"),
            "base_top1": entry.get("base_top1"),
        }
        for k in head_keys + loss_keys:
            if k in entry:
                row[k] = entry[k]
        entries.append(row)
    return entries


def _extract_loss_entries(log_history: Iterable[Dict]) -> List[Dict]:
    entries = []
    for entry in log_history:
        if not isinstance(entry, dict):
            continue
        if "step" not in entry:
            continue
        if "loss" not in entry:
            continue
        row = {
            "step": int(entry.get("step", 0)),
            "epoch": entry.get("epoch"),
            "loss": entry.get("loss"),
            "learning_rate": entry.get("learning_rate"),
            "grad_norm": entry.get("grad_norm"),
        }
        entries.append(row)
    return entries


def _bucket_average(entries: Iterable[Dict], keys: List[str], window: int) -> List[Dict]:
    buckets: Dict[int, Dict[str, List[float]]] = {}
    counts: Dict[int, int] = {}
    for entry in entries:
        step = int(entry.get("step", 0))
        bucket = (step // window) * window
        if bucket not in buckets:
            buckets[bucket] = {k: [] for k in keys}
            counts[bucket] = 0
        counts[bucket] += 1
        for k in keys:
            if k in entry and entry[k] is not None:
                try:
                    buckets[bucket][k].append(float(entry[k]))
                except Exception:
                    pass
    out = []
    for bucket in sorted(buckets.keys()):
        row = {
            "step_start": bucket,
            "step_end": bucket + window,
            "step_mid": bucket + window / 2.0,
            "count": counts[bucket],
        }
        for k in keys:
            values = buckets[bucket].get(k, [])
            row[k] = float(sum(values) / len(values)) if values else None
        out.append(row)
    return out


def _parse_medusa_eval_jsonl(path: Path) -> List[Dict]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return rows


def _parse_medusa_eval_from_log(log_path: Path) -> List[Dict]:
    rows = []
    # Example lines:
    # [MedusaEval] @ global_step=20
    # [MedusaEval] speedup=0.943 | base=34.39 tok/s | medusa=32.43 tok/s | avg_accept=1.114 | accept_frac=0.279 | reject_pct=88.62
    step = None
    step_re = re.compile(r"global_step=(\d+)")
    metric_re = re.compile(
        r"speedup=([0-9.]+)\s*\|\s*base=([0-9.]+)\s*tok/s\s*\|\s*medusa=([0-9.]+)\s*tok/s\s*\|\s*avg_accept=([0-9.]+)\s*\|\s*accept_frac=([0-9.]+)\s*\|\s*reject_pct=([0-9.]+)"
    )
    if not log_path.exists():
        return rows
    with log_path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if "[MedusaEval] @ global_step=" in line:
                m = step_re.search(line)
                if m:
                    step = int(m.group(1))
            elif "[MedusaEval] speedup=" in line:
                m = metric_re.search(line)
                if m:
                    rows.append(
                        {
                            "step": step,
                            "speedup": float(m.group(1)),
                            "base_tps": float(m.group(2)),
                            "medusa_tps": float(m.group(3)),
                            "avg_accept": float(m.group(4)),
                            "accept_frac": float(m.group(5)),
                            "reject_pct": float(m.group(6)),
                        }
                    )
    return rows


# ----------------------------
# Safetensors parsing (no deps)
# ----------------------------

def _read_safetensors_header(path: Path) -> Dict:
    with path.open("rb") as f:
        header_len_bytes = f.read(8)
        if len(header_len_bytes) != 8:
            raise ValueError(f"Invalid safetensors header length in {path}")
        header_len = int.from_bytes(header_len_bytes, "little")
        header = f.read(header_len)
        meta = json.loads(header.decode("utf-8"))
    return meta


def _count_safetensors_params(path: Path) -> int:
    meta = _read_safetensors_header(path)
    total = 0
    for key, info in meta.items():
        if key == "__metadata__":
            continue
        shape = info.get("shape", [])
        if not shape:
            continue
        prod = 1
        for dim in shape:
            prod *= int(dim)
        total += prod
    return total


def _count_params_path(path: Path) -> Tuple[int, int]:
    """
    Returns (param_count, file_count).
    Handles a single safetensors file or directory containing them.
    """
    if path.is_file() and path.suffix == ".safetensors":
        return _count_safetensors_params(path), 1
    if path.is_dir():
        total = 0
        files = 0
        for file in path.glob("*.safetensors"):
            # Skip index files
            if file.name.endswith(".index.json"):
                continue
            total += _count_safetensors_params(file)
            files += 1
        return total, files
    raise FileNotFoundError(str(path))


# ----------------------------
# Timing (optional)
# ----------------------------

def _run_timings(
    run_id: int,
    run_dir: Path,
    checkpoint_dir: Path,
    medusa_head_path: Path,
    base_model_path: Path,
    device: str,
    prompt: str,
    repeats: int,
    warmup: int,
    max_new_tokens: int,
) -> Dict:
    """Run timing passes. Requires torch + transformers + medusa_lfm2_selfcontained."""
    import torch
    from transformers import AutoTokenizer

    # Import local self-contained medusa model
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "medusa_lfm2_selfcontained", str(ROOT / "scripts" / "medusa_lfm2_selfcontained.py")
    )
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)

    MedusaLfm2Model = getattr(mod, "MedusaLfm2Model")
    get_medusa_choices = getattr(mod, "get_medusa_choices")

    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    torch_dtype = torch.bfloat16 if device.startswith("cuda") else None

    model = None
    try:
        model = MedusaLfm2Model.from_pretrained(
            str(checkpoint_dir),
            dtype=torch_dtype,
            low_cpu_mem_usage=True,
        )
        if medusa_head_path.exists():
            model.load_medusa_heads(str(medusa_head_path), strict=False)

        tokenizer = AutoTokenizer.from_pretrained(str(base_model_path))

        model.eval()
        model.to(device)

        inputs = tokenizer(prompt, return_tensors="pt")
        input_ids = inputs["input_ids"].to(device)

        # Warmup
        with torch.no_grad():
            for _ in range(warmup):
                _ = model(
                    input_ids=input_ids,
                    use_cache=False,
                    medusa_forward=True,
                    return_dict=True,
                )

        def _time_forward(medusa_forward: bool) -> List[float]:
            times: List[float] = []
            with torch.no_grad():
                for _ in range(repeats):
                    t0 = time.perf_counter()
                    _ = model(
                        input_ids=input_ids,
                        use_cache=False,
                        medusa_forward=medusa_forward,
                        return_dict=True,
                    )
                    if device.startswith("cuda") and torch.cuda.is_available():
                        torch.cuda.synchronize()
                    t1 = time.perf_counter()
                    times.append(float(t1 - t0))
            return times

        base_forward = _time_forward(medusa_forward=False)
        medusa_forward = _time_forward(medusa_forward=True)

        # Medusa generate timing (for verify time)
        choices = get_medusa_choices(
            getattr(model, "_medusa_choices_preset", "small"),
            getattr(model, "_medusa_choices_custom_path", None),
        )

        def _time_medusa_generate() -> List[Dict]:
            rows = []
            with torch.no_grad():
                for _ in range(repeats):
                    t0 = time.perf_counter()
                    out_ids, stats = model.medusa_generate(
                        input_ids,
                        medusa_choices=choices,
                        temperature=0.0,
                        max_new_tokens=max_new_tokens,
                        debug=False,
                        cache_strategy="replay",
                        return_stats=True,
                        verify_mode="slow",
                        replay_mode="token",
                        single_pass_cache=False,
                    )
                    if device.startswith("cuda") and torch.cuda.is_available():
                        torch.cuda.synchronize()
                    t1 = time.perf_counter()
                    dt = float(t1 - t0)
                    gen_tokens = int(out_ids.shape[1] - input_ids.shape[1])
                    row = {
                        "total_s": dt,
                        "gen_tokens": gen_tokens,
                        "tokens_per_s": (gen_tokens / dt) if dt > 0 else None,
                    }
                    if isinstance(stats, dict):
                        for k in ["t_prefill_s", "t_draft_s", "t_verify_s", "t_replay_s", "steps"]:
                            if k in stats:
                                row[k] = stats[k]
                    rows.append(row)
            return rows

        medusa_generate_rows = _time_medusa_generate()

        def _summarize_times(values: List[float]) -> Dict:
            if not values:
                return {}
            return {
                "n": len(values),
                "mean_s": float(statistics.mean(values)),
                "stdev_s": float(statistics.pstdev(values)) if len(values) > 1 else 0.0,
                "min_s": float(min(values)),
                "max_s": float(max(values)),
            }

        # summarize medusa_generate
        total_s = [r["total_s"] for r in medusa_generate_rows]
        tokens_s = [r["tokens_per_s"] for r in medusa_generate_rows if r.get("tokens_per_s") is not None]

        def _avg_field(field: str) -> Optional[float]:
            vals = [r.get(field) for r in medusa_generate_rows if r.get(field) is not None]
            return float(statistics.mean(vals)) if vals else None

        timings = {
            "run_id": run_id,
            "device": device,
            "prompt": prompt,
            "repeats": repeats,
            "warmup": warmup,
            "forward_base": _summarize_times(base_forward),
            "forward_medusa": _summarize_times(medusa_forward),
            "medusa_generate": {
                "total": _summarize_times(total_s),
                "tokens_per_s_mean": float(statistics.mean(tokens_s)) if tokens_s else None,
                "t_prefill_s_mean": _avg_field("t_prefill_s"),
                "t_draft_s_mean": _avg_field("t_draft_s"),
                "t_verify_s_mean": _avg_field("t_verify_s"),
                "t_replay_s_mean": _avg_field("t_replay_s"),
            },
        }

        # Ratio comparisons
        if timings["forward_base"] and timings["forward_medusa"]:
            base_mean = timings["forward_base"].get("mean_s")
            med_mean = timings["forward_medusa"].get("mean_s")
            if base_mean and med_mean:
                timings["forward_medusa_over_base"] = med_mean / base_mean if base_mean > 0 else None

        return timings
    finally:
        # Cleanup GPU memory for next run
        try:
            del model
        except Exception:
            pass
        try:
            import gc
            gc.collect()
        except Exception:
            pass
        if device.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.empty_cache()
            try:
                torch.cuda.ipc_collect()
            except Exception:
                pass


# ----------------------------
# Plotting (optional)
# ----------------------------

def _safe_import_matplotlib():
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        return plt
    except Exception:
        return None


def _plot_top1_per_run(out_path: Path, run_id: int, windowed: List[Dict], head_indices: List[int]) -> None:
    plt = _safe_import_matplotlib()
    if plt is None:
        return
    if not windowed:
        return
    xs = [row["step_mid"] for row in windowed]
    plt.figure(figsize=(8, 5))
    # base top1
    base = [row.get("base_top1") for row in windowed]
    plt.plot(xs, base, label="base_top1", linewidth=2)
    for h in head_indices:
        key = f"medusa{h}_top1"
        ys = [row.get(key) for row in windowed]
        plt.plot(xs, ys, label=key)
    plt.title(f"Run {run_id} - Top1 (windowed)")
    plt.xlabel("step")
    plt.ylabel("top1")
    plt.legend()
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150)
    plt.close()


def _plot_loss_per_run(out_path: Path, loss_entries: List[Dict], run_id: int) -> None:
    plt = _safe_import_matplotlib()
    if plt is None:
        return
    if not loss_entries:
        return
    xs = [row["step"] for row in loss_entries]
    ys = [row.get("loss") for row in loss_entries]
    plt.figure(figsize=(8, 5))
    plt.plot(xs, ys, label="loss", linewidth=1)
    plt.title(f"Run {run_id} - Training Loss")
    plt.xlabel("step")
    plt.ylabel("loss")
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150)
    plt.close()


def _plot_medusa_eval(out_path: Path, medusa_eval: List[Dict], run_id: int, metric: str, ylabel: str) -> None:
    plt = _safe_import_matplotlib()
    if plt is None:
        return
    if not medusa_eval:
        return
    xs = [row.get("step") for row in medusa_eval]
    ys = [row.get(metric) for row in medusa_eval]
    plt.figure(figsize=(8, 5))
    plt.plot(xs, ys, label=metric, linewidth=2)
    plt.title(f"Run {run_id} - {metric}")
    plt.xlabel("step")
    plt.ylabel(ylabel)
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150)
    plt.close()


def _plot_head_overlay(out_path: Path, runs_windowed: Dict[int, List[Dict]], head_indices: List[int]) -> None:
    plt = _safe_import_matplotlib()
    if plt is None:
        return
    if not runs_windowed:
        return
    plt.figure(figsize=(8, 5))
    for run_id, windowed in runs_windowed.items():
        if not windowed:
            continue
        xs = [row["step_mid"] for row in windowed]
        key = f"medusa{head_indices[0]}_top1" if head_indices else None
        if key and key in windowed[0]:
            ys = [row.get(key) for row in windowed]
            plt.plot(xs, ys, label=f"run {run_id}")
    plt.title(f"Head{head_indices[0] if head_indices else 0} Top1 (windowed) overlay")
    plt.xlabel("step")
    plt.ylabel("top1")
    plt.legend()
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150)
    plt.close()


# ----------------------------
# Main
# ----------------------------

def main() -> None:
    p = argparse.ArgumentParser(description="Analyze Medusa head runs.")
    p.add_argument("--runs", type=str, default=",".join(str(r) for r in DEFAULT_RUNS))
    p.add_argument("--checkpoints_dir", type=str, default="checkpoints/lfm2_medusa_heads")
    p.add_argument("--logs_dir", type=str, default="logs")
    p.add_argument("--out_dir", type=str, default="out/bench_runs/medusa_runs_3369_3380_3389_3390")
    p.add_argument("--window", type=int, default=50)
    p.add_argument("--do_timing", action="store_true", help="Run forward/verify timing (requires torch + GPU).")
    p.add_argument("--device", type=str, default="cuda" if os.environ.get("CUDA_VISIBLE_DEVICES", "") != "" else "cpu")
    p.add_argument("--timing_prompt", type=str, default="Summarize the key risks in deploying Medusa decoding.")
    p.add_argument("--timing_repeats", type=int, default=3)
    p.add_argument("--timing_warmup", type=int, default=1)
    p.add_argument("--timing_max_new_tokens", type=int, default=32)
    args = p.parse_args()

    runs = _parse_runs(args.runs)
    checkpoints_dir = (ROOT / args.checkpoints_dir).resolve()
    logs_dir = (ROOT / args.logs_dir).resolve()
    out_dir = (ROOT / args.out_dir).resolve()

    out_dir.mkdir(parents=True, exist_ok=True)

    # Base model path from first run config (assumes consistent)
    base_model_path: Optional[Path] = None
    base_params = None

    run_summaries = []
    combined = {}
    head_overlay_data: Dict[int, List[Dict]] = {}

    for run_id in runs:
        run_dir = checkpoints_dir / str(run_id)
        if not run_dir.exists():
            print(f"[warn] Run dir not found: {run_dir}")
            continue

        run_config_path = run_dir / "run_config.json"
        if not run_config_path.exists():
            print(f"[warn] Missing run_config.json for {run_id}")
            continue
        run_cfg = _read_json(run_config_path)

        # Resolve base model path once
        if base_model_path is None:
            model_path = run_cfg.get("model_args", {}).get("model_name_or_path")
            if model_path:
                base_model_path = (ROOT / model_path).resolve()

        latest_ckpt = _find_latest_checkpoint(run_dir)
        if latest_ckpt is None:
            print(f"[warn] No checkpoints found for run {run_id}")
            continue
        trainer_state_path = latest_ckpt / "trainer_state.json"
        if not trainer_state_path.exists():
            print(f"[warn] Missing trainer_state.json in {latest_ckpt}")
            continue

        trainer_state = _read_json(trainer_state_path)
        log_history = trainer_state.get("log_history", [])

        head_indices = _detect_head_indices(log_history)
        head_entries = _extract_head_entries(log_history, head_indices)
        loss_entries = _extract_loss_entries(log_history)

        head_keys = [f"medusa{i}_top1" for i in head_indices]
        windowed = _bucket_average(head_entries, ["base_top1"] + head_keys, args.window)

        # Best windowed top1 per head/base
        best_windowed = {}
        for key in ["base_top1"] + head_keys:
            vals = [row.get(key) for row in windowed if row.get(key) is not None]
            if vals:
                best_windowed[f"best_{key}"] = max(vals)

        medusa_eval_path = run_dir / "medusa_eval_log.jsonl"
        if medusa_eval_path.exists():
            medusa_eval = _parse_medusa_eval_jsonl(medusa_eval_path)
            medusa_eval_source = "medusa_eval_log.jsonl"
        else:
            log_path = logs_dir / f"lfm2_medusa_{run_id}.out"
            medusa_eval = _parse_medusa_eval_from_log(log_path)
            medusa_eval_source = "logs"

        # Param counts
        head_param_count = None
        head_file_count = None
        medusa_head_path = run_dir / "medusa_head.safetensors"
        if medusa_head_path.exists():
            try:
                head_param_count, head_file_count = _count_params_path(medusa_head_path)
            except Exception as e:
                print(f"[warn] Failed to count medusa head params for {run_id}: {e}")

        if base_model_path is not None and base_params is None:
            if base_model_path.exists():
                try:
                    base_params, _ = _count_params_path(base_model_path)
                except Exception as e:
                    print(f"[warn] Failed to count base params: {e}")

        head_ratio = None
        if base_params and head_param_count:
            head_ratio = head_param_count / base_params if base_params > 0 else None

        summary = {
            "run_id": run_id,
            "run_dir": str(run_dir),
            "latest_checkpoint": str(latest_ckpt),
            "model_name_or_path": run_cfg.get("model_args", {}).get("model_name_or_path"),
            "data_path": run_cfg.get("data_args", {}).get("data_path"),
            "dataset_train_size": run_cfg.get("constants", {}).get("DATASET_TRAIN_SIZE"),
            "dataset_val_size": run_cfg.get("constants", {}).get("DATASET_VAL_SIZE"),
            "num_train_epochs": run_cfg.get("training_args", {}).get("num_train_epochs"),
            "learning_rate": run_cfg.get("training_args", {}).get("learning_rate"),
            "per_device_train_batch_size": run_cfg.get("training_args", {}).get("per_device_train_batch_size"),
            "gradient_accumulation_steps": run_cfg.get("training_args", {}).get("gradient_accumulation_steps"),
            "medusa_num_heads": run_cfg.get("training_args", {}).get("medusa_num_heads"),
            "medusa_num_layers": run_cfg.get("training_args", {}).get("medusa_num_layers"),
            "medusa_mlp_ratio": run_cfg.get("training_args", {}).get("medusa_mlp_ratio"),
            "medusa_choices_preset": run_cfg.get("training_args", {}).get("medusa_choices_preset"),
            "global_step": trainer_state.get("global_step"),
            "max_steps": trainer_state.get("max_steps"),
            "num_input_tokens_seen": trainer_state.get("num_input_tokens_seen"),
            "head_param_count": head_param_count,
            "base_param_count": base_params,
            "head_param_ratio": head_ratio,
            "medusa_eval_source": medusa_eval_source,
        }

        # Some quick rollups for last window
        if windowed:
            summary["last_window"] = windowed[-1]
        if best_windowed:
            summary.update(best_windowed)

        if loss_entries:
            summary["last_loss"] = loss_entries[-1]

        if medusa_eval:
            summary["medusa_eval_last"] = medusa_eval[-1]

        run_payload = {
            "summary": summary,
            "head_indices": head_indices,
            "head_windowed": windowed,
            "head_entries": head_entries,
            "loss_entries": loss_entries,
            "medusa_eval": medusa_eval,
        }

        combined[run_id] = run_payload
        run_summaries.append(summary)
        head_overlay_data[run_id] = windowed

        # Per-run JSON
        _write_json(out_dir / f"run_{run_id}.json", run_payload)

        # Per-run plots
        _plot_top1_per_run(out_dir / "plots" / f"top1_windowed_run_{run_id}.png", run_id, windowed, head_indices)
        _plot_loss_per_run(out_dir / "plots" / f"loss_run_{run_id}.png", loss_entries, run_id)
        _plot_medusa_eval(out_dir / "plots" / f"medusa_speedup_run_{run_id}.png", medusa_eval, run_id, "speedup", "speedup")
        _plot_medusa_eval(out_dir / "plots" / f"medusa_accept_frac_run_{run_id}.png", medusa_eval, run_id, "accept_frac", "accept_frac")

    # Combined outputs
    _write_json(out_dir / "summary.json", {"runs": run_summaries, "window": args.window})
    _write_json(out_dir / "combined.json", combined)

    # Summary CSV for easy scanning
    summary_csv_path = out_dir / "summary.csv"
    if run_summaries:
        fieldnames = sorted({k for row in run_summaries for k in row.keys()})
        with summary_csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for row in run_summaries:
                writer.writerow(row)

    # Overlay plot for head0 across runs
    if run_summaries:
        # detect head indices from first run that has them
        head_indices = None
        for run_id, payload in combined.items():
            head_indices = payload.get("head_indices")
            if head_indices:
                break
        if head_indices:
            _plot_head_overlay(out_dir / "plots" / "top1_overlay_head0.png", head_overlay_data, head_indices)

    # Timing (optional)
    if args.do_timing:
        if base_model_path is None:
            print("[warn] base_model_path not found; skipping timing.")
        else:
            timing_results = []
            for run_id in runs:
                run_dir = checkpoints_dir / str(run_id)
                if not run_dir.exists():
                    continue
                latest_ckpt = _find_latest_checkpoint(run_dir)
                if latest_ckpt is None:
                    continue
                medusa_head_path = run_dir / "medusa_head.safetensors"
                try:
                    timings = _run_timings(
                        run_id=run_id,
                        run_dir=run_dir,
                        checkpoint_dir=latest_ckpt,
                        medusa_head_path=medusa_head_path,
                        base_model_path=base_model_path,
                        device=args.device,
                        prompt=args.timing_prompt,
                        repeats=args.timing_repeats,
                        warmup=args.timing_warmup,
                        max_new_tokens=args.timing_max_new_tokens,
                    )
                    timing_results.append(timings)
                except Exception as e:
                    print(f"[warn] timing failed for run {run_id}: {e}")
            _write_json(out_dir / "timings.json", {"timings": timing_results})

    print(f"Done. Outputs in: {out_dir}")


if __name__ == "__main__":
    main()
