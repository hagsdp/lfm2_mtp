#!/usr/bin/env python3
"""
Report base model size vs base+Medusa size for the latest run.

Default behavior:
1) Find latest `logs/lfm2_medusa_*.out`
2) Infer run id (job id), e.g. 3388
3) Read `checkpoints/lfm2_medusa_heads/<run_id>/run_config.json`
4) Compare:
   - base model weight files (`model*.safetensors`)
   - latest checkpoint weight files (`model*.safetensors`)

Also prints expected Medusa head parameter/byte growth using:
per_head_params = num_layers * (H*H + H) + H*H
total_head_params = num_heads * per_head_params
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Iterable, Optional


RUN_LOG_RE = re.compile(r"lfm2_medusa_(\d+)\.out$")
CKPT_RE = re.compile(r"checkpoint-(\d+)$")


def human_bytes(num_bytes: int) -> str:
    units = ["B", "KiB", "MiB", "GiB", "TiB"]
    value = float(num_bytes)
    unit = units[0]
    for unit in units:
        if value < 1024.0 or unit == units[-1]:
            break
        value /= 1024.0
    return f"{value:.2f} {unit}"


def sum_model_weights_bytes(model_dir: Path) -> tuple[int, list[Path]]:
    files = sorted(p for p in model_dir.glob("model*.safetensors") if p.is_file())
    if not files:
        raise FileNotFoundError(f"No model safetensors found in: {model_dir}")
    total = sum(p.stat().st_size for p in files)
    return total, files


def discover_latest_run_id(logs_dir: Path, runs_dir: Path) -> Optional[str]:
    candidates = []
    for p in logs_dir.glob("lfm2_medusa_*.out"):
        m = RUN_LOG_RE.search(p.name)
        if not m:
            continue
        run_id = m.group(1)
        run_cfg = runs_dir / run_id / "run_config.json"
        if run_cfg.is_file():
            candidates.append((p.stat().st_mtime, run_id))
    if not candidates:
        return None
    candidates.sort(reverse=True)
    return candidates[0][1]


def discover_latest_checkpoint(run_dir: Path) -> Path:
    ckpts = []
    for p in run_dir.glob("checkpoint-*"):
        if not p.is_dir():
            continue
        m = CKPT_RE.search(p.name)
        if not m:
            continue
        ckpts.append((int(m.group(1)), p))
    if not ckpts:
        raise FileNotFoundError(f"No checkpoint-* directories found in: {run_dir}")
    ckpts.sort()
    return ckpts[-1][1]


def dtype_num_bytes(dtype_name: str) -> Optional[int]:
    key = dtype_name.strip().lower()
    table = {
        "bf16": 2,
        "bfloat16": 2,
        "fp16": 2,
        "float16": 2,
        "half": 2,
        "fp32": 4,
        "float32": 4,
        "float": 4,
        "fp64": 8,
        "float64": 8,
        "double": 8,
    }
    return table.get(key)


def print_files(label: str, files: Iterable[Path]) -> None:
    print(f"{label}:")
    for f in files:
        print(f"  - {f} ({human_bytes(f.stat().st_size)})")


def main() -> int:
    repo_root = Path(__file__).resolve().parent.parent

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", type=str, default=None, help="Specific run/job id (e.g. 3388).")
    parser.add_argument(
        "--runs-dir",
        type=Path,
        default=repo_root / "checkpoints" / "lfm2_medusa_heads",
        help="Directory containing run folders.",
    )
    parser.add_argument(
        "--logs-dir",
        type=Path,
        default=repo_root / "logs",
        help="Directory with lfm2_medusa_<jobid>.out logs.",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="Optional explicit checkpoint directory (overrides auto latest checkpoint).",
    )
    args = parser.parse_args()

    runs_dir: Path = args.runs_dir.resolve()
    logs_dir: Path = args.logs_dir.resolve()

    run_id = args.run_id
    if run_id is None:
        run_id = discover_latest_run_id(logs_dir=logs_dir, runs_dir=runs_dir)
        if run_id is None:
            raise FileNotFoundError(
                "Could not infer latest run id from logs. Use --run-id explicitly."
            )

    run_dir = (runs_dir / run_id).resolve()
    run_cfg_path = run_dir / "run_config.json"
    if not run_cfg_path.is_file():
        raise FileNotFoundError(f"Missing run config: {run_cfg_path}")

    with run_cfg_path.open("r", encoding="utf-8") as f:
        run_cfg = json.load(f)

    model_args = run_cfg.get("model_args", {})
    training_args = run_cfg.get("training_args", {})

    base_model_path_raw = str(model_args.get("model_name_or_path", "./models/LFM2-2.6B"))
    base_model_path = Path(base_model_path_raw)
    if not base_model_path.is_absolute():
        base_model_path = (repo_root / base_model_path).resolve()

    ckpt_dir = args.checkpoint.resolve() if args.checkpoint else discover_latest_checkpoint(run_dir)

    base_bytes, base_files = sum_model_weights_bytes(base_model_path)
    ckpt_bytes, ckpt_files = sum_model_weights_bytes(ckpt_dir)
    delta_bytes = ckpt_bytes - base_bytes

    heads = int(training_args.get("medusa_num_heads", -1))
    layers = int(training_args.get("medusa_num_layers", -1))
    torch_dtype = str(model_args.get("torch_dtype", "unknown"))

    base_cfg_path = base_model_path / "config.json"
    hidden_size = None
    if base_cfg_path.is_file():
        with base_cfg_path.open("r", encoding="utf-8") as f:
            base_cfg = json.load(f)
        hidden_size = int(base_cfg.get("hidden_size")) if base_cfg.get("hidden_size") is not None else None

    print(f"Run id: {run_id}")
    print(f"Run dir: {run_dir}")
    print(f"Checkpoint used: {ckpt_dir}")
    print(f"Config heads/layers: {heads}/{layers}")
    print(f"Base model path: {base_model_path}")
    print(f"Torch dtype: {torch_dtype}")
    if hidden_size is not None:
        print(f"Hidden size: {hidden_size}")
    print()

    print_files("Base model weight files", base_files)
    print()
    print_files("Base+Medusa checkpoint weight files", ckpt_files)
    print()

    print(f"Base model weights:            {human_bytes(base_bytes)} ({base_bytes} bytes)")
    print(f"Base+Medusa weights:           {human_bytes(ckpt_bytes)} ({ckpt_bytes} bytes)")
    print(f"Delta (Medusa over base):      {human_bytes(delta_bytes)} ({delta_bytes} bytes)")

    # Optional expected growth check based on architecture.
    if hidden_size is not None and heads > 0 and layers > 0:
        # From MedusaLfm2Model:
        # per head = L * ResBlock(hidden->hidden with bias) + final Linear(hidden->hidden, bias=False)
        #          = L*(H*H + H) + H*H
        h = hidden_size
        expected_head_params = heads * (layers * (h * h + h) + h * h)
        print(f"Expected Medusa head params:   {expected_head_params:,}")

        nbytes = dtype_num_bytes(torch_dtype)
        if nbytes is not None:
            expected_delta_bytes = expected_head_params * nbytes
            overhead = delta_bytes - expected_delta_bytes
            print(
                f"Expected Medusa bytes ({torch_dtype}): "
                f"{human_bytes(expected_delta_bytes)} ({expected_delta_bytes} bytes)"
            )
            print(f"Container/header overhead:     {human_bytes(overhead)} ({overhead} bytes)")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
