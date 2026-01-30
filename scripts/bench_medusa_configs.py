#!/usr/bin/env python3
"""
Benchmark medusa_lfm2_selfcontained.py across multiple prompts and configs.

Example:
  python scripts/bench_medusa_configs.py \
    --model_dir models/LFM2-2.6B \
    --prompts 15 \
    --presets small,medium,large \
    --topk 5,10 \
    --ultrachat_path ultrachat_5k.json
"""

import argparse
import json
import random
import re
import subprocess
import sys
import os
from pathlib import Path


MEDUSA_SCRIPT = Path("scripts/medusa_lfm2_selfcontained.py")


def load_ultrachat_prompts(path: Path, count: int, seed: int):
    data = json.loads(path.read_text())
    prompts = []
    for convo in data:
        if not isinstance(convo, list):
            continue
        for turn in convo:
            if isinstance(turn, dict) and turn.get("role") == "user":
                prompts.append(turn.get("content", ""))
                break
    if not prompts:
        raise RuntimeError("No prompts found in UltraChat file.")
    rng = random.Random(seed)
    rng.shuffle(prompts)
    return prompts[:count]


def parse_metrics(stdout: str):
    def _grab(pattern: str):
        m = re.search(pattern, stdout)
        return m.group(1) if m else None

    return {
        "baseline_toks_s": _grab(r"baseline greedy tokens/s:\s*([0-9.]+)"),
        "medusa_toks_s": _grab(r"medusa single-pass tokens/s:\s*([0-9.]+)"),
        "medusa_steps": _grab(r"medusa single-pass tokens:\s*\d+\s*steps:\s*(\d+)"),
        "medusa_avg_accept": _grab(r"avg_accept_len:\s*([0-9.]+)"),
        "medusa_verify_s": _grab(r"verify=([0-9.]+)"),
    }


def run_case(model_dir: str, prompt: str, preset: str, topk: int, extra_args, python_exec: str):
    cmd = [
        python_exec,
        str(MEDUSA_SCRIPT),
        "--model_dir",
        model_dir,
        "--check",
        "verify_compare",
        "--medusa_choices_preset",
        preset,
        "--topk",
        str(topk),
        "--conv_chunk_patch",
        "--prompt",
        prompt,
    ]
    cmd += extra_args
    proc = subprocess.run(cmd, capture_output=True, text=True)
    return proc.returncode, proc.stdout + proc.stderr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_dir", required=True)
    ap.add_argument("--prompts", type=int, default=15)
    ap.add_argument("--presets", type=str, default="small,medium,large")
    ap.add_argument("--topk", type=str, default="5,10")
    ap.add_argument("--ultrachat_path", type=str, default="ultrachat_5k.json")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--json_out", type=str, default=None)
    ap.add_argument("--extra_args", type=str, default="")
    ap.add_argument("--python", type=str, default=None, help="Python executable to use for child runs.")
    ap.add_argument("--verbose", action="store_true", help="Print command lines for each run.")
    args = ap.parse_args()

    presets = [p.strip() for p in args.presets.split(",") if p.strip()]
    topks = [int(x) for x in args.topk.split(",") if x.strip()]
    extra_args = args.extra_args.split() if args.extra_args else []

    # Pick python executable: prefer explicit flag, then active venv, then local .venv, else sys.executable.
    python_exec = args.python
    if not python_exec:
        venv = os.environ.get("VIRTUAL_ENV")
        if venv:
            cand = Path(venv) / "bin" / "python"
            if cand.exists():
                python_exec = str(cand)
        if not python_exec:
            cand = Path(".venv") / "bin" / "python"
            if cand.exists():
                python_exec = str(cand)
    if not python_exec:
        python_exec = sys.executable

    prompts = load_ultrachat_prompts(Path(args.ultrachat_path), args.prompts, args.seed)

    rows = []
    for i, prompt in enumerate(prompts):
        for preset in presets:
            for topk in topks:
                rc, out = run_case(args.model_dir, prompt, preset, topk, extra_args, python_exec)
                metrics = parse_metrics(out)
                row = {
                    "prompt_idx": i,
                    "preset": preset,
                    "topk": topk,
                    "rc": rc,
                    "baseline_toks_s": metrics["baseline_toks_s"],
                    "medusa_toks_s": metrics["medusa_toks_s"],
                    "medusa_steps": metrics["medusa_steps"],
                    "medusa_avg_accept": metrics["medusa_avg_accept"],
                    "medusa_verify_s": metrics["medusa_verify_s"],
                }
                rows.append(row)
                if args.verbose or rc != 0:
                    print(f"[run] python={python_exec} prompt_idx={i} preset={preset} topk={topk}", file=sys.stderr)
                if rc != 0:
                    print(f"[error] rc={rc} prompt_idx={i} preset={preset} topk={topk}", file=sys.stderr)
                    print(out, file=sys.stderr)
                print(
                    f"{i},{preset},{topk},{rc},{row['baseline_toks_s']},{row['medusa_toks_s']},"
                    f"{row['medusa_steps']},{row['medusa_avg_accept']},{row['medusa_verify_s']}"
                )
                sys.stdout.flush()

    if args.json_out:
        Path(args.json_out).write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
