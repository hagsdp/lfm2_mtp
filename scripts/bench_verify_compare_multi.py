#!/usr/bin/env python3
"""
Run verify_compare across multiple UltraChat prompts and report averaged metrics.

Example:
python3 scripts/bench_verify_compare_multi.py \
  --model_dir models/LFM2-2.6B \
  --medusa_head_path checkpoints/lfm2_medusa_heads/3389/medusa_head.safetensors \
  --medusa_choices_preset large \
  --start_idx 10 --num_prompts 15 \
  --conv_chunk_patch

Custom choices:
python3 scripts/bench_verify_compare_multi.py \
  --model_dir models/LFM2-2.6B \
  --medusa_head_path checkpoints/lfm2_medusa_heads/3389/medusa_head.safetensors \
  --medusa_choices_preset custom \
  --medusa_choices_custom_path plots/medusa_tree_calibration/best_medusa_choices.py \
  --start_idx 10 --num_prompts 15 \
  --conv_chunk_patch

Summarization-style prompts (UltraChat-like JSON):
python3 scripts/create_summarization_ultrachat.py \
  --source cnn_dailymail \
  --num_samples 2000 \
  --out summarization_cnn_dm_2k.json

python3 scripts/bench_verify_compare_multi.py \
  --model_dir models/LFM2-2.6B \
  --medusa_head_path checkpoints/lfm2_medusa_heads/3389/medusa_head.safetensors \
  --ultrachat_path summarization_cnn_dm_2k.json \
  --start_idx 0 --num_prompts 200

Compare conv patch variants (current vs alt):
python3 scripts/bench_verify_compare_multi.py \
  --model_dir models/LFM2-2.6B \
  --medusa_head_path checkpoints/lfm2_medusa_heads/3389/medusa_head.safetensors \
  --medusa_choices_preset custom \
  --medusa_choices_custom_path plots/medusa_tree_calibration/best_medusa_choices1.py \
  --conv_chunk_patch \
  --compare_conv_chunk_patch_variants \
  --start_idx 40 --num_prompts 20 \
  --store_text --print_text_mode mismatch \
  --outdir out/bench_runs \
  --json_out medusa_multi_compare_patch_variants.json
"""

from __future__ import annotations

import argparse
import ast
import csv
import json
import re
import runpy
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path


def _extract_float(text: str, pattern: str) -> float | None:
    m = re.search(pattern, text)
    if not m:
        return None
    try:
        return float(m.group(1))
    except Exception:
        return None


def _extract_int(text: str, pattern: str) -> int | None:
    m = re.search(pattern, text)
    if not m:
        return None
    try:
        return int(m.group(1))
    except Exception:
        return None


def _mean(vals):
    vals = [v for v in vals if v is not None]
    return sum(vals) / len(vals) if vals else None


def _median(vals):
    vals = [v for v in vals if v is not None]
    return statistics.median(vals) if vals else None


def _to_float(val):
    try:
        return float(val)
    except Exception:
        return None


def _extract_repr_line(text: str, prefix_pattern: str) -> str | None:
    m = re.search(prefix_pattern, text)
    if not m:
        return None
    raw = m.group(1).strip()
    try:
        val = ast.literal_eval(raw)
        if isinstance(val, str):
            return val
    except Exception:
        return raw
    return None


def _shorten_text(s: str | None, max_chars: int) -> str:
    if s is None:
        return "<none>"
    if max_chars <= 0 or len(s) <= max_chars:
        return s
    cut = s[:max_chars]
    if " " in cut:
        cut = cut.rsplit(" ", 1)[0]
    return cut + " ..."


def _load_custom_choices(path: str) -> list[list[int]]:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Custom medusa choices file not found: {p}")

    if p.suffix.lower() == ".json":
        payload = json.loads(p.read_text())
        if isinstance(payload, dict):
            if "MEDUSA_CHOICES" in payload:
                choices = payload["MEDUSA_CHOICES"]
            elif "choices" in payload:
                choices = payload["choices"]
            else:
                raise ValueError(
                    f"JSON custom choices file {p} must contain 'MEDUSA_CHOICES' or 'choices'."
                )
        else:
            choices = payload
    else:
        data = runpy.run_path(str(p))
        if "MEDUSA_CHOICES" not in data:
            raise ValueError(f"Python custom choices file {p} must define MEDUSA_CHOICES.")
        choices = data["MEDUSA_CHOICES"]

    if not isinstance(choices, (list, tuple)):
        raise ValueError(
            f"Custom medusa choices in {p} must be a list/tuple, got {type(choices).__name__}."
        )
    out: list[list[int]] = []
    for row in choices:
        if not isinstance(row, (list, tuple)):
            raise ValueError(
                f"Each custom medusa path in {p} must be list/tuple, got {type(row).__name__}."
            )
        out.append([int(x) for x in row])
    return out


def _parse_choice_lengths(raw: str, max_len: int) -> list[int]:
    vals = []
    seen = set()
    for tok in (raw or "").split(","):
        tok = tok.strip()
        if not tok:
            continue
        try:
            v = int(tok)
        except Exception as exc:
            raise ValueError(f"Invalid choice length '{tok}' in --custom_choice_lengths.") from exc
        if v < 1 or v > max_len:
            raise ValueError(
                f"Choice length {v} out of range [1, {max_len}] for provided custom choices."
            )
        if v not in seen:
            seen.add(v)
            vals.append(v)
    if not vals:
        raise ValueError("No valid lengths in --custom_choice_lengths.")
    return vals


def _resolve_output_path(path_value: str | None, outdir: str | None, default_filename: str | None = None) -> Path | None:
    if path_value is None and default_filename is None:
        return None

    p = Path(path_value) if path_value else Path(default_filename)
    if outdir and not p.is_absolute():
        p = Path(outdir) / p

    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def _print_summary(rows: list[dict], label: str | None = None) -> None:
    ok = [r for r in rows if r["rc"] == 0]
    hdr = "[summary]" if not label else f"[summary] {label}"
    print(f"\n{hdr}")
    print(f"  prompts total={len(rows)} ok={len(ok)} failed={len(rows)-len(ok)}")
    if ok:
        base = [r["baseline_toks_s"] for r in ok]
        msp = [r["medusa_single_pass_toks_s"] for r in ok]
        acc = [r["medusa_single_pass_avg_accept_len"] for r in ok]
        ver = [r["medusa_single_pass_verify_s"] for r in ok]
        sel = [r["medusa_single_pass_select_s"] for r in ok]
        print(f"  baseline toks/s mean={_mean(base):.2f} median={_median(base):.2f}")
        print(f"  medusa single-pass toks/s mean={_mean(msp):.2f} median={_median(msp):.2f}")
        print(f"  avg_accept_len mean={_mean(acc):.3f} median={_median(acc):.3f}")
        print(f"  single-pass verify(s) mean={_mean(ver):.3f} median={_median(ver):.3f}")
        print(f"  single-pass select(s) mean={_mean(sel):.3f} median={_median(sel):.3f}")
        gains = []
        for r in ok:
            b, s = r["baseline_toks_s"], r["medusa_single_pass_toks_s"]
            if b and s:
                gains.append((s / b) - 1.0)
        if gains:
            print(f"  relative gain single-pass vs baseline mean={100*_mean(gains):.2f}% median={100*_median(gains):.2f}%")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model_dir", required=True)
    p.add_argument("--medusa_head_path", default=None)
    p.add_argument("--medusa_choices_preset", default="small", choices=["small", "medium", "large", "custom"])
    p.add_argument(
        "--medusa_choices_custom_path",
        default="plots/medusa_tree_calibration/best_medusa_choices.py",
        help="Used when --medusa_choices_preset custom.",
    )
    p.add_argument("--ultrachat_path", default="ultrachat_5k.json")
    p.add_argument("--start_idx", type=int, default=0)
    p.add_argument("--num_prompts", type=int, default=15)
    p.add_argument("--indices", default=None, help="Comma-separated prompt indices (overrides start/num).")
    p.add_argument(
        "--sweep_custom_lengths",
        action="store_true",
        help="When preset=custom, run multiple tests by truncating MEDUSA_CHOICES to different lengths.",
    )
    p.add_argument(
        "--custom_choice_lengths",
        default="5,10,15,20,25,30,35,39",
        help="Comma-separated MEDUSA_CHOICES lengths used with --sweep_custom_lengths.",
    )
    p.add_argument("--conv_chunk_patch", action="store_true")
    p.add_argument("--no_conv_patch_store_steps", action="store_true")
    p.add_argument(
        "--conv_chunk_impl",
        default="baseline",
        choices=["baseline", "layout_opt"],
        help="Conv chunk implementation when --conv_chunk_patch is enabled.",
    )
    p.add_argument(
        "--conv_chunk_patch_variant",
        default="alt",
        choices=["current", "alt"],
        help="Conv chunk patch function variant used by medusa_lfm2_selfcontained.py.",
    )
    p.add_argument(
        "--compare_conv_chunk_impls",
        action="store_true",
        help="Run each prompt twice (baseline and layout_opt) and report per-impl summaries.",
    )
    p.add_argument(
        "--compare_conv_chunk_patch_variants",
        action="store_true",
        help="Run each prompt for both conv patch variants (current and alt).",
    )
    p.add_argument("--gate_enable", action="store_true")
    p.add_argument("--gate_top1", type=float, default=0.0)
    p.add_argument("--gate_entropy", type=float, default=1e9)
    p.add_argument("--gate_skip_medusa", action="store_true")
    p.add_argument(
        "--outdir",
        default=None,
        help="Optional output directory. Relative --json_out/--csv_out paths are resolved under this folder.",
    )
    p.add_argument("--csv_out", default=None)
    p.add_argument("--json_out", default=None)
    p.add_argument("--store_text", action="store_true", help="Store baseline/medusa generated text in output rows.")
    p.add_argument(
        "--print_text_mode",
        default="off",
        choices=["off", "all", "mismatch"],
        help="Print baseline/medusa answers for each row, or only mismatches.",
    )
    p.add_argument(
        "--print_text_max_chars",
        type=int,
        default=240,
        help="Max chars per printed baseline/medusa answer.",
    )
    p.add_argument(
        "--print_prompt",
        action="store_true",
        help="Print prompt text (shortened) for each row.",
    )
    p.add_argument(
        "--print_prompt_max_chars",
        type=int,
        default=220,
        help="Max chars per printed prompt when --print_prompt is enabled.",
    )
    args = p.parse_args()
    if args.print_text_mode != "off":
        args.store_text = True

    script = Path(__file__).resolve().parent / "medusa_lfm2_selfcontained.py"
    if args.indices:
        idxs = [int(x.strip()) for x in args.indices.split(",") if x.strip()]
    else:
        idxs = list(range(args.start_idx, args.start_idx + args.num_prompts))

    rows = []
    impl_modes = ["baseline", "layout_opt"] if args.compare_conv_chunk_impls else [args.conv_chunk_impl]
    patch_variants = ["current", "alt"] if args.compare_conv_chunk_patch_variants else [args.conv_chunk_patch_variant]
    all_custom_choices = None
    if args.medusa_choices_preset == "custom":
        all_custom_choices = _load_custom_choices(args.medusa_choices_custom_path)

    if args.sweep_custom_lengths:
        if args.medusa_choices_preset != "custom":
            raise ValueError("--sweep_custom_lengths requires --medusa_choices_preset custom.")
        assert all_custom_choices is not None
        choice_lengths = _parse_choice_lengths(args.custom_choice_lengths, len(all_custom_choices))
    else:
        if all_custom_choices is not None:
            choice_lengths = [len(all_custom_choices)]
        else:
            choice_lengths = [0]

    with tempfile.TemporaryDirectory(prefix="medusa_choices_sweep_") as tmp_dir:
        for patch_variant in patch_variants:
            for impl in impl_modes:
                for choice_len in choice_lengths:
                    choice_path_for_run = args.medusa_choices_custom_path
                    if args.medusa_choices_preset == "custom" and args.sweep_custom_lengths:
                        assert all_custom_choices is not None
                        tmp_path = Path(tmp_dir) / f"choices_len_{choice_len}.json"
                        tmp_path.write_text(
                            json.dumps({"MEDUSA_CHOICES": all_custom_choices[:choice_len]}, indent=2)
                        )
                        choice_path_for_run = str(tmp_path)

                    for idx in idxs:
                        cmd = [
                            sys.executable,
                            str(script),
                            "--model_dir",
                            args.model_dir,
                            "--check",
                            "verify_compare",
                            "--medusa_choices_preset",
                            args.medusa_choices_preset,
                            "--prompt_ultrachat",
                            "--ultrachat_path",
                            args.ultrachat_path,
                            "--ultrachat_index",
                            str(idx),
                            "--conv_chunk_patch_variant",
                            patch_variant,
                        ]
                        if args.medusa_choices_preset == "custom":
                            cmd += ["--medusa_choices_custom_path", choice_path_for_run]
                        if args.medusa_head_path:
                            cmd += ["--medusa_head_path", args.medusa_head_path]
                        if args.conv_chunk_patch:
                            cmd += ["--conv_chunk_patch", "--conv_chunk_impl", impl]
                        if args.no_conv_patch_store_steps:
                            cmd += ["--no_conv_patch_store_steps"]
                        if args.gate_enable:
                            cmd += ["--gate_enable", "--gate_top1", str(args.gate_top1), "--gate_entropy", str(args.gate_entropy)]
                        if args.gate_skip_medusa:
                            cmd += ["--gate_skip_medusa"]

                        proc = subprocess.run(cmd, capture_output=True, text=True)
                        txt = (proc.stdout or "") + "\n" + (proc.stderr or "")
                        row = {
                            "idx": idx,
                            "rc": proc.returncode,
                            "conv_chunk_patch_variant": patch_variant,
                            "conv_chunk_impl": impl,
                            "medusa_choices_preset": args.medusa_choices_preset,
                            "medusa_choices_len": (choice_len if args.medusa_choices_preset == "custom" else None),
                            "baseline_toks_s": _extract_float(txt, r"baseline greedy tokens/s:\s*([0-9.]+)"),
                            "medusa_single_pass_toks_s": _extract_float(txt, r"medusa single-pass tokens/s:\s*([0-9.]+)"),
                            "medusa_batch_toks_s": _extract_float(txt, r"medusa batch tokens/s:\s*([0-9.]+)"),
                            "medusa_single_pass_verify_s": _extract_float(txt, r"medusa single-pass timing \(s\): .*verify=([0-9.]+)"),
                            "medusa_single_pass_select_s": _extract_float(txt, r"medusa single-pass timing \(s\): .*select=([0-9.]+)"),
                            "medusa_single_pass_steps": _extract_int(txt, r"medusa single-pass tokens:\s*\d+\s*steps:\s*(\d+)"),
                            "medusa_single_pass_avg_accept_len": _extract_float(txt, r"medusa single-pass tokens:\s*\d+\s*steps:\s*\d+\s*avg_accept_len:\s*([0-9.]+)"),
                        }
                        if args.store_text:
                            base_text = _extract_repr_line(txt, r"baseline greedy \(len=\d+\):\s*(.+)")
                            medusa_text = _extract_repr_line(txt, r"medusa single-pass text:\s*(.+)")
                            row["baseline_text"] = base_text
                            row["medusa_single_pass_text"] = medusa_text
                            row["text_exact_match"] = int(base_text == medusa_text) if (base_text is not None and medusa_text is not None) else None
                        if args.print_prompt:
                            row["prompt"] = _extract_repr_line(txt, r"\s-\sprompt:\s*(.+)")
                        rows.append(row)
                        len_str = (
                            f"len={choice_len:3d} "
                            if args.medusa_choices_preset == "custom"
                            else ""
                        )
                        line = (
                            f"patch={patch_variant:7s} impl={impl:10s} {len_str}idx={idx:4d} rc={proc.returncode} "
                            f"base={row['baseline_toks_s']} medusa_sp={row['medusa_single_pass_toks_s']} "
                            f"acc={row['medusa_single_pass_avg_accept_len']}"
                        )
                        if args.store_text:
                            if row.get("text_exact_match") is None:
                                line += " match=unknown"
                            else:
                                line += f" match={'yes' if int(row['text_exact_match']) == 1 else 'no'}"
                        print(line)
                        if args.print_prompt:
                            prompt_short = _shorten_text(row.get("prompt"), int(args.print_prompt_max_chars))
                            print(f"  prompt:   {prompt_short}")
                        should_print_text = False
                        if args.print_text_mode == "all":
                            should_print_text = True
                        elif args.print_text_mode == "mismatch":
                            should_print_text = row.get("text_exact_match") == 0
                        if should_print_text:
                            base_short = _shorten_text(row.get("baseline_text"), int(args.print_text_max_chars))
                            medusa_short = _shorten_text(row.get("medusa_single_pass_text"), int(args.print_text_max_chars))
                            print(f"  baseline: {base_short}")
                            print(f"  medusa:   {medusa_short}")

    if args.sweep_custom_lengths and args.medusa_choices_preset == "custom":
        for choice_len in choice_lengths:
            subset = [r for r in rows if r.get("medusa_choices_len") == choice_len]
            _print_summary(subset, label=f"medusa_choices_len={choice_len}")
    if args.compare_conv_chunk_impls:
        for impl in impl_modes:
            subset = [r for r in rows if r.get("conv_chunk_impl") == impl]
            _print_summary(subset, label=f"conv_chunk_impl={impl}")
    if args.compare_conv_chunk_patch_variants:
        for patch_variant in patch_variants:
            subset = [r for r in rows if r.get("conv_chunk_patch_variant") == patch_variant]
            _print_summary(subset, label=f"conv_chunk_patch_variant={patch_variant}")
        grouped_metrics = {}
        for r in rows:
            key = (
                r.get("idx"),
                r.get("conv_chunk_impl"),
                r.get("medusa_choices_len"),
            )
            grouped_metrics.setdefault(key, {})[r.get("conv_chunk_patch_variant")] = r
        sp_gains = []
        verify_delta = []
        select_delta = []
        for per_key in grouped_metrics.values():
            cur = per_key.get("current")
            alt = per_key.get("alt")
            if not cur or not alt:
                continue
            cur_sp = _to_float(cur.get("medusa_single_pass_toks_s"))
            alt_sp = _to_float(alt.get("medusa_single_pass_toks_s"))
            if cur_sp and alt_sp:
                sp_gains.append((alt_sp / cur_sp) - 1.0)
            cur_v = _to_float(cur.get("medusa_single_pass_verify_s"))
            alt_v = _to_float(alt.get("medusa_single_pass_verify_s"))
            if cur_v and alt_v:
                verify_delta.append((alt_v / cur_v) - 1.0)
            cur_s = _to_float(cur.get("medusa_single_pass_select_s"))
            alt_s = _to_float(alt.get("medusa_single_pass_select_s"))
            if cur_s and alt_s:
                select_delta.append((alt_s / cur_s) - 1.0)
        if sp_gains:
            print("\n[summary] patch_variant alt vs current (paired)")
            print(f"  pairs={len(sp_gains)} medusa_sp gain mean={100*_mean(sp_gains):.2f}% median={100*_median(sp_gains):.2f}%")
            if verify_delta:
                print(f"  verify time change mean={100*_mean(verify_delta):.2f}% median={100*_median(verify_delta):.2f}%")
            if select_delta:
                print(f"  select time change mean={100*_mean(select_delta):.2f}% median={100*_median(select_delta):.2f}%")
        if args.store_text:
            grouped = {}
            for r in rows:
                key = (
                    r.get("idx"),
                    r.get("conv_chunk_impl"),
                    r.get("medusa_choices_len"),
                )
                grouped.setdefault(key, {})[r.get("conv_chunk_patch_variant")] = r.get("medusa_single_pass_text")
            compared = 0
            mismatches = 0
            for per_key in grouped.values():
                if "current" in per_key and "alt" in per_key:
                    compared += 1
                    if per_key["current"] != per_key["alt"]:
                        mismatches += 1
            if compared > 0:
                print(
                    f"\n[text_check] current-vs-alt medusa text mismatches: {mismatches}/{compared} "
                    f"({100.0 * mismatches / compared:.1f}%)"
                )
    _print_summary(rows)

    csv_out_path = _resolve_output_path(args.csv_out, args.outdir)
    json_default_name = "bench_verify_compare_multi.json" if args.outdir else None
    json_out_path = _resolve_output_path(args.json_out, args.outdir, default_filename=json_default_name)

    if csv_out_path is not None:
        keys = list(rows[0].keys()) if rows else []
        with open(csv_out_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)
        print(f"  wrote csv: {csv_out_path}")
    if json_out_path is not None:
        with open(json_out_path, "w") as f:
            json.dump(rows, f, indent=2)
        print(f"  wrote json: {json_out_path}")


if __name__ == "__main__":
    main()
