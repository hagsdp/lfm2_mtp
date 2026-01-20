from __future__ import annotations

import argparse
import ast
import csv
import math
import os
import re
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

# Matplotlib is the only external dependency we rely on.
# Force a non-interactive backend so this works on headless servers (SSH/SLURM).
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# -----------------------------
# Regex helpers
# -----------------------------
RE_EVAL_STEP = re.compile(r"\[MedusaEval\]\s*@\s*global_step=(\d+)")
RE_EVAL_METRICS = re.compile(
    r"speedup=(?P<speedup>[0-9.]+)\s*\|\s*"
    r"base=(?P<base>[0-9.]+)\s*tok/s\s*\|\s*"
    r"medusa=(?P<medusa>[0-9.]+)\s*tok/s\s*\|\s*"
    r"avg_accept=(?P<avg_accept>[0-9.]+)\s*\|\s*"
    r"accept_frac=(?P<accept_frac>[0-9.]+)\s*\|\s*"
    r"reject_pct=(?P<reject_pct>[0-9.]+)"
)


def _safe_float(x: Any) -> Optional[float]:
    try:
        if x is None:
            return None
        if isinstance(x, (float, int)):
            return float(x)
        s = str(x).strip()
        if not s:
            return None
        return float(s)
    except Exception:
        return None


def _is_finite(x: Optional[float]) -> bool:
    return x is not None and math.isfinite(x)


def _try_parse_dict_line(line: str) -> Optional[Dict[str, Any]]:
    """Parse a single-line Python dict (single quotes) using literal_eval."""
    line = line.strip()
    if not (line.startswith("{") and line.endswith("}")):
        return None
    try:
        obj = ast.literal_eval(line)
    except Exception:
        return None
    if isinstance(obj, dict):
        return obj
    return None


def _ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def _write_csv(rows: List[Dict[str, Any]], path: Path) -> None:
    if not rows:
        return
    keys: List[str] = sorted({k for r in rows for k in r.keys()})
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def _infer_project_plots_dir(log_path: Path) -> Path:
    """Infer a sibling 'plots' folder next to 'logs' (project_root/logs -> project_root/plots).

    If the path doesn't include a 'logs' directory, default to ./plots in the current working directory.
    """
    parts = list(log_path.resolve().parts)
    if "logs" in parts:
        idx = parts.index("logs")
        project_root = Path(*parts[:idx])
        return project_root / "plots"
    return Path.cwd() / "plots"


@dataclass
class ParsedRun:
    log_path: Path
    eval_rows: List[Dict[str, Any]]
    train_rows: List[Dict[str, Any]]
    prompt_rows: List[Dict[str, Any]]
    prompt_agg_rows: List[Dict[str, Any]]


def parse_log_file(log_path: Path) -> ParsedRun:
    """Parse a single .out log file."""

    eval_rows: List[Dict[str, Any]] = []
    train_rows: List[Dict[str, Any]] = []
    prompt_rows: List[Dict[str, Any]] = []

    current_step: int = 0

    # Track if the next line should contain the eval metrics after the eval header.
    expect_eval_metrics: bool = False
    pending_eval_step: Optional[int] = None

    with log_path.open("r", errors="replace") as f:
        for raw in f:
            line = raw.rstrip("\n")

            # MedusaEval step
            m_step = RE_EVAL_STEP.search(line)
            if m_step:
                current_step = int(m_step.group(1))
                expect_eval_metrics = True
                pending_eval_step = current_step
                continue

            # MedusaEval metrics line
            if expect_eval_metrics:
                m = RE_EVAL_METRICS.search(line)
                if m and pending_eval_step is not None:
                    eval_rows.append(
                        {
                            "global_step": pending_eval_step,
                            "speedup": _safe_float(m.group("speedup")),
                            "base_tok_s": _safe_float(m.group("base")),
                            "medusa_tok_s": _safe_float(m.group("medusa")),
                            "avg_accept": _safe_float(m.group("avg_accept")),
                            "accept_frac": _safe_float(m.group("accept_frac")),
                            "reject_pct": _safe_float(m.group("reject_pct")),
                        }
                    )
                # Even if it didn't match, stop expecting to avoid drift.
                expect_eval_metrics = False
                pending_eval_step = None
                continue

            # Dict lines
            d = _try_parse_dict_line(line)
            if d is None:
                continue

            # Classify dict
            keys = set(d.keys())

            # HF Trainer logs
            if {"loss", "learning_rate"}.issubset(keys) and ("grad_norm" in keys or "epoch" in keys):
                row = {"global_step": current_step}
                row.update(d)
                train_rows.append(row)
                continue

            # Final train summary
            if "train_runtime" in keys and "train_loss" in keys:
                row = {"global_step": current_step}
                row.update(d)
                train_rows.append(row)
                continue

            # Per-prompt / per-eval-sample metrics
            if "assistant_tokens" in keys and ("medusa0_loss" in keys or "medusa1_loss" in keys):
                row = {"global_step": current_step}
                row.update(d)
                prompt_rows.append(row)
                continue

            # Otherwise ignore other dicts.

    prompt_agg_rows = aggregate_prompt_metrics(prompt_rows)

    return ParsedRun(
        log_path=log_path,
        eval_rows=eval_rows,
        train_rows=train_rows,
        prompt_rows=prompt_rows,
        prompt_agg_rows=prompt_agg_rows,
    )


def aggregate_prompt_metrics(prompt_rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Aggregate per-prompt rows by global_step using mean."""

    if not prompt_rows:
        return []

    # Determine which numeric columns exist.
    numeric_cols: List[str] = []
    for c in [
        "assistant_tokens",
        "assistant_frac",
        "head_tokens_total",
        "medusa0_loss",
        "medusa1_loss",
        "medusa0_top1",
        "medusa1_top1",
        "base_top1",
        "epoch",
    ]:
        if any(c in r for r in prompt_rows):
            numeric_cols.append(c)

    # Group by step
    grouped: Dict[int, List[Dict[str, Any]]] = {}
    for r in prompt_rows:
        step = int(r.get("global_step", 0) or 0)
        grouped.setdefault(step, []).append(r)

    out: List[Dict[str, Any]] = []
    for step in sorted(grouped.keys()):
        rows = grouped[step]
        agg: Dict[str, Any] = {"global_step": step, "n_samples": len(rows)}
        for c in numeric_cols:
            vals = [_safe_float(r.get(c)) for r in rows]
            vals = [v for v in vals if _is_finite(v)]
            if vals:
                agg[c] = sum(vals) / len(vals)
            else:
                agg[c] = None
        out.append(agg)

    return out


# -----------------------------
# Plotting utilities
# -----------------------------

def _moving_average(
    ys: Sequence[Optional[float]],
    window: int,
) -> List[Optional[float]]:
    """Simple rolling mean over the last `window` points (index-based).
    Keeps alignment (same length), returns None when no finite values exist in the window.
    """
    if window <= 1:
        return [(_safe_float(y) if _is_finite(_safe_float(y)) else None) for y in ys]

    out: List[Optional[float]] = []
    y_clean: List[Optional[float]] = [(_safe_float(y) if _is_finite(_safe_float(y)) else None) for y in ys]

    for i in range(len(y_clean)):
        lo = max(0, i - window + 1)
        w = [v for v in y_clean[lo : i + 1] if _is_finite(v)]
        out.append(sum(w) / len(w) if w else None)
    return out


def _plot_series(
    xs: Sequence[float],
    ys_list: Sequence[Tuple[str, Sequence[Optional[float]]]],
    title: str,
    xlabel: str,
    ylabel: str,
    out_path: Path,
    ma_window: int = 25,
) -> None:
    """Plot multiple series on one axes, including a MA overlay (default window=25)."""

    plt.figure(figsize=(10, 5))

    n_plotted = 0
    for name, ys in ys_list:
        y_clean = [y if _is_finite(_safe_float(y)) else None for y in ys]
        # Matplotlib supports None gaps.
        plt.plot(xs, y_clean, label=name)
        n_plotted += 1

        # Moving average overlay
        if ma_window and ma_window > 1:
            ma = _moving_average(y_clean, ma_window)
            plt.plot(xs, ma, linestyle="--", label=f"{name} (MA{ma_window})")
            n_plotted += 1

    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.grid(True, alpha=0.3)

    # Show legend whenever there's more than one rendered line
    if n_plotted > 1:
        plt.legend()

    plt.tight_layout()
    plt.savefig(out_path, dpi=160)
    plt.close()


def _extract_xy(rows: List[Dict[str, Any]], xkey: str, ykey: str) -> Tuple[List[int], List[Optional[float]]]:
    xs: List[int] = []
    ys: List[Optional[float]] = []
    for r in rows:
        x = r.get(xkey)
        if x is None:
            continue
        try:
            xi = int(float(x))
        except Exception:
            continue
        xs.append(xi)
        ys.append(_safe_float(r.get(ykey)))
    return xs, ys


def make_plots_for_run(run: ParsedRun, out_dir: Path) -> None:
    """Generate plots and CSVs for a single parsed run."""

    # Create run-specific folder
    stem = run.log_path.stem
    run_dir = out_dir / stem
    _ensure_dir(run_dir)

    # Save CSVs
    _write_csv(run.eval_rows, run_dir / "eval_metrics.csv")
    _write_csv(run.train_rows, run_dir / "train_metrics.csv")
    _write_csv(run.prompt_rows, run_dir / "prompt_metrics_raw.csv")
    _write_csv(run.prompt_agg_rows, run_dir / "prompt_metrics_grouped.csv")

    # EVAL plots
    if run.eval_rows:
        steps = [int(r["global_step"]) for r in run.eval_rows]
        speedup = [_safe_float(r.get("speedup")) for r in run.eval_rows]
        avg_accept = [_safe_float(r.get("avg_accept")) for r in run.eval_rows]
        accept_frac = [_safe_float(r.get("accept_frac")) for r in run.eval_rows]
        reject_pct = [_safe_float(r.get("reject_pct")) for r in run.eval_rows]
        base_tok_s = [_safe_float(r.get("base_tok_s")) for r in run.eval_rows]
        medusa_tok_s = [_safe_float(r.get("medusa_tok_s")) for r in run.eval_rows]

        _plot_series(
            steps,
            [("speedup", speedup)],
            title="MedusaEval speedup vs global_step",
            xlabel="global_step",
            ylabel="speedup",
            out_path=run_dir / "eval_speedup.png",
        )

        _plot_series(
            steps,
            [
                ("avg_accept", avg_accept),
                ("accept_frac", accept_frac),
                ("reject_pct", reject_pct),
            ],
            title="MedusaEval acceptance metrics vs global_step",
            xlabel="global_step",
            ylabel="value",
            out_path=run_dir / "eval_acceptance.png",
        )

        _plot_series(
            steps,
            [("base tok/s", base_tok_s), ("medusa tok/s", medusa_tok_s)],
            title="MedusaEval throughput vs global_step",
            xlabel="global_step",
            ylabel="tokens/sec",
            out_path=run_dir / "eval_throughput.png",
        )

    # TRAIN plots
    if run.train_rows:
        # Only plot the standard trainer log lines (ignore train_runtime summary for these plots)
        train_core = [r for r in run.train_rows if "learning_rate" in r and "loss" in r]
        if train_core:
            xs = [int(r.get("global_step", 0) or 0) for r in train_core]
            loss = [_safe_float(r.get("loss")) for r in train_core]
            grad_norm = [_safe_float(r.get("grad_norm")) for r in train_core]
            lr = [_safe_float(r.get("learning_rate")) for r in train_core]

            _plot_series(
                xs,
                [("loss", loss)],
                title="Train loss vs global_step",
                xlabel="global_step",
                ylabel="loss",
                out_path=run_dir / "train_loss.png",
            )

            _plot_series(
                xs,
                [("grad_norm", grad_norm)],
                title="Train grad_norm vs global_step",
                xlabel="global_step",
                ylabel="grad_norm",
                out_path=run_dir / "train_grad_norm.png",
            )

            _plot_series(
                xs,
                [("learning_rate", lr)],
                title="Learning rate vs global_step",
                xlabel="global_step",
                ylabel="lr",
                out_path=run_dir / "train_lr.png",
            )

    # "VAL"/prompt aggregated plots
    if run.prompt_agg_rows:
        steps = [int(r.get("global_step", 0) or 0) for r in run.prompt_agg_rows]

        medusa0_loss = [_safe_float(r.get("medusa0_loss")) for r in run.prompt_agg_rows]
        medusa1_loss = [_safe_float(r.get("medusa1_loss")) for r in run.prompt_agg_rows]

        medusa0_top1 = [_safe_float(r.get("medusa0_top1")) for r in run.prompt_agg_rows]
        medusa1_top1 = [_safe_float(r.get("medusa1_top1")) for r in run.prompt_agg_rows]
        base_top1 = [_safe_float(r.get("base_top1")) for r in run.prompt_agg_rows]

        assistant_frac = [_safe_float(r.get("assistant_frac")) for r in run.prompt_agg_rows]

        _plot_series(
            steps,
            [("medusa0_loss (mean)", medusa0_loss), ("medusa1_loss (mean)", medusa1_loss)],
            title="Per-step mean Medusa losses (from prompt metrics)",
            xlabel="global_step",
            ylabel="loss",
            out_path=run_dir / "prompt_losses.png",
        )

        _plot_series(
            steps,
            [
                ("base_top1 (mean)", base_top1),
                ("medusa0_top1 (mean)", medusa0_top1),
                ("medusa1_top1 (mean)", medusa1_top1),
            ],
            title="Per-step mean top1 (from prompt metrics)",
            xlabel="global_step",
            ylabel="top1",
            out_path=run_dir / "prompt_top1.png",
        )

        _plot_series(
            steps,
            [("assistant_frac (mean)", assistant_frac)],
            title="Per-step mean assistant_frac (from prompt metrics)",
            xlabel="global_step",
            ylabel="assistant_frac",
            out_path=run_dir / "prompt_assistant_frac.png",
        )


# -----------------------------
# CLI
# -----------------------------

def _gather_logs(logs: Optional[List[str]], logs_dir: Optional[str]) -> List[Path]:
    paths: List[Path] = []
    if logs:
        for s in logs:
            p = Path(s)
            if p.is_dir():
                paths.extend(sorted(p.glob("*.out")))
            else:
                paths.append(p)
    if logs_dir:
        p = Path(logs_dir)
        if p.is_dir():
            paths.extend(sorted(p.glob("*.out")))
        else:
            raise FileNotFoundError(f"--logs_dir is not a directory: {p}")

    # De-duplicate while preserving order
    seen = set()
    uniq: List[Path] = []
    for p in paths:
        rp = p.resolve()
        if rp not in seen:
            uniq.append(rp)
            seen.add(rp)
    return uniq


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Parse Medusa .out logs and generate plots")
    ap.add_argument(
        "--log",
        nargs="+",
        default=None,
        help="One or more .out files (or directories containing .out files)",
    )
    ap.add_argument(
        "--logs_dir",
        default=None,
        help="Directory containing .out files (alternative to --log)",
    )
    ap.add_argument(
        "--out_dir",
        default=None,
        help="Output directory (default: <project_root>/plots or ./plots)",
    )
    args = ap.parse_args(argv)

    log_paths = _gather_logs(args.log, args.logs_dir)
    if not log_paths:
        ap.print_help()
        print("\nERROR: No log files found. Use --log <file.out> or --logs_dir <dir>.")
        return 2

    # Choose default out_dir based on first log
    if args.out_dir:
        out_dir = Path(args.out_dir).expanduser().resolve()
    else:
        out_dir = _infer_project_plots_dir(log_paths[0])

    _ensure_dir(out_dir)

    print(f"[plot_medusa_logs] Found {len(log_paths)} log(s)")
    print(f"[plot_medusa_logs] Writing outputs under: {out_dir}")

    for lp in log_paths:
        if not lp.exists():
            print(f"[WARN] Missing: {lp}")
            continue
        print(f"[plot_medusa_logs] Parsing: {lp}")
        run = parse_log_file(lp)
        make_plots_for_run(run, out_dir)
        print(f"  -> plots saved to: {out_dir / lp.stem}")

    print("[plot_medusa_logs] Done.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
