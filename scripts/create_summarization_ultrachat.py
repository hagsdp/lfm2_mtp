#!/usr/bin/env python3
"""
Build an UltraChat-like JSON prompt file from a summarization dataset.

Output format (compatible with --ultrachat_path consumers in this repo):
[
  [
    {"role": "user", "content": "..."},
    {"role": "assistant", "content": "..."}
  ],
  ...
]

Example:
  python3 scripts/create_summarization_ultrachat.py \
    --source cnn_dailymail \
    --num_samples 2000 \
    --out summarization_cnn_dm_2k.json

Then plug it into:
  python3 scripts/bench_verify_compare_multi.py \
    --model_dir models/LFM2-2.6B \
    --medusa_head_path checkpoints/lfm2_medusa_heads/3389/medusa_head.safetensors \
    --ultrachat_path summarization_cnn_dm_2k.json \
    --start_idx 0 --num_prompts 200
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from datasets import load_dataset


PRESETS: Dict[str, Dict[str, Optional[str]]] = {
    "cnn_dailymail": {
        "dataset_name": "cnn_dailymail",
        "dataset_config": "3.0.0",
        "split": "validation",
        "input_field": "article",
        "target_field": "highlights",
    },
    "xsum": {
        "dataset_name": "EdinburghNLP/xsum",
        "dataset_config": None,
        "split": "validation",
        "input_field": "document",
        "target_field": "summary",
    },
    "samsum": {
        "dataset_name": "samsum",
        "dataset_config": None,
        "split": "test",
        "input_field": "dialogue",
        "target_field": "summary",
    },
}


PROMPT_TEMPLATES: Dict[str, str] = {
    "concise": (
        "Please provide a concise summary of the following text in 2-4 sentences.\n\n"
        "Text:\n{text}\n\nSummary:"
    ),
    "bullet": (
        "Summarize the following text as 3 short bullet points.\n\n"
        "Text:\n{text}\n\nSummary:"
    ),
    "news": (
        "You are a helpful assistant. Summarize this news article for a general audience.\n\n"
        "Article:\n{text}\n\nSummary:"
    ),
}


def _normalize_text(value: Any, max_chars: int) -> str:
    text = "" if value is None else str(value)
    text = text.replace("\r\n", "\n").replace("\r", "\n").strip()
    if max_chars > 0 and len(text) > max_chars:
        cut = text[:max_chars]
        if " " in cut:
            cut = cut.rsplit(" ", 1)[0]
        text = cut.rstrip() + "..."
    return text


def _resolve_source(args: argparse.Namespace) -> Tuple[str, Optional[str], str, str, str]:
    if args.source == "custom":
        if not args.dataset_name:
            raise ValueError("--dataset_name is required when --source custom.")
        if not args.input_field or not args.target_field:
            raise ValueError("--input_field and --target_field are required when --source custom.")
        return (
            args.dataset_name,
            args.dataset_config,
            args.split,
            args.input_field,
            args.target_field,
        )

    preset = PRESETS[args.source]
    return (
        args.dataset_name or preset["dataset_name"] or "",
        args.dataset_config if args.dataset_config is not None else preset["dataset_config"],
        args.split or (preset["split"] or "validation"),
        args.input_field or (preset["input_field"] or ""),
        args.target_field or (preset["target_field"] or ""),
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Create UltraChat-like prompts from a summarization dataset."
    )
    parser.add_argument(
        "--source",
        type=str,
        default="cnn_dailymail",
        choices=sorted(list(PRESETS.keys()) + ["custom"]),
        help="Named summarization source preset, or custom for explicit dataset args.",
    )
    parser.add_argument("--dataset_name", type=str, default=None)
    parser.add_argument("--dataset_config", type=str, default=None)
    parser.add_argument("--split", type=str, default=None)
    parser.add_argument("--input_field", type=str, default=None)
    parser.add_argument("--target_field", type=str, default=None)

    parser.add_argument("--num_samples", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--shuffle", action="store_true", help="Shuffle split before selecting samples.")
    parser.add_argument("--min_input_chars", type=int, default=160)
    parser.add_argument("--max_input_chars", type=int, default=5000)
    parser.add_argument("--max_target_chars", type=int, default=1500)
    parser.add_argument("--drop_empty_target", action="store_true", default=True)
    parser.add_argument("--keep_empty_target", action="store_true", help="Keep rows with empty summaries.")

    parser.add_argument(
        "--template",
        type=str,
        default="news",
        choices=sorted(PROMPT_TEMPLATES.keys()),
        help="User prompt style.",
    )
    parser.add_argument(
        "--system_prompt",
        type=str,
        default=None,
        help="Optional system prompt turn to prepend.",
    )
    parser.add_argument(
        "--out",
        type=str,
        default=None,
        help="Output JSON path. Defaults to summarization_<source>_<n>.json",
    )
    args = parser.parse_args()

    if args.keep_empty_target:
        args.drop_empty_target = False

    dataset_name, dataset_config, split, input_field, target_field = _resolve_source(args)

    print(f"[load] dataset={dataset_name} config={dataset_config} split={split}")
    ds = load_dataset(dataset_name, dataset_config, split=split)
    if args.shuffle:
        ds = ds.shuffle(seed=args.seed)

    out_path = Path(
        args.out or f"summarization_{args.source}_{int(args.num_samples)}.json"
    )
    template = PROMPT_TEMPLATES[args.template]

    conversations = []
    skipped_short = 0
    skipped_empty_target = 0

    for row in ds:
        source_text = _normalize_text(row.get(input_field), max_chars=args.max_input_chars)
        if len(source_text) < int(args.min_input_chars):
            skipped_short += 1
            continue

        target_text = _normalize_text(row.get(target_field), max_chars=args.max_target_chars)
        if args.drop_empty_target and len(target_text) == 0:
            skipped_empty_target += 1
            continue

        user_prompt = template.replace("{text}", source_text)
        turns = []
        if args.system_prompt:
            turns.append({"role": "system", "content": args.system_prompt})
        turns.append({"role": "user", "content": user_prompt})
        turns.append({"role": "assistant", "content": target_text})
        conversations.append(turns)

        if len(conversations) >= int(args.num_samples):
            break

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w") as f:
        json.dump(conversations, f, indent=2)

    meta = {
        "dataset_name": dataset_name,
        "dataset_config": dataset_config,
        "split": split,
        "input_field": input_field,
        "target_field": target_field,
        "num_requested": int(args.num_samples),
        "num_written": len(conversations),
        "template": args.template,
        "min_input_chars": int(args.min_input_chars),
        "max_input_chars": int(args.max_input_chars),
        "max_target_chars": int(args.max_target_chars),
        "skipped_short": int(skipped_short),
        "skipped_empty_target": int(skipped_empty_target),
    }

    meta_path = out_path.with_suffix(out_path.suffix + ".meta.json")
    with meta_path.open("w") as f:
        json.dump(meta, f, indent=2)

    print(f"[save] wrote {len(conversations)} rows -> {out_path}")
    print(f"[save] metadata -> {meta_path}")
    if conversations:
        preview = conversations[0]
        print("[preview] first conversation roles:", [t.get("role") for t in preview])
        print("[preview] first user chars:", len(preview[0 if preview[0]['role'] == 'user' else 1]["content"]))


if __name__ == "__main__":
    main()
