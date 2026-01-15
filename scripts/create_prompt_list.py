#!/usr/bin/env python3
import argparse
import json
import random
from typing import Any, Dict, List

from datasets import load_dataset
from transformers import AutoTokenizer


def normalize_messages(msgs: Any) -> List[Dict[str, str]]:
    """
    Robustly normalize common chat formats to:
      [{"role": "user|assistant|system", "content": "..."}]
    """
    out = []
    if not isinstance(msgs, list):
        return out

    for m in msgs:
        if not isinstance(m, dict):
            continue

        role = m.get("role", m.get("from", m.get("speaker", None)))
        content = m.get("content", m.get("value", m.get("text", "")))

        if role is None:
            continue

        role = str(role).strip().lower()
        content = "" if content is None else str(content)

        role_map = {"human": "user", "gpt": "assistant", "bot": "assistant"}
        role = role_map.get(role, role)

        out.append({"role": role, "content": content})

    return out


def row_to_prompt(messages: List[Dict[str, str]], tok) -> str:
    """
    Builds a prompt by taking conversation up to the last USER message,
    then adds a generation prompt (assistant header) via chat template.
    """
    messages = normalize_messages(messages)
    if not messages:
        raise ValueError("empty/invalid messages")

    user_positions = [i for i, m in enumerate(messages) if m.get("role") == "user"]
    if not user_positions:
        raise ValueError("no user message found")

    last_user = user_positions[-1]
    ctx = messages[: last_user + 1]

    return tok.apply_chat_template(
        ctx,
        tokenize=False,
        add_generation_prompt=True,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="Tokenizer/model name or path (e.g. ./models/LFM2-2.6B)")
    ap.add_argument("--split", default="test_sft", help="UltraChat split: train_sft / test_sft / ...")
    ap.add_argument("--n", type=int, default=256, help="Number of prompts to sample")
    ap.add_argument("--seed", type=int, default=42, help="RNG seed for sampling")
    ap.add_argument("--out", default="eval_prompts_ultrachat200k_test_sft_256.json", help="Output JSON path")
    ap.add_argument("--max_len", type=int, default=2048, help="tokenizer model_max_length")
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(
        args.model,
        model_max_length=args.max_len,
        padding_side="right",
        use_fast=True,
    )

    ds = load_dataset("HuggingFaceH4/ultrachat_200k", split=args.split)

    rng = random.Random(args.seed)
    idxs = list(range(len(ds)))
    rng.shuffle(idxs)

    prompts = []
    for i in idxs:
        try:
            # ultrachat_200k uses "messages" (for sft splits), but we still normalize
            p = row_to_prompt(ds[i].get("messages", ds[i].get("conversations", ds[i])), tok)
            prompts.append(p)
            if len(prompts) >= args.n:
                break
        except Exception:
            continue

    if len(prompts) < args.n:
        print(f"[warn] only produced {len(prompts)} prompts (requested {args.n})")

    with open(args.out, "w") as f:
        json.dump(prompts, f, indent=2)

    print(f"[ok] wrote {len(prompts)} prompts -> {args.out}")


if __name__ == "__main__":
    main()
