#!/usr/bin/env python3
"""Debug fallback mechanism to understand when it's being triggered."""

import torch
import json
from datasets import load_dataset
from transformers import AutoTokenizer
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent / "third_party" / "Medusa"))
from medusa.model.medusa_model_new import MedusaLfm2Model


def debug_fallback():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", default="./checkpoints/lfm2_medusa_heads/3369/checkpoint-3125")
    parser.add_argument("--sample_idx", type=int, default=0)
    parser.add_argument("--max_new_tokens", type=int, default=10)
    parser.add_argument("--local_files_only", action="store_true", default=True)
    args = parser.parse_args()

    print(f"Loading model...")
    model = MedusaLfm2Model.from_pretrained(
        args.model_path,
        device_map="auto",
        dtype=torch.float16,
    )
    tokenizer = AutoTokenizer.from_pretrained(
        args.model_path,
        local_files_only=args.local_files_only,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    MEDUSA_CHOICES_LITE = [[0], [1], [2], [0, 0], [0, 1]]

    print(f"Loading dataset...")
    dataset = load_dataset(
        "HuggingFaceH4/ultrachat_200k",
        split="test_sft",
        cache_dir="./models/data",
    )

    sample = dataset[args.sample_idx]
    messages = sample["messages"]
    
    prompt = tokenizer.apply_chat_template(
        messages[:-1],
        tokenize=False,
        add_generation_prompt=True,
    )

    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    input_ids = inputs["input_ids"]
    
    print(f"\nSample prompt (first 100 chars): {prompt[:100]}...")
    print(f"Prompt tokens: {input_ids.shape[1]} tokens")
    
    # Baseline
    print(f"\n{'='*80}")
    print("BASELINE (pure greedy)")
    print(f"{'='*80}")
    with torch.no_grad():
        baseline_output = model.generate(
            input_ids=input_ids,
            attention_mask=inputs.get("attention_mask"),
            max_new_tokens=args.max_new_tokens,
            temperature=0.0,
            top_p=1.0,
            do_sample=False,
        )
    baseline_tokens = baseline_output[0, input_ids.shape[1]:]
    baseline_text = tokenizer.decode(baseline_tokens, skip_special_tokens=True)
    print(f"Tokens: {baseline_tokens.tolist()}")
    print(f"Text: {baseline_text}")

    # Medusa with debugging
    print(f"\n{'='*80}")
    print("MEDUSA (with fallback)")
    print(f"{'='*80}")
    with torch.no_grad():
        medusa_output, metrics = model.medusa_generate(
            input_ids=input_ids,
            medusa_choices=MEDUSA_CHOICES_LITE,
            temperature=0.0,
            max_new_tokens=args.max_new_tokens,
            return_metrics=True,
        )
    medusa_tokens = medusa_output[0, input_ids.shape[1]:]
    medusa_text = tokenizer.decode(medusa_tokens, skip_special_tokens=True)
    print(f"Tokens: {medusa_tokens.tolist()}")
    print(f"Text: {medusa_text}")
    print(f"\nMetrics:")
    for key, val in metrics.items():
        print(f"  {key}: {val}")


if __name__ == "__main__":
    debug_fallback()
