#!/usr/bin/env python3
"""
Lossless check: Compare greedy decoding (temp=0) outputs between baseline and Medusa.

If greedy outputs differ, that's a fundamental issue with the model.
If they match, the accuracy discrepancy is measurement-specific (data distribution, masking, etc).
"""

import torch
import json
from datasets import load_dataset
from transformers import AutoTokenizer
from pathlib import Path
import sys

# Add third party to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent / "third_party" / "Medusa"))

from medusa.model.medusa_model_new import MedusaLfm2Model


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", default="./checkpoints/lfm2_medusa_heads/3369/checkpoint-3125")
    parser.add_argument("--num_samples", type=int, default=20)
    parser.add_argument("--max_new_tokens", type=int, default=50)
    parser.add_argument("--local_files_only", action="store_true", default=True)
    args = parser.parse_args()

    # Define medusa choices (lite preset)
    MEDUSA_CHOICES_LITE = [[0], [1], [2], [0, 0], [0, 1]]

    print(f"Loading model from {args.model_path}...")
    model = MedusaLfm2Model.from_pretrained(
        args.model_path,
        device_map="auto",
        torch_dtype=torch.float16,
    )
    tokenizer = AutoTokenizer.from_pretrained(
        args.model_path,
        local_files_only=args.local_files_only,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    print(f"Loading dataset...")
    dataset = load_dataset(
        "HuggingFaceH4/ultrachat_200k",
        split="test_sft",
        trust_remote_code=True,
        cache_dir="./models/data",
    )

    print(f"\nTesting greedy decoding (temp=0) on {args.num_samples} samples...")
    print("=" * 80)

    matches = 0
    mismatches = 0
    results = []

    for idx in range(args.num_samples):
        sample = dataset[idx]
        messages = sample["messages"]
        
        # Apply chat template to get prompt
        prompt = tokenizer.apply_chat_template(
            messages[:-1],  # Exclude last assistant message
            tokenize=False,
            add_generation_prompt=True,
        )
        
        print(f"\n{'='*80}")
        print(f"Sample {idx+1}/{args.num_samples}")
        print(f"{'='*80}")
        print(f"Prompt: {prompt[:100]}..." if len(prompt) > 100 else f"Prompt: {prompt}")

        # Tokenize input
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        input_ids = inputs["input_ids"]
        
        # Baseline generation (purely greedy, no medusa)
        # Use base model generate method
        with torch.no_grad():
            baseline_output = model.generate(
                input_ids=input_ids,
                attention_mask=inputs.get("attention_mask"),
                max_new_tokens=args.max_new_tokens,
                temperature=0.0,  # Greedy
                top_p=1.0,
                do_sample=False,
            )
        baseline_tokens = baseline_output[0, input_ids.shape[1]:]
        baseline_text = tokenizer.decode(baseline_tokens, skip_special_tokens=True)

        # Medusa generation (use medusa speculative decoding)
        # This uses medusa_choices to propose candidates
        with torch.no_grad():
            medusa_output = model.medusa_generate(
                input_ids=input_ids,
                medusa_choices=MEDUSA_CHOICES_LITE,
                temperature=0.0,  # Greedy in medusa too
                max_new_tokens=args.max_new_tokens,
            )
        medusa_tokens = medusa_output[0, input_ids.shape[1]:]
        medusa_text = tokenizer.decode(medusa_tokens, skip_special_tokens=True)
        
        # IMPORTANT: medusa_generate uses speculative decoding with tree verification
        # Even at temperature=0, it proposes medusa candidates and verifies with base model
        # This is DIFFERENT from pure greedy baseline which only uses base model logits

        # Compare
        match = torch.equal(baseline_tokens, medusa_tokens)
        if match:
            matches += 1
            status = "✓ MATCH"
        else:
            mismatches += 1
            status = "✗ DIFFER"

        print(f"\nStatus: {status}")
        print(f"\nBaseline ({len(baseline_tokens)} tokens):")
        print(f"  {baseline_text}")
        print(f"\nMedusa ({len(medusa_tokens)} tokens):")
        print(f"  {medusa_text}")

        if not match:
            # Show token-by-token diff
            min_len = min(len(baseline_tokens), len(medusa_tokens))
            first_diff = None
            for i in range(min_len):
                if baseline_tokens[i] != medusa_tokens[i]:
                    first_diff = i
                    break
            
            if first_diff is None and len(baseline_tokens) != len(medusa_tokens):
                first_diff = min_len
            
            if first_diff is not None:
                print(f"  First difference at position {first_diff}")
                context_start = max(0, first_diff - 2)
                context_end = min(min_len, first_diff + 3)
                
                print(f"  Baseline context: {tokenizer.decode(baseline_tokens[context_start:context_end])}")
                print(f"  Medusa context:   {tokenizer.decode(medusa_tokens[context_start:context_end])}")

        results.append({
            "sample_idx": idx,
            "match": match,
            "baseline_len": len(baseline_tokens),
            "medusa_len": len(medusa_tokens),
        })

    print(f"\n{'='*80}")
    print("SUMMARY")
    print(f"{'='*80}")
    print(f"Matches: {matches}/{args.num_samples}")
    print(f"Mismatches: {mismatches}/{args.num_samples}")
    print(f"Match rate: {100*matches/args.num_samples:.1f}%")
    
    if matches == args.num_samples:
        print("\n✓ SUCCESS: Baseline and Medusa produce identical outputs in greedy decoding!")
        print("  → Accuracy discrepancy is measurement-specific (not fundamental)")
        print("  → Focus on training vs inference metric calculation")
    else:
        print(f"\n✗ CRITICAL ISSUE: {mismatches} samples differ in greedy decoding!")
        print("  → Medusa speculative decoding changes the output distribution")
        print("  → Even with temperature=0, medusa_choices influence final tokens")
        print("  → This explains why measured accuracy (5%) << training metric (40-50%)")
        print("\n  ROOT CAUSE ANALYSIS:")
        print("  - Training: Predicts tokens given BASE MODEL context (what base model saw)")
        print("  - Inference (Medusa): Predicts tokens given MEDUSA CONTEXT (different from base)")
        print("  - Tree decoding creates verification branches that alter final token selection")
        print("  - The 40-50% training metric was measured on ground truth dataset tokens")
        print("  - But in inference, medusa_generate() produces different tokens via tree verification")
    
    print(f"\nDetailed results saved to check_greedy_results.json")
    with open("check_greedy_results.json", "w") as f:
        json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()
