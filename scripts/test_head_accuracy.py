"""
Batch test script to measure Medusa head top-1 accuracy across multiple prompts.

Usage:
    python scripts/test_head_accuracy.py \
        --model_path ./checkpoints/lfm2_medusa_heads/3369/checkpoint-3125 \
        --num_prompts 10 \
        --max_steps 20
"""
import argparse
import torch
import random
from transformers import AutoTokenizer, AutoConfig
from datasets import load_dataset

try:
    from medusa.model.medusa_model_new import MedusaLfm2Model
except ImportError:
    import sys
    import os
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "third_party", "Medusa"))
    from medusa.model.medusa_model_new import MedusaLfm2Model


def row_to_prompt(msgs, tokenizer) -> str:
    """Convert message list to prompt string."""
    return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def build_eval_prompts_from_dataset(dataset, tokenizer, n: int = 10, seed: int = 42):
    """Extract evaluation prompts from dataset."""
    rng = random.Random(seed)
    idxs = list(range(len(dataset)))
    rng.shuffle(idxs)

    prompts = []
    for i in idxs:
        msgs = dataset[i].get("messages", None)
        if not isinstance(msgs, list):
            continue
        if not any(m.get("role") == "user" for m in msgs):
            continue
        try:
            prompts.append(row_to_prompt(msgs, tokenizer))
        except Exception:
            continue
        if len(prompts) >= n:
            break

    if len(prompts) == 0:
        raise RuntimeError("Failed to build any eval prompts from the dataset.")
    return prompts


@torch.inference_mode()
def measure_head_accuracy(
    model,
    tokenizer,
    prompts,
    max_steps: int = 20,
):
    """
    Measure top-1 accuracy for each head across multiple prompts.
    """
    m = model
    device = next(m.parameters()).device
    was_training = m.training
    m.eval()
    
    try:
        # Track statistics per head
        num_heads = None
        head_stats = {}
        
        for prompt_idx, prompt in enumerate(prompts):
            try:
                inputs = tokenizer(prompt, return_tensors="pt")
                inputs = {k: v.to(device) for k, v in inputs.items()}
                input_ids = inputs["input_ids"].clone()
                prompt_len = int(input_ids.shape[1])
                
                # Prefill
                medusa_logits_full, logits_full, past_key_values = m._medusa_prefill(input_ids, past_key_values=None)
                
                logits = logits_full[:, -1:, :].contiguous()
                medusa_logits = medusa_logits_full[:, :, -1:, :].contiguous()
                
                if num_heads is None:
                    num_heads = medusa_logits.shape[0]
                    head_stats = {f"head_{i}": {"matches": 0, "total": 0} for i in range(num_heads)}
                
                for step in range(max_steps):
                    # Get base model prediction
                    base_logits = logits[0, 0, :]
                    base_token_id = torch.argmax(base_logits).item()
                    
                    # Check each head
                    for head_idx in range(num_heads):
                        head_logits = medusa_logits[head_idx, 0, 0, :]
                        head_token_id = torch.argmax(head_logits).item()
                        
                        head_stats[f"head_{head_idx}"]["total"] += 1
                        if head_token_id == base_token_id:
                            head_stats[f"head_{head_idx}"]["matches"] += 1
                    
                    # Append base token and continue
                    input_ids = torch.cat([input_ids, torch.tensor([[base_token_id]], device=device)], dim=-1)
                    
                    # Forward pass for next step
                    with torch.no_grad():
                        medusa_logits_full, logits_full, past_key_values = m._medusa_prefill(
                            input_ids,
                            past_key_values=past_key_values
                        )
                        logits = logits_full[:, -1:, :].contiguous()
                        medusa_logits = medusa_logits_full[:, :, -1:, :].contiguous()
                
                print(f"  Prompt {prompt_idx+1}/{len(prompts)}: ✓", flush=True)
                
            except Exception as e:
                print(f"  Prompt {prompt_idx+1}/{len(prompts)}: ✗ ({e})", flush=True)
                continue
        
        # Print results
        print()
        print("="*80)
        print("MEDUSA HEAD TOP-1 ACCURACY (BATCH TEST)")
        print("="*80)
        print(f"Tested {len(prompts)} prompts, {max_steps} steps each = {len(prompts) * max_steps} total tokens")
        print()
        print(f"{'Head':<15} {'Matches':<15} {'Total':<15} {'Top-1 Accuracy':<20}")
        print("-"*80)
        
        total_matches = 0
        total_tokens = 0
        
        for head_name in sorted(head_stats.keys()):
            stats = head_stats[head_name]
            matches = stats["matches"]
            total = stats["total"]
            accuracy = 100.0 * matches / max(total, 1)
            
            total_matches += matches
            total_tokens += total
            
            print(f"{head_name:<15} {matches:<15} {total:<15} {accuracy:>6.2f}%")
        
        print("-"*80)
        overall_accuracy = 100.0 * total_matches / max(total_tokens, 1)
        print(f"{'OVERALL':<15} {total_matches:<15} {total_tokens:<15} {overall_accuracy:>6.2f}%")
        print("="*80)
        print()
        
        # Interpretation
        print("INTERPRETATION:")
        print("-"*80)
        if overall_accuracy < 15:
            print("✗ POOR: Overall top-1 accuracy < 15%")
            print("  → Heads are not learning well")
            print("  → Expected speedup will be very low (~1.0x or lower)")
            print("  → Check training loss, learning rate, or model architecture")
        elif overall_accuracy < 30:
            print("⚠ MEDIOCRE: Overall top-1 accuracy 15-30%")
            print("  → Heads are learning but slowly")
            print("  → Expected speedup around 1.1-1.3x")
            print("  → Consider longer training or better hyperparameters")
        elif overall_accuracy < 50:
            print("✓ GOOD: Overall top-1 accuracy 30-50%")
            print("  → Heads are learning reasonably well")
            print("  → Expected speedup around 1.3-1.5x")
        else:
            print("✓ EXCELLENT: Overall top-1 accuracy > 50%")
            print("  → Heads are learning very well")
            print("  → Expected speedup > 1.5x")
        
        print("="*80)
        
    finally:
        if was_training:
            m.train()


def main():
    parser = argparse.ArgumentParser(description="Test Medusa head accuracy in batch")
    parser.add_argument(
        "--model_path",
        type=str,
        required=True,
        help="Path to trained Medusa model checkpoint"
    )
    parser.add_argument(
        "--num_prompts",
        type=int,
        default=10,
        help="Number of prompts to test"
    )
    parser.add_argument(
        "--max_steps",
        type=int,
        default=20,
        help="Max decoding steps per prompt"
    )
    parser.add_argument(
        "--local_files_only",
        action="store_true",
        help="Load models with local_files_only=True"
    )
    parser.add_argument(
        "--dataset_name",
        type=str,
        default="HuggingFaceH4/ultrachat_200k",
        help="Dataset to load prompts from"
    )
    
    args = parser.parse_args()
    
    print(f"Loading model from {args.model_path}...", flush=True)
    
    # Load config and model
    cfg = AutoConfig.from_pretrained(
        args.model_path,
        local_files_only=args.local_files_only,
    )
    
    model = MedusaLfm2Model.from_pretrained(
        args.model_path,
        config=cfg,
        local_files_only=args.local_files_only,
        dtype=torch.float16,
        low_cpu_mem_usage=True,
        device_map="auto",
    ).eval()
    
    # Load tokenizer
    print(f"Loading tokenizer...", flush=True)
    tok = AutoTokenizer.from_pretrained(
        args.model_path,
        local_files_only=args.local_files_only,
    )
    
    print(f"Model loaded. Device: {next(model.parameters()).device}")
    print(f"Loading {args.num_prompts} prompts from dataset...", flush=True)
    
    # Load dataset and prompts
    dataset = load_dataset(args.dataset_name, split="test_sft")
    prompts = build_eval_prompts_from_dataset(dataset, tok, n=args.num_prompts)
    
    print(f"Testing head accuracy on {args.num_prompts} prompts, {args.max_steps} steps each...")
    print()
    
    # Measure accuracy
    measure_head_accuracy(
        model,
        tok,
        prompts,
        max_steps=args.max_steps,
    )


if __name__ == "__main__":
    main()
