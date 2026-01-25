"""
Script to visualize Medusa head predictions during generation.

For a given prompt (from training dataset), shows step-by-step what each Medusa head 
predicts vs the base model. Helps verify that heads are learning good predictions.

Usage:
    python scripts/visualize_head_predictions.py \
        --model_path ./checkpoints/lfm2_medusa_heads/3369/checkpoint-3125 \
        --prompt_idx 0
        
    Or use custom prompt:
    python scripts/visualize_head_predictions.py \
        --model_path ./checkpoints/lfm2_medusa_heads/3369/checkpoint-3125 \
        --prompt "custom prompt here"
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
    """Convert message list to prompt string (same as training script)."""
    return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def build_eval_prompts_from_dataset(dataset, tokenizer, n: int = 10, seed: int = 42):
    """Extract evaluation prompts from dataset (same as training script)."""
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
def visualize_head_predictions(
    model,
    tokenizer,
    prompt: str,
    max_steps: int = 20,
):
    """
    Generate text step-by-step, showing what each head predicts at each position.
    Tracks top-1 accuracy for each head.
    """
    m = model
    device = next(m.parameters()).device
    was_training = m.training
    m.eval()
    
    try:
        # Tokenize prompt
        inputs = tokenizer(prompt, return_tensors="pt")
        inputs = {k: v.to(device) for k, v in inputs.items()}
        input_ids = inputs["input_ids"].clone()
        prompt_len = int(input_ids.shape[1])
        
        print("\n" + "="*120)
        print("MEDUSA HEAD PREDICTIONS VISUALIZATION")
        print("="*120)
        print(f"Prompt ({prompt_len} tokens): {prompt[:100]}...")
        print("="*120)
        print()
        
        # Prefill
        medusa_logits_full, logits_full, past_key_values = m._medusa_prefill(input_ids, past_key_values=None)
        
        logits = logits_full[:, -1:, :].contiguous()
        medusa_logits = medusa_logits_full[:, :, -1:, :].contiguous()
        
        num_heads = medusa_logits.shape[0]
        
        # Track statistics
        head_stats = {f"head_{i}": {"matches": 0, "total": 0} for i in range(num_heads)}
        
        for step in range(max_steps):
            # Get base model prediction
            base_logits = logits[0, 0, :]  # [vocab_size]
            base_token_id = torch.argmax(base_logits).item()
            base_token_str = tokenizer.decode([base_token_id], skip_special_tokens=True)
            base_prob = torch.softmax(base_logits, dim=-1)[base_token_id].item()
            
            # Get each head's prediction
            row = [f"Step {step}"]
            row.append(f"Base: {base_token_str!r}")
            
            for head_idx in range(num_heads):
                head_logits = medusa_logits[head_idx, 0, 0, :]  # [vocab_size]
                head_token_id = torch.argmax(head_logits).item()
                head_token_str = tokenizer.decode([head_token_id], skip_special_tokens=True)
                head_prob = torch.softmax(head_logits, dim=-1)[head_token_id].item()
                
                # Check if head matches base
                match = "✓" if head_token_id == base_token_id else "✗"
                row.append(f"{match} H{head_idx}: {head_token_str!r}")
                
                # Track stats
                head_stats[f"head_{head_idx}"]["total"] += 1
                if head_token_id == base_token_id:
                    head_stats[f"head_{head_idx}"]["matches"] += 1
            
            # Print row
            print("| " + " | ".join(row) + " |")
            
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
        
        # Print final text
        generated_text = tokenizer.decode(input_ids[0, prompt_len:], skip_special_tokens=True)
        print()
        print("="*120)
        print(f"Generated text ({len(input_ids[0, prompt_len:])} tokens):")
        print(generated_text[:500])
        print("="*120)
        
        # Print statistics
        print()
        print("="*120)
        print("TOP-1 ACCURACY STATISTICS")
        print("="*120)
        print(f"{'Head':<15} {'Matches':<15} {'Total':<15} {'Top-1 Accuracy':<20}")
        print("-"*120)
        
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
        
        print("-"*120)
        overall_accuracy = 100.0 * total_matches / max(total_tokens, 1)
        print(f"{'OVERALL':<15} {total_matches:<15} {total_tokens:<15} {overall_accuracy:>6.2f}%")
        print("="*120)
        
    finally:
        if was_training:
            m.train()


def main():
    parser = argparse.ArgumentParser(description="Visualize Medusa head predictions during generation")
    parser.add_argument(
        "--model_path",
        type=str,
        required=True,
        help="Path to trained Medusa model checkpoint"
    )
    parser.add_argument(
        "--prompt_idx",
        type=int,
        default=None,
        help="Index of prompt from training dataset to visualize (overrides --prompt)"
    )
    parser.add_argument(
        "--prompt",
        type=str,
        default=None,
        help="Custom prompt string (used if --prompt_idx not specified)"
    )
    parser.add_argument(
        "--max_steps",
        type=int,
        default=15,
        help="Max decoding steps to visualize"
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
    parser.add_argument(
        "--num_prompts",
        type=int,
        default=20,
        help="Number of prompts to load from dataset"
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
    
    # Get prompt
    if args.prompt_idx is not None:
        # Load from dataset
        print(f"Loading prompts from dataset: {args.dataset_name}...", flush=True)
        dataset = load_dataset(
            args.dataset_name, 
            split="test_sft",
        )
        prompts = build_eval_prompts_from_dataset(dataset, tok, n=args.num_prompts)
        
        if args.prompt_idx >= len(prompts):
            print(f"Error: prompt_idx {args.prompt_idx} out of range (have {len(prompts)} prompts)")
            return
        
        prompt = prompts[args.prompt_idx]
        print(f"Using prompt {args.prompt_idx} from dataset")
    elif args.prompt:
        # Use custom prompt
        prompt = args.prompt
        print(f"Using custom prompt")
    else:
        print("Error: must specify either --prompt_idx or --prompt")
        parser.print_help()
        return
    
    # Visualize
    visualize_head_predictions(
        model,
        tok,
        prompt,
        max_steps=args.max_steps,
    )


if __name__ == "__main__":
    main()
