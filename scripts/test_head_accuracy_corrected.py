"""
Test Medusa head top-1 accuracy matching the training metric calculation.

This compares head predictions against GROUND TRUTH tokens from the dataset,
exactly as the training loop does during logging. This is different from comparing
against base model predictions during inference.

Results from this should match medusa0_top1 ~40-50% from training logs.
"""
import argparse
import sys
import os
import torch
from transformers import AutoTokenizer
from datasets import load_dataset
from torch.nn import CrossEntropyLoss

# Add medusa to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "third_party", "Medusa"))
from medusa.model.medusa_model_new import MedusaLfm2Model

IGNORE_TOKEN_ID = -100

def load_data():
    """Load ultrachat_200k test_sft split (same as training)."""
    dataset = load_dataset(
        "HuggingFaceH4/ultrachat_200k",
        split="test_sft",
        cache_dir="./models/data",
    )
    return dataset

def process_prompt(prompt_text, tokenizer, max_length=512):
    """
    Tokenize a prompt just like training does.
    Returns input_ids, attention_mask, labels.
    """
    # Apply chat template if available
    if hasattr(tokenizer, "apply_chat_template") and hasattr(prompt_text, "__iter__") and isinstance(prompt_text, dict):
        messages = prompt_text.get("messages", [])
        if messages:
            try:
                text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
            except:
                text = str(prompt_text)
        else:
            text = str(prompt_text)
    else:
        text = str(prompt_text)
    
    # Tokenize
    encodings = tokenizer(
        text,
        add_special_tokens=True,
        truncation=True,
        max_length=max_length,
        padding=False,
        return_tensors="pt",
    )
    
    return encodings

def test_head_accuracy(
    model_path: str,
    num_samples: int = 5,
    max_length: int = 512,
    local_files_only: bool = False,
):
    """
    Test head top-1 accuracy by comparing predictions to ground truth tokens.
    
    Args:
        model_path: Path to checkpoint with trained Medusa heads
        num_samples: Number of samples to test
        max_length: Max sequence length
        local_files_only: Use only local files
    """
    print(f"Loading model from {model_path}...")
    model = MedusaLfm2Model.from_pretrained(
        model_path,
        dtype=torch.float16,
        device_map="cuda:0",
        local_files_only=local_files_only,
    )
    
    print("Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(
        model_path,
        local_files_only=local_files_only,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    print("Loading dataset...")
    dataset = load_data()
    
    device = next(model.parameters()).device
    model.eval()
    
    # Initialize accuracy tracking
    head_accuracies = {}
    head_counts = {}
    
    H = 3  # Number of heads
    for i in range(H):
        head_accuracies[i] = 0.0
        head_counts[i] = 0
    
    print(f"\nTesting head accuracy on {num_samples} samples...")
    
    # Process samples
    for sample_idx in range(min(num_samples, len(dataset))):
        sample = dataset[sample_idx]
        
        # Get conversations (assuming standard ultrachat format)
        conversations = sample.get("messages", [])
        if not conversations:
            print(f"  Sample {sample_idx + 1}/{num_samples}: ✗ (no messages)")
            continue
        
        # Tokenize the conversation text
        try:
            encodings = process_prompt(conversations, tokenizer, max_length=max_length)
            input_ids = encodings["input_ids"].to(device)
            attention_mask = encodings.get("attention_mask", None)
            if attention_mask is not None:
                attention_mask = attention_mask.to(device)
        except Exception as e:
            print(f"  Sample {sample_idx + 1}/{num_samples}: ✗ (tokenization error: {e})")
            continue
        
        if input_ids.shape[1] < 10:
            print(f"  Sample {sample_idx + 1}/{num_samples}: ✗ (sequence too short)")
            continue
        
        # Get model output using same call as training
        try:
            with torch.no_grad():
                medusa_logits, outputs, base_logits = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    use_cache=False,
                    output_hidden_states=True,
                    medusa_forward=True,
                )
        
        except Exception as e:
            print(f"  Sample {sample_idx + 1}/{num_samples}: ✗ (forward pass error: {e})")
            continue
        
        # medusa_logits should be [H, B, T, V] or [B, H, T, V]
        # Normalize to [B, H, T, V]
        if medusa_logits.dim() == 4:
            if medusa_logits.shape[0] == 3:  # Likely [H, B, T, V]
                medusa_logits = medusa_logits.permute(1, 0, 2, 3).contiguous()  # [B, H, T, V]
        
        if medusa_logits.shape[0] != input_ids.shape[0]:
            print(f"  Sample {sample_idx + 1}/{num_samples}: ✗ (medusa logits shape mismatch)")
            continue
        
        # Prepare labels (shift by 1, like training does)
        T = input_ids.shape[1]
        V = base_logits.shape[-1] if hasattr(base_logits, 'shape') and base_logits.dim() == 3 else medusa_logits.shape[-1]
        
        # Create labels: ground truth is input_ids shifted by 1
        labels = input_ids[:, 1:].contiguous()  # Shift right
        
        # For each head, compute top-1 accuracy
        for i in range(H):
            shift = 2 + i  # Each head predicts shift positions ahead
            if T <= shift:
                continue
            
            # Get predictions and targets for this head
            logits_i = medusa_logits[:, i, :T - shift, :]  # [B, L, V]
            labels_i = labels[:, shift:]  # [B, L]
            
            # Align shapes
            if logits_i.shape[1] != labels_i.shape[1]:
                L = min(logits_i.shape[1], labels_i.shape[1])
                logits_i = logits_i[:, :L, :]
                labels_i = labels_i[:, :L]
            
            # Compute top-1 accuracy
            with torch.no_grad():
                m = labels_i.ne(IGNORE_TOKEN_ID)
                if m.any():
                    flat_labels = labels_i[m]
                    flat_logits = logits_i[m]
                    pred1 = flat_logits.argmax(dim=-1)
                    correct = (pred1 == flat_labels).float().sum().item()
                    total = m.sum().item()
                    
                    head_accuracies[i] += correct
                    head_counts[i] += total
        
        print(f"  Sample {sample_idx + 1}/{num_samples}: ✓")
    
    # Report results
    print("\n" + "=" * 80)
    print("RESULTS (Ground Truth Top-1 Accuracy)")
    print("=" * 80)
    print(f"{'Head':<15} {'Correct':<15} {'Total':<15} {'Top-1 Accuracy':<15}")
    print("-" * 80)
    
    total_correct = 0
    total_all = 0
    for i in range(H):
        if head_counts[i] > 0:
            acc = head_accuracies[i] / head_counts[i]
            print(f"head_{i:<10} {int(head_accuracies[i]):<15} {int(head_counts[i]):<15} {100*acc:>6.2f}%")
            total_correct += head_accuracies[i]
            total_all += head_counts[i]
        else:
            print(f"head_{i:<10} {'N/A':<15} {'0':<15} {'N/A':>15}")
    
    print("-" * 80)
    if total_all > 0:
        overall_acc = total_correct / total_all
        print(f"{'OVERALL':<15} {int(total_correct):<15} {int(total_all):<15} {100*overall_acc:>6.2f}%")
    print("=" * 80)
    
    print("\nINTERPRETATION:")
    if total_all > 0:
        overall_acc = total_correct / total_all
        if overall_acc < 0.15:
            print("✗ POOR: Overall top-1 accuracy < 15%")
            print("  → Heads are not predicting training tokens well")
        elif overall_acc < 0.30:
            print("⚠ MEDIOCRE: Overall top-1 accuracy 15-30%")
            print("  → Heads have some predictive power but limited")
        elif overall_acc < 0.50:
            print("✓ GOOD: Overall top-1 accuracy 30-50%")
            print("  → Heads are learning decent predictions")
        else:
            print("✓✓ EXCELLENT: Overall top-1 accuracy > 50%")
            print("  → Heads are learning very well!")
        
        print(f"\nThis should match medusa0_top1 from training logs (~40-50% if trained well).")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Test Medusa head accuracy on ground truth tokens")
    parser.add_argument("--model_path", type=str, required=True, help="Path to model checkpoint")
    parser.add_argument("--num_samples", type=int, default=5, help="Number of samples to test")
    parser.add_argument("--max_length", type=int, default=512, help="Max sequence length")
    parser.add_argument("--local_files_only", action="store_true", help="Use only local files")
    
    args = parser.parse_args()
    
    test_head_accuracy(
        model_path=args.model_path,
        num_samples=args.num_samples,
        max_length=args.max_length,
        local_files_only=args.local_files_only,
    )
