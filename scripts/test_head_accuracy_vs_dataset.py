"""
Test Medusa head accuracy against DATASET GROUND TRUTH (same as training).

This script validates that the training metrics (~40-50% top-1 accuracy) 
match what we get during inference when tested against the same dataset tokens.

This is the CORRECT way to evaluate if heads learned the training task well.
Compare this against test_head_accuracy_corrected.py which tests vs base model outputs (~3.91%).
"""
import argparse
import sys
import os
import torch
from transformers import AutoTokenizer
from datasets import load_dataset

# Add medusa to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "third_party", "Medusa"))
from medusa.model.medusa_model_new import MedusaLfm2Model

def build_assistant_mask(messages, tokenizer, input_ids, max_length=512):
    """
    Build mask for assistant tokens (same as training does).
    Training only computes loss on assistant tokens.
    """
    mask = torch.zeros(input_ids.shape[1], dtype=torch.bool)
    
    for i, msg in enumerate(messages):
        if msg.get("role") != "assistant":
            continue
        
        # Encode up to (but not including) this assistant message
        prefix = messages[:i]
        empty_prefix = messages[:i] + [{"role": "assistant", "content": ""}]
        full_prefix = messages[:i+1]
        
        try:
            enc_empty = tokenizer.apply_chat_template(
                empty_prefix,
                tokenize=True,
                return_tensors="pt",
                truncation=True,
                max_length=max_length,
                padding=False,
                return_dict=True,
            )
            
            enc_full = tokenizer.apply_chat_template(
                full_prefix,
                tokenize=True,
                return_tensors="pt",
                truncation=True,
                max_length=max_length,
                padding=False,
                return_dict=True,
            )
            
            L0 = int(enc_empty["input_ids"].shape[1])
            L1 = int(enc_full["input_ids"].shape[1])
            
            # Clamp to sequence length
            L0 = max(0, min(L0, input_ids.shape[1]))
            L1 = max(0, min(L1, input_ids.shape[1]))
            
            if L1 > L0:
                mask[L0:L1] = True
        except:
            pass
    
    return mask


IGNORE_TOKEN_ID = -100


def load_data():
    """Load ultrachat_200k test_sft split (same as training)."""
    dataset = load_dataset(
        "HuggingFaceH4/ultrachat_200k",
        split="test_sft",
        cache_dir="./models/data",
    )
    return dataset


def test_head_accuracy_vs_dataset(
    model_path: str,
    num_samples: int = 5,
    max_length: int = 512,
    local_files_only: bool = False,
):
    """
    Test head top-1 accuracy against DATASET TOKENS (ground truth).
    
    This should match the training metric (medusa0_top1 ~40-50%).
    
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
    
    print(f"\nTesting head accuracy against DATASET tokens on {num_samples} samples...")
    print("(This should match training metric ~40-50%)\n")
    
    # Process samples
    for sample_idx in range(min(num_samples, len(dataset))):
        sample = dataset[sample_idx]
        
        # Get conversations (assuming standard ultrachat format)
        conversations = sample.get("messages", [])
        if not conversations:
            print(f"  Sample {sample_idx + 1}/{num_samples}: ✗ (no messages)")
            continue
        
        # Apply chat template to convert messages to prompt text
        try:
            if hasattr(tokenizer, "apply_chat_template"):
                text = tokenizer.apply_chat_template(
                    conversations,
                    tokenize=False,
                    add_generation_prompt=False
                )
            else:
                # Fallback: just concatenate
                text = " ".join([m.get("content", "") for m in conversations])
        except Exception as e:
            print(f"  Sample {sample_idx + 1}/{num_samples}: ✗ (chat template error: {e})")
            continue
        
        # Tokenize the text (same as training does)
        try:
            encodings = tokenizer(
                text,
                add_special_tokens=True,
                truncation=True,
                max_length=max_length,
                padding=False,
                return_tensors="pt",
            )
            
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
        
        # Prepare labels (ground truth from DATASET, same as training)
        T = input_ids.shape[1]
        
        # Create labels: ground truth is input_ids shifted by 1 (same as training)
        labels = input_ids[:, 1:].contiguous()  # Shift right
        
        # Build assistant mask (only count assistant tokens like training does)
        assistant_mask = build_assistant_mask(conversations, tokenizer, input_ids, max_length)
        assistant_mask = assistant_mask.to(device)
        
        # For each head, compute top-1 accuracy against DATASET tokens (ASSISTANT ONLY)
        for i in range(H):
            shift = 2 + i  # Each head predicts shift positions ahead
            if T <= shift:
                continue
            
            # Get predictions and targets for this head
            logits_i = medusa_logits[:, i, :T - shift, :]  # [B, L, V]
            labels_i = labels[:, shift:]  # [B, L] - these are DATASET tokens
            
            # Align shapes
            if logits_i.shape[1] != labels_i.shape[1]:
                L = min(logits_i.shape[1], labels_i.shape[1])
                logits_i = logits_i[:, :L, :]
                labels_i = labels_i[:, :L]
            
            # Compute top-1 accuracy against DATASET tokens (ASSISTANT ONLY)
            with torch.no_grad():
                # Only count assistant tokens (same as training)
                m = (labels_i.ne(IGNORE_TOKEN_ID)) & (assistant_mask[:labels_i.shape[1]])
                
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
    print("RESULTS: Head Accuracy vs DATASET TOKENS (Ground Truth)")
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
        print(f"Overall top-1 accuracy: {100*overall_acc:.2f}%")
        print("\nThis is testing heads against DATASET tokens (what they were trained on).")
        print("Should match training logs: medusa0_top1 ~40-50% (if well-trained)")
        
        if overall_acc >= 0.35:
            print("✓ VALIDATION PASSED: Heads learned the training distribution well!")
        else:
            print("⚠ VALIDATION ISSUE: Accuracy lower than expected from training logs")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Test Medusa head accuracy against DATASET tokens (matching training task)"
    )
    parser.add_argument("--model_path", type=str, required=True, help="Path to model checkpoint")
    parser.add_argument("--num_samples", type=int, default=5, help="Number of samples to test")
    parser.add_argument("--max_length", type=int, default=512, help="Max sequence length")
    parser.add_argument("--local_files_only", action="store_true", help="Use only local files")
    
    args = parser.parse_args()
    
    test_head_accuracy_vs_dataset(
        model_path=args.model_path,
        num_samples=args.num_samples,
        max_length=args.max_length,
        local_files_only=args.local_files_only,
    )
