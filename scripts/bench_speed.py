#!/usr/bin/env python3
import time
import torch
from datasets import load_dataset
from transformers import AutoTokenizer
from pathlib import Path
import sys
from collections import Counter

sys.path.insert(0, str(Path(__file__).parent.parent / "third_party" / "Medusa"))
from medusa.model.medusa_model_new import MedusaLfm2Model


#MEDUSA_CHOICES_LITE = [[0], [1], [2], [0, 0], [0, 1]]
MEDUSA_CHOICES_LITE = [[0], [1], [0,0]]      # small depth=2-ish


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()

def run_baseline(model, input_ids, attn_mask, max_new_tokens):
    sync()
    t0 = time.perf_counter()
    out = model.generate(
        input_ids=input_ids,
        attention_mask=attn_mask,
        max_new_tokens=max_new_tokens,
        do_sample=True,
        temperature=0.7,
        top_p=0.9,
    )
    sync()
    t1 = time.perf_counter()
    return out, (t1 - t0)

def run_medusa(model, input_ids, max_new_tokens):
    sync()
    t0 = time.perf_counter()
    out, metrics = model.medusa_generate(
        input_ids=input_ids,
        medusa_choices=MEDUSA_CHOICES_LITE,
        temperature=0.7,
        top_p=0.9,
        sampling="typical",
        fast=True,
        max_new_tokens=max_new_tokens,
        return_metrics=True,
        lossless_greedy=False,
    )
    sync()
    t1 = time.perf_counter()
    return out, metrics, (t1 - t0)

def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", default="./checkpoints/lfm2_medusa_heads/3369/checkpoint-3125")
    parser.add_argument("--num_samples", type=int, default=20)
    parser.add_argument("--max_new_tokens", type=int, default=100)
    parser.add_argument("--local_files_only", action="store_true", default=True)
    args = parser.parse_args()

    model = MedusaLfm2Model.from_pretrained(
        args.model_path,
        device_map="auto",
        torch_dtype=torch.float16,
    )
    model.eval()

    tokenizer = AutoTokenizer.from_pretrained(args.model_path, local_files_only=args.local_files_only)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    dataset = load_dataset("HuggingFaceH4/ultrachat_200k", split="test_sft", cache_dir="./models/data")

    # warmup (important for timing)
    sample = dataset[0]
    prompt = tokenizer.apply_chat_template(sample["messages"][:-1], tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=model.config.max_position_embeddings).to(model.device)

    _ = model.generate(**inputs, max_new_tokens=8, do_sample=False)
    _ = model.medusa_generate(inputs["input_ids"], MEDUSA_CHOICES_LITE, max_new_tokens=8, lossless_greedy=False)
    sync()

    base_times = []
    med_times = []
    base_toks = []
    med_toks = []

    accept_fracs = []
    avg_accepts = []
    reject_pcts = []

    SHOW_CHUNKS = 6          # how many accepted chunks to print per sample
    SHOW_STEPS  = 12         # how many accept_steps to print
    PRINT_DETAILS = True     # toggle

    for i in range(args.num_samples):
        sample = dataset[i]
        prompt = tokenizer.apply_chat_template(
            sample["messages"][:-1],
            tokenize=False,
            add_generation_prompt=True
        )

        inputs = tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=model.config.max_position_embeddings,
        ).to(model.device)

        input_ids = inputs["input_ids"]
        attn_mask = inputs.get("attention_mask", torch.ones_like(input_ids))

        # --- run baseline + medusa ---
        base_out, dt_base = run_baseline(model, input_ids, attn_mask, args.max_new_tokens)
        med_out, med_metrics, dt_med = run_medusa(model, input_ids, args.max_new_tokens)

        base_gen = int(base_out.shape[1] - input_ids.shape[1])
        med_gen  = int(med_out.shape[1]  - input_ids.shape[1])

        base_times.append(dt_base); base_toks.append(base_gen)
        med_times.append(dt_med);   med_toks.append(med_gen)

        accept_fracs.append(med_metrics["accept_frac"])
        avg_accepts.append(med_metrics["avg_accept"])
        reject_pcts.append(med_metrics["reject_pct"])

        # --- compute “head token” contribution ---
        # Because token0 is anchored to base greedy each step in your lossless fix:
        # head_tokens_per_step = accepted_now - 1
        accept_steps = med_metrics.get("accept_steps", [])
        head_tok_total = sum(max(s - 1, 0) for s in accept_steps)
        all_tok_total  = sum(accept_steps)

        print(
            f"[{i+1:02d}/{args.num_samples}] "
            f"base {base_gen} tok in {dt_base:.3f}s | "
            f"med {med_gen} tok in {dt_med:.3f}s | "
            f"avg_accept={med_metrics['avg_accept']:.2f} "
            f"accept_frac={med_metrics['accept_frac']:.3f} "
            f"head_tok={head_tok_total}/{all_tok_total} ({(head_tok_total/max(all_tok_total,1))*100:.1f}%)"
        )

        # --- optional: print acceptance pattern + head-only decoded chunks ---
        if PRINT_DETAILS and "accepted_token_ids" in med_metrics:
            hist = Counter(accept_steps)

            print(f"  accept_steps (first {SHOW_STEPS}): {accept_steps[:SHOW_STEPS]}")
            print("  accept_step_hist:", " ".join(f"{k}:{v}" for k, v in sorted(hist.items())))

            chunks = med_metrics["accepted_token_ids"][:SHOW_CHUNKS]
            for j, toks in enumerate(chunks):
                if len(toks) == 0:
                    continue

                base_part = toks[:1]     # token0 (forced BASE by your anchor)
                head_part = toks[1:]     # tokens 1.. (true “Medusa head” win)

                base_txt = tokenizer.decode(base_part, skip_special_tokens=False)
                head_txt = tokenizer.decode(head_part, skip_special_tokens=False)
                full_txt = tokenizer.decode(toks, skip_special_tokens=False)

                print(f"    chunk {j:02d} len={len(toks)} full={repr(full_txt)}")
                print(f"      base={repr(base_txt)}")
                print(f"      heads={repr(head_txt)}")

                
if main() == "__main__":
    main()