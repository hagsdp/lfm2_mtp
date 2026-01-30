# Project Structure and Intent

## Primary Goal
Build a self‑contained project that can **train Medusa heads for LFM2**, **enable speculative decoding**, and **deploy/infer** with those heads. Everything else is secondary and should be minimized or removed during refactor.

## Core Flow (what must remain)
1. **Train Medusa heads** on top of an LFM2 base model.
2. **Load heads + run Medusa decoding** (single‑pass cache select).
3. **Evaluate/benchmark** speed + correctness.
4. **Deploy/infer** with a minimal runtime footprint.

## Core Artifacts (keep)
- `scripts/train_medusa_lfm2_heads.py`  
  Training entry point (Medusa heads).
- `scripts/medusa_lfm2_selfcontained.py`  
  Primary self‑contained pipeline for loading, verifying, and running Medusa.
- `checkpoints/lfm2_medusa_heads/<run_id>/`  
  Saved heads + config + tokenizer for each training run.
- `logs/lfm2_medusa_<run_id>.out`  
  Training logs for analysis.

## Benchmarks / Validation (keep but can be trimmed)
- `scripts/bench_medusa_configs.py`  
  Multi‑prompt benchmark across presets/top‑k.
- `scripts/inspect_lfm2_cache.py` (if needed for cache validation)

## Secondary / Optional (consider removing or moving)
- `mlruns/`  
  MLflow artifacts; large, not required for self‑contained deployment.
- `plots/`  
  Optional visualizations.
- `third_party/`  
  Only keep what’s strictly required to reproduce the pipeline.
- `scripts/medusa_llama_mistral_selfcontained.py`  
  Comparison script, not required for the LFM2 Medusa pipeline.

## Suggested Refactor Targets
- **Single “entrypoint” script** for train/infer/bench with flags.
- **Central config** (YAML/JSON) for model + training + decoding parameters.
- **Clear separation**:
  - `train/` for training scripts
  - `infer/` for decoding/inference
  - `bench/` for benchmarks

## Deployment Intent
Minimal package footprint with:
- base LFM2 checkpoint
- Medusa head checkpoint
- a small inference script

Everything else should be archived or removed in the refactor.
