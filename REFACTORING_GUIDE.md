# 🔧 Refactoring Guide: LFM2-Medusa Training Pipeline

## Overview
This document guides you through systematic refactoring to improve maintainability, testability, and reproducibility of the training pipeline.

---

## ✅ Completed: Phase 1 - Modularization

### New modules created:

#### 1. **`medusa_config.py`** — Centralized Configuration
- Replaces scattered hardcoded values
- Nested dataclasses: `Config` → `DataConfig`, `MedusaConfig`, `EvalConfig`, `TrainerConfig`
- Presets for common Medusa choices (LITE, STANDARD, FULL)
- Load/save to dict for future YAML/JSON support

**Key improvements:**
- ✅ Dataset sizes no longer hardcoded
- ✅ Medusa parameters centralized (threshold, alpha, choices)
- ✅ Eval config separate from training config
- ✅ Trainer settings documented with help text

#### 2. **`data_utils.py`** — Data Loading & Processing
Extracted from train script:
- `load_chat_dataset()` — Load HF datasets with subsampling
- `build_eval_prompts()` — Extract evaluation prompts
- `ChatSupervisedDataset` — Flexible dataset class (moved from main script)
- `normalize_conversation()` — Format-agnostic parsing

**Key improvements:**
- ✅ Dataset logic separated from training loop
- ✅ Reusable for evaluation scripts, offline processing
- ✅ Better error messages and docstrings

#### 3. **`model_utils.py`** — Model Loading & Setup
- `load_tokenizer()` — Centralized tokenizer loading
- `load_config()` — Config loading with Medusa augmentation
- `load_model()` — Dtype-aware model loading (with dtype fallback)
- `freeze_base_model()` — Parameter freezing with logging

**Key improvements:**
- ✅ Dtype handling in one place
- ✅ Medusa config augmentation explicit
- ✅ Parameter freezing logged for verification

---

## 🎯 Next Steps: Phase 2 - Training Script Refactor

### TODO (in order of priority)

#### **A. Refactor `train_medusa_lfm2_heads.py`** (main file)
Replace current 834-line monolith with modular imports:

```python
# New structure:
from medusa_config import Config, MEDUSA_CHOICES_LITE
from data_utils import load_chat_dataset, build_eval_prompts, ChatSupervisedDataset
from model_utils import load_tokenizer, load_config, load_model, freeze_base_model
from eval_callback import MedusaGenEvalCallback
from trainer import MedusaTrainer

def main():
    cfg = Config()  # or load from CLI args
    
    # 1. Load datasets
    train_hf, val_hf = load_chat_dataset(cfg.data)
    
    # 2. Load model & tokenizer
    tok = load_tokenizer(cfg)
    model_cfg = load_config(cfg)
    model = load_model(cfg, model_cfg)
    freeze_base_model(model)
    
    # 3. Create datasets
    train_ds = ChatSupervisedDataset(train_hf, tok, cfg.model_max_length)
    val_ds = ChatSupervisedDataset(val_hf, tok, cfg.model_max_length)
    
    # 4. Build eval prompts
    prompts = build_eval_prompts(val_hf, tok, cfg.data.eval_prompt_size, cfg.data.eval_prompt_seed)
    
    # 5. Train
    trainer = MedusaTrainer(model=model, args=cfg.trainer, ...)
    trainer.add_callback(MedusaGenEvalCallback(tokenizer=tok, prompts=prompts, config=cfg.eval, medusa_config=cfg.medusa))
    trainer.train()
```

**Benefits:**
- Reduced from 834 → ~150 lines
- Clear data flow (config → load → build → train)
- Easy to test/debug each stage independently

---

#### **B. Extract & Refactor `MedusaGenEvalCallback`** (new file: `eval_callback.py`)

Current issues:
- 200+ lines of complex state management
- Cache forcing logic intertwined with eval logic
- Hardcoded metrics aggregation
- Difficult to extend

**Refactor plan:**
```python
class MedusaGenEvalCallback(TrainerCallback):
    def __init__(self, tokenizer, prompts, config: EvalConfig, medusa_config: MedusaConfig):
        self.tokenizer = tokenizer
        self.prompts = prompts
        self.config = config  # EvalConfig dataclass
        self.medusa_config = medusa_config  # MedusaConfig dataclass
    
    def on_step_end(self, ...):
        if self._should_eval():
            metrics = self._run_eval(...)
            self._log_metrics(metrics)
    
    def _should_eval(self) -> bool:
        # Simple, testable check
        return ...
    
    def _run_eval(self, model, prompts) -> dict:
        # Return structured metrics dict
        return {
            "base_tps": float,
            "medusa_tps": float,
            "speedup": float,
            "avg_accept": float,
            ...
        }
    
    def _log_metrics(self, metrics):
        # Separate concern: MLflow, JSON file, stdout
        pass
```

**Benefits:**
- Easier to test eval logic
- Metrics separation from logging
- Reusable for offline evaluation

---

#### **C. Extract `MedusaTrainer` customization** (move from main to `trainer.py`)

Current issues:
- `compute_loss()` has 100+ lines
- Shape handling logic buried in loss computation
- Logging stats scattered throughout

**Refactor plan:**
```python
class MedusaTrainer(Trainer):
    def compute_loss(self, model, inputs, ...):
        # Clearer flow:
        medusa_logits, outputs, base_logits = model(...)
        medusa_logits = self._normalize_medusa_logits(medusa_logits)
        
        loss_dict = self._compute_head_losses(medusa_logits, labels)
        total_loss = loss_dict["total_loss"]
        
        if self._should_log():
            self._log_loss_stats(loss_dict)
        
        return total_loss
    
    def _normalize_medusa_logits(self, logits):
        # Shape fix, separate method
        ...
    
    def _compute_head_losses(self, medusa_logits, labels) -> dict:
        # Returns detailed losses for each head
        return {
            "total_loss": ...,
            "medusa0_loss": ...,
            "medusa0_top1": ...,
            ...
        }
```

**Benefits:**
- Loss computation is testable
- Shape handling explicit
- Logging independent from loss math

---

#### **D. Fix Medusa imports (PYTHONPATH/setup.py)**

Current hack:
```python
try:
    from medusa.model.medusa_model_new import MedusaLfm2Model
except ImportError:
    import sys
    sys.path.append(os.path.abspath("."))
    from medusa.model.medusa_model_new import MedusaLfm2Model
```

**Refactor:**
- Option 1: `pip install -e third_party/Medusa` (if it has setup.py)
- Option 2: Add `third_party/Medusa` to PYTHONPATH in launch script
- Option 3: Create thin `__init__.py` wrapper in repo root

---

## 📋 Refactoring Checklist

### Phase 1 (✅ Done)
- [x] Create `medusa_config.py` with nested dataclasses
- [x] Extract `ChatSupervisedDataset` and helpers → `data_utils.py`
- [x] Create `model_utils.py` for model/tokenizer loading

### Phase 2 (In Progress)
- [ ] Refactor `train_medusa_lfm2_heads.py` to use new modules
- [ ] Extract `MedusaGenEvalCallback` → `eval_callback.py`
- [ ] Move `MedusaTrainer` → `trainer.py` (if not already separate)
- [ ] Clean up imports in main script

### Phase 3 (Future)
- [ ] Add type hints to all functions (`from typing import ...`)
- [ ] Add comprehensive docstrings (NumPy style)
- [ ] Unit tests for data loading, model setup
- [ ] Integration test: end-to-end training smoke test
- [ ] Fix Medusa importability (setup.py or wrapper)
- [ ] Add CLI arg parser for Config (use `dataclass` with argparse)

---

## 🎓 Usage After Refactoring

### Simple training:
```bash
python scripts/train_medusa_lfm2_heads.py \
  --model_name_or_path ./models/LFM2-2.6B \
  --output_dir ./checkpoints/run1 \
  --medusa_choices_preset standard \
  --posterior_threshold 0.02 \
  --learning_rate 2e-4
```

### Custom config file:
```bash
# Create config.yaml (future enhancement)
python scripts/train_medusa_lfm2_heads.py --config config.yaml
```

---

## 💡 Key Principles

1. **Separation of Concerns**: Each module has one responsibility
2. **Testability**: Functions take dataclass inputs, return dicts/dataclasses
3. **Reusability**: Modules used by training, evaluation, and analysis scripts
4. **Clarity**: Config values are explicit, not scattered
5. **Extensibility**: Adding new eval metrics or loss variants is easy

---

## 📝 Next Action

**You are here:** Phase 1 complete (config + data + model modules created)

**Next:** Refactor main training script to use these modules (Phase 2A)

Would you like me to proceed with Phase 2A (rewriting `train_medusa_lfm2_heads.py`)?
