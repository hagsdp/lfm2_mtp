# Medusa Speculative Decoding: Expected vs Actual Behavior

## Expected Behavior (Correct Implementation)

```
BASELINE (Pure Greedy):
└─ Position 0: "The" (base model)
└─ Position 1: "proposed" (base model)
└─ Position 2: "separate" (base model - greedy choice from logits)
└─ Position 3: "science" (base model)
   ... continues with base model

MEDUSA (Speculative with Fallback):
└─ Position 0: "The"
   └─ Medusa proposes: ["separate", "system", ...]
   └─ Tree decoding verifies: base model predicts "separate" ✓
   └─ ACCEPT: "separate"
└─ Position 1: "proposed"
   └─ Medusa proposes: ["science", "something", ...]
   └─ Tree decoding verifies: base model predicts "science" ✓
   └─ ACCEPT: "science"
└─ Position 2: "separate"
   └─ Medusa proposes: ["tracks", "system", ...]
   └─ Tree decoding verifies: base model predicts "separate"... checking...
   └─ REJECT: Candidates don't match ✗
   └─ FALLBACK: Use base model's "separate" instead
└─ Position 3: "science" (base model)
   ... continues identically to baseline

RESULT: ✓ OUTPUTS IDENTICAL
        ✓ Speedup from accepted tokens at positions 0-1
        ✓ Graceful fallback when candidates rejected
        ✓ No output divergence
```

## Actual Behavior (Current Implementation - BUG)

```
BASELINE (Pure Greedy):
└─ Pos 0: "The"
└─ Pos 1: "proposed"
└─ Pos 2: "separate"
└─ Pos 3: "science"
└─ Pos 4: "tracks"
   ...

MEDUSA (Speculative WITHOUT Fallback):
└─ Position 0: "The"
   └─ Medusa proposes: ["separate", "tracking", ...]
   └─ Tree decoding: base predicts "separate" ✓
   └─ ACCEPT: "separate"
└─ Position 1: "proposed"
   └─ Medusa proposes: ["science", "something", ...]
   └─ Tree decoding: base predicts "science" ✓
   └─ ACCEPT: "science"
└─ Position 2: "separate" 
   └─ Medusa proposes: ["tracks", "system", ...]
   └─ Tree decoding: base predicts "separate"... checking...
   └─ REJECT: No match! ✗
   └─ ❌ BUG: Still accepts first candidate "tracks" anyway!
   └─ (Code line: accepted = candidates[best_candidate, :accepted_now])
└─ Position 3: "–divided" (different from baseline "science"!)
   └─ Now in DIFFERENT context, everything diverges
└─ Pos 4: "into" (vs "tracks")
   ...

RESULT: ✗ OUTPUTS DIVERGE
        ✓ Speedup exists (from accepted positions 0-1)
        ✗ Output correctness violated
        ✗ No fallback mechanism
```

## The Code That Should Have Fallback

**Current code (MISSING FALLBACK):**

```python
# File: third_party/Medusa/medusa/model/medusa_model_new.py
# Lines: ~485-495

best_candidate, accept_length = evaluate_posterior(...)

steps += 1
accepted_now = int(accept_length + 1)

# ...

if accept_length == 0:
    rejected_steps += 1
    # ❌ NO FALLBACK CODE HERE!

# BUG: Unconditionally appends candidates
accepted = candidates[best_candidate, :accepted_now]
input_ids = torch.cat([input_ids, accepted.unsqueeze(0)], dim=-1)
```

**Should be (WITH FALLBACK):**

```python
best_candidate, accept_length = evaluate_posterior(...)

steps += 1
accepted_now = int(accept_length + 1)

# ...

if accept_length == 0:
    rejected_steps += 1
    # ✓ FALLBACK: Get base model's greedy token
    base_logits = logits_tree[0, 0, :]  # Base model's last token logits
    base_greedy = torch.argmax(base_logits, dim=-1).unsqueeze(0)
    accepted = base_greedy
else:
    # Normal: use accepted candidate tokens
    accepted = candidates[best_candidate, :accepted_now]

input_ids = torch.cat([input_ids, accepted.unsqueeze(0)], dim=-1)
```

## Key Insight: Training vs Inference

This bug explains the entire 8x discrepancy:

```
TRAINING PHASE:
└─ Measuring: "How often does medusa head predict next token?"
└─ Ground truth: Dataset tokens
└─ Context: Forward pass on clean training data
└─ Measured accuracy: 40-50% ✓

INFERENCE PHASE (current buggy version):
└─ What happens: Medusa fails to predict candidate
└─ What code does: Uses candidate anyway (no fallback!)
└─ Result: Sequence diverges from dataset
└─ Context: Now in WRONG distribution (tree-selected, not dataset)
└─ Measured accuracy: 5% ✓ (expected - different distribution!)

INFERENCE PHASE (if fixed with fallback):
└─ What happens: Medusa fails to predict candidate
└─ What code does: Falls back to base model
└─ Result: Sequence matches baseline exactly
└─ Context: Base model's greedy path
└─ Measured accuracy: 40-50% ✓ (same as training!)
```

## Why the Speedup Still Works (Despite Bug)

The speedup exists because:
- Positions 0-1: Medusa proposals are accepted (38% of the time)
- This gives real acceleration
- The bug only kicks in when acceptance fails
- But the speedup measurement counts both accepted AND rejected paths
- Result: 1.27x measured even with incorrect rejected handling

## Hypothesis Summary

| Aspect | Before Fix | After Fallback Fix |
|--------|-----------|-------------------|
| Output divergence | Complete | None |
| Training accuracy | 40-50% | 40-50% |
| Inference accuracy | 5% | 40-50% |
| Speedup | 1.27x | ~1.27x (maybe slightly lower) |
| Correctness | ✗ Wrong | ✓ Correct |
| Generation quality | ⚠️ Unknown | ✓ Matches baseline |

**If this hypothesis is correct, fixing the fallback would:**
- ✓ Make outputs identical
- ✓ Fix the 8x accuracy discrepancy  
- ✓ Maintain the speedup
- ✓ Ensure correctness of generation
