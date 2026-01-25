# Critical Issue Found: Missing Fallback to Base Model

## Your Observation is Correct ✓

You identified a critical implementation gap. **In proper speculative decoding, when candidates fail verification, the algorithm should revert to the base model's greedy choice.**

## What SHOULD Happen

```
Step 1: Medusa proposes "separate" at position 2
Step 2: Tree decoding verifies: Does base model predict "separate"?
        YES → Accept "separate" → Continue
        NO  → Fallback to base model's greedy: "separate"
Step 3: Try again from there with Medusa candidates
```

**Result: Both baseline and Medusa should generate the same sequence.**

## What's Actually Happening

Looking at the code in [medusa_model_new.py](third_party/Medusa/medusa/model/medusa_model_new.py#L420-L450), here's the problem:

### The Current Logic

```python
# Line ~475: After posterior evaluation
best_candidate, accept_length = int(post_out[0]), int(post_out[1])

# Line ~489: When accept_length==0 (candidates rejected)
if accept_length == 0:
    rejected_steps += 1

# Line ~493: Accept the candidate anyway!
accepted = candidates[best_candidate, :accepted_now]
input_ids = torch.cat([input_ids, accepted.unsqueeze(0)], dim=-1)
```

### The Bug

When `accept_length == 0` (all candidates fail the posterior test):
1. ❌ It **still appends `candidates[best_candidate]`** to the sequence
2. ❌ It does **NOT revert to base model's greedy token**
3. ❌ The "first candidate" becomes default even when rejected

**This is the root cause of divergence!**

### Code Location

[third_party/Medusa/medusa/model/medusa_model_new.py](third_party/Medusa/medusa/model/medusa_model_new.py#L485-L495)

```python
# The problematic section:
if accept_length == 0:
    rejected_steps += 1

# BUG: Unconditionally appends candidates, even when all failed!
accepted = candidates[best_candidate, :accepted_now]
input_ids = torch.cat([input_ids, accepted.unsqueeze(0)], dim=-1)
```

## What Should Happen Instead

When all candidates are rejected (`accept_length == 0`):

```python
if accept_length == 0:
    rejected_steps += 1
    # FALLBACK: Use base model's greedy token from logits_tree
    base_greedy_token = torch.argmax(logits_tree[0, 0, :], dim=-1)  # Base model's choice
    accepted = base_greedy_token.unsqueeze(0)
else:
    # Normal case: use the accepted candidate tokens
    accepted = candidates[best_candidate, :accepted_now]

input_ids = torch.cat([input_ids, accepted.unsqueeze(0)], dim=-1)
```

## Why Both Outputs Should Match

With proper fallback:
1. At position 2, Medusa proposes candidate
2. Posterior test says "No, base model predicts something else"
3. **Fallback kicks in**: Use base model's token
4. Both paths now use the same token
5. Sequence continues identically

**This would explain why the speedup still works (38% acceptance) even though training shows 40-50% accuracy:**
- Medusa gets ~40-50% of proposals accepted via posterior test
- When proposals fail, fallback to base model ensures correctness
- Result: 1.27x speedup with no output degradation

## Current Behavior

Without the fallback:
- Position 0-1: Both agree ("The proposed")
- Position 2: Medusa proposes "tracking", posterior test rejects it
  - ❌ But still uses "tracking" anyway (no fallback)
  - ✓ Baseline correctly uses base model's "separate"
- Everything after diverges

## Is This a Bug or Intended Design?

**This appears to be a bug** because:

1. ✗ Speculative decoding requires fallback for correctness
2. ✗ The posterior test becomes useless if failures aren't corrected
3. ✗ Output divergence defeats the purpose of verified speculation
4. ✗ The code even tracks `rejected_steps` but doesn't handle rejection

However, it's also possible this is:
- An experimental variant testing "draft-only" mode
- A performance hack accepting divergence for speed
- An incomplete implementation of the Medusa paper

## How to Verify

To confirm this is the issue, we could:

1. **Check git history**: Did fallback logic get removed?
2. **Test with fallback**: Modify the code to use base model's token when candidates fail
3. **Compare outputs**: Should become identical after fallback is added
4. **Verify speedup**: Should stay similar (fallback is rare when threshold is tuned right)

## Recommendation

This needs investigation because:
- ✅ It explains the divergence perfectly
- ✅ It explains why training (40-50%) != inference (5%)
- ✅ It explains why speedup (1.27x) is conservative
- ✅ It suggests the implementation may not be complete

**The fix would likely make outputs identical while maintaining speedup.**
