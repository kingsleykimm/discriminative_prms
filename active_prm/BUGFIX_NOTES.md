# Bug Fixes: bestofn.py / evaluator.py / prm_worker.py Pipeline

## Bug 1 (Critical): Element-wise zero filtering in `make_step_rewards` — causes index errors and silent data corruption

**File:** `prm_modelling/prm_worker.py` — `make_step_rewards()` and `get_positive_probs()`

**The problem:**

The old code extracted per-step probabilities using element-wise boolean indexing:

```python
sample = probabilities[i]                              # (seq_len, num_labels=3)
positive_probs = sample[sample != 0].view(-1, num_labels)  # BROKEN
```

`sample` is a 2D tensor `(seq_len, 3)`. The mask `sample != 0` is also `(seq_len, 3)` — a per-element mask. Applying it with `sample[sample != 0]` selects **individual scalar elements** that are non-zero and returns a **flattened 1D tensor**. Then `.view(-1, 3)` reshapes back.

This only works if, for every step position, **all 3** softmax outputs are non-zero. After `F.softmax` in bfloat16, a very negative logit can produce an output that rounds to exactly `0.0`. When this happens:

- One element is dropped from a step row
- The total non-zero count becomes non-divisible by 3
- `.view(-1, 3)` either **crashes** (`RuntimeError: shape is invalid for input of size N`) or silently **misaligns** the data (wrong probabilities paired with wrong steps)

This misalignment propagates into the saved pickle: the number of valid step entries in `probs[i]` no longer matches `model_answer.count("<extra_0>")` in the evaluator, leading to wrong scores or index errors.

**The fix:**

Use the `token_masks` directly for **row-level** masking:

```python
mask = token_masks[i].bool()          # (seq_len,) — one bool per position
positive_probs = probabilities[i][mask]  # (num_steps, num_labels) — row selection
```

This selects entire rows where the `<extra_0>` token was found, regardless of individual probability values. It cannot be affected by bfloat16 precision.

---

## Bug 2 (Critical): `split_between_processes` padding causes extra duplicate items

**File:** `prm_modelling/prm_worker.py` — `processed_generate()` and `generate()`

**The problem:**

Accelerate's `split_between_processes` pads the input data by duplicating the last elements when the batch isn't evenly divisible by the number of GPUs. After `gather_object`, the duplicates are included in the results.

**Concrete example (from the actual error):** 962 inputs, 4 GPUs, batch_size=64:
- Batches 0-14: 15 x 64 = 960 items, splits evenly (16 per GPU) — no padding
- Batch 15: 2 items, must be split across 4 GPUs
  - `split_between_processes` pads [item0, item1] → [item0, item1, item1, item1] (1 per GPU)
  - After `gather_object`: 4 results instead of 2
- **Total: 960 + 4 = 964 instead of 962**

This only manifests when `num_inputs % (batch_size * num_gpus) != 0` AND the remainder < `num_gpus`. The 1.5B model didn't hit this because it likely ran on fewer GPUs or a different batch size that divided evenly.

The extra items are duplicates with valid probabilities, so they don't crash — they silently corrupt the data by misaligning probs with model_answers for all subsequent entries in the pickle file.

**The fix:**

Trim gathered results to the original batch size in both `generate` and `processed_generate`:

```python
# In generate():
total_outputs += batch_logits[:len(batch)]

# In processed_generate():
return total_outputs[:len(prompts)]
```

Also kept the defensive assertions in `bestofn.py` and `evaluator.py` to catch any future mismatches.

---

## Bug 2b: Defensive assertions for length mismatches

**Files:** `bestofn.py`, `evaluator.py`

Added assertions to catch probs/model_answers length mismatches early with clear error messages, rather than failing deep in the scoring loop with a cryptic index error.

---

## Bug 3: Removed unused `calculate_score` from `bestofn.py` — had double-softmax bug

**File:** `bestofn.py`

**The problem:**

`bestofn.py` had its own `calculate_score` function (now removed) that applied `torch.softmax(unpad_probs, dim=-1)` on line 69. The stored `probs` already have softmax applied inside `make_step_rewards` (line 73 of `prm_worker.py`). If this function were ever called on the stored data, it would apply softmax **twice**, squashing the probability distribution and destroying the discriminative signal between good and bad steps.

The evaluator's `calculate_score` correctly treats the values as already-softmaxed probabilities.

**The fix:**

Deleted the entire unused `calculate_score` function from `bestofn.py` to prevent accidental use. The canonical scoring logic lives in `evaluator.py`.

---

## Notes on degraded best-of-n performance

Beyond the bugs above, the element-wise filtering (Bug 1) is the most likely cause of degraded performance even when it doesn't crash. When the `.view(-1, 3)` silently succeeds with misaligned data (e.g., one row loses an element and the next row's first element fills in), the resulting probabilities are garbage — wrong values assigned to wrong steps. The PRM score then has no correlation with actual step quality, making best-of-n selection no better than random.

After the row-level masking fix, each step's probabilities are guaranteed to be correctly aligned regardless of bfloat16 precision edge cases.
