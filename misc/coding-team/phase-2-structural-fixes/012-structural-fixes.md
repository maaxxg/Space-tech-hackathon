# Task 012 — Remaining Structural Fixes (Bundle)

**Phase:** 2 — Structural fixes  
**Priority:** Medium. These are small independent changes. Bundle for efficiency.  
**Depends on:** Task 011 complete and approved (lag-of-mask baseline established)  
**Blocks:** Task 013 (Phase 2 re-baseline)  
**Agents:** @developer implements; @ml-reviewer and @data-validator review in parallel

---

## Context

After Task 011 adds lag-of-mask inputs, five smaller structural fixes remain. All are listed in Known Issues (CLAUDE.md) and the Phase 2 plan. None is load-bearing for the decision rule individually — the Phase 2 gate is the full re-baseline in Task 013.

These fixes are bundled into one task because they are small, independent, and each evaluation would require a full training run. Apply all five, run 5 seeds, compare to the Task 011 3-seed run. If any individual fix appears to have caused a regression, bisect.

Baseline for comparison: **Task 011 3-seed result** (post-lag-of-mask, pre-these-fixes). Report both the Task-011 baseline and the Task-012 result in the same table.

All changes are in `scripts/task010_train.py`. The same changes must be reflected in `notebooks/03_model.ipynb`.

---

## Fix 1: Unidirectional LSTM

**Known Issue #5.** The BiLSTM sees future timesteps during training; at inference, only past context is available. This is a train/test mismatch.

**Change in `LSTMEncoder`:**
```python
# Before
self.lstm = nn.LSTM(input_size, hidden, num_layers=1,
                    batch_first=True, bidirectional=True)
self.out_dim = hidden * 2

# After
self.lstm = nn.LSTM(input_size, hidden, num_layers=1,
                    batch_first=True, bidirectional=False)
self.out_dim = hidden
```

`PolarDecoder` takes `ctx_dim=self.encoder.out_dim`, which will now be 128 instead of 256. The MLP inside PolarDecoder will automatically adjust since it uses `ctx_dim` as its first linear input size.

Verify parameter count drops accordingly (encoder: roughly halved; PolarDecoder first layer: halved input).

---

## Fix 2: Drop spatial augmentation

**Known Issue #6.** H-flip / V-flip / rot on labels while polar decoder has a fixed centre is contradictory signal. The augmentation corrupts the directional prior baked into the polar decoder.

**Change:**
```python
# Before
AUGMENTATIONS = [
    lambda x: x,
    lambda x: torch.flip(x, dims=[-1]),
    lambda x: torch.flip(x, dims=[-2]),
    lambda x: torch.rot90(x, 1, [-2, -1]),
    lambda x: torch.rot90(x, 2, [-2, -1]),
]

# After
AUGMENTATIONS = [lambda x: x]  # identity only — no spatial augmentation
```

Also remove the outer `for _ in AUGMENTATIONS:` training loop that iterates augmentations. Replace with a single batch pass per epoch (the loop was effectively a 5× augmentation multiplier; without it, effective epoch length drops by 5×). Adjust `N_EPOCHS` or `PATIENCE` upward if early stopping fires too aggressively — but first try without adjustment and see if training converges.

**Alternative if results regress:** Check whether the augmentation loop was also serving as a cheap data-multiplier that compensated for the tiny dataset. If Cat-A IoU drops significantly vs Task 011 after removing augmentation, flag and keep augmentation off (the corrupted directional signal is worse than the data scarcity benefit).

---

## Fix 3: Reduce label smoothing

**Plan.md known issue.** `SMOOTH_SIGMA = 0.5` applies Gaussian smoothing to binary labels before training. This diffuses sharp boundaries and fights the boundary-weighted focal loss.

**Change:**
```python
SMOOTH_SIGMA = 0.2   # was 0.5
```

No other changes needed — `smooth_labels()` uses this constant.

---

## Fix 4: Checkpoint selection by val_IoU

**Known Issue #10 (Phase 0 carry-forward).** Best val_loss checkpoint may not be best val_IoU checkpoint. Small change: track best val_IoU and save that checkpoint instead of best val_loss checkpoint.

**Change in `train_deep`:**
```python
# Before
best_val, best_state, no_improve = float("inf"), None, 0
...
if val_loss.item() < best_val:
    best_val   = val_loss.item()
    best_state = {k: v.clone() for k, v in model.state_dict().items()}
    no_improve = 0
else:
    no_improve += 1
scheduler.step(val_loss)

# After
best_val_loss = float("inf")
best_val_iou, best_state, no_improve = 0.0, None, 0
...
scheduler.step(val_loss)  # scheduler still uses val_loss (stable signal)
if ep_val_iou > best_val_iou:
    best_val_iou = ep_val_iou
    best_state   = {k: v.clone() for k, v in model.state_dict().items()}
    no_improve   = 0
else:
    no_improve += 1
```

Also record `checkpoint_criterion: "val_iou"` in run_config.json (was implicitly val_loss).

---

## Fix 5: Monotonicity loss

**Plan.md.** Urban pixels rarely de-urbanize. Penalise predicted decrease from one year to the next.

**Add constant and loss term:**
```python
MONO_WEIGHT = 0.1
```

In the training loop, after computing `pred` for year `t`, compute the prediction for year `t-1` and penalise:

```python
# After main loss computation:
with torch.no_grad():
    prev_feat_b, _, _, _ = make_batch(
        [max(0, t - 1) for t in TRAIN_IDX], ...)
    prev_pred = model(prev_feat_b, priors_t, prev_lag_masks_b)

mono_loss = torch.relu(prev_pred - pred).mean()
loss = loss + MONO_WEIGHT * mono_loss
```

Note: `prev_pred` is already computed in the existing delta-prediction code — reuse it rather than computing twice.

Record `mono_weight: 0.1` in run_config.json.

---

## Fix 6: Area constraint loss

**Plan.md.** MSE between predicted total urban area and observed total urban area. Prevents pathological solutions where the model over- or under-predicts global urban extent.

```python
AREA_WEIGHT = 0.5
```

In the training loop:

```python
pred_area  = pred.sum(dim=(-2, -1))      # [B] predicted urban cell count
label_area = label_b.sum(dim=(-2, -1))   # [B] ground-truth urban cell count
area_loss  = ((pred_area - label_area) / (label_area + 1)).pow(2).mean()
loss = loss + AREA_WEIGHT * area_loss
```

The `+ 1` denominator guards against division by zero on hypothetical empty-label years (shouldn't happen in practice on Paris data, but defensive).

Record `area_weight: 0.5` in run_config.json.

---

## Training Diagnostics (required)

The Phase 1 deep model converged to a high-recall trivial solution (recall ≈ 1.0, IoU ≈ 0.75 across all 5 seeds). Phase 2's area-constraint and monotonicity losses are intended to break this attractor. We need to verify they actually fire and that the model leaves the trivial basin — IoU alone is not sufficient evidence.

**Required: per-epoch diagnostic CSV** written to `runs/phase-2-fixes/seeds/{seed}/training_diagnostics.csv` with columns:

| epoch | train_loss | focal_loss | mono_loss | area_loss | val_loss | val_iou | val_recall | val_precision | pred_area_mean | label_area_mean |
|-------|-----------|-----------|-----------|-----------|---------|---------|-----------|--------------|---------------|----------------|

- `focal_loss`, `mono_loss`, `area_loss`: individual loss component values (before weighting) at each epoch, so the reviewer can see whether the area loss is contributing meaningfully (if it's near zero every epoch, the model never leaves the trivial basin)
- `pred_area_mean`, `label_area_mean`: mean predicted total urban cell count vs ground-truth, averaged over the training batch at each epoch. If `pred_area_mean ≈ label_area_mean` from epoch 1, the area loss is not driving any change. If it starts high (model over-predicts) and converges, the loss is working.
- `val_recall`, `val_precision`: separate recall and precision on the val set at each epoch (not just IoU), so we can see when/if recall drops from ≈ 1.0.

**Required: per-val-year IoU diagnostic** at final checkpoint, written to `runs/phase-2-fixes/seeds/{seed}/val_year_diagnostics.json`:

```json
{
  "per_val_year": {
    "2015": {"iou": ..., "recall": ..., "precision": ..., "pred_area": ..., "label_area": ...},
    "2016": {...},
    ...
    "2026": {...}
  },
  "2026_note": "SAR-canonical year — LR has no interpolation crutch here; this is the cleanest LR vs deep comparison"
}
```

The 2026 result is singled out because the LR=1.000 on Cat-A is a measurement artefact (interpolation identity). On 2026 SAR-canonical data, LR has no such crutch (LR 2026 IoU was 0.316 in Phase 1). The 2026 comparison is the cleanest signal of actual model quality.

---

## Verification: 5-seed comparison

Run 5 seeds (0–4) on the fully-updated script (Task 011 + all Task 012 fixes). Compare to Task 011 3-seed result:

| Metric | Phase 1 (no lag, no fixes) | Task 011 (lag only) | Task 012 (all fixes) |
|--------|--------------------------|--------------------|---------------------|
| Cat-A IoU mean ± std | 0.752 ± 0.000 | (from T011 run) | (report here) |
| Cat-B IoU mean (2026) | 0.309 | (from T011 run) | (report here) |
| ECE | 0.122 | (from T011 run) | (report here) |
| Brier | 0.176 | (from T011 run) | (report here) |
| Recall mean (all val years) | ≈ 1.000 | (from T011 run) | (report here) |
| Precision mean (all val years) | ≈ 0.752 | (from T011 run) | (report here) |
| Early-stop epoch (mean) | ~reported | (from T011 run) | (report here) |
| area_loss magnitude at convergence | N/A | N/A | (report here) |

**If Cat-A IoU drops vs Task 011 baseline:** this is not automatically a regression. If recall simultaneously drops from ≈ 1.0 and precision rises, the model is leaving the trivial basin. A lower IoU with lower recall + higher precision is an improved model. Surface this explicitly in the comparison — do not report it as "Task 012 hurt performance" without the recall/precision context.

Write results to `runs/phase-2-fixes/task012_comparison.json`. Do not overwrite the Phase 1 results directory.

---

## Acceptance Criteria

1. **Fix 1 (unidirectional LSTM):** `LSTMEncoder.lstm.bidirectional = False`, `out_dim = 128`. Model parameter count decreases vs Task 011.
2. **Fix 2 (no augmentation):** `AUGMENTATIONS` has exactly one element (identity). No `torch.flip` or `torch.rot90` in the training path.
3. **Fix 3 (label smoothing):** `SMOOTH_SIGMA = 0.2`. Verified by inspecting the constant in the script.
4. **Fix 4 (checkpoint by val_IoU):** `run_config.json` records `"checkpoint_criterion": "val_iou"`. `best_val_iou` is tracked and used for `best_state` selection.
5. **Fix 5 (monotonicity loss):** `mono_weight: 0.1` in run_config. Loss includes the monotonicity term at each training step.
6. **Fix 6 (area loss):** `area_weight: 0.5` in run_config. Loss includes area MSE term.
7. **5-seed run completes** without errors. All 5 seeds produce `metrics.json` under `runs/phase-2-fixes/seeds/{0..4}/`.
8. **Cat-A IoU ≥ Task 011 result minus 0.02.** (Fixes should not significantly hurt — if Cat-A drops more than 0.02 vs Task 011, flag and bisect before proceeding to Task 013.)
9. **ECE ≤ Phase 1 ECE (0.122).** Calibration should not regress.
10. **`notebooks/03_model.ipynb` updated** to reflect all architecture changes. Restart-and-run-all works.
11. **`task012_comparison.json`** written to `runs/phase-2-fixes/` with all 5 seed results and the comparison table.
12. **Per-epoch diagnostic CSV** written for each seed at `runs/phase-2-fixes/seeds/{seed}/training_diagnostics.csv` with focal_loss, mono_loss, area_loss, val_recall, val_precision, pred_area_mean, label_area_mean per epoch.
13. **Per-val-year diagnostic JSON** written for each seed at `runs/phase-2-fixes/seeds/{seed}/val_year_diagnostics.json` including pred_area and label_area per year.
14. **`area_loss` was non-trivial** — at least some training epochs must show `area_loss > 0.001`. If area_loss ≈ 0 throughout training, flag: the trivial basin may not have been exited.
15. **Recall ≠ 1.0** for at least one val year subset at the final checkpoint. If recall is still ≈ 1.0 everywhere, flag as a blocker for Task 013.

---

## What NOT to do

- Do not tune MONO_WEIGHT or AREA_WEIGHT based on val metrics — use the values specified. Architect changes constants between phases.
- Do not reintroduce spatial augmentation. If training is unstable without it, report that finding rather than silently re-enabling augmentation.
- Do not apply any of these fixes to the LR baseline — LR is the reference; it does not change in Phase 2.
- Do not overwrite `runs/phase-1-realdata/`. All Phase 2 output goes to `runs/phase-2-fixes/`.
