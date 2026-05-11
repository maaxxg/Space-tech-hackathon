# Task 011 — Lag-of-Mask Spatial Inputs

**Phase:** 2 — Structural fixes  
**Priority:** Highest. This is the single fix most likely to close the Phase 1 deep-vs-LR gap.  
**Depends on:** Task 010 (Phase 1 re-baseline complete, real data in place)  
**Blocks:** Task 012 (remaining structural fixes run against the post-lag-mask baseline)  
**Agents:** @developer implements; @ml-reviewer and @data-validator review in parallel

---

## Context

Phase 1 outcome: deep model Cat-A IoU 0.752 vs LR 1.000. The gap is expected: LR has per-pixel `urban_{t-1, t-2, t-3}` as features; the deep model has none of these. The deep model converges to predicting nearly all pixels as urban (recall ≈ 1.0, IoU ≈ 0.75) — a high-recall trivial solution that is stable across seeds precisely because lag information is absent. Adding lag-of-mask is the highest-priority fix.

The asymmetry is documented in `runs/phase-1-realdata/results.md` (Section 6 and the LR=1.000 caveat block in Section 4). The specific architecture that needs changing is in `scripts/task010_train.py`, which is the canonical training script going forward (also reflected in the model notebooks).

---

## Objective

Add `urban_{t-1}`, `urban_{t-2}`, `urban_{t-3}` as three additional spatial input channels to the `CNNRefinement` stage. Verify with a 3-seed comparison that this breaks the high-recall collapse and improves Cat-A IoU.

---

## Implementation

### 1. Data: Lag mask extraction

The binary urban stack is `paris_urban_stack.npy` — shape `[52, 256, 256]`, uint8. Already loaded in the script as `urban_stack`.

For each training/val year `t`, the lag masks are:
```python
lag1 = urban_stack[max(0, t-1)]   # [H, W] uint8
lag2 = urban_stack[max(0, t-2)]   # [H, W] uint8
lag3 = urban_stack[max(0, t-3)]   # [H, W] uint8
```

Stack to `[3, H, W]` float32 in `[0, 1]`. No smoothing — these are spatial binary channels, not training targets.

Edge case: for `t=0`, `t=1`, `t=2` (earliest training years), `max(0, t-k)` clamps to the same year. The model will see identical channels. This is acceptable and matches what LR's lag-3 start at year 3 does (LR simply excludes years t<3 from training, which is also a valid option — architect preference: keep all training years, use clamped lags, so training coverage stays maximal).

**Temporal boundary at val time:** Use actual ground-truth masks (teacher forcing). For val year 2015 (t=40): lags are years 2014, 2013, 2012 — all training years. For val year 2016 (t=41): lags are years 2015, 2014, 2013 — 2015 is a val year but is strictly before 2016. No future information used. This is the same protocol LR uses.

Add a temporal boundary assert for lag masks:
```python
assert ALL_YEARS[max(0, t-1)] < ALL_YEARS[t]
assert ALL_YEARS[max(0, t-2)] < ALL_YEARS[t]
assert ALL_YEARS[max(0, t-3)] < ALL_YEARS[t]
```

### 2. `make_batch` changes

Current signature: `make_batch(indices, features_t, labels_t, bweights_t, aug_rng, augment=False, val_inference=False)`

Add parameter `urban_stack_t` (the [T, H, W] float32 stack on device).

Add to the per-sample loop:
```python
lag1 = urban_stack_t[max(0, t-1)]  # [H, W]
lag2 = urban_stack_t[max(0, t-2)]
lag3 = urban_stack_t[max(0, t-3)]
lag_stack = torch.stack([lag1, lag2, lag3], dim=0)  # [3, H, W]

if augment:
    # Apply same aug_fn to lag channels
    aug_fn_for_spatial = AUGMENTATIONS[aug_rng.integers(len(AUGMENTATIONS))]
    lag_stack = aug_fn_for_spatial(lag_stack)  # [3, H, W]
    # Note: existing aug_fn for lab/bw must use the same choice; refactor to draw aug_fn
    #       once per sample and apply to lab, prev_lab, bw, and lag_stack identically.
```

Return signature becomes: `padded, torch.stack(labs), torch.stack(prev_labs), torch.stack(bws), torch.stack(lag_stacks)`

**Important augmentation refactor**: currently the aug function is drawn once per sample with `aug_rng.integers(len(AUGMENTATIONS))`. The same draw must apply to `lab`, `prev_lab`, `bw`, and the new `lag_stack`. Confirm they share the same random draw (currently `lab` and `prev_lab` do share it; make sure `lag_stack` is included in the same draw).

### 3. `CNNRefinement` changes

Current:
```python
class CNNRefinement(nn.Module):
    def __init__(self, n_priors=N_PRIORS):
        super().__init__()
        in_ch = 1 + n_priors  # polar map + static priors
        ...
    def forward(self, prob_map, priors):
        x = torch.cat([prob_map.unsqueeze(1), p], dim=1)
        ...
```

New:
```python
class CNNRefinement(nn.Module):
    def __init__(self, n_priors=N_PRIORS, n_lag=3):
        super().__init__()
        in_ch = 1 + n_priors + n_lag  # polar map + static priors + lag masks
        ...
    def forward(self, prob_map, priors, lag_masks):
        # lag_masks: [B, 3, H, W] float32
        p = priors.unsqueeze(0).expand(batch, -1, -1, -1)
        x = torch.cat([prob_map.unsqueeze(1), p, lag_masks], dim=1)
        ...
```

### 4. `CityExpansionModel` changes

```python
def forward(self, feat_seq, priors, lag_masks):
    ctx      = self.encoder(feat_seq)
    prob_map = self.decoder(ctx)
    return self.refine(prob_map, priors, lag_masks)
```

### 5. Update all call sites

Every `model(feat_b, priors_t)` call becomes `model(feat_b, priors_t, lag_masks_b)`.

Affected locations: training loop (`train_deep`), validation loop within `train_deep`, `evaluate_deep`, `get_deep_predictions`. Search for `model(feat_b` to find all of them.

### 6. Run config update

Add to run_config recording:
```json
"lag_of_mask": {
    "n_lag_channels": 3,
    "lags": [1, 2, 3],
    "protocol": "teacher-forcing (actual masks at val time)"
}
```

### 7. Verification run

Run 3 seeds (0, 1, 2) on the updated script. Compare:

| Metric | Phase 1 (no lag) | Post-Task-011 (lag-1/2/3) |
|--------|------------------|--------------------------|
| Cat-A IoU mean | 0.752 | ≥ 0.800 (soft target) |
| Recall (mean over val years) | ≈ 1.000 | < 0.980 (model predicts growth, not full mask) |
| Precision (mean over val years) | ≈ 0.752 | > 0.800 |

The recall drop + precision rise together indicate the model is now learning to predict new urbanisation rather than recapitulating the full urban mask. If recall stays ≈ 1.0 after adding lag masks, report this explicitly — it would indicate the architecture cannot exploit the lag signal.

---

## Acceptance Criteria

1. `CNNRefinement.__init__` has `in_ch = 1 + N_PRIORS + 3 = 11`. Model parameter count increases by `(11 - 8) * 16 * 3 * 3 = 432` parameters in the first conv layer.
2. `make_batch` returns lag masks as a 5th return value `[B, 3, H, W]` float32.
3. Augmentation: lag masks receive the same spatial transform as the label in the same sample — verified by inspection or test.
4. Temporal boundary assert passes for all val years with lag masks (no assert fires).
5. 3-seed verification run completes without error.
6. Post-lag Cat-A IoU > 0.752 (Phase 1 baseline) — if not, surface immediately; do not proceed to Task 012 without architect guidance.
7. Mean recall across val years < 0.990 (high-recall collapse broken) — if recall is still ≈ 1.0, report as a blocker.
8. `run_config.json` records `lag_of_mask` field.
9. Notebook `03_model.ipynb` updated to match script changes (same architecture, same forward signature).
10. Restart-and-run-all on `03_model.ipynb` works.

---

## What NOT to do

- Do not add lag masks to the LSTM encoder input — they are spatial and belong in the CNN refinement stage.
- Do not apply Gaussian smoothing to lag masks — they are spatial binary inputs, not training targets.
- Do not change the temporal boundary logic for feature sequences. Only lag masks are new here.
- Do not run 5 seeds for this verification — 3 is sufficient to confirm improvement direction before Task 012 fixes pile on.
- Do not retrain from scratch with a different architecture. Isolated change only.
