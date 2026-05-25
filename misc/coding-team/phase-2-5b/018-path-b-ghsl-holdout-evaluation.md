# Task 018 — Path B: GHSL-Holdout Evaluation

## Context

Phase 2.5b diagnosed that the 2026 val label (SAR-derived) is not a learnable target
from GHSL training data — 0.316 is the inter-sensor agreement coefficient, not a model
quality ceiling. Path B was selected: reframe the project as a GHSL-space forecast and
evaluate against held-out native GHSL epochs rather than against a cross-sensor label.

This task implements Path B. It is a full re-evaluation of all three Phase 2.5
architectures (polar+LSTM, U-Net+FiLM, CA) under the corrected evaluation design.

## Goal

Establish the first honest baseline: can any of the three architectures beat persistence
on held-out native GHSL epochs? If yes, which architecture leads? This is the new Phase 3
gate — replace the discredited 2026 Cat-B primary metric.

## Evaluation design — three-fold cross-validation on native GHSL epochs

GHS-BUILT-S R2023A has native epochs at 1975, 1980, 1985, 1990, 1995, 2000, 2005, 2010,
2015, 2020. The 2025 frame in the stack is GHSL-forward-extrapolated and is treated as a
synthetic native epoch (consistent with Cat-A classification in prior tasks). Ten usable
native epochs total.

Run three holdout folds:

| Fold | Held-out epoch | Train native epochs | Interpolated years in train |
|------|---------------|---------------------|-----------------------------|
| A    | 2015          | 1975,1980,1985,1990,1995,2000,2005,2010,2020,2025 (9) | all between train epochs    |
| B    | 2020          | 1975,1980,1985,1990,1995,2000,2005,2010,2015,2025 (9) | all between train epochs    |
| C    | 2025          | 1975,1980,1985,1990,1995,2000,2005,2010,2015,2020 (9) | all between train epochs    |

**Train set for each fold:** all GHSL-canonical years (interpolated + native) up to and
excluding the held-out epoch. The 2026 SAR frame is **excluded from all train, val, and
test steps** in this task. It is no longer a training or evaluation target.

**Val set:** the held-out native epoch (1 year) only.

**Persistence baseline:** for each held-out epoch `t`, IoU(urban_{t-1}, urban_t). This
is the direct comparator — the minimum any model must beat to demonstrate learning.

### Why three holdouts, not one

10 native epochs is a tiny dataset. A single holdout estimate has high variance — it is
one number from one fold and cannot distinguish "the model learned something" from "the
model got lucky on this fold." Three cross-validated holdouts give a mean ± std across
three different held-out epochs and three different "how much of the signal is in the
training set" slices.

### Supplementary val years

In addition to the one held-out native epoch, report per-year IoU for a window of
±5 interpolated years around the held-out epoch. These are secondary context only
(interpolated targets are not independent ground truth); do not fold into the
headline metric.

## Architectures

Same three from Phase 2.5:
1. **Polar+LSTM** — Task 011 architecture (lag-of-mask, universal Phase 2 fixes)
2. **U-Net + temporal FiLM** — Task 014 architecture
3. **CA transition** — Task 015 architecture

All three use the same shared setup as Phase 2.5:
- Lag-of-mask inputs [3, H, W]
- No spatial augmentation
- Checkpoint by val_IoU (on the held-out epoch)
- Monotonicity loss (MONO_WEIGHT=0.1)
- Area constraint loss (AREA_WEIGHT=0.5)
- SMOOTH_SIGMA=0.2
- 3 seeds per fold per architecture (total: 3 folds × 3 architectures × 3 seeds = 27 runs)

## Metrics and reporting

### Primary table (headline)

Cross-validated IoU on held-out native GHSL epochs:

| Architecture | Fold A IoU (2015) | Fold B IoU (2020) | Fold C IoU (2025) | Mean ± std |
|-------------|-------------------|-------------------|-------------------|------------|
| Persistence | (computed)        | (computed)        | (computed)        | (mean±std) |
| Polar+LSTM  | (mean±std 3seeds) | (mean±std 3seeds) | (mean±std 3seeds) | (mean±std) |
| U-Net+FiLM  | (mean±std 3seeds) | (mean±std 3seeds) | (mean±std 3seeds) | (mean±std) |
| CA          | (mean±std 3seeds) | (mean±std 3seeds) | (mean±std 3seeds) | (mean±std) |

### Required secondary diagnostics (same as Phase 2.5 standing requirement)

For every (fold, architecture, seed) run, record:
- area_loss magnitude at convergence (is the constraint engaging?)
- val_recall and val_precision at the best checkpoint
- predicted urban area vs label urban area at the held-out epoch
- per-year IoU for the ±5 interpolated-year window around the held-out epoch

### SAR-2026 footnote (required in results.md)

Report IoU(best_model_output_2026, SAR_2026) = 0.316 ± ~0.000 as a footnote only:
"For reference, the model applied to 2026 achieves IoU = 0.316 against the SAR_2026
label. This equals the inter-sensor agreement coefficient (IoU between any GHSL-derived
prediction and the SAR mask), confirming the 2026 label is not an informative evaluation
signal for a GHSL-trained model. Not reported as a primary metric."

## Decision rule

**Both conditions must hold for Phase 3 to unlock:**

1. At least one architecture achieves mean cross-validated IoU > persistence + 0.05
   (where persistence mean = mean of the three fold-specific persistence baselines).
2. The leading architecture is consistent across folds (no single fold is driving the
   mean — require: fold-to-fold std of model IoU < 0.10).

| Outcome | Interpretation | Action |
|---------|---------------|--------|
| Condition 1 and 2 both met | At least one model genuinely learns spatial patterns from GHSL data | Adopt leading architecture. Unlock Phase 3. |
| Condition 1 met, condition 2 not | One fold is dominating; dataset too small for reliable comparison | Report honestly; consider ensemble or additional folds before Phase 3 |
| Neither condition met | Model cannot beat persistence even within a sensor-matched evaluation | Project-scope decision required. Phase 3 does not unlock. Architect reassesses. |

**Secondary: architecture ranking.** If multiple architectures clear both conditions,
the one with the highest mean cross-validated IoU proceeds to Phase 3. If they are
within 0.02 of each other, prefer CA (fewest parameters, best multi-city transfer
properties).

## Outputs

```
runs/phase-2-5b/
├── results.md                          — headline table + decision rule outcome
├── aggregate_summary.json              — all headline numbers machine-readable
├── fold_A/                             — holdout 2015
│   ├── polar/seeds/{0,1,2}/            — metrics.json, run_config.json, training_diagnostics.csv
│   ├── unet/seeds/{0,1,2}/
│   └── ca/seeds/{0,1,2}/
├── fold_B/                             — holdout 2020
│   └── (same structure)
└── fold_C/                             — holdout 2025
    └── (same structure)
```

`results.md` required sections:
1. Context and framing (Path B, sensor-modality finding, 2026 retired from primary metric)
2. Per-fold persistence baselines
3. Headline cross-validated IoU table (primary metric)
4. Per-architecture fold-to-fold consistency check
5. Required secondary diagnostics (area_loss, recall, precision, area ratio)
6. Decision rule outcome — single sentence first, then rationale
7. SAR-2026 footnote
8. Dataset limitations / known caveats (including the 10-epoch small-dataset caveat,
   the interpolated-target caveat for secondary years, and the 2026 inter-sensor note)

## Implementation note: train/val split per fold

For fold A (holdout 2015):
- `TRAIN_IDX`: all stack indices corresponding to years 1975–2014 (40 years)
- `VAL_IDX`: [index of 2015] (1 year — primary metric)
- `VAL_SECONDARY_IDX`: indices for 2016–2019 (4 supplementary years, secondary only)
- The 2026 index (51) is excluded from all splits

For fold B (holdout 2020):
- `TRAIN_IDX`: all stack indices for years 1975–2019 (45 years)
- `VAL_IDX`: [index of 2020]
- `VAL_SECONDARY_IDX`: indices for 2021–2024 (secondary only)

For fold C (holdout 2025):
- `TRAIN_IDX`: all stack indices for years 1975–2024 (50 years)
- `VAL_IDX`: [index of 2025]
- `VAL_SECONDARY_IDX`: [] (no interpolated years after 2025 before 2026 boundary)

The lag-of-mask inputs for the first val year in each fold use the last training year's
mask as lag-1. Assert that no val-set mask is accessed as a lag for a training sample.

## Leakage guard (critical)

The linear interpolation means `mask[t] = mask[t+1]` for years immediately before
a native epoch. This is documented in Phase 1 results.md. It means lag-1 for the
held-out native epoch will often equal the held-out target exactly (i.e., persistence
is a near-perfect predictor for interpolated neighbours of native epochs). This is
expected and is not leakage — the interpolation is a property of the labels, not of
the model. The persistence baseline reports this directly. The cross-validated IoU
difference (model vs persistence) is the signal we care about.

ml-reviewer must verify: no future mask (including the held-out epoch) appears as
a lag input for any training sample.

## Dependencies

- Phase 2.5 Tasks 014/015 complete (architectures implemented) ✓
- Phase 2.5b diagnostic complete (0.316 = inter-sensor coefficient) ✓

## Effort

~1 week (27 runs; each run is faster than Phase 2.5 because the train set is smaller
for fold A and similar for fold C; no new architecture work needed).

## Reviewers

- **@ml-reviewer**: no temporal leakage between folds, persistence baseline computed
  correctly per fold, cross-validated mean ± std computed over seeds then over folds
  (not over all 9 runs jointly), decision rule applied honestly without hedging.
  Confirm: 2026 SAR label excluded from primary metric and appears only in footnote.
- **@data-validator**: train/val split indices correct per fold, lag inputs respect
  fold boundaries, run_config.json records the fold definition and held-out epoch
  for every seed, aggregate_summary.json machine-readable and consistent with
  results.md headline table.
