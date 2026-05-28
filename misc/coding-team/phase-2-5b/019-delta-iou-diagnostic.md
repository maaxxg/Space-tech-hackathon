# Task 019 — Delta-IoU Diagnostic Re-evaluation

## Motivation

Task 018 reported "no win" across all three architectures. The architect identified an
evaluation artefact that may be hiding genuine learning: at 100m resolution, 5-year
Paris urban expansion changes ~0.4% of cells. A model that predicts no growth at all
achieves IoU ≈ 0.996 by default. The Task 018 decision rule was structurally
incapable of detecting models that learn real growth patterns — such a model's
aggregate IoU would be indistinguishable from persistence within the noise band.

This task adds a delta-aware metric to the 27 Task 018 training runs and re-runs them
to extract it. No architectural changes. No new training regime. Decision rule is
pre-specified below.

## Analytical prediction (pre-registered)

Before running, the Task 018 data already constrains the likely outcome:

- LR achieves IoU = persistence to 4 decimal places on all three folds (fold_A:
  0.9963, fold_B: 0.9960, fold_C: 0.9995 — all identical to persistence). This is the
  LR oracle ceiling for the delta task: if LR can't improve over persistence even
  aggregate IoU-wise, it almost certainly gets delta_IoU ≈ 0 too.
- All deep model runs have precision = 1.000 and area_ratio ≈ 0.996, consistent with
  pred_N ≈ mask_{N-5} verbatim. This implies pred_delta_N = pred_N XOR mask_{N-5} ≈ ∅.

Pre-registered prediction: delta_IoU ≈ 0 for all architectures and LR. If this is
confirmed, the scope conversation proceeds with options 1–4 laid out in the architect's
brief (longer horizon / aggregate-area / delta-target training / multi-resolution eval).
If any architecture contradicts this prediction (delta_IoU ≥ 0.10 on any fold), that
is a positive finding and the scope conversation should note it explicitly.

The prediction is logged here so it can't be post-hoc adjusted based on the results.

## Delta-IoU definition

```
delta_N      = mask_N XOR mask_{N-5}          (cells that changed: grew OR shrank)
pred_delta_N = pred_N_binary XOR mask_{N-5}   (cells model predicted changed)

delta_IoU    = IoU(delta_N, pred_delta_N)
             = |delta_N ∩ pred_delta_N| / |delta_N ∪ pred_delta_N|
```

**Persistence scores delta_IoU = 0 by construction**: predict no change →
pred_delta_N = ∅ → numerator = 0.

Also compute:
- `delta_recall    = |delta_N ∩ pred_delta_N| / max(|delta_N|, 1)` — fraction of changed cells the model found
- `delta_precision = |delta_N ∩ pred_delta_N| / max(|pred_delta_N|, 1)` — fraction of the model's predicted changes that were real
- `delta_N_cells` — absolute size of delta_N (how many cells changed in the 5-year window)
- `delta_N_frac` — delta_N_cells / 256² — fraction of the 256×256 grid that changed

`delta_N_cells` and `delta_N_frac` are per-fold constants (ground truth, not per-run).
Report them prominently in results.md — they are the primary explanation for why
aggregate IoU is uninformative.

**Monotonicity assumption note.** Under the monotonicity constraint (urban only grows),
`mask_N XOR mask_{N-5}` is equivalent to `mask_N AND NOT mask_{N-5}` — growth only.
In practice the GHSL masks may have occasional de-urbanisation artefacts. Implement
XOR (correct, handles both directions) and report separately whether any cells shrank
(`|mask_N AND NOT (mask_{N-5} OR mask_N)| == 0`). If shrinkage is truly zero, state
that delta_N = growth cells only, which simplifies interpretation.

## Implementation

**No checkpoint files were saved in Task 018.** Re-run the 27 training jobs (+ 3 LR)
from the same seeds and configs. The runs are fast (~150s each on CPU per Task 018
timing) — total ≤ 90 minutes. The only change is adding delta-IoU computation at
the val-inference step.

**Where to compute delta-IoU.** At the best-epoch val step: the training loop already
runs inference on the held-out epoch to compute IoU. At that same step, binarise the
logit output at threshold 0.5, then compute delta-IoU against mask_{N-5} using the
definitions above. This requires passing mask_{N-5} to the eval function — it is
already available as val_lag_1 per the Task 018 fold config.

**For LR.** The LR eval step outputs a binary prediction array. Apply the same
delta-IoU computation to that array.

**Fold configs are unchanged.** Use the run_config.json files in
`runs/phase-2-5b/{fold_X}/{arch}/seeds/{s}/run_config.json` as the authoritative
source of truth for each run: fold, seed, holdout year, train_idx, val_lag_years,
hyperparameters. Do not re-derive them — load them.

## Outputs

```
runs/phase-2-5b-delta/
├── results.md
├── aggregate_summary.json
├── fold_A/
│   ├── polar/seeds/{0,1,2}/    metrics.json  (Task 018 fields + delta fields)
│   ├── unet/seeds/{0,1,2}/
│   ├── ca/seeds/{0,1,2}/
│   └── lr/                      metrics.json
├── fold_B/
│   └── (same structure)
└── fold_C/
    └── (same structure)
```

Each `metrics.json` adds the following fields to the Task 018 schema:

```json
{
  "delta": {
    "delta_N_cells": 182,
    "delta_N_frac": 0.00278,
    "delta_iou": 0.0,
    "delta_recall": 0.0,
    "delta_precision": 0.0,
    "pred_delta_N_cells": 0,
    "persistence_delta_iou": 0.0,
    "note": "persistence always scores 0 by construction"
  }
}
```

`aggregate_summary.json` reports delta_iou per (fold, architecture), means/stds across
seeds, and the three-tier decision outcome below.

## Decision rule (pre-specified)

Evaluated per-architecture, using 3-seed mean delta_IoU per fold, cross-fold mean:

| Tier | Condition | Action |
|------|-----------|--------|
| **Clear positive** | Any architecture: cross-fold mean delta_IoU ≥ 0.30 | Model genuinely predicts growth. Scope conversation: reconsider Phase 3 with delta-aware training (Task 017 reactivated). |
| **Suggestive** | Any architecture: cross-fold mean delta_IoU ∈ [0.10, 0.30) | Model is doing something better than persistence but not robust. Architect decides next step case by case. |
| **Confirms no-win** | All architectures: cross-fold mean delta_IoU < 0.10 | Scope conversation proceeds. The original Task 018 "no win" reading stands. Four options on the table (see below). |

Report tier as a single sentence first, then rationale. No hedging.

Also note per-fold: any architecture where delta_IoU > 0 on any fold, even if below the
0.10 threshold, is worth calling out as a candidate for targeted investigation.

## Scope conversation options (if "confirms no-win" fires)

These are presented in results.md as context for the architect decision. Do not make
a recommendation — report them as options:

1. **Longer forecast horizon.** Train on (mask_t, lag, features) → mask_{t+20} or
   similar. 20+ year change involves enough cells to be a real classification task.
   Requires restructuring the training windows significantly.

2. **Aggregate-area forecasting.** Drop cell-level prediction entirely, forecast
   km² added per 5-year window. Much easier target, still informative, aligns with
   CRISP comparison at 1km.

3. **Delta-target training (Task 017 variant).** Force the model to explicitly predict
   the growth mask (delta_N) rather than the full state mask. Combines naturally with
   longer horizons (option 1) or with the existing 5-year window.

4. **Multi-resolution evaluation.** Aggregate predictions to 500m or 1km cells.
   At 1km, 5-year change is more substantial. This is CRISP's native resolution for
   similar reasons. Aggregate IoU at 1km is a fairer comparison to CRISP.

These may combine. Not mutually exclusive. Architect decides.

## Required diagnostics

In addition to delta metrics, report for each run:

- **delta_N size** prominently: `delta_N_cells` and `delta_N_frac` per fold. This
  is the single most important number in the diagnostic — it explains why aggregate
  IoU was insensitive.
- **pred_delta_N_cells**: how many cells the model predicted as changed. If this is 0
  for every run, the model is not outputting any growth cells at all.
- **Comparison to analytical prediction**: note in results.md whether each run's
  delta_IoU matches the pre-registered prediction (≈ 0) or contradicts it.

## Scope note on Fold B

Fold B's train set has only one non-excluded future point (2025, index 50). As noted
in Task 018 section 8.5, Fold B results carry less weight than Folds A and C. If
delta_IoU on Fold B is non-zero but Folds A and C are zero, report this asymmetry and
weight the interpretation accordingly.

## Reviewers

**@ml-reviewer:**
(a) delta_IoU computation uses mask_{N-5} from `val_lag_1` (the clean lag as per
Task 018 fold config) — not an interpolated frame, not `mask_{N-1}`.
(b) Persistence delta_IoU is verified to be 0.0 for all folds (by construction —
confirm with an explicit assertion in the eval code).
(c) delta_N is computed as XOR of binary masks, not of continuous logits.
(d) Binarisation threshold for pred_N is 0.5 (same as Task 018 val metric).
(e) Decision rule applied per the pre-specified table, with tier stated as a single
sentence first.
(f) Analytical prediction (delta_IoU ≈ 0) is compared against actual result in
results.md — confirm this comparison is present.

**@data-validator:**
(a) Each run's fold config is loaded from the Task 018 run_config.json, not re-derived.
Confirm fold, seed, holdout year, val_lag_years match between the Task 018 and Task 019
records for each (fold, arch, seed) triple.
(b) `delta_N_cells` is the same value for all runs within a fold (it is a property of
the data, not the model) — flag if any seed within a fold reports a different value.
(c) `aggregate_summary.json` is consistent with per-run metrics.json files.
(d) Input file hashes in each run_config.json match those from Task 018 — same arrays.

## Effort

~2 hours. No new architecture work. Re-run 27 deep + 3 LR = 30 jobs, each ~150s.
Compute and log 4 additional numbers per run. Write results.md.

## Dependencies

- Task 018 complete ✓ (run_config.json files available as fold spec)
- `paris_urban_stack.npy` unchanged from Task 018 ✓
