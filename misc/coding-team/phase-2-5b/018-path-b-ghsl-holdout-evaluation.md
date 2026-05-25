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

| Fold | Held-out epoch | Train native epochs (9) | Interpolated years EXCLUDED from train | Interpolated years IN train |
|------|---------------|-------------------------|----------------------------------------|-----------------------------|
| A    | 2015          | 1975,1980,1985,1990,1995,2000,2005,2010,2020,2025 | 2011–2019 (derived from 2015) | 1976–2010, 2021–2024 |
| B    | 2020          | 1975,1980,1985,1990,1995,2000,2005,2010,2015,2025 | 2016–2024 (derived from 2020) | 1976–2015 |
| C    | 2025          | 1975,1980,1985,1990,1995,2000,2005,2010,2015,2020 | 2021–2024 (derived from 2025) | 1976–2020 |

**Leakage rule — interpolated year exclusion (Option B).** Any interpolated year whose
value is derived from the held-out native epoch is excluded from training. This means:
for a held-out epoch N, the excluded range is all years strictly between the neighbouring
native epochs (N−5 exclusive, N+5 exclusive). Years outside that window are not derived
from N and may be included. 2026 (SAR) is excluded from all folds.

This gives ~40–50 training years per fold — far more than Option A (native-only, 9 years),
which is too data-starved for the model to train at all.

**Val set:** the held-out native epoch only (1 year — primary metric).

**Val-time lag inputs — use clean lags only.** At val time, the model receives lag-1,
lag-2, lag-3 masks. These must NOT be interpolated years derived from the held-out epoch.
Use the last non-contaminated native epoch and its predecessors:

| Fold | lag-1 at val | lag-2 at val | lag-3 at val |
|------|-------------|-------------|-------------|
| A (holdout 2015) | urban_2010 | urban_2005 | urban_2000 |
| B (holdout 2020) | urban_2015 | urban_2010 | urban_2005 |
| C (holdout 2025) | urban_2020 | urban_2015 | urban_2010 |

Assert in code that val-time lag indices all correspond to years NOT in the excluded
interpolated window. Developer must add an explicit assertion that fires at val-sample
construction time.

**Persistence baseline — previous native GHSL epoch.** For held-out epoch N:
`persistence = IoU(mask_{N-5}, mask_N)` — predict the previous native epoch as the
answer. Per-fold:
- Fold A: IoU(GHSL_2010, GHSL_2015)
- Fold B: IoU(GHSL_2015, GHSL_2020)
- Fold C: IoU(GHSL_2020, GHSL_2025)

This is the honest comparator: what you'd predict if you knew only the state 5 years
ago and nothing from the contaminated interpolation window. **Do not use IoU(urban_{N-1},
urban_N) as the persistence baseline** — the year N−1 is an interpolated frame derived
from N and would produce an artificially inflated baseline (IoU ≈ 0.95+).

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

Cross-validated IoU on held-out native GHSL epochs. All comparisons are **per-fold**:
architecture X beats persistence on fold A iff X's 3-seed mean IoU on fold A exceeds
persistence IoU on fold A. No pooling across folds for the "beats persistence" count.

| Architecture | Fold A IoU (2015) | beats pers.? | Fold B IoU (2020) | beats pers.? | Fold C IoU (2025) | beats pers.? | Mean ± std |
|-------------|-------------------|:---:|-------------------|:---:|-------------------|:---:|------------|
| Persistence | (computed)        | —   | (computed)        | —   | (computed)        | —   | (mean±std) |
| LR†         | (single run)      | Y/N | (single run)      | Y/N | (single run)      | Y/N | (mean)     |
| Polar+LSTM  | (mean±std 3seeds) | Y/N | (mean±std 3seeds) | Y/N | (mean±std 3seeds) | Y/N | (mean±std) |
| U-Net+FiLM  | (mean±std 3seeds) | Y/N | (mean±std 3seeds) | Y/N | (mean±std 3seeds) | Y/N | (mean±std) |
| CA          | (mean±std 3seeds) | Y/N | (mean±std 3seeds) | Y/N | (mean±std 3seeds) | Y/N | (mean±std) |

†LR: per-pixel LogisticRegression with the same clean lag inputs (lag-1=mask_{N-5},
lag-2=mask_{N-10}, lag-3=mask_{N-15}) and the same 7 static priors. Single run per fold
(LR is deterministic given random_state=0). Appears as a second reference baseline —
neither a "deep architecture" nor a seed-averaged result. The decision rule applies to
the three deep architectures only; LR is reported as context. **Do not** give LR
lag-1=mask_{N-1} (contaminated interpolated year) — use the same clean-lag convention
as the deep models above.

**LR run count:** 3 folds × 1 = 3 runs. Adds negligible GPU time (LR trains in seconds
on CPU). Total runs: 3 LR + 27 deep = 30.

### Required secondary diagnostics (same as Phase 2.5 standing requirement)

For every (fold, architecture, seed) run, record:
- area_loss magnitude at convergence (is the constraint engaging?)
- val_recall and val_precision at the best checkpoint
- predicted urban area vs label urban area at the held-out epoch
- per-year IoU for the ±5 interpolated-year window around the held-out epoch (secondary context only — not folded into headline metric)

**Trivial-solution check — "copy mask_{N-5}" attractor.** Under the clean-lag design,
lag-1 at val time is urban_{N-5} (the previous native epoch). A model could learn to
copy lag-1 verbatim — which would achieve exactly IoU(mask_{N-5}, mask_N), the same
number as the persistence baseline. This is a meaningful negative finding (same
failure mode as Phase 2.5's persistence-copy, just wearing different clothes). Detect it
by checking: if model IoU ≈ persistence IoU to within 0.01, flag as probable trivial
solution and confirm by inspecting val_recall (should be ≈ recall of mask_{N-5} vs
mask_N, not 1.0). Area-loss and recall/precision diagnostics are the detection mechanism.

### SAR-2026 footnote (required in results.md)

Report IoU(best_model_output_2026, SAR_2026) = 0.316 ± ~0.000 as a footnote only:
"For reference, the model applied to 2026 achieves IoU = 0.316 against the SAR_2026
label. This equals the inter-sensor agreement coefficient (IoU between any GHSL-derived
prediction and the SAR mask), confirming the 2026 label is not an informative evaluation
signal for a GHSL-trained model. Not reported as a primary metric."

## Decision rule

Margins are stated explicitly but architect may recalibrate based on observed variance
across the 27 runs. State the decision-rule outcome as a single sentence first, then
rationale — no hedging.

**"Beats persistence on fold X"** means: architecture's 3-seed mean IoU on fold X >
persistence IoU on fold X. This is read directly from the "beats pers.?" column in the
primary table — per-fold, not pooled. Mean margin = mean of (model_iou_fold −
persistence_iou_fold) over the 3 folds, after any trivial-solution exclusions.

| Tier | Condition | Action |
|------|-----------|--------|
| **Clear win** | "beats pers.?" = Y on all 3 folds; mean margin ≥ 0.05 | Adopt leading architecture. Unlock Phase 3. |
| **Suggestive** | "beats pers.?" = Y on 2/3 folds; mean margin ≥ 0.03 | Report honestly. Architect decides before Phase 3 — likely unlocks with explicit caveat. |
| **No win** | "beats pers.?" = N on 2+ folds; OR mean margin < 0.03 | Scope conversation required. Phase 3 does not unlock. Architect reassesses. |

**Trivial-solution override.** If a model meets the margin threshold but the trivial-
solution check fires (model IoU ≈ persistence IoU to within 0.01 for any fold), that
fold is excluded from the margin count and the "beats persistence" count. A model that
copies mask_{N-5} cannot receive a "clear win" or "suggestive" verdict, even if the
raw IoU number formally exceeds the persistence value due to rounding noise.

**Architecture ranking.** If multiple architectures reach the same tier, use mean margin
to rank. Within 0.02 of each other: prefer CA (fewest parameters, best multi-city
transfer). If polar+LSTM wins outright, keep it (familiarity, existing code).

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

Stack indices: year 1975 = index 0, year 2026 = index 51. ALL_YEARS = list(range(1975, 2027)).

**Fold A (holdout 2015, index 40):**
- `TRAIN_IDX`: stack indices for years 1975–2010 (indices 0–35) + 2020–2025 (indices 45–50)
  = years not derived from 2015. Interpolated years 2011–2019 (indices 36–44) excluded.
- `VAL_IDX`: [40] — year 2015, primary metric
- `VAL_SECONDARY_IDX`: [] — no clean supplementary years available without contamination
- `VAL_LAG_YEARS`: lag-1=2010, lag-2=2005, lag-3=2000 (all from TRAIN_IDX, clean)
- `PERSISTENCE_PAIR`: (index 35, index 40) = (urban_2010, urban_2015)

**Fold B (holdout 2020, index 45):**
- `TRAIN_IDX`: stack indices for years 1975–2015 (indices 0–40) + 2025 (index 50)
  = years not derived from 2020. Interpolated years 2016–2024 (indices 41–49) excluded.
- `VAL_IDX`: [45] — year 2020, primary metric
- `VAL_SECONDARY_IDX`: [] — 2016–2024 are all contaminated
- `VAL_LAG_YEARS`: lag-1=2015, lag-2=2010, lag-3=2005 (all from TRAIN_IDX, clean)
- `PERSISTENCE_PAIR`: (index 40, index 45) = (urban_2015, urban_2020)

**Fold C (holdout 2025, index 50):**
- `TRAIN_IDX`: stack indices for years 1975–2020 (indices 0–45)
  = years not derived from 2025. Interpolated years 2021–2024 (indices 46–49) excluded.
- `VAL_IDX`: [50] — year 2025, primary metric
- `VAL_SECONDARY_IDX`: [] — 2021–2024 contaminated, 2026 excluded (SAR)
- `VAL_LAG_YEARS`: lag-1=2020, lag-2=2015, lag-3=2010 (all from TRAIN_IDX, clean)
- `PERSISTENCE_PAIR`: (index 45, index 50) = (urban_2020, urban_2025)

Index 51 (year 2026, SAR) is excluded from all folds.

## Leakage guard (critical, two assertions required)

**Assertion 1 — no val-epoch mask in training:** Assert that `VAL_IDX[0]` does not
appear in `TRAIN_IDX`. Trivial but explicit.

**Assertion 2 — no contaminated lag at val time:** At val-sample construction, assert
that all three lag indices (lag-1, lag-2, lag-3) are in `TRAIN_IDX` (i.e., are
non-contaminated years). If the code falls back to using the excluded interpolated range
(e.g., 2019 as lag-1 for fold B), this assertion fires visibly. ml-reviewer must confirm
both assertions are present and fire at runtime during a dry run.

## Dependencies

- Phase 2.5 Tasks 014/015 complete (architectures implemented) ✓
- Phase 2.5b diagnostic complete (0.316 = inter-sensor coefficient) ✓

## Effort

~1 week (27 runs; each run is faster than Phase 2.5 because the train set is smaller
for fold A and similar for fold C; no new architecture work needed).

## Reviewers

- **@ml-reviewer**: (a) Both leakage assertions present and confirmed firing at runtime.
  (b) Persistence baseline uses IoU(mask_{N-5}, mask_N) — previous native epoch, NOT
  IoU(mask_{N-1}, mask_N). Reviewer must check which pair is used in the code.
  (c) Val-time lag inputs are the clean native-epoch lags specified above — NOT the
  excluded interpolated years. Same constraint applies to the LR baseline runs.
  (d) "Beats persistence" is evaluated per-fold (not pooled): the "beats pers.?" column
  in the primary table is the ground truth; do not pool across folds to determine tier.
  (e) Cross-validated mean ± std for deep models computed over seeds then over folds
  (not over all 27 runs jointly). (f) LR reported as a reference baseline only — not
  subject to the three-tier decision rule. (g) Trivial-solution check run: if any
  model IoU ≈ persistence IoU to within 0.01 on any fold, confirm it is flagged and
  investigated via recall/precision. (h) Decision rule applied honestly per the three-
  tier table without hedging. (i) 2026 SAR label excluded from primary metric and
  appears only in the required footnote.
- **@data-validator**: (a) TRAIN_IDX, VAL_IDX, VAL_LAG_YEARS and PERSISTENCE_PAIR
  match the per-fold spec above exactly — cross-check year-to-index mapping.
  (b) Excluded interpolated ranges (2011–2019 / 2016–2024 / 2021–2024) are absent
  from TRAIN_IDX. (c) run_config.json records fold definition, held-out epoch, and
  lag-year choices for every seed. (d) aggregate_summary.json machine-readable and
  consistent with results.md headline table. (e) Index 51 (2026 SAR) not present in
  any fold's TRAIN_IDX or VAL_IDX.
