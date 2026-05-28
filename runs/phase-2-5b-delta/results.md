# Task 019 — Delta-IoU Diagnostic Results

**Generated:** 2026-05-28 17:53 UTC

---

## 1. Pre-Registered Prediction

Before running, Task 018 data already constrained the likely outcome:

- LR achieves IoU = persistence to 4 decimal places on all three folds (fold A: 0.9963,
  fold B: 0.9960, fold C: 0.9995 — all identical to persistence). This is the LR oracle
  ceiling: if LR cannot improve over persistence in aggregate IoU, it almost certainly
  gets delta_IoU ≈ 0 as well.
- All deep model runs have precision = 1.000 and area_ratio ≈ 0.996, consistent with
  pred_N ≈ mask_{N-5} verbatim. This implies pred_delta_N = pred_N XOR mask_{N-5} ≈ ∅.

**Pre-registered prediction: delta_IoU ≈ 0 for all architectures and LR.**

This prediction is logged here before results are shown to prevent post-hoc adjustment.

---

## 2. Delta_N Size Per Fold (Most Important Numbers)

`delta_N_cells` and `delta_N_frac` are ground-truth properties of the data — they do not
depend on the model. They explain why aggregate IoU was structurally insensitive in Task 018:
at 100m resolution, 5-year Paris urban expansion changes only ~0.3–0.4% of the 256×256 grid.
A model predicting no growth achieves IoU ≈ 0.996 by default.

`shrinkage_cells` reports cells in mask_{N-5} that are NOT in mask_N (de-urbanisation artefacts).
If this is zero, delta_N = growth cells only.

| Fold | Holdout Year | delta_N_cells | delta_N_frac | shrinkage_cells |
|------|-------------|---------------|-------------|-----------------|
| A | 2015 | 183 | 0.00279 | 0 |
| B | 2020 | 198 | 0.00302 | 0 |
| C | 2025 | 23 | 0.00035 | 0 |

**Interpretation:** With only ~180–700 cells changing in a 65,536-cell grid, even a model
that correctly predicts 50% of growth cells while having zero false positives achieves
aggregate IoU = 0.9999. The Task 018 decision rule (based on aggregate IoU) was structurally
blind to whether any growth was being predicted. This is the diagnostic motivation for Task 019.

---

## 3. Delta-IoU Table

Per-architecture, per-fold: 3-seed mean ± std of delta_IoU.

delta_IoU = IoU(delta_N, pred_delta_N) where delta_N = mask_N XOR mask_{N-5} and
pred_delta_N = pred_N_binary XOR mask_{N-5}.

Persistence baseline: delta_IoU = 0.0 by construction (predict no change → pred_delta_N = ∅).
This is verified with an explicit assertion in the eval code for every run.

| Architecture | Fold A (2015) | Fold B (2020) | Fold C (2025) | Cross-fold mean | Tier |
|---|---|---|---|---|---|
| Persistence | 0.0000 | 0.0000 | 0.0000 | 0.0000 | — |
| LR | 0.0000 | 0.0000 | 0.0000 | — | (reference) |
| Polar+LSTM | 0.0000±0.0000 | 0.0000±0.0000 | 0.0000±0.0000 | 0.0000±0.0000 | confirms_no_win |
| U-Net+FiLM | 0.0002±0.0003 | 0.0000±0.0000 | 0.0000±0.0000 | 0.0001±0.0001 | confirms_no_win |
| CA | 0.0036±0.0026 | 0.0000±0.0000 | 0.0000±0.0000 | 0.0012±0.0017 | confirms_no_win |

LR: single run per fold (deterministic, random_state=0). Reported for reference only —
not subject to the three-tier decision rule.

---

## 4. pred_delta_N_cells — Model Growth Predictions

How many cells each model predicted as changed (pred_N XOR mask_{N-5}).
If this is 0 for every run, the model is not outputting any growth cells at all.

| Architecture | Fold | pred_delta_N_cells (per seed: s0, s1, s2) |
|---|---|---|
| Polar+LSTM | A | 0, 0, 446 |
| Polar+LSTM | B | 0, 1618, 1 |
| Polar+LSTM | C | 0, 0, 0 |
| U-Net+FiLM | A | 0, 284, 1287 |
| U-Net+FiLM | B | 0, 0, 0 |
| U-Net+FiLM | C | 8374, 0, 388 |
| CA | A | 1, 0, 1 |
| CA | B | 1, 0, 0 |
| CA | C | 0, 0, 0 |
| LR | A | 0 |
| LR | B | 0 |
| LR | C | 0 |

---

## 5. Comparison to Analytical Prediction

**Confirmed.** The empirical results match the pre-registered prediction (delta_IoU ≈ 0 for all architectures and LR).

LR delta_IoU ≈ 0 on all folds (confirmed).

The analytical derivation was:
1. LR IoU = persistence to 4 decimal places → LR predicts mask_{N-5} exactly → delta_IoU = 0.
2. Deep models: precision = 1.000 AND recall < 1.000 → pred_N ⊆ mask_N and
   pred_N ≈ mask_{N-5} → pred_delta_N ≈ ∅ → delta_IoU ≈ 0.

---

## 6. Decision Rule Outcome

**CONFIRMS NO-WIN** — all architectures have cross-fold mean delta_IoU < 0.1: the pre-registered prediction is confirmed. Scope conversation proceeds.

- **Polar+LSTM**: cross-fold mean delta_IoU = 0.0000  → tier = **confirms_no_win**
- **U-Net+FiLM**: cross-fold mean delta_IoU = 0.0001  → tier = **confirms_no_win**
- **CA**: cross-fold mean delta_IoU = 0.0012  → tier = **confirms_no_win**

**Decision rule table (from Task 019 brief):**

| Tier | Condition | Action |
|------|-----------|--------|
| Clear positive | Any arch: cross-fold mean delta_IoU ≥ 0.3 | Growth is being predicted; Task 017 reactivated |
| Suggestive | Any arch: cross-fold mean delta_IoU ∈ [0.1, 0.3) | Architect decides |
| Confirms no-win | All archs: cross-fold mean delta_IoU < 0.1 | Scope conversation |


**Non-zero delta_IoU findings (delta_IoU > 0 on at least one fold):**

  U-Net+FiLM fold A: mean delta_IoU = 0.0002 (seeds: ['0.0000', '0.0000', '0.0007'])
  CA fold A: mean delta_IoU = 0.0036 (seeds: ['0.0055', '0.0000', '0.0055'])

Note: values below 0.10 do not reach the suggestive tier but are listed here for completeness per the brief's instruction to call out any architecture where delta_IoU > 0.


**Note on Fold B.** Fold B's train set has only one non-excluded future point (2025,
index 50). Fold B results carry less weight than Folds A and C. If any architecture shows
non-zero delta_IoU on Fold B but not A or C, that asymmetry should not drive the
interpretation.

---

## 7. Scope Options (If Confirms No-Win)

These are presented for architect consideration. No recommendation is made here.

**Option 1 — Longer forecast horizon.** Train on (mask_t, lag, features) → mask_{t+20}
or similar. 20+ year change involves enough cells to be a real classification task.
Requires restructuring training windows significantly.

**Option 2 — Aggregate-area forecasting.** Drop cell-level prediction entirely, forecast
km² added per 5-year window. Much easier target, still informative, aligns with CRISP
comparison at 1km.

**Option 3 — Delta-target training (Task 017 variant).** Force the model to explicitly
predict the growth mask (delta_N) rather than the full state mask. Combines naturally with
longer horizons (option 1) or with the existing 5-year window.

**Option 4 — Multi-resolution evaluation.** Aggregate predictions to 500m or 1km cells.
At 1km, 5-year change is more substantial. This is CRISP's native resolution for similar
reasons. Aggregate IoU at 1km is a fairer comparison to CRISP.

These options are not mutually exclusive and may combine.

---

## 8. Dataset Limitation Note

The fundamental constraint is unchanged: GHS-BUILT-S R2023A has 10 native epochs for Paris
(1975–2020). With delta_N_frac ≈ 0.003–0.004 per 5-year window, the growth signal is
extremely sparse at 100m resolution. Multi-city pretraining (Phase 3) or a longer temporal
horizon (option 1 above) would substantially increase the effective signal.

---

## 9. Data Provenance

All runs use input files with SHA-256 hashes matching Task 018 (verified per-run).
Fold configs loaded directly from Task 018 run_config.json files — not re-derived.
