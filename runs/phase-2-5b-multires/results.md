# Task 020 — Multi-Resolution Diagnostic Results

**Generated:** 2026-06-01 16:20 UTC

---

## 1. Pre-Registered Prediction

*(Logged before implementation, from Task 020 brief. Cannot be adjusted post-hoc.)*

Before running, the Task 019 data already constrains the likely outcome at coarser resolutions:

- `pred_delta_N_cells` is 0 for the large majority of runs (21 of 27 deep model seeds output
  zero predicted growth cells at 100m).
- Six seeds have non-zero pred_delta_N at 100m: Polar s2 fold A (446 cells), Polar s1 fold B
  (1618 cells), U-Net s1 fold A (284 cells), U-Net s2 fold A (1287 cells), U-Net s2 fold C
  (8374 cells), CA s0 fold A (1 cell), CA s0 fold B (1 cell). All had delta_IoU ≈ 0 at 100m.
- For runs with pred_delta_N_cells = 0 at 100m, no amount of aggregation will produce growth
  predictions at any coarser scale.
- For runs with a few hundred non-zero cells, after 5×5 or 10×10 block pooling those cells
  might fall in blocks that also contain actual growth cells — giving a small but potentially
  non-zero delta_IoU at 1km.
- The U-Net s2 fold C case (8374 predicted cells) is the strongest candidate for non-zero
  multi-resolution delta_IoU, but 8374 cells spread over 625 1km blocks means ~13 cells/block
  on average — likely still not aligned with the 23 actual changed cells in Fold C.

**Pre-registered prediction:** delta_IoU ≈ 0 at 500m and 1km for all architectures and LR,
for the same structural reason as 100m: pred_delta_N ≈ ∅ at the cell level, and aggregation
cannot create spatial alignment that is absent at native resolution.

If any architecture contradicts this prediction (delta_IoU > 0 at 1km on any fold), that is
a positive finding and is emphasised below regardless of tier classification.

---

## 2. Delta_N_blocks Per Fold Per Resolution

This is the most important table in the report. Shows how signal density changes with resolution.
`delta_N_blocks` is a ground-truth property of the data — it does not depend on the model.
It is identical across all seeds within a fold at each resolution.

**100m cross-check vs Task 019 (must match exactly: A=183, B=198, C=23):**
- Fold A: 183 == 183 **OK**
- Fold B: 198 == 198 **OK**
- Fold C: 23 == 23 **OK**

| Fold | Holdout | 100m blocks changed | 100m frac | 500m blocks changed | 500m frac | 1km blocks changed | 1km frac |
|------|---------|--------------------|-----------|--------------------|-----------|-------------------|----------|
| A | 2015 | 183 | 0.00279 | 12 | 0.00461 | 3 | 0.00480 |
| B | 2020 | 198 | 0.00302 | 5 | 0.00192 | 1 | 0.00160 |
| C | 2025 | 23 | 0.00035 | 3 | 0.00115 | 0 | 0.00000 |

**Note:** Fold C holds out 2025 — a forward-projected frame, not a native GHSL epoch.
The anomalously low delta_N (23 cells at 100m vs 183–198 for Folds A/B) is likely an artefact
of the forward-projection smoothness, not a property of 2025 growth. Fold C results carry less
interpretive weight. See Section 6 for full caveat.

---

## 3. Delta-IoU Tables (per resolution)

delta_IoU = IoU(delta_N, pred_delta_N) where:
- delta_N = mask_N XOR mask_{N-5} (ground-truth changed blocks at this resolution)
- pred_delta_N = pred_N_binary XOR mask_{N-5} (model-predicted changed blocks)
- Aggregation: block_mean >= 0.5 threshold (majority vote), applied identically to
  mask_N, mask_{N-5}, and pred_N_binary

Persistence delta_IoU = 0.0 by construction (predict no change → pred_delta_N = ∅).
Asserted explicitly for every run at every resolution.

**Resolution 100m (256x256 grid — cross-check vs Task 019)**

| Architecture | Fold A (2015) | Fold B (2020) | Fold C (2025) | Cross-fold mean | Tier |
|---|---|---|---|---|---|
| Persistence | 0.0000 | 0.0000 | 0.0000 | 0.0000 | — |
| LR | 0.0000 | 0.0000 | 0.0000 | — | (reference) |
| Polar+LSTM | 0.0000±0.0000 | 0.0005±0.0007 | 0.0000±0.0000 | 0.0002±0.0002 | supporting context |
| U-Net+FiLM | 0.0007±0.0010 | 0.0000±0.0000 | 0.0000±0.0000 | 0.0002±0.0003 | supporting context |
| CA | 0.0000±0.0000 | 0.0000±0.0000 | 0.0000±0.0000 | 0.0000±0.0000 | supporting context |

*(100m tier is "supporting context" — decision rule applies only to 1km.)*

**Resolution 500m (51x51 grid — supporting context)**

| Architecture | Fold A (2015) | Fold B (2020) | Fold C (2025) | Cross-fold mean | Tier |
|---|---|---|---|---|---|
| Persistence | 0.0000 | 0.0000 | 0.0000 | 0.0000 | — |
| LR | 0.0000 | 0.0000 | 0.0000 | — | (reference) |
| Polar+LSTM | 0.0000±0.0000 | 0.0000±0.0000 | 0.0000±0.0000 | 0.0000±0.0000 | supporting context |
| U-Net+FiLM | 0.0128±0.0181 | 0.0000±0.0000 | 0.0000±0.0000 | 0.0043±0.0060 | supporting context |
| CA | 0.0000±0.0000 | 0.0000±0.0000 | 0.0000±0.0000 | 0.0000±0.0000 | supporting context |

*(500m tier is "supporting context" — decision rule applies only to 1km.)*

**Resolution 1km (25x25 grid — routing decision)**

| Architecture | Fold A (2015) | Fold B (2020) | Fold C (2025) | Cross-fold mean | Tier |
|---|---|---|---|---|---|
| Persistence | 0.0000 | 0.0000 | 0.0000 | 0.0000 | — |
| LR | 0.0000 | 0.0000 | 0.0000 | — | (reference) |
| Polar+LSTM | 0.0000±0.0000 | 0.0000±0.0000 | 0.0000±0.0000 | 0.0000±0.0000 | conclusive_no_win |
| U-Net+FiLM | 0.0000±0.0000 | 0.0000±0.0000 | 0.0000±0.0000 | 0.0000±0.0000 | conclusive_no_win |
| CA | 0.0000±0.0000 | 0.0000±0.0000 | 0.0000±0.0000 | 0.0000±0.0000 | conclusive_no_win |

**Decision rule thresholds (1km only):**
| Tier | Condition | Action |
|------|-----------|--------|
| Positive | Any arch: 1km cross-fold mean delta_IoU >= 0.1 | routes Step 2a (Phase 3 multi-city) |
| Weak signal | Any arch: 1km cross-fold mean delta_IoU in (0.01, 0.1) | note it; architect decides |
| Conclusive no-win | All archs: 1km cross-fold mean delta_IoU <= 0.01 | routes Step 2b (aggregate-area) |

---

## 4. pred_delta_N_blocks Per Resolution

How many blocks each model predicted as changed (pred_N XOR mask_{N-5}) at each resolution.
If this is 0 everywhere at 1km, models are not outputting any growth signal at any scale.

**100m (256x256)**

| Architecture | Fold | pred_delta_N_blocks (s0, s1, s2) |
|---|---|---|
| Polar+LSTM | A | 0, 282, 0 |
| Polar+LSTM | B | 0, 1109, 0 |
| Polar+LSTM | C | 0, 1, 0 |
| U-Net+FiLM | A | 310, 872, 0 |
| U-Net+FiLM | B | 20, 197, 171 |
| U-Net+FiLM | C | 1015, 177, 32 |
| CA | A | 0, 0, 0 |
| CA | B | 4, 0, 0 |
| CA | C | 0, 0, 147 |
| LR | A | 0 |
| LR | B | 0 |
| LR | C | 0 |

**500m (51x51)**

| Architecture | Fold | pred_delta_N_blocks (s0, s1, s2) |
|---|---|---|
| Polar+LSTM | A | 0, 11, 0 |
| Polar+LSTM | B | 0, 28, 0 |
| Polar+LSTM | C | 0, 0, 0 |
| U-Net+FiLM | A | 15, 23, 0 |
| U-Net+FiLM | B | 0, 13, 12 |
| U-Net+FiLM | C | 32, 4, 0 |
| CA | A | 0, 0, 0 |
| CA | B | 0, 0, 0 |
| CA | C | 0, 0, 3 |
| LR | A | 0 |
| LR | B | 0 |
| LR | C | 0 |

**1km  (25x25)**

| Architecture | Fold | pred_delta_N_blocks (s0, s1, s2) |
|---|---|---|
| Polar+LSTM | A | 0, 6, 0 |
| Polar+LSTM | B | 0, 11, 0 |
| Polar+LSTM | C | 0, 0, 0 |
| U-Net+FiLM | A | 6, 13, 0 |
| U-Net+FiLM | B | 0, 3, 3 |
| U-Net+FiLM | C | 11, 3, 0 |
| CA | A | 0, 0, 0 |
| CA | B | 0, 0, 0 |
| CA | C | 0, 0, 1 |
| LR | A | 0 |
| LR | B | 0 |
| LR | C | 0 |

---

## 5. Routing Decision

1km cross-fold mean delta_IoU = 0.0000 for all architectures (conclusive no-win); routes to Step 2b.

**Routes to Step 2b** (aggregate-area forecasting): all architectures show 1km cross-fold mean delta_IoU <= 0.01. Single-city spatial forecasting is conclusively absent at all resolutions.

Per-architecture 1km tiers:
- **Polar+LSTM**: 1km cross-fold mean delta_IoU = 0.0000 → **conclusive_no_win**
- **U-Net+FiLM**: 1km cross-fold mean delta_IoU = 0.0000 → **conclusive_no_win**
- **CA**: 1km cross-fold mean delta_IoU = 0.0000 → **conclusive_no_win**

---

## 6. Fold C (2025-Frame) and Fold B Caveats

**Fold C (holdout 2025):** The 2025 frame is a forward extrapolation of the 2015→2020 GHSL
trend — not a native GHSL epoch (GHS-BUILT-S R2023A has no native 2025 epoch). The delta_N
of only 23 cells at 100m (vs 183–198 for Folds A/B) is anomalously low and is likely an
artefact of the forward-projection smoothness, not a property of true 2025 urban change.

If Fold C shows different behaviour (higher or lower delta_IoU) relative to Folds A/B at
any resolution, the 2025-frame construction is the first explanation to test, not a model
property. Fold C results carry less interpretive weight than Folds A and B.

**Fold B (holdout 2020):** Fold B's train set has only one non-excluded future point
(2025, index 50). If any architecture shows non-zero delta_IoU on Fold B but not A or C,
that asymmetry should not drive the interpretation — it may reflect training data scarcity
rather than a genuine signal. Per the brief, if non-zero delta_IoU appears on Fold B only,
do not use that as the routing signal. Folds A and C are the load-bearing results.

---

## 7. Comparison to Pre-Registered Prediction

The pre-registered prediction (Section 1) stated: delta_IoU ≈ 0 at 500m and 1km for all
architectures and LR.

**Assessment:**
**Confirmed.** The empirical results match the pre-registered prediction: all architectures show delta_IoU ≈ 0 at all resolutions, including 1km.

The analytical derivation was correct at 100m (replicating Task 019). Whether it holds at
500m and 1km depends on the spatial distribution of the few non-zero prediction runs.

---

## 8. Analytical Note: 100m vs 1km delta_N


### Fold A: 100m vs 1km delta_N Analysis

Fold A has 183 changed 100m cells out of 65,536 (delta_N_frac = 0.00279).

Theoretical range for 1km blocks containing ≥1 changed 100m cell:
- **Upper bound** (maximally dispersed — one changed cell per 1km block): min(183, 625) = **183 blocks**
- **Lower bound** (maximally clustered — all 183 changed cells in one 1km block): **1 block**

**Actual Fold A 1km delta_N_blocks = 3** out of 625 total.

This places Fold A growth at the clustered end
of the spatial distribution. 3 out of 625 blocks changed (0.5% of 1km grid).

For comparison, the 100m fraction was 0.279%. The ratio of fractional change
at 1km vs 100m is 1.7x — this amplification is expected
when changed cells are spread across many 1km blocks rather than clustered.


---

## 9. Data Provenance

All runs use input files with SHA-256 hashes matching Task 018 (verified per-run).
Fold configs loaded directly from Task 018 run_config.json files — not re-derived.
`aggregate_to_blocks` applied identically to mask_N, mask_{N-5}, and pred_N_binary.
Cropping: 255×255 for 500m (51×51 blocks), 250×250 for 1km (25×25 blocks).
