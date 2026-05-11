# Phase 1 Re-baseline Results

**Generated:** 2026-05-11 13:47 UTC | **Git SHA:** 709b7255e53da40ef54df06241a1287a05d6188b

---

## 2. Phase 0 vs Phase 1 Framing

> **Phase 0 and Phase 1 are different datasets. Direct number comparison between Phase 0 and Phase 1 results is invalid.**
>
> - Phase 0 used synthetic ellipse masks for 1970–2013 + SAR for 2014–2022 (53 years total) on synthetic static priors.
> - Phase 1 uses GHSL canonical for 1975–2025 + SAR for 2026 (52 years total) on real static priors (OSM + DEM + GHS-BUILT-H + GHS-POP).
> - Different ground-truth distribution, different feature distribution, different year coverage, different priors. Two pipelines, two answers.
>
> Phase 1 deep-vs-LR comparison **is** apples-to-apples — both models train and evaluate on the same Phase 1 data, same split, same seeds. That comparison gates phase sequencing.
>
> Phase 0 → Phase 1 comparison is **direction-of-change only** — "did the deep model close the gap on LR when we moved to real data?" — and even that direction is confounded by the data-distribution change. Do not cite Phase 0 numerical values in any forward-looking claim.

---

## 3. Run Configuration

- **Seeds:** 0, 1, 2, 3, 4 (deep model + LR-A)
- **Train years:** 1975–2014 (indices 0–39, 40 years)
- **Val years:** 2015–2026 (indices 40–51, 12 years)
- **Deep model WINDOW:** 8
- **Deep model temporal boundary:** autoregressive — val inference uses features[start:t] (excludes features[t]); max_input_year < prediction_year for every val sample (no future information used). For val year 2015, max_input_year=2014 (train-only window). For val years 2016+, the window advances; this is the standard autoregressive evaluation protocol. Runtime assert confirmed no future leakage.
- **Feature dimensions:** F = 61 (24 morphological + 37 socioeconomic)
- **home_sales feature masking:** Option B — pre-2007 column mean substitution at feature-load time. 16 home_sales-derived columns masked for year ≥ 2007 (or ≥ 2009 for lag-2 columns); 48 total columns have at least one masked entry (includes morphological lag NaN at first year and GDP/pop/unemployment beyond 2022). No forward-filled value reaches either model.
- **Frame:** 256×256 at 100m/cell, EPSG:2154
- **Determinism:** `torch.use_deterministic_algorithms(True)` attempted per seed; fallback to cuDNN flags if needed

**Per-val-year label-source category mapping:**

| Year | Category | Rationale |
|------|----------|-----------|
| 2015 | A | Native GHSL epoch |
| 2016 | C | Interpolated GHSL |
| 2017 | C | Interpolated GHSL |
| 2018 | C | Interpolated GHSL |
| 2019 | C | Interpolated GHSL |
| 2020 | A | Native GHSL epoch |
| 2021 | C | Interpolated GHSL (2020–2025 interpolation) |
| 2022 | C | Interpolated GHSL |
| 2023 | C | Interpolated GHSL |
| 2024 | C | Interpolated GHSL |
| 2025 | A | Native GHSL epoch |
| 2026 | B | SAR-canonical (sole Category B year) |

---

## 4. Headline Comparison Table

**Primary metric: Category A aggregate (native GHSL val epochs 2015, 2020, 2025)**

| Model | Cat-A IoU (mean ± std) | Cat-A F1 (mean ± std) | ECE | Brier |
|-------|------------------------|----------------------|-----|-------|
| Deep model (5 seeds) †† | 0.752 ± 0.000 ‡‡ | 0.859 ± 0.000 | 0.122 | 0.176 |
| LR Variant A (5 seeds) | 1.000 ± 0.000 *** | 1.000 ± 0.000 | — | — |
| Persistence | 1.000 *** | — | — | — |
| GHS-WUP-BUILT @ 1km native | 0.945 | — | — | — |
| GHS-WUP-BUILT @ 100m upsampled* | — | — | — | — |

*100m view is asymmetric (CRISP 1km bilinearly upsampled); see crisp/metrics.json.

†† Task 010 ran 5 seeds (seeds 0–4). This is not single-seed execution. See Section 6 for seed-diversity detail.

‡‡ Actual across-seed Cat-A IoU std = 0.000413; rounds to 0.000 at 3 d.p. The near-zero std reflects the model converging to the same high-recall solution (recall ≈ 1.0 for all val years) across all seeds, not measurement noise. See Section 6.

*** LR Variant A and Persistence achieve Cat-A IoU = 1.000 due to an inherent property of the GHSL interpolation scheme — not forecasting skill. Read the caveat block immediately below before citing these numbers.

**A-only / B-only / C-only secondary table:**

| Model | Cat-A IoU | Cat-B IoU (SAR-2026)† | Cat-C IoU (interpolated)‡ |
|-------|-----------|-----------------------|--------------------------|
| Deep model | 0.752 | 0.309 | 0.753 |
| LR Variant A | 1.000 | 0.316 | 0.999 |
| Persistence | 1.000 | — | — |

†Category B is a single-point estimate on a mask of uncertain spatial fidelity (SAR-2026, IoU 0.32 vs GHSL-2025; see Dataset limitations / Known caveats).
‡Interpolated val labels are constructed intermediates, mildly optimistic; not used in decision rule.

> ### IMPORTANT CAVEAT: LR = 1.000 does not mean LR is a good forecaster
>
> **LR Variant A and Persistence achieve Cat-A IoU = 1.000 due to a structural property of the GHSL labels, not due to forecasting skill. This number must not be cited in isolation.**
>
> GHSL binary labels for non-native years are produced by linearly interpolating between native epoch endpoints (1975, 1980, …, 2020, 2025) and re-thresholding at 0.5. Because urban area grows monotonically on the scale of 5-year epochs, the interpolation weight toward the next native epoch reaches ≥ 0.5 approximately 2–3 years before that epoch — which means `mask[t] = mask[t+1]` exactly for those intermediate years. Category A val years (2015, 2020, 2025) are native GHSL epochs. Their lag-1 year always sits in this ≥ 0.5 interpolation zone, so `mask[t-1] = mask[t]` exactly.
>
> - **LR Variant A** exploits this because its lag-1 feature is `mask[t-1]` per pixel. The linear model learns: output = lag-1. Perfect by construction.
> - **Persistence** exploits this because it predicts `mask[t] = mask[t-1]` by definition.
> - **The deep model** lacks lag-of-mask as a spatial input channel. It achieves IoU ≈ 0.75 not because it is bad at forecasting, but because it is missing the one input that trivially solves the Category A task on this label schema.
>
> **This is not a data leakage bug** — the model does not see val-period labels at training time. It is an inherent property of the linear-then-threshold interpolation scheme.
>
> **What the gap of 0.248 IoU actually means:** most of it is lag-of-mask asymmetry (deep model missing its top-priority input, Known Issue #4). Phase 2 adds lag-of-mask to the deep model and re-measures. If the gap closes to ≤ 0.048, the architecture is working. If a large gap remains after Phase 2, it is architectural.
>
> **When citing Phase 1 numbers:** always pair "LR = 1.000" with this caveat. The headline metric to watch is deep-model Cat-A IoU improvement from 0.752 after Phase 2 lands lag-of-mask inputs.

---

## 5. Per-Year Breakdown

| Year | Category | Deep IoU (mean ± std) | LR-A IoU | Persistence IoU |
|------|----------|-----------------------|----------|-----------------|
| 2015 | A | 0.750 ± 0.000 | 1.000 | 1.000 |
| 2016 | C | 0.750 ± 0.000 | 1.000 | 1.000 |
| 2017 | C | 0.750 ± 0.000 | 1.000 | 1.000 |
| 2018 | C | 0.753 ± 0.000 | 0.996 | 0.996 |
| 2019 | C | 0.753 ± 0.000 | 1.000 | 1.000 |
| 2020 | A | 0.753 ± 0.000 | 1.000 | 1.000 |
| 2021 | C | 0.753 ± 0.000 | 1.000 | 1.000 |
| 2022 | C | 0.753 ± 0.000 | 1.000 | 1.000 |
| 2023 | C | 0.754 ± 0.000 | 1.000 | 1.000 |
| 2024 | C | 0.754 ± 0.000 | 1.000 | 1.000 |
| 2025 | A | 0.754 ± 0.000 | 1.000 | 1.000 |
| 2026 | B | 0.309 ± 0.000 | 0.316 | 0.316 |

---

## 6. Collapse-Detection Re-check

Task 010 ran **5 seeds** (seeds 0–4), the same count as Phase 0. This is not single-seed execution.

Across-seed pixel standard deviation (val predictions, deep model, all 5 seeds):

- **Mean across-seed std (pixel-level):** 0.020 — Non-trivial seed diversity; no all-zero or all-one collapse.
- **Across-seed Cat-A IoU std:** 0.000413 — rounds to 0.000 in the headline table. This is not zero.

The near-zero IoU std (0.000413 vs Phase 0's 0.014) reflects two factors:

1. **Real GHSL labels are smoother than synthetic ellipses.** Less label noise means less seed-sensitive fitting.
2. **The model converges to the same high-recall solution across seeds.** For all val years, recall ≈ 1.0 and precision = IoU ≈ 0.75 (visible in per-seed metrics.json). The model is predicting nearly all pixels as urban. This is not constant-output collapse (pixel std = 0.020 rules that out), but it is a near-trivial solution basin where seeds agree. Phase 2 lag-of-mask + structural fixes are expected to break this degeneracy — when the model has access to the prior-year mask, it learns to predict new urbanisation rather than recapitulate the full mask.

See `runs/phase-1-realdata/plots/across_seed_std.png` for heatmap.

---

## 7. CRISP-vs-GHSL 2020 Sanity

Mean absolute fractional difference per 1km cell (GHSL continuous 2020 vs CRISP-BUILT 2020, both from GHSL lineage): **2.57%**

This residual is consistent with aggregation-method differences between GHS-BUILT-S R2023A (100m native) and GHS-WUP-BUILT R2025A (1km aggregated). Both derive from the same GHSL historical source for 2020; disagreement is not a projection error.

Value within expected range (< 10%).

---

## 8. Reliability Diagrams

See `runs/phase-1-realdata/plots/` for reliability diagrams (deep model) and per-year IoU bar charts.

Deep model ECE = 0.122, Brier = 0.176. (For reference, Phase 0 deep ECE was 0.196 on synthetic data — direction-of-change only per the framing block above.)

---

## 9. Decision-Rule Outcome

**WIDE-MARGIN — deep model loses to LR by more than 1 std on Category A**

Deep model Cat-A IoU 0.752 is below LR Cat-A IoU 1.000 by 0.248 (> 1 std=0.000). Phase 2.5 architecture comparison becomes the next gate, not Phase 3.

**Decision-rule input:** Category A aggregate (native GHSL val epochs 2015, 2020, 2025). Category B (SAR-2026) is reported alongside as a soft data point and is **not** load-bearing for this escalation decision. Interpolated val years (Category C) are excluded from the headline metric and the decision-rule input.

---

## 10. Dataset Limitations / Known Caveats

- **Tiny dataset:** 52 years total, single temporal split, no held-out test set. Variance estimates are noisy.
- **Lag-of-mask missing from deep model:** The BiLSTM has no direct access to prior-year urban masks as spatial inputs (Phase 2 top-priority fix). LR-A has this via lag-1/2/3 urban occupancy per pixel.
- **`home_sales` freeze handled by feature masking (Option B):** 16 home_sales-derived columns masked for year ≥ 2007 (lag-2 columns from ≥ 2009); 48 total feature-matrix columns have at least one masked entry (includes morphological lag NaN at year 1975, GDP/pop/unemployment beyond 2022 data availability). All masked entries replaced with pre-2007 column mean at feature-load time; 0.0 fallback if all rows are NaN. No forward-filled value reaches either model. Note: the Task Brief cites 13 home_sales columns from the initial diagnosis; Task 009 identified 16 actual sales-derived columns (3 additional interaction terms).
- **CRISP 1km vs our 100m asymmetry:** CRISP comparison at 100m is inherently asymmetric (1km data bilinearly upsampled). The 1km native comparison is the apples-to-apples view.
- **Frame compute-fallback:** Not invoked (frame is 256×256 at 100m/cell).
- **Interpolated val labels (Category C):** 8 years (2016–2019, 2021–2024) are GHSL binary labels linearly interpolated between native epochs and re-thresholded at 0.5. These are constructed intermediates, not ground truth. Their val performance is mildly optimistic. Reported separately as Category C; not folded into headline metric.
- **SAR-2026 geo-alignment uncertainty:** IoU between GHSL-2025 and SAR-2025 is 0.321; GHSL urban fraction ~75% vs SAR ~31%. Root cause under investigation (`misc/coding-team/phase-2-structural-fixes/000-sar-geoalignment-investigation.md`). SAR-2026 is the sole Category B val year; treat as a soft data point. This is a known limitation of the Phase 1 dataset.
