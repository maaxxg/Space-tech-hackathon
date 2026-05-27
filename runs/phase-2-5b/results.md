# Task 018 — Path B: GHSL-Holdout Evaluation Results

**Generated:** 2026-05-27 07:13 UTC

---

## 1. Context and Framing

This evaluation implements Path B, selected after the Phase 2.5b diagnostic confirmed
that IoU = 0.316 against the 2026 SAR label is the inter-sensor agreement coefficient,
not a model quality ceiling. SAR and GHSL masks disagree at the sensor level; evaluating
a GHSL-trained model against a SAR-canonical label is a sensor-modality comparison, not
a forecast accuracy test.

**Path B reframing:** evaluate all three Phase 2.5 architectures on held-out native GHSL
epochs. Three-fold cross-validation: hold out 2015, 2020, 2025 in turn. Within each fold,
exclude interpolated years derived from the held-out epoch to prevent leakage.

**2026 retired from primary metric.** It appears only in the required footnote below.

---

## 2. Per-Fold Persistence Baselines

The persistence baseline is `IoU(mask_{N-5}, mask_{N})` — the previous native GHSL
epoch as the prediction. This is the correct comparator: what you would predict knowing
only the state 5 years ago. Using `IoU(mask_{N-1}, mask_{N})` would give an
artificially inflated baseline (≈0.95+) because year N-1 is interpolated from N.

| Fold | Holdout Epoch | Persistence = IoU(prev_native, holdout) |
|------|--------------|------------------------------------------|
| A    | 2015         | 0.996 |
| B    | 2020         | 0.996 |
| C    | 2025         | 1.000 |
| —    | Cross-fold   | 0.997±0.002 |

---

## 3. Headline Cross-Validated IoU Table (Primary Metric)

All "beats pers.?" comparisons are **per-fold** (architecture's 3-seed mean vs
persistence on that fold). "T†" = trivial-solution flag fired (|model_iou − persistence_iou| ≤ 0.01).

| Architecture | Fold A IoU (2015) | beats pers.? | Fold B IoU (2020) | beats pers.? | Fold C IoU (2025) | beats pers.? | Mean ± std |
|---|---|:---:|---|:---:|---|:---:|---|
| Persistence | 0.996 | — | 0.996 | — | 1.000 | — | 0.997±0.002 |
| LR† | 0.996 | T† | 0.996 | T† | 1.000 | T† | 0.997 |
| Polar+LSTM | 0.996±0.000 | T† | 0.994±0.003 | T† | 0.988±0.017 | N | 0.993±0.004 |
| U-Net+FiLM | 0.989±0.010 | T† | 0.985±0.011 | N | 0.998±0.002 | T† | 0.991±0.006 |
| CA | 0.996±0.000 | T† | 0.996±0.000 | T† | 0.998±0.001 | T† | 0.997±0.001 |

†LR: per-pixel LogisticRegression (random_state=0), same clean-lag inputs as deep models
(lag-1=mask_{N-5}, lag-2=mask_{N-10}, lag-3=mask_{N-15}) + 7 static priors.
Single run per fold (deterministic). Reported as reference context only — not subject to
the three-tier decision rule.

T† (trivial-solution flag): |model_iou − persistence_iou| ≤ 0.01. If fired,
that fold is excluded from margin calculation and beats-persistence count.

---

## 4. Per-Architecture Fold-to-Fold Consistency

Seed-level std measures variance across seeds within a fold. Between-fold std measures
how stable the result is across different held-out epochs. High between-fold std indicates
the result depends heavily on which epoch is held out — relevant to generalisability.

| Architecture | Fold A IoU (mean±std) | Fold B IoU | Fold C IoU | Between-fold std |
|---|---|---|---|---|
| Polar+LSTM | 0.996±0.000 | 0.994±0.003 | 0.988±0.017 | 0.0036 |
| U-Net+FiLM | 0.989±0.010 | 0.985±0.011 | 0.998±0.002 | 0.0056 |
| CA | 0.996±0.000 | 0.996±0.000 | 0.998±0.001 | 0.0011 |

---

## 5. Required Secondary Diagnostics

For every (fold, architecture), the following diagnostics are recorded per seed.
Values below are means across seeds 0, 1, 2.

`area_loss`: MSE between predicted and label urban area fraction. Near-zero = area
constraint is satisfied; large = model predicts wrong total area.

`area_ratio`: predicted_area / label_area. 1.0 = exact area match. >1 = over-prediction.

`trivial=YES` confirms the model is likely copying lag-1 (mask_{N-5}) rather than
learning a growth pattern — same failure mode as the Phase 2.5 persistence-copy attractor.

| Architecture | Fold | Diagnostics (mean across 3 seeds) |
|---|---|---|
| Polar+LSTM | A | area_loss=0.00173 recall=0.9963 prec=1.0000 area_ratio=0.996 trivial=YES |
| Polar+LSTM | B | area_loss=0.00710 recall=0.9937 prec=1.0000 area_ratio=0.994 trivial=YES |
| Polar+LSTM | C | area_loss=0.00405 recall=0.9878 prec=1.0000 area_ratio=0.988 trivial=YES |
| U-Net+FiLM | A | area_loss=0.01432 recall=0.9890 prec=1.0000 area_ratio=0.989 trivial=YES |
| U-Net+FiLM | B | area_loss=0.02005 recall=0.9862 prec=0.9985 area_ratio=0.988 trivial=YES |
| U-Net+FiLM | C | area_loss=0.01247 recall=0.9983 prec=1.0000 area_ratio=0.998 trivial=YES |
| CA | A | area_loss=0.00832 recall=0.9963 prec=1.0000 area_ratio=0.996 trivial=YES |
| CA | B | area_loss=0.00395 recall=0.9960 prec=1.0000 area_ratio=0.996 trivial=YES |
| CA | C | area_loss=0.00445 recall=0.9985 prec=0.9999 area_ratio=0.999 trivial=YES |

---

## 6. Decision Rule Outcome

No architecture achieved a clear win or suggestive result.

Per-architecture tier:

- **NO WIN** — Polar+LSTM: N on 3+ folds (Y on 0/3 only); mean margin=-0.0117 < 0.03. Phase 3 does not unlock. Scope conversation required.
- **NO WIN** — U-Net+FiLM: N on 3+ folds (Y on 0/3 only); mean margin=-0.0112 < 0.03. Phase 3 does not unlock. Scope conversation required.
- **NO WIN** — CA: no data. Phase 3 does not unlock. Scope conversation required.

**Decision rule applied (three-tier table):**

| Tier | Condition | Action |
|------|-----------|--------|
| Clear win | Y on all 3 folds; mean margin ≥ 0.05 | Adopt leading architecture. Unlock Phase 3. |
| Suggestive | Y on 2/3 folds; mean margin ≥ 0.03 | Report honestly. Architect decides before Phase 3. |
| No win | N on 2+ folds; OR mean margin < 0.03 | Scope conversation required. Phase 3 does not unlock. |

Trivial-solution override: if |model_iou − persistence_iou| ≤ 0.01 for any fold,
that fold is excluded from both the Y/N count and margin calculation.

---

## 7. SAR-2026 Footnote (Required)

For reference, the model applied to 2026 achieves IoU ≈ 0.316 against the SAR_2026 label.
This equals the inter-sensor agreement coefficient (IoU between any GHSL-derived prediction
and the SAR mask), confirming the 2026 label is not an informative evaluation signal for a
GHSL-trained model. Not reported as a primary metric.

---

## 8. Dataset Limitations and Known Caveats

1. **10-epoch small dataset.** GHS-BUILT-S R2023A has native epochs at 1975, 1980, 1985,
   1990, 1995, 2000, 2005, 2010, 2015, 2020 — 10 real observations. The 2025 frame is a
   forward extrapolation treated as a synthetic native epoch. Cross-validated results across
   10 native epochs have high intrinsic variance. Three folds help but do not fully compensate.

2. **Interpolated secondary targets.** The ±5-year secondary IoU window reported in
   `per_year` metrics uses interpolated frames derived from the native epochs. These targets
   are not independent ground truth and are provided as context only. Do not compare to
   the primary holdout IoU.

3. **2026 inter-sensor note.** The SAR-2026 label is a Sentinel-1 false-colour composite
   thresholded on the R channel — a visualisation product, not raw backscatter. IoU against
   this label is bounded by the inter-sensor agreement (~0.316) regardless of model quality.
   This is documented as a known limitation in `data/raw/satellite-images/README.md`.

4. **Clean-lag convention.** At val time, lag-1 is the previous native epoch (5 years prior),
   not the adjacent interpolated year. Using interpolated lags would produce an artificially
   high IoU (~0.95+) because the interpolated frame is a linear blend of the holdout and the
   previous native epoch. The clean-lag design is the honest comparator.

5. **Fold B (holdout 2020) train set has only one non-excluded future point (2025, index 50).**
   This means the model has seen only one sample from the post-2015 period in training for
   Fold B. Fold B results may be less stable than Folds A and C.
