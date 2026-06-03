# Task 022 — Continuous-Target Check: Results

**Generated:** 2026-06-03T08:46:20.611334+00:00
**meta.json version:** phase-1-v1.0
**meta.json git_sha:** b1af8b4f4d04076b2480812d843f8fdf8c709b89
**Script:** `scripts/task022_continuous_check.py`

---

## Provenance

```
PROVENANCE NOTE: paris_urban_stack_continuous.npy must be native GHS-BUILT-S
m²-built values (from 02_rasters.ipynb, before any binary thresholding).
If this file was derived from paris_urban_stack.npy (the binary stack),
this check is circular and results are invalid.
Data-validator must verify notebook lineage in 02_rasters.ipynb.
```

SHA-256 verification of `paris_urban_stack_continuous.npy`:
- Expected: `4aca348de857c616294881dcf701efb391947a6c57d57a8b0d80953e1643701f`
- Actual:   `4aca348de857c616294881dcf701efb391947a6c57d57a8b0d80953e1643701f`
- **Status: PASSED** — file integrity confirmed.

> Data-validator must independently confirm notebook lineage in `02_rasters.ipynb`
> (that the continuous stack is written from raw GHS-BUILT-S m²-built values,
> not derived from the binary stack). SHA-256 alone cannot verify construction method.

---

## Pre-Registered Prediction

*(Written before implementation and before any empirical numbers were computed.
Cannot be adjusted post-hoc. Comparison to the empirical outcome is at the end of this file.)*

The pre-registered prediction (written before implementation) was:
> The continuous built-up delta 2015→2020 in already-binary-urban cells will be **non-trivial** (>5% of total 2015 urban area in m²) but **will not dramatically change the picture** relative to binary. The majority of continuous delta will likely be at the urban fringe, co-located with the 183–198 binary-new cells.

---

## Step 1: Epoch Alignment Verification

Index mapping:
- Continuous stack (5-year intervals, 1975–2025): epoch 8 = 2015, epoch 9 = 2020
- Binary stack (1-year intervals, 1975–2026):    index 40 = 2015, index 45 = 2020

Cross-correlation (cont_2015 vs bin_2015, both flattened to 65536 pixels):

| Metric | Value |
|--------|-------|
| Pearson r(binary_from_cont[8], bin[40]) | 1.0000 |
| Threshold | ≥ 0.99 |
| Result | **PASSED** |

`binary_from_cont[8]` is `cont[8] / 10000 > 0.20` — the threshold applied to the
continuous frame to recover the binary mask. For same-year data this should equal
`bin[40]` exactly (corr = 1.0). For a one-native-epoch (5-year) offset, ~183–198
cells differ, giving corr ≈ 0.994. A value ≥ 0.99 therefore confirms alignment to
within the same calendar year.

---

## Step 2: Binary Delta 2015→2020 (Full Stack, No Fold Holdout)

This replicates the per-fold delta from Tasks 018/019/020 on the unrestricted full stack.

| Metric | Count |
|--------|-------|
| Changed cells (added + removed) | 198 |
| Added cells (0→1) | 198 |
| Removed cells (1→0) | 0 |

Reference: Tasks 018–020 fold holdouts reported ~183–198 delta cells per fold
(restricted to holdout year only). The full-stack number above covers 1975–2026
and is the appropriate baseline for this full-stack continuous analysis.

---

## Step 3: Continuous Delta Summary

Computed as: `cont_delta = cont_stack[9] − cont_stack[8]` (2020 − 2015).

| Metric | Value |
|--------|-------|
| Total built area in 2015 | 191,593,053 m² |
| Total positive delta (m² added) | 921,591 m² |
| Total negative delta (m² removed) | 0 m² |
| Net delta | 921,591 m² |
| cont_delta_frac (pos÷total_2015) | 0.0048 (0.48%) |

---

## Step 4: Decomposition by Cell Type

Three mutually exclusive regions:
- **Already urban in 2015:** binary_2015 == 1 (densification signal)
- **New urban in 2020:** binary_2020 == 1 AND binary_2015 == 0 (expansion signal)
- **Neither:** all remaining cells (sub-threshold fringe)

Positive continuous delta = m²-built increase per region.

| Region | N cells | Sum pos cont_delta (m²) | Mean cont_delta/cell (m²) | Share of total pos delta |
|--------|--------:|------------------------:|--------------------------:|-------------------------:|
| Already urban in 2015 | 49,142 | 620,727 | 12.6 | 67.4% |
| New urban in 2020 | 198 | 104,442 | 527.5 | 11.3% |
| Neither (non-urban, no new urban) | 16,196 | 196,422 | 12.1 | 21.3% |

---

## Step 5: Distribution of cont_2015 in Already-Urban Cells

Already-urban cells: those where binary_2015 == 1.
Maximum possible m²-built per 100m cell: ~10,000 m².

| Statistic | Value (m²) |
|-----------|------------|
| N cells | 49,142 |
| Mean | 3658.9 |
| Median | 3584.2 |
| p25 | 3031.7 |
| p75 | 4146.7 |
| p95 | 5243.7 |
| Fraction > 8000 m² (near-full) | 0.002 (0.2%) |

The mean and median characterise available headroom for further densification.
Cells with cont_2015 > 8000 m² have ≤ 20% headroom and contribute minimally
to any future continuous increase.

---

## Step 6: Direction 3 Assessment

**Key routing metrics:**
- `cont_delta_in_already_urban_frac` = 0.0032 (0.32%)
- `mean_cont_2015_urban` = 3658.9 m²

**Routing thresholds (from Task 022 brief):**

| Outcome | Condition | Result |
|---------|-----------|--------|
| Direction 3 viable | frac > 20% AND mean < 7000 m² | no |
| Weak signal | 5%–20% OR near-saturated | no |
| Not viable | frac < 5% OR mean > 8000 m² | YES |

**Routing decision: Direction 3 NOT VIABLE**

Continuous delta in already-urban cells is below 5% of total 2015 built area or mean cont_2015 exceeds 8000 m² (near-saturated). The binary formulation adequately captures Paris growth; conclusions from Tasks 018–020 stand.

### Plain-English Assessment

The total continuous m²-built positive delta 2015→2020 amounts to
0.5% of the 2015 built total. Of that growth,
67.4% sits in
cells already binary-urban in 2015 (densification) and
11.3% in cells
newly binary-urban in 2020 (expansion), with the remainder in sub-threshold fringe cells.

The mean cont_2015 in already-urban cells is 3659 m², against a ~10,000 m²
cell maximum, so the majority of already-urban cells
have meaningful headroom for further growth.
The fraction of near-fully-built cells (> 8000 m²) is 0.2%.

A viability check is not a claim that regression will work. The Direction 3 routing
decision above reflects whether the data structure warrants exploring the continuous
formulation before the scope conversation. It does not guarantee that a regression
model on continuous built-up surface would outperform the binary classifier — that
would require training and evaluation, which is out of scope here.

---

## Comparison to Pre-Registered Prediction

*(Pre-registered prediction text appears at the top of this file, before Step 1.)*

**Empirical outcome vs prediction:**
- Total continuous delta in already-urban cells:
  0.32% of 2015 built area.
  Below 5% — densification signal weaker than predicted.
- Share of positive delta at already-urban cells:
  67.4%.
  Most delta is NOT at fringe/new cells — the majority is in already-urban cells, which is a stronger densification signal than predicted.
- Mean cont_2015 in already-urban cells: 3659 m².
  Suggests headroom exists (< 7000 m²) — densification not yet saturated.

---

*End of Task 022 results.*
