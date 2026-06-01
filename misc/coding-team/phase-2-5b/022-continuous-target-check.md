# Task 022 — Continuous-Target Check

**Phase:** 2.5b diagnostic descent (pre-scope-conversation)
**Effort:** ~half day
**Gates:** Determines whether regression on continuous built-up surface is a viable Direction 3
**Dependencies:** `data/processed/paris_urban_stack_continuous.npy` and `data/processed/paris_urban_stack.npy` must be present (regenerate from `02_rasters.ipynb` if not on disk)

---

## Motivation

Tasks 018/019/020 all used the **binary urban mask** as the target: a cell is either urban (1) or not (0). The binary target is blind to densification — a cell that was already urban in 2015 and got denser by 2020 shows **no change** in the binary mask. This could explain why only ~183–198 cells "changed" per 5-year window in Tasks 018/019/020.

GHS-BUILT-S R2023A provides the continuous built-up surface in m² per 100m cell — not just the thresholded binary. This is stored in `paris_urban_stack_continuous.npy` [11×256×256] float32 (11 native GHSL epochs, 1975–2020+2025 forward-projected). Paris's mature urban pattern may show substantial **continuous growth** (densification) even in cells that were already above the 0.20 binary threshold.

If the continuous data shows significantly more change than the binary data, that opens a Direction 3 the diagnostic descent hasn't tested: **regression on continuous built-up surface** rather than binary classification. This would be a different problem formulation — not just a metric change — and merits a scope discussion before committing to aggregate-area (Phase 3b) as the only alternative.

This diagnostic is ~half a day on existing data. No model training needed.

---

## Pre-Registered Prediction

*(Written before implementation. Cannot be adjusted post-hoc.)*

Paris is a known densifying city. The urban footprint has been largely stable 2010–2020 at the binary threshold, but inner suburbs underwent intensification (vertical construction, infill). GHS-BUILT-S measures m²-built per cell, which captures ground-floor footprint + impervious surface, not floor area — densification in the vertical direction is not fully captured. Horizontal infill within an existing urban cell IS captured.

**Prediction:** The continuous built-up delta 2015→2020 in already-binary-urban cells will be **non-trivial** (>5% of total 2015 urban area in m²) but **will not dramatically change the picture** relative to binary. Rationale: GHSL continuous values in fully-urban cells typically approach the pixel maximum (~10,000 m² per 100m² cell) — cells already urban in 2015 may have limited headroom for further m²-built increase. The majority of continuous delta will likely be at the urban fringe, co-located with the 183–198 binary-new cells.

If the empirical result shows the continuous delta in already-urban cells is **small** (< 5% of total 2015 built area), the binary formulation adequately captures Paris growth and Direction 3 adds little. If it shows the continuous delta is **large** (> 20% of 2015 built area), regression becomes a plausible Direction 3 — surface it explicitly.

---

## Scope

**Inputs:**
- `data/processed/paris_urban_stack_continuous.npy` [11×256×256] float32 — native GHS-BUILT-S R2023A built-up surface in m² per 100m cell, one frame per native GHSL epoch (1975=index 0, 1980=1, …, 2020=9, 2025=10). **Provenance critical:** this file must be the raw m²-built values extracted directly from the GHS-BUILT-S rasters by `02_rasters.ipynb`, before any binary thresholding. It must NOT be a transform derived from `paris_urban_stack.npy` (the binary stack) — that would inherit the binary's densification blindness and make this entire check circular. The data-validator confirms provenance (see review requirements). SHA-256 `4aca348de857c616294881dcf701efb391947a6c57d57a8b0d80953e1643701f` verifies file integrity but not construction method; the notebook lineage is the authoritative provenance check.
- `data/processed/paris_urban_stack.npy` [52×256×256] uint8 — binary urban stack 1975–2026 (year 1975=index 0, 2020=index 45, 2025=index 50)

**No model training.** This is a data characterisation task.

---

## Analysis Steps

### Step 1: Verify epoch alignment

Confirm that continuous stack epoch 8 = 2015 and epoch 9 = 2020 (i.e., the 11-epoch stack covers 1975, 1980, …, 2025 at 5-year intervals). If meta.json documents a different epoch ordering, use that.

Cross-check: `np.corrcoef(continuous[8].ravel(), binary[40].ravel())` should be ≥ 0.90 if they represent the same year.

### Step 2: Binary delta 2015→2020

Replicate the Task 018/019/020 computation on the full unrestricted stack (no fold holdout):
```python
binary_2015 = paris_urban_stack[40]   # index 40 = year 2015 (1975 + 40 = 2015)
binary_2020 = paris_urban_stack[45]   # index 45 = year 2020
binary_delta_cells = np.sum(binary_2020 != binary_2015)
binary_added_cells  = np.sum((binary_2020 == 1) & (binary_2015 == 0))
binary_removed_cells = np.sum((binary_2020 == 0) & (binary_2015 == 1))
```

This is the full-stack equivalent of Folds A/B delta_N (≈183–198 cells per fold holdout; the full-stack number should be similar since no leakage exclusion applies here).

### Step 3: Continuous delta 2015→2020

```python
cont_2015 = paris_urban_stack_continuous[8]   # native epoch 2015
cont_2020 = paris_urban_stack_continuous[9]   # native epoch 2020
cont_delta = cont_2020 - cont_2015
```

Compute:
- `total_cont_delta`: sum of positive elements in cont_delta (m² added overall)
- `total_built_2015`: sum of cont_2015 (total m²-built in 2015)
- `cont_delta_frac`: total_cont_delta / total_built_2015 (relative growth)

### Step 4: Decompose by already-urban vs new-urban cells

```python
already_urban_2015 = binary_2015 == 1
new_urban_2020 = (binary_2020 == 1) & (binary_2015 == 0)
```

Compute:
- `cont_delta_in_already_urban`: cont_delta[already_urban_2015] — densification signal
- `cont_delta_at_new_urban`: cont_delta[new_urban_2020] — expansion signal (should overlap with binary delta)
- `cont_delta_in_non_urban`: cont_delta[~already_urban_2015 & ~new_urban_2020] — fringe signal not captured by binary

Summarise as:
| Region | N cells | Sum cont_delta (m²) | Mean cont_delta per cell | Share of total cont_delta |
|--------|---------|--------------------|--------------------------|-----------------------------|
| Already urban in 2015 | … | … | … | … |
| New urban in 2020 | … | … | … | … |
| Neither (non-urban, no new urbanisation) | … | … | … | … |

### Step 5: Distribution of continuous values in 2015

Report the histogram of `cont_2015[already_urban_2015]`:
- Mean, median, p25, p75, p95
- Fraction of already-urban cells where cont_2015 > 8000 m² (near-fully-built)
- This characterises how much headroom already-urban cells have for further increase

### Step 6: Direction 3 assessment

Write a plain-English paragraph (3–5 sentences) answering: "Does the continuous target open a viable Direction 3?"

Structure:
- What is the total continuous delta vs the binary 183–198 cells?
- Is most of the continuous delta in already-urban cells (densification) or at new-urban cells (expansion)?
- Do already-urban cells have meaningful headroom (are they not already saturated)?
- Recommendation: is regression on continuous built-up surface a viable direction to explore before the scope conversation?

---

## Acceptance Criteria

A completed task produces:
1. `runs/phase-2-5b-continuous/results.md` containing:
   - Epoch alignment verification (cross-correlation of binary and continuous 2015 layers)
   - Binary delta 2015→2020 (full-stack replication)
   - Continuous delta summary table (Steps 3–5 above)
   - Distribution of cont_2015 in already-urban cells
   - Direction 3 assessment paragraph
   - Comparison to pre-registered prediction
2. A single Python script `scripts/task022_continuous_check.py` (or notebook cell block) that can be re-run to reproduce all numbers. No notebook side-effects that break restart-and-run-all.

### Routing signal

| Outcome | Condition | Implication |
|---------|-----------|-------------|
| Direction 3 viable | cont_delta in already-urban cells > 20% of total_built_2015 AND those cells have mean cont_2015 < 7000 m² (headroom exists) | Regression on continuous surface is a new option; include in scope conversation |
| Weak signal | cont_delta in already-urban cells 5–20% of total_built_2015 OR cells are near-saturated | Architect assesses whether the magnitude justifies formulation change |
| Direction 3 not viable | cont_delta in already-urban cells < 5% of total_built_2015 OR mean cont_2015 > 8000 m² (near-saturated) | Binary formulation is adequate; conclusion from Tasks 018–020 stands |

---

## What NOT to do

- Do not train a regression model. This is characterisation only — assess whether the target change would be worth pursuing before any training.
- Do not conflate SAR and GHSL continuous values. `paris_urban_stack_continuous.npy` is GHSL-only (11 native epochs). The 2026 SAR frame does not appear here.
- Do not use the 2025 epoch (index 10) for the primary analysis. The 2025 frame is a forward extrapolation of 2015→2020 GHSL trend, not a native epoch. It has the same limitation as Fold C in Tasks 018–020. Report it as context only if needed.
- Do not report Brier score or calibration on this analysis — those require a trained model.

---

## Parallelisable with

Task 021 (fast-city signal check) — both are independent diagnostics. They can run in parallel and should complete before the scope conversation.

---

## Review requirements

ml-reviewer: confirm the Direction 3 assessment is not over-claiming. A finding that "densification signal exists" is not the same as "regression will work" — the brief asks only for a viability check, not a result. Confirm the epoch indices are correctly verified (cross-correlation check ran).

data-validator: (1) Confirm `paris_urban_stack_continuous.npy` SHA-256 matches the value in meta.json (`sha256:4aca348de857c616294881dcf701efb391947a6c57d57a8b0d80953e1643701f`). (2) **Confirm provenance:** open `02_rasters.ipynb` and verify that `paris_urban_stack_continuous.npy` is written from the raw GHS-BUILT-S raster values (m²-built per cell before any thresholding), not derived from `paris_urban_stack.npy` or any binary intermediate. The cells with value 0 should be non-urban cells from GHS-BUILT-S, not a mask-derived zero. If the notebook derives the continuous file from the binary stack by any path, flag as a blocking issue — the Task 022 check would be circular. (3) Confirm binary stack indices 40 and 45 correspond to 2015 and 2020 respectively (stack covers 1975–2026 inclusive at 1-year intervals, so 2015 = 1975 + 40). (4) Confirm continuous stack epoch indices 8 and 9 correspond to 2015 and 2020 respectively (stack covers 5-year intervals starting 1975: epoch 0=1975, 1=1980, …, 8=2015, 9=2020).
