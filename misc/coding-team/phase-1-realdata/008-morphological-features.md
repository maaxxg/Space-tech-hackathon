# Task 008 — Re-extract morphological features from real urban masks

## Goal

Run `notebooks/01_morphological.ipynb` against `data/processed/paris_urban_stack.npy` (the dual-source 1975–2026 stack from Task 007) to produce `data/processed/timeseries.csv`, replacing the synthetic-era feature time series.

## Context

`01_morphological.ipynb` extracts per-year morphological features (centroid drift, area, perimeter, fractal dimension, etc.) from binary urban masks. On synthetic ellipse masks these features were trivially well-behaved; on real (irregular, multi-component) Paris boundaries some features will behave differently. **That's expected.** The task is to run the notebook against real data and surface the deltas, not to "fix" features that look unfamiliar.

## Frame shape note

`(H, W)` matches `_frame.json` from Task 003 — by default 256×256 at 100m, fallback 128×128 at 100m. Morphological features computed on a `[H, W]` uint8 mask must be invariant to the frame shape choice in form (same feature names, same column order); only their numeric values will differ between default and fallback frames.

## Decisions baked in

- **Same notebook, same feature definitions.** Do not change the morphological feature math in this task. Differences come from the input data, not the computation.
- **Year coverage:** all 52 years 1975–2026, matching `paris_urban_stack.npy`.
- **Output location:** `data/processed/timeseries.csv` (replaces the misplaced/archived synthetic file).
- **Multi-component handling:** real Paris masks will have multiple connected components in some years. If `01_morphological.ipynb` currently assumes a single component (likely, since synthetic data was a single ellipse), the notebook must handle multi-component cases by **summing area, summing perimeter, and computing fractal dimension on the union mask**. Centroid is the area-weighted centroid of all components. Document the multi-component handling in the notebook header. This is a small, well-defined extension — not a re-design.
- **NaN policy:** if a feature is undefined for a year (e.g., zero-area mask, which shouldn't happen but defensively), record NaN rather than zero. Loss masking in Task 010 honours NaN.
- **`morphological_data_valid` flag:** `timeseries.csv` includes a `morphological_data_valid` column — value `1` for years 1975–2025, value `0` for year 2026. Rationale: the 2026 year uses the SAR-canonical mask which has confirmed geo-alignment uncertainty (IoU 0.32 vs GHSL 2025, see `runs/phase-1-realdata/overlap_report.md` section 4). The flag allows Task 010 and Phase 2 training code to mask 2026 from loss without removing the row. Parallel to `home_sales_data_valid` from Task 002.

## Inputs

- `data/processed/paris_urban_stack.npy` — `[52, H, W]` uint8 ∈ {0, 1}, from Task 007.
- `notebooks/01_morphological.ipynb` — current notebook, possibly with synthetic-era assumptions.

## Outputs

- `data/processed/timeseries.csv` — one row per year 1975–2026 (52 rows), columns = `year`, `morphological_data_valid`, [morphological features as defined in `01_morphological.ipynb`]. Year column required.
- Updated `notebooks/01_morphological.ipynb` with multi-component handling if needed.
- A short delta report appended as a markdown cell at the bottom of `01_morphological.ipynb` listing:
  - Feature names with mean and std on real masks (1975–2026).
  - For each feature, **a one-line note** if its behaviour differs qualitatively from the synthetic-era version (e.g., "centroid_x is no longer monotonically drifting east; real masks expand isotropically until ~2000 then bias east").
  - The names of any features that are essentially constant on real data (std < 5% of mean) — flagged for potential removal in Task 010 if they don't add signal. (Don't remove here — surface for downstream decision.)

## Acceptance criteria

1. **`timeseries.csv` has 52 rows**, year column ranges 1975–2026 inclusive, no missing year.
2. **No NaN/Inf in features** unless explicitly justified by the NaN policy above. Per-column NaN count reported in the developer summary.
3. **Restart-and-run-all** of `01_morphological.ipynb` works against the real-mask input.
4. **Delta report present** at the bottom of the notebook, all required content from "Outputs" above.
5. **No synthetic-era code path active.** The notebook reads only from `data/processed/paris_urban_stack.npy`, never from `data/archive/`.
6. **Determinism.** Re-running produces byte-identical `timeseries.csv`.
7. **`morphological_data_valid` column present.** Value `1` for all rows 1975–2025, value `0` for row 2026. data-validator confirms.

## Non-goals / Later

- No new features. Don't add dispersion / Theil-Sen / convex-hull-deficit etc. here — that's a Phase 2 model-improvement question, not a Phase 1 data question.
- No feature pruning. Even if a feature looks redundant on real data, keep it; Task 010 / Phase 2 will decide.
- No multi-city features (those come in Phase 3).

## Dependencies

- Task 007 (final urban stack).

## Effort

1 day (depends on how much the multi-component handling needs to be added; could be 0.5 day if it already works).

## Reviewers

- **@data-validator** (primary): row count, year coverage, no missing values beyond NaN policy, restart-and-run-all, determinism, `morphological_data_valid` column values.
- **@ml-reviewer**: multi-component handling is correct (no double-counting, no off-by-one), delta report is honest about differences from synthetic.
