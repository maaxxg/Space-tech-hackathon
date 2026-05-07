# home_sales freeze diagnosis

**Task:** Phase 1 Task 002  
**Date:** 2026-05-07  
**Analyst:** @developer

---

## What was checked

- **Raw input:** `data/raw/socioeconomic/home_sales.csv` — inspected every row from year 2000 onward to determine where values stop varying.
- **Preprocessing code:** `notebooks/preprocessing.ipynb` — traced the full home-sales ingestion path: monthly aggregation, momentum computation, merge with full 1970-2022 year range, and the `ffill()` / `bfill()` fill in Step 6.
- **Processed output:** `data/processed/socioeconomic.csv` — confirmed freeze in columns `home_sales_mean`, `annual_sales_total`, `home_sales_volatility`, `home_sales_yoy_pct`, `home_sales_momentum` from 2007 onward.
- **Derived columns checked:** All six direct home-sales aggregates plus all downstream engineered features that depend on them (`gdp_x_home_sales`, `employment_x_sales`, `sales_per_capita`, `sales_rolling_mean3`, `sales_rolling_std3`, `sales_vs_trend`, `cumulative_sales_growth`, `sales_stability`, `sales_acceleration`, `home_sales_mean_lag2`, `home_sales_yoy_pct_lag2`).

---

## Where the freeze is

**Primary cause: raw data truncation.** The raw file `data/raw/socioeconomic/home_sales.csv` ends at **June 2007** (row 111). No data exists in the raw CSV for July 2007 or any month in 2008-2022. The file covers:

- 1970–2000: annual rows only (one row per year, labelled `YYYY-12`)
- 2001–2007-06: monthly rows (12 months/year for 2001-2006, then Jan-Jun only for 2007)

Year 2007 is a partial year: only the first 6 months are present.

**Secondary mechanism: silent `ffill` in preprocessing.** When `preprocessing.ipynb` aggregates home-sales to annual and left-joins to `ALL_YEARS = range(1970, 2023)`, years 2008-2022 come out as NaN (no data in raw). The `df.ffill()` call in Step 6 then propagates the 2007 partial-year row forward to all 15 subsequent years. This produces the observed freeze.

**Exact freeze values (from the partial 2007 row):**

| Column | Frozen value |
|--------|-------------|
| `home_sales_mean` | 821.333... (mean of 6 monthly values: 820, 819, 818, 818, 826, 827) |
| `annual_sales_total` | 4928 (sum of 6 months — not a full-year figure) |
| `home_sales_volatility` | 4.082... (std of 6 monthly values) |
| `home_sales_yoy_pct` | -50.823... (compares 4928 to 2006's 10021 — an artifact of the half-year total) |
| `home_sales_momentum` | -6.5 (this is 2006's momentum, ffill-ed; 2007's momentum is NaN because H2 is absent) |

**Freeze starts:** year 2008 in processed output. Year 2007 itself is present but represents a half-year.

**Note on 2007 partial year:** The 2007 row in `socioeconomic.csv` is also unreliable. Its `annual_sales_total` of 4928 represents only Jan-Jun, not a full year. Its `home_sales_yoy_pct` of -50.8% is an artifact (half a year vs full year). Its `home_sales_momentum` of -6.5 is forward-filled from 2006, not computed from 2007 data.

---

## Decision

**Accept as known limitation and mask home-sales-derived features for 2007 (partial year) and 2008-2022 (no data) in model training.**

Rationale:
- The raw data gap is real. The INSEE rolling 12-month transaction series this CSV appears to represent ends at June 2007 in this extract. There is no successor data available in this file and no other home_sales raw source in the project.
- Sourcing a successor publication (e.g., updated notarial transactions from Notaires de France / CGEDD) would be a separate data-acquisition task, out of scope for Task 002.
- Do not silently smooth, interpolate, or extrapolate the freeze. The model must see NaN / mask, not a constant.
- The `ffill` in `preprocessing.ipynb` is architecturally reasonable for interior gaps (where real data exists on both sides). It is problematic for trailing gaps spanning 15 years. However, fixing it would produce NaN in the output for 2008-2022, which the model cannot consume as-is. The correct fix is to propagate the mask to the feature matrix (Task 010).

**Columns that must be masked (set to NaN or excluded) for years >= 2007 in `feature_matrix.npy`:**

Direct aggregates:
- `home_sales_mean`
- `annual_sales_total`
- `home_sales_volatility`
- `home_sales_yoy_pct`
- `home_sales_momentum`

Engineered features derived entirely or substantially from home_sales:
- `gdp_x_home_sales`
- `employment_x_sales`
- `sales_per_capita`
- `sales_rolling_mean3` (contaminated from 2007 onward; rolling includes 2007 partial values)
- `sales_rolling_std3`
- `sales_vs_trend`
- `cumulative_sales_growth`
- `sales_stability`
- `sales_acceleration`
- `home_sales_mean_lag2` (contaminated from 2009 onward; lag-2 of frozen 2007 value)
- `home_sales_yoy_pct_lag2` (contaminated from 2009 onward)

Features with partial contamination (contain non-home-sales components too):
- None identified — `gdp_x_home_sales` and `employment_x_sales` are products so one constant factor doesn't collapse them to constant, but they do lose their housing-market signal from 2008 onward.

**Recommended mask column for Task 010:** Add `home_sales_data_valid` (boolean, 1 for years 1970-2006, 0 for 2007-2026) to `feature_matrix.npy` so downstream model training can exclude or down-weight these columns during the freeze window.

### Lag contamination

The lag-2 features `home_sales_mean_lag2` and `home_sales_yoy_pct_lag2` carry contamination from the frozen 2007 value through 2009, not from 2007 directly. Specifically:

- `home_sales_mean_lag2` at year 2009 = `home_sales_mean` at year 2007 (partial-year frozen value).
- `home_sales_yoy_pct_lag2` at year 2009 = `home_sales_yoy_pct` at year 2007 (artifact -50.8% value).

This means a per-feature contamination cutoff (e.g., masking direct aggregates from 2007, lag features from 2009) would produce an inconsistently sparse mask. The conservative global cutoff for **all 13 home-sales-derived columns** is `year < 2007`, i.e., years **1970-2006 inclusive** are valid.

Task 010 must use `year < 2007` as the valid-data boundary for ALL 13 columns, not per-feature cutoffs. The `home_sales_data_valid` flag must therefore be:

- **1** for years 1970-2006
- **0** for years 2007 onward (including 2007 itself, 2008-2022, and extension years 2023-2026)

---

## Implications for downstream tasks

### Task 009 (extend socioeconomic to 2026)

Task 009 extends `socioeconomic.csv` from 2022 to 2026 to cover the SAR-canonical years. For home_sales specifically:

- The raw gap already covers 2008-2022, so extending to 2026 does not change the situation for home_sales — it is already frozen/absent for all years in the extension window.
- Task 009 should NOT attempt to extrapolate or forecast home_sales values for 2023-2026. Leave them as NaN in the extended CSV, or carry forward the flag that these values are masked.
- Task 009 can safely extend all other columns (GDP, population, unemployment) using the same methodology for 2023-2026 without special treatment.
- The `home_sales_data_valid` flag should cover 2023-2026 as well (value = 0 for all extension years).

### Task 010 (re-baseline, feature matrix)

Task 010 constructs `feature_matrix.npy` from the processed data. For home_sales:

- Add a `home_sales_data_valid` binary column (or equivalently a boolean mask array) to the feature matrix, set to 1 for years 1970-2006 and 0 for 2007 onward (including the extension years 2023-2026).
- When training the model on years where `home_sales_data_valid = 0`, either (a) zero-out / drop the 13 home-sales-derived columns, or (b) use the mask as an additional input channel so the model can learn to disregard those features.
- Option (a) — zero or drop — is simpler and sufficient given the small number of affected features.
- The 1970-2006 window (37 years) has valid home_sales data and should be trained on normally.
- The model's existing 20+ other features (GDP, population, unemployment, morphological) are unaffected and valid for the full timeline.

---

## SHA-256 of `data/processed/socioeconomic.csv`

**Before this investigation (no code changed):** `5bc03fa791e63fed507021240b6a1ad54dad3998e630511156ea54586d2f929e`

No code change was made to `preprocessing.ipynb` or the processed output. The decision is to mask in the feature matrix (Task 010), not to regenerate `socioeconomic.csv`. The SHA-256 above remains current.
