# Socioeconomic data

This directory contains four CSV files providing real socioeconomic time series for Paris / Île-de-France, used as input features by the model.

## Files

- `population.csv` — annual population counts
- `gdp.csv` — annual GDP (units to be confirmed in raw file)
- `unemployment.csv` — annual unemployment rate (%)
- `home_sales.csv` — home-sales data (see known issue below)

## Sources

All four series are derived from real data from INSEE (Institut national de la statistique et des études économiques) or equivalent French statistical agencies. Coverage runs nominally 1970–2026, though some series may have publishing delays for the most recent 1–2 years.

**Source URLs and download dates need to be documented per file** — this README should be updated during Phase 1 with the exact provenance of each CSV. If the original download script or URLs have been lost, that's a finding worth surfacing to the @data-validator agent.

## Known issue: home_sales freeze (2007 onward) — DIAGNOSED

**See full diagnosis in `home_sales_diagnosis.md`.** Summary below.

### What was checked

`data/raw/socioeconomic/home_sales.csv` was inspected row-by-row for years 2000 onward. `notebooks/preprocessing.ipynb` was traced end-to-end: monthly-to-annual aggregation, momentum computation, left-join to full 1970-2022 year range, and the `ffill()` / `bfill()` fill step. The processed output `data/processed/socioeconomic.csv` was confirmed to show the freeze.

### Where the freeze is

**The raw CSV ends at June 2007** (row 111 of `home_sales.csv`). No data exists in the raw file for July 2007 or any year from 2008-2022. Year 2007 is a partial year (6 months only). When `preprocessing.ipynb` left-joins the aggregated sales to `ALL_YEARS = range(1970, 2023)`, years 2008-2022 are NaN. The `df.ffill()` call in Step 6 propagates the partial-2007 row forward 15 years, producing the freeze.

Exact frozen values (from the partial 2007 row, forward-filled to 2008-2022):
- `home_sales_mean = 821.333...` (mean of Jan-Jun 2007)
- `annual_sales_total = 4928` (sum of only 6 months, not a full-year figure)
- `home_sales_volatility = 4.082...`
- `home_sales_yoy_pct = -50.823...` (artifact: half-year 2007 vs full-year 2006)
- `home_sales_momentum = -6.5` (forward-filled from 2006; 2007's momentum is NaN because H2 is absent)

The freeze starts in year **2008** in the processed output. Year **2007 itself is also unreliable** (partial year, half-year totals).

### Decision

**Accept as known limitation. Mask home-sales-derived features for 2007 (partial year) and 2008 onward in model training.**

The raw data gap is real — the raw CSV simply ends at June 2007. No successor source is available in this extract. There is nothing to fix in preprocessing for this period. Do not extrapolate or silently forward-fill. The mask must propagate to the feature matrix.

Columns to mask (years >= 2007): `home_sales_mean`, `annual_sales_total`, `home_sales_volatility`, `home_sales_yoy_pct`, `home_sales_momentum`, and all engineered features derived from them. Full list in `home_sales_diagnosis.md`.

### Implications for downstream tasks

- **Task 009 (extend to 2026):** Do not forecast or extrapolate home_sales for 2023-2026. Leave as NaN. All other columns (GDP, population, unemployment) can be extended normally.
- **Task 010 (feature matrix):** Add a `home_sales_data_valid` binary mask column to `feature_matrix.npy` (1 for years 1970-2006, 0 for 2007 onward). When training, zero-out or drop the 13 home-sales-derived feature columns for years where the mask is 0. The 1970-2006 window (37 years) has valid data and trains normally. Full column list and rationale in `home_sales_diagnosis.md`.

## Pipeline integration

`preprocessing.ipynb` reads these four CSVs, performs feature engineering (rolling means/std, lags, accelerations, interactions, per-capita ratios, cumulative changes), and produces `data/processed/socioeconomic.csv` with ~40 derived columns. The exact transformations are documented in the notebook itself.

The model (`03_model.ipynb`) reads only the processed file, never these raw CSVs directly. The 21-feature subset used at training time is a curated selection, not the full ~40 columns.

## Do not

- Do not modify these files in place — treat as read-only raw inputs.
- Do not paper over the home_sales freeze without explicit decision documented above.
- Do not delete columns from raw without first confirming nothing in `preprocessing.ipynb` depends on them.
