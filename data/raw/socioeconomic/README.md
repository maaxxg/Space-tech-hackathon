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

## Known issue: home_sales freeze (2007 onward)

The `home_sales` series shows constant values from 2007 onwards in the downstream `socioeconomic.csv` produced by `preprocessing.ipynb`. Specifically:

- `home_sales_mean = 821.333...` (constant from 2007 to at least 2022)
- `home_sales_yoy_pct = -50.82...` (constant)
- `annual_sales_total = 4928` (constant)

There is also an apparent unit/methodology change around 2001 (`annual_sales_total` jumps from ~580 to ~9491).

**Status: under investigation.** Two possibilities:

1. **The freeze is in the raw `home_sales.csv` itself.** Most likely cause: the original publishing source stopped, methodology changed, or data was forward-filled at ingest time. The 2001 jump suggests methodology changes are not unprecedented for this series.
2. **The freeze is introduced by `preprocessing.ipynb`.** Less likely but possible — some forward-fill or rolling-window behaviour in the feature engineering could produce constant outputs from a partially-missing input.

**Action:** Phase 1 includes a small investigation task. Open this file, find when values actually flatline, and update this README with the outcome:

- If freeze is in raw → document explicitly, decide whether to (a) drop home_sales features post-2007 from `socioeconomic.csv`, (b) accept the freeze as a known limitation documented in `data/processed/meta.json`, or (c) source a successor publication if one exists.
- If freeze is introduced by `preprocessing.ipynb` → fix the bug.

Until this is resolved, downstream models trained on `socioeconomic.csv` are seeing 16+ years of constant home-sales features. That's not catastrophic — the deep model has 20+ other features and will mostly route around this one — but it should be cleaned up rather than papered over.

## Pipeline integration

`preprocessing.ipynb` reads these four CSVs, performs feature engineering (rolling means/std, lags, accelerations, interactions, per-capita ratios, cumulative changes), and produces `data/processed/socioeconomic.csv` with ~40 derived columns. The exact transformations are documented in the notebook itself.

The model (`03_model.ipynb`) reads only the processed file, never these raw CSVs directly. The 21-feature subset used at training time is a curated selection, not the full ~40 columns.

## Do not

- Do not modify these files in place — treat as read-only raw inputs.
- Do not paper over the home_sales freeze without explicit decision documented above.
- Do not delete columns from raw without first confirming nothing in `preprocessing.ipynb` depends on them.
