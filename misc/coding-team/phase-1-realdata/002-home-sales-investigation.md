# Task 002 — Investigate home_sales freeze

## Goal

Determine whether the `home_sales` 2007+ value freeze (known issue #14) originates in the raw INSEE-equivalent CSV or is introduced by `notebooks/preprocessing.ipynb`. Document the finding, decide whether to mask or accept, and update `data/raw/socioeconomic/README.md` accordingly.

## Context

The `home_sales_mean` column in `data/processed/socioeconomic.csv` flatlines at the same constant from 2007 onward. We don't yet know whether this is a real source-data issue (publisher methodology change / publication stopped) or a bug introduced by the preprocessing pipeline. This must be diagnosed before Task 008 re-extracts morphological features and Task 010 re-baselines, because home_sales is a feature the model trains on.

## Decisions baked in

- This is an investigation task, not a fix task. The deliverable is a finding + a documented decision, not a code change to the source data.
- If the freeze is in raw → document, do not silently smooth or extrapolate.
- If the freeze is in `preprocessing.ipynb` → fix the bug.
- The acceptable outcomes per Q9 (above) for the 2023–2026 socioeconomic gap are handled in Task 009; this task ONLY answers "where does the 2007+ freeze come from."

## Inputs

- `data/raw/socioeconomic/home_sales.csv` (post Task 001 rename) — 1970–2022 raw values.
- `notebooks/preprocessing.ipynb` — current preprocessing pipeline.
- `data/processed/socioeconomic.csv` — current output, where the freeze is observed.

## Outputs

- **Finding section** appended to `data/raw/socioeconomic/README.md` with these required subheads:
  - "What was checked" — what column(s), what years, what tool(s) used.
  - "Where the freeze is" — `raw` or `preprocessing.ipynb`. Include the exact value that flatlines and the year it starts.
  - "Decision" — one of: (a) document and accept as known limitation, (b) fix preprocessing bug (if introduced there), (c) mask home_sales-derived features post-freeze-year in model training.
  - "Implications for downstream tasks" — does Task 009 (extend socioeconomic to 2026) need different treatment for home_sales vs other columns? Does Task 010's feature matrix need a mask column?
- If the freeze is in `preprocessing.ipynb`: a bug-fix commit to that notebook, with the freeze removed from `data/processed/socioeconomic.csv`. Verify by re-running and confirming the affected column varies post-2007.
- A small one-page note at `data/raw/socioeconomic/home_sales_diagnosis.md` is OK if the README would get cluttered, but the README must at minimum link to it and state the conclusion.

## Acceptance criteria

1. **Source of freeze identified.** README states unambiguously whether the freeze is in raw or in `preprocessing.ipynb`, with a one-line evidence trail (e.g., "raw home_sales.csv rows 2007–2022 all show value=X" or "preprocessing.ipynb cell N applies a forward-fill that triggers when …").
2. **If preprocessing bug:** fixed, `data/processed/socioeconomic.csv` regenerated, the affected column has non-trivial variance (across-year std > 0) in 2007–2022.
3. **If raw freeze:** decision documented (mask / accept / source successor publication). If mask: which column(s), which years. This decision is consumed by Task 009 and Task 010.
4. **README updated** with the four required subheads above.
5. No silent smoothing, interpolation, or extrapolation introduced. Honest representation of the data.

## Dependencies

- Task 001 (renames must be done so `home_sales.csv` is at the canonical path).

## Effort

0.5 day.

## Reviewers

- **@data-validator** (primary): finding traceable to raw CSV inspection, README updated correctly, decision recorded in a place Task 009/010 can read.
- **@ml-reviewer** (light): if mask decision is made, the implication for the feature matrix (Task 010) is clearly written.
