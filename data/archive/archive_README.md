# Archive

This directory holds **superseded artefacts from earlier project states**, kept for reproducibility and reference. After Phase 1 lands, this directory is **read-only** — do not modify, regenerate, or delete files here without explicit task approval.

## What's here

After Phase 1 restructure, the following files should be present:

- `synthetic_paris_urban_stack.npy` — the original procedurally-generated urban masks for 1970–2022. 53 ellipse-based masks generated in `02_rasters.ipynb` from morphological statistics. Replaced in the active pipeline by GHSL-derived masks (1975–2020) plus SAR-derived masks (2021–2026).
- `synthetic_static_priors.npy` — the original synthetic static priors (smooth Gaussian decays from grid centre, single diagonal Seine line, gradient-magnitude slope). Replaced by real OSM + DEM + GHS-BUILT-H + GHS-POP priors.
- `synthetic_city_expansion_timeseries.csv` — morphological feature time series extracted from the synthetic masks above. **Was previously misplaced in `data/raw/`.** Phase 1 moved it here. Replaced in the active pipeline by `data/processed/timeseries.csv` re-extracted from real GHSL masks.
- (potentially) `synthetic_socioeconomic.csv` — only present if the pre-Phase-1 socioeconomic file differs from the post-Phase-1 version due to the home_sales investigation outcome.

## Why we keep them

Two reasons, both legitimate:

1. **Phase 0 reproducibility.** The Phase 0 baseline study (`runs/phase-0-baseline/`) was run on these synthetic artefacts. Without them, Phase 0 results cannot be regenerated bit-identically. Determinism is a stated invariant of this project.
2. **A/B comparison.** During Phase 1 and Phase 2, it may be useful to verify how the deep model behaves on synthetic vs real data. Having both stacks available makes this a one-line dataloader change instead of a regenerate-from-scratch operation.

## Read-only policy

After Phase 1:

- **Do not modify** any file in this directory.
- **Do not regenerate** these files. They reflect the project state as of Phase 0 / pre-Phase-1 and should not change.
- **Do not delete** without explicit approval — both reasons above remain valid throughout the project.
- **Do not add** new files here unless they're being archived from active use (e.g., a future phase supersedes another artefact). Adding files here is a documented action, not a casual one.

## What does NOT belong here

- Real data — that lives in `data/raw/` (downloaded sources) or `data/processed/` (pipeline outputs).
- Intermediate processing artefacts — those live in `data/interim/` and are deleted/regenerated freely.
- Run results, model checkpoints, logs — those live in `runs/` and are managed by the experiments-tracking workflow.

## Pipeline references

These files are NOT read by any notebook in the active pipeline. They are reference material only. If a future task wants to load them, the loading code is one-off and explicit (`numpy.load("data/archive/synthetic_paris_urban_stack.npy")`), never wired into `02_rasters.ipynb` or downstream notebooks.
