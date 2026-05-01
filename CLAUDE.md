# CLAUDE.md

## Project

Paris urban expansion forecasting pipeline. Predicts spatial probability heatmaps (128×128 per year) of urban growth, with the goal of animating past + extrapolated futures in a Leaflet.js frontend.

**Status:** Solo research/exploration project. Possible handover to a buyer at some indefinite later point — keep code readable and reproducible, but do **not** add buyer-specific overhead (formal docs, packaging, CI, deployment scripts) unless explicitly tasked. YAGNI applies.

## Stack

- Python ML pipeline in Jupyter notebooks (5 notebooks, ordered)
- PyTorch for the model (`CityExpansionModel`: BiLSTM → Polar Decoder → CNN)
- NumPy / Pandas / rasterio / geopandas for data plumbing
- Leaflet.js frontend (static `index.html`)
- Data sources: GHSL (target), OSM, SRTM/Copernicus DEM, four socioeconomic CSVs

## Pipeline (canonical order)

1. `preprocessing.ipynb` → `socioeconomic.csv` (merge + feature engineering)
2. `01_morphological.ipynb` → `timeseries.csv` (morphological features)
3. `02_rasters.ipynb` → `paris_urban_stack.npy [T×128×128]`, `static_priors.npy [128×128×5]`, `feature_matrix.npy [T×F]`, `meta.json`
4. `03_model.ipynb` → `best_model.pt`, `heatmaps.npy [T×128×128]`
5. `04_future.ipynb` → `paris_expansion.json` (geo-referenced export)
6. `index.html` → Leaflet animation

## Known issues (live, diagnosed)

These are not bugs to chase casually — they're the structural problems the phased plan exists to address:

1. **Synthetic labels** — urban masks are procedurally generated from morphological stats, not real segmentation. The pipeline is currently learning its own data-generating process. Highest-priority fix.
2. **Synthetic static priors** — road density, elevation, slope, water mask are also synthetic.
3. **Tiny dataset** — 13 rows current, 53 target. Augmentation alone won't fix this.
4. **BiLSTM train/inference mismatch** — bidirectional at training, no future context at inference.
5. **Spatial augmentation breaks directional features** — H-flip on labels while keeping directional feature components is contradictory signal.
6. **OOD forecast** — autoregressive `year_norm > 1` is unseen during training.
7. **Constant-output collapse** — historically caused by α=0.90. Current fix (α=0.75, WINDOW=8, year_norm, dropout 0.2, weight_decay 1e-5) is stable but fragile — five things load-bearing simultaneously.
8. **No uncertainty quantification** — point estimates only.

## Working backlog

The detailed phase roadmap — goals, decision rules, dependencies, parallelization, status — lives in `plan.md` at the project root. **Read it before planning anything.**

Brief summary (full detail in `plan.md`):

- **Phase 0** — Baselines and diagnostics
- **Phase 1** — Real data: GHSL + OSM/DEM **(load-bearing — gates everything downstream)**
- **Phase 2** — Structural fixes
- **Phase 3** — Multi-city pretraining
- **Phase 4** — Forecast restructuring
- **Phase 5** — Uncertainty
- **Phase 6** — Frontend redesign
- **Phase 7** — Optional architecture experiments

Per-task Task Briefs (written by @architect) live under `misc/coding-team/<topic>/NNN-task-title.md`.

Until Phase 1 lands, every other improvement is polishing a circular pipeline. Don't get out of phase order without architect signoff.

## Conventions

- **Notebooks are the deliverable.** No `src/` refactor unless explicitly tasked.
- **Reproducibility is non-negotiable.** Set seeds at the top of every training cell. Use deterministic dataloaders. Pin random state for splits. Record dataset versions/dates.
- **Restart-and-run-all must work** for any notebook before declaring it done. Hidden cell-execution-order state is a bug.
- **Metrics are the unit of progress.** Every experiment records: val IoU, val F1, calibration, full run config, seed(s), runtime. Single-seed numbers don't count for important comparisons — use 3–5 seeds minimum.
- **Compare to baseline.** If a change doesn't beat the Phase 0 logistic regression, it doesn't ship.
- **Data lineage matters.** When a transformation runs (CRS reproject, multi-city merge, etc.), record source dataset version and download date in `meta.json`. The data-validator will check.
- **No giant outputs in git.** Strip notebook outputs before committing (`nbstripout` or manual). The .npy / .pt artifacts are gitignored.
- **Naming**: notebook prefixes are sequential (`01_`, `02_`, ...). New notebooks fit the existing scheme.

## What NOT to do

- Don't add pytest/unit-test infrastructure for notebook code. Validation is "restart and run + sanity-check outputs", not `pytest`.
- Don't add pre-commit, mypy, ruff configs, or CI. Solo research, not production.
- Don't refactor working code unless the architect tasks it. YAGNI is strict here — exploration moves faster without speculative cleanup.
- Don't ship a single-seed result as a comparison claim.
- Don't run more than one phase in parallel without architect signoff (some phases can overlap — see plan — but the architect decides).
- Don't add new dependencies without sanity-checking maintenance status, install size, and training-time impact.
- Don't trust your training run if you haven't compared val metrics against the logistic regression baseline.

## Agent workflow

Four agents, all coordinated by @architect:

- **@architect** — discovery, planning, Task Brief authoring, drives the loop. Never writes code.
- **@developer** — implements one task at a time. Triggers parallel review.
- **@ml-reviewer** — checks ML-specific correctness: leakage, reproducibility, numerical stability, loss formulation, train/inference parity, honest reporting.
- **@data-validator** — checks data pipeline correctness: CRS, spatial/temporal alignment, value ranges, determinism, lineage.

Both reviewers must approve before @developer reports completion to @architect. Full responsibilities in individual agent files.

## Pointers

- Original architectural rationale and known-weaknesses analysis: see project notes / earlier conversation
- Data sources to add in Phase 1: GHSL (JRC, Mollweide → reproject), OSM (Overpass or Geofabrik extract), SRTM 30m or Copernicus DEM
