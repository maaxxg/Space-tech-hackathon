# CLAUDE.md

## Project

Paris urban expansion forecasting pipeline. Predicts spatial probability heatmaps (128×128 per year) of urban growth, with the goal of animating past + extrapolated futures in a Leaflet.js frontend.

**Status:** Solo research/exploration project. Possible handover to a buyer at some indefinite later point — keep code readable and reproducible, but do **not** add buyer-specific overhead (formal docs, packaging, CI, deployment scripts) unless explicitly tasked. YAGNI applies.

## Stack

- Python ML pipeline in Jupyter notebooks (5 notebooks, ordered)
- PyTorch for the model (`CityExpansionModel`: BiLSTM → Polar Decoder → CNN)
- NumPy / Pandas / rasterio / geopandas for data plumbing
- Leaflet.js frontend (static `index.html`)
- Data sources: GHSL (target for 1975–2020), Sentinel-1 SAR (already real for 2014–2026), OSM, SRTM/Copernicus DEM, four socioeconomic CSVs

## Pipeline (canonical order)

1. `preprocessing.ipynb` → `socioeconomic.csv` (merge + feature engineering)
2. `01_morphological.ipynb` → `timeseries.csv` (morphological features)
3. `02_rasters.ipynb` → `paris_urban_stack.npy [T×128×128]`, `static_priors.npy [128×128×5]`, `feature_matrix.npy [T×F]`, `meta.json`
4. `03_model.ipynb` → `best_model.pt`, `heatmaps.npy [T×128×128]`
5. `04_future.ipynb` → `paris_expansion.json` (geo-referenced export)
6. `index.html` → Leaflet animation

## Data status

The urban-mask record is **dual-source** and partially synthetic:

- **1970–2013 (synthetic, to be replaced):** ellipse-based procedural masks generated in `02_rasters.ipynb` from morphological statistics. This is the circular-data problem.
- **2014–2026 (real):** Sentinel-1 SAR Urban false-colour composites in `data/satellite-images/`, R-channel-thresholded into binary masks. Already real ground truth.
- **Phase 1 plan:** GHSL fills 1975–2013 as the canonical source. SAR remains canonical for 2021–2026 (GHSL doesn't extend that far). 2014–2020 is the GHSL/SAR overlap window — GHSL is canonical for consistency, SAR is the cross-check.

## CRISP context

CRISP ("Cities and Rural Integrated Spatial Projections", Spinlab/VU Amsterdam, 2024) is the established benchmark for global gridded urban forecasting, used by JRC for the 2025 World Urbanisation Prospects. Its lineage matters because it shares ground with us:

- 1950–1970: backcasting from national-definition urban data
- 1975–2020: **GHSL directly** (same source we plan to use)
- 2020–2100: CRISP model at 1km² resolution

The project is positioned as a higher-resolution (~80–100m), interactive, locally-tuned Paris view, calibrated *against* CRISP — not a replacement for it. CRISP appears as: optional Phase 1 ingestion, Phase 4 forecast comparison, Phase 6 visualisation overlay.

## Known issues (live, diagnosed)

These are not bugs to chase casually — they're the structural problems the phased plan exists to address. Items marked **[carry-forward]** were re-confirmed by Phase 0 results.

1. **Synthetic labels for 1970–2013** — ellipse masks procedurally generated from morphological stats. Phase 0 confirmed: per-pixel LR with lag features beats the deep model 0.94 vs 0.47 IoU on this synthetic data. Highest-priority fix; Phase 1 replaces with GHSL.
2. **Synthetic static priors** — road density, elevation, slope, water mask are all synthetic. Phase 1 replaces with OSM + DEM.
3. **Tiny dataset** — 13 real years (2014–2026) currently; ~52 years total once GHSL fills the gap. Augmentation alone won't fix this; multi-city pretraining (Phase 3) is the planned mitigation.
4. **Deep model has no lag-of-mask inputs [carry-forward].** LR's win in Phase 0 wasn't only synthetic-data circularity — LR had `urban_{t-1,2,3}` as features, the deep model didn't see them at all. Phase 2 top-priority task: add these as channels to the CNN refinement stage. Without this, even on real GHSL data the deep model is fighting LR with one hand tied.
5. **BiLSTM train/inference mismatch** — bidirectional at training, no future context at inference. Phase 2 fix: switch to unidirectional.
6. **Spatial augmentation breaks directional features** — H-flip on labels while keeping directional feature components is contradictory signal. Phase 2 fix: drop spatial augmentation.
7. **OOD forecast** — autoregressive `year_norm > 1` is unseen during training. Phase 4 fix: drop year as input, decouple feature forecasting (classical) from spatial generation.
8. **Constant-output collapse risk** — historically caused by α=0.90. Current fix (α=0.75, WINDOW=8, year_norm, dropout 0.2, weight_decay 1e-5) was confirmed stable in Phase 0 (across-seed pixel std = 0.049, no collapse), but five things are load-bearing simultaneously. Phase 2 monotonicity + area-constraint losses are intended to make this less fragile.
9. **Calibration is poor [carry-forward].** Phase 0 reliability diagram showed ECE = 0.196 for the deep model vs ~0.012 for LR. Phase 2 fixes may improve this; Phase 5 must check and post-hoc calibrate (temperature scaling / isotonic) before building uncertainty estimates on top.
10. **Checkpoint selection by val_loss, not val_IoU [carry-forward].** Best val_loss checkpoint may not be best val_IoU checkpoint. Small Phase 2 task to switch.
11. **Architecture not yet validated [new].** Polar+LSTM is a strong prior with no evidence yet of pulling its weight against simpler alternatives. Phase 2.5 (promoted from old Phase 7) tests U-Net + CA before the heavy Phase 3 pretraining commitment.
12. **No uncertainty quantification** — point estimates only. Phase 5 addresses with MC Dropout + ensemble, optionally conformal.

## Working backlog

The detailed phase roadmap — goals, decision rules, dependencies, parallelization, status — lives in `plan.md` at the project root. **Read it before planning anything.**

Brief summary (full detail in `plan.md`):

- **Phase 0** — Baselines and diagnostics **[done, 2026-05-01]**
- **Phase 1** — Real data: GHSL + OSM/DEM, optional CRISP ingestion **(load-bearing — gates everything downstream)**
- **Phase 2** — Structural fixes (lag-of-mask inputs are top priority)
- **Phase 2.5** — Architecture sanity check (U-Net, CA) — **promoted from old Phase 7**
- **Phase 3** — Multi-city pretraining
- **Phase 4** — Forecast restructuring (incl. CRISP forecast comparison)
- **Phase 5** — Uncertainty (with calibration check first)
- **Phase 6** — Frontend redesign (with optional CRISP overlay)

Per-task Task Briefs (written by @architect) live under `misc/coding-team/<topic>/NNN-task-title.md`. Phase 0 Task 001 (multi-seed) and Task 002 (LR baseline) are already in `misc/coding-team/phase-0-baseline/`; their results are in `runs/phase-0-baseline/`.

Until Phase 1 lands, every other improvement is polishing a partially-circular pipeline. Don't get out of phase order without architect signoff.

## Conventions

- **Notebooks are the deliverable.** No `src/` refactor unless explicitly tasked.
- **Reproducibility is non-negotiable.** Set seeds at the top of every training cell. Use deterministic dataloaders (`torch.use_deterministic_algorithms(True)` works for this codebase — Phase 0 confirmed). Pin random state for splits. Record dataset versions/dates and SHA-256 hashes of input arrays.
- **Restart-and-run-all must work** for any notebook before declaring it done. Hidden cell-execution-order state is a bug.
- **Metrics are the unit of progress.** Every experiment records: val IoU, val F1, calibration (ECE / Brier), full run config, seed(s), git SHA, runtime, input file hashes. Single-seed numbers don't count for important comparisons — use 3–5 seeds minimum.
- **Compare to baseline.** Every change is multi-seed compared against the LR floor (Phase 0 numbers, or the Phase 1 re-baseline once that lands) and against CRISP outputs where available.
- **Data lineage matters.** When a transformation runs (CRS reproject, multi-city merge, etc.), record source dataset version and download date in `meta.json`. Dual-source temporal segmentation (GHSL vs SAR) must be explicit. The data-validator will check.
- **No giant outputs in git.** Strip notebook outputs before committing (`nbstripout` or manual). The .npy / .pt artifacts are gitignored.
- **Naming**: notebook prefixes are sequential (`01_`, `02_`, ...). New notebooks fit the existing scheme. Phase 0 baseline lives in `00_baseline_logreg.ipynb`.

## What NOT to do

- Don't add pytest/unit-test infrastructure for notebook code. Validation is "restart and run + sanity-check outputs", not `pytest`.
- Don't add pre-commit, mypy, ruff configs, or CI. Solo research, not production.
- Don't refactor working code unless the architect tasks it. YAGNI is strict here — exploration moves faster without speculative cleanup.
- Don't ship a single-seed result as a comparison claim.
- Don't run more than one phase in parallel without architect signoff (some phases can overlap — see plan — but the architect decides).
- Don't add new dependencies without sanity-checking maintenance status, install size, and training-time impact.
- Don't trust your training run if you haven't compared val metrics against the LR baseline (and CRISP, where ingested).
- Don't cite Phase 0 numbers in forward-looking claims about model quality — they're on synthetic data and serve only as collapse-detection / pipeline-shakedown / worst-case-floor.
- Don't silence GHSL/SAR overlap disagreement in 2014–2020 — if it's there, it's a finding, not a problem to hide.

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
- Phase 0 results: `runs/phase-0-baseline/results.md` and `runs/phase-0-baseline/meta.json`
- CRISP reference: van der Wielen & Koomen 2024, "Calibration of the CRISP model: A global assessment of local built-up area presence", Spinlab Research Memorandum vol. 25
