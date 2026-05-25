# CLAUDE.md

## Project

Paris urban expansion forecasting pipeline. Predicts spatial probability heatmaps (256×256 per year) of urban growth, with the goal of animating past + extrapolated futures in a Leaflet.js frontend.

**Status:** Solo research/exploration project. Possible handover to a buyer at some indefinite later point — keep code readable and reproducible, but do **not** add buyer-specific overhead (formal docs, packaging, CI, deployment scripts) unless explicitly tasked. YAGNI applies.

## Stack

- Python ML pipeline in Jupyter notebooks (5 notebooks, ordered)
- PyTorch for the model (`CityExpansionModel`: BiLSTM → Polar Decoder → CNN)
- NumPy / Pandas / rasterio / geopandas for data plumbing
- Leaflet.js frontend (static `index.html`)
- Data sources: GHS-BUILT-S R2023A (canonical urban-mask source for 1975–2020), Sentinel-1 SAR false-colour composites (canonical for 2021–2026, cross-check for 2014–2020), GHS-WUP-R2025A (canonical comparator and forecast benchmark, 1975–2100), GHS-BUILT-H R2023A (building height prior), GHS-POP R2023A (population prior + feature), OSM, Copernicus DEM 30m, four real socioeconomic CSVs (population, GDP, unemployment, home_sales)

## Pipeline (canonical order)

1. `preprocessing.ipynb` → `socioeconomic.csv` (merge + feature engineering)
2. `01_morphological.ipynb` → `timeseries.csv` (morphological features)
3. `02_rasters.ipynb` → `paris_urban_stack.npy [T×256×256]`, `static_priors.npy [7×256×256]`, `feature_matrix.npy [T×F]`, `meta.json`
4. `03_model.ipynb` → `best_model.pt`, `heatmaps.npy [T×256×256]`
5. `04_future.ipynb` → `paris_expansion.json` (geo-referenced export)
6. `index.html` → Leaflet animation

## Data status

**The urban-mask training record is GHSL-canonical throughout 1975–2025.**

`paris_urban_stack.npy` (52 frames, 1975–2026) is constructed as:
- **1975–2025 (51 frames): GHSL canonical.** GHS-BUILT-S R2023A native epochs (1975, 1980, 1985, …, 2020) reprojected and resampled to 256×256 at 100m. Intermediate years linearly interpolated and re-thresholded at the 0.5 boundary. The 2025 frame is the forward projection of the 2015→2020 trend (GHSL R2023A has no native 2025 epoch). The dataset is therefore internally consistent: all 51 training and val-era frames derive from the same GHSL-lineage sensor and methodology.
- **2026 (1 frame): SAR-derived.** Sentinel-1 false-colour composite JPEG, R-channel threshold at 50 DN. This is the only non-GHSL frame in the stack.

**"SAR canonical for 2021–2026" was specified in earlier CLAUDE.md versions but was not delivered by Phase 1 and is formally retired.** The Phase 1 task briefs (Tasks 003/007) explicitly assigned GHSL as canonical for 1975–2025 and SAR only for 2026. The overlap report (Task 007, `runs/phase-1-realdata/overlap_report.md`) showed GHSL/SAR IoU of 0.24–0.32 across all 8 overlap years (native and interpolated), confirming that the SAR 1:1-resize geo-alignment assumption was unreliable. Phase 2.5b (2026-05-25) confirmed this was the right decision: 0.316 = IoU(any GHSL prediction, SAR_2026) — a fixed inter-sensor coefficient, not a learnable target.

**SAR data is retained as a visualisation layer, not a training/evaluation source.** The Sentinel-1 false-colour composites (2014–2026 JPEGs in `data/raw/satellite-images/`) are used in Phase 6 as the "SAR-methodology observation" toggle alongside the GHSL-methodology model forecast and the GHS-WUP-R2025A projection. The ~0.316 inter-sensor IoU is displayed explicitly in the frontend as a known property, not hidden.

**Strategic positioning:** This project is a **GHSL-space high-resolution forecast** — what the GHSL optical-satellite methodology would see at Paris at 100m in 2026–2100. Calibrated against GHS-WUP-R2025A (which shares GHSL data lineage for 1975–2020 and extends it with CRISP forecasts to 2100 at 1km). The 100m vs 1km resolution difference is the primary narrative differentiator, not sensor methodology.

**2014–2020 GHSL/SAR overlap:** SAR-derived masks for 2014–2025 are saved as `data/interim/sar_masks_binary/` artefacts and used only for the overlap report. They are not in the training pipeline. Disagreement is documented as a finding, not silenced.

The previous synthetic 1970–2013 ellipse masks live in `data/archive/` for reproducibility of Phase 0 results. They are no longer in the active pipeline.

**Socioeconomic data is real**, not synthetic: population, GDP, unemployment, home_sales sources from INSEE / equivalent agencies, 1970–2026 (or as far as publicly available). Documented per-source in `data/raw/socioeconomic/README.md`. One known issue with the home_sales column is flagged in known issues #14 below.

## CRISP context — the canonical reference

**GHS-WUP-R2025A** (Global Human Settlement — World Urbanisation Prospects, Release 2025A) is the canonical UN-endorsed reference for gridded urban projections. Published by the JRC in collaboration with VU Amsterdam (Spinlab), PBL Netherlands, and UN DESA Population Division. It integrates GHSL historical data (1975–2020) with CRISP forecasts (2020–2100) at 1km resolution, in a single coherent timeline.

Three R2025A products are downloadable from `human-settlement.emergency.copernicus.eu/ghs_wup2025.php`:

- **GHS-WUP-BUILT** — built-up surface, 1975–2100, 5-year intervals, 1km — used as the primary forecast comparator
- **GHS-WUP-DEGURBA** — Degree of Urbanisation classification (8 classes), same coverage — used as categorical reference + multi-city pretraining standardisation signal
- **GHS-WUP-POP** — population distribution, same coverage — optional input feature

The project is positioned as a **GHSL-space high-resolution forecast (100m, Paris-specific)**, calibrated *against* the official UN/JRC/VU/PBL projection — not a replacement for it. The frontend visualises three views of the same question: (a) our GHSL-methodology forecast at 100m, (b) SAR-methodology Sentinel-1 observations (a different sensor, a different definition of urban), and (c) GHS-WUP-R2025A at 1km. The sensor modality difference is displayed transparently rather than hidden. CRISP appears as: required Phase 1 ingestion (`crisp_built.npy`, `crisp_degurba.npy`, optionally `crisp_pop.npy`), Phase 4 quantitative forecast comparison at 2030/2050/2075/2100 horizons, Phase 6 visualisation overlay (confirmed feature, not optional).

CRISP shares historical data lineage with us: 1975–2020 in GHS-WUP is GHSL aggregated to 1km. Our project uses GHS-BUILT-S R2023A directly at 100m. Same source, different resolution.

## Directory structure

The canonical `data/` layout (post-Phase-1):

```
data/
├── raw/                              ← downloaded datasets, never edited, gitignored
│   ├── ghsl/                         GHS-BUILT-S, GHS-BUILT-H, GHS-POP (R2023A, 100m)
│   ├── ghs_wup/                      GHS-WUP-R2025A products (1km, 1975–2100)
│   │   ├── built/
│   │   ├── degurba/
│   │   └── pop/
│   ├── osm/                          ile-de-france-latest.osm.pbf (Geofabrik)
│   ├── dem/                          paris_dem.tif (OpenTopography Copernicus GLO-30)
│   ├── socioeconomic/                4 real-data CSVs from INSEE / equivalent
│   │   ├── population.csv
│   │   ├── gdp.csv
│   │   ├── unemployment.csv
│   │   ├── home_sales.csv
│   │   └── rwa_socioeconomic_README.md                 documents sources, known issues, freeze in home_sales
│   └── satellite-images/             Sentinel-1 SAR false-colour composites (legacy)
│       ├── paris_2014.jpg ... paris_2026.jpg
│       └── raw_satellite-images_README.md                 documents nature + limitations of these inputs
│
├── interim/                          ← intermediate processing artefacts, regenerable
│   ├── ghsl_reprojected/             GHS-BUILT-S/H/POP after CRS conversion
│   ├── crisp_reprojected/            GHS-WUP after CRS conversion (still 1km native)
│   ├── osm_extracted/                roads.geojson, water.geojson
│   ├── dem_processed/                elevation.tif, slope.tif (project CRS, project bounds)
│   └── sar_masks_binary/             SAR JPGs → binary masks (all 13 years, for overlap analysis)
│
├── processed/                        ← Phase 1 deliverables, consumed by model notebooks
│   ├── paris_urban_stack.npy         [52×256×256] uint8, dual-source binary 1975–2026
│   ├── paris_urban_stack_continuous.npy   [11×256×256] float32, GHSL m²-built native epochs
│   ├── static_priors.npy             [7×256×256] float32, real priors
│   ├── crisp_built.npy               [26×256×256] float32, GHS-WUP-BUILT 1975–2100
│   ├── crisp_degurba.npy             [26×256×256] uint8, GHS-WUP-DEGURBA 1975–2100
│   ├── crisp_pop.npy                 [26×256×256] float32, optional
│   ├── feature_matrix.npy            [52×F] float32, morphological features
│   ├── socioeconomic.csv             extended through 2026
│   ├── timeseries.csv                morphological features per year (re-extracted from real masks)
│   └── meta.json                     canonical lineage record
│
└── archive/                          ← old synthetic-era artefacts, kept for reproducibility
    ├── synthetic_paris_urban_stack.npy
    ├── synthetic_static_priors.npy
    ├── synthetic_city_expansion_timeseries.csv   moved from raw/ during Phase 1
    └── archive_README.md                                  documents what's archived and why
```

**Invariants:**
- Everything in `processed/` must be regenerable from `raw/` by running the notebooks in order. If it isn't, the source data needs to move into `raw/`.
- `archive/` is read-only after Phase 1 lands. Do not regenerate it.
- `interim/` can be deleted at any time — it'll be rebuilt on the next pipeline run.
- The model notebooks (`03_model.ipynb`, `04_future.ipynb`) read **only** from `processed/`. They never touch `raw/` or `interim/`.

## meta.json schema

`data/processed/meta.json` is the canonical lineage record. Required fields:

```json
{
  "version": "phase-1-v1.0",
  "generated_at": "ISO 8601 timestamp",
  "git_sha": "commit hash of pipeline code at generation time",
  "frame": {
    "crs": "EPSG:xxxxx",
    "bounds_meters": [west, south, east, north],
    "bounds_lonlat": [west_lon, south_lat, east_lon, north_lat],
    "shape": [256, 256],
    "cell_size_m": [n, n]
  },
  "temporal_segmentation": {
    "ghsl_canonical_years": [1975, 1980, ..., 2020],
    "sar_canonical_years": [2021, 2022, 2023, 2024, 2025, 2026],
    "ghsl_sar_overlap_years": [2014, ..., 2020],
    "interpolation_method": "linear",
    "interpolation_rationale": "GHSL native is 5-year intervals; intermediate years linearly interpolated"
  },
  "sources": {
    "ghs_built_s":     { "release": "R2023A", "resolution_m": 100, "epochs": [...], "doi": "...", "download_date": "..." },
    "ghs_built_h":     { ... },
    "ghs_pop":         { ... },
    "ghs_wup_built":   { "release": "R2025A", "resolution_m": 1000, "upsampled_to_m": 100, "upsampling_method": "bilinear", ... },
    "ghs_wup_degurba": { ... "upsampling_method": "nearest" ... },
    "sar_imagery":     { "source": "Sentinel-1 false-colour composite", "processing": "R-channel threshold", "years": [...], "limitation": "JPEG visualisation product, not raw SAR" },
    "osm":             { "extract_date": "...", "source": "Geofabrik Île-de-France" },
    "dem":             { "source": "Copernicus GLO-30", "resolution_m": 30, "downloaded_via": "OpenTopography" },
    "socioeconomic":   { "sources": ["INSEE", ...], "real_year_range": [1970, 2026], "known_issues": ["home_sales freeze 2007+"] }
  },
  "thresholds": {
    "ghsl_built_to_binary": 0.20,
    "rationale": "Conventional, matches GHS-SMOD assumptions"
  },
  "static_priors_channels": ["road_density", "distance_to_road", "elevation", "slope", "water_mask", "building_height_2018", "population_density_2020"],
  "file_hashes": {
    "paris_urban_stack.npy": "sha256:...",
    "...": "..."
  }
}
```

The data-validator agent enforces this schema. If a field is missing or an SHA-256 hash doesn't match the file on disk, the validator blocks merge.

## Known issues (live, diagnosed)

These are not bugs to chase casually — they're the structural problems the phased plan exists to address. Items marked **[carry-forward]** were re-confirmed by Phase 0 results.

1. **Synthetic labels for 1970–2013** — ellipse masks procedurally generated from morphological stats. Phase 0 confirmed: per-pixel LR with lag features beats the deep model 0.94 vs 0.47 IoU on this synthetic data. Highest-priority fix; Phase 1 replaces with GHS-BUILT-S R2023A.
2. **Synthetic static priors** — road density, elevation, slope, water mask are all synthetic. Phase 1 replaces with OSM + DEM + GHS-BUILT-H + GHS-POP.
3. **Tiny dataset** — 10 native GHSL epochs (1975–2020) with linear interpolation for intermediate years, ~51 GHSL frames total plus 1 SAR frame (2026, not used for training evaluation). Augmentation alone won't fix this; multi-city pretraining (Phase 3) is the planned mitigation.
4. **Deep model has no lag-of-mask inputs [carry-forward].** LR's win in Phase 0 wasn't only synthetic-data circularity — LR had `urban_{t-1,2,3}` as features, the deep model didn't see them at all. Phase 2 top-priority task: add these as channels to the CNN refinement stage. Without this, even on real GHSL data the deep model is fighting LR with one hand tied.
5. **BiLSTM train/inference mismatch** — bidirectional at training, no future context at inference. Phase 2 fix: switch to unidirectional.
6. **Spatial augmentation breaks directional features** — H-flip on labels while keeping directional feature components is contradictory signal. Phase 2 fix: drop spatial augmentation.
7. **OOD forecast** — autoregressive `year_norm > 1` is unseen during training. Phase 4 fix: drop year as input, decouple feature forecasting (classical) from spatial generation.
8. **Constant-output collapse risk** — historically caused by α=0.90. Current fix (α=0.75, WINDOW=8, year_norm, dropout 0.2, weight_decay 1e-5) was confirmed stable in Phase 0 (across-seed pixel std = 0.049, no collapse), but five things are load-bearing simultaneously. Phase 2 monotonicity + area-constraint losses are intended to make this less fragile.
9. **Calibration is poor [carry-forward].** Phase 0 reliability diagram showed ECE = 0.196 for the deep model vs ~0.012 for LR. Phase 2 fixes may improve this; Phase 5 must check and post-hoc calibrate (temperature scaling / isotonic) before building uncertainty estimates on top.
10. **Checkpoint selection by val_loss, not val_IoU [carry-forward].** Best val_loss checkpoint may not be best val_IoU checkpoint. Small Phase 2 task to switch.
11. **Architecture not yet validated.** Polar+LSTM is a strong prior with no evidence yet of pulling its weight against simpler alternatives. Phase 2.5 (promoted from old Phase 7) tests U-Net + CA before the heavy Phase 3 pretraining commitment.
12. **No uncertainty quantification** — point estimates only. Phase 5 addresses with MC Dropout + ensemble, optionally conformal.
13. **SAR inputs are JPEGs, not raw SAR** — operates on R-channel of false-colour composites rather than backscatter values. After Phase 2.5b Path B selection, SAR is a **visualisation-layer source only** (not training/evaluation). The JPEG limitation matters for the quality of the "SAR-methodology observation" toggle in Phase 6. Future-work item: ingest GRD products from Copernicus DataSpace for a higher-fidelity SAR visualisation layer. Not a training blocker.
14. **`home_sales` column has a freeze 2007+** — values flatlined at the same constant from 2007 onward across the entire pipeline output. Probably reflects a real source-data issue (publisher methodology change or stopped publishing) but needs investigation. Pre-Phase-1 or early Phase 1 task: open the raw `home_sales.csv` to determine whether the freeze is in raw or introduced by `preprocessing.ipynb`. If raw, document and decide whether to drop the feature post-2007 or accept the freeze as a known limitation.
15. **`city_expansion_timeseries.csv` is misplaced in `data/raw/`** — it's a derived artefact from synthetic urban masks, not a raw source. Phase 1 moves it to `data/archive/synthetic_city_expansion_timeseries.csv` and regenerates from real GHSL masks.

## Working backlog

The detailed phase roadmap — goals, decision rules, dependencies, parallelisation, status — lives in `plan.md` at the project root. **Read it before planning anything.**

Brief summary (full detail in `plan.md`):

- **Phase 0** — Baselines and diagnostics **[done, 2026-05-01]**
- **Phase 1** — Real data: directory restructure + GHS-BUILT-S + GHS-WUP-R2025A + OSM/DEM **(load-bearing — gates everything downstream)**
- **Phase 2** — Structural fixes (lag-of-mask inputs are top priority)
- **Phase 2.5** — Architecture sanity check (U-Net, CA) — **promoted from old Phase 7**
- **Phase 3** — Multi-city pretraining
- **Phase 4** — Forecast restructuring (incl. quantitative GHS-WUP comparison at 2030/2050/2075/2100)
- **Phase 5** — Uncertainty (with calibration check first)
- **Phase 6** — Frontend redesign (incl. confirmed CRISP overlay)

Per-task Task Briefs (written by @architect) live under `misc/coding-team/<topic>/NNN-task-title.md`. Phase 0 Task 001 (multi-seed) and Task 002 (LR baseline) are already in `misc/coding-team/phase-0-baseline/`; their results are in `runs/phase-0-baseline/`.

Until Phase 1 lands (with GHS-WUP ingested as comparator and directory restructured), every other improvement is polishing a partially-circular pipeline. Don't get out of phase order without architect signoff.

## Conventions

- **Notebooks are the deliverable.** No `src/` refactor unless explicitly tasked.
- **Reproducibility is non-negotiable.** Set seeds at the top of every training cell. Use deterministic dataloaders (`torch.use_deterministic_algorithms(True)` works for this codebase — Phase 0 confirmed). Pin random state for splits. Record dataset versions/dates and SHA-256 hashes of input arrays.
- **Restart-and-run-all must work** for any notebook before declaring it done. Hidden cell-execution-order state is a bug.
- **Metrics are the unit of progress.** Every experiment records: val IoU, val F1, calibration (ECE / Brier), full run config, seed(s), git SHA, runtime, input file hashes. Single-seed numbers don't count for important comparisons — use 3–5 seeds minimum.
- **Compare to baseline.** Every change is multi-seed compared against the LR floor (Phase 0 numbers, or the Phase 1 re-baseline once that lands) and against GHS-WUP-R2025A at relevant epochs.
- **Data lineage matters.** When a transformation runs (CRS reproject, multi-city merge, CRISP upsampling, etc.), record source dataset version and download date in `meta.json`. Dual-source temporal segmentation (GHSL vs SAR) and multi-product comparator status (GHS-WUP) must be explicit. The data-validator will check.
- **Directory invariants.** `processed/` is regenerable from `raw/`. `interim/` is regenerable from `raw/`. `archive/` is read-only. Model notebooks read only from `processed/`.
- **No giant outputs in git.** Strip notebook outputs before committing (`nbstripout` or manual). The `.npy` / `.pt` artifacts are gitignored. Everything in `data/raw/` and `data/interim/` is gitignored. Only `data/processed/meta.json` (small) and `data/raw/*/README.md` + `data/archive/README.md` are tracked.
- **Naming**: notebook prefixes are sequential (`01_`, `02_`, ...). New notebooks fit the existing scheme. Phase 0 baseline lives in `00_baseline_logreg.ipynb`.

## What NOT to do

- Don't add pytest/unit-test infrastructure for notebook code. Validation is "restart and run + sanity-check outputs", not `pytest`.
- Don't add pre-commit, mypy, ruff configs, or CI. Solo research, not production.
- Don't refactor working code unless the architect tasks it. YAGNI is strict here — exploration moves faster without speculative cleanup.
- Don't ship a single-seed result as a comparison claim.
- Don't run more than one phase in parallel without architect signoff (some phases can overlap — see plan — but the architect decides).
- Don't add new dependencies without sanity-checking maintenance status, install size, and training-time impact.
- Don't trust your training run if you haven't compared val metrics against the LR baseline and (where applicable) GHS-WUP-BUILT.
- Don't cite Phase 0 numbers in forward-looking claims about model quality — they're on synthetic data and serve only as collapse-detection / pipeline-shakedown / worst-case-floor.
- Don't silence GHSL/SAR overlap disagreement in 2014–2020 — if it's there, it's a finding, not a problem to hide.
- Don't upsample-then-compare-then-claim-resolution-victory against CRISP. The 1km → 100m comparison is intrinsically asymmetric; surface that explicitly. The 100m → 1km aggregation is the apples-to-apples view.
- Don't use SAR as canonical for any year GHSL covers (1975–2020). SAR is for 2021–2026 only after Phase 1 lands.
- Don't move or delete files in `data/archive/` without explicit task approval.
- Don't paper over the home_sales freeze in `socioeconomic.csv` — investigate and document.

## Agent workflow

Four agents, all coordinated by @architect:

- **@architect** — discovery, planning, Task Brief authoring, drives the loop. Never writes code.
- **@developer** — implements one task at a time. Triggers parallel review.
- **@ml-reviewer** — checks ML-specific correctness: leakage, reproducibility, numerical stability, loss formulation, train/inference parity, honest reporting.
- **@data-validator** — checks data pipeline correctness: CRS, spatial/temporal alignment, value ranges, determinism, lineage, directory invariants, meta.json schema compliance.

Both reviewers must approve before @developer reports completion to @architect. Full responsibilities in individual agent files under `.claude/agents/`.

## Pointers

- Original architectural rationale and known-weaknesses analysis: see project notes / earlier conversation
- Data sources to add in Phase 1:
  - GHS-BUILT-S R2023A (JRC, Mollweide → reproject) — primary historical urban-mask source
  - GHS-WUP-R2025A (BUILT + DEGURBA + optionally POP, Mollweide → reproject + upsample) — canonical comparator and forecast benchmark
  - GHS-BUILT-H R2023A — building height prior
  - GHS-POP R2023A — population prior
  - OSM (Geofabrik Île-de-France extract) — roads, water polygons
  - Copernicus DEM 30m via OpenTopography — elevation, slope
- Per-source READMEs:
  - `data/raw/satellite-images/README.md` — SAR composites and their limitations
  - `data/raw/socioeconomic/README.md` — INSEE / equivalent sources, home_sales freeze
  - `data/archive/README.md` — what's archived, why, read-only policy
- Phase 0 results: `runs/phase-0-baseline/results.md` and `runs/phase-0-baseline/meta.json`
- CRISP / GHS-WUP-R2025A reference: GHSL WUP Projections R2025 documentation at `human-settlement.emergency.copernicus.eu/documents/GHSL_WUPProjections_R2025.pdf`. Underlying CRISP methodology paper: van der Wielen & Koomen 2024, "Calibration of the CRISP model: A global assessment of local built-up area presence", Spinlab Research Memorandum vol. 25
