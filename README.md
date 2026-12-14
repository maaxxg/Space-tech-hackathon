# Paris Urban Expansion Forecasting

A research pipeline that tries to forecast where Paris will grow. It takes 50 years of satellite-derived built-up maps (1975–2025) and predicts a per-pixel probability of urbanisation on a 256 × 256 grid at 100 m resolution. The results are meant to be animated in a Leaflet map.

The forecast is positioned as a **high-resolution, Paris-specific companion** to the official UN/JRC projection, [GHS-WUP-R2025A](https://human-settlement.emergency.copernicus.eu/ghs_wup2025.php), which covers 1975–2100 at 1 km. It is calibrated against that projection rather than competing with it.

> **Project status: research in progress, no validated forecast yet.**
> The findings so far are mostly negative, and they are reported as they are. See [Current findings](#current-findings).

---

## Data sources

| Source | Role | Resolution |
|---|---|---|
| GHS-BUILT-S R2023A | Urban masks used for training (1975–2020 native epochs, interpolated yearly, 2025 projected) | 100 m |
| GHS-WUP-R2025A (BUILT, DEGURBA, POP) | Official comparator and forecast benchmark, 1975–2100 | 1 km |
| GHS-BUILT-H / GHS-POP R2023A | Building-height and population priors | 100 m |
| OpenStreetMap (Geofabrik Île-de-France) | Roads and water | vector |
| Copernicus DEM GLO-30 | Elevation and slope | 30 m |
| Sentinel-1 false-colour composites (2014–2026) | Visualisation layer only; not used for training | JPEG |
| INSEE and equivalent sources | Population, GDP, unemployment, home sales | yearly |

The raw data is **not in the repository**: everything under `data/raw/` and `data/interim/`, and the large `.npy`/`.pt` files, is gitignored. Per-source notes live in `data/raw/**/README.md`. The full lineage record (CRS, bounds, releases, download dates and SHA-256 hashes) is in `data/processed/meta.json`.

## Pipeline

Run the notebooks in `notebooks/` in this order:

| Step | Notebook | Produces |
|---|---|---|
| 1 | `preprocessing.ipynb` | `socioeconomic.csv` |
| 2 | `01_morphological.ipynb` | `timeseries.csv` (morphological features) |
| 3 | `02_rasters.ipynb` | `paris_urban_stack.npy`, `static_priors.npy`, `feature_matrix.npy`, `crisp_*.npy`, `meta.json` |
| 4 | `03_model.ipynb` | `best_model.pt`, `heatmaps.npy` |
| 5 | `04_future.ipynb` | `paris_expansion.json` (geo-referenced export for the frontend) |

`00_baseline_logreg.ipynb` holds the per-pixel logistic-regression baseline. Every model is compared against it, and against a simple "nothing changes" baseline (the persistence floor).

Steps 1–3 read `data/raw/` and write `data/processed/`. The model notebooks (steps 4–5) read **only** from `data/processed/`. Anything in `processed/` must be regenerable from `raw/`.

Later experiments (architecture comparisons, cross-validation, multi-city pretraining) run as standalone scripts in `scripts/` (`taskNNN_*.py`). Their results, configs and reports go to `runs/<phase>/`.

## Repository layout

```
notebooks/   ordered pipeline notebooks (the main deliverable)
scripts/     standalone experiment scripts, one per task
runs/        per-phase results: results.md, metrics, reports
data/        raw/ → interim/ → processed/ (mostly gitignored), archive/ (read-only)
ui/          Leaflet frontend for the pipeline output
demo/        synthetic product preview, demo branch only (see below)
plan.md      phased roadmap, decision rules and status of every task
HANDOFF.md   instructions for running the GPU training jobs on another machine
```

## Setup

Use Python 3.10–3.12. No lockfile is checked in yet; the main dependencies are:

```bash
pip install numpy pandas scipy scikit-learn matplotlib jupyter rasterio geopandas
pip install torch   # pick the CUDA build from https://pytorch.org/get-started/locally/
```

To run the experiment scripts on a GPU machine, follow `HANDOFF.md`. It lists the exact commands and the `data/processed/` files each script needs.

## Current findings

Full detail is in `plan.md` and in the `runs/*/results.md` files.

- **Phase 0 (synthetic data):** the original deep model (BiLSTM → polar decoder → CNN) lost badly to per-pixel logistic regression. The data has since been replaced with real data.
- **Phase 1 (real data):** the pipeline now uses GHSL for 1975–2025. Real priors come from OSM, the DEM, GHS-BUILT-H and GHS-POP. GHS-WUP-R2025A is ingested as the comparator.
- **Phase 2.5 (architecture check):** Polar+LSTM, U-Net+FiLM and a cellular automaton all scored the same, and all matched persistence.
  - GHSL and Sentinel-1 agree on Paris urban extent with an IoU of only **~0.316**. That gap comes from the different sensors, not from the model, so SAR is kept only as a visualisation layer.
- **Single-city Paris forecasting looks unlearnable at this granularity.** Paris adds only about 0.04–0.3 % of grid cells per 5-year window. On that growth, all models (and the LR baseline) score about the same as persistence (growth IoU ≈ 0) at 100 m, 500 m and 1 km.
- **Phase 3 (multi-city pretraining):** a 40-city European corpus was built. A cellular-automaton model pretrained on 33 of those cities **did not transfer** to the held-out cities: its growth IoU was ≈ 0, so the go/no-go gate failed.
  - Following the plan's rules, the next step is **Phase 3b: forecasting total urban area** instead of a per-pixel map.

## Methodology conventions

- **Several seeds.** Any comparison uses at least 3 seeds and fixed random states, with deterministic PyTorch.
- **Two baselines.** Results are always reported against the LR floor and persistence, plus GHS-WUP-R2025A where it applies.
- **Growth metrics, not just overall IoU.** Overall IoU is ≈ 1.0 for a mature city even if the model predicts no growth, so growth-only metrics are the headline.
- **Predictions written first.** Where possible, the expected result goes into the task description before the experiment runs.
- **Negative results are written up as findings.**
- **Notebook outputs are stripped before commit.**

## Synthetic demo (`demo/synthetic-preview` branch)

The `demo/` folder holds a self-contained, browser-only mockup of the finished product. It has a timeline animation, three switchable views (GHSL forecast, SAR, GHS-WUP) and a forecast-uncertainty fan.

**Every heatmap in it is fabricated**: the data comes from a seeded script, not from the model. To view it:

```bash
cd demo && python -m http.server 8000   # open http://localhost:8000
```

See `demo/README.md` for details.
