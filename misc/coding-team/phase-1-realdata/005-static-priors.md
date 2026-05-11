# Task 005 — Real static priors (OSM + DEM + GHS-BUILT-H + GHS-POP)

## Goal

Replace the synthetic `static_priors.npy` with seven real-data channels: road density, distance-to-road, elevation, slope, water mask, building height (2018), population density (2020). All on the project frame from Task 003 (default 256×256 at 100m, fallback 128×128 at 100m if Task 003 invoked the compute fallback).

## Context

Synthetic priors (smooth Gaussian decays, single diagonal Seine line, gradient-magnitude slope) are known issue #2. Replacing with real data is required for any honest claim of "real-data pipeline."

## Frame shape note

Throughout this brief, `(H, W)` denotes the project frame shape read from `data/processed/_frame.json`. By default `H = W = 256` (cell size 100m, 25.6 km extent); if Task 003's compute fallback was invoked, `H = W = 128` (cell size 100m, 12.8 km extent). The cell size is **always 100 m** — the fallback only changes extent.

## Decisions baked in

- **Channel order (frozen — referenced in `meta.json`):**
  1. `road_density` — float32, OSM road segments per project cell area, normalised so max ≈ 1.0 (record the absolute scale used).
  2. `distance_to_road` — float32, metres to nearest road, then **divided by the maximum within the frame** so values land in `[0, 1]`. Record the absolute max in `meta.json` to allow reconstructing the metric value.
  3. `elevation` — float32, metres above sea level, **min-max normalised over the frame to `[0, 1]`**. Absolute min/max recorded in `meta.json`.
  4. `slope` — float32, slope in degrees, **divided by 90.0** to land in `[0, 1]`.
  5. `water_mask` — float32 ∈ `{0.0, 1.0}` (Seine + canal polygons rasterised). Stored as float32 to keep all-channel dtype uniform.
  6. `building_height_2018` — float32, GHS-BUILT-H R2023A AGBH (Average Gross Building Height). **AGBH chosen over ANBH** per Q5 because AGBH includes only built parts of cells (more directly comparable across cells with different built fractions). Documented in `meta.json` `sources.ghs_built_h.variant: "AGBH"`. Min-max normalised over the frame to `[0, 1]`.
  7. `population_density_2020` — float32, GHS-POP R2023A 2020, log1p-transformed then min-max normalised over the frame to `[0, 1]` (population is heavy-tailed; raw values would dominate the channel range).
- **Stored array:** `data/processed/static_priors.npy` shape `[7, H, W]` float32 (channel-first ordering, consistent with PyTorch convention). Confirms with current model code which uses CHW.
- **OSM road class filter:** include `motorway, trunk, primary, secondary, tertiary, residential, unclassified, motorway_link, trunk_link, primary_link, secondary_link, tertiary_link, living_street`. Exclude footways, cycleways, paths, service. Record filter in `meta.json`.
- **OSM water filter:** `natural=water` polygons + `waterway=river|canal` linestrings buffered by 10 m. Record in `meta.json`.
- **DEM source:** `data/raw/dem/paris_dem.tif` (post-Task-001 rename) — Copernicus GLO-30, 30m. Reproject to project frame (downsample to 100m via `average`), then compute slope on the reprojected raster (avoids slope artefacts from reprojection of pre-computed slope).
- **Frame:** read from `data/processed/_frame.json`. **Do not hardcode `(H, W)`** — derive from the frame file.

## Inputs

- `data/raw/osm/ile-de-france-260505.osm.pbf` — Geofabrik OSM extract.
- `data/raw/dem/paris_dem.tif` — Copernicus GLO-30 30m DEM (post Task 001 rename).
- `data/raw/ghsl/GHS_BUILT_H_AGBH_E2018_GLOBE_R2023A_54009_100_V1_0.tif` — building height 2018 AGBH.
- `data/raw/ghsl/GHS_POP_E2020_GLOBE_R2023A_54009_100_V1_0.tif` — population density 2020.
- `data/processed/_frame.json` — frame definition from Task 003.

## Outputs

- `data/interim/osm_extracted/roads.geojson` — filtered road geometries in EPSG:2154.
- `data/interim/osm_extracted/water.geojson` — water polygons + buffered waterways in EPSG:2154.
- `data/interim/dem_processed/elevation.tif` — DEM resampled to project frame.
- `data/interim/dem_processed/slope.tif` — slope in degrees on project frame.
- `data/interim/ghsl_reprojected/ghs_built_h_E2018.tif` — reprojected to project frame.
- `data/interim/ghsl_reprojected/ghs_pop_E2020.tif` — reprojected to project frame.
- `data/processed/static_priors.npy` — `[7, H, W]` float32, channels in the order above.
- New cells in `notebooks/02_rasters.ipynb` building the static priors. Old synthetic-prior code path archived (commented or moved to a non-default-execution section).

## Acceptance criteria

1. **Shape and dtype.** `static_priors.npy` is `[7, H, W]` float32 where `(H, W)` matches `_frame.json` exactly. data-validator asserts.
2. **Channel order matches `meta.json`** exactly. Verifiable by index-to-name lookup recorded in `meta.json` `static_priors_channels`.
3. **All channels in `[0, 1]`** range (no negatives, no NaN, no Inf). Per-channel min/max recorded in the developer completion summary; any channel outside `[0, 1]` is a bug.
4. **No constant channels.** Per-channel std > 0 across the project frame. A constant channel indicates the rasterisation or normalisation failed silently.
5. **Sanity:** road_density > 0 in central Paris cells; water_mask > 0 in Seine cells; elevation differs visibly between flat plain and Montmartre area. Visual inspection in the notebook (one matplotlib panel of 7 thumbnails) — committed as a `data/interim/static_priors_preview.png` for documentation.
6. **Frame parity.** All seven channels' source GeoTIFFs (where applicable) share `crs`, `transform`, `width`, `height` with the GHSL interim files from Task 003.
7. **Determinism.** Re-running `02_rasters.ipynb` produces byte-identical `static_priors.npy`. (OSM rasterisation can be order-sensitive; if so, sort features by stable ID before rasterising.)
8. **Old synthetic-prior code path** in `02_rasters.ipynb` no longer executes by default. `data/archive/synthetic_static_priors.npy` not regenerated by this task — stays untouched in archive.

## Non-goals / Later

- No multi-epoch building height. Single 2018 epoch is the input; that's a static prior.
- No OSM history (current snapshot only). Documented as a known limitation in `meta.json` `sources.osm.snapshot_only: true`.
- No advanced terrain features (TPI, curvature, etc.). Slope is enough.

## Dependencies

- Task 001 (DEM rename, OSM file in correct path).
- Task 003 (frame definition).

## Effort

2 days. OSM rasterisation is the trickiest piece (filtering + projecting + density estimation).

## Reviewers

- **@data-validator** (primary): channel order matches manifest, value ranges in `[0, 1]`, no NaN/constant channels, frame parity, determinism, `(H, W)` derived from `_frame.json` not hardcoded.
- **@ml-reviewer**: normalisation approach is sane (no information leakage from val into train via per-frame normalisation — OK here because all priors are static), AGBH choice documented.
