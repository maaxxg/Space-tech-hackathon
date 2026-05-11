# Task 003 — GHS-BUILT-S R2023A ingestion (canonical historical urban masks)

## Goal

Reproject GHS-BUILT-S R2023A (11 native epochs 1975–2025, 100m, Mollweide ESRI:54009) to the project's canonical **256×256 at 100 m/cell** frame; produce a continuous m²-built stack at native epochs, a binary stack at >20% built fraction threshold, and linearly-interpolate the binary stack across all years 1975–2025 (51 years). This task also **defines and freezes the canonical project frame** (CRS, bounds, cell size).

## Context

GHSL replaces the synthetic 1970–2013 ellipse masks. After this task, GHSL is canonical for 1975–2025; SAR for 2026 only (Task 006 builds the SAR masks; Task 007 reconciles overlap). The project frame defined here is referenced by every later raster task in this phase.

## Decisions baked in

- **Project CRS: `EPSG:2154` (RGF93 / Lambert-93).** Standard French projected CRS, metric, suitable for Île-de-France. All raster outputs in this phase share this CRS.
- **Frame: 256×256 at 100 m/cell, frame side = 25.6 km, centred on `(2.3522°E, 48.8566°N)` (Notre-Dame de Paris).** Rationale (architect-set): 100m cell size matches GHS-BUILT-S R2023A native resolution exactly (no over- or under-sampling for the canonical historical source); 25.6 km extent captures outer banlieue urban expansion relevant to the forecasting question; preserves the CRISP comparison narrative (we are at native 100m, CRISP is 1km, asymmetry is documented honestly rather than papered over by downsampling our data).
- **Compute fallback (only if 256×256 is a hard blocker).** If, while implementing this task, the developer determines that **256×256 at 100m is a real compute blocker** (training-time per epoch on the available hardware would be unacceptable for the 5-seed Phase 1 re-baseline in Task 010, OR memory exceeds available VRAM/RAM at the model's existing batch size with no obvious fix), surface this as a finding **before** writing the frame definition cell. The fallback is **128×128 at 100 m/cell, frame side = 12.8 km, same centre**. This preserves native-resolution parity with GHSL but reduces extent. Do **not** fall back to 200 m/cell — that trades away the wrong dimension. Default is 256×256; fallback is only invoked with explicit architect signoff documented in the developer completion summary and in `meta.json` (`frame_compute_fallback_invoked: true` plus a one-line reason).
- **Threshold for binary mask: `built_fraction > 0.20`** of cell area, applied per-cell. Conventional, matches GHS-SMOD assumptions, documented in `meta.json`.
- **Resampling from 100m native to project cell size:** `average` for the continuous m²-built (preserves total built area), then threshold to binary. At 256×256 / 100m the resample is essentially identity (alignment + reprojection only); at 128×128 / 100m fallback the resample is also identity-on-cell-size, just a smaller extent. Native epochs only carry continuous values; binary-interpolated intermediate years are 1-bit per pixel.
- **GHSL native epochs in scope:** `[1975, 1980, 1985, 1990, 1995, 2000, 2005, 2010, 2015, 2020, 2025]` — all 11 TIFs in `data/raw/ghsl/`. **2025 is GHSL canonical** (per Q4); SAR-2025 is demoted to cross-check in Task 007.
- **Continuous stack:** native epochs only, **shape `[11, H, W]` float32, m²-built per project cell**, where `(H, W) = (256, 256)` by default or `(128, 128)` if the compute fallback is invoked. Do NOT interpolate the continuous stack (per Q8); Phase 5 calibration uses native epochs only.
- **Binary stack (this task only covers 1975–2025):** every year from 1975 through 2025 inclusive, linearly interpolated (per-pixel) between native epochs, then re-thresholded at 0.5 to recover binary. Shape `[51, H, W]` uint8 ∈ {0, 1}. Task 007 will combine this with SAR-2026 to produce the full `[52, H, W]` `paris_urban_stack.npy`.
- **Output location:** `data/interim/ghsl_reprojected/` for intermediate per-epoch GeoTIFFs (in EPSG:2154, project frame); `data/processed/` for the final stacks.

## Inputs

- `data/raw/ghsl/GHS_BUILT_S_E{1975..2025:5}_GLOBE_R2023A_54009_100_V1_0.tif` — 11 files, Mollweide ESRI:54009, 100m, m²-built per 100m cell.

## Outputs

- `data/interim/ghsl_reprojected/ghs_built_s_E{YEAR}.tif` — 11 GeoTIFFs in EPSG:2154 on the project frame, float32, m²-built per project cell. (Gitignored under `data/interim/`.)
- `data/processed/paris_urban_stack_continuous.npy` — shape `[11, H, W]` float32 (default `[11, 256, 256]`; fallback `[11, 128, 128]`), m²-built per project cell, native epochs only. Year ordering: `[1975, 1980, 1985, 1990, 1995, 2000, 2005, 2010, 2015, 2020, 2025]`.
- `data/processed/_ghsl_binary_1975_2025.npy` — shape `[51, H, W]` uint8 ∈ {0, 1}, binary masks, 1975–2025 inclusive (interpolated then thresholded at 0.5). **Underscore prefix** denotes "intermediate, consumed by Task 007"; do not finalise this filename in `meta.json` — Task 007 produces the final `paris_urban_stack.npy` from this plus SAR-2026.
- `data/processed/_frame.json` — canonical frame definition, written by this task and read by every later raster task. Contents (default 256×256 case shown; fallback case writes `[128, 128]` and `frame_compute_fallback_invoked: true`):
  ```json
  {
    "crs": "EPSG:2154",
    "bounds_meters": [west, south, east, north],
    "bounds_lonlat": [west_lon, south_lat, east_lon, north_lat],
    "shape": [256, 256],
    "cell_size_m": [100.0, 100.0],
    "centre_lonlat": [2.3522, 48.8566],
    "frame_compute_fallback_invoked": false,
    "frame_compute_fallback_reason": null
  }
  ```
- Updates to `notebooks/02_rasters.ipynb` to perform the GHSL ingestion and write the above artefacts. Old synthetic-mask code paths in `02_rasters.ipynb` archived (commented out with a header pointing to `data/archive/`, OR moved to a clearly-marked "legacy" section the notebook does not execute by default — developer's call, must restart-and-run-all clean).

## Acceptance criteria

1. **Frame definition stable.** `data/processed/_frame.json` exists, all seven fields populated, referenced by file path from later tasks. `bounds_lonlat` and `bounds_meters` describe the same rectangle (round-trip via `pyproj` to within 1 m). `cell_size_m` is `[100.0, 100.0]`. `shape` is `[256, 256]` or, if fallback invoked, `[128, 128]` with `frame_compute_fallback_invoked: true` and a non-empty `frame_compute_fallback_reason`.
2. **All 11 native epochs present** in `paris_urban_stack_continuous.npy`. Per-epoch summary recorded in the developer completion message: total m²-built per epoch (sum over the project frame). The series should be monotonically non-decreasing in expectation (small fluctuations near 0 OK; persistent decreases > 5% epoch-over-epoch are a finding to flag).
3. **Threshold sanity.** Binary mask 2020 has > 0.20 fraction of pixels marked urban (Paris is more than 20% built within 25.6 km × 25.6 km — or 12.8 km × 12.8 km in fallback — of centre). Binary mask 1975 has fewer urban pixels than 2020. Both as `assert`s in the notebook.
4. **Interpolation correctness.** For any non-native year `t` in 1975–2025: per-pixel binary value = round(linear-interp between flanking native epochs). For a native year, the binary stack matches the threshold-of-continuous directly (sanity assert).
5. **Reprojection invariants** (data-validator):
   - All 11 interim GeoTIFFs share identical `crs`, `transform`, `width`, `height`, where `width = height = 256` (default) or `128` (fallback).
   - No NaN or negative values in `paris_urban_stack_continuous.npy`.
   - Per-epoch sum of `paris_urban_stack_continuous.npy` (in m²) is within 5% of the sum of the corresponding raw GHS-BUILT-S TIF clipped to the project frame's extent reprojected back to Mollweide. Documents that the resample is approximately area-preserving.
6. **Restart-and-run-all** of `02_rasters.ipynb` works from a clean kernel, given only `data/raw/ghsl/*.tif` and the (unchanged) frame parameters at the top of the notebook.
7. **Determinism.** Re-running the notebook on the same inputs produces byte-identical `paris_urban_stack_continuous.npy` (rasterio reprojection with fixed parameters is deterministic). data-validator confirms via SHA-256 on a re-run.
8. **Old synthetic-mask code path** in `02_rasters.ipynb` no longer runs by default. The synthetic stack (`data/archive/synthetic_paris_urban_stack.npy`) is not regenerated by this task — it stays untouched in `archive/`.
9. **Compute-fallback decision recorded.** Whether the default 256×256 frame was used or the 128×128 fallback was invoked is stated in the developer completion summary, with reasoning and (if fallback) timing/memory measurements that justified it.

## Dependencies

- Task 001 (canonical paths).

## Effort

2 days. Reprojection alignment is the main risk; do it once carefully here. Frame-size compute decision adds ~half a day if fallback investigation is required.

## Reviewers

- **@data-validator** (primary): CRS / transform / shape invariants, area-preservation check, frame.json well-formed and read-back-able, determinism, fallback-flag handling consistent.
- **@ml-reviewer**: threshold sanity, monotonicity sanity in m²-built, no leakage between native and interpolated epochs that would matter for Task 010 splits, fallback-decision rationale honest if invoked.
