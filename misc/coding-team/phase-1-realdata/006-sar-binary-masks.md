# Task 006 — SAR-derived binary masks for 2014–2026

## Goal

Produce binary urban masks for all 13 SAR years (2014–2026) by R-channel-thresholding the existing Sentinel-1 false-colour JPEG composites in `data/raw/satellite-images/`. These are saved as **interim artefacts** consumed by Task 007 (overlap reconciliation) and Task 007 will use SAR-2026 as the canonical source for the single year GHSL doesn't cover.

## Context

SAR is canonical only for 2026 after Phase 1 lands (per Q4: 2025 was promoted to GHSL canonical). For 2014–2025 the SAR masks exist as cross-check material to surface in the overlap report. The thresholding operates on R-channel of false-colour composites, not raw backscatter — that limitation is documented in `data/raw/satellite-images/README.md` and not addressed in this phase.

## Frame shape note

Throughout this brief, `(H, W)` denotes the project frame shape read from `data/processed/_frame.json`. By default `H = W = 256` (cell size 100m, 25.6 km extent); if Task 003's compute fallback was invoked, `H = W = 128` (cell size 100m, 12.8 km extent).

## Decisions baked in

- **Threshold:** apply the **same R-channel threshold the existing pipeline uses** (read from `02_rasters.ipynb` synthetic-era code or its archived form, document the value in `meta.json` `thresholds.sar_r_channel: <value>`). Do not introduce a new threshold here — that's a separate scientific decision and out of scope.
- **Frame alignment:** the SAR JPEGs are pre-cropped to a Paris view; they don't carry geo-referencing in EXIF. Assume the SAR JPEGs map 1:1 to the project frame defined in Task 003 — i.e., resize each JPEG to `(H, W)` with bilinear and treat as if it covers the project frame extent. **This is an assumption, not a verified geo-alignment.** Record it explicitly in `meta.json` `sources.sar_imagery.geo_alignment: "assumed-1:1-with-project-frame"`. If Task 007's overlap report shows SAR vs GHSL IoU < 0.4 for native-epoch years, the assumption is likely wrong and the overlap report says so.
- **Output dtype:** uint8 ∈ {0, 1}.
- **Year coverage:** 2014, 2015, 2016, 2017, 2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025, 2026 — 13 years total.
- **Output location:** `data/interim/sar_masks_binary/` (per CLAUDE.md directory layout).

## Inputs

- `data/raw/satellite-images/paris_{2014..2026}.jpg` — 13 JPEG false-colour composites.
- `data/processed/_frame.json` — frame from Task 003 (used to determine `(H, W)` for resize target).
- The R-channel threshold value used in the synthetic-era pipeline (read from `02_rasters.ipynb` or its archived legacy section).

## Outputs

- `data/interim/sar_masks_binary/sar_E{YEAR}.npy` — 13 files, each shape `[H, W]` uint8 ∈ {0, 1}.
- A new cell or two in `notebooks/02_rasters.ipynb` performing this step. Reads the threshold constant from a clearly-labelled cell at the top of the notebook (so it's not buried). Reads `(H, W)` from `_frame.json`, does not hardcode.
- One small preview PNG `data/interim/sar_masks_preview.png` showing all 13 binary masks as a 4×4 grid (with an empty cell or a year label) for quick visual sanity.

## Acceptance criteria

1. **All 13 years produced** with correct shape (matching `_frame.json`) and dtype.
2. **Per-year urban fraction recorded** in the developer completion summary as a table: `year | fraction_urban`. Should be roughly monotonically non-decreasing year-over-year (small fluctuations OK; persistent decreases > 5% YoY are a flag for the overlap report in Task 007).
3. **Threshold value documented** in the notebook and in `meta.json` schema (Task 009 will write `meta.json`; this task ensures the value is readable from the notebook by Task 009).
4. **No values outside {0, 1}** in any output array.
5. **Determinism.** Re-running produces byte-identical outputs (the R-channel threshold is deterministic; only the resize operation can drift, so use a fixed `PIL.Image.LANCZOS` or similar resampler and document it).
6. **Restart-and-run-all** of `02_rasters.ipynb` works.

## Non-goals / Later

- No raw SAR ingestion. The JPEG-composite limitation is a Phase 2+ improvement (known issue #13).
- No re-tuning of the R-channel threshold. Use the existing value.
- No geo-referencing fix. The 1:1 assumption is documented and surfaced in Task 007's overlap report.

## Dependencies

- Task 001 (filename canonicalisation — though SAR JPEGs are already correctly named).
- Task 003 (frame definition exists — for the `(H, W)` shape derived at runtime).

## Effort

0.5 day.

## Reviewers

- **@data-validator** (primary): all 13 years present, dtype/shape correct (matches `_frame.json`), no values outside {0,1}, threshold documented.
- **@ml-reviewer**: per-year urban fraction trajectory honest; no silent thresholding tweaks.
