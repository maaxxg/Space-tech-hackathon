# Sentinel-1 SAR composites

This directory contains 13 false-colour RGB JPEG composites of Sentinel-1 SAR imagery for Paris, one per year from 2014 to 2026 (`paris_2014.jpg` … `paris_2026.jpg`).

## What these files are

Each `.jpg` is a false-colour visualisation of Sentinel-1 SAR backscatter, where different polarisations and dates are mapped to the R, G, B channels of an RGB image. Urban (built-up) surfaces typically appear bright in the R channel due to strong volumetric backscatter from buildings.

## How they're used in the pipeline

`02_rasters.ipynb` reads these files and applies an R-channel threshold to produce binary urban masks. After Phase 1 these masks are canonical for **2021–2026** only (the 6 years GHSL R2023A doesn't cover). For 2014–2020, GHSL is canonical and the SAR-derived masks are kept as cross-check artefacts in `data/interim/sar_masks_binary/`.

## Known limitations

**These are visualisation products, not raw SAR data.** The "proper" remote-sensing pipeline would consume Ground Range Detected (GRD) or Single Look Complex (SLC) products directly from Copernicus DataSpace and threshold actual backscatter values (typically VV or VH polarisation in dB). Working from JPEGs introduces several issues:

- **Lossy compression artefacts** that don't exist in raw SAR
- **Quantisation** to 8-bit RGB instead of native 16-bit float backscatter
- **Pre-applied colour stretching** that may not be consistent across years
- **No metadata** about acquisition geometry, incidence angle, calibration

For Phase 1 these limitations are acceptable because the SAR coverage is only 6 canonical years (2021–2026) and the GHSL data takes over for the longer historical period. Replacing this stack with raw GRD/SLC processing is in `plan.md`'s **Future-work backlog** as a Phase 2+ improvement.

## Provenance

The original Sentinel-1 acquisitions are publicly available from Copernicus DataSpace (https://dataspace.copernicus.eu/). The current JPEGs are derived from a previous processing run; the exact pre-processing parameters (which polarisations, which dates, which colour stretch) are not currently documented in the project. If/when these files are re-derived from raw GRD products in a future phase, that processing should be fully scripted and logged.

## Do not

- Do not delete these files without explicit task approval — they're the only data source for 2021–2026 urban masks.
- Do not modify them in place — treat as read-only raw inputs.
- Do not promote SAR-derived masks back to canonical for 2014–2020 — GHSL is canonical for that window after Phase 1.
