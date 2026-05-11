# Task 004 — GHS-WUP-R2025A ingestion (CRISP comparator)

## Goal

Reproject and upsample the three GHS-WUP-R2025A products (BUILT, DEGURBA, POP) from 1km Mollweide to the project's **256×256 at 100 m/cell** frame (or **128×128 at 100m** if Task 003's compute fallback was invoked) across all 26 epochs (1975–2100, 5-year intervals), saving canonical `crisp_*.npy` arrays for use as the Phase 4 forecast comparator and Phase 6 visualisation overlay.

## Context

GHS-WUP-R2025A is the UN/JRC/VU/PBL canonical urban projection. CRISP shares historical lineage with GHSL (1975–2020 in WUP is GHSL aggregated to 1km; 2020–2100 is the CRISP forecast). Ingesting all three products in one task because the reprojection plumbing is the same and they're consumed together by Phase 4 and Phase 6.

## Decisions baked in

- **Frame:** read from `data/processed/_frame.json` (Task 003). EPSG:2154, 100m cells, shape determined by Task 003 (default 256×256, fallback 128×128).
- **Resampling:**
  - BUILT (continuous m²-built): **bilinear** upsampling from 1km to 100m. Document the 10× linear / 100× areal upsampling ratio explicitly in `meta.json` — the comparison to our 100m-native data is intrinsically asymmetric, surface that.
  - DEGURBA (categorical 8-class): **nearest-neighbor**.
  - POP (continuous people/cell): **bilinear**.
- **Unit preservation (CRITICAL — explicit decision):** Each upsampled 100m cell carries the **full 1km-cell value** of BUILT (m²-built per original 1km cell) and POP (people per original 1km cell). Values are **NOT divided by the upsample factor** (~100× areal). Rationale: simple bilinear-without-renormalisation. The 10×10 block of 100m cells covering one 1km input cell will (approximately, with bilinear smoothing) all carry that 1km cell's value, so summing the 10×10 block recovers ~100× the original — Phase 4 aggregation comparison code must explicitly handle this. Alternative ("divide by 100 so block sum recovers original 1km value") is rejected to keep the upsampling lossless and to avoid hiding the asymmetry in the data itself; we surface it in `meta.json` and handle it explicitly downstream.
- **Output dtypes:**
  - `crisp_built.npy` — float32, m²-built per **original 1km cell**, replicated/smoothed across the 10×10 block of 100m cells.
  - `crisp_degurba.npy` — uint8, class IDs as defined in GHS-WUP-DEGURBA documentation. Nearest-neighbor preserves class label per 100m cell.
  - `crisp_pop.npy` — float32, people per **original 1km cell**, same replication semantics as BUILT.
- **Epoch coverage:** all 26 input TIFs per product, every 5 years 1975–2100. Year ordering recorded in `meta.json`.
- **POP is required**, not optional (Q response mode: simpler to ingest all three together than litigate per-product).
- **Output location:** intermediate GeoTIFFs in `data/interim/crisp_reprojected/{built,degurba,pop}/`. Final `.npy` arrays in `data/processed/`.

## Inputs

- `data/raw/ghs_wup/built/GHS_WUP_BUILT_S_E{YEAR}_GLOBE_R2025A_54009_1000_V1_0.tif` — 26 files (1975–2100 step 5), Mollweide 54009, 1km.
- `data/raw/ghs_wup/degurba/GHS_WUP_DEGURBA_E{YEAR}_GLOBE_R2025A_54009_1000_V1_0.tif` — 26 files, same.
- `data/raw/ghs_wup/pop/GHS_WUP_POP_E{YEAR}_GLOBE_R2025A_54009_1000_V1_0.tif` — 26 files, same.
- `data/processed/_frame.json` — frame definition from Task 003.

## Outputs

- `data/interim/crisp_reprojected/built/E{YEAR}.tif` — 26 GeoTIFFs in EPSG:2154 on project frame, float32, bilinearly upsampled.
- `data/interim/crisp_reprojected/degurba/E{YEAR}.tif` — 26 GeoTIFFs, uint8, nearest-neighbor upsampled.
- `data/interim/crisp_reprojected/pop/E{YEAR}.tif` — 26 GeoTIFFs, float32, bilinear.
- `data/processed/crisp_built.npy` — `[26, H, W]` float32 (default `[26, 256, 256]`; fallback `[26, 128, 128]`). Year ordering documented in `meta.json` `crisp_epochs` field: `[1975, 1980, ..., 2100]`.
- `data/processed/crisp_degurba.npy` — `[26, H, W]` uint8. Same year ordering.
- `data/processed/crisp_pop.npy` — `[26, H, W]` float32. Same year ordering.
- New cells in `notebooks/02_rasters.ipynb` performing the CRISP ingestion. Same notebook as Task 003 — keep one notebook per pipeline stage per project convention.
- New `meta.json` block documenting CRISP unit preservation (see "meta.json schema additions" below).

## meta.json schema additions

This task contributes the following structure (Task 009 writes the final `meta.json`; this task ensures the developer records the exact strings here for Task 009 to copy in):

```json
"sources": {
  "ghs_wup_built": {
    "release": "R2025A",
    "resolution_m": 1000,
    "upsampled_to_m": 100,
    "upsampling_method": "bilinear",
    "upsample_ratio_linear": 10,
    "upsample_ratio_areal": 100,
    "unit": "m²-built per original 1km cell (NOT divided by upsample factor; 10×10 block of 100m cells in crisp_built.npy carries the original 1km value, so block sum recovers ~100× the 1km value — Phase 4 aggregation comparison handles this explicitly)"
  },
  "ghs_wup_degurba": {
    "release": "R2025A",
    "resolution_m": 1000,
    "upsampled_to_m": 100,
    "upsampling_method": "nearest"
  },
  "ghs_wup_pop": {
    "release": "R2025A",
    "resolution_m": 1000,
    "upsampled_to_m": 100,
    "upsampling_method": "bilinear",
    "upsample_ratio_linear": 10,
    "upsample_ratio_areal": 100,
    "unit": "people per original 1km cell (same unit-preservation semantics as ghs_wup_built)"
  }
}
```

## Acceptance criteria

1. **All 26 epochs ingested per product.** No missing year. Shape and dtype as specified above.
2. **Frame parity with Task 003.** All CRISP interim GeoTIFFs share `crs`, `transform`, `width`, `height` identical to the GHSL interim GeoTIFFs. data-validator verifies via direct comparison.
3. **CRISP-vs-GHSL 2020 sanity check (a finding to record, not a gate).** Aggregate `paris_urban_stack_continuous.npy[year=2020]` (the 2020 native epoch from Task 003) to 1km blocks (10×10 cell sums of m²-built at 100m → 1km-cell totals), compare to `crisp_built.npy[year=2020]` aggregated-back-to-1km (sum of the 10×10 block, which by the unit-preservation decision recovers ~100× the original 1km value, so divide by 100 before comparing). Compute mean absolute difference per 1km cell as a fraction of cell area. Both come from GHSL, so disagreement should be small. Record the number in the developer completion summary; **a > 10% mean absolute difference is a finding worth investigating** (probably allocation-method differences in CRISP vs raw GHSL aggregation), but is not a stop condition for this task.
4. **DEGURBA class set check.** Unique values in `crisp_degurba.npy` are a subset of the documented GHS-WUP-DEGURBA class IDs. Developer reports the observed unique values in the completion summary.
5. **No NaN / Inf / negative values** in BUILT or POP arrays.
6. **Determinism.** Re-running the notebook produces byte-identical `crisp_*.npy` arrays.
7. **Restart-and-run-all** of `02_rasters.ipynb` (now containing both Task 003 and Task 004 sections) works from a clean kernel.
8. **Unit preservation documented.** The `meta.json schema additions` block above is recorded in the developer completion summary verbatim, and Task 009 will copy it into the final `meta.json`. Failure to record the unit-preservation semantics is a review-block by the data-validator.

## Phase 4 handoff note (carry-forward)

**Phase 4 aggregation will need explicit unit handling because of this task's unit-preservation decision.** Concretely:

- To compare `crisp_built.npy[year=Y, :, :]` (100m grid carrying 1km-cell values, replicated/smoothed across 10×10 blocks) against either our model's 100m predictions or against aggregated-to-1km views, Phase 4 code must:
  - For 100m-vs-100m comparison: divide `crisp_built.npy` by 100 (areal upsample factor) to recover m²-built per 100m cell. Or, better, work at 1km-aggregated resolution and avoid the asymmetric comparison entirely.
  - For 1km-aggregated comparison (the apples-to-apples view): aggregate our 100m predictions by 10×10 block sum to get m²-built per 1km cell; aggregate `crisp_built.npy` by 10×10 block sum and divide by 100 (or equivalently take the 10×10 block mean) to recover the original 1km value.
- This handoff note must be referenced from Phase 4's task brief when written. Do not lose track of the unit semantics across the phase boundary.

## Non-goals / Later

- No comparison plots vs our model. Task 010 uses CRISP as a comparator; this task only ingests.
- No "downscaling" of CRISP via ML. Bilinear upsampling is the documented method; surface its limitations rather than hide them.
- Frontend overlay rendering is Phase 6.
- Phase 4 aggregation logic is **not** built here. Only the unit-preservation decision and the handoff note are.

## Dependencies

- Task 003 (frame definition is consumed here).

## Effort

1.5 days. Mostly the same plumbing as Task 003 applied three times.

## Reviewers

- **@data-validator** (primary): frame parity with GHSL, no missing epochs, dtype correctness, units documented in `meta.json` consistently and verbatim per the schema additions block above.
- **@ml-reviewer**: CRISP-vs-GHSL 2020 sanity number recorded honestly; upsampling method noted as a known asymmetry, not glossed; Phase 4 handoff note present and accurate.
