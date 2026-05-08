# GHSL/SAR Overlap Report — Phase 1

Compares GHSL binary masks (canonical 1975–2025, Task 003) against SAR binary masks (cross-check, Task 006) on 8 overlap years: 2014–2020 and 2025.

## 1. Headline Table

| year | ghsl_native_or_interp | iou_ghsl_vs_sar | f1_ghsl_vs_sar | ghsl_urban_frac | sar_urban_frac |
|------|------------------------|-----------------|----------------|-----------------|----------------|
| 2014 | interp                 | 0.2438          | 0.3920         | 0.7498          | 0.2254         |
| 2015 | native                 | 0.2616          | 0.4147         | 0.7498          | 0.2460         |
| 2016 | interp                 | 0.2874          | 0.4465         | 0.7498          | 0.2745         |
| 2017 | interp                 | 0.2812          | 0.4389         | 0.7498          | 0.2665         |
| 2018 | interp                 | 0.3172          | 0.4816         | 0.7529          | 0.3079         |
| 2019 | interp                 | 0.2889          | 0.4483         | 0.7529          | 0.2760         |
| 2020 | native                 | 0.2940          | 0.4544         | 0.7529          | 0.2822         |
| 2025 | native                 | 0.3207          | 0.4856         | 0.7532          | 0.3141         |

## 2. Plain-English Verdict

All 8 overlap years have IoU well below 0.7 — the threshold defined in the Task Brief as requiring explicit surfacing. The four lowest-IoU years are described below; the remaining years follow the same pattern at slightly higher IoU values.

**Four lowest-IoU years:**

- **2014:** GHSL 2014 is linearly interpolated from the 2010 and 2015 native epochs, yielding a high urban fraction (~75%). SAR 2014 detects only ~23% urban area. The large gap (IoU 0.2438) reflects SAR underdetection and geo-alignment uncertainty.

- **2015:** GHSL 2015 is a native epoch (not interpolated) with ~75% urban fraction. SAR 2015 returns ~25% urban area, giving IoU 0.2616. Disagreement on a native GHSL epoch is strong evidence of a geo-alignment or threshold incompatibility between the two sources.

- **2017:** GHSL 2017 is interpolated (~75% urban fraction). SAR 2017 detects ~27% urban area (IoU 0.2812). Systematic SAR underdetection persists.

- **2016:** GHSL 2016 is interpolated (~75% urban fraction). SAR 2016 detects ~27% urban area (IoU 0.2874). Consistent with systematic SAR underdetection across all years.

Remaining years (2016–2020, 2025) all exhibit the same pattern: GHSL urban fraction ~75–75.3%, SAR urban fraction ~27–31%, IoU in the range 0.28–0.32. This is a consistent cross-year SAR underdetection signature, not year-specific noise.

## 3. Native-vs-Interpolated GHSL Comparison

- **Native GHSL epochs** (2015, 2020, 2025): mean IoU vs SAR = **0.2921**
- **Interpolated GHSL years** (2014, 2016, 2017, 2018, 2019): mean IoU vs SAR = **0.2837**

The difference is negligible (+0.0084). IoU does not systematically differ between native and interpolated GHSL years. The disagreement is driven by GHSL–SAR source incompatibility (geo-alignment and threshold mismatch), not by GHSL interpolation error.

## 4. Geo-Alignment Finding

SAR masks (Task 006) were resized to the project frame using a 1:1 pixel mapping (PIL LANCZOS) without geospatial reprojection. This is a known limitation documented in Task 006 and `data/raw/satellite-images/README.md`.

**GEO-ALIGNMENT ASSUMPTION IS SUSPECT.** IoU on native GHSL epochs (2015, 2020, 2025) — unaffected by GHSL interpolation error — is 0.2616, 0.2940, 0.3207, all below 0.4. Consistently low IoU on native epochs is strong evidence that the 1:1 resize alignment is unreliable for this SAR source.

Consequence: the **SAR cross-check is unreliable** for the 2014–2025 window. The **GHSL canonical source is unaffected** — GHSL masks derive from GHS-BUILT-S R2023A with correct geospatial reprojection (Task 003). SAR is cross-check only; low IoU does not invalidate GHSL.

For the 2026 SAR-canonical year, the same geo-alignment uncertainty applies. This is a Phase 2+ improvement: ingest raw GRD products from Copernicus DataSpace with proper geospatial reprojection rather than JPEG false-colour composites.

## 5. Implication for Task 010 Re-Baseline

The overlap report does **not** change the canonical source assignment for any year:

- Years 1975–2025 (indices 0–50): **GHSL canonical** (GHS-BUILT-S R2023A via Task 003).
- Year 2026 (index 51): **SAR canonical** (sar_E2026.npy via Task 006).

SAR masks for 2014–2025 remain cross-check artefacts in `data/interim/sar_masks_binary/`. Even with IoU below 0.4 on native GHSL epochs, the GHSL canonical assignment stands: GHSL data quality is independent of SAR agreement. Disagreement is surfaced as a finding, not silenced.

Task 010 should proceed using `data/processed/paris_urban_stack.npy` (52 years, dual-source) without modification. If the SAR 2026 urban extent is considered unreliable due to geo-alignment issues, that is a model-input quality caveat for Task 010 to document, not a reason to change canonical assignment.

## 6. CRISP-vs-GHSL 2020 Sanity Check (Carry-Forward from Task 004)

This section reproduces the Task 004 finding for completeness. Numbers are **not re-computed** here; they are copied from the Task 004 developer completion summary.

**Mean absolute fractional difference per 1 km cell (2020): 2.57%**

Comparison: GHS-BUILT-S R2023A built-up surface at 2020 (from `paris_urban_stack_continuous.npy[epoch_idx=9]`, GHSL 100m aggregated to 1km) vs GHS-WUP-BUILT R2025A at 2020 (from `crisp_built.npy[epoch_idx=9]`, native 1km).

Both datasets derive from the same GHSL lineage: GHS-BUILT-S R2023A is the 100m source; GHS-WUP-R2025A is GHS-BUILT-S aggregated to 1km. The 2.57% mean absolute fractional difference is consistent with aggregation-method differences between the R2023A and R2025A releases (different resampling kernels, potential minor boundary updates). It is **not** a projection error.

This provides confidence that our GHSL-derived binary stack aligns with the UN/JRC/VU/PBL reference at the shared historical epoch. The apples-to-apples comparison is always at 1km resolution (aggregate ours up, not bilinearly resample theirs down).
