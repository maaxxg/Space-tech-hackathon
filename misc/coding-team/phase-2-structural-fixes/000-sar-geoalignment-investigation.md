# Task 000 — SAR JPEG geo-alignment investigation (discovery, not fix)

## Goal

Determine the actual geographic extent, CRS, and consistency of the SAR JPEG composites (`data/raw/satellite-images/paris_2014.jpg` through `paris_2026.jpg`) so that any later fix-task is scoped against a known root cause rather than a guess. **This is a discovery task. No pipeline code changes. No re-generation of `paris_urban_stack.npy`. No mask re-thresholding.**

## Context

Task 007 (Phase 1) computed GHSL-vs-SAR overlap IoU on the 2014–2020 cross-check window and on the 2025-vs-2025 spot check. Result: IoU **0.24–0.32 across all 8 overlap years** — every year falls below the 0.4 suspect threshold. GHSL urban fraction is ~75% within the 12.8 km × 12.8 km Paris frame; SAR-derived urban fraction is 22–31% on the same frame. The SAR JPEGs are 1494×748 pixels and were 1:1-resized to the model frame (256×256 or fallback 128×128) under the assumption that they cover the same extent as the project frame. **That assumption is almost certainly wrong** — the magnitude of disagreement is bigger than aspect-ratio mismatch alone explains.

This task investigates *why* before any fix-task is scoped.

## Hypotheses (enumerate; investigation must identify which is true)

1. **Wide-area Île-de-France composites.** The SAR JPEGs cover an area substantially larger than the 12.8 × 12.8 km Paris frame (e.g., the full Île-de-France region, >50 km extent). Resizing 1:1 to the project frame compresses a much larger region into our window, so most "urban" pixels in our 12.8 km Paris frame are actually outside Paris in the source JPEG. **Current working hypothesis.**
2. **Correctly framed but different bounds.** The JPEGs cover ~12 km × 12 km but with different lat/lon bounds than the project frame (e.g., centred on a different point, or rotated). The pixel-to-metre ratio is roughly correct but the spatial alignment is off.
3. **Varying frame extents across years.** Different JPEGs were generated with different crop parameters / zoom levels across years, so even if one year happens to align, others don't. Inconsistent crops would also explain why IoU stays low across all 8 years rather than being good for some and bad for others.
4. **No consistent geo-reference.** The JPEGs are visualisation products with no reliable geo-reference at all; recovering bounds requires manual ground control points (landmarks → known coordinates).

These are not mutually exclusive — e.g., (1) + (3) is possible. The investigation should rank them by evidence.

## Investigation steps (no code changes to pipeline)

1. **Inspect image metadata / EXIF** for any geo-referencing information (GPS tags, GDAL metadata, embedded comments, sidecar files).
2. **Compare JPEG aspect ratio and pixel dimensions** to known Paris map tiles / standard SAR composite framings. 1494×748 has aspect ~2:1 — note any standard product that matches.
3. **Check old synthetic-era pipeline code** for the original JPEG crop parameters, source URL, or any commented note in `02_rasters.ipynb` or earlier commits about how the JPEGs were obtained / cropped.
4. **Visual overlay / landmark triangulation.** Open one or two JPEGs and identify recognisable landmarks: Seine bend through central Paris, Bois de Boulogne (large green/dark area west), Bois de Vincennes (east), Charles de Gaulle airport (NE), Orly airport (S). Annotate approximate pixel coordinates of these landmarks; cross-reference to known lat/lon to estimate bounds.
5. **Cross-year consistency check.** Confirm whether all 13 JPEGs (2014–2026) have identical pixel dimensions. Visually flick between them — is the framing identical, or do crops shift? If shifts, hypothesis 3 is in play.
6. **Predicted-IoU sanity check.** If bounds can be estimated under each hypothesis, compute the expected IoU between a GHSL-2020 mask and a SAR-2020 mask under that assumed framing, and compare to the observed 0.24–0.32. The hypothesis whose predicted IoU best matches observation is the leading candidate.

## Deliverable

A diagnosis document at `runs/phase-1-realdata/sar_geoalignment_diagnosis.md` containing:

- One-paragraph summary of which hypothesis is confirmed (or, if inconclusive, the leading candidate and remaining ambiguity).
- Evidence trail: EXIF/metadata findings, landmark coordinates with estimated bounds, cross-year framing consistency observation, predicted-vs-observed IoU comparison.
- Recommendation for the follow-up fix-task scope (e.g., "re-crop JPEGs to project frame using estimated bounds X / Y / Z and re-threshold" vs "abandon SAR as a spatial training signal until raw GRD products are ingested").

## Non-goals / Later

- **No fix.** Do not re-crop the JPEGs, do not re-threshold, do not regenerate `paris_urban_stack.npy`. The fix-task is scoped after this investigation lands.
- **No raw SAR (GRD/SLC) ingestion.** That is a separate Phase 2+ improvement, independent of this geo-alignment question.
- **No change to `meta.json` or any `data/processed/` artefact.**

## Dependencies

None. Can start immediately.

## Effort

0.5 day.

## Reviewers

- **@data-validator** (sole reviewer): the deliverable is a data-lineage diagnosis, no ML-specific concerns.

## Blocker status

- **NOT a blocker** for Phase 1 completion (Task 010 reports SAR-2026 with a known-limitation footnote — see Task 010 Edits B and D).
- **NOT a blocker** for Phase 2 model changes that don't rely on SAR as a spatial training signal (e.g., lag-of-mask inputs, unidirectional LSTM).
- **IS a blocker** for any task that depends on SAR as a spatial training signal — currently only Task 010 Category B, which is already flagged as a soft data point.
