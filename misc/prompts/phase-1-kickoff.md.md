# Phase 1 kickoff prompt for @architect

Paste this into Claude Code at the project root after dropping the updated `CLAUDE.md`, `plan.md`, and the three `data/.../README.md` files in. The pre-1975 decision is set to TRUNCATE and CRISP availability is confirmed YES — both decisions are baked into the prompt below.

---

```
@architect — Phase 1 kickoff.

Read `CLAUDE.md` and `plan.md` first. Also read `data/raw/satellite-images/README.md`, `data/raw/socioeconomic/README.md`, and `data/archive/README.md`. Then read this brief and propose the Phase 1 task breakdown. Do NOT write any Task Briefs yet — propose the list of tasks, wait for my approval, then write the briefs.

## Decisions made (do not re-litigate)

1. **Pre-1975 data: TRUNCATE.** Dataset is 1975–2026 (52 years). No IGN digitisation. Aligns with both GHSL and CRISP lineage.

2. **CRISP availability: CONFIRMED.** GHS-WUP-R2025A (UN/JRC/VU/PBL/UN-DESA collaboration) gridded products are publicly downloadable from `human-settlement.emergency.copernicus.eu/ghs_wup2025.php`. Three products to ingest:
   - **GHS-WUP-BUILT R2025A** — built-up surface 1975–2100, 5-year intervals, 1km Mollweide. REQUIRED.
   - **GHS-WUP-DEGURBA R2025A** — Degree of Urbanisation 8-class categorical, same coverage. REQUIRED (used as cross-city standardisation signal in Phase 3).
   - **GHS-WUP-POP R2025A** — population distribution 1km, same coverage. RECOMMENDED but not blocking.

3. **GHSL is canonical for 1975–2020.** Existing SAR-derived masks remain canonical for 2021–2026. The 2014–2020 overlap window: GHS-BUILT-S (R2023A, 100m) canonical, SAR is cross-check only. If IoU between GHSL-2020 and SAR-2020 is below 0.7, surface as a finding in `runs/phase-1-realdata/results.md` — do not silence.

4. **GHS-WUP-R2025A is the canonical forecast comparator, NOT a training input.** It joins LR + persistence in the re-baseline. It is NOT mixed into the training data — same source as our historical ground truth (GHSL) but at 1km, so adding it as features would be redundant noise.

5. **Binary urban threshold: GHS-BUILT-S cell value > 20% of cell area** = urban. Keep continuous BUILT-S values alongside the binary stack (saved as `paris_urban_stack_continuous.npy [T×128×128]`, float32, m² built per cell). The continuous version is needed for Phase 5 calibration targets — do NOT discard it.

6. **CRISP upsampling: bilinear for continuous, nearest-neighbor for categorical.**
   - GHS-WUP-BUILT (continuous m²-built) → bilinear → `data/processed/crisp_built.npy [N_epochs × 128 × 128]` float32
   - GHS-WUP-DEGURBA (categorical 8-class) → nearest-neighbor → `data/processed/crisp_degurba.npy [N_epochs × 128 × 128]` uint8
   - GHS-WUP-POP (continuous) → bilinear → `data/processed/crisp_pop.npy [N_epochs × 128 × 128]` float32 (if ingested)
   - 1km → ~100m upsampling is intrinsically a ~10× factor; document explicitly in meta.json. The comparison is NOT at native resolution and that's a known limitation.

7. **Spatial frame: match existing SAR extent.** The 2014–2026 SAR masks define the canonical 128×128 grid. GHS-BUILT-S, GHS-BUILT-H, GHS-POP, and all GHS-WUP products must be reprojected and resampled to align exactly with this grid. Verify alignment with a 2020 GHSL-vs-SAR overlay sanity check before declaring the frame done. Verify GHS-WUP-BUILT 2020 vs GHS-BUILT-S 2020 alignment as a separate sanity check (both come from GHSL — large disagreement is a CRISP-allocation artefact worth surfacing).

8. **Output CRS: same as the existing pipeline (whatever `02_rasters.ipynb` currently uses for the 128×128 grid).** Reproject all GHS products out of Mollweide. Don't change the project CRS to Mollweide — that breaks downstream notebooks.

9. **Directory restructure precedes data ingestion.** The directories `data/raw/{ghsl,ghs_wup,osm,dem,socioeconomic,satellite-images}/`, `data/interim/`, `data/processed/`, and `data/archive/` already exist (the user has created them) along with the three README files. Phase 1 Task 1A handles the file movements:
   - **Move `data/raw/city_expansion_timeseries.csv` → `data/archive/synthetic_city_expansion_timeseries.csv`** (this file is misplaced — it's derived from synthetic masks, not a raw source).
   - **Move the four socioeconomic CSVs into `data/raw/socioeconomic/`** (population, GDP, unemployment, home_sales — they currently live elsewhere in `data/raw/` and need to move into the subdirectory).
   - **`paris_urban_stack.npy` and `static_priors.npy` do not currently exist on disk** (they're outputs of `02_rasters.ipynb`, not preserved between runs). Task 1A's "move to archive" for these is a no-op; do not synthesise placeholder files.

10. **Update all notebook filepaths after restructure.** Once files are moved, every notebook that reads or writes these paths must be updated:
    - `preprocessing.ipynb` — currently reads socioeconomic CSVs from old paths; update to `data/raw/socioeconomic/{population,gdp,unemployment,home_sales}.csv`. Output remains `data/processed/socioeconomic.csv`.
    - `01_morphological.ipynb` — currently writes `timeseries.csv` (or `city_expansion_timeseries.csv`) to wherever it currently writes. Update output path to `data/processed/timeseries.csv`. Update any input read paths consistently.
    - `02_rasters.ipynb` — currently reads SAR images from `data/satellite-images/`, update to `data/raw/satellite-images/`. Update output paths to write into `data/processed/`. Add new input paths for GHSL, GHS-BUILT-H, GHS-POP, OSM, DEM, GHS-WUP-* products in `data/raw/...` per the structure in CLAUDE.md.
    - `03_model.ipynb` — currently reads from wherever the synthetic stack lived; update to read from `data/processed/`. Should never touch `data/raw/` or `data/interim/`.
    - `04_future.ipynb` — same as `03_model.ipynb`. Reads from `data/processed/`, writes `paris_expansion.json` to wherever the frontend expects it.
    - `00_baseline_logreg.ipynb` — update inputs to read from `data/processed/`.
    - **Verify restart-and-run-all works** for every modified notebook before declaring Task 1A complete. Hidden cell-execution-order state is a known concern — don't accept "it ran" as evidence; require fresh-kernel execution.
    - This is a single Task Brief (call it "Restructure data layout and update notebook paths") that the @data-validator must approve before any GHSL ingestion task starts. Path errors propagate downstream silently.

11. **Investigate the home_sales freeze.** The `home_sales` column in `socioeconomic.csv` shows a constant value from 2007 onward. Open the raw `home_sales.csv` to determine whether the freeze is in raw or introduced by `preprocessing.ipynb`. Document outcome in `data/raw/socioeconomic/README.md`. This is a small task but should land before re-extracted morphological features depend on potentially-broken socioeconomic feature engineering.

## Data on disk

After downloads complete, `data/raw/` will contain:

```
data/raw/
├── ghsl/
│   ├── GHS_BUILT_S_E{1975,1980,...,2020}_GLOBE_R2023A_54009_100_V1_0.tif (10 epochs)
│   ├── GHS_BUILT_H_ANBH_E2018_GLOBE_R2023A_54009_100_V1_0.tif
│   └── GHS_POP_E{1975,...,2020}_GLOBE_R2023A_54009_100_V1_0.tif (10 epochs)
├── ghs_wup/
│   ├── built/    (GHS-WUP-BUILT R2025A, 26 epochs 1975–2100, 1km Mollweide)
│   ├── degurba/  (GHS-WUP-DEGURBA R2025A, same epochs)
│   └── pop/      (GHS-WUP-POP R2025A, same epochs, optional)
├── osm/
│   └── ile-de-france-latest.osm.pbf
├── dem/
│   └── paris_dem.tif (Copernicus GLO-30 from OpenTopography, bbox ~1.85°E to 2.80°E, 48.55°N to 49.10°N)
├── socioeconomic/
│   ├── population.csv
│   ├── gdp.csv
│   ├── unemployment.csv
│   ├── home_sales.csv
│   └── README.md
└── satellite-images/
    ├── paris_2014.jpg ... paris_2026.jpg (Sentinel-1 false-colour composites)
    └── README.md
```

Note: socioeconomic CSVs and `city_expansion_timeseries.csv` may currently live elsewhere in `data/raw/` (flat) — Task 1A moves them into the proper subdirectories.

## Phase 1 deliverables (what success looks like)

End of Phase 1, the following must exist:

**Directory and documentation:**
- `data/` reorganised into `raw/` `interim/` `processed/` `archive/` per `CLAUDE.md`
- All notebooks read/write from new paths and pass restart-and-run-all
- `data/archive/synthetic_city_expansion_timeseries.csv` moved from previous location
- `data/raw/satellite-images/README.md`, `data/raw/socioeconomic/README.md`, `data/archive/README.md` present and accurate (already created by user, but Task 1B should update socioeconomic/README.md with home_sales investigation outcome)
- home_sales freeze investigated and outcome documented in `data/raw/socioeconomic/README.md`

**Data artefacts (in `data/processed/`):**
- `paris_urban_stack.npy [52×128×128]` binary, dual-source (GHSL 1975–2020, SAR 2021–2026)
- `paris_urban_stack_continuous.npy [46×128×128]` float32, GHS-BUILT-S m²-built values for 1975–2020 only (SAR years stay binary)
- `static_priors.npy [128×128×N]` real, with documented channel order in `meta.json`. Replaces synthetic priors. Channels: road density, distance-to-road, elevation, slope, water mask, building height (BUILT-H 2018), population density (POP 2020). Architect to confirm channel count + order.
- `crisp_built.npy [26×128×128]` float32, GHS-WUP-BUILT R2025A 1975–2100 at 5-year intervals, bilinear-upsampled from 1km
- `crisp_degurba.npy [26×128×128]` uint8, GHS-WUP-DEGURBA R2025A 1975–2100 at 5-year intervals, nearest-neighbor-upsampled from 1km
- `crisp_pop.npy [26×128×128]` float32 (if POP ingested)
- `feature_matrix.npy [52×F]` re-extracted morphological features from `01_morphological.ipynb` run on real masks (not synthetic ellipses)
- `socioeconomic.csv` extended through 2026 (or as far as data is publicly available; document the cutoff)
- `timeseries.csv` re-extracted from real masks (replaces the misplaced synthetic one)
- `meta.json` with full data lineage per `CLAUDE.md` schema

**Reports (in `runs/phase-1-realdata/`):**
- `results.md` — re-baselined numbers (deep model 5-seed, LR Variant A, persistence, GHS-WUP-BUILT comparator) with explicit decision-rule outcome
- `overlap_report.md` — two overlap analyses:
  - GHS-BUILT-S vs SAR for 2014–2020: IoU table with disagreement maps if any year's IoU < 0.7
  - GHS-WUP-BUILT vs GHS-BUILT-S for 2020 (sanity check on CRISP allocation): aggregate IoU after our 100m → 1km aggregation, disagreement map

## What I expect from you in this turn

A numbered list of proposed Task Briefs for Phase 1. For each: title, one-sentence goal, primary deliverable, which reviewer is critical (@ml-reviewer or @data-validator), and rough effort estimate. Order them by dependency — restructure + notebook path updates first, home_sales investigation second, data ingestion in dependency order, re-baseline last. Flag anything in this brief that's underspecified or that you'd push back on. Do NOT write the briefs themselves until I approve the list.

If you spot a contradiction between this brief and `CLAUDE.md` / `plan.md`, surface it before doing anything else.
```

---

## Notes before sending

**Confirm GHS-WUP download mechanics.** The page lists per-product download links. Click through one to confirm the format — likely separate GeoTIFFs per epoch, possibly bundled in a zip. The R2025A documentation PDF at `human-settlement.emergency.copernicus.eu/documents/GHSL_WUPProjections_R2025.pdf` has the canonical answer if anything is unclear.

**Tile vs single-file for GHS-WUP.** At 1km resolution the global file is small (~50–200 MB per epoch), so single-file global download is the obvious choice. No tile-stitching needed.

**Don't pre-compute aggregations.** The brief deliberately does NOT pre-aggregate our 100m predictions to 1km for CRISP comparison — that's a Phase 4 task. Phase 1 just lands the raw upsampled CRISP arrays so they're available for whichever phase needs them.

**The threshold (20%) is the same as before** — you can override before sending if you want a different value. Conservative range is 10–50%; 20% is conventional and matches GHSL's internal SMOD hierarchy assumptions.

**Notebook path updates are a single critical task.** Decision 10 is the riskiest piece of the restructure — a missed path leads to silent failures or to notebooks reading stale data from old locations. The @data-validator agent should treat this task as load-bearing and require evidence (kernel restart + full run) before approval.

After @architect responds with the proposed task list, review against the deliverables list above. If the breakdown covers everything, approve and let it write the briefs. If anything is missing, push back before brief-writing — that's the cheapest place to catch scope errors.
