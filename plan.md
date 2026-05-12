# plan.md

Detailed phase roadmap for the Paris urban expansion forecasting pipeline. Read alongside `CLAUDE.md` (project context, conventions, directory structure, meta.json schema) and the per-task briefs under `misc/coding-team/`.

## Thesis

The project's biggest weakness is **circular synthetic data**: the 1970–2013 urban masks are procedurally generated from morphological features. Phase 0 confirmed this: per-pixel logistic regression with lag features beats the deep model 0.939 vs 0.473 IoU on the synthetic data — a result driven both by synthetic circularity and by the deep model not having access to lag-of-mask inputs that LR uses.

The Sentinel-1 SAR-derived masks for 2014–2026 (`data/raw/satellite-images/`) are real-data, but they are JPEG false-colour composites rather than raw SAR products, and after Phase 1 they are canonical only for **2021–2026** (the 6 years GHSL doesn't cover). For 2014–2020 the GHSL data takes over as canonical and SAR becomes a cross-check.

The socioeconomic data (population, GDP, unemployment, home_sales) is real, sourced from INSEE / equivalent agencies. One known issue: home_sales values are frozen 2007+, likely due to a real source-data publication change. Investigated and documented in Phase 1.

`city_expansion_timeseries.csv` is currently misplaced in `data/raw/`. It's a derived artefact from the synthetic urban masks, not a raw source. Phase 1 moves it to `data/archive/` and regenerates from real GHSL masks.

Phase 1 (real data + directory restructure + GHSL/CRISP ingestion) remains load-bearing. Everything compounds from it.

## CRISP framing — the canonical reference

The **GHS-WUP-R2025A** product family (Global Human Settlement — World Urbanisation Prospects, Release 2025A) is the canonical UN-endorsed reference for gridded urban projections. Published by the JRC in collaboration with Vrije Universiteit Amsterdam (Spinlab), PBL Netherlands Environmental Assessment Agency, and the UN DESA Population Division.

The product family integrates GHSL historical data with CRISP forecasts in a single coherent timeline:

- **1950–1970**: backcasting from national-definition urban/rural data using the Degree of Urbanisation framework
- **1975–2020**: GHSL directly (longest time series, transparent method) — same source we use for our 100m historical period
- **2020–2100**: CRISP model output — fractional regression + cubist ML allocation, 1km² global resolution

Three gridded R2025A datasets are publicly downloadable from `human-settlement.emergency.copernicus.eu/ghs_wup2025.php` and matter for this project:

- **GHS-WUP-BUILT** — built-up surface, 1975–2100, 5-year intervals, 1km
- **GHS-WUP-POP** — population distribution, 1975–2100, 5-year intervals, 1km
- **GHS-WUP-DEGURBA** — Degree of Urbanisation classification (8 classes), 1975–2100, 5-year intervals, 1km

This means CRISP is **not a competitor to displace** — it's the canonical reference we calibrate against. Concretely:

- CRISP's historical period **is GHSL** — we share data lineage for 1975–2020 with the official projection
- CRISP's forecast (2020–2100) is the **established benchmark** any Paris forecaster needs to be compared against
- CRISP runs at 1km²; our project runs at ~80–100m on a 128×128 grid centred on Paris
- Strategic positioning: "high-resolution interactive Paris view, calibrated against the official UN/JRC/VU/PBL projection, extended with city-specific data and scenarios"

This reframes Phase 1 (CRISP ingestion is now **required**, not optional), Phase 4 (forecast comparison is concrete and quantitative), and Phase 6 (visualisation overlay is a confirmed feature).

## Decision principles

- **Compare to baseline.** Every change is multi-seed (≥3) compared against the LR floor and against GHS-WUP-R2025A outputs. If it doesn't beat both, surface the result honestly.
- **One phase at a time.** Some can run in parallel (noted below); the architect signs off on parallelism explicitly.
- **Negative results count.** A phase that demonstrates "X doesn't help" is a completed phase, not a failure.
- **Stop when the answer is honest.** A clear "we cannot reliably forecast 50 years from this data" is more valuable than a confident-looking single trajectory.
- **Architecture must earn its seat.** The polar+LSTM is a strong prior with no evidence yet of pulling its weight. Phase 2.5 (formerly Phase 7) tests this earlier.
- **Trivial-solution detection is standing infrastructure, not a one-time check.** Every re-baseline from Phase 2 onward must report, alongside IoU: (a) whether area_loss (or equivalent constraint) engaged during training (non-trivial magnitude at convergence), (b) val_recall and val_precision separately, (c) predicted vs observed total urban area at the final checkpoint. A model with recall ≈ 1.0 and precision ≈ IoU has not been evaluated — it has found the "predict everything urban" attractor and exploited class balance. This diagnostic requirement carries forward to Phase 2.5 architecture comparison, Phase 3 multi-city re-baseline, and Phase 5 uncertainty re-baseline. Task briefs that omit it should be flagged by reviewers as incomplete.

## Status legend

`[ ]` not started  ·  `[~]` in progress  ·  `[x]` done  ·  `[—]` skipped / superseded

---

## Phase 0 — Baselines and diagnostics  `[x]`

**Outcome (2026-05-01):**
- Deep model val IoU = 0.4731 ± 0.014 over 5 seeds, strict determinism held
- LR Variant A val IoU = 0.9392 (8 features); persistence = 0.9321
- Decision rule fired: deep model loses by 0.46 IoU. Expected given (a) circular synthetic labels and (b) deep model has no access to lag-of-mask inputs that LR/persistence exploit
- Collapse not detected (across-seed pixel std = 0.049, well above zero)
- Phase 0 numbers are characterisation only — they will be re-baselined on real data in Phase 1

**Carry-forward implications for later phases:**
- Phase 2 must add lag-of-mask inputs to the deep model. Without these, even real-data LR will likely beat the deep model for the same structural reason
- Reliability diagram showed ECE = 0.196 for deep model vs ~0.012 for LR — calibration is a real problem, not just IoU
- Checkpoint selection uses val_loss not val_IoU; Phase 2 should consider switching

---

## Phase 1 — Real data  `[x]` — COMPLETE 2026-05-11

**Goal:** Replace synthetic 1970–2013 urban masks with GHSL. Replace synthetic static priors with real OSM/DEM/water layers. Cross-check against the existing real SAR-derived 2014–2026 masks. Ingest GHS-WUP-R2025A as canonical comparator. Restructure `data/` directory and document data provenance.

**Tasks (logical groups; architect determines exact Task Brief breakdown):**

### 1A — Directory restructure (precedes data ingestion)

- Reorganise `data/` into `raw/` `interim/` `processed/` `archive/` per the structure documented in `CLAUDE.md`.
- **Move existing artefacts to `archive/`:**
  - Current synthetic `paris_urban_stack.npy` (full 1970–2022 synthetic-era version) → `data/archive/synthetic_paris_urban_stack.npy`
  - Current synthetic `static_priors.npy` → `data/archive/synthetic_static_priors.npy`
  - **`data/raw/city_expansion_timeseries.csv` → `data/archive/synthetic_city_expansion_timeseries.csv`** (this file is misplaced — it's derived from synthetic masks, not a raw source)
- **Reorganise raw socioeconomic CSVs into `data/raw/socioeconomic/`** (population, GDP, unemployment, home_sales). Update `preprocessing.ipynb` to read from new paths.
- **Write README files:**
  - `data/raw/satellite-images/README.md` — documents the SAR JPEG-composite limitation
  - `data/raw/socioeconomic/README.md` — documents sources and the home_sales freeze
  - `data/archive/README.md` — documents what's archived and the read-only policy
- Verify `restart-and-run-all` still works after path changes for `preprocessing.ipynb`.

### 1B — Investigate home_sales freeze

- Open raw `home_sales.csv` and identify when values actually flatlined.
- If freeze is in raw → document in `data/raw/socioeconomic/README.md`. Decide:
  - Drop home_sales features post-2007 (model uses NaN-aware handling)
  - Accept the freeze as a known limitation (document in `meta.json`)
  - Source a successor publication if one exists
- If freeze is introduced by `preprocessing.ipynb` (less likely) → fix the bug.
- This is a small task but should land before the re-extracted morphological features depend on it.

### 1C — GHSL urban masks, 1975–2020

- Download GHS-BUILT-S R2023A (100m, Mollweide, all 10 epochs from 1975 to 2020 in 5-year steps). Reproject from Mollweide to project CRS, resample to 128×128 grid centred on Paris. Threshold to binary at >20% built-up cell area for `paris_urban_stack.npy`; keep continuous m²-built values as `paris_urban_stack_continuous.npy` for Phase 5 calibration targets.

- **Pre-1975 decision.** GHSL starts in 1975, so 1970–1974 is unavailable from this source. Two options:
  - *Recommended:* truncate the dataset to 1975–2026 (52 years; 5 lost vs the synthetic-era 53). Aligns directly with both GHSL and CRISP lineage.
  - *Alternative:* historical IGN maps for 1970–1974 — significant scanning/digitisation effort, defer unless buyer requires.
  - Architect picks before Task 001 of this group.

- **2014–2020 overlap reconciliation.** GHS-BUILT-S 2015 and 2020 epochs overlap with the existing real SAR-derived masks. Treat **GHSL as canonical** for consistency across the full record; use SAR overlap as a sanity check. If there is significant disagreement (e.g., IoU < 0.7 between GHSL-2020 and SAR-2020), that's a finding worth investigating before training, not a problem to silence.

- **2021–2026 from SAR.** GHS-BUILT-S R2023A doesn't extend that far; the SAR-derived masks are kept as the canonical source for these years. Document the dual-source temporal segmentation explicitly in `meta.json`.

### 1D — Real static priors

- OSM road network → road density + distance-to-road raster
- Copernicus DEM 30m (or SRTM 30m) → elevation + slope
- OSM water polygons → Seine + canal mask
- GHS-BUILT-H R2023A (single epoch 2018, 100m) → building height as additional prior channel
- GHS-POP R2023A (2020 epoch, 100m) → population density as additional prior channel
- All resampled to the same 128×128 grid, replacing `static_priors.npy`. Architect to confirm channel count and order before brief is written.

### 1E — Re-extract morphological features

- Run `01_morphological.ipynb` on the real masks. Some features will behave differently on real (irregular, multi-component) boundaries vs synthetic ellipses — expected, document deltas.
- Output: `data/processed/timeseries.csv` (the new, real-mask-derived version, replacing the misplaced synthetic file from Task 1A).

### 1F — Update `meta.json`

Full data lineage: GHSL R2023A epoch coverage, GHS-WUP-R2025A epochs ingested, OSM extract date, DEM source + version, dual-source temporal segmentation (GHSL 1975–2020, SAR 2021–2026), threshold used, frame bounds, CRS, SHA-256 of every input array, socioeconomic data source list with home_sales freeze documented.

### 1G — GHS-WUP-R2025A ingestion (required)

Download from `human-settlement.emergency.copernicus.eu/ghs_wup2025.php`:
- **GHS-WUP-BUILT** R2025A — all 1975–2100 epochs (5-year intervals, 1km Mollweide). Bilinear upsample to our 128×128 frame (1km → ~100m is ~10× upsample; the comparison is *not* at native resolution and that's a known limitation, not a bug). Save as `data/processed/crisp_built.npy [N_epochs × 128 × 128]` float32, m²-built per (originally 1km) cell.
- **GHS-WUP-DEGURBA** R2025A — same epochs, categorical 8-class. Nearest-neighbor upsample. Save as `data/processed/crisp_degurba.npy [N_epochs × 128 × 128]` uint8.
- **GHS-WUP-POP** R2025A — optional but recommended. Same epochs, population distribution. Bilinear upsample. Save as `data/processed/crisp_pop.npy [N_epochs × 128 × 128]` float32.
- Document the 1km → 100m upsampling explicitly in `meta.json`.

### 1H — Re-baseline now includes CRISP

Re-run Phase 0 protocol on real data:
- 5-seed deep model
- LR Variant A (lag-of-mask + real static priors)
- Persistence
- **GHS-WUP-BUILT R2025A** as the canonical reference comparator at every shared epoch
- **CRISP-vs-GHSL 2020 sanity check** — how well does GHS-WUP-BUILT 2020 match GHS-BUILT-S 2020 at our resolution? Both come from GHSL so disagreement should be small; if it's not, that's a finding about CRISP's allocation method affecting historical data, worth documenting
- Document in `runs/phase-1-realdata/results.md`

**Decision rule:**

- If real-data deep model isn't clearly beating real-data LR → **stop and reconsider before Phase 3**. The polar+LSTM may be wrong for this scale. Phase 2.5 (architecture comparison) becomes the next gate, not Phase 3.
- If deep model is competitive with LR but not with CRISP at CRISP's native resolution → that's expected for a one-city model and not a stop condition; proceed.
- If deep model loses by a wide margin to *both* LR *and* CRISP → reconsider scope (this is a much weaker position than the previous bullet).

**Effort:** ~1.5–2 weeks (was 1 week; CRISP ingestion adds ~3 days, restructure + provenance work adds ~1–2 days). Most of it is data plumbing — CRS, alignment, resampling, dual-source reconciliation, multi-product CRISP ingestion. Data-validator review is load-bearing for this phase.

**Dependencies:** Phase 0 (need a baseline to compare against — done).

**Parallelisable with:** Phase 2 structural fixes that touch model code only (not data inputs) can land in parallel — architect confirms before splitting.

**Phase 1 outcome (2026-05-11):** Decision rule fired — WIDE-MARGIN. Deep model Cat-A IoU 0.752 ± 0.000 (actual std = 0.000413, 5 seeds) vs LR-A 1.000 ± 0.000 on native GHSL val epochs (2015, 2020, 2025). LR wins by 0.248. Root cause: (a) LR-A has per-pixel lag-of-mask inputs (lag-1/2/3 urban); deep model does not. (b) Binary interpolation at the 0.5 re-threshold boundary makes lag-1 = native-epoch mask exactly, so LR/persistence trivially achieve IoU=1.000 on Category A — not forecasting skill, see results.md caveat block. Deep model converges to high-recall / lower-precision prediction (recall ≈ 1.0, IoU ≈ 0.75 across all 5 seeds). Not constant-output collapse (pixel std = 0.020). CRISP at 1km native: Cat-A IoU 0.945. See `runs/phase-1-realdata/results.md` for full breakdown. **Next gate: Phase 2 (lag-of-mask inputs + structural fixes). Phase 2.5 is gated on Phase 2 outcome — run only if the deep model still loses by a wide margin after lag-of-mask is added.**

---

## Phase 2 — Structural fixes  `[ ]`

**Goal:** Land six fixes — five small unambiguous structural changes plus one Phase 0 carry-forward (lag-of-mask inputs).

**Tasks:**

- **Lag-of-mask inputs (carry-forward from Phase 0).** Add `urban_{t-1, t-2, t-3}` as additional channels to the CNN refinement stage. This was the key affordance LR had that the deep model didn't. Without this fix, the deep model is fighting LR with one hand tied. Highest priority of the Phase 2 changes.
- **Unidirectional LSTM.** Replace BiLSTM with unidirectional so train and inference see the same model. Removes a known train/test mismatch.
- **Drop spatial augmentation.** H-flip / V-flip / rot on labels while keeping directional features creates contradictory training signal. Removing it is likely net-positive on this data; verify with multi-seed comparison.
- **Reduce label smoothing.** σ=0.5 is fighting the boundary-weighted loss. Reduce to ~0.2.
- **Add monotonicity loss.** `relu(p_{t-1} - p_t)` summed across pixels, weight ~0.1. Encodes "urban pixels rarely de-urbanize."
- **Add area constraint loss.** MSE between predicted total urban area and observed, weight ~0.5. Rules out a large class of pathological solutions including the constant-output collapse.
- **Checkpoint selection by val_IoU, not val_loss** (Phase 0 carry-forward note). Small change, may shift downstream comparisons.

**Decision rule (quantitative):**

- **Per-fix rule:** Each fix is multi-seed compared against the post-Phase-1 deep model baseline (Cat-A IoU 0.752). Keep changes that improve or are neutral. Drop ones that hurt.
- **Phase 2 completion gate:** After all fixes land, run a full 5-seed re-baseline on the same Cat-A native epochs (2015, 2020, 2025). Target: deep model closes ≥ 0.20 absolute IoU of the LR gap, i.e., Cat-A IoU ≥ 0.952.
  - **If deep model Cat-A IoU ≥ 0.952:** gap is mostly lag-of-mask asymmetry; skip Phase 2.5 and proceed to Phase 3.
  - **If deep model Cat-A IoU still < 0.952:** the remaining gap is architectural (not just an input-feature asymmetry); Phase 2.5 (architecture comparison) becomes the next gate before Phase 3.
- **Lag-of-mask is the load-bearing fix.** If adding lag-of-mask does not move Cat-A IoU by at least 0.10, stop and run Phase 2.5 immediately — that result alone indicates the architecture cannot exploit the lag signal even when given it.

**Effort:** 3–4 days.

**Dependencies:** Phase 1 complete (real GHSL data required — decision rule gated on Cat-A real-data IoU). Lag-of-mask must land before the Phase 2 re-baseline; other fixes should land first too so the re-baseline is a clean full-Phase-2 number, not an incremental one.

**Parallelisable with:** Phase 1 (model-code fixes) — architect confirms.

---

## Phase 2.5 — Architecture sanity check  `[ ]`

**Promoted from old Phase 7.** Run *after* Phase 1+2 land, *before* Phase 3 multi-city pretraining. The pretraining phase is heavy; we don't want to invest a week in pretraining the wrong architecture.

**Goal:** Test whether the polar-decoder + LSTM architecture is doing real work, or whether simpler/more standard architectures match it on this data.

**Tasks:**

- **U-Net + temporal feature conditioning** (FiLM or simple concat). Standard architecture for spatial generation. Acts as a control on whether the polar prior is helping.
- **Cellular automaton with learnable transition rules** (think learnable SLEUTH, lightweight). Few parameters, physically grounded, naturally time-invariant. Likely competitive on this data scale, especially if Phase 1 reveals the dataset is genuinely small.
- Compare both to the post-Phase-2 deep model on Paris val IoU + calibration. Multi-seed for any claim.

**Decision rule:**

- If U-Net or CA matches or beats the polar model → adopt the better architecture as the new baseline, proceed to Phase 3 with it. The polar decoder's fixed-centre assumption may be the source of pretraining transfer problems anyway.
- If polar model wins clearly → continue with it, but document the comparison as a defensibility artefact for any buyer review.
- Intermediate: if polar wins on Paris but a simpler model is within ~1 IoU std → prefer the simpler one for Phase 3 (less risk of overfitting to Paris geometry, easier multi-city transfer).

**Effort:** ~1 week.

**Dependencies:** Phase 1 complete. Phase 2 complete AND post-Phase-2 deep model Cat-A IoU still < 0.952 (wide margin remains after lag-of-mask + structural fixes). If Phase 2 closes the gap to ≥ 0.952, Phase 2.5 is skipped — proceed directly to Phase 3.

**Parallelisable with:** nothing critical.

---

## Phase 3 — Multi-city pretraining  `[ ]`

**Goal:** Address data scarcity. ~50 samples → ~2,500 samples by pretraining on European cities and fine-tuning on Paris.

**Tasks:**

- Pick 30–50 European cities with GHSL coverage (Madrid, Berlin, Milan, Vienna, Warsaw, Lyon, Hamburg, Barcelona, …). Document the list and selection criteria.
- Build a multi-city dataset loader: `(city, year) → (features, mask, static_priors)`. Each city gets a 128×128 grid centred on its historical core. Standardise features per-city.
- **GHS-WUP-DEGURBA as cross-city standardisation signal.** DEGURBA classifications are globally consistent at 1km, so they can serve as a categorical input feature comparable across cities. Useful for multi-city pretraining stability.
- If polar architecture survived Phase 2.5: add a small per-city embedding to let the model condition on city identity.
- Pretrain on the full multi-city corpus.
- Fine-tune on Paris alone.
- Compare to Phase 2 Paris-only model on the same val split.
- Hold out 5 cities from pretraining; evaluate transfer on those. Surface the number even if it's bad.

**Decision rule:**

- If pretraining helps Paris val IoU → adopt as new baseline.
- If pretraining hurts → architectural inductive biases are too Paris-specific. Document, then either fix the architecture or skip pretraining for now.
- City-level holdout transfer numbers are reported regardless of outcome.

**Effort:** 1–2 weeks. Iteration likely.

**Dependencies:** Phase 1 (real data — pretraining on synthetic data is doubly circular), Phase 2.5 (architecture choice settled).

**Parallelisable with:** nothing critical. Heaviest phase.

---

## Phase 4 — Forecast restructuring  `[ ]`

**Goal:** Remove the OOD `year_norm > 1` extrapolation. Decouple "what trends look like" from "what cities look like under those trends." Compare honestly against the canonical CRISP forecast.

**Tasks:**

- **Forecast features classically.** Run VAR (small lag order) or independent Prophet / exponential-trend models on the feature time series. Output: feature trajectories with honest uncertainty intervals.
- **Drop year as model input.** Spatial model takes only the feature window — never sees year_norm > 1 because year stops being an input.
- **Generate scenarios.** Low / median / high feature trajectories → three spatial forecasts.
- **CRISP comparison (concrete and quantitative).** Compare our 2030/2050/2075/2100 forecasts to GHS-WUP-BUILT R2025A at the same horizons. Three comparison views:
  - **Aggregate at 1km** — sum or majority-vote our 100m predictions to 1km cells, compare directly with CRISP at native resolution. Apples-to-apples.
  - **Compare at 100m** — CRISP upsampled to our resolution, surface places where higher-resolution data finds detail CRISP can't represent. Apples-to-(rescaled-)oranges, but useful for storytelling.
  - **Hindcast against CRISP** — train our model on ≤2018, forecast 2019–2026, compare both to actual SAR/GHSL *and* to GHS-WUP's own 2025 prediction. CRISP itself becomes a baseline-with-known-skill we're trying to beat.
- The interesting question is *where* we differ from CRISP and *why* — not just whether numbers match.
- **Validate on hindcast.** Train on ≤2018 (real data only), forecast 2019–2026, compare to actual SAR/GHSL. This is the only honest test of forecast quality.

**Decision rule:** If hindcast forecast IoU at +4 years is below logistic regression projecting last-known-state forward, the forecast is not adding information — say so plainly. If our hindcast IoU is below CRISP's hindcast IoU at the same horizon, that's a strong signal we're not earning our complexity. Multi-decade forecasts may simply not be tractable from this data even with real labels.

**Effort:** 4–6 days (was 3–5; CRISP comparison adds work).

**Dependencies:** Phase 3 (need the strongest spatial model available), Phase 1 (CRISP must be ingested).

**Parallelisable with:** Phase 5 — uncertainty work can develop against Phase 3 models while this is in progress.

---

## Phase 5 — Uncertainty  `[ ]`

**Goal:** Replace point estimates with calibrated uncertainty. Stack methods in order of increasing cost.

**Tasks:**

- **MC Dropout.** 50 forward passes per year at inference, mean and pixel-wise variance. Essentially free given dropout already in architecture.
- **Deep ensemble.** Train 5–10 models with different seeds (and ideally different multi-city pretraining splits). Use ensemble disagreement as epistemic uncertainty.
- **Calibration check from Phase 0 carry-forward.** Phase 0 reliability diagram showed ECE = 0.196 for the deep model. After Phase 2 fixes, re-check ECE. If still high, this phase needs to address it (temperature scaling or isotonic post-hoc calibration before MC Dropout, otherwise the uncertainty fan is built on miscalibrated foundations).
- **Conformal prediction (optional).** Hold out a year window, calibrate per-pixel intervals for valid coverage. Add only if anyone is going to make decisions from these maps.

**Decision rule:** Honest uncertainty fan must widen monotonically over the forecast horizon. If it doesn't, the uncertainty is uncalibrated and tells the user nothing. ECE post-calibration should be < 0.05 for any claim of "calibrated."

**Effort:** 3–5 days for MC Dropout + ensemble + calibration check. +2 days for conformal.

**Dependencies:** Phase 3 (ensemble needs the trained model). Can develop in parallel with Phase 4.

**Parallelisable with:** Phase 4.

---

## Phase 6 — Frontend redesign  `[ ]`

**Goal:** The Leaflet animation should show the uncertainty fan, not a single confident trajectory. Position the product against GHS-WUP-R2025A.

**Tasks:**

- Mean probability as base layer.
- Ensemble standard deviation as opacity or secondary colour channel.
- Scenario divergence (low / median / high feature trajectories) as toggleable layers or smooth animation between them.
- Past years sharp; future years progressively blur as uncertainty grows.
- Year scrubber, play/pause, scenario toggle.
- **CRISP overlay toggle (confirmed feature).** Side-by-side or A/B toggle: "ours at 100m vs GHS-WUP-R2025A at 1km." This is the project's strongest visual narrative — same forecast question, different resolution, different conclusions where they differ. Show the 1km native CRISP rendered as larger pixels alongside our 100m fine-grained prediction; do *not* upsample CRISP for this view (the resolution difference is the story).
- **DEGURBA classification overlay (optional).** GHS-WUP-DEGURBA's 8-class categorical projection as a categorical reference layer — "where CRISP says 'urban centre' vs 'sub-/periurban'" at each forecast year. Useful for the "official categorisation vs our continuous prediction" story.

**Decision rule:** Visualisation is honest if a viewer comes away thinking "we don't know the future precisely, but here's the range of plausible outcomes, and here's how it compares to the official UN-endorsed projection." Not "here's what Paris will look like in 2076."

**Effort:** 3–4 days (was 2–3; CRISP overlay + scenario controls add work).

**Dependencies:** Phases 4 and 5 (need both forecasts and uncertainty).

**Parallelisable with:** nothing critical.

---

## Future-work backlog (post Phase 6, not scheduled)

These are real improvements but not in scope for the 6–8 week roadmap:

- **Replace SAR JPEG composites with raw Copernicus DataSpace SAR products.** Threshold backscatter directly rather than R-channel of false-colour composite. Affects only 2021–2026 (the SAR-canonical years). Adds a real but bounded improvement to the most recent observations.
- **Pre-1975 historical extension via IGN maps.** Manual scanning + digitisation of 1970–1974 IGN topographic maps. Significant effort; only worth doing if a buyer requires the extra 5 years of history.
- **Replace home_sales feature with successor publication** if such a thing exists. Drops the 2007+ freeze limitation.

---

## Cut order if time-constrained

If timeline tightens, cut in this order:

1. Phase 5 conformal prediction — keep MC Dropout + ensemble
2. Phase 4 down to a single median-trajectory forecast (no scenario fan)
3. Phase 6 down to a single forecast with a fading-confidence overlay
4. Phase 6 DEGURBA overlay (the BUILT overlay stays — it's the central narrative)
5. Phase 2.5 architecture comparison — but only if Phase 1+2 deep model is clearly winning vs LR. If it's not, this phase is *more* important under time pressure, not less.
6. (last resort, deeply unwise) GHS-WUP-DEGURBA and GHS-WUP-POP ingestion — keep GHS-WUP-BUILT regardless

**Do not cut:** Phases 0, 1 (including GHS-WUP-BUILT ingestion), 2, 3. These are load-bearing. A pipeline that skips Phase 1 produces a misleading-looking demo with no scientific content. A Phase 1 that skips CRISP loses the strongest defensibility artefact.

---

## Total timeline

Phases 0–6 with Phase 2.5 promoted, CRISP ingestion required, and directory restructure / provenance work included: **~7–9 weeks** (was 6.5–8.5). The directory restructure + home_sales investigation adds ~1–2 days to Phase 1.

The single most important date remains **end of Phase 1**. Until real GHSL data is in, CRISP is ingested as comparator, and the directory + provenance work is done, every other improvement is polishing a partially-circular pipeline.
