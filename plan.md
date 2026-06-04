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
- **Persistence-copy override pattern (standing operating procedure, applies to all phases).** A high aggregate metric (Cat-A IoU, hindcast accuracy, calibration score) is a necessary but not sufficient condition for progress when the GHSL interpolation identity is in play. The canonical quick-check is the **2026/Cat-A ratio** (= 2026_iou ÷ cat_a_iou): a ratio near 0.316 (LR's 2026 ÷ LR's Cat-A = 0.316/1.000) signals persistence-copy; a ratio meaningfully above 0.5 is the first evidence of genuine spatial learning. When the ratio is ≈ 0.316, override the aggregate-metric routing and treat it as equivalent to a wide-margin loss. Phase-specific forms:

  - **Phase 2.5 and any re-baseline:** Cat-A IoU ≥ 0.952 while 2026 IoU ≤ LR + 0.05 → override (first encountered at Task 011: Cat-A = 1.000, 2026 = 0.316).
  - **Phase 3 Paris fine-tuned re-baseline:** Cat-A IoU high post-pretraining while 2026 IoU unchanged vs persistence → pretraining did not teach the model to generalise; document and do not cite as a Phase 3 success. **Phase 3 (Tasks 023–025) routes on delta-IoU vs the per-city persistence floor (= 0.0 by construction), NOT on aggregate IoU — aggregate IoU is ≈ 1.0 for any mature city and is meaningless here.**
  - **Phase 4 hindcast:** aggregate hindcast accuracy high (e.g., multi-year mean IoU ≥ 0.9) while per-year trajectory stagnates or degrades toward the forecast horizon → the model is persistence-copying across the hindcast window, not forecasting; override any "hindcast passed" claim.
  - **Phase 5 calibration:** high Cat-A confidence (narrow CI on native GHSL years) while 2026 CI ≈ persistence CI → uncertainty fan reflects the interpolation scheme, not genuine epistemic uncertainty; the calibration artefact must be flagged before publishing any uncertainty estimates.

  Any future re-baseline hitting this pattern follows the override without requiring a new architect decision. Document each override explicitly in the relevant results.md.

- **2026/Cat-A ratio as defensibility artefact.** The ratio heuristic (near 0.316 = red flag, > 0.5 = first signal of learning) should be included in any buyer-facing project report or PROJECT_REPORT.md update. It demonstrates the project understands its own failure modes — a meaningful differentiator from projects that report aggregate metrics without diagnosing artefacts.
- **Brier score is not an honest calibration metric under persistence-copy.** When a model learns to copy lag-1 masks, predicted probabilities approach 0 or 1 everywhere, which mechanically lowers Brier even without genuine calibration improvement. Do not cite Brier improvement as evidence of calibration progress if recall ≈ 1.0 or if the 2026 CASE 1 override pattern applies. The honest calibration baseline is the ECE and Brier of the post-Phase-2.5 winning architecture on 2026 specifically (where persistence-copy cannot inflate the scores). Phase 5 must not use Task 011 Brier (0.065) as its calibration starting point.
- **Data-construction-verification gate (standing operating procedure, applies to all phase transitions).** When a val metric changes status from "soft data point / excluded" to "primary metric," run a quick LR oracle check before building any architecture experiments around it: train LR on the available features, verify the ceiling is above the inter-sensor floor, and confirm the target is learnable. If the LR oracle matches persistence to within noise (as happened at Phase 2.5 with Cat-B/2026), the target is not learnable from the training data and the metric must not become the primary signal. This check takes <1 minute for per-pixel LR and gates weeks of experiment time. Future Task Briefs that promote a metric from soft to primary must include this check as an acceptance criterion, and reviewers must confirm it ran.
- **Evaluation-protocol gate (generalisation of the above).** Any task design that introduces a metric, holdout, or evaluation protocol not validated by the LR oracle check is rejected at brief review stage — not during developer review, at the brief stage. The same 30-second check applies: train LR on the features available to the model under the proposed protocol, confirm the ceiling is learnable. This gate applies regardless of whether the protocol is "new" or "modified from a previous task." Reviewers must flag any brief that lacks this validation as incomplete before work begins. **Applied in Phase 3: Task 024 runs the LR oracle on the held-out-city delta-IoU protocol (evaluated on the 5 high-signal holdouts, which drive the kill-switch) before the CA sweep; Task 025 runs it on the Paris growth target.**
- **Pre-registration of analytical predictions (standing operating procedure, applies to all confirmatory experiments).** When a result can be derived analytically from already-available data before running a confirmatory experiment, write the prediction down in the Task Brief *before* implementation begins — not after. Two benefits: (1) the project cannot inadvertently adjust the prediction post-hoc to match the result; (2) a deviation from the prediction is itself a finding worth investigating, not noise to explain away. Application: any Task Brief whose motivation is "we expect the outcome to be X based on current artefacts" must state X explicitly in a "pre-registered prediction" section, with the analytical derivation. If the empirical result matches, the confirmation is on the record. If it contradicts, that contradiction routes to a new diagnostic before proceeding. This pattern was established in Task 019 (delta_IoU ≈ 0, derived analytically from Task 018 precision/area_ratio data before re-running). The cost of pre-registration is one paragraph in the brief; the benefit is methodological credibility for the scope conversation that follows. **Phase 3 note:** Task 024's prediction is a genuine open empirical question, not analytically determined — the pre-registered range [0.05, 0.25] is an honest prior, and a contradiction routes per the decision rule rather than to a new diagnostic.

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

## Phase 2 — Structural fixes  `[~]` — Task 011 done; Tasks 012–013 deferred pending Phase 2.5 outcome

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

**Task 011 outcome (2026-05-12):** Lag-of-mask added. Cat-A IoU jumped to 1.000 (CASE 1 trigger) but 2026 IoU = 0.316 — identical to LR/Persistence. CASE 1 override applied (see Decision principles). Model learned persistence-copy via lag-1, not spatial patterns. Tasks 012–013 deferred: applying more fixes to an architecture that has already degenerated to persistence-copy has uncertain value until Phase 2.5 identifies whether the problem is architectural or data-limited. Universal Task 012 fixes (no spatial aug, checkpoint by val_IoU, monotonicity + area losses, SMOOTH_SIGMA=0.2) will be applied to all Phase 2.5 architectures as shared baseline.

**Dependencies:** Phase 1 complete.

**Parallelisable with:** Phase 1 (model-code fixes) — architect confirms.

---

## Phase 2.5 — Architecture sanity check  `[x]` — Tasks 014/015 complete; Case D fired (2026-05-17)

**Promoted from old Phase 7; now running before Phase 2 Tasks 012–013** because Task 011 triggered the CASE 1 override. All three architectures tested with identical setup (lag-of-mask + universal Task 012 fixes) so the comparison is purely architectural, not confounded by training procedure.

**Goal:** Determine whether the polar+LSTM architecture is degenerate on this data (persistence-copy is its best strategy) or whether the persistence-copy is a universal failure mode that better architectures also fall into. If U-Net or CA meaningfully beats polar+LSTM on the 2026 SAR year, the architecture is the problem. If all three stall at 0.31, the data is the problem and Phase 3 scale-up is the right response.

**Primary comparator: 2026 SAR-canonical IoU.** All three architectures can trivially match LR/Persistence on Cat-A interpolated years via lag-1 copy. 2026 is the only val year where the label genuinely differs from lag-1 and where real spatial learning would manifest. Cat-A IoU is reported as secondary context only.

**Tasks:**

- **Task 014 — U-Net + temporal FiLM conditioning.** `[x]` Done. 2026 IoU = 0.3159 (identical to polar to 4 decimal places). Overfitting signature detected: val_IoU peaked briefly above persistence plateau at epoch ~200-257, then checkpoint-by-val_IoU returned to persistence floor. Consistent with persistence-copy basin, not architecture failure.
- **Task 015 — Cellular automaton with learnable transition rules.** `[x]` Done. 2026 IoU = 0.3159 (identical to polar and U-Net to 4 decimal places).
- **Task 016 — Phase 2.5 comparison report.** `[—]` Superseded. Three architectures produced identical 2026 IoU to 5 significant figures (0.31594). Case D fired. Comparison report is the Case D analysis below; no separate report needed.

**Phase 2.5 outcome (2026-05-17) — Case D: Persistence-copy degeneracy confirmed**

All three architectures (polar+LSTM, U-Net+FiLM, CA) converged to 2026 IoU = 0.31594 ± 0.000000 across all seeds. This is structurally informative rather than merely disappointing: three architectures with wildly different inductive biases finding the exact same answer to 5 significant figures is not "architectures are all wrong" — it is "the data formulation has a unique trivial solution and all three found it."

Key structural facts:
- **U-Net overfitting signature is compatible, not separately concerning.** U-Net briefly exceeded the persistence plateau (val_IoU peaked ~0.94 at epoch 200-257), then degraded. Checkpoint-by-val_IoU returned to 0.3159. This is the persistence basin reasserting after brief escape, not a U-Net-specific bug.
- **Phase 3 is paused.** Multi-city pretraining under any absolute-mask architecture would scale persistence-copying to 30 cities. Do not proceed to Phase 3 until delta-target formulation (Task 017) is validated.
- **Absolute-mask prediction is a discredited formulation for this dataset.** Predicting `mask_t` directly with `mask_{t-1}` available as input has a trivial solution: copy lag-1. All future architectures and phases use delta-target prediction (predict `mask_t − mask_{t-1}`) unless explicitly justified otherwise by architect. **This decision propagates into Phase 3: Tasks 024/025 use delta/growth-mask prediction, never absolute-mask.**

**Diagnostic pending (2026-05-17):** Before Task 017, run `scripts/diagnostic_lr_no_lag1.py`. This script runs LR on 2026 with and without lag-1 features. Interpretation:
- If LR-no-lag1 scores ~0.05–0.15 on 2026 → **0.316 = persistence floor** (IoU of urban_2025 vs SAR urban_2026). The deep architectures are copying urban_2025 verbatim; delta formulation is the correct fix.
- If LR-no-lag1 still scores ~0.316 → **0.316 is achievable from static priors alone** — different diagnosis; architect reviews before Task 017.

**Shared setup for all three architectures (as implemented):**
- Lag-of-mask inputs [3, H, W] (from Task 011)
- No spatial augmentation
- Checkpoint by val_IoU
- Monotonicity loss (MONO_WEIGHT=0.1)
- Area constraint loss (AREA_WEIGHT=0.5)
- SMOOTH_SIGMA=0.2
- 3 seeds, same train/val split as Phase 1
- Required diagnostics: area_loss per epoch, val_recall, val_precision, pred_area vs label_area

**Decision rule (applied):**

- ~~**2026 IoU ≥ LR + 0.15 (≥ 0.466) for U-Net or CA:**~~ Not reached.
- **All three stall at 2026 IoU ≤ LR + 0.05 (≤ 0.366): FIRED.** Data formulation is the bottleneck, not architecture. The persistence-copy attractor is universal on Paris with absolute-mask prediction. Phase 3 gated pending Task 017 (delta-target) outcome.
- ~~**Intermediate:**~~ Not applicable.
- Polar+LSTM wins on Cat-A but not 2026: no evidence. The Cat-A advantage is the interpolation artefact, not learning. Do not treat as a win.

**Effort:** ~1 week.

**Dependencies:** Task 011 complete (lag-of-mask established). Phase 2.5 runs before Tasks 012–013.

**Parallelisable with:** nothing critical.

---

## Phase 2.5b — Sensor-modality gap resolution  `[x]` — COMPLETE 2026-05-25; Path B selected

**Diagnostic result:** LR-no-lag1 = 0.315958, LR-with-lag1 = 0.315939, persistence = 0.315945. Spread = 0.000019 (floating-point noise). All three are the same number. Task 017 (delta-target) cancelled — it would also produce 0.316.

**Root cause confirmed.** `meta.json` reveals the actual dataset construction:
- `ghsl_canonical_years`: 1975–2025 (51 years, all GHSL or GHSL-linearly-interpolated/extrapolated)
- `sar_canonical_years`: [2026] only

paris_urban_stack.npy is 51 GHSL-derived frames + 1 SAR-derived frame. 0.316 = IoU(GHSL_methodology, SAR_R-channel_threshold) for Paris urban extent — a fixed inter-sensor agreement coefficient, not a learnable quantity. Any GHSL-trained prediction, regardless of architecture or features, will score ≈ 0.316 against the SAR_2026 label by construction.

**Retrospective: what was flagged vs what was missed.**

- **WAS explicitly flagged in Phase 1:** Task 003 brief stated "GHSL canonical for 1975–2025 + SAR for 2026 (52 years total)" — the dual-source decision was documented. Task 007 brief confirmed it. Phase 1 results.md (Task 010 rebaseline) explicitly designated Cat-B/2026 as "a soft data point... not load-bearing for the escalation decision," flagged the SAR-2026 geo-alignment uncertainty (IoU 0.24–0.32 across all overlap years, GHSL urban fraction ~75% vs SAR ~31%), and excluded Cat-B from the Phase 1 decision rule.
- **WHAT WAS MISSED:** At the Phase 1→Phase 2 checkpoint, Task 011 (lag-of-mask) promoted Cat-B/2026 from "soft data point, not load-bearing" (Phase 1) to "primary diagnostic metric for the CASE 1 override" (Phase 2) without verifying that 0.316 was a learnable ceiling. No LR oracle check was required as a Phase 2 entry gate. The same assumption carried into Phase 2.5 (Tasks 014/015) and the Case D decision rule. The LR-without-lag1 diagnostic that resolved this took 30 seconds to run — it should have been the first thing done when Cat-B became the primary signal.
- **Process fix:** Standing operating procedure "data-construction-verification gate" added to Decision principles above. Any future metric promotion from soft to primary requires an LR oracle check as an acceptance criterion before experiments begin.

**Path B selected — GHSL-space evaluation with three holdouts.** Reasoning: Path A restores original design intent but Task 007 overlap_report.md showed GHSL/SAR IoU 0.24–0.32 across all overlap years — a properly rebuilt dual-source stack would still expose the sensor modality gap, just with 6 frames instead of 1. Path C's calibration quality is bounded by the overlap IoU (≤ 0.32), which is too low to trust. Path B reframes the project honestly as "GHSL-space high-resolution forecasting, 100m, Paris-specific, calibrated against GHS-WUP-R2025A at 1km" — defensible, aligned with CRISP's own data lineage, shippable in ~1 week.

**Path B additions:**
1. **SAR retained as secondary visualisation layer.** Not dropped. The Sentinel-1 composites are held in `data/raw/satellite-images/`. Phase 6 frontend exposes three toggleable layers: (a) GHSL-methodology forecast (our model, 100m), (b) SAR-methodology observation (Sentinel-1, where available), (c) GHS-WUP-R2025A projection (1km). Modality gap becomes a feature — three honest views of the same question — not a flaw to hide.
2. **Three holdouts, not one.** Hold out 2015, 2020, and 2025 in turn. Train three models; report cross-validated IoU. Small-dataset robustness check.

**Task 018 complete (2026-05-27): "No win" — all architectures trigger trivial-solution flag.** Cross-fold mean IoU ≈ persistence (0.997) for all three architectures and LR. Primary finding: at 100m/5-year granularity, Paris urban change is ~0.4% of cells — aggregate IoU is structurally unable to detect growth prediction. Trivial-solution flag fires on all folds for all architectures (|model_IoU − persistence_IoU| ≤ 0.01). See `runs/phase-2-5b/results.md`.

**Evaluation-artefact hypothesis.** The "no win" result may be driven by the metric rather than genuine model failure. Models could be learning real growth patterns while aggregate IoU averages them out. Task 019 (delta-IoU diagnostic) runs before the scope conversation.

**Task 019 complete: delta-IoU diagnostic.** Pre-registered prediction confirmed — delta_IoU ≈ 0 at 100m across all architectures and LR. Section 2 finding: Paris adds 23–198 changed cells per 5-year window in a 65,536-cell grid (0.035–0.30%). Routed to Task 020 (multi-resolution).

**Task 020 — Multi-resolution diagnostic (Step 1). `[x]` Complete 2026-06-01.** Re-ran all 27 deep + 3 LR Task 018 jobs, computing IoU and delta-IoU at 100m, 500m (5×5 pooling → 51×51), and 1km (10×10 pooling → 25×25). No architectural changes.

**Outcome:** 1km cross-fold mean delta_IoU = 0.0000 for all three architectures (Polar+LSTM, U-Net+FiLM, CA). Pre-registered prediction confirmed. Routing rule fired Step 2b: single-city Paris spatial forecasting is conclusively dead at all resolutions (100m, 500m, 1km). Fold C (2025 holdout) contamination noted; Folds A/B load-bearing.

**Task 020b — task020_train.py pre-run fixes. `[x]` Complete (gated Task 020 run).** Four bugs fixed. See brief: `misc/coding-team/phase-2-5b/020b-task020-script-fixes.md`.

**Task 021 — Fast-city growth signal check. `[x]` Complete 2026-06-02. PASSED.** Warsaw, Bucharest, Istanbul, Kyiv extracted (256×256 @ 100m, GHSL R2023A, threshold 0.20). Pre-registered prediction (≥2 cities at delta_N_frac ≥ 0.030 in a post-1985 window) **confirmed: 3 of 4 cities cleared 10× Paris** — Kyiv 12.1× (0.03505), Bucharest 11.5× (0.03339), Warsaw 11.4× (0.03304). Istanbul 3.7× (0.01089) — densification-dominated, does not weaken the pass. **Phase 3 (multi-city spatial forecasting) empirically justified.** See `runs/phase-2-5b-fastcity/results.md`.

**Task 022 — Continuous-target check. `[x]` Complete. Direction 3 CLOSED.** Paris continuous m²-built delta in already-urban cells (2015→2020) = 0.48% (densification 0.32%), far below the 5% pre-registered threshold. Pre-registration predicted >5% and was wrong in the falsifying direction — binary target genuinely captures Paris growth, regression adds nothing. **Direction 3 (regression/continuous-surface target) formally closed.** Direction 2 (aggregate-area) retained only as the Phase 3b fallback if Phase 3 disappoints.

**Tasks 021/022 were the last diagnostics. Scope resolved (2026-06-03):** Proceed to Phase 3 (multi-city spatial pretraining). Direction 2 retained as fallback. Direction 3 closed.

---

## Phase 3 — Multi-city pretraining  `[~]` — UNLOCKED 2026-06-03 (Task 021 passed); Tasks 023–025 designed

**Gate (satisfied):** Task 021 confirmed ≥2 fast-growing European cities with delta_N_frac ≥ 0.030 (10× Paris) in post-1985 windows (Warsaw, Bucharest, Kyiv). Phase 3 is justified as signal-necessity: Paris has ~190 growth cells per 5-year window; the high-signal corpus cities have ~1,100–2,300. Phase 3 uses **delta-target/growth-mask training** (mandated by Phase 2.5 Case D — never absolute-mask) and dual 100m + 1km delta-IoU evaluation against a per-city persistence floor (= 0.0 by construction).

**Goal:** Address data scarcity by pretraining on a multi-city European corpus and fine-tuning on Paris. Test whether spatial growth forecasting is learnable when given adequate signal, and whether that learning transfers to mature, signal-sparse Paris.

**Structured for an early kill-switch.** Phase 3 is 1–2 weeks of compute. It is deliberately split so the FIRST training deliverable (Task 024) is a cheap learnability check that can abort the whole phase before any Paris fine-tuning work. Data pipeline (Task 023) is a separate, prior task. Paris fine-tuning (Task 025) is gated on Task 024 passing.

### Task breakdown

- **Task 023 — Multi-city GHSL corpus build (data only). `[ ]`** ~2–3 days. Build a 40-city European corpus (binary + continuous GHSL masks, 256×256 @ 100m, EPSG:3035), reusing the Task 021 extraction code and Task 003 frame conventions. Post-communist / rapidly-developing cities dominate (signal-rich); mature Western cities ≤ ~10 (low-signal, distributional coverage). Reserve 6 held-out transfer cities — 5 high-signal post-communist (Sofia, Bratislava, Kraków, Vilnius, Wrocław — validated in-task) + 1 low-signal Western (Lyon, the Paris peer) — and Paris (`finetune_target`), all excluded from the pretraining split. Kharkiv removed (wartime confound) and replaced by Wrocław; Kyiv retained in pretraining with a documented pre-2022-epochs caveat. No per-city static priors (lag-of-mask + optional DEGURBA only — cross-city consistent). Produces `data/processed/multicity/` + `corpus_manifest.json` + `runs/phase-3-multicity/corpus_report.md`. No model training. See `misc/coding-team/phase-3-multicity/023-multi-city-corpus-build.md`.
  - **Pre-registered prediction:** ≥90% coverage; ≥15 pretrain cities clear 5× Paris; ≥4/5 high-signal held-out cities clear 5× Paris (Lyon exempt — low-signal by design).
  - **No decision gate** — data-validator sign-off is the bar. Flag to architect if the signal floor (≥15 cities) is not met.

- **Task 024 — Pretraining + learnability gate (early checkpoint, KILL-SWITCH). `[ ]`** ~3–4 days. Pretrain a CA-delta model (Task 015 architecture; delta/growth-mask target; lag-of-mask inputs; small per-city embedding; universal Phase 2.5 fixes; checkpoint by val-delta-IoU; 3 seeds; determinism) on the ~35-city pretrain split. Evaluate **held-out transfer delta-IoU** on the 6 unseen cities vs the per-city persistence floor (= 0.0), at 100m + 1km. **The kill-switch is read off the 5 high-signal holdouts ONLY**; Lyon (low-signal) is reported as a separate diagnostic — it tests transfer to a Paris-like low-signal target, surfacing the "model only works on high-signal cities" failure mode early, and does NOT enter the go/no-go. LR-oracle protocol gate runs **before** the CA sweep (plan.md SOP). Standing trivial-solution diagnostics (delta_recall/precision, pred vs actual growth area, area_loss) mandatory. See `misc/coding-team/phase-3-multicity/024-pretrain-and-learnability-gate.md`.
  - **Pre-registered prediction:** high-signal held-out cross-city mean delta-IoU ∈ [0.05, 0.25] at 1km (genuine open question; honest prior, not analytically determined); Lyon (low-signal, separate) ∈ [0.0, 0.05].
  - **Decision gate (the kill-switch), headline = HIGH-SIGNAL held-out cross-city mean delta-IoU (5 cities) at 1km, CA-delta, after trivial-solution exclusions — Lyon excluded from the mean and the gate:**
    - **PASS — clear (≥ 0.10, no trivial flag):** thesis confirmed → write Task 025.
    - **PASS — weak ([0.05, 0.10), no trivial flag):** proceed to Task 025 with explicit marginal-transfer caveat.
    - **FAIL — dead (high-signal mean < 0.05, OR trivial flag on the high-signal headline, OR LR-oracle high-signal routes to Direction 2):** spatial growth forecasting is dead even with 10×-Paris signal → do NOT write Task 025; fall back to Direction 2 (Phase 3b) with finality. This is a legitimate, complete negative result. (A low Lyon number while the high-signal-5 pass is NOT a FAIL — it is an expected, informative low-signal-transfer caveat carried into Task 025.)

- **Task 025 — Paris fine-tuning + transfer gate. `[ ]` GATED on Task 024 = PASS.** ~2–3 days. Fine-tune the Task 024 pretrained checkpoint on Paris (Task-018 leakage-guarded fold structure adapted to delta-target; 3 folds; 3 seeds). Compare Paris cross-fold mean delta-IoU against the single-city floor (Task 020 = 0.0), persistence (= 0.0), and a no-fine-tune transfer baseline (transfer-source isolation). LR-oracle Paris protocol gate + trivial-solution diagnostics mandatory. See `misc/coding-team/phase-3-multicity/025-paris-finetune-transfer-gate.md`. **Not handed to @developer until Task 024 passes.**
  - **Pre-registered prediction:** Paris cross-fold mean delta-IoU ∈ [0.02, 0.12] at 1km (above the 0.0 single-city floor, below the fast-city numbers).
  - **Decision gate (Paris cross-fold mean delta-IoU, 1km, Folds A/B load-bearing, Fold C down-weighted, after trivial exclusions):**
    - **PASS — transfer confirmed (≥ 0.05, no trivial flag, fine-tuned > no-fine-tune):** adopt pretrained+fine-tuned CA-delta as the new Paris spatial baseline → proceed to Phase 4/6 with a spatial forecast.
    - **PASS — marginal (∈ (noise, 0.05), no trivial flag):** transfer real but small; architect decides whether the spatial map ships in the frontend or leads with the aggregate trajectory + CRISP overlay (Direction 2) and shows the weak spatial map as secondary.
    - **FAIL — no transfer (≈ 0, OR trivial flag):** pretraining learns fast-city growth but does not transfer to mature Paris (a precise, defensible finding). Paris **spatial** deliverable falls back to Direction 2 (Phase 3b); the fast-city model is reported in the writeup, not shipped as a Paris forecast.

**Standing requirements (all three tasks):** delta/growth-mask target (never absolute-mask, per Case D); route on delta-IoU vs persistence floor (= 0.0), NEVER on aggregate IoU (≈ 1.0, meaningless — persistence-copy override); LR-oracle protocol gate before any deep sweep (plan.md SOP); standing trivial-solution diagnostics (delta_recall/precision, pred vs actual growth area, area_loss engagement); all 6 held-out (5 high-signal + Lyon) / finetune cities never leak into pretraining (Kharkiv in no split); pre-registered predictions written before implementation and unedited.

**Decision rule (phase-level):**

- Task 024 PASS + Task 025 PASS → Phase 3 complete, adopt the model, proceed to Phase 4/5/6 spatial forecast.
- Task 024 PASS + Task 025 FAIL → Phase 3 produced a working fast-city model that does not transfer to Paris; report as a finding, Paris spatial deliverable → Direction 2 (Phase 3b).
- Task 024 FAIL → Phase 3 → skipped; Phase 3b (aggregate-area) becomes the active path with finality. Update markers below.
- City-level held-out transfer numbers are reported regardless of outcome (no cherry-picking).

**Effort:** Task 023 ~2–3 days + Task 024 ~3–4 days + Task 025 ~2–3 days = ~1.5–2 weeks if all run; the kill-switch can end it at ~1 week if Task 024 fails.

**Dependencies:** Phase 1 (real data), Phase 2.5b (delta-target mandate, persistence-copy override, LR-oracle SOP), Task 021 (signal justification — PASSED).

**Parallelisable with:** nothing critical. Heaviest phase.

---

## Phase 3b — Aggregate-area forecasting  `[ ]` — Direction 2 fallback; activates only if Task 024 FAILs or Task 025 FAILs (for the Paris spatial deliverable)

Direction 3 (continuous/regression target) is closed (Task 022). Direction 2 (aggregate-area) is the retained fallback. This phase activates if Task 024 fails (spatial forecasting dead even with adequate signal) or, for the Paris spatial deliverable only, if Task 025 fails (no transfer to Paris). If Phase 3 succeeds end-to-end, Phase 3b is not needed.

**Goal:** Replace the spatial growth prediction with a 1-D time-series forecast of km²
of urban area added per 5-year window. Task 019 Section 2 showed the per-window cell counts
are reasonably stable across Folds A and B (183, 198) — the signal is there, just not
spatial. Fold C's 23-cell anomaly is a 2025-frame artefact and should be excluded or
down-weighted. "Forecast km² added per 5-year window to 2100" is a tractable, honest target.

**Scope:**
- Time-series model (VAR or Prophet) on the urban area growth sequence extracted from
  `paris_urban_stack.npy`: total urban cells per GHSL native epoch (1975, 1980, …, 2020).
- Produce median + uncertainty-band forecast to 2100, explicitly compared against GHS-WUP-BUILT.
- Spatial visualisation: CRISP overlay becomes the spatial-visual deliverable; our model
  contributes the area-growth trajectory annotated with confidence. The 3-layer frontend
  toggle (Phase 6) is unchanged — our contribution is the aggregate trajectory, not a
  spatial heatmap.
- Keep the finding: "100m/5-year single-city expansion is below the learnable threshold for
  spatial ML. The aggregate signal exists. Multi-city pretraining was tested (Phase 3) and
  [did/did not] resurrect spatial forecasting; we take the aggregate-area path because it is
  honest for the data we have."

**Effort:** ~2 days. No deep model needed.

**Dependencies:** Task 024 FAIL routing (or Task 025 FAIL for the Paris spatial deliverable).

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
- **Three-layer toggle (confirmed feature — all three required).** The sensor-modality finding (Phase 2.5b) surfaces a narrative opportunity. Frontend exposes three independently toggleable views at each year:
  - **(a) GHSL-methodology forecast** — our model at 100m, what optical satellite urban detection methodology would see. This is the model output. Historical years: actual GHSL data; future years: model predictions.
  - **(b) SAR-methodology observation** — Sentinel-1 false-colour composite binary masks from `data/raw/satellite-images/`, shown where available (2014–2026). Displayed alongside model predictions as a "different sensor, different definition of urban" reference. The ~0.316 IoU against GHSL is shown explicitly as an annotation ("Note: SAR and GHSL agree on ~32% of urban pixels by construction — different sensors, not model error").
  - **(c) GHS-WUP-R2025A projection** — the official UN/JRC/VU/PBL 1km gridded forecast, rendered at native 1km resolution (larger pixels). "Same forecast question, official methodology, coarser resolution." Show side-by-side or overlaid.
  The three-layer design reframes the sensor modality gap from a flaw into an honest feature: three definitions of "urban," transparently displayed.
- **DEGURBA classification overlay (optional).** GHS-WUP-DEGURBA's 8-class categorical projection as a categorical reference layer — "where CRISP says 'urban centre' vs 'sub-/periurban'" at each forecast year. Useful for the "official categorisation vs our continuous prediction" story.

**Decision rule:** Visualisation is honest if a viewer comes away thinking "we don't know the future precisely, but here's the range of plausible outcomes, and here's how it compares to the official UN-endorsed projection." Not "here's what Paris will look like in 2076."

**Effort:** 3–4 days (was 2–3; CRISP overlay + scenario controls add work).

**Dependencies:** Phases 4 and 5 (need both forecasts and uncertainty).

**Parallelisable with:** nothing critical.

---

## Future-work backlog (post Phase 6, not scheduled)

These are real improvements but not in scope for the 6–8 week roadmap:

- **Upgrade SAR visualisation layer with raw Copernicus DataSpace SAR products.** Threshold backscatter directly rather than R-channel of false-colour composite. Improves fidelity of the SAR observation layer in the Phase 6 frontend. No longer affects training — SAR is visualisation-only after Phase 2.5b Path B selection.
- **Pre-1975 historical extension via IGN maps.** Manual scanning + digitisation of 1970–1974 IGN topographic maps. Significant effort; only worth doing if a buyer requires the extra 5 years of history.
- **Replace home_sales feature with successor publication** if such a thing exists. Drops the 2007+ freeze limitation.
- **Per-city static priors for multi-city forecasting.** If Phase 3 succeeds and a buyer wants forecasts for cities beyond Paris, extracting OSM/DEM/POP priors per city (deferred in Task 023 as YAGNI) becomes worthwhile.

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
