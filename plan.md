# plan.md

Detailed phase roadmap for the Paris urban expansion forecasting pipeline. Read alongside `CLAUDE.md` (project context, conventions) and the per-task briefs under `misc/coding-team/`.

## Thesis

The project's biggest weakness is **circular synthetic data**: the 1970–2013 urban masks are procedurally generated from morphological features. Phase 0 confirmed this: per-pixel logistic regression with lag features beats the deep model 0.939 vs 0.473 IoU on the synthetic data — a result driven both by synthetic circularity and by the deep model not having access to lag-of-mask inputs that LR uses.

The 2014–2026 masks (`data/satellite-images/`) are real Sentinel-1 SAR thresholded data, not synthetic — that's already 13 years of real ground truth. Phase 1 fills the 1975–2013 gap with GHSL (which is also what CRISP itself uses for its historical baseline).

Phase 1 (real data) remains load-bearing. Everything compounds from it.

## CRISP framing — what it is and how we use it

CRISP ("Cities and Rural Integrated Spatial Projections") is the 2024 Spinlab/VU Amsterdam model used by the JRC for the 2025 World Urbanisation Prospects. Its data lineage:

- **1950–1970**: backcasting by blending national-definition urban/rural data with the Degree of Urbanisation framework
- **1975–2020**: GHSL directly (longest time series, transparent method)
- **2020–2100**: CRISP model — fractional regression + cubist ML, 1km² global resolution

This means CRISP is **not a competitor to displace** — it's the same data lineage we should be standing on, then extending with finer resolution and city-specific signal. Concretely:

- CRISP's historical period **is GHSL** — there's no separate ground truth to fight over
- CRISP's forecast (2020–2100) is the **established benchmark** any Paris forecaster needs to beat or complement
- CRISP runs at 1km²; our project runs at ~80–100m on a 128×128 grid centred on Paris
- The strategic positioning: "high-resolution interactive Paris view, calibrated against CRISP, extended with city-specific data and scenarios"

This reframe affects Phase 0 (CRISP as benchmark), Phase 1 (CRISP outputs as candidate input feature), and Phase 6 (visualisation positioned vs CRISP).

## Decision principles

- **Compare to baseline.** Every change is multi-seed (≥3) compared against the LR floor and (where available) CRISP outputs. If it doesn't beat both, surface the result honestly.
- **One phase at a time.** Some can run in parallel (noted below); the architect signs off on parallelism explicitly.
- **Negative results count.** A phase that demonstrates "X doesn't help" is a completed phase, not a failure.
- **Stop when the answer is honest.** A clear "we cannot reliably forecast 50 years from this data" is more valuable than a confident-looking single trajectory.
- **Architecture must earn its seat.** The polar+LSTM is a strong prior with no evidence yet of pulling its weight. Phase 2.5 (formerly Phase 7) tests this earlier.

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

**Pending (small, before Phase 1):**
- Add CRISP-Paris outputs as Phase 0 benchmark *if* gridded outputs are publicly downloadable. If not, implement a self-replicated CRISP-style baseline (fractional logit + cubist on suitability features) as a mini-task. Architect to scope after first attempt at obtaining CRISP data.

---

## Phase 1 — Real data  `[ ]`

**Goal:** Replace synthetic 1970–2013 urban masks with GHSL. Replace synthetic static priors with real OSM/DEM/water layers. Cross-check against the existing real SAR-derived 2014–2026 masks.

**Tasks:**

- **GHSL urban masks, 1975–2020.** Download GHSL built-up surface (100m resolution, Mollweide). Reproject to project CRS, resample to 128×128 grid centred on Paris. Coverage: 1975, 1990, 2000, 2015, 2020 (GHSL native epochs) — interpolate intermediate years or treat dataset as 5-year resolution and revisit forecast spacing accordingly.
- **Pre-1975 decision.** GHSL starts in 1975, so 1970–1974 is unavailable from this source. Two options:
  - *Recommended:* truncate the dataset to 1975–2026 (52 years; 5 lost vs the synthetic-era 53). Aligns directly with CRISP lineage.
  - *Alternative:* historical IGN maps for 1970–1974 — significant scanning/digitisation effort, defer unless buyer requires.
  - Architect picks before Task 001 of this phase.
- **2014–2020 overlap reconciliation.** GHSL 2015 and 2020 epochs overlap with the existing real SAR-derived masks. Treat **GHSL as canonical** for consistency across the full record; use SAR overlap as a sanity check. If there is significant disagreement (e.g., IoU < 0.7 between GHSL-2020 and SAR-2020), that's a finding worth investigating before training, not a problem to silence.
- **2021–2026 from SAR.** GHSL doesn't extend that far; the SAR-derived masks are kept as the canonical source for these years. Document the dual-source temporal segmentation explicitly in `meta.json`.
- **Real static priors.**
  - OSM road network → road density + distance-to-road raster
  - SRTM 30m or Copernicus DEM → elevation + slope
  - OSM water polygons → Seine + canal mask
  - All resampled to the same 128×128 grid, replacing `static_priors.npy`
- **Re-extract morphological features.** Run `01_morphological.ipynb` on the real masks. Some features will behave differently on real (irregular, multi-component) boundaries vs synthetic ellipses — expected, document deltas.
- **Update `meta.json`** with full data lineage: GHSL release version + download date, OSM extract date, DEM source + version, dual-source temporal segmentation (GHSL 1975–2020, SAR 2021–2026).
- **Optional: ingest CRISP-Paris outputs.** If publicly downloadable, upsample CRISP's 1km Paris cells to 128×128 (nearest-neighbor for hard masks, bilinear for probability fields). Save as `data/crisp_baseline.npy` for use in Phase 0-redo and as a candidate input feature in Phase 2+.
- **Re-baseline.** Re-run Phase 0 protocol on real data:
  - 5-seed deep model
  - LR Variant A (lag-of-mask + real static priors)
  - Persistence
  - CRISP-Paris (if available) as additional benchmark
  - Document in `runs/phase-1-realdata/results.md`

**Decision rule:**

- If real-data deep model isn't clearly beating real-data LR → **stop and reconsider before Phase 3**. The polar+LSTM may be wrong for this scale. Phase 2.5 (architecture comparison) becomes the next gate, not Phase 3.
- If deep model is competitive with LR but not with CRISP at CRISP's resolution → that's expected for a one-city model and not a stop condition; proceed.
- If deep model loses by a wide margin to *both* LR *and* CRISP → reconsider scope (this is a much weaker position than the previous bullet).

**Effort:** ~1 week. Most of it is data plumbing — CRS, alignment, resampling, dual-source reconciliation. Data-validator review is load-bearing for this phase.

**Dependencies:** Phase 0 (need a baseline to compare against — done).

**Parallelizable with:** Phase 2 structural fixes that touch model code only (not data inputs) can land in parallel — architect confirms before splitting.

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

**Decision rule:** Each change is multi-seed compared. Keep changes that improve or are neutral on val IoU. Drop ones that hurt. Lag-of-mask is special: if it doesn't substantially close the deep-vs-LR gap, that's a strong signal that the architecture itself is the problem, and Phase 2.5 should run immediately.

**Effort:** 3–4 days.

**Dependencies:** Phase 1 strongly preferred (real data makes "did this help" answerable; landing fixes on synthetic data risks chasing artifacts of the data-generating process). Architect can elect to land lag-of-mask before Phase 1 if it can be validated against Phase 0 numbers, but the other fixes wait.

**Parallelizable with:** Phase 1 (model-code fixes) — architect confirms.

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

**Dependencies:** Phases 1 and 2 stable.

**Parallelizable with:** nothing critical.

---

## Phase 3 — Multi-city pretraining  `[ ]`

**Goal:** Address data scarcity. ~50 samples → ~2,500 samples by pretraining on European cities and fine-tuning on Paris.

**Tasks:**

- Pick 30–50 European cities with GHSL coverage (Madrid, Berlin, Milan, Vienna, Warsaw, Lyon, Hamburg, Barcelona, …). Document the list and selection criteria.
- Build a multi-city dataset loader: `(city, year) → (features, mask, static_priors)`. Each city gets a 128×128 grid centered on its historical core. Standardize features per-city.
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

**Parallelizable with:** nothing critical. Heaviest phase.

---

## Phase 4 — Forecast restructuring  `[ ]`

**Goal:** Remove the OOD `year_norm > 1` extrapolation. Decouple "what trends look like" from "what cities look like under those trends."

**Tasks:**

- **Forecast features classically.** Run VAR (small lag order) or independent Prophet / exponential-trend models on the 24-feature timeseries. Output: feature trajectories with honest uncertainty intervals.
- **Drop year as model input.** Spatial model takes only the feature window — never sees year_norm > 1 because year stops being an input.
- **Generate scenarios.** Low / median / high feature trajectories → three spatial forecasts.
- **CRISP comparison.** If CRISP-Paris was ingested in Phase 1, compare our 2030/2050/2100 forecasts to CRISP's at the same horizons, after upsampling CRISP to our resolution. The interesting question is *where* we differ from CRISP and *why* — not just whether numbers match.
- **Validate on hindcast.** Train on ≤2018 (real data only), forecast 2019–2026, compare to actual SAR/GHSL. This is the only honest test of forecast quality.

**Decision rule:** If hindcast forecast IoU at +4 years is below logistic regression projecting last-known-state forward, the forecast is not adding information — say so plainly. Multi-decade forecasts may simply not be tractable from this data even with real labels.

**Effort:** 3–5 days.

**Dependencies:** Phase 3 (need the strongest spatial model available).

**Parallelizable with:** Phase 5 — uncertainty work can develop against Phase 3 models while this is in progress.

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

**Parallelizable with:** Phase 4.

---

## Phase 6 — Frontend redesign  `[ ]`

**Goal:** The Leaflet animation should show the uncertainty fan, not a single confident trajectory. Position the product against CRISP.

**Tasks:**

- Mean probability as base layer.
- Ensemble standard deviation as opacity or secondary color channel.
- Scenario divergence (low / median / high feature trajectories) as toggleable layers or smooth animation between them.
- Past years sharp; future years progressively blur as uncertainty grows.
- Year scrubber, play/pause, scenario toggle.
- **CRISP overlay toggle** (if CRISP-Paris was ingested). Side-by-side or A/B toggle: "ours at 100m vs CRISP at 1km." This is the project's strongest visual narrative — same forecast question, different resolution, different conclusions where they differ.

**Decision rule:** Visualization is honest if a viewer comes away thinking "we don't know the future precisely, but here's the range of plausible outcomes, and here's how it compares to the established baseline." Not "here's what Paris will look like in 2076."

**Effort:** 2–3 days, +1 day for CRISP comparison view if applicable.

**Dependencies:** Phases 4 and 5 (need both forecasts and uncertainty).

**Parallelizable with:** nothing critical.

---

## Cut order if time-constrained

If timeline tightens, cut in this order:

1. CRISP ingestion (if it proves hard to obtain) — fall back to LR + persistence baselines only
2. Phase 5 conformal prediction — keep MC Dropout + ensemble
3. Phase 4 down to a single median-trajectory forecast (no scenario fan)
4. Phase 6 down to a single forecast with a fading-confidence overlay
5. Phase 2.5 architecture comparison — but only if Phase 1+2 deep model is clearly winning vs LR. If it's not, this phase is *more* important under time pressure, not less.

**Do not cut:** Phases 0, 1, 2, 3. These are load-bearing. A pipeline that skips Phase 1 produces a misleading-looking demo with no scientific content.

---

## Total timeline

Phases 0–6 consistently worked, with Phase 2.5 promoted: ~6–8 weeks (was 5–7).

The single most important date remains **end of Phase 1**. Until real GHSL data is in, every other improvement is polishing a circular pipeline.
