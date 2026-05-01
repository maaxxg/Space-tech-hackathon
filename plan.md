# plan.md

Detailed phase roadmap for the Paris urban expansion forecasting pipeline. Read alongside `CLAUDE.md` (project context, conventions) and the per-task briefs under `misc/coding-team/`.

## Thesis

The project's biggest weakness is **circular synthetic data**: the model generates morphological features, then masks are derived from those features, so training learns to invert its own data-generating process. Until that's fixed, every other improvement polishes a closed loop.

Phase 1 (real data) is the load-bearing phase. Everything else compounds from it.

## Decision principles

- **Compare to baseline.** Every change must beat the Phase 0 logistic regression on val IoU (mean over ≥3 seeds). If it doesn't, that's the result — surface it, don't bury it.
- **One phase at a time.** Some can run in parallel (noted below), but the architect signs off on parallelism explicitly.
- **Negative results count.** A phase that demonstrates "X doesn't help" is a completed phase, not a failure.
- **Multi-seed for any claim.** Single-seed numbers are exploration, not results.
- **Stop when the answer is honest.** A clear "we cannot reliably forecast 50 years from this data" is more valuable than a confident-looking single trajectory.

## Status legend

`[ ]` not started  ·  `[~]` in progress  ·  `[x]` done  ·  `[—]` skipped / superseded

---

## Phase 0 — Baselines and diagnostics  `[x]`

**Goal:** Establish what "current performance" actually means, and a non-deep-learning floor to compare against.

**Tasks:**
- Re-train the current model from 5 different seeds on the existing data. Record val IoU, F1, calibration, and per-pixel output variance across seeds.
- Verify outputs differ across seeds (if not, constant-output collapse isn't fully fixed — it's hiding).
- Build a per-pixel logistic regression baseline using engineered lag features (last 3 years of urban occupancy + static priors). This is the floor every later phase must beat.
- Document baseline numbers in `runs/phase-0-baseline/results.md`.

**Decision rule:** If the current deep model isn't beating logistic regression even with multi-seed averaging, stop and reconsider before adding more machinery. This is a real possibility on data this small.

**Effort:** ~half a day of compute, half a day of code.

**Dependencies:** none — start here.

**Parallelizable with:** nothing. This is the first thing.

**Outcome (2026-05-01):** Decision rule fired — deep model IoU 0.47 vs LR 0.94 on synthetic labels; expected given circular data-generating process. Collapse not detected (mean pixel std 0.049). Proceed to Phase 1 (real GHSL data).

---

## Phase 1 — Real data  `[ ]`

**Goal:** Replace synthetic urban masks and synthetic static priors with real publicly-available data. This breaks the circular data-generating process.

**Tasks:**
- **GHSL urban masks.** Download GHSL built-up surface, 1975–2020, 100m resolution. Reproject from Mollweide to project CRS. Resample to 128×128 grid centered on Paris. Verify extent and pixel alignment match the existing `paris_urban_stack.npy` shape.
- **Real static priors.** OSM road network → road density + distance-to-road raster. SRTM 30m or Copernicus DEM → elevation + slope. OSM water polygons → Seine + canal mask. All resampled to the same 128×128 grid, replacing `static_priors.npy`.
- **Re-extract morphological features.** Run `01_morphological.ipynb` on the real masks. Some features may behave differently on real boundaries vs synthetic — expected, document deltas.
- **Update `meta.json`** with full data lineage (sources, versions, download dates).
- **Retrain and re-baseline.** Run the current model + the logistic regression baseline on real data. Compare to Phase 0 numbers.

**Decision rule:** If the real-data deep model isn't clearly beating real-data logistic regression, **stop and reconsider the architecture before continuing to Phase 3**. The polar decoder + LSTM may simply be wrong for this data scale. If it is beating the baseline, proceed.

**Effort:** ~1 week. Most of it is data plumbing — CRS, alignment, resampling — and that's exactly where silent bugs live. The data-validator's review is load-bearing for this phase.

**Dependencies:** Phase 0 (need a baseline to compare against).

**Parallelizable with:** Phase 2 structural fixes can land in parallel — they touch different files (model code vs data pipeline). Architect confirms before splitting.

**Pre-1975 note:** Extended dataset target is 1970–2022. GHSL starts 1975. Either truncate the extended dataset to 1975+ (recommended — 5 years lost is much smaller than the circularity problem) or source historical IGN maps for 1970–1974 (significantly more effort).

---

## Phase 2 — Structural fixes  `[ ]`

**Goal:** Land three small unambiguous fixes and add two cheap loss terms.

**Tasks:**
- **Unidirectional LSTM.** Replace BiLSTM with unidirectional so train and inference see the same model. Removes a known train/test mismatch.
- **Drop spatial augmentation.** H-flip / V-flip / rot on labels while keeping directional features creates contradictory training signal. Removing it is likely net-positive on this data; verify with multi-seed comparison.
- **Reduce label smoothing.** σ=0.5 is fighting the boundary-weighted loss. Reduce to ~0.2.
- **Add monotonicity loss.** `relu(p_{t-1} - p_t)` summed across pixels, weight ~0.1. Encodes "urban pixels rarely de-urbanize."
- **Add area constraint loss.** MSE between predicted total urban area and observed, weight ~0.5. Rules out a large class of pathological solutions including the constant-output collapse.

**Decision rule:** Each change is multi-seed compared. Keep changes that improve or are neutral on val IoU. Drop ones that hurt.

**Effort:** 2–3 days.

**Dependencies:** Phase 0 (baseline). Can land before or alongside Phase 1.

**Parallelizable with:** Phase 1.

---

## Phase 3 — Multi-city pretraining  `[ ]`

**Goal:** Address data scarcity. ~50 samples → ~2,500 samples by pretraining on European cities and fine-tuning on Paris.

**Tasks:**
- Pick 30–50 European cities with GHSL coverage (Madrid, Berlin, Milan, Vienna, Warsaw, Lyon, Hamburg, Barcelona, …). Document the list and selection criteria.
- Build a multi-city dataset loader: `(city, year) → (features, mask, static_priors)`. Each city gets a 128×128 grid centered on its historical core. Standardize features per-city.
- Add a small per-city embedding to let the model condition on city identity.
- Pretrain on the full multi-city corpus.
- Fine-tune on Paris alone.
- Compare to Phase 2 Paris-only model on the same val split.

**Decision rule:**
- If pretraining helps Paris val IoU → adopt as new baseline.
- If pretraining hurts → the inductive biases (likely the polar decoder's fixed center) are too Paris-specific. Document, then either fix the architecture or skip pretraining for now.
- City-level holdout: hold out 5 cities from pretraining, evaluate transfer. Surface the number even if it's bad.

**Effort:** 1–2 weeks. Iteration likely.

**Dependencies:** Phase 1 (real data — pretraining on synthetic data is doubly circular).

**Parallelizable with:** nothing critical. This is the heaviest phase.

---

## Phase 4 — Forecast restructuring  `[ ]`

**Goal:** Remove the OOD `year_norm > 1` extrapolation. Decouple "what trends look like" from "what cities look like under those trends."

**Tasks:**
- **Forecast features classically.** Run VAR (small lag order) or independent Prophet / exponential-trend models on the 24-feature timeseries. Output: feature trajectories with honest uncertainty intervals.
- **Drop year as model input.** Spatial model takes only the feature window — never sees year_norm > 1 because year stops being an input.
- **Generate scenarios.** Low / median / high feature trajectories → three spatial forecasts.
- **Validate on hindcast.** Train on ≤2018, forecast 2019–2022, compare to actual. This is the only honest test of forecast quality.

**Decision rule:** If hindcast forecast IoU at +4 years is below logistic regression projecting last-known-state forward, the forecast is not adding information — say so plainly. Multi-decade forecasts may simply not be tractable from this data.

**Effort:** 3–5 days.

**Dependencies:** Phase 3 (need the strongest spatial model available).

**Parallelizable with:** Phase 5 — uncertainty work can develop against Phase 3 models while this is in progress.

---

## Phase 5 — Uncertainty  `[ ]`

**Goal:** Replace point estimates with calibrated uncertainty. Stack methods in order of increasing cost.

**Tasks:**
- **MC Dropout.** 50 forward passes per year at inference, mean and pixel-wise variance. Essentially free given dropout already in architecture.
- **Deep ensemble.** Train 5–10 models with different seeds (and ideally different multi-city pretraining splits). Use ensemble disagreement as epistemic uncertainty.
- **Conformal prediction (optional).** Hold out a year window, calibrate per-pixel intervals for valid coverage. Add only if anyone is going to make decisions from these maps.

**Decision rule:** Honest uncertainty fan must widen monotonically over the forecast horizon. If it doesn't, the uncertainty is uncalibrated and tells the user nothing.

**Effort:** 3–5 days for MC Dropout + ensemble. +2 days for conformal.

**Dependencies:** Phase 3 (ensemble needs the trained model). Can develop in parallel with Phase 4.

**Parallelizable with:** Phase 4.

---

## Phase 6 — Frontend redesign  `[ ]`

**Goal:** The Leaflet animation should show the uncertainty fan, not a single confident trajectory.

**Tasks:**
- Mean probability as base layer.
- Ensemble standard deviation as opacity or secondary color channel.
- Scenario divergence (low / median / high feature trajectories) as toggleable layers or smooth animation between them.
- Past years sharp; future years progressively blur as uncertainty grows.
- Year scrubber, play/pause, scenario toggle.

**Decision rule:** Visualization is honest if a viewer comes away thinking "we don't know the future precisely, but here's the range of plausible outcomes." Not "here's what Paris will look like in 2076."

**Effort:** 2–3 days.

**Dependencies:** Phases 4 and 5 (need both forecasts and uncertainty).

**Parallelizable with:** Phase 7.

---

## Phase 7 — Architecture experiments (optional)  `[ ]`

**Goal:** Test whether the polar-decoder architecture is doing real work, or whether simpler/more standard architectures match it.

**Tasks:**
- **Cellular automaton with learnable transition rules** (think learnable SLEUTH). Few parameters, physically grounded, naturally time-invariant. Likely competitive on this data scale.
- **U-Net + FiLM conditioning** on temporal features. Standard architecture for spatial generation, gives a control on whether the polar decoder's prior is helping.
- Compare both to the Phase 3 model on Paris val IoU and on multi-city transfer.

**Decision rule:** Architectural comparisons are published in `runs/phase-7-arch/results.md` regardless of which wins. If polar wins on Paris but loses on multi-city transfer, the prior is overfit to Paris geometry — useful information.

**Effort:** 1–2 weeks.

**Dependencies:** Phases 0–6 stable.

---

## Cut order if time-constrained

If timeline tightens, cut in this order:

1. Phase 7 (entirely optional)
2. Phase 5 conformal prediction — keep MC Dropout + ensemble
3. Phase 4 down to a single median-trajectory forecast (no scenario fan)
4. Phase 6 down to a single forecast with a fading-confidence overlay

**Do not cut:** Phases 0, 1, 2, 3. These are load-bearing. A pipeline that skips Phase 1 produces a misleading-looking demo with no scientific content.

---

## Total timeline

Phases 0–6 consistently worked: ~5–7 weeks.  Plus optional Phase 7: ~7–9 weeks.

The single most important date is **end of Phase 1**. Until real data is in, every other improvement is polishing a circular pipeline.
