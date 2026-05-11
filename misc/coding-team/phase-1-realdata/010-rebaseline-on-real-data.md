# Task 010 — Re-baseline on real data + CRISP comparison

## Goal

Re-run the Phase 0 protocol on real GHSL/SAR-derived data: 5-seed deep model, LR Variant A (lag-of-mask + real static priors), persistence, plus GHS-WUP-BUILT R2025A as the canonical reference comparator at every shared epoch and a CRISP-vs-GHSL 2020 sanity check. Apply Phase 1 decision rule. Document everything in `runs/phase-1-realdata/results.md` with explicit framing that Phase 0 numbers are **not** comparable to Phase 1 numbers.

## Context

Phase 1's payoff. Phase 0 confirmed deep model loses to LR by 0.46 IoU on synthetic data — partly synthetic-circularity, partly that the deep model has no lag-of-mask inputs. Phase 1 lands real data; this task re-runs the comparison to see what part of the gap was data-driven and what part is the structural lag-of-mask issue carried into Phase 2. **This is also the gating task for Phase 2 vs Phase 2.5 sequencing** — see decision rule below.

## Decisions baked in

### Models compared

1. **Deep model** — current `03_model.ipynb` architecture, **unchanged**. 5 seeds {0, 1, 2, 3, 4}, full determinism plumbing as in Phase 0 Task 001. Only the input data has changed (`paris_urban_stack.npy`, `static_priors.npy`, `feature_matrix.npy`, `socioeconomic.csv` are now the real-data versions).
2. **LR Variant A** — same definition as Phase 0 Task 002: per-pixel logistic regression, features = lag-1/2/3 urban occupancy at the pixel + 7 static prior channels at the pixel. Same 5 seeds. Same lag-construction safeguards (no temporal leakage; for early years where lag-3 unavailable, drop those years from train/val).
3. **Persistence** — predict `mask_t = mask_{t-1}`. No training. Single-run; no seed variance.
4. **GHS-WUP-BUILT R2025A** as canonical reference at every shared epoch the val split contains. Loaded from `data/processed/crisp_built.npy`. **Two views recorded:**
   - **At 1km native** — aggregate our predictions and the GHSL ground truth to 1km blocks (10×10 cell sums of m²-built at 100m, or majority vote of binary), compare directly. Apples-to-apples view. CRISP at 1km is recovered by taking the 10×10 block of `crisp_built.npy` and dividing by the areal upsample factor (100), per Task 004's unit-preservation decision.
   - **At 100m upsampled** — CRISP upsampled to our frame, IoU computed at 100m. Apples-to-(rescaled-)oranges; record but flag.

### Train/val split — TEMPORAL BOUNDARY IS LOAD-BEARING (no leakage)

- **Temporal split, identical for all four models** (deep, LR-A, persistence, CRISP).
- **Train years:** 1975–2014 (40 years). **Val years:** 2015–2026 (12 years). Rationale: 2015, 2020, 2025 are GHSL native epochs (genuine evaluation signal, not interpolation artefacts); 2014–2020 has SAR cross-check; 2021–2026 covers the SAR-canonical years. Splits the data with most val signal in the most recent decade.
- **Dataloader MUST enforce the temporal boundary explicitly.** No leakage via the recurrent input window:
  - **For the deep model (BiLSTM input window):** when predicting val year `t` (e.g. 2015), the LSTM input window is `t - WINDOW .. t - 1` (e.g. 2007..2014 if WINDOW=8). Every input year in that window must be `≤ 2014`. The dataloader must `assert input_year <= 2014` for every val sample, or equivalently `assert max(window_years) < val_year` AND `assert max(window_years) <= 2014`. If WINDOW > 11, the val year 2015 cannot be predicted at all from train-only inputs — this is a hard stop; reduce WINDOW.
  - **For LR-A:** lag-1/2/3 features for predicting year `t = 2015` must be drawn from `t - 1 = 2014`, `t - 2 = 2013`, `t - 3 = 2012` — all ≤ 2014. Already correct by construction, but assert in the LR pipeline.
  - **For persistence:** `mask_2015 = mask_2014`. By construction no leakage, but assert that the prediction year never reads from a year `>= prediction_year`.
  - **For CRISP:** no training, just comparison. No leakage concern.
- **Year-block CV is out of scope** for this task — single train/val split, multi-seed averaging across model init / augmentation. Discuss in Phase 2 if it becomes load-bearing.
- **Document the split and boundary enforcement** in `runs/phase-1-realdata/meta.json`. Specifically record: train years list, val years list, deep model WINDOW value, deep model max-input-year-per-val-sample (computed at runtime, must always be `≤ 2014`).

### Interpolated-label handling in val (Option C — accepted, documented, broken-out in metrics)

Task 003 produces `paris_urban_stack.npy` with binary labels for non-native GHSL years (e.g. 2016–2019) constructed by linearly interpolating between native epoch endpoints (e.g. 2015 and 2020) and re-thresholding at 0.5. This raises a question for Task 010's val set: interpolated val years 2016–2019 derive partly from 2015 (a train-set endpoint) and partly from 2020 (a val-set endpoint). @ml-reviewer escalated whether this is a valid evaluation target.

**Resolution: Option C — accept, but report metrics broken out by label-source category.**

- **No training contamination exists.** All interpolated *training-year* labels (2011–2014) derive from native endpoints 2010 and 2015, both in train. Interpolated val years derive from one train endpoint (2015) and one val endpoint (2020), but the model never trains on val years, so the future endpoint is not a training signal. Interpolation weights are not visible at inference time.
- **Interpolated val labels are lower-quality evaluation targets.** They are constructed intermediates, not ground truth. Linear-then-threshold interpolation produces labels that are smoother / structurally easier than real labels, so val performance on interpolated years is mildly optimistic. This must be surfaced explicitly, not hidden inside an averaged val IoU.
- **The real evaluation signal lives in the native and SAR-canonical val years.** Native GHSL val epochs (2020, 2025) and SAR-canonical val years (2021–2026) carry independent ground truth. Interpolated val years (2016–2019) are filler.

**Required metric breakouts in `results.md`:**

- **Category A — Native GHSL val epochs:** {2020, 2025}.
- **Category B — SAR-canonical val years: {2026} (one year only — GHSL is canonical through 2025 per `paris_urban_stack.npy` indices 0–50; only index 51 / year 2026 is SAR-canonical).** Category B contains a single year (2026) whose mask has confirmed geo-alignment uncertainty (IoU 0.32 vs GHSL-2025, `runs/phase-1-realdata/overlap_report.md` section 4; GHSL ~75% urban fraction vs SAR ~31%). Report Category B IoU but flag in `results.md` with a footnote: "Category B is a single-point estimate on a mask of uncertain spatial fidelity." Do not exclude it — report it honestly.
- **Category C — Interpolated val years:** {2016, 2017, 2018, 2019, 2021, 2022, 2023, 2024}. (2015, 2020, 2025 are native GHSL epochs and live in Category A. 2021–2024 are SAR years per the canonical-year boundary above; under the dual-source canonical-year mapping the only SAR-canonical year is 2026, so 2021–2024 are interpolated GHSL between 2020 and 2025 endpoints — confirm this matches what `paris_urban_stack.npy` actually contains and adjust attribution if Task 003/007 produced different per-year provenance. The category mapping in `meta.json` is the source of truth.)
- **Primary comparison metric** for the headline table and the decision rule = Category A aggregate (native GHSL val epochs 2020 and 2025). Category B (SAR-2026) is reported alongside but as a flagged single-point estimate. Interpolated years (Category C) are reported separately and **must not** be folded into the headline number.
- **Decision rule primary signal.** The decision rule fires primarily on Category A (native GHSL val epochs 2020 and 2025). With Category B reduced to one potentially unreliable year (SAR-2026), the A-only aggregate is the load-bearing metric. The A+B aggregate is reported for completeness but the architect's escalation decision uses Category A.
- The per-year breakdown table (section 5 of `results.md`) labels each val year with its category (A / B / C) so the reader can see which numbers are real-signal and which are filler.
- Do NOT collapse all 12 val years into a single mean and present it as the val IoU. That would obscure where real signal is.

### Metrics recorded per (model, seed, year)

- IoU, F1, precision, recall — for binary predictions.
- ECE (expected calibration error, 10 bins) and Brier score — for probabilistic predictions (deep model; LR uses `predict_proba`).
- Per-year and aggregate (mean ± std across seeds for the deep / LR cases).
- **Aggregates reported in three views:** (i) **Category A only (native GHSL val epochs 2020, 2025) — the primary headline metric and decision-rule input**, (ii) Category B only (SAR-2026, single-point flagged estimate), (iii) Category A + B (reported for completeness, not used by the decision rule). Category C (interpolated) is reported per-year and as its own aggregate, but never folded into the headline.

### CRISP-vs-GHSL 2020 sanity check

- Aggregate `paris_urban_stack_continuous.npy[year=2020]` to 1km via 10×10 sum (project cells are 100m, so 10 = 1000m). Compare to `crisp_built.npy[year=2020]` aggregated-back-to-1km (10×10 block sum divided by 100 per Task 004's unit-preservation decision, or equivalently 10×10 block mean).
- Metric: mean absolute difference in m²-built per 1km cell, expressed as a fraction of total cell area (1,000,000 m²).
- Both come from GHSL; expected disagreement is small (allocation-method differences only). Report the number; **values > 10% are a finding worth noting** but not a stop condition for this task.
- **Note for fallback frame (128×128):** 12.8 km × 12.8 km is exactly 128 × 100m, which aggregates cleanly to a 12.8 × 12.8 grid of 1km cells. Same logic applies; just fewer cells.

### Decision rule (from `plan.md` Phase 1)

State explicitly in `results.md`:

- If real-data deep model isn't clearly beating real-data LR (mean val IoU difference < 1 std, **on the Category A aggregate**) → **stop and reconsider before Phase 3. Phase 2.5 architecture comparison becomes the next gate, not Phase 3.** This decision routes the project's next 2–4 weeks.
- If deep model is competitive with LR but loses to CRISP at CRISP's native resolution → expected for a one-city model, not a stop. Proceed.
- If deep model loses by a wide margin to *both* LR *and* CRISP → reconsider scope. A much weaker position than the previous bullet.

The decision rule outcome is stated as Yes/No/Wide-Margin in `results.md`, not hedged. **Decision-rule input = Category A aggregate** (native GHSL val epochs 2020, 2025). Category B (SAR-2026) is reported alongside but is a soft data point and is not load-bearing for the escalation decision.

### Phase 0 vs Phase 1 framing (per Q10 — strong wording, not just a caveat)

`results.md` must include this block **immediately after the title and before any numbers:**

> **Phase 0 and Phase 1 are different datasets. Direct number comparison between Phase 0 and Phase 1 results is invalid.**
>
> - Phase 0 used synthetic ellipse masks for 1970–2013 + SAR for 2014–2022 (53 years total) on synthetic static priors.
> - Phase 1 uses GHSL canonical for 1975–2025 + SAR for 2026 (52 years total) on real static priors (OSM + DEM + GHS-BUILT-H + GHS-POP).
> - Different ground-truth distribution, different feature distribution, different year coverage, different priors. Two pipelines, two answers.
>
> Phase 1 deep-vs-LR comparison **is** apples-to-apples — both models train and evaluate on the same Phase 1 data, same split, same seeds. That comparison gates phase sequencing.
>
> Phase 0 → Phase 1 comparison is **direction-of-change only** — "did the deep model close the gap on LR when we moved to real data?" — and even that direction is confounded by the data-distribution change. Do not cite Phase 0 numerical values in any forward-looking claim.

### `home_sales_data_valid` handling — feature masking (Option B)

Locked decision: the 13 home-sales-derived columns in `feature_matrix.npy` are handled by **feature masking (Option B)**, applied at consumption time in this task. **Loss masking (Option A) is rejected** because a model that sees the forward-filled values can learn "constant home_sales = post-2007 era" as a year-encoding signal — a temporal-leakage path even with gradients suppressed.

- **Method.** For `year >= 2007`, the 13 home-sales-derived columns are set to `NaN` (or, equivalently, to a column mean computed from `year < 2007` rows only — pick one and document; recommend NaN with a downstream impute step inside the model pipeline so the substitution is explicit). The raw forward-filled values from `socioeconomic.csv` for these columns and years **must NOT** be passed to the model.
- **Rationale.** Prevents the model from encoding post-2007 era as a constant-home-sales signal.
- **Cutoff.** Conservative single boundary: `year < 2007` (1970–2006 inclusive) is "valid"; `year >= 2007` is masked. This applies to **all 13 columns**, with no per-feature cutoffs. Lag-2 features are contaminated through 2009 per `home_sales_diagnosis.md`, so the single conservative boundary covers the worst case.
- **Column list.** See `data/raw/socioeconomic/home_sales_diagnosis.md` for the full enumeration of the 13 affected columns. The `feature_matrix_forward_filled_mask.npy` from Task 009 identifies the masked entries; this task **applies** that mask at feature-load time (replace with NaN/mean) — it does not silently pass forward-filled values through.
- **Reference.** `data/raw/socioeconomic/home_sales_diagnosis.md` for diagnosis, column list, and lag-contamination boundary.

## Inputs

All `.npy` artefacts are pre-built by Tasks 001–009 — **this task does not generate any of them**, only consumes.

- `data/processed/paris_urban_stack.npy` — `[52, H, W]` uint8 (default `H=W=256`; fallback `H=W=128`), from Task 007.
- `data/processed/static_priors.npy` — `[7, H, W]` float32, from Task 005.
- `data/processed/feature_matrix.npy` — `[52, F]` float32, from Task 009. Year axis 0 corresponds to 1975..2026, axis 1 ordering documented in `meta.json.feature_matrix_columns`.
- `data/processed/feature_matrix_forward_filled_mask.npy` — `[52, F]` bool, from Task 009. **This task applies it via feature masking (Option B):** at feature-load time, entries where the mask is `True` (i.e. forward-filled — the 13 home-sales columns for `year >= 2007`) are replaced with NaN (or a `year < 2007` column mean) before being passed to either model. Loss masking is explicitly rejected — see "`home_sales_data_valid` handling" above.
- `data/processed/crisp_built.npy` — `[26, H, W]` float32, from Task 004. Unit semantics per Task 004's unit-preservation block — apply correctly when aggregating.
- `data/processed/timeseries.csv` — from Task 008. Includes `morphological_data_valid` column (1 for 1975–2025, 0 for 2026); honour at consumption time consistent with the SAR-2026 soft-data-point posture.
- `data/processed/socioeconomic.csv` — from Task 009.
- `data/processed/meta.json` — for hashes / lineage to record alongside results.
- `data/processed/_frame.json` — for frame shape (so the dataloader knows H, W without hardcoding).

## Outputs

Mirror Phase 0 structure under `runs/phase-1-realdata/`:

- `runs/phase-1-realdata/seeds/{0,1,2,3,4}/` — deep model per-seed artefacts (run_config.json, metrics.json, predictions.npy, best_model.pt, training_log.csv).
- `runs/phase-1-realdata/logreg/seeds/{0,1,2,3,4}/` — LR Variant A per-seed artefacts (run_config.json, metrics.json, predictions.npy, model.joblib).
- `runs/phase-1-realdata/persistence/predictions.npy` + `metrics.json` — single-run.
- `runs/phase-1-realdata/crisp/metrics.json` — IoU/F1 of CRISP-BUILT (binarised at 0.20 fraction of original 1km-cell area, applied after recovering the original 1km value per Task 004 unit semantics) vs GHSL ground truth at every val year, both at 1km native and 100m upsampled views.
- `runs/phase-1-realdata/meta.json` — split definition (train/val years, deep model WINDOW, max-input-year-per-val-sample as a runtime sanity record), input file SHA-256 hashes (must match `data/processed/meta.json`), seeds, dates, library versions, git SHA, the CRISP-vs-GHSL 2020 sanity number, **and the per-val-year label-source category mapping (A / B / C) used to break out metrics**.
- `runs/phase-1-realdata/plots/` — reliability diagrams (deep + LR), across-seed pixel std heatmap (collapse-detection re-check), per-year IoU bar chart with all four models overlaid (with each year's category A/B/C labelled on the x-axis), CRISP-vs-ours 2020 1km comparison panel.
- `runs/phase-1-realdata/results.md` — required sections in this order:
  1. Title.
  2. **Phase 0 vs Phase 1 framing block** (verbatim text from "Phase 0 vs Phase 1 framing" above).
  3. Run config summary (seeds, determinism mode, dataset hashes, dates, git SHA, frame shape, deep model WINDOW, train/val split definition with explicit max-input-year boundary, **per-val-year label-source category mapping**).
  4. **Headline comparison table** — one row per (model, evaluation-resolution) view, columns: mean val IoU ± std (**Category A aggregate — primary metric**), mean val F1 ± std (A), ECE (A), Brier (A), runtime. **A single secondary table immediately below** reports the same models with three columns: A-only IoU, B-only IoU (SAR-2026, flagged single-point), C-only IoU (interpolated, lower-quality target — flagged inline). A footnote on Category B states: "Category B is a single-point estimate on a mask of uncertain spatial fidelity (SAR-2026, IoU 0.32 vs GHSL-2025; see Dataset limitations / Known caveats)." Rows for both tables:
     - Deep model (5 seeds).
     - LR Variant A (5 seeds).
     - Persistence.
     - GHS-WUP-BUILT R2025A @ 1km native.
     - GHS-WUP-BUILT R2025A @ 100m upsampled (flagged as asymmetric comparison).
  5. **Per-year breakdown** — table of val years × models, mean IoU ± std, with each row labelled by category (A native GHSL / B SAR-canonical / C interpolated).
  6. **Collapse-detection re-check** — across-seed pixel std heatmap + plain-English verdict (mirrors Phase 0 Task 001 AC #3, but on real data).
  7. **CRISP-vs-GHSL 2020 sanity** — the number, plain English interpretation.
  8. **Reliability diagrams** — embedded plots with one-paragraph interpretation. Compare deep ECE here against Phase 0's deep ECE = 0.196 — direction-of-change only, per the framing block.
  9. **Decision-rule outcome** — single-sentence Yes/No/Wide-Margin first, then a paragraph stating which Phase 1 decision-rule branch fires and what that implies for Phase 2 vs Phase 2.5 sequencing. **No hedging.** **Decision-rule input is the Category A aggregate (native GHSL val epochs 2020, 2025), not the all-12-val-year mean and not the A+B aggregate** — state this explicitly. Category B (SAR-2026) is reported alongside as a soft data point and is **not** load-bearing for the escalation decision.
  10. **Dataset limitations / Known caveats** — short bullet list. Required bullets:
      - Tiny dataset (52 years), single split, no test set.
      - Lag-of-mask still missing from deep model (Phase 2 fix).
      - `home_sales` freeze handled by feature masking (Option B) per the "`home_sales_data_valid` handling" decision above.
      - CRISP 1km vs our 100m asymmetry.
      - Frame compute-fallback note if invoked (256→128).
      - Interpolated val labels (Category C) are constructed intermediates, mildly optimistic, reported separately and not folded into headline.
      - **SAR-2026 geo-alignment uncertainty: IoU between GHSL-2025 and SAR-2025 is 0.321; GHSL urban fraction ~75% vs SAR ~31%. Root cause under investigation (`misc/coding-team/phase-2-structural-fixes/000-sar-geoalignment-investigation.md`). SAR-2026 is the sole Category B val year; treat as a soft data point. This is a known limitation of the Phase 1 dataset.**

## Acceptance criteria

1. **All 5 deep-model seeds complete** with all per-seed artefacts. Reproducibility check: re-running seed 0 produces predictions identical to <1e-5 in val IoU. (Same protocol as Phase 0 Task 001.)
2. **All 5 LR-A seeds complete.** Across-seed val IoU std should be near zero (LR is convex). If not, there's a bug — fix before declaring done.
3. **Persistence and CRISP** numbers recorded in their respective `metrics.json` files.
4. **Temporal boundary enforced and recorded.** Dataloader assertion (max input year `≤ 2014` for every val sample, across all four models) fires successfully at runtime — no AssertionError. The actual max-input-year-per-val-sample is recorded in `runs/phase-1-realdata/meta.json` and matches expectation. ml-reviewer treats any leakage as a hard fail.
5. **`results.md` exists with all 10 required sections in order.** Section 2 (Phase 0 vs Phase 1 framing block) is **byte-for-byte identical** to the verbatim text in this brief. Section 10 ("Dataset limitations / Known caveats") includes the SAR-2026 geo-alignment bullet verbatim per the Outputs spec.
6. **Decision-rule outcome unambiguous.** Yes/No/Wide-Margin stated. The implication for Phase 2 vs Phase 2.5 sequencing stated. data-validator parses the file, ml-reviewer reads the prose. **The decision-rule input is the Category A aggregate (native GHSL val epochs 2020, 2025); this must be stated in section 9.**
7. **Number provenance.** Every cell of the headline table traces to a file under `runs/phase-1-realdata/seeds/`, `logreg/`, `persistence/`, or `crisp/`. Aggregation script `runs/phase-1-realdata/aggregate.py` re-runnable, produces the same numbers.
8. **CRISP-vs-GHSL 2020 sanity number** present in section 7 with a one-line interpretation. Number > 10% triggers a finding paragraph but not a task failure.
9. **Hashes match.** `runs/phase-1-realdata/meta.json` `input_hashes` for `paris_urban_stack.npy`, `static_priors.npy`, `crisp_built.npy`, `feature_matrix.npy`, `feature_matrix_forward_filled_mask.npy` match the values in `data/processed/meta.json`. data-validator runs `meta_check.py` from Task 009 plus a side-by-side compare.
10. **Determinism mode recorded** per seed (strict / fallback + offending op), same protocol as Phase 0 Task 001.
11. **`plan.md` updated** after this task lands: Phase 1 status `[ ]` → `[x]` with a 1–2 line note recording the decision-rule outcome and the implied Phase 2 vs Phase 2.5 sequencing.
12. **Feature masking (Option B) applied and recorded.** At feature-load time, entries flagged by `feature_matrix_forward_filled_mask.npy` (the 13 home-sales-derived columns for `year >= 2007`) are replaced with NaN or a `year < 2007` column mean before reaching either model. `run_config.json` records the substitution choice ("nan" or "premask_mean") and asserts no forward-filled value reaches the model. ml-reviewer treats any forward-filled home_sales value reaching the model as a hard fail (temporal-leakage path).
13. **Val metrics broken out by label-source category.** `results.md` section 4 reports the headline table on the **Category A aggregate** (native GHSL val epochs 2020, 2025) and a secondary A-only / B-only / C-only table with the Category B footnote. Section 5 labels every val year with its category. `meta.json` records the per-val-year category mapping. Interpolated val years (Category C) are **never** folded into the headline metric or the decision-rule input. Category B (SAR-2026) is reported alongside but is **not** the decision-rule input. ml-reviewer must confirm during review that this breakout is present and that the primary comparison metric uses only Category A (native GHSL val epochs).

## Non-goals / Later

- **No `feature_matrix.npy` construction in this task.** That is owned by Task 009. This task only consumes the pre-built artefact.
- No Phase 2 fixes (lag-of-mask, unidirectional LSTM, monotonicity loss, etc.). The deep model is unchanged from Phase 0 except for the data it ingests.
- No multi-city anything. Phase 3.
- No uncertainty quantification. Phase 5 (calibration check is recorded here as ECE, but no MC Dropout or ensemble).
- No new hyperparameters. Use Phase 0 hyperparameters except where the data shape forces a change (e.g., year coverage 1975–2026 vs 1970–2022 — adjust `year_norm` and `WINDOW` only if necessary, document any change). **WINDOW must be small enough to keep all val-sample inputs ≤ 2014** — if Phase 0 WINDOW=8, val 2015 reads 2007..2014, which is fine; document and assert.
- No loss-side application of `feature_matrix_forward_filled_mask.npy`. Option A (loss masking) is **rejected** — see "`home_sales_data_valid` handling". Option B (feature masking) **is** applied in this task at feature-load time.
- No CRISP comparison at 2030/2050/2075/2100 — that's Phase 4. Here CRISP is compared only at val years 2015–2026 where ground truth exists.
- No re-thresholding or regeneration of interpolated val labels. Option C is the resolution: interpolated labels stand as-is, are reported separately as Category C, and are excluded from the headline / decision-rule input. Re-engineering the interpolation scheme is out of scope for this task.
- **No SAR geo-alignment fix in this task.** SAR-2026 is reported as a known-limitation soft data point. Root-cause investigation is owned by `misc/coding-team/phase-2-structural-fixes/000-sar-geoalignment-investigation.md` and is not a blocker for Task 010 completion.

## Dependencies

- All of Tasks 001–009.

## Effort

3 days. Most is the deep-model 5-seed retrain (~30–60 min per seed CPU; less on GPU) plus LR re-fits plus aggregation. Determinism plumbing is already in place from Phase 0 Task 001 — re-use it. `feature_matrix.npy` construction is no longer in scope here (saves ~half a day vs the previous draft of this brief).

## Reviewers

- **@data-validator**: input file hashes match `data/processed/meta.json`, split definition recorded and consistent across all four models, year-index mapping correct (year 1975 = index 0; year 2026 = index 51 across `paris_urban_stack.npy` and `feature_matrix.npy`), all files referenced from `results.md` exist, determinism reproduced, frame shape consistency between `_frame.json` and the loaded arrays, feature-masking substitution recorded in `run_config.json` and applied to the right column/year cells (cross-check against `feature_matrix_forward_filled_mask.npy`), per-val-year label-source category mapping present in `meta.json` and consistent with the per-year breakdown table in `results.md`, SAR-2026 geo-alignment caveat bullet present in section 10 of `results.md`.
- **@ml-reviewer**: **no temporal leakage** (deep model max-input-year-per-val-sample ≤ 2014; LR lag features strictly < t and ≤ 2014 for val samples; assert in dataloader/pipeline confirmed firing at runtime; **no forward-filled home_sales value reaches either model** — feature-masking Option B applied as specified), honest reporting of decision-rule outcome (no hedging), Phase 0 vs Phase 1 framing block present byte-for-byte, calibration metrics defined correctly, no cherry-picked seeds, no silently-tweaked hyperparameters vs Phase 0, **val metrics broken out by label-source category (A native GHSL / B SAR-canonical / C interpolated) and the primary comparison metric uses only Category A (native GHSL val epochs 2020, 2025) — Category B (SAR-2026) is reported alongside as a soft data point but is not the decision-rule input; interpolated val years (Category C) must not be folded into the headline number or the decision-rule input**.
