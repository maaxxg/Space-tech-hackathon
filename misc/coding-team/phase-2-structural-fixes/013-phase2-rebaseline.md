# Task 013 — Phase 2 Re-Baseline

**Phase:** 2 — Structural fixes (gate check)  
**Priority:** Gate. This task determines whether Phase 2.5 (architecture comparison) runs or is skipped.  
**Depends on:** Task 012 approved (all structural fixes landed, 5-seed run done)  
**Blocks:** Either Phase 2.5 or Phase 3, depending on decision rule outcome  
**Agents:** @developer produces outputs; @ml-reviewer and @data-validator review in parallel

---

## Objective

Produce the canonical Phase 2 re-baseline report: same protocol as Task 010 (Phase 1 re-baseline), same Cat-A native epochs (2015, 2020, 2025), same 5 seeds, same val split. Compare directly to Phase 1 results. Apply the decision rule to determine whether Phase 2.5 runs.

---

## Context

**Phase 1 baseline (from Task 010):**
- Deep model Cat-A IoU: 0.752 ± 0.000 (actual std = 0.000413)
- LR-A Cat-A IoU: 1.000 ± 0.000
- Gap: 0.248 absolute
- Deep model recall ≈ 1.0 for all val years (high-recall trivial solution)

**Target for Phase 2 completion:**
- Deep model Cat-A IoU ≥ 0.952 (closes ≥ 0.20 of the 0.248 gap)
- See decision rule below for routing.

The LR-A baseline does **not** change in Phase 2 — do not retrain it. LR-A numbers from Phase 1 are the reference.

---

## Protocol

**Identical to Task 010 except:**
- Model includes lag-of-mask inputs (Task 011) and all 5 structural fixes (Task 012)
- Output goes to `runs/phase-2-fixes/` (not `runs/phase-1-realdata/`)
- The LR and persistence numbers are copied from Phase 1 (not re-run)

Specifically:

- **Seeds:** 0, 1, 2, 3, 4
- **Train years:** 1975–2014 (indices 0–39, 40 years)
- **Val years:** 2015–2026 (indices 40–51, 12 years)
- **Category A:** {2015, 2020, 2025} — primary metric
- **Category B:** {2026} — SAR, soft data point
- **Category C:** {2016–2019, 2021–2024} — interpolated, reported but not primary
- **Primary metric:** Cat-A IoU mean ± std across 5 seeds
- **Calibration:** ECE and Brier on the deep model
- **Temporal boundary:** autoregressive, same assert as Task 010 (max_input_year < prediction_year)
- **Lag masks at val time:** teacher-forcing (actual masks), same as Task 011

---

## Required Outputs

### `runs/phase-2-fixes/results.md`

Same structure as `runs/phase-1-realdata/results.md`. Sections:

1. **Framing** — Phase 1 vs Phase 2 comparison framing: same dataset, same split, same seeds. "Direct comparison is valid."
2. **Run Configuration** — all fixes applied, window size, feature dimensions, lag channels, checkpoint criterion.
3. **Headline Comparison Table** — deep model (5 seeds), LR-A (copied from Phase 1), Persistence (copied from Phase 1).
4. **Phase 1 → Phase 2 delta table** — explicit side-by-side:

   | Metric | Phase 1 | Phase 2 | Delta |
   |--------|---------|---------|-------|
   | Deep Cat-A IoU | 0.752 | (result) | (result - 0.752) |
   | Deep Cat-A F1 | 0.859 | (result) | ... |
   | Deep ECE | 0.122 | (result) | ... |
   | Deep Brier | 0.176 | (result) | ... |
   | Deep mean recall (val) | ≈ 1.000 | (result) | ... |

5. **Per-year breakdown** — same as Task 010 per-year table.
6. **Seed diversity** — across-seed pixel std and Cat-A IoU std.
7. **Decision-rule outcome** — explicit statement; see below.

### `runs/phase-2-fixes/aggregate_summary.json`

Same schema as `runs/phase-1-realdata/aggregate_summary.json`. Must include the Phase 1 deep model numbers for direct comparison, clearly keyed as `"phase_1_deep"` and the new numbers as `"deep"`.

### `runs/phase-2-fixes/meta.json`

Same schema as `runs/phase-1-realdata/meta.json`. Record: which fixes are applied, lag_of_mask config, checkpoint_criterion, all new hyperparameters (MONO_WEIGHT, AREA_WEIGHT, SMOOTH_SIGMA, unidirectional flag).

### `runs/phase-2-fixes/seeds/{0..4}/metrics.json`

Per-seed per-year metrics, same schema as Phase 1.

---

## Decision Rule

After Phase 2 deep model Cat-A IoU is known:

**Case 1 — Gap closed (IoU ≥ 0.952):**
> Lag-of-mask + structural fixes closed ≥ 0.20 of the LR gap. Architecture is working with correct inputs. Skip Phase 2.5. Proceed to Phase 3 (multi-city pretraining).

Update `plan.md`: mark Phase 2 `[x]`, set Phase 2.5 status to `[—]` (skipped), note the result.

**Case 2 — Partial improvement (0.820 ≤ IoU < 0.952):**
> Gap narrowed substantially but not to the ≥ 0.952 threshold. The remaining gap is partially architectural and partially other factors. Architect decides whether to proceed to Phase 2.5 or Phase 3 with the current model.

Update `plan.md`: mark Phase 2 `[x]`, add a note asking architect for Phase 2.5 / Phase 3 routing decision.

**Case 3 — Minimal improvement (IoU < 0.820, change < 0.07):**
> Lag-of-mask did not substantially help the deep model exploit the lag signal. This is a strong signal that the architecture cannot learn from this input even when given it. Phase 2.5 is mandatory before Phase 3.

Update `plan.md`: mark Phase 2 `[x]`, Phase 2.5 status stays `[ ]`, document the finding.

**Case 4 — Recall still ≈ 1.0 after all fixes:**
> The model has not broken out of the high-recall trivial solution. This is an architectural failure. Surface as a blocker. Phase 2.5 runs immediately.

In all cases, document the outcome honestly in `results.md` Section 7 (Decision-Rule Outcome) and update `plan.md`.

---

## Acceptance Criteria

1. 5 seeds complete (0–4), each with `metrics.json` under `runs/phase-2-fixes/seeds/{seed}/`.
2. `runs/phase-2-fixes/aggregate_summary.json` contains `"deep"` (Phase 2) and `"phase_1_deep"` (Phase 1 copied) keys.
3. `runs/phase-2-fixes/results.md` includes: Phase 1 → Phase 2 delta table, per-year breakdown, seed diversity note, explicit decision-rule outcome statement.
4. `runs/phase-2-fixes/meta.json` present with all Phase 2 hyperparameters recorded.
5. Decision-rule outcome is unambiguous: one of the four cases above, stated plainly in `results.md`.
6. `plan.md` updated: Phase 2 marked `[x]`, Phase 2.5 routing stated, Phase 2 outcome block written.
7. LR-A numbers are copied from Phase 1, not re-run. ML-reviewer verifies they match `runs/phase-1-realdata/aggregate_summary.json`.
8. @ml-reviewer and @data-validator both approve before @developer reports completion.

---

## What NOT to do

- Do not re-run LR or Persistence baselines — they haven't changed and retrained copies introduce unnecessary variance from any implementation drift.
- Do not cherry-pick seeds. All 5 seeds must be reported; no dropping seeds that show lower IoU.
- Do not modify `runs/phase-1-realdata/` in any way.
- Do not manually edit metric numbers in any JSON — all numbers come directly from the evaluation script.
- Do not conflate "recall dropped" with "model improved" — report both IoU and recall side-by-side so the improvement mechanism is clear.
