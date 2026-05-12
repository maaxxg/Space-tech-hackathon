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
- Deep model Cat-A IoU ≥ 0.952, i.e., Phase 1 baseline + 0.200 absolute improvement
- See decision rule below for routing and threshold rationale.

**Threshold rationale (important):** The 0.952 threshold is anchored on the Phase 1 baseline (0.752) plus a meaningful absolute improvement (0.200), not on LR=1.000 minus a tolerance. LR=1.000 is a measurement artefact of the GHSL interpolation scheme (documented in `runs/phase-1-realdata/results.md`, Section 4 caveat). Using LR=1.000 as the ceiling would treat an artefact as a target. The phase-2 thresholds are:

- **0.952** = Phase 1 baseline + 0.200 (substantial improvement, lag-of-mask is fully helping)
- **0.820** = Phase 1 baseline + 0.067, rounded (derived as baseline + ⅓ × substantial threshold: 0.752 + 0.200/3 ≈ 0.819). Interpretation: "perceptible but not substantial." The one-third rule is a judgment call for a first pass — not physically motivated. Adjust if Phase 2 results land near the boundary and the call feels arbitrary.
- **0.752** = Phase 1 baseline (no improvement)

If Phase 2 IoU falls *below* 0.752, this is not automatically a regression — see the "IoU may decrease while model improves" note below.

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

**Teacher-forcing scope note (must appear prominently in results.md):** Val IoU measures step-by-step prediction quality when the model is given the actual prior-year urban mask as a lag input — not a free-running autoregressive rollout where errors compound. This is the standard evaluation protocol and is apples-to-apples with LR-A (which also uses actual masks as lag features). It does *not* measure long-horizon forecast quality. Autoregressive multi-year rollout evaluation is Phase 4 territory. Any reader encountering these Phase 2 val IoU numbers should understand they represent single-step prediction with perfect lag inputs, not the forecast accuracy users will experience on the frontend.

---

## Required Outputs

### `runs/phase-2-fixes/results.md`

Same structure as `runs/phase-1-realdata/results.md`. Sections:

1. **Framing** — Phase 1 vs Phase 2 comparison framing: same dataset, same split, same seeds. "Direct comparison is valid." Include the teacher-forcing scope note verbatim (see Protocol section above).

2. **Run Configuration** — all fixes applied, window size, feature dimensions, lag channels, checkpoint criterion.

3. **Headline Comparison Table** — deep model (5 seeds), LR-A (copied from Phase 1), Persistence (copied from Phase 1). Repeat the LR=1.000 interpolation-artefact caveat pointer (don't re-explain, just link to Phase 1 results.md Section 4).

4. **Phase 1 → Phase 2 delta table** — explicit side-by-side:

   | Metric | Phase 1 | Phase 2 | Delta |
   |--------|---------|---------|-------|
   | Deep Cat-A IoU | 0.752 | (result) | (result − 0.752) |
   | Deep Cat-A F1 | 0.859 | (result) | ... |
   | Deep ECE | 0.122 | (result) | ... |
   | Deep Brier | 0.176 | (result) | ... |
   | Deep mean recall (all val years) | ≈ 1.000 | (result) | ... |
   | Deep mean precision (all val years) | ≈ 0.752 | (result) | ... |
   | area_loss at convergence (mean) | N/A | (result) | — |

   > **IoU-may-decrease note (required in this section):** Phase 2 forces the model away from the trivial high-recall solution via the area-constraint and monotonicity losses. It is possible that Cat-A IoU is *lower* in Phase 2 than Phase 1 (e.g., 0.73) while the model is demonstrably improved: recall drops from 1.0 to 0.85, precision rises from 0.75 to 0.86, and area_loss was non-trivial during training. A lower IoU with lower recall + higher precision does not indicate regression — it indicates the trivial basin was escaped. Report the delta table with this framing. Do not state "Phase 2 performed worse" based on IoU alone without this context.

5. **Per-year breakdown** — same as Task 010 per-year table, with columns for deep Phase 1, deep Phase 2, LR-A:

   | Year | Cat | Deep P1 IoU | Deep P2 IoU | Delta | LR-A IoU | Persistence IoU |
   |------|-----|------------|------------|-------|----------|----------------|
   | 2015 | A   | 0.750 | (result) | ... | 1.000 | 1.000 |
   | ...  | ... | ... | ... | ... | ... | ... |
   | 2026 | B   | 0.309 | (result) | ... | 0.316 | 0.316 |

6. **Per-native-epoch breakdown (new)** — compare deep model to LR on native GHSL epochs only (1980, 1985, …, 2025 from train set, and 2015, 2020, 2025 from val set). This measures whether the deep model wins on any single native epoch. Note: 1975–2014 native epochs are in the train set (not val), so this table uses train-set performance as a diagnostic only — not for the decision rule.

   | Native epoch | Set | Deep P2 IoU | LR-A IoU | Deep wins? |
   |-------------|-----|------------|---------|-----------|
   | 2015 | val | (result) | 1.000 | Y/N |
   | 2020 | val | (result) | 1.000 | Y/N |
   | 2025 | val | (result) | 1.000 | Y/N |

7. **2026 SAR-canonical alone (new)** — the cleanest LR vs deep comparison. LR=1.000 on Category A is an interpolation artefact; LR=0.316 on 2026 is not. Compare:

   | Model | 2026 IoU | 2026 Recall | 2026 Precision | Notes |
   |-------|---------|------------|---------------|-------|
   | Deep Phase 1 | 0.309 | ≈ 1.000 | ≈ 0.309 | trivial solution |
   | Deep Phase 2 | (result) | (result) | (result) | |
   | LR-A Phase 1 | 0.316 | — | — | reference (copied) |
   | Persistence Phase 1 | 0.316 | — | — | reference (copied) |

   2026 is the cleanest signal but also noisy (geo-alignment IoU 0.24–0.32 per Task 007). Treat it as directional, not definitive. Map the result to the three evidence bands described in the Case 2 decision rule: ≥ LR + 0.15 (strong), LR + 0.05 to LR + 0.15 (suggestive), or < LR (architectural gap). Surface the band label in the table caption.

8. **Training dynamics summary** — from Task 012 diagnostic CSVs: did area_loss fire (non-trivially)? At what epoch did recall start dropping? Plot if possible. Written prose description is sufficient.

9. **Seed diversity** — across-seed pixel std and Cat-A IoU std.

10. **Decision-rule outcome** — explicit statement; see below.

### `runs/phase-2-fixes/aggregate_summary.json`

Same schema as `runs/phase-1-realdata/aggregate_summary.json`. Must include the Phase 1 deep model numbers for direct comparison, clearly keyed as `"phase_1_deep"` and the new numbers as `"deep"`.

### `runs/phase-2-fixes/meta.json`

Same schema as `runs/phase-1-realdata/meta.json`. Record: which fixes are applied, lag_of_mask config, checkpoint_criterion, all new hyperparameters (MONO_WEIGHT, AREA_WEIGHT, SMOOTH_SIGMA, unidirectional flag).

### `runs/phase-2-fixes/seeds/{0..4}/metrics.json`

Per-seed per-year metrics, same schema as Phase 1.

---

## Decision Rule

The headline metric is **aggregate Cat-A IoU** (2015, 2020, 2025). The per-native-epoch table and 2026-alone table are supporting evidence for the architect's decision in the middle band (Case 2). They do not override the headline.

**Threshold rationale recap:** 0.952 = Phase 1 baseline (0.752) + 0.200 absolute. 0.820 = Phase 1 baseline + 0.068. Neither is derived from LR=1.000, which is a measurement artefact.

---

**Case 1 — Substantial gap closed (Cat-A IoU ≥ 0.952 = baseline + 0.200):**
> Lag-of-mask + structural fixes deliver ≥ 0.200 absolute IoU improvement. The architecture can exploit the lag signal when given it. Skip Phase 2.5. Proceed to Phase 3.
>
> Supporting evidence to confirm: recall < 0.990 (trivial basin exited), 2026 IoU ≥ 0.316 (LR-reference on non-artefact year), area_loss non-trivial during training.

Update `plan.md`: mark Phase 2 `[x]`, set Phase 2.5 to `[—]` (skipped), note result.

---

**Case 2 — Partial improvement (0.820 ≤ Cat-A IoU < 0.952 = baseline + 0.068 to + 0.200):**
> Gap narrowed but under-performed the 0.200 target. The remaining gap could be architectural (Phase 2.5 warranted) or data-limited (Phase 3 pretraining more valuable). Architect decides.
>
> **2026 evidence bands** (directional, not definitive — 2026 geo-alignment uncertainty acknowledged per Task 007 IoU 0.24–0.32 finding):
>
> | Deep Phase 2 — LR-A on 2026 | Interpretation | Suggested routing |
> |-----------------------------|---------------|------------------|
> | Deep 2026 IoU ≥ LR + 0.15 (i.e., ≥ 0.466) | Strong: model learned something LR didn't on the clean year | Proceed to Phase 3 |
> | Deep 2026 IoU in [LR + 0.05, LR + 0.15) (i.e., [0.366, 0.466)) | Suggestive but within geo-alignment noise; weigh other signals | Architect judgment |
> | Deep 2026 IoU < LR (i.e., < 0.316) | Architectural gap is real on the clean year | Phase 2.5 warranted |
>
> (LR-A 2026 IoU = 0.316 from Phase 1.)
>
> Additional signals for the architect decision:
> - **Recall**: if still ≈ 1.0 after all fixes, trivial basin not exited → Phase 2.5 before Phase 3.
> - **Per-native-epoch**: if deep model wins on any individual native val epoch (2015, 2020, 2025) against LR's own individual-year number, architecture is learning something real.
> - **area_loss engagement**: if area_loss stayed near zero throughout training, the loss term never pushed the model; architectural issue.

Update `plan.md`: mark Phase 2 `[x]`, add explicit "ARCHITECT ROUTING DECISION NEEDED" block. Fill in: Cat-A IoU result, 2026 IoU result mapped to the three bands above, recall at convergence, area_loss engagement verdict.

---

**Case 3 — Minimal improvement (Cat-A IoU < 0.820 = baseline + 0.068), recall dropped:**
> Lag-of-mask improved the model direction but not enough. Remaining gap is likely architectural. Phase 2.5 is the next gate before Phase 3.

Update `plan.md`: mark Phase 2 `[x]`, Phase 2.5 stays `[ ]`, document finding.

---

**Case 4 — No improvement or regression (Cat-A IoU ≤ 0.752 = Phase 1 baseline):**
> Two sub-cases:
> - **Recall still ≈ 1.0:** trivial basin not exited. All losses failed to break the attractor. Phase 2.5 mandatory.
> - **Recall dropped but IoU dropped:** model left trivial basin but learned something wrong. Inspect 2026 separately. Surface as a finding; Phase 2.5 mandatory.

In either sub-case: report which sub-case applies, what recall did, and what 2026 IoU did. Do not summarise as "Phase 2 failed" without this detail.

Update `plan.md`: mark Phase 2 `[x]`, Phase 2.5 stays `[ ]`.

---

In all cases, the decision-rule outcome must be a single clearly labelled paragraph in `results.md` Section 10, starting with one of: **CASE 1 —**, **CASE 2 —**, **CASE 3 —**, or **CASE 4 —**.

---

## Acceptance Criteria

1. 5 seeds complete (0–4), each with `metrics.json` under `runs/phase-2-fixes/seeds/{seed}/`.
2. `runs/phase-2-fixes/aggregate_summary.json` contains `"deep"` (Phase 2) and `"phase_1_deep"` (Phase 1 copied) keys.
3. `runs/phase-2-fixes/results.md` includes all 10 required sections:
   - Teacher-forcing scope note in Section 1 or 2
   - IoU-may-decrease caveat in the delta table section
   - Per-native-epoch breakdown table (val epochs 2015, 2020, 2025)
   - 2026 SAR-canonical standalone table (deep Phase 1, deep Phase 2, LR-A, Persistence)
   - Training dynamics summary (area_loss firing, recall trajectory)
   - Decision-rule outcome as CASE 1/2/3/4 with supporting evidence
4. `runs/phase-2-fixes/meta.json` present with all Phase 2 hyperparameters recorded.
5. Decision-rule outcome labelled as exactly one of CASE 1, CASE 2, CASE 3, or CASE 4.
6. `plan.md` updated: Phase 2 marked `[x]`, Phase 2.5 routing stated, Phase 2 outcome block written.
7. LR-A and Persistence numbers are copied from Phase 1, not re-run. @ml-reviewer spot-checks against `runs/phase-1-realdata/aggregate_summary.json`.
8. Per-epoch training diagnostics CSV and per-val-year diagnostics JSON present for all 5 seeds (from Task 012, carried forward).
9. @ml-reviewer and @data-validator both approve before @developer reports completion.

---

## What NOT to do

- Do not re-run LR or Persistence baselines — they haven't changed and retrained copies introduce unnecessary variance from any implementation drift.
- Do not cherry-pick seeds. All 5 seeds must be reported; no dropping seeds that show lower IoU.
- Do not modify `runs/phase-1-realdata/` in any way.
- Do not manually edit metric numbers in any JSON — all numbers come directly from the evaluation script.
- Do not conflate "recall dropped" with "model improved" — report both IoU and recall side-by-side so the improvement mechanism is clear.
