# Task 024 — Multi-City Pretraining + Learnability Gate (early checkpoint, kill-switch)

**Phase:** 3 — Multi-city pretraining
**Effort:** ~3–4 days (pretraining run + held-out delta-IoU eval + report). This is the **early checkpoint before the full Phase 3 commitment** — it is deliberately scoped to answer one question cheaply, *before* any Paris fine-tuning work.
**Gates:** This is the Phase 3 go/no-go. PASS → write Task 025 (Paris fine-tuning). FAIL → fall back to Direction 2 (aggregate-area, Phase 3b) with finality.
**Dependencies:** Task 023 (corpus dual-approved). Reuses the delta-IoU eval + persistence-baseline + trivial-solution diagnostics from Tasks 018/019/020, and the CA architecture from Task 015.

---

## Goal

Answer one question, cheaply, before committing 1–2 weeks: **does a model pretrained on the multi-city growth corpus learn genuine spatial growth — i.e. score non-zero delta-IoU on held-out fast-growing cities, above the per-city persistence baseline?**

If yes → spatial forecasting is alive when given adequate signal; proceed to Task 025 (Paris fine-tuning). If delta-IoU ≈ 0 even on cities with 10×-Paris signal → spatial growth forecasting is dead even with adequate signal, and no amount of Paris fine-tuning will resurrect it; fall back to Direction 2 with finality.

This is the load-bearing kill-switch. **Do not proceed to Paris fine-tuning or any frontend work on the strength of an aggregate metric. The decision is read off the high-signal held-out-city delta-IoU table per the pre-specified rule below.**

A **second, separate question** runs alongside the kill-switch: **does the learned growth prior transfer to a low-signal Western city (Lyon) — the regime the actual deployment target (Paris) lives in?** Lyon is reported as a standalone diagnostic and does **NOT** enter the kill-switch go/no-go (see "Low-signal holdout diagnostic" and the Decision rule).

## Background

- Task 020: single-city Paris spatial forecasting dead at all resolutions (delta-IoU = 0.0000, 100m/500m/1km). Signal sparsity (~190 changed cells/window) is the cause.
- Task 021: the sparsity is Paris-specific. Warsaw/Bucharest/Kyiv carry ~10–12× the signal.
- Task 022: continuous/regression target closed (Paris continuous delta 0.48% « 5% threshold). Binary target genuinely captures growth.
- Phase 2.5 Case D: absolute-mask prediction has a trivial copy-lag-1 solution. **All future spatial work uses delta-target prediction** (predict `mask_t XOR mask_{t-5}`, i.e. the growth mask) — mandated standing decision.

Phase 3's thesis: pretrain where the signal is (fast cities), then transfer to Paris. This task tests the **necessary precondition** — that the signal is learnable at all — before paying for fine-tuning.

**Held-out set (per Task 023, architect revision 2026-06-03).** 6 held-out cities, two regimes:
- **High-signal (5):** Sofia, Bratislava, Kraków, Vilnius, Wrocław — all post-communist. These 5 drive the kill-switch.
- **Low-signal (1):** Lyon — mature Western, French peer to Paris. Separate diagnostic, NOT in the kill-switch.

(Kharkiv was removed from the prior design for a wartime-destruction confound and replaced by Wrocław. Kyiv remains in pretraining with a documented pre-2022-epochs caveat — pretraining dilutes the single-city anomaly.)

## Pre-Registered Prediction

*(Written before implementation. Cannot be adjusted post-hoc. Per the plan.md standing pre-registration SOP.)*

This is a genuine open question, not an analytically-determined one (unlike Tasks 019/020, where delta-IoU≈0 was derivable from prior metrics). Task 021 showed the *signal exists*; whether a model can *learn* it is the empirical unknown Phase 3 exists to resolve. The honest prior:

**Prediction (high-signal kill-switch headline):** A CA model pretrained on the ~35-city corpus with delta-target prediction will achieve **high-signal held-out cross-city mean delta-IoU in the range [0.05, 0.25]** — clearly above the persistence floor of 0.0 (delta-IoU of a copy-lag prediction is 0 by construction), but well short of the aggregate-IoU regime, because growth at 100m/5yr is spatially diffuse even in fast cities (Task 021 best-window urban_frac changes are real but the *spatial location* of new cells is only partially predictable from priors+history). A result ≥ 0.10 confirms the Phase 3 thesis cleanly; [0.05, 0.10) is a weak-but-real signal that still justifies fine-tuning; < 0.05 falsifies the thesis.

**Prediction (Lyon low-signal diagnostic):** Lyon's transfer delta-IoU will be **lower than the high-signal mean — likely in [0.0, 0.05]** — because Lyon is a mature, signal-sparse city like Paris. This is the expected, informative outcome: if the high-signal-5 pass but Lyon scores near zero, that is direct early evidence that the model transfers to high-signal cities but NOT to low-signal targets like Paris — which is exactly what Task 025 Paris fine-tuning then has to overcome. A Lyon score *above* 0.05 would be a stronger-than-expected positive (the prior transfers even to low-signal cities), which would raise confidence going into Task 025.

Two named failure modes to watch (the prediction is *against* both):
1. **Trivial copy (delta-IoU ≈ 0 with high aggregate IoU):** model copies lag-1, growth mask predicted empty → delta-IoU 0. This is the Phase 2.5 Case D attractor reappearing at multi-city scale. If it fires, the delta-target formulation did not escape the basin and Phase 3 is dead — this is exactly what the gate must catch.
2. **"Predict-everything-grows" (delta-recall ≈ 1, delta-precision ≈ delta-IoU):** the area-loss should prevent this; if it fires, the model found the opposite trivial attractor and the delta-IoU is not honest. Flagged via the standing trivial-solution diagnostics.

If the empirical high-signal held-out delta-IoU contradicts [0.05, 0.25] in either direction, that contradiction is itself the finding — a > 0.25 result is a stronger-than-expected positive (emphasise it), a < 0.05 result falsifies the thesis (route to Direction 2). Do not adjust the prediction after seeing results.

## Architecture and formulation

- **Architecture: Cellular Automaton with learnable transition rules (CA), from Task 015.** Rationale: Phase 2.5 Case D found all three architectures (polar+LSTM, U-Net+FiLM, CA) numerically identical on Paris; the Task 018 ranking rule breaks the tie toward CA for multi-city transfer (fewest parameters, best expected generalisation, locality prior matches "growth happens at the urban fringe"). If the developer finds CA training unstable on the larger corpus, U-Net+FiLM is the documented fallback — surface to architect before switching, do not silently swap.
- **Target: delta-target / growth-mask prediction (mandated by Phase 2.5 Case D).** The model predicts `growth_t = mask_t XOR mask_{t-5}` (or equivalently the gain mask `mask_t AND NOT mask_{t-5}`; developer chooses, but state which and be consistent — note urban *loss* is near-zero in GHSL so gain-mask vs XOR are nearly identical, and the gain-mask is the cleaner target). **Do NOT predict the absolute mask** — that has the trivial copy-lag-1 solution Case D discredited.
- **Inputs:** lag-of-mask `[mask_{t-5}, mask_{t-10}, mask_{t-15}]` (the clean-lag convention from Task 018, here on native-epoch spacing), plus the per-city growth conditioning the developer deems minimal. **No per-city static priors** (not in the corpus). DEGURBA may be added as a categorical input channel **only if Task 023 extracted it**; if it was skipped, train without it and note that DEGURBA was not used. Do not download DEGURBA now — its absence is not a blocker for the learnability question.
- **City embedding:** a small learnable per-city embedding (e.g. 8-dim) MAY condition the CA transition, per the plan.md Phase 3 note. Held-out transfer cities (all 6, including Lyon) have no trained embedding — at transfer eval, use the **mean pretraining-city embedding** (or zero vector; developer picks, documents, and this is the honest "unseen city" condition). Do not give held-out cities a fitted embedding — that would leak.
- **Standing universal fixes (apply, as in Phase 2.5):** no spatial augmentation, checkpoint by val-delta-IoU (NOT val_loss, NOT aggregate val_IoU — the metric that matters here is delta-IoU), monotonicity loss (MONO_WEIGHT=0.1), area-constraint loss (AREA_WEIGHT=0.5), SMOOTH_SIGMA=0.2. Seeds set at top of training cell; `torch.use_deterministic_algorithms(True)`.

## Evaluation-protocol gate (per plan.md standing SOP — must run before the experiment counts)

Before training the deep model, run the **LR oracle check** on the held-out transfer protocol: per-pixel LogisticRegression predicting the growth mask from the same clean-lag inputs (+ DEGURBA if present), trained on pretrain cities, evaluated on the held-out cities with delta-IoU. This validates that the held-out delta-IoU target is *learnable from the available features* before weeks of CA work. **The LR-oracle gate is evaluated on the 5 high-signal held-out cities** (the same set that drives the kill-switch); report Lyon's LR-oracle number too but route only on the high-signal mean.

- If **LR oracle high-signal held-out delta-IoU > 0** (meaningfully above 0, say ≥ 0.03): the target is learnable from features; the deep model is testing whether it can do better. Proceed.
- If **LR oracle high-signal held-out delta-IoU ≈ 0** to within noise: the growth location is *not* predictable from lag+DEGURBA features at all, even by the LR ceiling. The deep CA cannot beat a target that is unlearnable from its inputs. **This routes to Direction 2 immediately** — do not run the 3-seed CA sweep; report the LR-oracle finding and stop. This is the 30-second check that gates the multi-day run, exactly as the plan.md SOP prescribes.

LR is reported as a reference baseline alongside CA regardless of outcome.

## Method

### Training (pretraining run)
- Train on the **pretrain split only** (Task 023 corpus, ~35 cities, Paris and the 6 held-out cities excluded).
- Training samples: for each pretrain city, each native-epoch window `t-5 → t` (1980→…→2025, using interpolated frames for denser sampling as available), `(lag masks, growth_t)` pairs. Standardise/normalise per-city as needed for stability.
- 3 seeds. Pretrain each seed to convergence; checkpoint by held-out val-delta-IoU.
- Record per-epoch: train loss, area_loss magnitude (is the constraint engaging?), val delta-IoU on a held-out-from-pretrain validation slice.

### Held-out transfer evaluation (the gate + the diagnostic)
- Evaluate each trained seed on **all 6 held-out transfer cities** (5 high-signal: Sofia, Bratislava, Kraków, Vilnius, Wrocław; 1 low-signal: Lyon), which the model never saw.
- For each held-out city, evaluate on its high-signal post-1985 windows (use the city's best-window region per the Task 023 manifest; report all available post-1985 windows, headline = mean over them). For Lyon, report all post-1985 windows (its signal is low by design; report whatever windows exist).
- **Per-city persistence baseline:** `persistence_delta_iou = 0.0` by construction (predicting copy-lag = empty growth mask = zero overlap with actual growth). Assert explicitly. The model beats persistence iff its delta-IoU > 0 by a real margin. (This mirrors Tasks 018/019/020: persistence delta-IoU is identically 0; any non-zero model delta-IoU is genuine spatial growth skill.)
- Report at **100m and 1km** (per Task 020's `aggregate_to_blocks`, 10×10 pooling → 25×25). 1km is the CRISP-comparable scale and the more forgiving one; if signal exists anywhere it shows at 1km.
- **Two separate aggregates, reported distinctly:**
  - **High-signal cross-city mean delta-IoU** = mean over {Sofia, Bratislava, Kraków, Vilnius, Wrocław}. **This is the kill-switch headline.**
  - **Lyon delta-IoU** = a standalone number, reported separately as the low-signal diagnostic. **Never folded into the high-signal mean; never used in the kill-switch go/no-go.**

### Low-signal holdout diagnostic (Lyon) — interpretation, not a gate
Lyon answers a different question from the kill-switch: "does the prior transfer to a low-signal city like the deployment target?" Report its delta-IoU (100m + 1km, same trivial-solution diagnostics as every other city) and interpret as follows, **without letting it move the kill-switch decision:**
- **High-signal-5 PASS + Lyon also clears (≥ 0.05):** the prior transfers even to low-signal cities — strong positive going into Task 025 Paris fine-tuning. Note it.
- **High-signal-5 PASS + Lyon ≈ 0:** informative — the model works on high-signal cities but does not transfer to a low-signal target. This directly bears on whether Task 025 Paris fine-tuning will work (Paris is low-signal like Lyon). It is **NOT** a reason to kill the phase: Task 025 exists precisely to test whether fine-tuning on the target overcomes this. Proceed to Task 025 per the high-signal kill-switch, carrying an explicit "low-signal transfer is weak/absent pre-fine-tune" caveat.
- **High-signal-5 FAIL:** the phase is killed on the high-signal result regardless of Lyon (Lyon would be expected to fail too, and the kill-switch has already fired).

### Standing trivial-solution diagnostics (required, per plan.md SOP — non-negotiable)
For every (city, seed) eval — including Lyon — record:
- `delta_recall`, `delta_precision` separately (a model with delta-recall ≈ 1 and delta-precision ≈ delta-IoU has found "predict-everything-grows" — flag it).
- `pred_delta_N_blocks` vs `delta_N_blocks` (predicted growth area vs actual growth area).
- area_loss magnitude at convergence (did the constraint engage?).
- aggregate IoU (context only — will be ~1.0; high aggregate IoU is NOT evidence of growth skill here, per the plan.md persistence-copy override).

**Trivial-solution override (per plan.md):** if delta-IoU is non-zero but `delta_recall ≈ 1.0` (predict-everything attractor) OR the model's growth prediction is empty everywhere (`pred_delta_N_blocks ≈ 0`, copy-lag attractor), the result is not an honest pass regardless of the headline number. Document and treat as a non-pass. This override applies to the high-signal mean for the kill-switch; if it fires on the high-signal headline, the result is FAIL.

## Decision rule (pre-specified — the kill-switch)

Read off the **HIGH-SIGNAL cross-city mean delta-IoU on the 5 high-signal held-out transfer cities** (Sofia, Bratislava, Kraków, Vilnius, Wrocław), after trivial-solution exclusions, CA architecture, headline at 1km (100m reported as supporting context). **Lyon is NOT part of this mean and does not affect the tier.**

| Tier | Condition (HIGH-SIGNAL-5 mean) | Action |
|------|-----------|--------|
| **PASS — clear** | High-signal held-out cross-city mean delta-IoU ≥ 0.10, no trivial-solution flag | Phase 3 thesis confirmed. **Write Task 025 (Paris fine-tuning).** Adopt CA-delta as the Phase 3 architecture. Carry the Lyon diagnostic forward as the low-signal-transfer prior for Task 025. |
| **PASS — weak** | High-signal held-out cross-city mean delta-IoU ∈ [0.05, 0.10), no trivial-solution flag | Real but weak signal. Proceed to Task 025 with an explicit caveat that transfer is marginal; the Task 025 fine-tuning gate becomes the harder test. |
| **FAIL — dead** | High-signal held-out cross-city mean delta-IoU < 0.05, OR trivial-solution flag fires on the high-signal headline, OR LR-oracle gate (high-signal) routed to Direction 2 | Spatial growth forecasting is dead even with 10×-Paris signal. **Do NOT write Task 025. Fall back to Direction 2 (Phase 3b aggregate-area) with finality.** Update plan.md Phase 3 → skipped, Phase 3b → active. |

**Lyon never moves this table.** Lyon scoring low while the high-signal-5 pass is an *expected, informative* outcome (model works but does not transfer to low-signal targets pre-fine-tune), reported as a caveat — not a FAIL. Lyon scoring high is a bonus positive. The only place Lyon would matter for routing is if the architect, on seeing the Lyon diagnostic, chooses to weight expectations for Task 025 — but the Task 024 gate itself is read off the high-signal-5 mean only.

**The FAIL branch is a legitimate, complete outcome — not a failure to fix.** Per plan.md: "Negative results count." A clean "spatial forecasting is dead even with adequate signal, here is the delta-IoU table proving it" is a more valuable deliverable than a fine-tuned model that persistence-copies. Do not open a Task 024b to search for a better number — the question has been asked at the right level.

## Outputs

```
runs/phase-3-multicity/
├── learnability_report.md             — the gate decision (sections below)
├── learnability_summary.json          — all headline numbers, machine-readable
├── lr_oracle/                          — LR oracle held-out delta-IoU (the protocol gate)
│   └── metrics.json
├── pretrain/
│   └── ca/seeds/{0,1,2}/               — run_config.json, training_diagnostics.csv, checkpoint
└── holdout_transfer/
    └── ca/seeds/{0,1,2}/{city}/        — metrics.json per held-out city (100m + 1km, all diagnostics)
```

Checkpoints are gitignored. `learnability_report.md`, `learnability_summary.json`, and `run_config.json` files are tracked. `learnability_summary.json` must record the high-signal-5 mean and the Lyon number as **separate fields** (e.g. `highsignal_holdout_mean_delta_iou_1km` and `lyon_holdout_delta_iou_1km`), never combined.

### learnability_report.md required sections
1. **Pre-registered prediction** (verbatim, not edited after running) — both the high-signal headline prediction and the Lyon diagnostic prediction.
2. **LR-oracle protocol-gate result** — high-signal held-out delta-IoU for LR (the gated number); did it clear the proceed threshold or route to Direction 2? Lyon LR-oracle number reported alongside but not gating.
3. **Pretraining summary** — corpus used, cities, seeds, convergence, area_loss engagement.
4. **High-signal held-out transfer delta-IoU table** — per high-signal city (Sofia, Bratislava, Kraków, Vilnius, Wrocław), per seed, mean±std; high-signal cross-city mean; at 100m and 1km. **This is the kill-switch headline table.**
5. **Lyon low-signal diagnostic** — Lyon delta-IoU per seed, mean±std, 100m + 1km, with the same trivial-solution diagnostics. Reported **separately** from §4. State explicitly that Lyon is not in the kill-switch mean.
6. **Trivial-solution diagnostics** — delta_recall, delta_precision, pred vs actual growth area, per held-out city (all 6). Explicit statement of whether any attractor fired on the high-signal headline.
7. **Decision-rule outcome** — single sentence first (PASS-clear / PASS-weak / FAIL-dead, read off the high-signal-5 mean), then rationale. Then a separate sentence interpreting the Lyon diagnostic (transfers to low-signal / does not, and what that implies for Task 025).
8. **Comparison to pre-registered prediction** — high-signal mean in/out of [0.05, 0.25]? Lyon in/out of [0.0, 0.05]? Which named failure mode, if any, fired?
9. **Routing** — "Write Task 025 (with Lyon caveat X)" or "Fall back to Direction 2 (Phase 3b)".

## Acceptance criteria (binary, pass/fail)

**ML / correctness:**
1. Target is delta/growth-mask, NOT absolute mask. Confirm in code (the loss target is `mask_t XOR mask_{t-5}` or gain mask).
2. All 6 held-out transfer cities (Sofia, Bratislava, Kraków, Vilnius, Wrocław, Lyon) and Paris are **absent from the pretraining set**; Kharkiv is absent from all splits — assert against the Task 023 manifest splits at data-load time.
3. Held-out cities (all 6) receive the unseen-city embedding (mean/zero), NOT a fitted per-city embedding — confirm no embedding leak.
4. Persistence delta-IoU = 0.0 asserted at every held-out eval (copy-lag → empty growth → zero overlap).
5. LR-oracle protocol gate ran **before** the CA sweep and its routing was honoured; the gated LR-oracle number is the **high-signal-5 mean** (Lyon LR-oracle reported but not gating).
6. Standing trivial-solution diagnostics (delta_recall, delta_precision, pred/actual growth area, area_loss) recorded for every (city, seed) including Lyon; trivial-solution override applied to the high-signal headline if either attractor fired.
7. Checkpoint selection by val-delta-IoU, not val_loss or aggregate IoU.
8. 3 seeds; determinism (`torch.use_deterministic_algorithms(True)`, seeds at top); re-run of one seed reproduces metrics within float tolerance.
9. **The kill-switch decision is read off the high-signal-5 cross-city mean ONLY. Lyon is reported separately and does NOT enter the mean or the go/no-go.** `learnability_summary.json` stores the two as separate fields. Decision-rule outcome stated as a single sentence per the pre-specified table; pre-registered prediction (both parts) present and not edited after running.

**Data-validator invariants:**
10. Corpus arrays loaded match Task 023 SHA-256s (no silent corpus drift).
11. Split membership at train time matches `corpus_manifest.json` exactly; no held-out (any of 6)/finetune city in the train loader; Kharkiv in no split.
12. delta-mask / growth-mask construction is the XOR/gain method from Tasks 018–021 (reproduces the same growth-cell counts on a spot-checked city/window vs Task 023 manifest).
13. 1km aggregation uses Task 020's `aggregate_to_blocks` (10×10, 250×250 crop, majority ≥ 0.5) applied identically to label, lag, and prediction.
14. `learnability_summary.json` consistent with the per-city metrics.json files and with the report's headline table; high-signal mean and Lyon stored as distinct fields.

Both @ml-reviewer and @data-validator must approve before completion.

## What NOT to do

- Do NOT fine-tune on Paris in this task. Paris fine-tuning is Task 025 and is gated on this task passing. Bundling them defeats the early-checkpoint discipline — the whole point is to spend 3–4 days, not 1–2 weeks, before knowing if the thesis holds.
- Do NOT fold Lyon into the high-signal cross-city mean or let it move the kill-switch tier. It is a separate diagnostic with a different transfer question.
- Do NOT kill the phase because Lyon scores low — that is the expected low-signal outcome and is informative for Task 025, not a stop condition.
- Do NOT predict the absolute mask (Case D trivial solution). Delta/growth target only.
- Do NOT give held-out cities a fitted embedding or any pretraining exposure.
- Do NOT route on aggregate IoU. It will be ~1.0 and is meaningless here (persistence-copy override, plan.md). Route on high-signal held-out delta-IoU.
- Do NOT skip the LR-oracle protocol gate. It is a plan.md standing requirement and gates the multi-day run.
- Do NOT cite a non-zero delta-IoU as a pass if a trivial-solution attractor fired on the high-signal headline.
- Do NOT open a follow-up search task if the result is FAIL — Direction 2 is the honest, pre-agreed fallback.
- Do NOT download new data (DEGURBA, priors). Train with what Task 023 produced.

## Reviewers

**@ml-reviewer:** (a) delta/growth target, not absolute mask; (b) all 6 held-out + Paris absent from pretrain, Kharkiv in no split; (c) no embedding leak for held-out cities (all 6); (d) persistence delta-IoU = 0.0 asserted; (e) LR-oracle protocol gate ran before the sweep on the high-signal-5 and routing honoured; (f) trivial-solution diagnostics recorded for all 6 and override applied to high-signal headline; (g) checkpoint by val-delta-IoU; (h) 3 seeds + determinism + re-run reproducibility; (i) **kill-switch decision read off the high-signal-5 mean only, Lyon reported separately and excluded from the mean and the go/no-go** — confirm in code and report; (j) decision rule applied per the pre-specified table without hedging; (k) pre-registered prediction (both parts) present, unedited.

**@data-validator:** (a) corpus arrays match Task 023 hashes; (b) train-loader split matches manifest, no leakage of any held-out (6)/finetune city, Kharkiv in no split; (c) growth-mask construction matches Tasks 018–021 method; (d) 1km aggregation identical to Task 020 across label/lag/pred; (e) `learnability_summary.json` internally consistent, matches report, and stores high-signal mean and Lyon as separate fields; (f) run_config.json records architecture, target type, splits, embedding policy, seed per run.

## Handoff

When `runs/phase-3-multicity/learnability_report.md` is complete, report to @architect as a single sentence (high-signal headline) plus the Lyon diagnostic:

> "High-signal held-out cross-city mean delta-IoU (1km) = [X] for CA-delta, [no/which] trivial-solution flag; Lyon (low-signal, separate) = [Z]; routes to [Task 025 / Direction 2]."

Attach the §4 high-signal transfer delta-IoU table, the §5 Lyon diagnostic, and the §6 trivial-solution diagnostics. The architect makes the Task 025-vs-Direction-2 call from the high-signal numbers, informed by the Lyon diagnostic.
