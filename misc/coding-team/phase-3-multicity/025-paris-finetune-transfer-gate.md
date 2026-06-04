# Task 025 — Paris Fine-Tuning + Transfer Gate

**Phase:** 3 — Multi-city pretraining
**Effort:** ~2–3 days.
**Status:** **GATED on Task 024 = PASS (clear or weak).** Do NOT hand this to @developer until Task 024's learnability gate passes. If Task 024 = FAIL, this task is never run; the project goes to Direction 2 (Phase 3b). The architect will confirm the gate before releasing this brief.
**Gates:** PASS → Phase 3 complete, adopt pretrained+fine-tuned model as the new Paris baseline, proceed to Phase 4/6. FAIL → pretraining did not transfer to Paris; document, and route per the rule below (Direction 2 fallback for the *spatial* deliverable).
**Dependencies:** Task 024 (PASS), Task 023 corpus (Paris extracted as `finetune_target`). Reuses the delta-IoU eval, persistence baseline, and trivial-solution diagnostics from Tasks 018–020/024.

---

## Goal

Test whether multi-city pretraining transfers to Paris: does fine-tuning the Task 024 pretrained CA-delta model on Paris beat the **single-city Paris baseline** on Paris held-out delta-IoU? The single-city baseline is the Task 020 result (single-city Paris spatial forecasting: delta-IoU = 0.0000 at all resolutions). Any positive Paris delta-IoU after pretraining+fine-tuning is, by definition, a transfer win over that floor — but the bar is set honestly below.

## Background

Task 024 established that the pretrained model learns growth on held-out *fast* cities (the high-signal-5 kill-switch). The open question this task answers: does that learned growth prior help on *Paris*, which is mature and signal-sparse (Task 020: spatial forecasting dead single-city)? The Phase 3 thesis is that the pretrained prior lets Paris punch above its own meagre signal. This is the test of that thesis on the actual target city.

**Lyon prior (from Task 024).** Task 024 reports a Lyon (low-signal, mature Western) held-out diagnostic — the closest pre-fine-tune analog to Paris. Its number sets an honest expectation for the **no-fine-tune transfer baseline** here: Lyon's Task 024 delta-IoU is what "pretrained prior applied to a low-signal city, no fine-tuning" looks like. Paris's no-fine-tune number (baseline 3 below) should land in a similar regime; fine-tuning's job is to lift Paris above that. If Task 024 showed Lyon ≈ 0 (prior does not transfer to low-signal cities pre-fine-tune), the burden on Paris fine-tuning is correspondingly higher — carry that caveat in.

## Pre-Registered Prediction

*(Written before implementation. Cannot be adjusted post-hoc.)*

Paris single-city delta-IoU was conclusively 0.0000 (Task 020, all resolutions). The pretrained prior could plausibly lift this above zero if Paris's ~190 changed cells/window fall in spatial regions the model learned to recognise as "growth-prone" from fast cities (urban fringe, transport corridors). But Paris's signal is intrinsically tiny and partly stochastic (infill, not directional expansion), so transfer is expected to be modest.

**Prediction:** Paris held-out delta-IoU after pretrain+fine-tune will be in **[0.02, 0.12]** at 1km — strictly above the single-city 0.0 floor (confirming transfer occurred) but well below the high-signal held-out fast-city numbers from Task 024 (Paris is harder than the fast cities it learned from, and is in the same low-signal regime as Lyon). The likely outcome is a small-but-real positive: enough to say "pretraining transfers to Paris," not enough to claim Paris is now well-forecast.

Named failure mode (prediction is *against* it): **no transfer** — Paris delta-IoU ≈ 0 even after fine-tuning, indistinguishable from the single-city floor and from persistence. If this fires, the fast-city prior does not generalise to Paris's densification regime; Phase 3 produced a model that works on fast cities but not the target. Per the routing rule, this sends the *Paris spatial* deliverable to Direction 2 while preserving the Task 024 fast-city result as a documented positive. (A Task 024 Lyon ≈ 0 result raises the prior probability of this failure mode — note it, but do not adjust the [0.02, 0.12] prediction post-hoc.)

If the result contradicts [0.02, 0.12] in either direction, the contradiction is the finding (a > 0.12 result is stronger-than-expected transfer; a ≈ 0 result is no transfer). Do not adjust the prediction post-hoc.

## Method

### Baselines (the comparison set)
1. **Single-city Paris floor:** Task 020 delta-IoU = 0.0000 (all resolutions). The headline transfer claim is "fine-tuned model delta-IoU > this floor by a real margin."
2. **Persistence:** delta-IoU = 0.0 by construction (copy-lag → empty growth mask). Assert.
3. **No-fine-tune transfer:** the Task 024 pretrained model applied to Paris *without* fine-tuning (Paris embedding = mean/zero unseen-city embedding). Reported to separate "pretraining alone helps Paris" from "fine-tuning helps." This isolates the transfer source. **Compare this number to Task 024's Lyon diagnostic** — both are "prior applied to a low-signal city, no fine-tuning"; they should be in the same regime, and a large divergence is itself worth a sentence.
4. **LR oracle (protocol gate, per plan.md SOP):** per-pixel LR on Paris growth mask with the same clean-lag inputs. Confirms the Paris growth target is learnable-in-principle from features before interpreting the deep result. If LR-oracle Paris delta-IoU ≈ 0, the Paris growth location is unlearnable from features and a non-zero deep result must be scrutinised as a possible artefact.

### Fine-tuning
- Start from a Task 024 pretrained CA-delta checkpoint (one per seed, 3 seeds).
- Fine-tune on Paris (corpus EPSG:3035 Paris extraction, `finetune_target`) using the **clean-lag, leakage-guarded fold structure from Task 018** adapted to delta-target: hold out a native epoch, exclude its derived interpolated years, use clean native-epoch lags at val time. Run the **three Task-018 folds (holdout 2015 / 2020 / 2025)** so the Paris transfer estimate is cross-validated, not a single noisy number. Fold C (2025) carries the documented projection-artefact caveat (Task 020) — down-weight it.
- Standing universal fixes (no spatial aug, checkpoint by val-delta-IoU, mono 0.1, area 0.5, smooth 0.2, seeds + determinism), identical to Task 024.

### Evaluation (the gate)
- Paris held-out delta-IoU per fold, per seed, mean±std, cross-fold mean, at 100m and 1km (Task 020 `aggregate_to_blocks`). Headline at 1km.
- Standing trivial-solution diagnostics (delta_recall, delta_precision, pred vs actual growth area, area_loss) per fold/seed — same non-negotiable requirement as Task 024. Persistence-copy override and predict-everything override both apply.

## Decision rule (pre-specified)

Read off the **Paris cross-fold mean delta-IoU** (1km headline, 100m context), CA-delta, after trivial-solution exclusions, Folds A/B load-bearing (Fold C down-weighted):

| Tier | Condition | Action |
|------|-----------|--------|
| **PASS — transfer confirmed** | Paris cross-fold mean delta-IoU ≥ 0.05 above the single-city floor (i.e. ≥ 0.05), no trivial-solution flag, and fine-tuned > no-fine-tune | Phase 3 spatial deliverable succeeds. Adopt pretrained+fine-tuned CA-delta as the new Paris spatial baseline. Proceed to Phase 4/6 with a spatial forecast. |
| **PASS — marginal** | Paris cross-fold mean delta-IoU ∈ (0.0 + noise, 0.05), no trivial-solution flag | Transfer is real but small. Document honestly. Architect decides whether the spatial map is worth shipping in the frontend vs leading with the aggregate trajectory (Direction 2) + CRISP overlay and showing the weak spatial map as secondary. |
| **FAIL — no transfer** | Paris delta-IoU ≈ 0 (indistinguishable from single-city floor / persistence), OR trivial-solution flag fires | Pretraining does not transfer to Paris. The Task 024 fast-city result stands as a documented finding ("we can forecast fast-growing cities, not mature Paris"). The **Paris spatial deliverable falls back to Direction 2 (Phase 3b aggregate-area)** for the frontend; the fast-city model is reported in the project writeup, not shipped as a Paris forecast. |

Per plan.md persistence-copy override: a high aggregate Paris IoU (≈ 1.0, guaranteed) is NOT evidence of transfer. The routing is on delta-IoU only.

**All three tiers are honest, complete outcomes.** A FAIL here is not wasted work — "multi-city pretraining learns fast-city growth but does not transfer to mature Paris" is a precise, defensible scientific finding and a strong differentiator in the project writeup (it shows the project knows exactly what its model can and cannot do). The Task 024 Lyon diagnostic strengthens this story: if Lyon (low-signal) also failed to transfer pre-fine-tune, the FAIL here is a coherent "low-signal transfer is the hard wall," not a Paris-specific surprise.

## Outputs

```
runs/phase-3-multicity/
├── paris_finetune_report.md           — the transfer-gate decision (sections below)
├── paris_finetune_summary.json
├── lr_oracle_paris/metrics.json       — Paris LR-oracle protocol gate
├── no_finetune_transfer/ca/seeds/{0,1,2}/   — pretrained model on Paris, no FT (transfer-source isolation)
└── finetune/ca/seeds/{0,1,2}/fold_{A,B,C}/  — fine-tuned metrics.json per fold (100m+1km, diagnostics)
```

### paris_finetune_report.md required sections
1. **Pre-registered prediction** (verbatim, unedited).
2. **LR-oracle Paris protocol-gate result.**
3. **Baseline panel** — single-city floor (Task 020 = 0.0), persistence (= 0.0), no-fine-tune transfer, Task 024 Lyon diagnostic (the low-signal pre-FT analog), LR oracle.
4. **Paris fine-tuned delta-IoU table** — per fold, per seed, mean±std, cross-fold mean, 100m + 1km. Headline.
5. **Transfer attribution** — fine-tuned vs no-fine-tune: how much of any gain is pretraining alone vs fine-tuning. Cross-reference the Task 024 Lyon number (does Paris no-FT match Lyon's low-signal regime?).
6. **Trivial-solution diagnostics** — per fold/seed; explicit statement of whether any attractor fired.
7. **Decision-rule outcome** — single sentence first (PASS-confirmed / PASS-marginal / FAIL), then rationale.
8. **Comparison to pre-registered prediction** — in/out of [0.02, 0.12]? Did the no-transfer failure mode fire? Was it consistent with the Task 024 Lyon prior?
9. **Routing** — adopt spatial forecast / ship weak spatial as secondary / fall back to Direction 2 for Paris spatial.
10. **Caveats** — small-dataset, Fold C projection artefact, the honest scope of what the model forecasts.

## Acceptance criteria (binary, pass/fail)

**ML / correctness:**
1. Delta/growth target throughout (not absolute mask).
2. Fine-tuning uses the Task-018 leakage-guarded fold structure (clean native-epoch lags at val, derived interpolated years excluded). Both Task-018 leakage assertions present and firing.
3. Persistence delta-IoU = 0.0 asserted per fold.
4. No-fine-tune transfer baseline reported (transfer-source isolation), and compared to the Task 024 Lyon low-signal diagnostic.
5. LR-oracle Paris protocol gate ran before interpreting the deep result.
6. Standing trivial-solution diagnostics recorded per fold/seed; overrides applied.
7. Checkpoint by val-delta-IoU; 3 seeds; determinism; re-run reproducibility on one seed.
8. Decision-rule outcome stated per the pre-specified table; pre-registered prediction present, unedited.
9. Single-city floor (Task 020 = 0.0) cited as the comparison; Fold C down-weighted per Task 020 caveat.

**Data-validator invariants:**
10. Paris corpus extraction (`finetune_target`) matches Task 023 manifest hash; Paris was NOT in the Task 024 pretraining set (cross-check against Task 024 run_config).
11. Fold TRAIN_IDX/VAL_IDX/VAL_LAG_YEARS match the Task-018 per-fold spec adapted to delta-target; derived interpolated years excluded from train.
12. Growth-mask construction matches Tasks 018–021/024 (XOR/gain method).
13. 1km aggregation identical to Task 020.
14. `paris_finetune_summary.json` consistent with per-fold metrics and report headline.

Both @ml-reviewer and @data-validator must approve before completion.

## What NOT to do

- Do NOT run this task before Task 024 passes — it is gated. If Task 024 failed, this task does not exist.
- Do NOT predict absolute masks.
- Do NOT route on aggregate IoU (persistence-copy override).
- Do NOT claim transfer from aggregate IoU or from a delta-IoU that fired a trivial-solution flag.
- Do NOT leak Paris into pretraining (cross-check Task 024 split) or use a fitted Paris embedding from pretraining (Paris was held out of pretraining; it gets a fine-tuned embedding only during this task's fine-tuning).
- Do NOT treat a FAIL as needing a rescue task. Direction 2 is the pre-agreed fallback for the Paris spatial deliverable; the fast-city result is preserved as a finding.

## Reviewers

**@ml-reviewer:** (a) delta target; (b) Task-018 leakage guards present and firing; (c) persistence = 0.0 asserted; (d) no-fine-tune baseline present and compared to Task 024 Lyon; (e) LR-oracle gate ran; (f) trivial-solution diagnostics + overrides; (g) checkpoint by val-delta-IoU, 3 seeds, determinism; (h) decision rule per table, no hedging; (i) pre-registered prediction unedited; (j) single-city floor cited, Fold C down-weighted.

**@data-validator:** (a) Paris extraction matches Task 023 hash and was absent from Task 024 pretrain; (b) fold spec matches Task-018 adapted; (c) growth-mask method matches prior tasks; (d) 1km aggregation matches Task 020; (e) summary consistent with report and per-fold metrics; (f) run_config records fold/seed/target/embedding policy.

## Handoff

When `runs/phase-3-multicity/paris_finetune_report.md` is complete, report to @architect as a single sentence:

> "Paris cross-fold mean delta-IoU (1km, fine-tuned) = [X] vs single-city floor 0.0 and no-FT [Y] (Task 024 Lyon was [Z]); [no/which] trivial flag; routes to [adopt spatial / ship-weak-secondary / Direction 2 for Paris spatial]."

Attach the §4 fine-tuned table and §5 transfer attribution. The architect makes the Phase 3 completion call and the Phase 4/6 routing from these numbers.
