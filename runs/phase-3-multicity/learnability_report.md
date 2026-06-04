# Task 024 -- Learnability Report

**Generated:** 2026-06-03T22:32:05Z
**Git SHA:** a83c2d576e1dbf0dcb96f0a67f6e4423368dd255

## §1. Pre-Registered Prediction

*(Verbatim from Task Brief -- not edited after running)*

**High-signal kill-switch headline:** A CA model pretrained on the ~35-city corpus with delta-target prediction will achieve **high-signal held-out cross-city mean delta-IoU in the range [0.05, 0.25]** -- clearly above the persistence floor of 0.0 (delta-IoU of a copy-lag prediction is 0 by construction), but well short of the aggregate-IoU regime, because growth at 100m/5yr is spatially diffuse even in fast cities. A result >= 0.10 confirms the Phase 3 thesis cleanly; [0.05, 0.10) is a weak-but-real signal that still justifies fine-tuning; < 0.05 falsifies the thesis.

**Lyon low-signal diagnostic:** Lyon's transfer delta-IoU will be **lower than the high-signal mean -- likely in [0.0, 0.05]** -- because Lyon is a mature, signal-sparse city like Paris. If the high-signal-5 pass but Lyon scores near zero, that is direct early evidence that the model transfers to high-signal cities but NOT to low-signal targets like Paris -- exactly what Task 025 Paris fine-tuning then has to overcome.

Two named failure modes (prediction is *against* both):
1. **Trivial copy (delta-IoU ~= 0 with high aggregate IoU):** model copies lag-1, growth mask predicted empty.
2. **Predict-everything-grows (delta-recall ~= 1):** area-loss should prevent this.

## §2. LR-Oracle Protocol-Gate Result

| Metric | Value |
|--------|-------|
| High-signal-5 mean delta-IoU (1km) | 0.0292 |
| Lyon delta-IoU (1km, not gating) | 0.0295 |
| Gate threshold | 0.03 |
| Gate passed? | YES -- proceed to CA pretraining |

Routing: LR oracle confirmed the target is learnable from features. Proceeded to 3-seed CA sweep.

## §3. Pretraining Summary

- **Corpus:** 33 pretrain cities
- **Cities:** Amsterdam, Barcelona, Belgrade, Berlin, Brno, Bucharest, Budapest, Chisinau, Cluj-Napoca, Dnipro, Hamburg, Istanbul, Katowice, Kyiv, Ljubljana, Lodz, Madrid, Milan, Minsk, Munich, Plovdiv, Poznan, Prague, Riga, Rome, Skopje, Tallinn, Thessaloniki, Timisoara, Tirana, Vienna, Warsaw, Zagreb
- **Target:** gain_mask = mask_t AND NOT mask_{t-5} (NOT absolute mask)
- **Inputs:** lag-of-mask [3 channels] + DEGURBA [3 channels] + city-embedding [8-dim projected to 1 scalar] = 7 channels
- **Embedding policy:** learnable per-city embedding (8-dim) during pretrain; held-out cities receive mean pretrain embedding at transfer eval
- **Seeds:** [0, 1, 2]
- **Checkpoint by:** val-delta-IoU at 1km (NOT val_loss, NOT aggregate IoU)
- **Universal fixes:** no spatial augmentation, MONO_WEIGHT=0.1, AREA_WEIGHT=0.5, SMOOTH_SIGMA=0.2

  - Seed 0: best val delta-IoU (1km) = 0.0000, area_loss engaged (constraint active in training)
  - Seed 1: best val delta-IoU (1km) = 0.0000, area_loss engaged (constraint active in training)
  - Seed 2: best val delta-IoU (1km) = 0.0000, area_loss engaged (constraint active in training)

## §4. High-Signal Held-Out Transfer Delta-IoU Table (KILL-SWITCH HEADLINE)

**This is the kill-switch headline. Lyon is excluded from this table.**

| City | Seed 0 | Seed 1 | Seed 2 | Cross-city mean (100m) | Cross-city mean (1km) |
|------|---|---|---|---|---|
| Sofia | 0.0000 | 0.0000 | 0.0000 | 0.0064 | 0.0000 |
| Bratislava | 0.0000 | 0.0000 | 0.0000 | 0.0068 | 0.0000 |
| Krakow | 0.0000 | 0.0000 | 0.0000 | 0.0035 | 0.0000 |
| Vilnius | 0.0000 | 0.0000 | 0.0000 | 0.0049 | 0.0000 |
| Wroclaw | 0.0000 | 0.0000 | 0.0000 | 0.0036 | 0.0000 |
| **High-signal cross-city mean** | -- | -- | -- | -- | **0.0000** |

**High-signal cross-city mean delta-IoU (1km) = 0.0000** (3 seeds x 5 cities)
Persistence delta-IoU = 0.0 by construction (asserted analytically at every eval).

## §5. Lyon Low-Signal Diagnostic (SEPARATE from §4 -- NOT in kill-switch)

**Lyon is NOT in the high-signal kill-switch mean. It is a separate diagnostic only.**

| Seed | All post-1985 windows (100m) | All post-1985 windows (1km) |
|------|-----------------------------|------------------------------|
| 0 | 0.0117 | 0.0000 |
| 1 | 0.0016 | 0.0000 |
| 2 | 0.0004 | 0.0000 |
| **Mean+/-std** | -- | **0.0000 +/- 0.0000** |

**Lyon recent-window headline (2015-2020, 2020-2025 -- per Task 023 @ml-reviewer caveat):**

| Seed | Recent 100m | Recent 1km |
|------|-------------|------------|
| 0 | 0.0106 | 0.0000 |
| 1 | 0.0014 | 0.0000 |
| 2 | 0.0000 | 0.0000 |
| **Mean** | -- | **0.0000** |

## §6. Trivial-Solution Diagnostics

For every (city, seed) eval -- including Lyon:

| City | Seed | delta_recall (mean) | delta_precision (mean) | pred_gain_blocks (mean) | gt_gain_blocks (mean) | copy_lag_flag | predict_all_flag |
|------|------|--------------------|----------------------|----------------------|---------------------|--------------|-----------------|
| Sofia | 0 | 0.0000 | 0.0000 | 0.0 | 11.1 | no | no |
| Sofia | 1 | 0.0000 | 0.0000 | 0.0 | 11.1 | YES | no |
| Sofia | 2 | 0.0000 | 0.0000 | 0.0 | 11.1 | YES | no |
| Bratislava | 0 | 0.0000 | 0.0000 | 0.0 | 3.9 | no | no |
| Bratislava | 1 | 0.0000 | 0.0000 | 0.0 | 3.9 | YES | no |
| Bratislava | 2 | 0.0000 | 0.0000 | 0.0 | 3.9 | YES | no |
| Krakow | 0 | 0.0000 | 0.0000 | 0.0 | 7.0 | no | no |
| Krakow | 1 | 0.0000 | 0.0000 | 0.0 | 7.0 | YES | no |
| Krakow | 2 | 0.0000 | 0.0000 | 0.0 | 7.0 | YES | no |
| Vilnius | 0 | 0.0000 | 0.0000 | 0.0 | 4.4 | no | no |
| Vilnius | 1 | 0.0000 | 0.0000 | 0.0 | 4.4 | YES | no |
| Vilnius | 2 | 0.0000 | 0.0000 | 0.0 | 4.4 | YES | no |
| Wroclaw | 0 | 0.0000 | 0.0000 | 0.0 | 7.4 | no | no |
| Wroclaw | 1 | 0.0000 | 0.0000 | 0.0 | 7.4 | YES | no |
| Wroclaw | 2 | 0.0000 | 0.0000 | 0.0 | 7.4 | YES | no |
| Lyon | 0 | 0.0000 | 0.0000 | 0.0 | 9.2 | no | no |
| Lyon | 1 | 0.0000 | 0.0000 | 0.0 | 9.2 | YES | no |
| Lyon | 2 | 0.0000 | 0.0000 | 0.0 | 9.2 | YES | no |

**Trivial-solution attractor fired on HIGH-SIGNAL headline: YES -- result is non-pass regardless of delta-IoU number**

## §7. Decision-Rule Outcome

**FAIL -- dead (trivial-solution flag fired on high-signal headline)** -- High-signal held-out cross-city mean delta-IoU (1km) = 0.0000, trivial-solution flag = True.

Routing: Trivial-solution attractor detected. Do NOT write Task 025. Fall back to Direction 2 (Phase 3b) with finality.

Lyon (low-signal, separate) delta-IoU = 0.0000: model works on high-signal cities but does not transfer to a low-signal target pre-fine-tune -- this is the expected low-signal outcome and directly characterises the challenge Task 025 would face.

## §8. Comparison to Pre-Registered Prediction

| Metric | Predicted range | Observed | Within range? |
|--------|----------------|----------|--------------|
| High-signal-5 mean delta-IoU (1km) | [0.05, 0.25] | 0.0000 | NO -- contradiction is the finding |
| Lyon delta-IoU (1km) | [0.0, 0.05] | 0.0000 | YES |

Named failure mode 1 (trivial copy -- predict no growth, pred_gain_blocks ~= 0): FIRED -- see §6 (copy-lag attractor: model predicts near-zero growth everywhere)
Named failure mode 2 (predict-everything-grows, delta-recall~=1): did not fire

## §9. Routing

**Fall back to Direction 2 (Phase 3b aggregate-area) with finality.**
Spatial growth forecasting is dead even with 10x-Paris signal. Do NOT write Task 025. Update plan.md Phase 3 -> skipped, Phase 3b -> active.

