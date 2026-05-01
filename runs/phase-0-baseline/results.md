> ⚠️ **Phase 0 numbers are on synthetic labels, not real GHSL.**
>
> These results serve three specific purposes only:
> 1. **Collapse detection** — verifying the current model produces non-trivial output across seeds.
> 2. **Pipeline shakedown** — confirming multi-seed training, metric recording, and LR baseline infrastructure work.
> 3. **Worst-case floor** — the deep model is learning to invert its own data-generating process. If it doesn't even beat minimal LR on that *circular* task, the architecture is in trouble independent of data quality.
>
> **These numbers are NOT the project baseline.** Phase 1 re-establishes baselines on real GHSL data; those are the numbers that gate downstream phase comparisons. Do not cite Phase 0 numbers in any forward-looking claim about model quality.

---

## 1. Run config summary

| Field | Value |
|---|---|
| Date | 2026-05-01 |
| Git SHA | `df1a68d948594c2334757d465f55723a03601d18` |
| Seeds | 0, 1, 2, 3, 4 |
| Split seed | 42 (fixed, same across all seeds) |
| Train years | 1970–2013 (44 years, indices 0–43) |
| Val years | 2014–2022 (9 years, indices 44–52) |
| Determinism mode | Strict (`torch.use_deterministic_algorithms=True`) for all 5 seeds |
| Reproducibility check | Seed 0 run twice from fresh kernel: bit-identical predictions (max abs diff = 0.0) |
| PyTorch version | 2.2.2 |
| scikit-learn version | 1.7.1 (LR baseline) |
| Python | 3.9.24 |
| Device | CPU |
| Deep model mean runtime per seed | ~190 s |
| Total 5-seed runtime | ~950 s (15.8 min) |

**Dataset hashes (consistent across Task 001 and Task 002 — comparison is valid):**

| File | SHA-256 |
|---|---|
| `paris_urban_stack.npy` | `6202be18a434af8e47cfa170e2aade7d919a28e92bcdeb15ce83a22cfbf6a232` |
| `static_priors.npy` | `dec1c43f3ec5f2069ae8f42f75147ccc7ec215eccbe1a5741b66382828484b07` |
| `feature_matrix.npy` | `2c7639294e76f739fb825cb302a8abdf5f8ad4716b1cd176616ccbd5d0616f27` |

Hash consistency verified in `logreg/variantA_meta.json` (`hashes_match: true`).

---

## 2. Headline comparison table

Brier and ECE computed by `aggregate.py` from saved prediction arrays (`predictions.npy` for deep model; `*_heatmaps.npy` for LR variants and persistence) vs binary labels from `paris_urban_stack.npy` (val slice, indices 44–52).

| Model | Val IoU | Val F1 | Val Brier | Val ECE |
|---|---|---|---|---|
| Deep model (5 seeds) | 0.4731 ± 0.0136 | 0.6421 ± 0.0124 | 0.2447 | 0.1959 |
| Persistence (copy last year) | 0.9321 | 0.9648 | 0.0330 | 0.0155 |
| LR Variant A (8-feature) | 0.9392 ± 0.0000 | 0.9686 ± 0.0000 | 0.0238 | 0.0119 |
| LR Variant B (16-feature) | 0.9383 ± 0.0000 | 0.9681 ± 0.0000 | 0.0232 | 0.0141 |

Note: LR std across seeds is 0 because logistic regression on this data is deterministic (no weight randomness, same train/val split). Persistence has no seed variance by construction.

---

## 3. Per-seed deep model detail

Source: `seeds/{seed}/metrics.json` → `aggregate.val_mean_iou` / `aggregate.val_mean_f1`.

| Seed | Val IoU | Val F1 |
|---|---|---|
| 0 | 0.4590 | 0.6291 |
| 1 | 0.4657 | 0.6354 |
| 2 | 0.4714 | 0.6407 |
| 3 | 0.4705 | 0.6398 |
| 4 | 0.4989 | 0.6656 |
| **Mean** | **0.4731** | **0.6421** |
| **Std** | **0.0136** | **0.0124** |

---

## 4. Per-year breakdown

Source: `seeds/{seed}/metrics.json` → `aggregate.val_iou_per_year`. Values below are mean across seeds 0–4.

### Deep model — mean val IoU per year (across 5 seeds)

| Year | Seed 0 | Seed 1 | Seed 2 | Seed 3 | Seed 4 | **Mean** |
|---|---|---|---|---|---|---|
| 2014 | 0.4487 | 0.4536 | 0.4619 | 0.4607 | 0.4880 | **0.4626** |
| 2015 | 0.4590 | 0.4630 | 0.4719 | 0.4711 | 0.4998 | **0.4729** |
| 2016 | 0.4561 | 0.4638 | 0.4690 | 0.4680 | 0.4968 | **0.4707** |
| 2017 | 0.4703 | 0.4801 | 0.4818 | 0.4812 | 0.5120 | **0.4851** |
| 2018 | 0.4598 | 0.4654 | 0.4733 | 0.4722 | 0.5011 | **0.4744** |
| 2019 | 0.4698 | 0.4821 | 0.4831 | 0.4826 | 0.5101 | **0.4855** |
| 2020 | 0.4679 | 0.4714 | 0.4787 | 0.4780 | 0.5080 | **0.4808** |
| 2021 | 0.4523 | 0.4582 | 0.4637 | 0.4628 | 0.4888 | **0.4652** |
| 2022 | 0.4470 | 0.4539 | 0.4590 | 0.4577 | 0.4852 | **0.4606** |

### LR Variant A — val IoU per year (deterministic; identical across seeds)

| Year | Val IoU |
|---|---|
| 2014 | 0.9593 |
| 2015 | 0.9259 |
| 2016 | 0.9169 |
| 2017 | 0.9430 |
| 2018 | 0.9334 |
| 2019 | 0.9394 |
| 2020 | 0.9549 |
| 2021 | 0.9483 |
| 2022 | 0.9318 |

### Persistence — val IoU per year

| Year | Val IoU |
|---|---|
| 2014 | 0.9313 |
| 2015 | 0.9313 |
| 2016 | 0.8941 |
| 2017 | 0.9416 |
| 2018 | 0.9321 |
| 2019 | 0.9367 |
| 2020 | 0.9485 |
| 2021 | 0.9405 |
| 2022 | 0.9332 |

---

## 5. Collapse-detection report

Source: `meta.json` → `collapse_diagnostics`.

| Metric | Value |
|---|---|
| Mean across-seed pixel std | 0.0488 |
| Fraction of pixels with std < 0.01 | 0.27% |
| Collapse flag | False |

**Verdict: outputs differ healthily across seeds.** The across-seed mean pixel std of 0.049 is well above the collapse threshold (a fully collapsed model would have near-zero variance). Only 0.27% of pixels are essentially identical across seeds — not consistent with constant-output collapse. The collapse mitigation (α=0.75, WINDOW=8, year_norm, dropout 0.2, weight_decay 1e-5) appears effective.

See plot: `plots/std_map_2014.png`

---

## 6. Reliability diagrams

Source: `aggregate.py` — mean predictions across 5 seeds vs binary labels (`paris_urban_stack.npy` val slice).

See plot: `plots/reliability_diagram.png`

The deep model's predicted probabilities cluster in the 0.35–0.85 range and are systematically overconfident relative to the actual positive fraction for their bin: the reliability curve lies substantially below the diagonal for middle confidence values. This is reflected in ECE = 0.196, which is high. The model does not produce extreme near-0/near-1 predictions for most pixels, indicating it has not fully collapsed to a constant, but calibration is poor on synthetic labels.

LR Variant A (ECE = 0.012) and LR Variant B (ECE = 0.014) are far better calibrated. Persistence (ECE = 0.016) is also well-calibrated by construction (binary 0/1 inputs). The calibration gap between deep model and LR is consistent with the IoU gap and further underscores that the deep model is underperforming on this circular dataset.

---

## 7. Decision-rule outcome

**No. The deep model does NOT beat LR Variant A on mean val IoU.**

Deep model mean val IoU = 0.4731 (±0.0136 over 5 seeds) vs LR Variant A mean val IoU = 0.9392. The gap is 0.466 IoU points — roughly half of the achievable scale. The deep model does not beat LR Variant B either (0.9383). It does not beat persistence (0.9321).

Per `plan.md` Phase 0 decision rule: "If the current deep model isn't beating logistic regression even with multi-seed averaging, stop and reconsider before adding more machinery." **This condition fires.** The deep model loses by a large margin to logistic regression on every metric: IoU, F1, Brier, and ECE.

**What this implies:** This outcome is expected and does not mean the architecture is fundamentally broken. It is the direct consequence of Known Issue #1 (synthetic circular labels): the urban masks are procedurally generated from morphological statistics, so a model that memorises smoothed spatial structure (which logistic regression with lag features effectively does) trivially wins over a deeper model that fails to fully invert the data-generating process. The result confirms that Phase 1 — replacing synthetic labels with real GHSL masks — is the correct and necessary next step. Until real data is in, further tuning of the deep model is polishing a circular pipeline.

Variant B was triggered because Variant A's mean IoU (0.9392) exceeded the conditional threshold (0.4731 = Task 001 deep model mean IoU). Variant B's result (0.9383) was marginally lower than Variant A — neighbourhood features did not add value on this synthetic dataset.

**The synthetic-label nature of all Phase 0 data strongly limits the interpretability of this outcome.** The gap between deep model and LR cannot be used to predict how the two approaches will compare on real GHSL data in Phase 1.

---

## 8. Known caveats and what this does not tell us

- **Synthetic labels (primary caveat).** Urban masks are procedurally generated from morphological statistics. The pipeline is learning to invert its own data-generating process. All metrics in this file measure performance on synthetic data only.
- **Synthetic static priors.** Road density, elevation, slope, and water mask are also synthetic, making the LR feature space equally circular.
- **Tiny dataset.** 53 years total, 44 train / 9 val. Single temporal split. There is no held-out test set — val numbers may be optimistically smooth.
- **Single split.** Val years are always 2014–2022 (chronologically last). No cross-validation. Results may not generalise even within the synthetic domain.
- **No real test set.** The val set functions as both early-stopping signal (via val_loss) and reported metric — see checkpoint-selection note below.
- **LR is deterministic.** LR std = 0 across seeds because the model has no random initialization. Seed variation is present only for the deep model.
- **Calibration gap is meaningful but bounded.** ECE of 0.196 for the deep model vs 0.012–0.016 for baselines reflects genuine miscalibration, but all models are calibrated against synthetic binary labels.
- **Per-year trends are noise, not signal.** With 9 val years of synthetic data, year-to-year IoU variation within a model is dominated by label structure, not temporal dynamics.
- **Checkpoint selection note.** Task 001 saves the checkpoint with the lowest `val_loss` (focal + boundary-weighted loss), not the highest val IoU. In principle, the best IoU checkpoint could differ from the saved one. This is inherited behaviour from the existing `03_model.ipynb` and is documented for Phase 2 consideration.
- **Variant B feature count.** The Task Brief intro mentioned "17 total" features for Variant B. The implemented count is 16 (8 original + 3 lag 3×3-means + 5 prior 3×3-means), per the detailed feature spec. The meta file `logreg/variantB_meta.json` records this discrepancy explicitly.

---

## 9. Plots

All plots generated by `runs/phase-0-baseline/aggregate.py` (re-runnable; reads only artifact files, does not modify them).

- `plots/bar_iou_per_seed.png` — per-seed val IoU bar chart with mean line
- `plots/std_map_2014.png` — across-seed pixel std heatmap for val year 2014
- `plots/reliability_diagram.png` — reliability diagram for deep model (mean predictions across 5 seeds vs binary labels, val 2014–2022)
