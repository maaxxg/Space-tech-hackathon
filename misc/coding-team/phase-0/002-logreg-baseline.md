# Task 002 — Per-pixel logistic regression baseline

## Context

The Phase 0 logistic regression is the floor every later phase must beat. Its job is to be deliberately dumb: if the deep model can't beat a tiny per-pixel LR with three lag features and the static priors on the same data, the architecture is suspect independent of data quality.

This task depends on Task 001 only for the train/val split definition (must match exactly, otherwise comparison is meaningless).

These numbers are NOT the project baseline. See Task 003 caveat.

## Objective

Train a per-pixel logistic regression on the existing (synthetic-label) data with minimal features, evaluated on the same val split as Task 001, across the same 5 seeds. Persist artifacts in the same shape as Task 001 so Task 003 can compare apples-to-apples.

## Scope

- New notebook: `notebooks/00_baseline_logreg.ipynb`. Numbered `00_` because it is conceptually the baseline that everything else compares to.
- Reads: `paris_urban_stack.npy`, `static_priors.npy`, the split definition produced/recorded by Task 001 (`runs/phase-0-baseline/meta.json`).
- Writes under `runs/phase-0-baseline/logreg/seeds/<seed>/` (and `runs/phase-0-baseline/logreg/meta.json`).

## Non-goals / Later

- No deep learning, no temporal models, no spatial smoothing post-processing.
- No hyperparameter search beyond the regularization defaults of `sklearn.linear_model.LogisticRegression`. Document the defaults used; do not tune.
- No new feature engineering beyond what is listed below in the minimal variant (and the conditional 3×3-mean variant).

## Variants

### Variant A — minimal (always run)

Per-pixel features at year `t`:
- lag-1 urban occupancy (binary or smoothed value as stored, document which) at this pixel
- lag-2 urban occupancy at this pixel
- lag-3 urban occupancy at this pixel
- the 5 static prior channels at this pixel

Target: urban label at year `t` at this pixel (same target the deep model trains on).

One LR fit per seed. Seeds `{0, 1, 2, 3, 4}`. Within sklearn this controls `random_state` only — LR is convex so seed-to-seed variance should be near zero; that itself is a useful sanity signal. Record it anyway.

### Variant B — neighborhood-enriched (CONDITIONAL)

**Run only if Variant A's mean val IoU beats Task 001's mean val IoU.**

Same as Variant A plus 3×3 mean of each lag channel and each static prior channel as additional features (so each per-pixel feature gains a `_3x3mean` companion). Same target, same seeds, same split.

Rationale (per user): if a slightly-stronger LR also wins, the deep model is in deeper trouble than the minimal comparison alone shows. If Variant A loses to the deep model, Variant B is unnecessary noise — skip it.

The conditional decision is made by the developer based on Variant A vs Task 001 mean val IoU. Document the decision and the comparison numbers explicitly in the developer completion summary.

## Constraints / Caveats

- **Identical split to Task 001.** Read the split definition from `runs/phase-0-baseline/meta.json`. Do not re-derive. If the split isn't recorded in a usable form, fix Task 001's persistence rather than guessing here.
- **No temporal leakage.** When predicting year `t`, lag features must be from years strictly `< t`. For early years where lag-3 is unavailable, either (a) drop those years from train/val, or (b) zero-pad and add a "padded" indicator feature. Pick (a) for simplicity unless it removes >half of val years; document the choice.
- **Training pool.** Train on all (pixel, train-year) tuples. Evaluate per val year separately, then aggregate, mirroring Task 001.
- **Determinism:** seed `random`, `np.random`, and pass `random_state=seed` to sklearn. No GPU concerns here.
- Record sklearn version in `run_config.json`.

## Per-seed artifacts

Mirror Task 001's structure under `runs/phase-0-baseline/logreg/seeds/<seed>/`:

- `run_config.json` — seed, variant (`A` or `B`), feature list, sklearn version, git commit, wallclock, split-seed (copied from Task 001), reference to Task 001 split.
- `metrics.json` — same schema as Task 001 (`{year: {iou, f1, precision, recall}}` + aggregates).
- `predictions.npy` — `[T_val, 128, 128]` float32 in `[0, 1]` (use `predict_proba`, not hard labels).
- `model.joblib` — fitted estimator.

Top-level `runs/phase-0-baseline/logreg/meta.json`:

- variants run (A always, B conditionally), the conditional decision rationale with the numerical comparison that triggered it (or didn't), seeds, dataset hashes (must match Task 001's), date.

## Acceptance criteria

1. Variant A complete for all 5 seeds with all artifacts present.
2. Across-seed val IoU std for Variant A is essentially zero (LR is convex). If it isn't, there's a bug — investigate before declaring done.
3. **Conditional rule executed.** If Variant A mean val IoU > Task 001 mean val IoU, Variant B is also run for all 5 seeds with all artifacts. If not, the developer summary explicitly states "Variant A did not beat the deep model (LR=X, deep=Y), Variant B skipped per Task 002 conditional rule."
4. Split matches Task 001 exactly — verified by hash or explicit equality check on the val-year set and val-pixel set, recorded in `meta.json`.
5. No temporal leakage — ml-reviewer verifies the lag-feature construction by reading the code.
6. Restart-and-run-all works for `00_baseline_logreg.ipynb`.

## Reviewer focus

- **ml-reviewer:** lag-feature temporal correctness (no future leakage), split parity with Task 001, honest reporting (no cherry-picked variant), conditional rule actually executed.
- **data-validator:** dataset hash parity with Task 001, val-year set parity, `predictions.npy` shape and range, no NaN/Inf in features after lag construction.
