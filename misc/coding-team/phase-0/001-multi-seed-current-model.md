# Task 001 — Multi-seed retrain of the current model

## Context

Phase 0 needs a multi-seed characterization of the *current* deep model on the *current* (synthetic-label) data, to (a) confirm the constant-output collapse is not silently hiding, (b) shake down the multi-seed training + metric-recording infrastructure that all later phases will rely on, and (c) provide a worst-case floor that Task 002's logistic regression must beat.

`03_model.ipynb` currently has **no explicit seed handling** — `np.random` is used inside the augmentation loop and PyTorch is not seeded at all. That has to change before any multi-seed claim is meaningful.

These numbers are NOT the project baseline. See the caveat block in Task 003 — it is the canonical wording and must appear at the top of `runs/phase-0-baseline/results.md`.

## Objective

Run the existing `03_model.ipynb` model end-to-end on seeds `{0, 1, 2, 3, 4}`, with full determinism plumbing, and persist per-seed metrics, predictions, and run config to disk in a structure Task 003 can consume.

## Scope

- `notebooks/03_model.ipynb` — add seed plumbing, parameterize the seed, persist per-seed artifacts. Notebook must remain restart-and-run-all clean.
- `runs/phase-0-baseline/seeds/<seed>/` — new output directory per seed (created by the notebook). Gitignored artifacts only (`.npy`, `.pt`, `.json`).
- No changes to the model architecture, loss, augmentation policy, or hyperparameters.

## Non-goals / Later

- Do NOT change architecture, loss weights, augmentation, learning rate, optimizer, scheduler, dropout, label smoothing, or any other hyperparameter. This task measures the model as it stands.
- Do NOT add the logistic regression baseline (Task 002).
- Do NOT write `results.md` (Task 003).
- Do NOT refactor `03_model.ipynb` beyond what the seed plumbing requires. No `src/` extraction.
- Do NOT swap synthetic data for real data. Phase 1.

## Constraints / Caveats

- **Seeding (must seed all of):** `random.seed`, `np.random.seed`, `torch.manual_seed`, `torch.cuda.manual_seed_all` (if CUDA), Python `PYTHONHASHSEED` via env at notebook top, and replace the `np.random.randint` in the augmentation path with a per-seed `np.random.Generator` (or equivalent) so augmentation order is reproducible. DataLoader workers get a `worker_init_fn` derived from the seed (or `num_workers=0` if simpler — small dataset, fine either way).
- **Determinism protocol (per user):** attempt `torch.use_deterministic_algorithms(True)` first. If a specific op raises, catch it, log which op failed, fall back to `torch.backends.cudnn.deterministic = True` + `cudnn.benchmark = False`, and record `determinism_mode: "strict" | "fallback"` (plus the offending op string if fallback) in each seed's `run_config.json` and in `meta.json`.
- **Train/val split must be identical across seeds.** Only model init, augmentation order, and dropout masks vary. If the current notebook splits randomly, pin the split with a fixed split-seed independent of the model seed.
- **GPU if available, CPU otherwise.** Both must be supported. Record `device` in run config.
- Early stopping at `patience=50`, max 500 epochs, as currently configured. Most runs should terminate well before 500.
- Do not strip output cells until after manual verification — but final committed notebook must have outputs stripped per project convention.

## Per-seed artifacts (written by the notebook)

Under `runs/phase-0-baseline/seeds/<seed>/`:

- `run_config.json` — full config: seed, split-seed, device, determinism_mode (+ offending op if any), all hyperparameters (lr, patience, epochs_max, dropout, weight_decay, alpha, window, label-smoothing sigma, augmentation list), library versions (`torch`, `numpy`), git commit hash, wallclock start/end, total epochs run, early-stop epoch.
- `metrics.json` — per-year val metrics: `{year: {iou, f1, precision, recall}}` plus aggregate val mean IoU, mean F1, train mean IoU, train mean F1.
- `predictions.npy` — model predictions on the val years, shape `[T_val, 128, 128]`, float32 in `[0, 1]`.
- `best_model.pt` — the best checkpoint by val IoU for that seed.
- `training_log.csv` — per-epoch train loss, val loss, val IoU.

Top-level `runs/phase-0-baseline/meta.json`:

- list of seeds run, split-seed, dataset version (path + sha256 of `paris_urban_stack.npy` and `static_priors.npy`), date, determinism summary across seeds.

## Acceptance criteria

1. **Reproducibility check.** Re-running seed 0 from a clean kernel produces bit-identical (or, if strict determinism falls back, numerically identical to <1e-5 in val IoU) `predictions.npy` and `metrics.json`. Demonstrate this by running seed 0 twice; commit only the second run's artifacts but report both val IoUs in the developer summary.
2. **Five seeds complete.** `runs/phase-0-baseline/seeds/{0,1,2,3,4}/` all populated with the artifacts above.
3. **Collapse check (the actual scientific question for this task).** Compute pixel-wise std-dev of `predictions.npy` *across seeds* on the val years. Report:
   - mean across-seed std (over all val pixels and val years),
   - fraction of pixels with across-seed std < 0.01,
   - the per-seed val IoU (5 numbers) with mean and std.
   If across-seed std is essentially zero or all five seeds produce nearly the same map, the constant-output collapse is hiding behind the "fix" — flag that prominently in the developer completion summary; it changes the conclusion of Phase 0.
4. **Determinism mode recorded.** `meta.json` states whether strict mode held for all seeds, or which seeds fell back and on which op.
5. **Restart-and-run-all works.** Notebook executes top-to-bottom from a fresh kernel for at least one seed. (Driver pattern: a top-of-notebook `SEED` constant, run the notebook five times changing only `SEED`, OR a small driver cell that loops seeds — developer's choice; restart-and-run must hold for the single-seed path either way.)
6. **No hyperparameter drift.** Diff against current `03_model.ipynb` shows changes only in seeding, persistence, and (if needed) the augmentation RNG plumbing. ml-reviewer will check.

## Reviewer focus

- **ml-reviewer:** seed coverage completeness (no un-seeded RNG path), train/val split stability across seeds, no leakage introduced by the persistence code, honest metric computation (val years only, no train-year contamination in val IoU), determinism fallback documented not silently swallowed.
- **data-validator:** dataset hash recorded, val/train split definition stable and recorded, `predictions.npy` shape and value range valid, `metrics.json` per-year keys match the val year set in `meta.json`.
