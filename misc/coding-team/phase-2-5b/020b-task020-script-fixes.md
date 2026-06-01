# Task 020b — task020_train.py pre-run fixes

## Context

Code review of `scripts/task020_train.py` (the multi-resolution diagnostic training
script implementing Task 020) surfaced four bugs. They must be fixed before the 30
training jobs (27 deep + 3 LR) are executed — the Task 020 routing decision (Step 2a vs
Step 2b) is downstream of these runs, so a silent crash or a tautological assertion would
either lose ~90 min of compute or let a wrong result through. All four fixes are in the
same file, all are 1–5 line changes, and they have no sequencing dependencies between them.
This is a single developer pass.

## Objective

Apply four targeted fixes to `scripts/task020_train.py`. No behavioural change to the
diagnostic itself beyond making it crash-safe under collapse, honest in its persistence
assertion, robust to PyTorch wording changes, and reproducible across machines on the
determinism-fallback path.

## Scope

- `scripts/task020_train.py` only.

Do NOT touch `scripts/task020_lr.py`, `scripts/task020_aggregate.py`, the Task 020 brief,
or any run artefacts. Do not run the 30 jobs as part of this task — that is the next task.

## Non-goals / Later

- Running the 30 training jobs (separate task once these fixes land and are approved).
- Any change to the multi-resolution aggregation logic, metric formulas, or output schema.
- Any refactor of the training loop beyond the four specified edits.
- Mirroring these fixes into other scripts — only `task020_train.py` is in scope here.

## Fix specification

### Bug 1 — `best_state` None crash (line ~800 / 916, CONFIRMED)

`best_state_` is initialised to `None` inside `_run_epochs` (line 801) and is only set when
`ep_val_iou > best_val_iou_` (line 892), where `best_val_iou_` starts at `0.0` (line 800).
If every epoch produces IoU = 0.0 (constant-output collapse — a live risk per known issue
#8, and exactly the regime Task 019 showed many seeds fall into), `best_state_` stays
`None`. Line 916 then calls `model.load_state_dict(best_state)` and crashes with
`TypeError`, discarding the whole run.

**Fix:** change the initialiser at line 800 only.

Before:
```python
best_val_iou_ = 0.0
```
After:
```python
best_val_iou_ = -1.0
```

This guarantees the first epoch's `ep_val_iou` (always ≥ 0.0) is strictly greater, so a
checkpoint is always saved even under full collapse. No other change — the `>` comparison
at line 892 stays as-is, and `best_val_iou` reported downstream will be the true best
(0.0 if collapsed).

### Bug 2 — persistence assertion is a tautology (line ~674–682, CONFIRMED)

Inside `compute_resolution_metrics`, the block at lines 674–682 computes
`pers_pred_delta = mask_lb_bool ^ mask_lb_bool`, which is all-False by algebra (XOR of an
array with itself). The assertion `abs(pers_delta_iou) < 1e-9` that follows therefore always
passes regardless of whether the delta-IoU formula above it is correct. It tests nothing
and misleads a reader into thinking persistence is being checked.

`persistence_delta_iou = 0.0` is genuinely correct **by construction**: the persistence
baseline predicts `mask_{N-5}` exactly, so `pred_delta = mask_{N-5} XOR mask_{N-5} = ∅`,
and an empty predicted-delta has delta-IoU = 0 against any non-empty ground-truth delta.
That hardcoded `0.0` in the result dict (line 693) is correct and must stay.

**Fix:** delete the tautological computation and assertion (lines 674–682) and replace with
a comment that explains why persistence delta-IoU is 0 by construction. Do not invent a
synthetic "test" — the property is analytic, not empirical.

Replace lines 674–682:
```python
    # Persistence assertion: predict mask_{N-5} exactly → pred_delta_N = ∅ → IoU = 0
    pers_pred_delta = mask_lb_bool ^ mask_lb_bool   # always all-False
    pers_union      = int((delta_N | pers_pred_delta).sum())
    pers_inter      = int((delta_N & pers_pred_delta).sum())
    pers_delta_iou  = pers_inter / (pers_union + 1e-8) if pers_union > 0 else 0.0
    assert abs(pers_delta_iou) < 1e-9, (
        f"Persistence delta_IoU assertion FAILED at block_size={block_size}: "
        f"got {pers_delta_iou} (expected 0)"
    )
```
with:
```python
    # Persistence delta_IoU is 0.0 by construction, not by measurement:
    # the persistence baseline predicts mask_{N-5} exactly, so its predicted growth is
    #   pred_delta = mask_{N-5} XOR mask_{N-5} = ∅ (the empty set),
    # and an empty predicted-delta has zero intersection with any ground-truth delta_N,
    # hence delta_IoU = 0. This is analytic, so there is nothing to assert at runtime —
    # the constant 0.0 is written directly into the result dict below.
```

The `"persistence_delta_iou": 0.0` entry in the result dict (line 693) is unchanged.

### Bug 3 — fragile error-string match in det-fallback catch (line ~842, PLAUSIBLE)

The except clause at line 842 gates the cuDNN-determinism fallback on a substring match:
```python
if "does not have a deterministic implementation" in str(e) and det_mode == "strict":
```
That substring is not part of PyTorch's public API. If the wording changes on the training
machine's PyTorch build, the condition is False, the `raise` re-fires, and the run crashes
mid-training instead of activating the fallback. It also wrongly arms the fallback path on
CPU, where there is no cuDNN to fall back to (CPU `use_deterministic_algorithms` is fully
supported, so a RuntimeError there is a real bug, not a fallback case).

**Fix:** drop the substring match; gate on mode + device.

Before (line 842):
```python
                if "does not have a deterministic implementation" in str(e) and det_mode == "strict":
```
After:
```python
                if det_mode == "strict" and DEVICE.type == "cuda":
```

This activates the fallback only when we are in strict mode AND on GPU. On CPU, the
condition is False and the `raise` on line 853 correctly surfaces the real error.

### Bug 4 — re-seed after fallback uses `seed + epoch` (line ~850–851, PLAUSIBLE)

When the fallback fires, the code re-seeds with `torch.manual_seed(seed + epoch)` /
`torch.cuda.manual_seed_all(seed + epoch)` (lines 850–851). The offset depends on *which
epoch* triggered the fallback. If machine A trips it on epoch 3 and machine B on epoch 7,
they re-seed differently and diverge permanently from that point — even for the nominally
identical (fold, model, seed) triple.

**Fix:** use a fixed, machine-independent offset and add a reproducibility caveat comment.

Before (lines 849–851):
```python
                    # Re-seed to keep reproducibility from this epoch
                    torch.manual_seed(seed + epoch)
                    torch.cuda.manual_seed_all(seed + epoch)
```
After:
```python
                    # Re-seed with a fixed offset (NOT seed + epoch): the offset must not
                    # depend on which epoch tripped the fallback, or two machines that trip
                    # it on different epochs diverge permanently for the same (fold, model,
                    # seed) triple. The large constant avoids collision with any normal seed
                    # used elsewhere in the codebase. NOTE: any run that reaches this path is
                    # det_mode="fallback" and is flagged as such in metrics.json — do not
                    # treat cross-seed comparisons involving fallback runs as fully
                    # reproducible.
                    torch.manual_seed(seed + 100000)
                    torch.cuda.manual_seed_all(seed + 100000)
```

The existing `det_mode, det_fallback = "fallback", str(e)` assignment (line 844) already
records the fallback in the returned tuple, so the metrics-flagging mentioned in the comment
is already wired — confirm it is still propagated to `metrics.json`.

## Acceptance criteria

1. **Bug 1:** `best_val_iou_` is initialised to `-1.0`; under a simulated all-zero-IoU run,
   `best_state` is non-`None` after `_run_epochs` returns and `model.load_state_dict(best_state)`
   does not raise. Reported `best_val_iou` for such a run is `0.0`, not `-1.0`.
2. **Bug 2:** the tautological `pers_pred_delta` computation and the `assert` are gone,
   replaced by the explanatory comment; `"persistence_delta_iou": 0.0` is still emitted in
   every `resolution_*` result dict at all three resolutions.
3. **Bug 3:** the det-fallback catch condition is `det_mode == "strict" and DEVICE.type == "cuda"`;
   no PyTorch error-string substring remains in the condition. On CPU, a RuntimeError in the
   training loop propagates (re-raised) rather than silently entering fallback.
4. **Bug 4:** the post-fallback re-seed uses `seed + 100000` (both `manual_seed` and
   `cuda.manual_seed_all`); no `seed + epoch` re-seed remains. The fallback is still flagged
   in the returned tuple / `metrics.json` (`det_mode == "fallback"`).
5. `scripts/task020_train.py` imports and parses without error (no syntax/indentation
   regression). No other lines changed.

## Reviewer instructions

**@ml-reviewer** — verify all four:
- (a) Bug 1: first epoch always saves `best_state` regardless of IoU value; collapse no
  longer crashes `load_state_dict`; reported best is the true best.
- (b) Bug 2: the replaced block contains no runtime assertion and the comment correctly
  states the analytic reason persistence delta_IoU = 0; the hardcoded `0.0` dict entry
  remains at all three resolutions.
- (c) Bug 3: the catch condition correctly gates CPU vs GPU (fallback only on `cuda` +
  `strict`); CPU RuntimeErrors re-raise.
- (d) Bug 4: re-seed is a fixed offset (`seed + 100000`), independent of epoch, applied to
  both CPU and CUDA generators; fallback runs remain flagged in metrics.

**@data-validator** — nothing to check on this task. No data artefacts, schemas, CRS,
lineage, or `meta.json` are touched; the four fixes are control-flow/correctness edits in a
training script. Confirm no `data/` or `processed/` artefact is modified, then sign off.

## Effort

~30 minutes, single-file edit.
