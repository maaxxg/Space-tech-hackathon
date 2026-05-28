# Task 020 — Multi-Resolution Diagnostic

## Motivation

Task 019 confirmed the pre-registered prediction: delta_IoU ≈ 0 at 100m resolution across
all architectures and LR. The decisive finding is Section 2 of the Task 019 results: Paris
adds only 23–198 urban cells per 5-year window in a 65,536-cell grid (0.035–0.30% of the
grid). Models cannot beat persistence because there is almost no growth to detect at 100m/5yr
granularity.

**The open question is whether the failure is resolution-specific or universal.**

At 100m, each changed cell is invisible against the sea of stable cells. At 1km (10×10
blocks of 100m cells), each block containing even one changed cell registers as a "changed
block." With 183 changed cells spread across space, that might be 50–150 changed 1km blocks
out of 625 total — a 8–24% change fraction rather than 0.3%. That is a qualitatively
different signal density.

If models show non-zero delta_IoU at 1km, they are learning something real that the 100m
metric cannot surface. This routes to Step 2a (Phase 3, multi-city pretraining reframed).
If models show delta_IoU ≈ 0 even at 1km, the spatial signal is conclusively absent at
any resolution. This routes to Step 2b (aggregate-area forecasting, scope pivot).

This task re-runs the 27 deep + 3 LR jobs from Task 018 and computes IoU and delta-IoU at
three resolutions: 100m (native, replicating Task 019 for cross-check), 500m, and 1km.
No architectural changes. No new training regime. The only addition is multi-resolution
aggregation at inference time and a new output directory.

## Pre-Registered Prediction

Before running, the Task 019 data already constrains the likely outcome at coarser
resolutions.

**What we know from Task 019:**
- `pred_delta_N_cells` is 0 for the large majority of runs (21 of 27 deep model seeds
  output zero predicted growth cells at 100m).
- Six seeds have non-zero pred_delta_N at 100m:
  - Polar s2 fold A: 446 cells
  - Polar s1 fold B: 1618 cells
  - U-Net s1 fold A: 284 cells
  - U-Net s2 fold A: 1287 cells
  - U-Net s2 fold C: 8374 cells
  - CA s0 fold A: 1 cell, CA s0 fold B: 1 cell
- All had delta_IoU ≈ 0 at 100m — the predicted growth cells did not overlap the actual
  growth cells.

**Reasoning for coarser resolution:**
For runs with pred_delta_N_cells = 0 at 100m, no amount of aggregation will produce growth
predictions at any coarser scale. For runs with a few hundred non-zero cells, after 5×5
or 10×10 block pooling those cells might fall in blocks that also contain actual growth
cells — giving a small but potentially non-zero delta_IoU at 1km. The U-Net s2 fold C case
(8374 predicted cells) is the strongest candidate for non-zero multi-resolution delta_IoU,
but 8374 cells spread over 625 1km blocks means ~13 cells/block on average — likely still
not aligned with the 23 actual changed cells in Fold C.

**Pre-registered prediction:** delta_IoU ≈ 0 at 500m and 1km for all architectures and LR,
for the same structural reason as 100m: pred_delta_N ≈ ∅ at the cell level, and aggregation
cannot create spatial alignment that is absent at native resolution.

If any architecture contradicts this prediction (delta_IoU > 0 at 1km on any fold), that is
a positive finding and should be emphasised in results.md regardless of tier classification.

This prediction is logged here before implementation begins and cannot be adjusted post-hoc.

## Resolution Definitions

The 256×256 grid has 100m cells. Two coarser resolutions:

**500m (5×5 pooling):**
- Each 500m block = 5×5 = 25 native 100m cells
- Grid: crop to 255×255 (drop last row and column), then reshape to 51×51 blocks
- Block urban classification: block_mean ≥ 0.5 (majority vote)
- Grid area: 51×51 = 2601 blocks
- Edge loss: 1 pixel per dimension = 0.39% of grid area; negligible

**1km (10×10 pooling):**
- Each 1km block = 10×10 = 100 native 100m cells
- Grid: crop to 250×250 (drop last 6 rows and columns), then reshape to 25×25 blocks
- Block urban classification: block_mean ≥ 0.5 (majority vote)
- Grid area: 25×25 = 625 blocks
- Edge loss: 6 pixels per dimension = 2.3% of grid area; acceptable
- This is CRISP's native resolution — the comparison at 1km is directly analogous to
  the GHS-WUP-BUILT evaluation

**Aggregation function** (same for labels, lag masks, and binary predictions):
```python
def aggregate_to_blocks(arr_256x256, block_size):
    """arr: 2D uint8 or float32 [256, 256]
    Returns 2D float32 with shape (256//block_size, 256//block_size).
    Cropping: arr[:block_size*(256//block_size), :block_size*(256//block_size)].
    Block mean ≥ 0.5 → 1, else 0. Returns binary uint8."""
    n = 256 // block_size   # 51 for 500m, 25 for 1km
    side = n * block_size   # 255 or 250
    a = arr_256x256[:side, :side].reshape(n, block_size, n, block_size)
    block_mean = a.mean(axis=(1, 3))  # [n, n] float
    return (block_mean >= 0.5).astype(np.uint8)
```

Apply this to: `mask_N`, `mask_{N-5}` (lag-1), and `pred_N_binary`. Then compute
IoU, delta-IoU etc. using the aggregated binary arrays at each resolution.

## Delta-IoU Definitions (same as Task 019, applied per resolution)

```
delta_N      = mask_N XOR mask_{N-5}          (ground-truth growth blocks)
pred_delta_N = pred_N_binary XOR mask_{N-5}   (model-predicted growth blocks)

delta_IoU    = |delta_N ∩ pred_delta_N| / |delta_N ∪ pred_delta_N|
delta_recall = |delta_N ∩ pred_delta_N| / max(|delta_N|, 1)
delta_prec   = |delta_N ∩ pred_delta_N| / max(|pred_delta_N|, 1)
```

At each resolution, also report:
- `delta_N_blocks` — number of changed blocks at that resolution (ground truth; same
  across all runs within a fold)
- `delta_N_frac` — delta_N_blocks / total_blocks at that resolution
- `pred_delta_N_blocks` — how many blocks the model predicts as changed
- `persistence_delta_iou` = 0.0 by construction (assert explicitly)

Also report per-resolution aggregate IoU (not just delta-IoU) so the full picture is
visible: aggregate IoU should remain near 1.0 at all resolutions for a mature city.

## Implementation Notes

**Re-run strategy:** No checkpoint files were saved in Task 018 or Task 019. Re-run the
27 training jobs (+ 3 LR jobs) from the same seeds and configs. Each run is ~150s on CPU;
total ≤ 90 min. Load fold config from `runs/phase-2-5b/{fold}/{model}/seeds/{s}/run_config.json`
(for LR: `runs/phase-2-5b/{fold}/lr/run_config.json`) as the authoritative spec. Do not
re-derive fold membership.

**Where to add multi-resolution eval:** At the same point Task 019 computed delta-IoU —
the best-epoch val step. After binarising the logit output at 0.5 (same threshold as Task
019), apply `aggregate_to_blocks` to obtain predictions at 500m and 1km, apply the same
to `mask_N` and `mask_{N-5}`, then compute all metrics at each resolution.

**Script naming:** `scripts/task020_train.py` (deep models) and `scripts/task020_lr.py`.
Base these on `scripts/task019_train.py` and `scripts/task019_lr.py` — the only change is
adding `aggregate_to_blocks` and the per-resolution metric block in the eval function.
Keep all existing fields from Task 019 metrics; add a `multires` key with subkeys
`resolution_100m`, `resolution_500m`, `resolution_1km`.

**Also write:** `scripts/task020_aggregate.py` to read all seeds and write
`runs/phase-2-5b-multires/aggregate_summary.json` and `runs/phase-2-5b-multires/results.md`.

## Fold C Note

Fold C holds out 2025. The 2025 frame is the forward extrapolation of the 2015→2020 GHSL
trend — not a native GHSL epoch (GHS-BUILT-S R2023A has no native 2025 epoch). delta_N_cells
for Fold C at 100m was 23, vs 183–198 for Folds A and B. This anomalously low cell count
is likely an artefact of how 2025 was constructed: the forward-projection may be smoother
and less sparse than a true future observation would be.

Results.md must surface this prominently: if Fold C shows different behaviour (higher or
lower delta_IoU) relative to Folds A/B at any resolution, the 2025-frame limitation is the
first explanation to test, not a model property. Fold C results carry less interpretive
weight than Folds A and B. Interpret multi-resolution Fold C delta_N_blocks with this in
mind.

## Outputs

```
runs/phase-2-5b-multires/
├── results.md
├── aggregate_summary.json
├── fold_A/
│   ├── polar/seeds/{0,1,2}/   metrics.json  (Task 019 fields + multires block)
│   ├── unet/seeds/{0,1,2}/
│   ├── ca/seeds/{0,1,2}/
│   └── lr/                     metrics.json
├── fold_B/
│   └── (same)
└── fold_C/
    └── (same)
```

**metrics.json schema** (adds `multires` key; all Task 019 fields retained):

```json
{
  "task": "020-multi-resolution-diagnostic",
  "fold": "A",
  "model": "polar",
  "seed": 0,
  "multires": {
    "resolution_100m": {
      "grid_shape": [256, 256],
      "iou": 0.9963,
      "delta_N_blocks": 183,
      "delta_N_frac": 0.00279,
      "delta_iou": 0.0,
      "delta_recall": 0.0,
      "delta_precision": 0.0,
      "pred_delta_N_blocks": 0,
      "persistence_delta_iou": 0.0
    },
    "resolution_500m": {
      "block_size": 5,
      "grid_shape": [51, 51],
      "iou": ...,
      "delta_N_blocks": ...,
      "delta_N_frac": ...,
      "delta_iou": ...,
      "delta_recall": ...,
      "delta_precision": ...,
      "pred_delta_N_blocks": ...,
      "persistence_delta_iou": 0.0
    },
    "resolution_1km": {
      "block_size": 10,
      "grid_shape": [25, 25],
      "iou": ...,
      "delta_N_blocks": ...,
      "delta_N_frac": ...,
      "delta_iou": ...,
      "delta_recall": ...,
      "delta_precision": ...,
      "pred_delta_N_blocks": ...,
      "persistence_delta_iou": 0.0
    }
  }
}
```

**aggregate_summary.json** reports per-fold, per-architecture, per-resolution:
- delta_N_blocks (ground truth, same across seeds per fold)
- delta_N_frac
- mean ± std delta_IoU across 3 seeds
- cross-fold mean delta_IoU
- decision tier (per resolution, using same thresholds as Task 019)

## Decision Rule (Pre-Specified)

Evaluated per-resolution, per-architecture, cross-fold mean delta_IoU:

| Tier | Condition | Action |
|------|-----------|--------|
| **Positive (1km)** | Any arch: 1km cross-fold mean delta_IoU ≥ 0.10 | Models learn spatial patterns invisible at 100m → route Step 2a (Phase 3 multi-city). |
| **Weak signal (1km)** | Any arch: 1km cross-fold mean delta_IoU ∈ (0.01, 0.10) | Non-zero but below suggestive — note the finding explicitly, architect decides whether it changes routing. |
| **Conclusive no-win** | All archs: 1km cross-fold mean delta_IoU ≤ 0.01 | Single-city spatial forecasting is conclusively dead at all resolutions → route Step 2b (aggregate-area). |

Also report 500m and 100m tiers as supporting context. 100m should replicate Task 019
(all delta_IoU ≈ 0 — verifies the re-run is identical). If 100m numbers disagree with
Task 019, flag immediately before interpreting 500m/1km.

**Cross-check assertion:** 100m delta_N_cells in this task must match Task 019 exactly
(Fold A: 183, Fold B: 198, Fold C: 23). If any fold shows a different value, stop and
investigate before reporting 500m/1km results.

**Fold B down-weight:** Fold B has only one non-excluded future training point. If 1km
shows non-zero delta_IoU on Fold B only, do not use that as the routing signal. Folds A
and C are the load-bearing results.

**Fold C interpretation:** If Fold C shows anomalous behaviour at any resolution, attribute
to the 2025-frame limitation before attributing to the model. The 23-cell Fold C anomaly
(vs 183–198 for Folds A/B) is itself a data construction artefact, not a property of 2025
vs 2015/2020 as holdout years.

## results.md Required Sections

1. **Pre-registered prediction** (this section, verbatim — do not edit after running)
2. **delta_N_blocks per fold per resolution** — the most important table in the report.
   Shows how signal density changes with resolution. Report in a single table:

   | Fold | Holdout | 100m blocks changed | 100m frac | 500m blocks changed | 500m frac | 1km blocks changed | 1km frac |
   |------|---------|--------------------|-----------|--------------------|-----------|-------------------|----------|

3. **delta_IoU table** — per arch, per resolution, per fold (mean±std), cross-fold mean,
   tier. One table per resolution, stacked vertically. Resolution 100m first (cross-check
   vs Task 019), then 500m, then 1km.
4. **pred_delta_N_blocks** — how many blocks each model predicted as changed, per resolution.
   If this is 0 everywhere at 1km, the model truly outputs no growth signal at any scale.
5. **Routing decision** — single sentence: "routes to Step 2a" or "routes to Step 2b" based
   on the 1km decision tier, with the number that drove the decision.
6. **Fold C and Fold B caveats** — standard language per this brief.
7. **Comparison to pre-registered prediction** — did results match or contradict?
8. **Analytical note on why 100m and 1km delta_N differ** — spell out the math:
   183 changed 100m cells → how many 1km blocks are expected to contain ≥1 changed cell
   if cells are randomly distributed? Upper bound: min(183, 625) = 183 blocks (one per
   block); lower bound if clustered: could be 1 block. Report actual Fold A 1km delta_N_blocks
   and compare to this theoretical range to characterise whether Paris growth is spatially
   clustered or dispersed.

## Reviewers

**@ml-reviewer:**
(a) 100m metrics must replicate Task 019 within floating-point tolerance — flag any
    discrepancy > 1e-6 in delta_N_cells or delta_IoU.
(b) `aggregate_to_blocks` is applied identically to mask_N, mask_{N-5}, and pred_N_binary.
    Mixing aggregated and non-aggregated arrays is a bug — check the eval code explicitly.
(c) Persistence delta_IoU is 0.0 at ALL three resolutions — assert explicitly in code and
    verify in results.md.
(d) Decision rule applied to 1km results per the pre-specified table above. 100m and 500m
    are supporting context, not the routing signal.
(e) Fold C results flagged with the 2025-frame caveat; Fold B results down-weighted.
(f) Pre-registered prediction comparison is present in results.md — confirm it ran before
    results were seen.
(g) The routing decision sentence is present and clear: Step 2a or Step 2b.

**@data-validator:**
(a) Each run's fold config is loaded from the Task 018 run_config.json — not re-derived.
    Confirm fold, seed, holdout_year, val_lag_idx match Task 018 records for every
    (fold, arch, seed) triple.
(b) `delta_N_blocks` is the same for all seeds within a fold at each resolution — it is
    a property of the data, not the model. Flag any within-fold inconsistency.
(c) 100m `delta_N_cells` matches Task 019 exactly: A=183, B=198, C=23. Flag if not.
(d) Input file hashes in run_config.json match Task 018 hashes (same paris_urban_stack.npy).
(e) `aggregate_to_blocks` cropping is consistent: 255×255 crop for 500m (51×51 blocks),
    250×250 crop for 1km (25×25 blocks). Verify no off-by-one differences across runs.
(f) `aggregate_summary.json` is internally consistent with per-run metrics.json files.
(g) Persistence delta_IoU field is 0.0000 in every metrics.json at every resolution.

## Effort

~3 hours. Re-run 30 jobs (27 deep + 3 LR), each ~150s. The only code change vs Task 019 is
`aggregate_to_blocks` + per-resolution metric block in eval. Write aggregate + results scripts.

## Dependencies

- Task 018 complete ✓ (run_config.json files provide the fold spec)
- Task 019 complete ✓ (pre-registered prediction and delta_N ground truth verified)
- `paris_urban_stack.npy` unchanged from Tasks 018/019 ✓

## Handoff

When `runs/phase-2-5b-multires/results.md` is complete, report the 1km routing decision to
@architect as a single sentence:

> "1km cross-fold mean delta_IoU = [X] for [best arch]; routes to Step [2a/2b]."

Then attach the Section 2 delta_N_blocks table from results.md (the most important numbers).
Do not summarise or interpret beyond what the table shows — the routing decision is the
deliverable.
