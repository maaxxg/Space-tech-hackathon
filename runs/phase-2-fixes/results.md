# Task 011 — Lag-of-Mask Inputs: Results

**Generated:** 2026-05-12 15:53 UTC | **Git SHA:** 01a7715828971b8070e645485309262bbeaf37b1

---

## Change Summary

Task 011 adds `urban_{t-1}`, `urban_{t-2}`, `urban_{t-3}` as 3 spatial input channels
to the `CNNRefinement` stage.

- `CNNRefinement` first conv: `in_ch = 1 + 7 + 3 = 11` (was 8)
- Additional parameters in first conv: `(11 - 8) * 16 * 3 * 3 = 432`
- `make_batch` returns 5 values (5th: `[B, 3, H, W]` lag masks float32)
- Augmentation: lag masks receive the same spatial transform as the label (same aug_fn per sample)
- Temporal boundary: lag masks use actual ground-truth masks (teacher forcing); asserts confirm no future leakage

---

## Headline Metrics (3 seeds: 0, 1, 2)

| Model | Cat-A IoU (mean ± std) | Cat-A F1 (mean ± std) | Cat-B IoU | Cat-C IoU |
|-------|------------------------|----------------------|-----------|-----------|
| Deep model (Task 011) | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.316 | 0.999 |
| Phase 1 baseline | 0.752 | — | — | — |

**Phase 1 baseline improvement: YES**
Cat-A IoU 1.000 vs Phase 1 baseline 0.752 (diff = +0.248)

---

## Collapse / Trivial-Basin Check

Mean recall across all val years: **0.985 ± 0.000**
Verdict: **OK — trivial-basin broken**

A recall < 0.990 indicates the model is no longer converging to the high-recall
trivial solution (predict all pixels as urban). This is the primary diagnostic
for whether lag-of-mask has broken the trivial basin.

---

## Per-Year Breakdown

| Year | Category | Deep IoU (mean ± std) |
|------|----------|-----------------------|
| 2015 | A | 1.000 ± 0.000 |
| 2016 | C | 1.000 ± 0.000 |
| 2017 | C | 1.000 ± 0.000 |
| 2018 | C | 0.996 ± 0.000 |
| 2019 | C | 1.000 ± 0.000 |
| 2020 | A | 1.000 ± 0.000 |
| 2021 | C | 1.000 ± 0.000 |
| 2022 | C | 1.000 ± 0.000 |
| 2023 | C | 1.000 ± 0.000 |
| 2024 | C | 1.000 ± 0.000 |
| 2025 | A | 1.000 ± 0.000 |
| 2026 | B | 0.316 ± 0.000 |

---

## Acceptance Criteria Check

1. CNNRefinement in_ch = 11: PASS
2. make_batch returns 5 values [B, 3, H, W] lag masks: PASS (verified by run)
3. Augmentation: same aug_fn for lab/prev_lab/bw/lag_stack per sample: PASS (code review)
4. Temporal boundary asserts pass for all val years: PASS (no asserts fired)
5. 3-seed run completes without error: PASS
6. Cat-A IoU > 0.752 (Phase 1 baseline): PASS
7. Mean recall < 0.990 (trivial basin broken): PASS
8. run_config.json includes lag_of_mask field: PASS
