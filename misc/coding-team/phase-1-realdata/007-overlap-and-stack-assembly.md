# Task 007 — GHSL/SAR overlap reconciliation and final urban stack assembly

## Goal

Compare GHSL vs SAR binary masks on the 8 overlap years (2014–2020 + 2025), produce `runs/phase-1-realdata/overlap_report.md` with per-year IoU, then assemble the final dual-source `data/processed/paris_urban_stack.npy` covering 1975–2026 (52 years).

## Context

GHSL is canonical for 1975–2025 (Task 003). SAR is canonical for 2026 (Task 006). For the overlap years the SAR mask is demoted to cross-check; disagreement is surfaced as a finding, not silenced (CLAUDE.md "What NOT to do"). After the overlap report, the binary stack from Task 003 plus the SAR-2026 mask is stitched into the final 52-year stack.

## Frame shape note

Throughout this brief, `(H, W)` denotes the project frame shape read from `data/processed/_frame.json`. By default `H = W = 256` (cell size 100m, 25.6 km extent); if Task 003's compute fallback was invoked, `H = W = 128`.

## Decisions baked in

- **Canonical assignment:**
  - 1975–2025 (51 years): GHSL canonical, source = `data/processed/_ghsl_binary_1975_2025.npy` (Task 003 intermediate).
  - 2026 (1 year): SAR canonical, source = `data/interim/sar_masks_binary/sar_E2026.npy` (Task 006).
- **Overlap years:** 2014, 2015, 2016, 2017, 2018, 2019, 2020, 2025 — 8 years where both sources have data. Note 2014, 2016, 2017, 2018, 2019 GHSL values are interpolated from native epochs; 2015, 2020, 2025 are GHSL native. The overlap report distinguishes these two cases.
- **IoU is the comparison metric.** Per-year IoU between GHSL binary and SAR binary, treating both as `[H, W]` uint8.
- **Disagreement threshold for "finding worth investigating": IoU < 0.7.** Below this, surface in the report's executive summary. Above this, document but don't escalate.
- **Geo-alignment caveat:** Task 006's SAR masks are 1:1-resized to the project frame; geo-alignment is assumed. If overlap IoU is consistently < 0.4 across overlap years (especially native GHSL epochs 2015 / 2020), surface this as evidence the assumption is broken and **the SAR cross-check is unreliable, but the GHSL canonical source is unaffected.** This is a finding, not a stop condition for Task 007 — Task 008 still proceeds against the GHSL canonical stack.
- **Final stack** is always built from canonical sources only — SAR-2026 for year 2026, GHSL for 1975–2025. The overlap report doesn't change which source is canonical.
- **Final stack year ordering:** strictly chronological, `year[i] = 1975 + i` for `i in 0..51`. So index 0 = 1975, index 51 = 2026.

## Inputs

- `data/processed/_ghsl_binary_1975_2025.npy` — `[51, H, W]` uint8 ∈ {0, 1}, from Task 003.
- `data/interim/sar_masks_binary/sar_E{2014..2026}.npy` — 13 files, from Task 006.

## Outputs

- `runs/phase-1-realdata/overlap_report.md` — required sections:
  1. **Headline table** — per overlap year (2014, 2015, 2016, 2017, 2018, 2019, 2020, 2025): columns = `year | ghsl_native_or_interp | iou_ghsl_vs_sar | f1_ghsl_vs_sar | ghsl_urban_frac | sar_urban_frac`.
  2. **Plain-English verdict** — one sentence per year for the four lowest-IoU years; one summary sentence for the rest.
  3. **Native-vs-interpolated comparison** — does IoU systematically differ between GHSL native years (2015, 2020, 2025) and interpolated years (rest)? Reported as two mean IoU numbers + plain English.
  4. **Geo-alignment finding (if applicable)** — if IoU < 0.4 on any GHSL native overlap year, state explicitly that the SAR 1:1 assumption is suspect.
  5. **Implication for Task 010 re-baseline** — does the overlap report change the canonical assignment for any year? Default answer: no, GHSL stays canonical for 1975–2025; SAR stays cross-check. State this explicitly.
  6. **CRISP-vs-GHSL 2020 sanity (carry-forward from Task 004)** — reproduce the MAFD number computed in Task 004: **2.57% mean absolute fractional difference per 1km cell** between our GHS-BUILT-S 2020 aggregated to 1km and the GHS-WUP-BUILT 2020 aggregated-back-to-1km. State explicitly that both derive from GHSL lineage (GHS-BUILT-S R2023A at 100m; GHS-WUP-R2025A = GHSL aggregated to 1km) and that the 2.57% residual is consistent with aggregation-method differences between the two releases, not a projection error. This is the second sanity check in the report — separate from the GHSL-vs-SAR overlap analysis. Do not re-compute; copy the number from Task 004's developer completion summary. Cross-reference `crisp_built.npy` and `paris_urban_stack_continuous.npy[epoch_idx=9]`.
- `data/processed/paris_urban_stack.npy` — `[52, H, W]` uint8 ∈ {0, 1}. Years 1975–2026 inclusive, chronological. Indices 0–50 from GHSL binary; index 51 from SAR-2026.
- A side-by-side overlap PNG `runs/phase-1-realdata/plots/overlap_2020.png` (the most-cited overlap year) showing GHSL-2020, SAR-2020, and their disagreement (XOR) as a 1×3 panel.

## Acceptance criteria

1. **Overlap report exists** with all six required sections in the order above. data-validator checks file presence and section headings.
2. **All 8 overlap years included** in the headline table. Numbers traceable to a small aggregation script (`runs/phase-1-realdata/overlap_compute.py` or a notebook cell — re-runnable).
3. **Final stack shape** `[52, H, W]` uint8 ∈ {0, 1} where `(H, W)` matches `_frame.json`. assert in the notebook. data-validator confirms.
4. **Year-to-index mapping verifiable.** Notebook prints `np.where(stack[i].any(...))` or similar for `i ∈ {0, 25, 50, 51}` corresponding to years `{1975, 2000, 2025, 2026}` and developer eyeballs the trend (urban area increases). Numerical assert: `stack[51].sum() > stack[0].sum()` (Paris in 2026 has more urban pixels than in 1975).
5. **No silent canonical override.** If overlap IoU is low, the canonical source for that year is still GHSL. The overlap report says so.
6. **Determinism.** Re-running produces byte-identical `paris_urban_stack.npy` and identical overlap report numbers.

## Non-goals / Later

- No averaging GHSL and SAR. Per CLAUDE.md: SAR is **demoted to cross-check** in 2014–2025; canonical assignment is unambiguous.
- No re-tuning the SAR threshold to make IoU look better. The threshold was frozen in Task 006.
- No geo-alignment fix to the SAR JPEGs. That's a Phase 2+ improvement.

## Dependencies

- Task 003 (GHSL binary stack).
- Task 006 (SAR binary masks).

## Effort

1 day.

## Reviewers

- **@data-validator** (primary): final stack shape/dtype/range matches `_frame.json`, year-index mapping, overlap report structure, determinism.
- **@ml-reviewer**: IoU computation correctness (definition, no off-by-one), honest reporting (low overlap surfaced not buried), canonical assignment unchanged regardless of disagreement.
