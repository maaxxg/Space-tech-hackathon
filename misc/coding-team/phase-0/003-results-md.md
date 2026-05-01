# Task 003 — Phase 0 results.md

## Context

Tasks 001 and 002 produce per-seed metrics for the deep model and the LR baseline(s) on synthetic-label data. This task aggregates them into a single human-readable document at `runs/phase-0-baseline/results.md` that captures the Phase 0 conclusions and explicitly bounds how those conclusions may be cited.

This is a writing task, not an experiment. No new training, no new metrics — only aggregation and presentation of what Tasks 001/002 produced.

## Objective

Produce `runs/phase-0-baseline/results.md` that summarizes Phase 0 honestly and is read-and-understood-in-3-minutes.

## Scope

- New file: `runs/phase-0-baseline/results.md`.
- New plots under `runs/phase-0-baseline/plots/`:
  - reliability diagrams (one per seed, or one averaged-across-seeds — developer's call, justify in the file)
  - across-seed pixel std-dev heatmap (collapse-detection visualization from Task 001 acceptance criterion 3)
- Reads everything from `runs/phase-0-baseline/seeds/*/` and `runs/phase-0-baseline/logreg/`.
- May read but must NOT modify the per-seed artifacts.

## Non-goals / Later

- No new model training.
- No "calibration analysis suite." One reliability diagram (per seed or averaged) plus the calibration numbers (ECE and Brier are sufficient — pick both, document choice). That's it.
- No commentary on Phase 1+ plans. This file is a Phase 0 record.

## Required content (in this order)

1. **Caveat block — verbatim, at the very top:**

   > ⚠️ **Phase 0 numbers are on synthetic labels, not real GHSL.**
   >
   > These results serve three specific purposes only:
   > 1. **Collapse detection** — verifying the current model produces non-trivial output across seeds.
   > 2. **Pipeline shakedown** — confirming multi-seed training, metric recording, and LR baseline infrastructure work.
   > 3. **Worst-case floor** — the deep model is learning to invert its own data-generating process. If it doesn't even beat minimal LR on that *circular* task, the architecture is in trouble independent of data quality.
   >
   > **These numbers are NOT the project baseline.** Phase 1 re-establishes baselines on real GHSL data; those are the numbers that gate downstream phase comparisons. Do not cite Phase 0 numbers in any forward-looking claim about model quality.

2. **Run config summary** — seeds used, determinism mode (with any per-seed fallback notes from Task 001's `meta.json`), dataset hashes, dates, library versions, git commit.

3. **Headline comparison table** — one row per model, columns: mean val IoU ± std, mean val F1 ± std, ECE, Brier, runtime. Models present:
   - Deep model (Task 001)
   - LR Variant A (Task 002)
   - LR Variant B if it was run (Task 002 conditional)

4. **Per-year breakdown** — for each model, mean val IoU per year ± std across seeds. Table or grouped bar chart.

5. **Collapse-detection report (Task 001 AC #3)** — across-seed pixel-std heatmap, mean across-seed std, fraction of pixels with std < 0.01. Verdict in plain English: "collapse hiding" / "outputs differ healthily across seeds" / "intermediate — flag for Phase 1 re-check."

6. **Reliability diagrams** — embedded plot(s) plus one-paragraph interpretation.

7. **Decision-rule outcome — explicit, single sentence first, then a paragraph:**
   - Did the deep model beat LR Variant A on mean val IoU? Yes / No.
   - If Variant B was run: did the deep model beat Variant B? Yes / No.
   - Per `plan.md` Phase 0 decision rule: "If the current deep model isn't beating logistic regression even with multi-seed averaging, stop and reconsider before adding more machinery." State whether that condition fires, and what it implies for Phase 1 sequencing. Re-state that the synthetic-label nature limits how strongly any of this should be interpreted.

8. **Known caveats / what this does not tell us** — short bullet list. Synthetic labels (top of list), tiny dataset, single split, no real test set, etc.

## Acceptance criteria

1. File exists at `runs/phase-0-baseline/results.md`, all 8 sections present in the order above.
2. Caveat block is the literal first content of the file, byte-for-byte as written above.
3. Every number in the headline table traces back to a file under `runs/phase-0-baseline/seeds/` or `runs/phase-0-baseline/logreg/` — no manually-typed numbers without provenance. Developer's aggregation script (a small cell or a `.py` is fine — keep it next to the file as `runs/phase-0-baseline/aggregate.py` or an aggregation cell in `00_baseline_logreg.ipynb`) must be re-runnable.
4. Decision-rule outcome is stated unambiguously as Yes/No, not hedged.
5. Plots render (linked or embedded) in the markdown.
6. After Tasks 001, 002, 003 are complete, update `plan.md`:
   - Phase 0 status marker `[ ]` → `[x]`.
   - Append a one- or two-line note under Phase 0 with the decision-rule outcome (e.g., "Deep model beat LR-A by X IoU; LR-B not triggered. Proceed to Phase 1.").

## Reviewer focus

- **ml-reviewer:** number provenance (every cell of the headline table sourceable), honest reporting of the decision rule, no overstated conclusions, calibration metric definitions correct.
- **data-validator:** dataset hashes consistent across Task 001 and Task 002 sections; if they differ, the comparison is invalid and the file must say so. Plot files exist at the paths the markdown references.
