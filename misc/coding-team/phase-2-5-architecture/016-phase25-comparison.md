# Task 016 — Phase 2.5 Comparison Report

**Phase:** 2.5 — Architecture sanity check (gate check)  
**Priority:** Gate. Determines which architecture proceeds to Phase 3.  
**Depends on:** Task 014 (U-Net) and Task 015 (CA) both approved  
**Blocks:** Phase 3 (multi-city pretraining) — architecture choice locks in here  
**Agents:** @developer produces outputs; @ml-reviewer and @data-validator review in parallel

---

## Objective

Produce the canonical Phase 2.5 comparison: polar+LSTM (Task 011 with universal fixes re-run) vs U-Net (Task 014) vs CA (Task 015). Apply the decision rule to select the architecture for Phase 3.

**Primary comparator: 2026 SAR-canonical IoU.** Secondary: Cat-A IoU, calibration, recall, area_loss engagement. Do not invert this hierarchy.

---

## Polar+LSTM Baseline Re-run

Task 011 results used BiLSTM (not unidirectional) and lacked the universal Task 012 fixes (no spatial aug, SMOOTH_SIGMA=0.2, checkpoint by val_IoU, monotonicity + area losses). For a fair comparison, the polar+LSTM must be re-run with those fixes applied.

Create `scripts/task016_polar_train.py` based on `task011_train.py` with:
- `LSTMEncoder`: `bidirectional=False`, `out_dim=128`
- `AUGMENTATIONS = [lambda x: x]`
- `SMOOTH_SIGMA = 0.2`
- Checkpoint by `val_iou`
- `MONO_WEIGHT = 0.1`, `AREA_WEIGHT = 0.5`
- Same diagnostics CSV + JSON as Tasks 014/015
- Output: `runs/phase-2-fixes/polar_fixed/seeds/{seed}/`

Run 3 seeds (0, 1, 2). This becomes the polar baseline in the comparison table.

---

## Required Outputs

### `runs/phase-2-fixes/phase25_comparison.json`

Machine-readable comparison. Schema:

```json
{
  "primary_metric": "cat_B_iou_2026",
  "architectures": {
    "polar_fixed": {
      "cat_A_iou": [mean, std],
      "cat_B_iou": [mean, std],
      "recall_all_mean": [mean, std],
      "ece": mean,
      "brier": mean,
      "area_loss_engaged": true/false,
      "param_count": N,
      "n_seeds": 3
    },
    "unet": { ... },
    "ca": { ... }
  },
  "task011_polar_nofixes": {
    "cat_A_iou": [1.000, 0.000],
    "cat_B_iou": [0.316, 0.000],
    "note": "BiLSTM, no Task012 fixes — not the primary comparison point"
  }
}
```

### `runs/phase-2-fixes/results_phase25.md`

Sections:

1. **Framing** — what this comparison is testing; primary comparator is 2026, not Cat-A; why (persistence-copy artefact on Cat-A years); teacher-forcing scope note (same as Task 013).

2. **CASE 1 Override Record** — document the override: "Task 011 triggered CASE 1 (Cat-A ≥ 0.952) but 2026 IoU = 0.316 matching LR exactly. Override applied per plan.md standing operating procedure. Phase 2.5 runs to determine if persistence-copy is architectural or data-limited."

3. **Architecture summary table** — one row per architecture. The 2026-vs-Cat-A ratio column is the clearest single-number indicator of persistence-copy: a ratio near 0.3 means 2026 ≈ LR while Cat-A ≈ 1.0, i.e., the model only succeeds on the artefact year.

   | Architecture | Params | Cat-A IoU | 2026 IoU | 2026 vs LR delta | 2026/Cat-A ratio | Recall mean | area_loss fired? | Trivial basin? |
   |-------------|--------|-----------|---------|-----------------|-----------------|------------|----------------|---------------|
   | Polar+LSTM (fixed) | N | (result) | (result) | (result − 0.316) | 2026_iou / cat_a_iou | (result) | Y/N | Y/N |
   | U-Net + FiLM | N | (result) | (result) | (result − 0.316) | 2026_iou / cat_a_iou | (result) | Y/N | Y/N |
   | CA (learnable) | N | (result) | (result) | (result − 0.316) | 2026_iou / cat_a_iou | (result) | Y/N | Y/N |

   **Trivial basin definition for this table:** Y if (Cat-A recall ≈ 1.0 AND Cat-A precision ≈ 1.0). This means the architecture is persistence-copying on the interpolated years, same as LR. Note that all architectures may be in the trivial basin on Cat-A (that's expected given the interpolation identity) — the column's value is whether the architecture *also* escapes it on 2026 (see 2026 vs LR delta column).

   Also include: Task 011 polar (unfixed, BiLSTM) as footnote reference only — not in the primary table.

4. **2026 evidence band classification** — for each architecture, map to the three bands from Task 013:
   - ≥ LR + 0.15 (≥ 0.466): strong evidence of genuine spatial learning
   - LR + 0.05 to LR + 0.15 ([0.366, 0.466)): suggestive, interpret with other signals
   - < LR + 0.05 (< 0.366): persistence-copy dominant

5. **Per-year breakdown** — for all three architectures, same per-val-year table format as Phase 1 results.md. Emphasis on 2026 row and Cat-A rows.

6. **Trivial-solution diagnostics per architecture** — for each architecture, report:
   - Was area_loss non-trivial at convergence? (magnitude at final epoch vs first epoch)
   - At what training epoch did val_recall first drop below 0.99, if ever?
   - Cat-A recall and precision at final checkpoint (are they both ≈ 1.0? expected for all architectures given interpolation identity)
   - 2026 recall and precision at final checkpoint (this is the meaningful check — does the architecture discriminate on the clean year?)
   - **2026-vs-Cat-A ratio** for each architecture (repeat from summary table for emphasis). A ratio near 0.316 ÷ 1.000 = 0.316 means identical to Task 011 polar (no progress). A ratio > 0.5 suggests the architecture is learning something beyond persistence-copy.
   - For the CA specifically: include a **2026 spatial IoU breakdown** — compute IoU separately for each of the four quadrants (NW, NE, SW, SE) of the 256×256 frame. This detects whether CA failure on 2026 is global (equal loss everywhere → CATransition's neighbourhood is too small or context is too coarse) or regional (loss concentrated in one quadrant → SAR-2026 geo-alignment issue is localised). A 4-quadrant breakdown requires only 4 lines of numpy and gives the architect meaningful diagnostic information.

7. **Decision-rule outcome** — one of the four cases below, explicitly labelled.

8. **Architecture selected for Phase 3** — explicit statement: "Phase 3 will use: [architecture name]."

---

## Decision Rule

**Primary input:** 2026 SAR-canonical IoU for each architecture (mean across 3 seeds).

**Case A — One or more architectures reach 2026 IoU ≥ 0.466 (LR + 0.15):**
> Genuine spatial learning demonstrated on the clean year. Adopt the highest-scoring architecture. If U-Net and CA tie within 1 std, prefer CA (fewer parameters, better multi-city transfer). If polar+LSTM leads, keep it.

**Case B — One architecture leads 2026 IoU by > 0.05 over the others (in the suggestive band [0.366, 0.466)):**
> Meaningful but not strong differentiation. Adopt the leading architecture if the lead is consistent across all 3 seeds (std < 0.02). Otherwise surface for architect decision with the per-seed table.

**Case C — All three architectures stall at 2026 IoU ≤ 0.366 (< LR + 0.05), but area_loss engaged (non-trivially) during training:**
> Persistence-copy is universal on Paris despite the loss fighting it. The bottleneck is data scale (Paris alone, 52 years, one 256×256 frame), not architecture. Phase 3 multi-city pretraining may help.
>
> This is NOT a silent route to Phase 3. Required actions before proceeding:
> 1. Document explicitly in results_phase25.md: "No architecture exceeded LR on the 2026 SAR year. The model cannot be validated on the one year where ground truth is not an artefact of the interpolation scheme. Phase 3 results must be interpreted under this limitation."
> 2. Add to plan.md: Phase 3 goes ahead with CA (fewest parameters, no Paris-geometry prior, best transfer candidate) and the explicit caveat that its Phase 3 evaluation will need a held-out city where SAR or native-epoch labels are available for the clean comparison.
> 3. Architect reviews before Phase 3 starts — this is a routing decision, not a @developer decision.

**Case D — All three architectures stall at 2026 IoU ≤ 0.366 AND area_loss ≈ 0 throughout training for all three:**
> The area-constraint loss is insufficient to move any architecture off the persistence-copy attractor. This is an escalation point, not a routing decision:
>
> **Do not proceed to Phase 3 without architect sign-off.** Surface the finding and present three options:
> 1. **Re-scope loss formulation:** switch to predicting the delta mask (new urban pixels only) rather than the full mask. This removes the trivial lag-1-copy solution — the correct answer to "what is new?" is never "exactly lag-1." This may require a new Phase 2 structural fix before Phase 2.5 runs again.
> 2. **Accept as a known limitation and proceed with caveat:** the model can produce outputs but cannot be validated honestly on the one clean year available. Document for any buyer review.
> 3. **Pause the project:** if the data is this intractable, Phase 3 pretraining at scale is a large bet on an unvalidated architecture.
>
> The decision between options 1, 2, 3 belongs to the architect, not to @developer. Surface Case D as a blocker.

In all cases:
- Update `plan.md`: mark Phase 2.5 `[x]`, record decision, set Phase 3 architecture.
- State which architecture was selected and why.
- If polar+LSTM is not selected, note explicitly that the polar decoder is retired.

---

## Acceptance Criteria

1. Polar+LSTM re-run with universal fixes: 3 seeds complete, output in `runs/phase-2-fixes/polar_fixed/`.
2. `phase25_comparison.json` present with all three architectures and `task011_polar_nofixes` footnote.
3. `results_phase25.md` contains all 8 sections including CASE 1 override record and explicit architecture-selected statement.
4. Primary metric throughout is 2026 IoU — Cat-A is secondary in every table and discussion.
5. 2026 evidence band label applied to each architecture.
6. Trivial-solution diagnostics reported for all three (area_loss engagement, recall trajectory).
7. Decision-rule case labelled as CASE A/B/C/D.
8. `plan.md` updated: Phase 2.5 marked `[x]`, Phase 3 architecture locked.
9. @ml-reviewer verifies: 2026 numbers are primary, no architecture cited as winning on Cat-A alone.
10. @data-validator verifies: all three architecture outputs are in separate directories, no cross-contamination, polar_fixed numbers differ from Task 011 (BiLSTM) numbers.

---

## What NOT to do

- Do not use Task 011 polar+LSTM (BiLSTM, no Task 012 fixes) as the comparison baseline. Run `task016_polar_train.py` with the fixes.
- Do not declare a winner based on Cat-A IoU. Cat-A is the persistence-copy artefact year. The winning architecture is determined by 2026 IoU.
- Do not average Cat-A and 2026 into a single metric. They measure different things and averaging hides the persistence-copy problem.
- Do not proceed to Phase 3 before this report is approved by both reviewers.
- Do not cherry-pick seeds. All 3 seeds per architecture must be reported.
