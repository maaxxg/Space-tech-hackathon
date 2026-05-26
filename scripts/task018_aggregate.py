"""Task 018 — Path B: GHSL-Holdout Evaluation (aggregation script).

Reads all seed outputs from runs/phase-2-5b/, computes per-fold per-architecture
statistics, and writes:
  - runs/phase-2-5b/aggregate_summary.json
  - runs/phase-2-5b/results.md

Usage:
    python scripts/task018_aggregate.py
    python scripts/task018_aggregate.py --runs-dir runs/phase-2-5b

Expects the following structure (from task018_train.py and task018_lr.py):
    runs/phase-2-5b/
    ├── fold_A/polar/seeds/{0,1,2}/metrics.json
    ├── fold_A/unet/seeds/{0,1,2}/metrics.json
    ├── fold_A/ca/seeds/{0,1,2}/metrics.json
    ├── fold_A/lr/metrics.json
    ├── fold_B/ (same)
    └── fold_C/ (same)

Produces aggregate_summary.json + results.md with the exact table format
specified in the Task 018 brief.
"""

import os, sys, json, argparse, datetime
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

FOLDS         = ["A", "B", "C"]
FOLD_YEARS    = {"A": 2015, "B": 2020, "C": 2025}
DEEP_MODELS   = ["polar", "unet", "ca"]
MODEL_LABELS  = {"polar": "Polar+LSTM", "unet": "U-Net+FiLM", "ca": "CA"}
N_SEEDS       = 3   # seeds 0, 1, 2

# Trivial-solution threshold: if |model_iou - persistence_iou| <= this, flag
TRIVIAL_THRESHOLD = 0.01

# Decision rule thresholds
CLEAR_WIN_MARGIN  = 0.05
SUGGESTIVE_MARGIN = 0.03


def load_seed_metrics(runs_dir, fold, model, seed):
    """Load metrics.json for one (fold, model, seed). Returns None if missing."""
    p = os.path.join(runs_dir, f"fold_{fold}", model, "seeds", str(seed), "metrics.json")
    if not os.path.exists(p):
        return None
    return json.load(open(p))


def load_seed_config(runs_dir, fold, model, seed):
    p = os.path.join(runs_dir, f"fold_{fold}", model, "seeds", str(seed), "run_config.json")
    if not os.path.exists(p):
        return None
    return json.load(open(p))


def load_lr_metrics(runs_dir, fold):
    p = os.path.join(runs_dir, f"fold_{fold}", "lr", "metrics.json")
    if not os.path.exists(p):
        return None
    return json.load(open(p))


def get_persistence_iou(runs_dir, fold):
    """Read persistence IoU from any seed that completed, or from LR run."""
    # Try deep model seeds first
    for model in DEEP_MODELS:
        for seed in range(N_SEEDS):
            m = load_seed_metrics(runs_dir, fold, model, seed)
            if m and "aggregate" in m and "persistence_iou" in m["aggregate"]:
                return float(m["aggregate"]["persistence_iou"])
    # Fall back to LR run
    lr = load_lr_metrics(runs_dir, fold)
    if lr and "aggregate" in lr and "persistence_iou" in lr["aggregate"]:
        return float(lr["aggregate"]["persistence_iou"])
    return None


def collect_deep_ious(runs_dir, fold, model):
    """Returns list of per-seed primary holdout IoUs (up to N_SEEDS)."""
    ious = []
    for seed in range(N_SEEDS):
        m = load_seed_metrics(runs_dir, fold, model, seed)
        if m and "aggregate" in m:
            iou = m["aggregate"].get("primary_holdout_iou")
            if iou is not None:
                ious.append(float(iou))
    return ious


def collect_deep_diagnostics(runs_dir, fold, model, seed):
    """Get secondary diagnostics from one seed."""
    m  = load_seed_metrics(runs_dir, fold, model, seed)
    rc = load_seed_config(runs_dir, fold, model, seed)
    if m is None:
        return None
    agg = m.get("aggregate", {})
    result = {
        "iou":                 agg.get("primary_holdout_iou"),
        "recall":              agg.get("primary_holdout_recall"),
        "precision":           agg.get("primary_holdout_precision"),
        "area_ratio":          agg.get("area_ratio_pred_over_label"),
        "predicted_area_frac": agg.get("predicted_area_frac"),
        "label_area_frac":     agg.get("label_area_frac"),
        "trivial_solution":    agg.get("trivial_solution_flag"),
    }
    # area_loss at convergence from run_config
    if rc:
        result["area_loss_at_convergence"] = rc.get("area_loss_at_convergence")
    return result


def apply_trivial_override(model_iou_mean, persistence_iou):
    """Returns True if the model should be flagged as a trivial solution."""
    if model_iou_mean is None or persistence_iou is None:
        return False
    return abs(model_iou_mean - persistence_iou) <= TRIVIAL_THRESHOLD


def beats_persistence(model_iou_mean, persistence_iou, trivial_flag):
    """'beats pers.?' — Y iff model_iou > persistence_iou AND not trivial."""
    if model_iou_mean is None or persistence_iou is None:
        return False
    if trivial_flag:
        return False
    return model_iou_mean > persistence_iou


def compute_decision_rule(beats_counts, margins_by_model, trivial_flags_by_model):
    """
    beats_counts: dict {model: int}  — number of folds where model beats persistence
    margins_by_model: dict {model: [fold_margin, ...]}  (only non-trivial folds)
    trivial_flags_by_model: dict {model: {fold: bool}}

    Returns (tier, description) for each model.
    """
    results = {}
    for model in DEEP_MODELS:
        count   = beats_counts.get(model, 0)
        margins = margins_by_model.get(model, [])
        mean_margin = float(np.mean(margins)) if margins else None

        if mean_margin is None:
            results[model] = {"tier": "no_win", "reason": "no data"}
            continue

        if count == 3 and mean_margin >= CLEAR_WIN_MARGIN:
            tier = "clear_win"
            reason = f"Y on all 3 folds; mean margin={mean_margin:.4f} >= {CLEAR_WIN_MARGIN}"
        elif count >= 2 and mean_margin >= SUGGESTIVE_MARGIN:
            tier = "suggestive"
            reason = f"Y on {count}/3 folds; mean margin={mean_margin:.4f} >= {SUGGESTIVE_MARGIN}"
        else:
            reason_parts = []
            if count < 2:
                reason_parts.append(f"N on {3-count}+ folds (Y on {count}/3 only)")
            if mean_margin < SUGGESTIVE_MARGIN:
                reason_parts.append(f"mean margin={mean_margin:.4f} < {SUGGESTIVE_MARGIN}")
            tier = "no_win"
            reason = "; ".join(reason_parts) if reason_parts else f"mean margin={mean_margin:.4f}"

        results[model] = {
            "tier": tier,
            "beats_count": count,
            "mean_margin": mean_margin,
            "reason": reason,
        }
    return results


def fmt_iou(mean, std=None):
    if mean is None:
        return "N/A"
    if std is not None:
        return f"{mean:.3f}±{std:.3f}"
    return f"{mean:.3f}"


def main():
    parser = argparse.ArgumentParser(description="Task 018 aggregation")
    parser.add_argument("--runs-dir", default="runs/phase-2-5b",
                        help="Output root directory (relative to project root or absolute)")
    args = parser.parse_args()

    runs_dir = args.runs_dir if os.path.isabs(args.runs_dir) \
               else os.path.join(ROOT, args.runs_dir)

    print(f"\n[task018_aggregate] Reading from: {runs_dir}")

    # ── Collect all metrics ────────────────────────────────────────────────────
    persistence = {}
    for fold in FOLDS:
        p = get_persistence_iou(runs_dir, fold)
        if p is None:
            print(f"  WARNING: could not read persistence IoU for fold {fold}")
        persistence[fold] = p

    # Per-model, per-fold: list of seed IoUs
    deep_ious = {}   # deep_ious[model][fold] = [seed0_iou, seed1_iou, ...]
    for model in DEEP_MODELS:
        deep_ious[model] = {}
        for fold in FOLDS:
            deep_ious[model][fold] = collect_deep_ious(runs_dir, fold, model)

    lr_ious = {}  # lr_ious[fold] = float or None
    for fold in FOLDS:
        lr = load_lr_metrics(runs_dir, fold)
        if lr and "aggregate" in lr:
            lr_ious[fold] = lr["aggregate"].get("primary_holdout_iou")
        else:
            lr_ious[fold] = None

    # ── Compute per-fold per-model stats ──────────────────────────────────────
    fold_stats = {}  # fold_stats[model][fold] = {mean, std, n, trivial, beats}
    for model in DEEP_MODELS:
        fold_stats[model] = {}
        for fold in FOLDS:
            ious = deep_ious[model][fold]
            if not ious:
                fold_stats[model][fold] = {
                    "mean": None, "std": None, "n": 0,
                    "trivial": False, "beats": False, "margin": None
                }
                continue
            mean = float(np.mean(ious))
            std  = float(np.std(ious))
            trivial = apply_trivial_override(mean, persistence[fold])
            beats   = beats_persistence(mean, persistence[fold], trivial)
            margin  = float(mean - persistence[fold]) if persistence[fold] is not None else None
            fold_stats[model][fold] = {
                "mean":    mean,
                "std":     std,
                "n":       len(ious),
                "trivial": trivial,
                "beats":   beats,
                "margin":  margin,
            }

    # ── Decision rule inputs ──────────────────────────────────────────────────
    beats_counts = {}
    margins_by_model = {}
    trivial_flags_by_model = {}
    for model in DEEP_MODELS:
        count   = 0
        margins = []
        trivials = {}
        for fold in FOLDS:
            fs = fold_stats[model][fold]
            trivials[fold] = fs["trivial"]
            if fs["beats"]:
                count += 1
            # Include margin only for non-trivial folds
            if not fs["trivial"] and fs["margin"] is not None:
                margins.append(fs["margin"])
        beats_counts[model]          = count
        margins_by_model[model]      = margins
        trivial_flags_by_model[model] = trivials

    decision_results = compute_decision_rule(beats_counts, margins_by_model, trivial_flags_by_model)

    # Cross-fold mean ± std for each deep model
    cross_fold_stats = {}
    for model in DEEP_MODELS:
        fold_means = [fold_stats[model][f]["mean"] for f in FOLDS
                      if fold_stats[model][f]["mean"] is not None]
        if fold_means:
            cross_fold_stats[model] = {
                "mean": float(np.mean(fold_means)),
                "std":  float(np.std(fold_means)),
            }
        else:
            cross_fold_stats[model] = {"mean": None, "std": None}

    # LR cross-fold mean
    lr_fold_vals = [lr_ious[f] for f in FOLDS if lr_ious.get(f) is not None]
    lr_cross_mean = float(np.mean(lr_fold_vals)) if lr_fold_vals else None

    # Persistence cross-fold
    pers_vals = [persistence[f] for f in FOLDS if persistence.get(f) is not None]
    pers_cross_mean = float(np.mean(pers_vals)) if pers_vals else None
    pers_cross_std  = float(np.std(pers_vals))  if len(pers_vals) > 1 else 0.0

    # ── Collect secondary diagnostics ─────────────────────────────────────────
    diag_table = {}
    for model in DEEP_MODELS:
        diag_table[model] = {}
        for fold in FOLDS:
            diag_table[model][fold] = []
            for seed in range(N_SEEDS):
                d = collect_deep_diagnostics(runs_dir, fold, model, seed)
                if d:
                    diag_table[model][fold].append(d)

    # ── Write aggregate_summary.json ──────────────────────────────────────────
    summary = {
        "task":         "018-path-b-ghsl-holdout",
        "generated_at": datetime.datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ"),
        "folds": {
            "A": {"holdout_year": 2015, "persistence_iou": persistence["A"]},
            "B": {"holdout_year": 2020, "persistence_iou": persistence["B"]},
            "C": {"holdout_year": 2025, "persistence_iou": persistence["C"]},
        },
        "persistence_cross_fold": {
            "mean": pers_cross_mean,
            "std":  pers_cross_std,
        },
        "lr": {
            f"fold_{fold}_iou": lr_ious[fold] for fold in FOLDS
        } | {"cross_fold_mean": lr_cross_mean},
        "deep_models": {},
        "decision_rule": decision_results,
        "leading_architecture": None,
    }

    for model in DEEP_MODELS:
        summary["deep_models"][model] = {
            "per_fold": {
                fold: {
                    "mean_iou": fold_stats[model][fold]["mean"],
                    "std_iou":  fold_stats[model][fold]["std"],
                    "n_seeds":  fold_stats[model][fold]["n"],
                    "trivial_solution_flag": fold_stats[model][fold]["trivial"],
                    "beats_persistence": fold_stats[model][fold]["beats"],
                    "margin": fold_stats[model][fold]["margin"],
                    "seed_ious": deep_ious[model][fold],
                }
                for fold in FOLDS
            },
            "cross_fold_mean_iou": cross_fold_stats[model]["mean"],
            "cross_fold_std_iou":  cross_fold_stats[model]["std"],
            "beats_count":         beats_counts[model],
            "decision_tier":       decision_results[model]["tier"],
        }

    # Determine leading architecture
    clear_winners = [m for m in DEEP_MODELS if decision_results[m]["tier"] == "clear_win"]
    suggestive    = [m for m in DEEP_MODELS if decision_results[m]["tier"] == "suggestive"]
    candidates    = clear_winners if clear_winners else suggestive
    if candidates:
        # Rank by mean margin (non-trivial folds)
        def ranking_key(m):
            margins = margins_by_model[m]
            mean_m  = float(np.mean(margins)) if margins else -999.0
            # Tiebreak: prefer CA (fewest params), then polar+LSTM (existing code)
            tiebreak = {"ca": 0, "polar": 1, "unet": 2}
            return (-mean_m, tiebreak.get(m, 99))
        candidates.sort(key=ranking_key)
        leading = candidates[0]
        summary["leading_architecture"] = leading
    else:
        summary["leading_architecture"] = "none — no architecture clears the decision rule"

    summary_path = os.path.join(runs_dir, "aggregate_summary.json")
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"  [aggregate] written: {summary_path}")

    # ── Write results.md ──────────────────────────────────────────────────────
    now_utc = datetime.datetime.utcnow().strftime("%Y-%m-%d %H:%M UTC")

    # Headline table rows
    def beats_marker(model, fold):
        fs = fold_stats[model][fold]
        if fs["mean"] is None:
            return "—"
        if fs["trivial"]:
            return "T†"   # trivial solution
        return "Y" if fs["beats"] else "N"

    def lr_beats(fold):
        lr_iou = lr_ious.get(fold)
        p_iou  = persistence.get(fold)
        if lr_iou is None or p_iou is None:
            return "—"
        if abs(lr_iou - p_iou) <= TRIVIAL_THRESHOLD:
            return "T†"
        return "Y" if lr_iou > p_iou else "N"

    # Secondary diagnostics table
    def fmt_diag(model, fold):
        diags = diag_table[model][fold]
        if not diags:
            return "N/A"
        area_losses = [d["area_loss_at_convergence"] for d in diags
                       if d.get("area_loss_at_convergence") is not None]
        recalls     = [d["recall"]    for d in diags if d.get("recall") is not None]
        precisions  = [d["precision"] for d in diags if d.get("precision") is not None]
        area_ratios = [d["area_ratio"] for d in diags if d.get("area_ratio") is not None]
        trivials    = [d["trivial_solution"] for d in diags]

        al_str  = f"{np.mean(area_losses):.5f}" if area_losses else "N/A"
        rec_str = f"{np.mean(recalls):.4f}"      if recalls     else "N/A"
        pr_str  = f"{np.mean(precisions):.4f}"   if precisions  else "N/A"
        ar_str  = f"{np.mean(area_ratios):.3f}"  if area_ratios else "N/A"
        triv_str = "YES" if any(trivials) else "no"
        return f"area_loss={al_str} recall={rec_str} prec={pr_str} area_ratio={ar_str} trivial={triv_str}"

    # Decision rule outcome sentence
    def decision_sentence(model):
        d = decision_results[model]
        tier = d["tier"]
        if tier == "clear_win":
            return (f"**CLEAR WIN** — {MODEL_LABELS[model]} beats persistence on all 3 folds "
                    f"with mean margin {d.get('mean_margin', 0):.4f} >= {CLEAR_WIN_MARGIN}. "
                    f"Phase 3 unlocked.")
        elif tier == "suggestive":
            return (f"**SUGGESTIVE** — {MODEL_LABELS[model]} beats persistence on "
                    f"{d.get('beats_count', 0)}/3 folds "
                    f"with mean margin {d.get('mean_margin', 0):.4f} >= {SUGGESTIVE_MARGIN}. "
                    f"Architect decides before Phase 3.")
        else:
            return (f"**NO WIN** — {MODEL_LABELS[model]}: {d.get('reason', '')}. "
                    f"Phase 3 does not unlock. Scope conversation required.")

    # Leading architecture sentence
    lead_arch = summary["leading_architecture"]
    if lead_arch in DEEP_MODELS:
        lead_sentence = (
            f"Leading architecture: **{MODEL_LABELS[lead_arch]}** "
            f"(decision tier: {decision_results[lead_arch]['tier']}, "
            f"mean margin over persistence = "
            f"{decision_results[lead_arch].get('mean_margin', 0):.4f})."
        )
    else:
        lead_sentence = "No architecture achieved a clear win or suggestive result."

    # Per-architecture fold-to-fold consistency
    consistency_rows = []
    for model in DEEP_MODELS:
        fold_means = [fold_stats[model][f]["mean"] for f in FOLDS]
        fold_stds  = [fold_stats[model][f]["std"]  for f in FOLDS]
        non_none   = [m for m in fold_means if m is not None]
        if len(non_none) >= 2:
            between_fold_std = float(np.std(non_none))
            consistency_rows.append(
                f"| {MODEL_LABELS[model]} | "
                f"{fmt_iou(fold_means[0], fold_stds[0])} | "
                f"{fmt_iou(fold_means[1], fold_stds[1])} | "
                f"{fmt_iou(fold_means[2], fold_stds[2])} | "
                f"{between_fold_std:.4f} |"
            )
        else:
            consistency_rows.append(
                f"| {MODEL_LABELS[model]} | N/A | N/A | N/A | N/A |"
            )

    # Fold-level missing data report
    missing_runs = []
    for fold in FOLDS:
        for model in DEEP_MODELS:
            for seed in range(N_SEEDS):
                p = os.path.join(runs_dir, f"fold_{fold}", model, "seeds", str(seed), "metrics.json")
                if not os.path.exists(p):
                    missing_runs.append(f"fold_{fold}/{model}/seeds/{seed}")
        lr_p = os.path.join(runs_dir, f"fold_{fold}", "lr", "metrics.json")
        if not os.path.exists(lr_p):
            missing_runs.append(f"fold_{fold}/lr")

    missing_section = ""
    if missing_runs:
        missing_section = (
            "\n> **WARNING**: The following runs are missing — results above are incomplete:\n"
            + "\n".join(f"> - `{r}`" for r in missing_runs)
            + "\n"
        )

    # Full results.md
    md = f"""# Task 018 — Path B: GHSL-Holdout Evaluation Results

**Generated:** {now_utc}

---

## 1. Context and Framing

This evaluation implements Path B, selected after the Phase 2.5b diagnostic confirmed
that IoU = 0.316 against the 2026 SAR label is the inter-sensor agreement coefficient,
not a model quality ceiling. SAR and GHSL masks disagree at the sensor level; evaluating
a GHSL-trained model against a SAR-canonical label is a sensor-modality comparison, not
a forecast accuracy test.

**Path B reframing:** evaluate all three Phase 2.5 architectures on held-out native GHSL
epochs. Three-fold cross-validation: hold out 2015, 2020, 2025 in turn. Within each fold,
exclude interpolated years derived from the held-out epoch to prevent leakage.

**2026 retired from primary metric.** It appears only in the required footnote below.

---

## 2. Per-Fold Persistence Baselines

The persistence baseline is `IoU(mask_{{N-5}}, mask_{{N}})` — the previous native GHSL
epoch as the prediction. This is the correct comparator: what you would predict knowing
only the state 5 years ago. Using `IoU(mask_{{N-1}}, mask_{{N}})` would give an
artificially inflated baseline (≈0.95+) because year N-1 is interpolated from N.

| Fold | Holdout Epoch | Persistence = IoU(prev_native, holdout) |
|------|--------------|------------------------------------------|
| A    | 2015         | {fmt_iou(persistence.get('A'))} |
| B    | 2020         | {fmt_iou(persistence.get('B'))} |
| C    | 2025         | {fmt_iou(persistence.get('C'))} |
| —    | Cross-fold   | {fmt_iou(pers_cross_mean, pers_cross_std)} |

---

## 3. Headline Cross-Validated IoU Table (Primary Metric)
{missing_section}
All "beats pers.?" comparisons are **per-fold** (architecture's 3-seed mean vs
persistence on that fold). "T†" = trivial-solution flag fired (|model_iou − persistence_iou| ≤ 0.01).

| Architecture | Fold A IoU (2015) | beats pers.? | Fold B IoU (2020) | beats pers.? | Fold C IoU (2025) | beats pers.? | Mean ± std |
|---|---|:---:|---|:---:|---|:---:|---|
| Persistence | {fmt_iou(persistence.get('A'))} | — | {fmt_iou(persistence.get('B'))} | — | {fmt_iou(persistence.get('C'))} | — | {fmt_iou(pers_cross_mean, pers_cross_std)} |
| LR† | {fmt_iou(lr_ious.get('A'))} | {lr_beats('A')} | {fmt_iou(lr_ious.get('B'))} | {lr_beats('B')} | {fmt_iou(lr_ious.get('C'))} | {lr_beats('C')} | {fmt_iou(lr_cross_mean)} |
| Polar+LSTM | {fmt_iou(fold_stats['polar']['A']['mean'], fold_stats['polar']['A']['std'])} | {beats_marker('polar', 'A')} | {fmt_iou(fold_stats['polar']['B']['mean'], fold_stats['polar']['B']['std'])} | {beats_marker('polar', 'B')} | {fmt_iou(fold_stats['polar']['C']['mean'], fold_stats['polar']['C']['std'])} | {beats_marker('polar', 'C')} | {fmt_iou(cross_fold_stats['polar']['mean'], cross_fold_stats['polar']['std'])} |
| U-Net+FiLM | {fmt_iou(fold_stats['unet']['A']['mean'], fold_stats['unet']['A']['std'])} | {beats_marker('unet', 'A')} | {fmt_iou(fold_stats['unet']['B']['mean'], fold_stats['unet']['B']['std'])} | {beats_marker('unet', 'B')} | {fmt_iou(fold_stats['unet']['C']['mean'], fold_stats['unet']['C']['std'])} | {beats_marker('unet', 'C')} | {fmt_iou(cross_fold_stats['unet']['mean'], cross_fold_stats['unet']['std'])} |
| CA | {fmt_iou(fold_stats['ca']['A']['mean'], fold_stats['ca']['A']['std'])} | {beats_marker('ca', 'A')} | {fmt_iou(fold_stats['ca']['B']['mean'], fold_stats['ca']['B']['std'])} | {beats_marker('ca', 'B')} | {fmt_iou(fold_stats['ca']['C']['mean'], fold_stats['ca']['C']['std'])} | {beats_marker('ca', 'C')} | {fmt_iou(cross_fold_stats['ca']['mean'], cross_fold_stats['ca']['std'])} |

†LR: per-pixel LogisticRegression (random_state=0), same clean-lag inputs as deep models
(lag-1=mask_{{N-5}}, lag-2=mask_{{N-10}}, lag-3=mask_{{N-15}}) + 7 static priors.
Single run per fold (deterministic). Reported as reference context only — not subject to
the three-tier decision rule.

T† (trivial-solution flag): |model_iou − persistence_iou| ≤ {TRIVIAL_THRESHOLD}. If fired,
that fold is excluded from margin calculation and beats-persistence count.

---

## 4. Per-Architecture Fold-to-Fold Consistency

Seed-level std measures variance across seeds within a fold. Between-fold std measures
how stable the result is across different held-out epochs. High between-fold std indicates
the result depends heavily on which epoch is held out — relevant to generalisability.

| Architecture | Fold A IoU (mean±std) | Fold B IoU | Fold C IoU | Between-fold std |
|---|---|---|---|---|
{chr(10).join(consistency_rows)}

---

## 5. Required Secondary Diagnostics

For every (fold, architecture), the following diagnostics are recorded per seed.
Values below are means across seeds 0, 1, 2.

`area_loss`: MSE between predicted and label urban area fraction. Near-zero = area
constraint is satisfied; large = model predicts wrong total area.

`area_ratio`: predicted_area / label_area. 1.0 = exact area match. >1 = over-prediction.

`trivial=YES` confirms the model is likely copying lag-1 (mask_{{N-5}}) rather than
learning a growth pattern — same failure mode as the Phase 2.5 persistence-copy attractor.

| Architecture | Fold | Diagnostics (mean across 3 seeds) |
|---|---|---|
| Polar+LSTM | A | {fmt_diag('polar', 'A')} |
| Polar+LSTM | B | {fmt_diag('polar', 'B')} |
| Polar+LSTM | C | {fmt_diag('polar', 'C')} |
| U-Net+FiLM | A | {fmt_diag('unet', 'A')} |
| U-Net+FiLM | B | {fmt_diag('unet', 'B')} |
| U-Net+FiLM | C | {fmt_diag('unet', 'C')} |
| CA | A | {fmt_diag('ca', 'A')} |
| CA | B | {fmt_diag('ca', 'B')} |
| CA | C | {fmt_diag('ca', 'C')} |

---

## 6. Decision Rule Outcome

{lead_sentence}

Per-architecture tier:

{chr(10).join(f'- {decision_sentence(m)}' for m in DEEP_MODELS)}

**Decision rule applied (three-tier table):**

| Tier | Condition | Action |
|------|-----------|--------|
| Clear win | Y on all 3 folds; mean margin ≥ {CLEAR_WIN_MARGIN} | Adopt leading architecture. Unlock Phase 3. |
| Suggestive | Y on 2/3 folds; mean margin ≥ {SUGGESTIVE_MARGIN} | Report honestly. Architect decides before Phase 3. |
| No win | N on 2+ folds; OR mean margin < {SUGGESTIVE_MARGIN} | Scope conversation required. Phase 3 does not unlock. |

Trivial-solution override: if |model_iou − persistence_iou| ≤ {TRIVIAL_THRESHOLD} for any fold,
that fold is excluded from both the Y/N count and margin calculation.

---

## 7. SAR-2026 Footnote (Required)

For reference, the model applied to 2026 achieves IoU ≈ 0.316 against the SAR_2026 label.
This equals the inter-sensor agreement coefficient (IoU between any GHSL-derived prediction
and the SAR mask), confirming the 2026 label is not an informative evaluation signal for a
GHSL-trained model. Not reported as a primary metric.

---

## 8. Dataset Limitations and Known Caveats

1. **10-epoch small dataset.** GHS-BUILT-S R2023A has native epochs at 1975, 1980, 1985,
   1990, 1995, 2000, 2005, 2010, 2015, 2020 — 10 real observations. The 2025 frame is a
   forward extrapolation treated as a synthetic native epoch. Cross-validated results across
   10 native epochs have high intrinsic variance. Three folds help but do not fully compensate.

2. **Interpolated secondary targets.** The ±5-year secondary IoU window reported in
   `per_year` metrics uses interpolated frames derived from the native epochs. These targets
   are not independent ground truth and are provided as context only. Do not compare to
   the primary holdout IoU.

3. **2026 inter-sensor note.** The SAR-2026 label is a Sentinel-1 false-colour composite
   thresholded on the R channel — a visualisation product, not raw backscatter. IoU against
   this label is bounded by the inter-sensor agreement (~0.316) regardless of model quality.
   This is documented as a known limitation in `data/raw/satellite-images/README.md`.

4. **Clean-lag convention.** At val time, lag-1 is the previous native epoch (5 years prior),
   not the adjacent interpolated year. Using interpolated lags would produce an artificially
   high IoU (~0.95+) because the interpolated frame is a linear blend of the holdout and the
   previous native epoch. The clean-lag design is the honest comparator.

5. **Fold B (holdout 2020) train set has only one non-excluded future point (2025, index 50).**
   This means the model has seen only one sample from the post-2015 period in training for
   Fold B. Fold B results may be less stable than Folds A and C.
"""

    results_path = os.path.join(runs_dir, "results.md")
    with open(results_path, "w", encoding="utf-8") as f:
        f.write(md)
    print(f"  [aggregate] results.md written: {results_path}")

    # ── Print summary ──────────────────────────────────────────────────────────
    print(f"\n{'='*70}")
    print("  Task 018 Aggregation Summary")
    print(f"  Persistence: A={fmt_iou(persistence.get('A'))}  "
          f"B={fmt_iou(persistence.get('B'))}  C={fmt_iou(persistence.get('C'))}")
    for model in DEEP_MODELS:
        print(f"  {MODEL_LABELS[model]:12s}: "
              f"A={fmt_iou(fold_stats[model]['A']['mean'], fold_stats[model]['A']['std'])} "
              f"({beats_marker(model,'A')}) | "
              f"B={fmt_iou(fold_stats[model]['B']['mean'], fold_stats[model]['B']['std'])} "
              f"({beats_marker(model,'B')}) | "
              f"C={fmt_iou(fold_stats[model]['C']['mean'], fold_stats[model]['C']['std'])} "
              f"({beats_marker(model,'C')})  "
              f"→ {decision_results[model]['tier'].upper()}")
    print(f"  Leading architecture: {summary['leading_architecture']}")
    if missing_runs:
        print(f"\n  WARNING: {len(missing_runs)} run(s) missing — results incomplete.")
        for r in missing_runs[:5]:
            print(f"    - {r}")
        if len(missing_runs) > 5:
            print(f"    ... and {len(missing_runs)-5} more")
    print(f"{'='*70}\n")


if __name__ == "__main__":
    main()
