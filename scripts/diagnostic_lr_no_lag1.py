"""
Diagnostic: LR baseline on 2026 WITHOUT lag-1 features.

Purpose: Determine whether 0.316 is the persistence floor (IoU of lag-1 copy
against the 2026 SAR label) or whether 0.316 is a ceiling achievable from
features + lag. Runs three comparisons:

  1. Persistence: IoU(urban_2025, urban_2026) — direct persistence floor
  2. LR WITH lag-1,2,3 + static priors    — full feature set
  3. LR WITHOUT lag-1 (lag-2,3 + priors)  — lag-1 removed

If LR-no-lag1 collapses to e.g. 0.05–0.15, then 0.316 = persistence floor
and all deep architectures that achieve 0.316 are persistence-copying.

If LR-no-lag1 still scores ~0.316, then 0.316 is achievable from other
features alone and the diagnosis is different.

Usage:
    python scripts/diagnostic_lr_no_lag1.py

Requires: data/processed/paris_urban_stack.npy, static_priors.npy
"""

import os, json
import numpy as np
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from scipy.ndimage import uniform_filter

ROOT     = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "processed"

ALL_YEARS  = list(range(1975, 2027))   # 52 years
T          = len(ALL_YEARS)
TRAIN_IDX  = list(range(0, 40))        # 1975–2014
VAL_IDX    = list(range(40, 52))       # 2015–2026
VAL_YEARS  = [ALL_YEARS[i] for i in VAL_IDX]
H = W      = 256
N_PRIORS   = 7


def iou(pred: np.ndarray, target: np.ndarray) -> float:
    p = (pred >= 0.5).astype(np.int32)
    t = target.astype(np.int32)
    tp = int((p & t).sum())
    fp = int((p & (1 - t)).sum())
    fn = int(((1 - p) & t).sum())
    return tp / (tp + fp + fn + 1e-8)


def build_features(urban_stack, priors_chw, t_idx, include_lag1=True):
    """
    Build per-pixel feature vector for timestep t_idx.
    With include_lag1=True:  [lag1, lag2, lag3, prior_0..6]  = 10 features
    With include_lag1=False: [lag2, lag3, prior_0..6]         = 9 features
    """
    assert t_idx >= 3
    lag1 = urban_stack[t_idx - 1].astype(np.float32).ravel()
    lag2 = urban_stack[t_idx - 2].astype(np.float32).ravel()
    lag3 = urban_stack[t_idx - 3].astype(np.float32).ravel()
    priors_flat = priors_chw.reshape(N_PRIORS, H * W).T  # [H*W, 7]
    if include_lag1:
        return np.concatenate([lag1[:, None], lag2[:, None], lag3[:, None], priors_flat], axis=1)
    else:
        return np.concatenate([lag2[:, None], lag3[:, None], priors_flat], axis=1)


def run_lr(urban_stack, priors_chw, include_lag1=True):
    """Train LR on train set, evaluate per-year on val set. Return dict year->iou."""
    X_parts, y_parts = [], []
    for t in TRAIN_IDX:
        if t < 3:
            continue
        X_parts.append(build_features(urban_stack, priors_chw, t, include_lag1))
        y_parts.append(urban_stack[t].astype(np.int32).ravel())

    X_train = np.concatenate(X_parts, axis=0)
    y_train = np.concatenate(y_parts, axis=0)

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)

    clf = LogisticRegression(penalty="l2", C=1.0, solver="lbfgs",
                             max_iter=1000, tol=1e-4, random_state=0)
    clf.fit(X_train_s, y_train)

    results = {}
    for i, t in enumerate(VAL_IDX):
        X_val = scaler.transform(build_features(urban_stack, priors_chw, t, include_lag1))
        proba = clf.predict_proba(X_val)[:, 1].reshape(H, W)
        target = urban_stack[t].astype(np.int32)
        results[VAL_YEARS[i]] = iou(proba, target)

    return results


def main():
    urban_stack = np.load(DATA_DIR / "paris_urban_stack.npy").astype("float32")
    priors_chw  = np.load(DATA_DIR / "static_priors.npy").astype("float32")
    assert urban_stack.shape == (T, H, W), f"urban_stack shape mismatch: {urban_stack.shape}"
    assert priors_chw.shape  == (N_PRIORS, H, W), f"priors shape mismatch: {priors_chw.shape}"

    # 1. Direct persistence floor for 2026: IoU(urban_2025, urban_2026)
    idx_2026 = ALL_YEARS.index(2026)
    persistence_2026 = iou(urban_stack[idx_2026 - 1], urban_stack[idx_2026])
    print(f"\n--- DIAGNOSTIC: LR without lag-1 ---")
    print(f"\n[1] Persistence IoU for 2026 (urban_2025 vs urban_2026): {persistence_2026:.6f}")

    # 2. LR with lag-1,2,3
    print("\n[2] Training LR WITH lag-1 (lag-1,2,3 + 7 priors = 10 features) ...")
    lr_with = run_lr(urban_stack, priors_chw, include_lag1=True)
    print(f"    2026 IoU: {lr_with[2026]:.6f}")
    cat_a_ious = [lr_with[y] for y in [2015, 2020, 2025]]
    print(f"    Cat-A IoU (2015,2020,2025): {[f'{v:.4f}' for v in cat_a_ious]}")

    # 3. LR WITHOUT lag-1
    print("\n[3] Training LR WITHOUT lag-1 (lag-2,3 + 7 priors = 9 features) ...")
    lr_without = run_lr(urban_stack, priors_chw, include_lag1=False)
    print(f"    2026 IoU: {lr_without[2026]:.6f}")
    cat_a_ious_no = [lr_without[y] for y in [2015, 2020, 2025]]
    print(f"    Cat-A IoU (2015,2020,2025): {[f'{v:.4f}' for v in cat_a_ious_no]}")

    print("\n--- INTERPRETATION ---")
    delta = lr_without[2026] - lr_with[2026]
    print(f"  Lag-1 contribution to 2026 IoU: {delta:+.4f}")
    print(f"  Persistence floor: {persistence_2026:.6f}")
    print(f"  LR with lag-1:     {lr_with[2026]:.6f}")
    print(f"  LR without lag-1:  {lr_without[2026]:.6f}")

    if lr_without[2026] < 0.20:
        conclusion = (
            "CONFIRMED: 0.316 is the persistence floor. "
            "Without lag-1, LR collapses. All deep architectures achieving 0.316 "
            "are persistence-copying urban_2025 as their 2026 prediction."
        )
    elif abs(lr_without[2026] - lr_with[2026]) < 0.05:
        conclusion = (
            "UNEXPECTED: LR scores ~0.316 even without lag-1. "
            "0.316 may be achievable from static priors alone — different diagnostic picture."
        )
    else:
        conclusion = (
            f"PARTIAL: lag-1 accounts for {abs(delta):.3f} IoU on 2026. "
            "Lag-1 is important but not the whole story."
        )
    print(f"\n  Conclusion: {conclusion}")

    out = {
        "persistence_2026": float(persistence_2026),
        "lr_with_lag1_2026": float(lr_with[2026]),
        "lr_without_lag1_2026": float(lr_without[2026]),
        "lr_with_lag1_cat_a": {str(y): float(lr_with[y]) for y in [2015, 2020, 2025]},
        "lr_without_lag1_cat_a": {str(y): float(lr_without[y]) for y in [2015, 2020, 2025]},
        "conclusion": conclusion,
    }
    out_path = ROOT / "runs" / "phase-2-fixes" / "diagnostic_lr_no_lag1.json"
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nResults saved to {out_path}")


if __name__ == "__main__":
    main()
