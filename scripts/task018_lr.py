"""Task 018 — Path B: GHSL-Holdout Evaluation (LR baseline runner).

Runs one logistic-regression baseline for a single fold.  LR is deterministic
(random_state=0) so 1 run per fold suffices (3 runs total).

Usage:
    python scripts/task018_lr.py --fold A
    python scripts/task018_lr.py --fold B
    python scripts/task018_lr.py --fold C

For each fold, fits a per-pixel LogisticRegression with:
    - lag-1 = urban_{N-5}  (previous native GHSL epoch, NOT t-1)
    - lag-2 = urban_{N-10} (two native epochs back)
    - lag-3 = urban_{N-15} (three native epochs back)
    - 7 static priors (same channels as model scripts)
    random_state=0 (deterministic)

Val: held-out native epoch only (same primary metric as deep models).
Output: runs/phase-2-5b/fold_<X>/lr/metrics.json + run_config.json
"""

import os, sys, json, time, hashlib, subprocess, argparse, warnings
import numpy as np
from scipy.ndimage import gaussian_filter

warnings.filterwarnings("ignore")

try:
    from sklearn.linear_model import LogisticRegression
    from sklearn.exceptions import ConvergenceWarning
    warnings.filterwarnings("ignore", category=ConvergenceWarning)
except ImportError:
    print("ERROR: scikit-learn not installed. Run: pip install scikit-learn")
    sys.exit(1)

# ── Paths ──────────────────────────────────────────────────────────────────────
ROOT     = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(ROOT, "data", "processed")

# ── Global timeline ────────────────────────────────────────────────────────────
ALL_YEARS = list(range(1975, 2027))
T         = len(ALL_YEARS)
H = W     = 256
N_PRIORS  = 7

def year_to_idx(y):
    return y - 1975

# ── Fold definitions (identical to task018_train.py) ──────────────────────────
FOLD_CONFIG = {
    "A": {
        "holdout_year":   2015,
        "holdout_idx":    year_to_idx(2015),
        "train_idx":      list(range(0, 36)) + list(range(45, 51)),
        "excluded_idx":   list(range(36, 45)),
        "val_lag_years":  [2010, 2005, 2000],
        "val_lag_idx":    [year_to_idx(2010), year_to_idx(2005), year_to_idx(2000)],
        "persistence_pair": (year_to_idx(2010), year_to_idx(2015)),
        "description": "holdout=2015, excluded=2011-2019",
        # LR uses native-epoch lags: lag-1=N-5, lag-2=N-10, lag-3=N-15 at val time
        # For training, each native train epoch t uses its own native-epoch lags.
        # lr_val_lag_years: same clean lags as deep model at val
        "lr_val_lag_years": [2010, 2005, 2000],
        "lr_val_lag_idx":   [year_to_idx(2010), year_to_idx(2005), year_to_idx(2000)],
    },
    "B": {
        "holdout_year":   2020,
        "holdout_idx":    year_to_idx(2020),
        "train_idx":      list(range(0, 41)) + [year_to_idx(2025)],
        "excluded_idx":   list(range(41, 50)),
        "val_lag_years":  [2015, 2010, 2005],
        "val_lag_idx":    [year_to_idx(2015), year_to_idx(2010), year_to_idx(2005)],
        "persistence_pair": (year_to_idx(2015), year_to_idx(2020)),
        "description": "holdout=2020, excluded=2016-2024",
        "lr_val_lag_years": [2015, 2010, 2005],
        "lr_val_lag_idx":   [year_to_idx(2015), year_to_idx(2010), year_to_idx(2005)],
    },
    "C": {
        "holdout_year":   2025,
        "holdout_idx":    year_to_idx(2025),
        "train_idx":      list(range(0, 46)),
        "excluded_idx":   list(range(46, 50)),
        "val_lag_years":  [2020, 2015, 2010],
        "val_lag_idx":    [year_to_idx(2020), year_to_idx(2015), year_to_idx(2010)],
        "persistence_pair": (year_to_idx(2020), year_to_idx(2025)),
        "description": "holdout=2025, excluded=2021-2024",
        "lr_val_lag_years": [2020, 2015, 2010],
        "lr_val_lag_idx":   [year_to_idx(2020), year_to_idx(2015), year_to_idx(2010)],
    },
}


# ── Leakage checks ─────────────────────────────────────────────────────────────
def check_lr_leakage(fold_cfg):
    train_idx   = fold_cfg["train_idx"]
    holdout_idx = fold_cfg["holdout_idx"]

    # Assertion 1: holdout not in training
    assert holdout_idx not in train_idx, (
        f"LEAKAGE: holdout_idx={holdout_idx} in TRAIN_IDX"
    )

    # Assertion 2: val-time lags not contaminated
    for i, lag_idx in enumerate(fold_cfg["lr_val_lag_idx"]):
        assert lag_idx in set(train_idx), (
            f"LEAKAGE: LR val lag-{i+1} idx={lag_idx} "
            f"(year {ALL_YEARS[lag_idx]}) not in TRAIN_IDX"
        )

    # Assertion 3: index 51 absent
    assert 51 not in train_idx, "index 51 (2026 SAR) must not be in TRAIN_IDX"
    assert holdout_idx != 51

    print(f"  [leakage-check LR] PASS — holdout={fold_cfg['holdout_year']}, "
          f"val_lags={fold_cfg['lr_val_lag_years']}")


# ── Utilities ──────────────────────────────────────────────────────────────────
def sha256(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()

def get_git_sha():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, cwd=ROOT
        ).decode().strip()
    except Exception:
        return "unavailable"

def get_input_hashes():
    files = ["paris_urban_stack.npy", "static_priors.npy", "feature_matrix.npy",
             "feature_matrix_forward_filled_mask.npy"]
    out = {}
    for f in files:
        fp = os.path.join(DATA_DIR, f)
        out[f] = ("sha256:" + sha256(fp)) if os.path.exists(fp) else "missing"
    return out


# ── Data loading ──────────────────────────────────────────────────────────────
def load_data():
    urban_stack = np.load(os.path.join(DATA_DIR, "paris_urban_stack.npy")).astype("float32")
    priors_np   = np.load(os.path.join(DATA_DIR, "static_priors.npy")).astype("float32")

    assert urban_stack.shape == (T, H, W)
    assert priors_np.shape   == (N_PRIORS, H, W)
    assert urban_stack.min() >= 0.0 and urban_stack.max() <= 1.0

    print(f"[data] urban_stack={urban_stack.shape}  priors={priors_np.shape}")
    return urban_stack, priors_np


# ── Feature construction for LR ───────────────────────────────────────────────
def make_lr_features(urban_stack, priors_np, train_idx, val_lag_idx):
    """Build X_train (N_train_pixels x F) and X_val (H*W x F).

    Features per pixel = [lag1_mask, lag2_mask, lag3_mask, 7_static_priors]
                       = 10 features total.

    For training: each sample t in train_idx uses native-epoch lags.
    The lag-i for training sample t is urban_stack[t - 5*i] (native-epoch step of 5 years),
    clamped to 0.  For training years that do not have 5/10/15-year-back data,
    we use the earliest available frame (clamp to 0).

    For val: use the clean fold-specified val_lag_idx (same as deep models).

    NOTE: We do NOT use t-1 lag (interpolated year) — this would give an artificially
    inflated LR baseline (~0.95 IoU).  We use native-epoch step (5 years) lags only.
    """
    # Priors: [N_PRIORS, H*W] — broadcasted, same for every sample
    priors_flat = priors_np.reshape(N_PRIORS, -1).T  # [H*W, N_PRIORS]

    # ── Training set ──────────────────────────────────────────────────────────
    # For each training year, construct clean lags using 5-year-step native epochs
    # (i.e., lag-1 = t-5, lag-2 = t-10, lag-3 = t-15, clamped to 0).
    X_parts, y_parts = [], []
    for t in train_idx:
        # Native-epoch lags: step of 5 years back (same as val clean-lag convention)
        # Clamp to index 0 if we go below 0.
        lag1_idx = max(0, t - 5)
        lag2_idx = max(0, t - 10)
        lag3_idx = max(0, t - 15)

        lag1 = urban_stack[lag1_idx].reshape(-1, 1)   # [H*W, 1]
        lag2 = urban_stack[lag2_idx].reshape(-1, 1)   # [H*W, 1]
        lag3 = urban_stack[lag3_idx].reshape(-1, 1)   # [H*W, 1]

        X_t = np.concatenate([lag1, lag2, lag3, priors_flat], axis=1)  # [H*W, 10]
        y_t = urban_stack[t].reshape(-1)                                 # [H*W]

        X_parts.append(X_t)
        y_parts.append(y_t)

    X_train = np.concatenate(X_parts, axis=0).astype("float32")  # [N_train_pixels, 10]
    y_train = np.concatenate(y_parts, axis=0).astype("float32")  # [N_train_pixels]

    # Binary labels for LR (threshold 0.5 since urban_stack is already binary)
    y_train_bin = (y_train > 0.5).astype(int)

    print(f"  [lr] X_train shape={X_train.shape}  class_balance={y_train_bin.mean():.4f}")

    # ── Val set ───────────────────────────────────────────────────────────────
    lag1_val = urban_stack[val_lag_idx[0]].reshape(-1, 1)
    lag2_val = urban_stack[val_lag_idx[1]].reshape(-1, 1)
    lag3_val = urban_stack[val_lag_idx[2]].reshape(-1, 1)
    X_val = np.concatenate([lag1_val, lag2_val, lag3_val, priors_flat], axis=1).astype("float32")

    return X_train, y_train_bin, X_val


# ── Metrics ───────────────────────────────────────────────────────────────────
def binary_metrics(pred_bin, label_bin):
    tp = ((pred_bin == 1) & (label_bin == 1)).sum()
    fp = ((pred_bin == 1) & (label_bin == 0)).sum()
    fn = ((pred_bin == 0) & (label_bin == 1)).sum()
    prec = tp / (tp + fp + 1e-8)
    rec  = tp / (tp + fn + 1e-8)
    f1   = 2 * prec * rec / (prec + rec + 1e-8)
    iou  = tp / (tp + fp + fn + 1e-8)
    return {"iou": float(iou), "f1": float(f1),
            "precision": float(prec), "recall": float(rec)}


# ── Compute persistence ────────────────────────────────────────────────────────
def compute_persistence(urban_stack, fold_cfg):
    prev_idx, holdout_idx = fold_cfg["persistence_pair"]
    prev = urban_stack[prev_idx].astype(float)
    hold = urban_stack[holdout_idx].astype(float)
    tp = ((prev == 1) & (hold == 1)).sum()
    fp = ((prev == 1) & (hold == 0)).sum()
    fn = ((prev == 0) & (hold == 1)).sum()
    iou = float(tp / (tp + fp + fn + 1e-8))
    print(f"  [persistence] IoU(year_{ALL_YEARS[prev_idx]}, year_{ALL_YEARS[holdout_idx]}) = {iou:.4f}")
    return {
        "iou": iou,
        "prev_year":    int(ALL_YEARS[prev_idx]),
        "holdout_year": int(ALL_YEARS[holdout_idx]),
    }


# ── Main ───────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="Task 018 LR baseline")
    parser.add_argument("--fold", required=True, choices=["A", "B", "C"])
    parser.add_argument("--out-dir", default="runs/phase-2-5b")
    args = parser.parse_args()

    fold     = args.fold
    fold_cfg = FOLD_CONFIG[fold]

    out_root = args.out_dir if os.path.isabs(args.out_dir) \
               else os.path.join(ROOT, args.out_dir)
    lr_dir = os.path.join(out_root, f"fold_{fold}", "lr")
    os.makedirs(lr_dir, exist_ok=True)

    print(f"\n{'='*60}")
    print(f"  Task 018 LR Baseline — fold={fold}")
    print(f"  {fold_cfg['description']}")
    print(f"  Output: {lr_dir}")
    print(f"{'='*60}\n")

    if os.path.exists(os.path.join(lr_dir, "metrics.json")):
        print("  [skip] metrics.json already exists — already done.")
        return

    # Leakage checks
    check_lr_leakage(fold_cfg)

    # Load data
    urban_stack, priors_np = load_data()
    input_hashes = get_input_hashes()

    # Persistence baseline
    persistence_result = compute_persistence(urban_stack, fold_cfg)

    # Build features
    X_train, y_train_bin, X_val = make_lr_features(
        urban_stack, priors_np,
        fold_cfg["train_idx"],
        fold_cfg["lr_val_lag_idx"])

    # Train LR
    print(f"  [lr] training LogisticRegression (random_state=0)...")
    wall_start = time.time()
    lr = LogisticRegression(
        random_state=0,
        max_iter=1000,
        solver="lbfgs",
        C=1.0,
        n_jobs=-1,
    )
    lr.fit(X_train, y_train_bin)
    wall_end = time.time()
    print(f"  [lr] training done in {wall_end - wall_start:.1f}s")

    # Evaluate on held-out epoch
    holdout_idx  = fold_cfg["holdout_idx"]
    holdout_year = fold_cfg["holdout_year"]

    y_pred_bin = lr.predict(X_val)                    # [H*W]
    y_val_hard = (urban_stack[holdout_idx] > 0.5).reshape(-1).astype(int)

    m = binary_metrics(y_pred_bin, y_val_hard)
    print(f"  [lr] val_iou={m['iou']:.4f}  recall={m['recall']:.4f}  "
          f"prec={m['precision']:.4f}")

    # Trivial solution check
    persistence_iou = persistence_result["iou"]
    model_iou       = m["iou"]
    trivial_flag    = abs(model_iou - persistence_iou) <= 0.01
    if trivial_flag:
        print(f"  *** TRIVIAL-SOLUTION WARNING: LR iou={model_iou:.4f} ≈ "
              f"persistence_iou={persistence_iou:.4f}")

    # Area stats
    pred_area_frac  = float(y_pred_bin.mean())
    label_area_frac = float(y_val_hard.mean())

    agg = {
        "primary_holdout_iou":        m["iou"],
        "primary_holdout_recall":     m["recall"],
        "primary_holdout_precision":  m["precision"],
        "primary_holdout_f1":         m["f1"],
        "predicted_area_frac":        pred_area_frac,
        "label_area_frac":            label_area_frac,
        "area_ratio_pred_over_label": pred_area_frac / (label_area_frac + 1e-8),
        "trivial_solution_flag":      trivial_flag,
        "persistence_iou":            persistence_iou,
        "margin_over_persistence":    float(model_iou - persistence_iou),
    }

    # Save artefacts
    rc = {
        "task":              "018-path-b-ghsl-holdout",
        "phase":             "2.5b",
        "fold":              fold,
        "model":             "lr",
        "seed":              "deterministic (random_state=0)",
        "holdout_year":      holdout_year,
        "holdout_idx":       holdout_idx,
        "train_idx":         fold_cfg["train_idx"],
        "excluded_idx":      fold_cfg["excluded_idx"],
        "val_lag_years":     fold_cfg["lr_val_lag_years"],
        "val_lag_idx":       fold_cfg["lr_val_lag_idx"],
        "persistence":       persistence_result,
        "fold_description":  fold_cfg["description"],
        "leakage_assertions": {
            "assertion1_holdout_not_in_train": "PASS",
            "assertion2_val_lags_in_train":    "PASS",
            "assertion3_2026_excluded":        "PASS",
        },
        "lr_config": {
            "solver":        "lbfgs",
            "max_iter":      1000,
            "C":             1.0,
            "random_state":  0,
            "features":      ["lag1_native_5yr", "lag2_native_10yr", "lag3_native_15yr"] +
                             [f"prior_{i}" for i in range(N_PRIORS)],
            "n_features":    10,
            "note": (
                "lag-1 = urban_{N-5} (previous native epoch, NOT interpolated t-1). "
                "lag-2 = urban_{N-10}. lag-3 = urban_{N-15}. "
                "Clean-lag convention matching deep model val-time lags."
            ),
        },
        "git_sha":       get_git_sha(),
        "wall_seconds":  wall_end - wall_start,
        "input_hashes":  input_hashes,
        "library_versions": {
            "numpy":   np.__version__,
            "python":  sys.version,
        },
    }
    with open(os.path.join(lr_dir, "run_config.json"), "w") as f:
        json.dump(rc, f, indent=2)

    with open(os.path.join(lr_dir, "metrics.json"), "w") as f:
        json.dump({
            "per_year": {
                str(holdout_year): {
                    **m,
                    "split": "primary_holdout",
                }
            },
            "aggregate": agg,
        }, f, indent=2)

    print(f"\n{'='*60}")
    print(f"  Task 018 LR  fold={fold}")
    print(f"  val_iou (holdout {holdout_year}) = {model_iou:.4f}")
    print(f"  persistence_iou = {persistence_iou:.4f}  "
          f"margin = {model_iou - persistence_iou:+.4f}")
    print(f"  trivial-solution check: {'TRIVIAL SOLUTION' if trivial_flag else 'OK'}")
    print(f"  artefacts -> {lr_dir}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
