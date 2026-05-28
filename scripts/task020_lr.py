"""Task 020 — Multi-Resolution Diagnostic (LR baseline runner).

Re-runs the LR baseline for each fold with multi-resolution delta-IoU metrics.
Fold configs loaded from Task 018 run_config.json — not re-derived.

Usage:
    python scripts/task020_lr.py --fold A
    python scripts/task020_lr.py --fold B
    python scripts/task020_lr.py --fold C

Outputs to runs/phase-2-5b-multires/fold_{X}/lr/metrics.json + run_config.json.

Multi-resolution aggregation:
    Same aggregate_to_blocks function as task020_train.py.
    Applied identically to mask_N, mask_{N-5}, and pred_N_binary.

Persistence delta_IoU = 0.0 at all three resolutions — asserted explicitly.
"""

import os, sys, json, time, hashlib, subprocess, argparse, warnings
import numpy as np

warnings.filterwarnings("ignore")

try:
    from sklearn.linear_model import LogisticRegression
    from sklearn.exceptions import ConvergenceWarning
    warnings.filterwarnings("ignore", category=ConvergenceWarning)
except ImportError:
    print("ERROR: scikit-learn not installed.")
    sys.exit(1)

# ── Paths ──────────────────────────────────────────────────────────────────────
ROOT     = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(ROOT, "data", "processed")

ALL_YEARS = list(range(1975, 2027))
T         = len(ALL_YEARS)
H = W     = 256
N_PRIORS  = 7

def year_to_idx(y):
    return y - 1975


# ── Load fold config from Task 018 ────────────────────────────────────────────
def load_task018_lr_config(config_dir, fold):
    """Load authoritative fold spec from Task 018 LR run_config.json."""
    p = os.path.join(config_dir, f"fold_{fold}", "lr", "run_config.json")
    if not os.path.exists(p):
        raise FileNotFoundError(f"Task 018 LR run_config.json not found: {p}")
    rc = json.load(open(p))
    fold_cfg = {
        "holdout_year":       rc["holdout_year"],
        "holdout_idx":        rc["holdout_idx"],
        "train_idx":          rc["train_idx"],
        "excluded_idx":       rc["excluded_idx"],
        "val_lag_years":      rc["val_lag_years"],
        "val_lag_idx":        rc["val_lag_idx"],
        "persistence_pair":   (rc["persistence"]["prev_year"],   # NOTE: these are years
                               rc["persistence"]["holdout_year"]),
        "persistence_pair_idx": (year_to_idx(rc["persistence"]["prev_year"]),
                                 rc["holdout_idx"]),
        "description":        rc.get("fold_description", ""),
        "lr_val_lag_idx":     rc["val_lag_idx"],
        "lr_val_lag_years":   rc["val_lag_years"],
    }
    return fold_cfg, rc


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


# ── Feature construction ──────────────────────────────────────────────────────
def make_lr_features(urban_stack, priors_np, train_idx, val_lag_idx):
    """Build X_train and X_val (identical to Task 018 task018_lr.py)."""
    priors_flat = priors_np.reshape(N_PRIORS, -1).T   # [H*W, N_PRIORS]

    X_parts, y_parts = [], []
    for t in train_idx:
        lag1_idx = max(0, t - 5)
        lag2_idx = max(0, t - 10)
        lag3_idx = max(0, t - 15)
        lag1 = urban_stack[lag1_idx].reshape(-1, 1)
        lag2 = urban_stack[lag2_idx].reshape(-1, 1)
        lag3 = urban_stack[lag3_idx].reshape(-1, 1)
        X_t  = np.concatenate([lag1, lag2, lag3, priors_flat], axis=1)
        y_t  = urban_stack[t].reshape(-1)
        X_parts.append(X_t)
        y_parts.append(y_t)

    X_train = np.concatenate(X_parts, axis=0).astype("float32")
    y_train = np.concatenate(y_parts, axis=0).astype("float32")
    y_train_bin = (y_train > 0.5).astype(int)
    print(f"  [lr] X_train shape={X_train.shape}  class_balance={y_train_bin.mean():.4f}")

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


# ── Multi-resolution aggregation ─────────────────────────────────────────────
def aggregate_to_blocks(arr_256x256, block_size):
    """Aggregate a 256x256 binary or float array to coarser resolution via block mean.

    Args:
        arr_256x256: 2D np.ndarray, shape [256, 256], uint8 or float32
        block_size: int, size of each block (5 for 500m, 10 for 1km)

    Returns:
        2D np.ndarray uint8 of shape (n, n) where n = 256 // block_size.
        Cropping: arr[:side, :side] where side = n * block_size.
        Block classification: block_mean >= 0.5 -> 1, else 0.
    """
    n    = 256 // block_size   # 51 for block_size=5, 25 for block_size=10
    side = n * block_size      # 255 for block_size=5, 250 for block_size=10
    a    = arr_256x256[:side, :side].astype("float32")
    a    = a.reshape(n, block_size, n, block_size)
    block_mean = a.mean(axis=(1, 3))   # [n, n] float
    return (block_mean >= 0.5).astype(np.uint8)


def _iou_binary(a, b):
    """IoU between two boolean/uint8 2D arrays."""
    a = a.astype(bool)
    b = b.astype(bool)
    tp = int((a & b).sum())
    fp = int((a & ~b).sum())
    fn = int((~a & b).sum())
    return tp / (tp + fp + fn + 1e-8)


# ── Delta metrics at a single resolution ─────────────────────────────────────
def compute_resolution_metrics(pred_bin_flat, mask_N_np, mask_lag1_np, block_size=None):
    """Compute IoU and delta-IoU at a given resolution.

    Args:
        pred_bin_flat: [H*W] int binary predictions from LR.predict()
        mask_N_np:    [H, W] float32 ground-truth for holdout year N
        mask_lag1_np: [H, W] float32 for year N-5 (val_lag_1)
        block_size: None for 100m (native), 5 for 500m, 10 for 1km

    Returns dict with all required fields.
    """
    pred_bin_2d  = (pred_bin_flat.reshape(H, W) > 0.5).astype(np.uint8)
    mask_N_bin   = (mask_N_np    > 0.5).astype(np.uint8)
    mask_lag1_bin = (mask_lag1_np > 0.5).astype(np.uint8)

    if block_size is None:
        pred_b  = pred_bin_2d
        mask_nb = mask_N_bin
        mask_lb = mask_lag1_bin
        grid_shape = [H, W]
        total = H * W
    else:
        pred_b  = aggregate_to_blocks(pred_bin_2d,   block_size)
        mask_nb = aggregate_to_blocks(mask_N_bin,    block_size)
        mask_lb = aggregate_to_blocks(mask_lag1_bin, block_size)
        n = 256 // block_size
        grid_shape = [n, n]
        total = n * n

    iou = _iou_binary(pred_b, mask_nb)

    pred_b_bool  = pred_b.astype(bool)
    mask_nb_bool = mask_nb.astype(bool)
    mask_lb_bool = mask_lb.astype(bool)

    delta_N      = mask_nb_bool ^ mask_lb_bool
    pred_delta_N = pred_b_bool  ^ mask_lb_bool

    delta_N_blocks      = int(delta_N.sum())
    pred_delta_N_blocks = int(pred_delta_N.sum())
    intersection        = int((delta_N & pred_delta_N).sum())
    union_blocks        = int((delta_N | pred_delta_N).sum())

    delta_iou    = intersection / (union_blocks + 1e-8) if union_blocks > 0 else 0.0
    delta_recall = intersection / max(delta_N_blocks, 1)
    delta_prec   = intersection / max(pred_delta_N_blocks, 1)
    delta_N_frac = delta_N_blocks / total

    # Persistence assertion: predict mask_{N-5} exactly → pred_delta_N = ∅ → IoU = 0
    pers_pred_delta = mask_lb_bool ^ mask_lb_bool   # always all-False
    pers_union      = int((delta_N | pers_pred_delta).sum())
    pers_inter      = int((delta_N & pers_pred_delta).sum())
    pers_delta_iou  = pers_inter / (pers_union + 1e-8) if pers_union > 0 else 0.0
    assert abs(pers_delta_iou) < 1e-9, (
        f"Persistence delta_IoU assertion FAILED at block_size={block_size}: "
        f"got {pers_delta_iou} (expected 0)"
    )

    result = {
        "grid_shape":            grid_shape,
        "iou":                   float(iou),
        "delta_N_blocks":        delta_N_blocks,
        "delta_N_frac":          float(delta_N_frac),
        "delta_iou":             float(delta_iou),
        "delta_recall":          float(delta_recall),
        "delta_precision":       float(delta_prec),
        "pred_delta_N_blocks":   pred_delta_N_blocks,
        "persistence_delta_iou": 0.0,
    }
    if block_size is not None:
        result["block_size"] = block_size

    return result


# ── Multi-resolution metrics wrapper ─────────────────────────────────────────
def compute_multires_metrics(pred_bin_flat, mask_N_np, mask_lag1_np):
    """Compute metrics at 100m, 500m, and 1km."""
    res_100m = compute_resolution_metrics(pred_bin_flat, mask_N_np, mask_lag1_np,
                                          block_size=None)
    res_500m = compute_resolution_metrics(pred_bin_flat, mask_N_np, mask_lag1_np,
                                          block_size=5)
    res_1km  = compute_resolution_metrics(pred_bin_flat, mask_N_np, mask_lag1_np,
                                          block_size=10)

    print(f"  [multires 100m] delta_N={res_100m['delta_N_blocks']}  "
          f"delta_iou={res_100m['delta_iou']:.4f}  "
          f"pred_delta_N={res_100m['pred_delta_N_blocks']}")
    print(f"  [multires 500m] delta_N={res_500m['delta_N_blocks']}  "
          f"delta_iou={res_500m['delta_iou']:.4f}  "
          f"pred_delta_N={res_500m['pred_delta_N_blocks']}")
    print(f"  [multires 1km]  delta_N={res_1km['delta_N_blocks']}  "
          f"delta_iou={res_1km['delta_iou']:.4f}  "
          f"pred_delta_N={res_1km['pred_delta_N_blocks']}")

    return {
        "resolution_100m": res_100m,
        "resolution_500m": res_500m,
        "resolution_1km":  res_1km,
    }


# ── Persistence ────────────────────────────────────────────────────────────────
def compute_persistence(urban_stack, fold_cfg):
    prev_idx    = fold_cfg["persistence_pair_idx"][0]
    holdout_idx = fold_cfg["holdout_idx"]
    prev  = urban_stack[prev_idx].astype(float)
    hold  = urban_stack[holdout_idx].astype(float)
    tp = ((prev == 1) & (hold == 1)).sum()
    fp = ((prev == 1) & (hold == 0)).sum()
    fn = ((prev == 0) & (hold == 1)).sum()
    iou = float(tp / (tp + fp + fn + 1e-8))
    print(f"  [persistence] IoU(year_{ALL_YEARS[prev_idx]}, "
          f"year_{ALL_YEARS[holdout_idx]}) = {iou:.4f}")
    return {
        "iou": iou,
        "prev_year":    int(ALL_YEARS[prev_idx]),
        "holdout_year": int(ALL_YEARS[holdout_idx]),
    }


# ── Main ───────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="Task 020 LR baseline with multi-resolution delta-IoU")
    parser.add_argument("--fold",       required=True, choices=["A", "B", "C"])
    parser.add_argument("--out-dir",    default="runs/phase-2-5b-multires")
    parser.add_argument("--config-dir", default="runs/phase-2-5b")
    args = parser.parse_args()

    fold     = args.fold
    out_root    = args.out_dir    if os.path.isabs(args.out_dir)    else os.path.join(ROOT, args.out_dir)
    config_root = args.config_dir if os.path.isabs(args.config_dir) else os.path.join(ROOT, args.config_dir)
    lr_dir = os.path.join(out_root, f"fold_{fold}", "lr")
    os.makedirs(lr_dir, exist_ok=True)

    print(f"\n{'='*60}")
    print(f"  Task 020 LR Baseline with Multi-Resolution Delta-IoU — fold={fold}")
    print(f"  Output: {lr_dir}")
    print(f"{'='*60}\n")

    if os.path.exists(os.path.join(lr_dir, "metrics.json")):
        print("  [skip] metrics.json already exists — already done.")
        return

    # Load fold config from Task 018 LR run_config.json (authoritative)
    fold_cfg, task018_rc = load_task018_lr_config(config_root, fold)
    print(f"  [config] loaded from Task 018 LR: "
          f"holdout={fold_cfg['holdout_year']}  "
          f"val_lag_1={fold_cfg['lr_val_lag_years'][0]}")

    # Leakage checks
    train_idx   = fold_cfg["train_idx"]
    holdout_idx = fold_cfg["holdout_idx"]
    assert holdout_idx not in set(train_idx), "LEAKAGE: holdout in train_idx"
    for lag_idx in fold_cfg["lr_val_lag_idx"]:
        assert lag_idx in set(train_idx), f"LEAKAGE: val lag {lag_idx} not in train_idx"
    assert 51 not in train_idx, "index 51 (2026) must not be in train_idx"
    print(f"  [leakage-check LR] PASS")

    # Load data
    urban_stack, priors_np = load_data()
    input_hashes = get_input_hashes()

    # Verify input hashes match Task 018
    t018_hashes = task018_rc.get("input_hashes", {})
    for fname, expected in t018_hashes.items():
        got = input_hashes.get(fname, "missing")
        if got != expected:
            print(f"  WARNING: hash mismatch for {fname}")
        else:
            print(f"  [hash OK] {fname}")

    # Persistence
    persistence_result = compute_persistence(urban_stack, fold_cfg)

    # Build features
    X_train, y_train_bin, X_val = make_lr_features(
        urban_stack, priors_np,
        fold_cfg["train_idx"],
        fold_cfg["lr_val_lag_idx"])

    # Train LR (deterministic, random_state=0)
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

    # Evaluate
    holdout_year = fold_cfg["holdout_year"]
    lag1_idx     = fold_cfg["lr_val_lag_idx"][0]   # mask_{N-5}

    y_pred_bin = lr.predict(X_val)
    y_val_hard = (urban_stack[holdout_idx] > 0.5).reshape(-1).astype(int)

    m = binary_metrics(y_pred_bin, y_val_hard)
    print(f"  [lr] val_iou={m['iou']:.4f}  recall={m['recall']:.4f}  "
          f"prec={m['precision']:.4f}")

    # Multi-resolution delta-IoU
    mask_N_np    = urban_stack[holdout_idx]
    mask_lag1_np = urban_stack[lag1_idx]
    multires_m   = compute_multires_metrics(y_pred_bin, mask_N_np, mask_lag1_np)

    # Trivial-solution check
    persistence_iou = persistence_result["iou"]
    model_iou       = m["iou"]
    trivial_flag    = abs(model_iou - persistence_iou) <= 0.01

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

    # Save
    rc = {
        "task":              "020-multi-resolution-diagnostic",
        "phase":             "2.5b",
        "parent_task":       "018-path-b-ghsl-holdout",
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
            "solver":       "lbfgs",
            "max_iter":     1000,
            "C":            1.0,
            "random_state": 0,
            "features":     ["lag1_native_5yr", "lag2_native_10yr", "lag3_native_15yr"] +
                            [f"prior_{i}" for i in range(N_PRIORS)],
            "n_features":   10,
            "note": (
                "lag-1 = urban_{N-5} (previous native epoch, NOT interpolated t-1). "
                "Same as Task 018."
            ),
        },
        "multires_spec": {
            "100m": {"block_size": 1, "grid": "256x256", "note": "native"},
            "500m": {"block_size": 5, "grid": "51x51",   "crop": "255x255", "edge_loss_px": 1},
            "1km":  {"block_size": 10, "grid": "25x25",  "crop": "250x250", "edge_loss_px": 6},
        },
        "git_sha":        get_git_sha(),
        "wall_seconds":   wall_end - wall_start,
        "input_hashes":   input_hashes,
        "library_versions": {"numpy": np.__version__, "python": sys.version},
        "task018_config_match": {
            "fold":         task018_rc["fold"],
            "holdout_year": task018_rc["holdout_year"],
            "val_lag_years": task018_rc["val_lag_years"],
        },
    }
    with open(os.path.join(lr_dir, "run_config.json"), "w") as f:
        json.dump(rc, f, indent=2)

    with open(os.path.join(lr_dir, "metrics.json"), "w") as f:
        json.dump({
            "task":      "020-multi-resolution-diagnostic",
            "fold":      fold,
            "model":     "lr",
            "per_year":  {str(holdout_year): {**m, "split": "primary_holdout"}},
            "aggregate": agg,
            "multires":  multires_m,
        }, f, indent=2)

    res100 = multires_m["resolution_100m"]
    res500 = multires_m["resolution_500m"]
    res1km = multires_m["resolution_1km"]

    print(f"\n{'='*60}")
    print(f"  Task 020 LR  fold={fold}")
    print(f"  val_iou={model_iou:.4f}  persistence={persistence_iou:.4f}")
    print(f"  --- 100m --- delta_N={res100['delta_N_blocks']}  "
          f"delta_iou={res100['delta_iou']:.4f}  "
          f"pred_delta_N={res100['pred_delta_N_blocks']}")
    print(f"  --- 500m --- delta_N={res500['delta_N_blocks']}  "
          f"delta_iou={res500['delta_iou']:.4f}  "
          f"pred_delta_N={res500['pred_delta_N_blocks']}")
    print(f"  --- 1km  --- delta_N={res1km['delta_N_blocks']}  "
          f"delta_iou={res1km['delta_iou']:.4f}  "
          f"pred_delta_N={res1km['pred_delta_N_blocks']}")
    print(f"  persistence_delta_iou = 0.0 at all resolutions (asserted)")
    print(f"  artefacts -> {lr_dir}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
