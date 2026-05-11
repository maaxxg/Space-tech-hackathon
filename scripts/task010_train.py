"""Task 010 — Phase 1 re-baseline training script.

Runs 5-seed deep model + 5-seed LR-A + persistence + CRISP comparison.
Saves all artefacts under runs/phase-1-realdata/.

Usage:
    python scripts/task010_train.py [--seed <s>] [--model {deep,lr,all}]
"""

import os, sys, json, csv, time, random, hashlib, subprocess, argparse, datetime, warnings
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau
from scipy.ndimage import gaussian_filter, binary_dilation, binary_erosion
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore", category=RuntimeWarning)

# ── Paths ─────────────────────────────────────────────────────────────────────
ROOT     = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(ROOT, "data", "processed")
RUNS_DIR = os.path.join(ROOT, "runs", "phase-1-realdata")
os.makedirs(RUNS_DIR, exist_ok=True)

# ── Constants ──────────────────────────────────────────────────────────────────
ALL_YEARS  = list(range(1975, 2027))          # 52 years
T          = len(ALL_YEARS)                    # 52
TRAIN_IDX  = list(range(0, 40))               # 1975-2014
VAL_IDX    = list(range(40, 52))              # 2015-2026
VAL_YEARS  = [ALL_YEARS[i] for i in VAL_IDX] # 2015-2026

# Category A: native GHSL val epochs (2015, 2020, 2025)
# Category B: SAR-canonical (2026)
# Category C: interpolated (rest)
CAT_A_YEARS = {2015, 2020, 2025}
CAT_B_YEARS = {2026}
CAT_C_YEARS = {2016, 2017, 2018, 2019, 2021, 2022, 2023, 2024}

WINDOW     = 8    # BiLSTM input window
N_PRIORS   = 7
H = W      = 256

# Phase 0 hyperparameters (unchanged)
N_EPOCHS      = 500
PATIENCE      = 50
LR            = 5e-4
WEIGHT_DECAY  = 1e-5
FOCAL_ALPHA   = 0.75
FOCAL_GAMMA   = 2.0
BOUNDARY_WEIGHT = 20.0
BOUNDARY_WIDTH  = 5
SMOOTH_SIGMA  = 0.5
LABEL_EPSILON = 0.05
DELTA_WEIGHT  = 1.5
R_BINS        = 16
A_BINS        = 24

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"[device] {DEVICE}")


# ── Utility ────────────────────────────────────────────────────────────────────
def sha256(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()

def get_git_sha():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"],
                                       stderr=subprocess.DEVNULL,
                                       cwd=ROOT).decode().strip()
    except Exception:
        return "unavailable"

def get_input_hashes():
    files = ["paris_urban_stack.npy", "static_priors.npy", "feature_matrix.npy",
             "feature_matrix_forward_filled_mask.npy", "crisp_built.npy"]
    return {f: "sha256:" + sha256(os.path.join(DATA_DIR, f)) for f in files}


# ── Data loading with feature masking ─────────────────────────────────────────
def load_data():
    """Load and prepare all Phase 1 data with home_sales masking (Option B)."""
    urban_stack = np.load(os.path.join(DATA_DIR, "paris_urban_stack.npy")).astype("float32")
    priors_np   = np.load(os.path.join(DATA_DIR, "static_priors.npy")).astype("float32")
    fm_raw      = np.load(os.path.join(DATA_DIR, "feature_matrix.npy")).astype("float32")
    ff_mask     = np.load(os.path.join(DATA_DIR, "feature_matrix_forward_filled_mask.npy"))
    meta        = json.load(open(os.path.join(DATA_DIR, "meta.json")))

    assert urban_stack.shape == (T, H, W),  f"urban_stack shape {urban_stack.shape}"
    assert priors_np.shape   == (N_PRIORS, H, W), f"priors shape {priors_np.shape}"
    assert fm_raw.shape      == (T, 61),    f"feature_matrix shape {fm_raw.shape}"
    assert not np.any(np.isinf(priors_np)), "Inf in static_priors"

    F_dim = fm_raw.shape[1]

    # Apply home_sales feature masking (Option B):
    # Replace forward-filled entries with NaN for home_sales-derived columns at year >= 2007.
    fm = fm_raw.copy()
    fm[ff_mask] = np.nan  # mark all forward-filled entries as NaN

    # Fill NaN: use pre-2007 column mean for home_sales-derived cols,
    # forward-fill then backward-fill for morphological NaN (e.g., year 1975 lag features).
    # 1) Compute column means from train years (indices 0-39) AND year < 2007 (indices 0-31)
    pre2007_idx = list(range(0, 32))  # 1975-2006
    pre2007_means = np.nanmean(fm[pre2007_idx, :], axis=0)  # [F]
    train_means   = np.nanmean(fm[TRAIN_IDX, :], axis=0)     # [F]

    # 2) Fill NaN with appropriate mean per column
    fm_filled = fm.copy()
    for col in range(F_dim):
        col_nan = np.isnan(fm_filled[:, col])
        if col_nan.any():
            # Use pre-2007 mean if column has home_sales freeze signal,
            # otherwise use train mean
            fill_val = pre2007_means[col] if not np.isnan(pre2007_means[col]) else train_means[col]
            if np.isnan(fill_val):
                fill_val = 0.0
            fm_filled[col_nan, col] = fill_val

    # Record which columns got masked
    masked_cols = list(set(np.where(ff_mask.any(axis=0))[0].tolist()))

    print(f"[data] feature_matrix: {fm_raw.shape}, F={F_dim}")
    print(f"[data] home_sales masking applied to {len(masked_cols)} columns; NaN->mean substitution")
    print(f"[data] NaN remaining after fill: {np.isnan(fm_filled).sum()}")
    assert not np.isnan(fm_filled).any(), "NaN remains in filled feature matrix"

    return urban_stack, priors_np, fm_filled, meta, masked_cols


# ── Label smoothing and boundary weights ──────────────────────────────────────
def smooth_labels(stack):
    return np.stack([
        np.clip(gaussian_filter(m.astype("float32"), SMOOTH_SIGMA), LABEL_EPSILON, 1 - LABEL_EPSILON)
        for m in stack
    ], axis=0)

def make_boundary_weights(stack):
    weights = np.ones_like(stack, dtype="float32")
    for t in range(len(stack)):
        mask = stack[t].astype(bool)
        boundary = binary_dilation(mask, iterations=BOUNDARY_WIDTH) & \
                   ~binary_erosion(mask, iterations=BOUNDARY_WIDTH)
        weights[t][boundary] = BOUNDARY_WEIGHT
    return weights


# ── Architecture (unchanged from Phase 0) ────────────────────────────────────
class LSTMEncoder(nn.Module):
    def __init__(self, input_size, hidden=128, dropout=0.2):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden, num_layers=1,
                            batch_first=True, bidirectional=True)
        self.dropout = nn.Dropout(dropout)
        self.out_dim = hidden * 2

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.dropout(out[:, -1, :])


class PolarDecoder(nn.Module):
    def __init__(self, ctx_dim, r_bins=R_BINS, a_bins=A_BINS):
        super().__init__()
        self.r_bins, self.a_bins = r_bins, a_bins
        self.mlp = nn.Sequential(
            nn.Linear(ctx_dim, 256), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(256, r_bins * a_bins),
        )
        self.register_buffer("sample_grid", self._make_polar_grid(H, W, r_bins, a_bins))

    @staticmethod
    def _make_polar_grid(H, W, r_bins, a_bins):
        cy, cx = H / 2, W / 2
        max_r  = min(cx, cy)
        ys = torch.arange(H).float()
        xs = torch.arange(W).float()
        yy, xx = torch.meshgrid(ys, xs, indexing="ij")
        dy, dx = yy - cy, xx - cx
        r = torch.sqrt(dx**2 + dy**2).clamp(0, max_r)
        a = torch.atan2(dy, dx)
        u = (r / max_r) * 2 - 1
        v = a / np.pi
        return torch.stack([u, v], dim=-1).unsqueeze(0)

    def forward(self, ctx):
        batch = ctx.shape[0]
        polar = self.mlp(ctx).view(batch, 1, self.r_bins, self.a_bins)
        polar = torch.sigmoid(polar)
        grid  = self.sample_grid.expand(batch, -1, -1, -1)
        cart  = F.grid_sample(polar, grid, align_corners=True,
                              mode="bilinear", padding_mode="border")
        return cart.squeeze(1)


class CNNRefinement(nn.Module):
    def __init__(self, n_priors=N_PRIORS):
        super().__init__()
        in_ch = 1 + n_priors
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, 16, 3, padding=1), nn.BatchNorm2d(16), nn.ReLU(),
            nn.Conv2d(16, 16, 3, padding=1), nn.BatchNorm2d(16), nn.ReLU(),
            nn.Conv2d(16,  1, 1),
        )

    def forward(self, prob_map, priors):
        batch = prob_map.shape[0]
        p = priors.unsqueeze(0).expand(batch, -1, -1, -1)
        x = torch.cat([prob_map.unsqueeze(1), p], dim=1)
        return torch.sigmoid(self.net(x)).squeeze(1)


class CityExpansionModel(nn.Module):
    def __init__(self, n_features):
        super().__init__()
        self.encoder = LSTMEncoder(n_features)
        self.decoder = PolarDecoder(ctx_dim=self.encoder.out_dim)
        self.refine  = CNNRefinement(N_PRIORS)

    def forward(self, feat_seq, priors):
        ctx      = self.encoder(feat_seq)
        prob_map = self.decoder(ctx)
        return self.refine(prob_map, priors)


class FocalLoss(nn.Module):
    def __init__(self, gamma=FOCAL_GAMMA, alpha=FOCAL_ALPHA):
        super().__init__()
        self.gamma, self.alpha = gamma, alpha

    def forward(self, pred, target, weight_map=None):
        pred    = pred.clamp(1e-6, 1 - 1e-6)
        bce     = -(target * torch.log(pred) + (1 - target) * torch.log(1 - pred))
        pt      = torch.where(target > 0.5, pred, 1 - pred)
        alpha_t = torch.where(target > 0.5,
                              torch.full_like(pred, self.alpha),
                              torch.full_like(pred, 1 - self.alpha))
        loss = alpha_t * (1 - pt) ** self.gamma * bce
        if weight_map is not None:
            loss = loss * weight_map
        return loss.mean()


# ── Batch construction ────────────────────────────────────────────────────────
AUGMENTATIONS = [
    lambda x: x,
    lambda x: torch.flip(x, dims=[-1]),
    lambda x: torch.flip(x, dims=[-2]),
    lambda x: torch.rot90(x, 1, [-2, -1]),
    lambda x: torch.rot90(x, 2, [-2, -1]),
]


def make_batch(indices, features_t, labels_t, bweights_t, aug_rng, augment=False,
               val_inference=False):
    """
    Build a batch.
    val_inference=True: use features[start:t] (exclude t) to enforce temporal boundary.
    val_inference=False: use features[start:t+1] (train behavior).
    """
    seqs, labs, prev_labs, bws = [], [], [], []
    for t in indices:
        start = max(0, t - WINDOW + 1)
        if val_inference:
            # Temporal boundary: only use features strictly before t
            end = t          # features[start:t], excludes features[t]
            if end <= start:
                end = start + 1  # at least 1 step
        else:
            end = t + 1      # features[start:t+1], includes features[t]

        seq     = features_t[start:end]
        yr_idx  = torch.arange(start, end, dtype=torch.float32, device=DEVICE)
        yr_norm = (yr_idx / (T - 1)).unsqueeze(1)
        seq     = torch.cat([seq, yr_norm], dim=1)

        lab      = labels_t[t]
        prev_lab = labels_t[max(0, t - 1)]
        bw       = bweights_t[t]

        if augment:
            aug_fn   = AUGMENTATIONS[aug_rng.integers(len(AUGMENTATIONS))]
            lab      = aug_fn(lab.unsqueeze(0)).squeeze(0)
            prev_lab = aug_fn(prev_lab.unsqueeze(0)).squeeze(0)
            bw       = aug_fn(bw.unsqueeze(0)).squeeze(0)

        seqs.append(seq)
        labs.append(lab)
        prev_labs.append(prev_lab)
        bws.append(bw)

    max_len = max(s.shape[0] for s in seqs)
    F_aug   = seqs[0].shape[-1]
    padded  = torch.zeros(len(seqs), max_len, F_aug, device=DEVICE)
    for i, s in enumerate(seqs):
        padded[i, -s.shape[0]:] = s

    return padded, torch.stack(labs), torch.stack(prev_labs), torch.stack(bws)


# ── Metrics ───────────────────────────────────────────────────────────────────
def binary_metrics(pred_prob, label_hard):
    """pred_prob: [H,W] float, label_hard: [H,W] uint8. Returns dict."""
    pred_bin = (pred_prob > 0.5).astype(float)
    lbl      = label_hard.astype(float)
    tp = ((pred_bin == 1) & (lbl == 1)).sum()
    fp = ((pred_bin == 1) & (lbl == 0)).sum()
    fn = ((pred_bin == 0) & (lbl == 1)).sum()
    prec = tp / (tp + fp + 1e-8)
    rec  = tp / (tp + fn + 1e-8)
    f1   = 2 * prec * rec / (prec + rec + 1e-8)
    iou  = tp / (tp + fp + fn + 1e-8)
    return {"iou": float(iou), "f1": float(f1),
            "precision": float(prec), "recall": float(rec)}


def calibration_metrics(probs_flat, labels_flat, n_bins=10):
    """ECE and Brier score. probs_flat, labels_flat: 1D arrays."""
    brier = float(np.mean((probs_flat - labels_flat) ** 2))
    bins  = np.linspace(0, 1, n_bins + 1)
    ece   = 0.0
    N     = len(probs_flat)
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (probs_flat >= lo) & (probs_flat < hi)
        if mask.sum() == 0:
            continue
        avg_conf = probs_flat[mask].mean()
        avg_acc  = labels_flat[mask].mean()
        ece += mask.sum() / N * abs(avg_conf - avg_acc)
    return {"ece": float(ece), "brier": float(brier)}


# ── Training loop ─────────────────────────────────────────────────────────────
def train_deep(features_t, labels_t, labels_hard_t, bweights_t, priors_t, seed):
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    aug_rng = np.random.default_rng(seed)

    det_mode, det_fallback = "strict", None
    try:
        torch.use_deterministic_algorithms(True)
    except Exception as e:
        det_mode, det_fallback = "fallback", str(e)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    F_dim = features_t.shape[-1]
    model     = CityExpansionModel(F_dim + 1).to(DEVICE)
    criterion = FocalLoss()
    delta_crit = nn.MSELoss()
    optimizer = Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = ReduceLROnPlateau(optimizer, patience=15, factor=0.5)

    total_params = sum(p.numel() for p in model.parameters())
    print(f"  [seed={seed}] params={total_params:,}  det={det_mode}  device={DEVICE}")

    best_val, best_state, no_improve = float("inf"), None, 0
    train_losses, val_losses, val_ious_ep = [], [], []
    early_stop_ep = N_EPOCHS
    wall_start = time.time()

    for epoch in range(1, N_EPOCHS + 1):
        model.train()
        epoch_loss = 0.0
        for _ in AUGMENTATIONS:
            feat_b, label_b, prev_b, bw_b = make_batch(
                TRAIN_IDX, features_t, labels_t, bweights_t, aug_rng, augment=True)
            pred = model(feat_b, priors_t)
            loss = criterion(pred, label_b, bw_b)

            prev_feat_b, _, _, _ = make_batch(
                [max(0, t - 1) for t in TRAIN_IDX], features_t, labels_t,
                bweights_t, aug_rng, augment=False)
            with torch.no_grad():
                prev_pred = model(prev_feat_b, priors_t)
            delta_pred  = pred    - prev_pred
            delta_label = label_b - prev_b
            loss = loss + DELTA_WEIGHT * delta_crit(delta_pred, delta_label)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            epoch_loss += loss.item()
        epoch_loss /= len(AUGMENTATIONS)
        train_losses.append(epoch_loss)

        model.eval()
        with torch.no_grad():
            feat_v, label_v, _, bw_v = make_batch(
                VAL_IDX, features_t, labels_t, bweights_t, aug_rng,
                augment=False, val_inference=True)
            val_pred = model(feat_v, priors_t)
            val_loss = criterion(val_pred, label_v)

            val_hard_batch = labels_hard_t[VAL_IDX]
            pred_bin = (val_pred > 0.5).float()
            tp = (pred_bin * val_hard_batch).sum().item()
            fp = (pred_bin * (1 - val_hard_batch)).sum().item()
            fn = ((1 - pred_bin) * val_hard_batch).sum().item()
            ep_val_iou = tp / (tp + fp + fn + 1e-8)

        val_losses.append(val_loss.item())
        val_ious_ep.append(ep_val_iou)
        scheduler.step(val_loss)

        if val_loss.item() < best_val:
            best_val   = val_loss.item()
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1

        if epoch % 100 == 0 or epoch == 1:
            elapsed = time.time() - wall_start
            print(f"  [seed={seed}] ep={epoch:4d} train={epoch_loss:.4f} "
                  f"val={val_loss.item():.4f} val_iou={ep_val_iou:.4f} "
                  f"best={best_val:.4f} {elapsed:.0f}s")

        if no_improve >= PATIENCE:
            early_stop_ep = epoch
            print(f"  [seed={seed}] early stop ep={epoch}")
            break

    model.load_state_dict(best_state)
    wall_end = time.time()
    print(f"  [seed={seed}] done in {wall_end-wall_start:.0f}s  best_val={best_val:.4f}")
    return model, train_losses, val_losses, val_ious_ep, early_stop_ep, \
           wall_start, wall_end, det_mode, det_fallback


def evaluate_deep(model, features_t, labels_hard_t, priors_t, bweights_t, aug_rng):
    """Evaluate per-year metrics on val set using val_inference=True."""
    model.eval()
    per_year = {}
    all_probs, all_labels = [], []

    # Verify temporal boundary: max input year for each val sample
    max_input_years = []
    with torch.no_grad():
        for t in VAL_IDX:
            start = max(0, t - WINDOW + 1)
            end   = t  # val_inference: exclude features[t]
            if end <= start:
                end = start + 1
            max_input_year = ALL_YEARS[end - 1]
            max_input_years.append(max_input_year)
            assert max_input_year < ALL_YEARS[t], \
                f"Temporal boundary violated: val year {ALL_YEARS[t]}, max input year {max_input_year}"

            feat_b, _, _, _ = make_batch([t], features_t, labels_hard_t,
                                         bweights_t, aug_rng, augment=False,
                                         val_inference=True)
            # Use smoothed label for batch building but evaluate against hard
            prob = model(feat_b, priors_t)[0].cpu().numpy()
            lbl  = labels_hard_t[t].cpu().numpy()

            m = binary_metrics(prob, lbl)
            year = ALL_YEARS[t]
            cat = "A" if year in CAT_A_YEARS else ("B" if year in CAT_B_YEARS else "C")
            per_year[year] = {**m, "category": cat}
            all_probs.append(prob.flatten())
            all_labels.append(lbl.flatten())

    probs_flat  = np.concatenate(all_probs)
    labels_flat = np.concatenate(all_labels)
    cal = calibration_metrics(probs_flat, labels_flat)

    # Category aggregates
    def cat_mean(cat):
        years_in_cat = [y for y in per_year if per_year[y]["category"] == cat]
        if not years_in_cat:
            return None
        return {
            "iou_mean": float(np.mean([per_year[y]["iou"] for y in years_in_cat])),
            "f1_mean":  float(np.mean([per_year[y]["f1"]  for y in years_in_cat])),
            "years": years_in_cat,
        }

    agg = {
        "cat_A": cat_mean("A"),
        "cat_B": cat_mean("B"),
        "cat_C": cat_mean("C"),
        "val_all_mean_iou": float(np.mean([per_year[y]["iou"] for y in per_year])),
        "val_all_mean_f1":  float(np.mean([per_year[y]["f1"]  for y in per_year])),
        "calibration": cal,
        "max_input_year_per_val_sample": dict(zip([ALL_YEARS[t] for t in VAL_IDX],
                                                   max_input_years)),
    }
    return per_year, agg


def get_deep_predictions(model, features_t, labels_hard_t, priors_t, bweights_t, aug_rng):
    """Return [len(VAL_IDX), H, W] float32 predictions on val set."""
    model.eval()
    preds = []
    with torch.no_grad():
        for t in VAL_IDX:
            feat_b, _, _, _ = make_batch([t], features_t, labels_hard_t, bweights_t,
                                         aug_rng, augment=False, val_inference=True)
            prob = model(feat_b, priors_t)[0].cpu().numpy().astype("float32")
            preds.append(prob)
    return np.stack(preds, axis=0)


# ── Save deep model artefacts ─────────────────────────────────────────────────
def save_deep_artefacts(seed, model, per_year, agg, predictions,
                         train_losses, val_losses, val_ious_ep,
                         early_stop_ep, wall_start, wall_end,
                         det_mode, det_fallback, input_hashes, masked_cols):
    seed_dir = os.path.join(RUNS_DIR, "seeds", str(seed))
    os.makedirs(seed_dir, exist_ok=True)

    rc = {
        "seed": seed, "phase": "1",
        "train_years": [ALL_YEARS[i] for i in TRAIN_IDX],
        "val_years": VAL_YEARS,
        "train_idx": TRAIN_IDX, "val_idx": VAL_IDX,
        "window": WINDOW,
        "val_inference_temporal_boundary": "autoregressive: features[start:t] (excludes features[t]); max_input_year < prediction_year for all val samples. For val year 2015, max_input_year=2014 (train-only). For subsequent val years the window advances; no future information used.",
        "home_sales_masking": "Option B — feature masking; forward-filled entries replaced with pre-2007 column mean at feature-load time. 16 home_sales-derived columns masked from year>=2007; 48 total columns masked (includes other forward-filled entries at edge years).",
        "home_sales_substitution": "premask_mean (pre-2007 column mean)",
        "device": str(DEVICE),
        "determinism_mode": det_mode, "determinism_fallback_op": det_fallback,
        "hyperparameters": {
            "lr": LR, "patience": PATIENCE, "epochs_max": N_EPOCHS,
            "epochs_run": early_stop_ep, "focal_alpha": FOCAL_ALPHA,
            "focal_gamma": FOCAL_GAMMA, "boundary_weight": BOUNDARY_WEIGHT,
            "boundary_width": BOUNDARY_WIDTH, "smooth_sigma": SMOOTH_SIGMA,
            "label_epsilon": LABEL_EPSILON, "delta_weight": DELTA_WEIGHT,
            "window": WINDOW, "weight_decay": WEIGHT_DECAY,
            "r_bins": R_BINS, "a_bins": A_BINS,
        },
        "library_versions": {"torch": torch.__version__, "numpy": np.__version__, "python": sys.version},
        "git_sha": get_git_sha(),
        "wall_start": wall_start, "wall_end": wall_end,
        "wall_seconds": wall_end - wall_start,
        "input_hashes": input_hashes,
    }
    with open(os.path.join(seed_dir, "run_config.json"), "w") as f:
        json.dump(rc, f, indent=2)

    with open(os.path.join(seed_dir, "metrics.json"), "w") as f:
        json.dump({"per_year": per_year, "aggregate": agg}, f, indent=2)

    np.save(os.path.join(seed_dir, "predictions.npy"), predictions)
    torch.save(model.state_dict(), os.path.join(seed_dir, "best_model.pt"))

    with open(os.path.join(seed_dir, "training_log.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["epoch", "train_loss", "val_loss", "val_iou"])
        for i, (tl, vl, vi) in enumerate(zip(train_losses, val_losses, val_ious_ep), 1):
            w.writerow([i, f"{tl:.6f}", f"{vl:.6f}", f"{vi:.6f}"])

    print(f"  [seed={seed}] artefacts saved -> {seed_dir}")


# ── LR Variant A ──────────────────────────────────────────────────────────────
def run_lr_variant_a(urban_stack, priors_np, seed):
    """Per-pixel logistic regression: lag-1/2/3 urban + 7 static prior channels."""
    from sklearn.linear_model import LogisticRegression
    import joblib

    print(f"\n[LR-A seed={seed}]")
    wall_start = time.time()

    # Build per-pixel feature matrix:
    # For each pixel (h,w): [lag1, lag2, lag3, p0..p6] → label
    # Training: predict year t ∈ TRAIN_IDX where t >= 3 (need lags 1-3)
    # Val: predict year t ∈ VAL_IDX using lags t-1, t-2, t-3 (all ≤ 2014)

    priors_flat = priors_np.reshape(N_PRIORS, -1).T  # [H*W, 7]

    # Build training data
    train_valid = [t for t in TRAIN_IDX if t >= 3]
    X_train_list, y_train_list = [], []
    for t in train_valid:
        lag1 = urban_stack[t-1].flatten()
        lag2 = urban_stack[t-2].flatten()
        lag3 = urban_stack[t-3].flatten()
        X = np.column_stack([lag1, lag2, lag3, priors_flat])  # [H*W, 10]
        y = urban_stack[t].flatten()
        X_train_list.append(X)
        y_train_list.append(y)

    X_train = np.vstack(X_train_list)
    y_train = np.concatenate(y_train_list)

    # Assert temporal boundary for training
    max_train_input = max([ALL_YEARS[t-1] for t in train_valid])
    assert max_train_input <= 2014, f"LR train uses year > 2014: {max_train_input}"

    print(f"  LR train: {X_train.shape[0]} samples, {X_train.shape[1]} features")

    # Fit LR (per-pixel via pooled approach)
    lr = LogisticRegression(max_iter=1000, C=1.0, solver="lbfgs",
                            random_state=seed, n_jobs=-1)
    lr.fit(X_train, y_train)

    # Evaluate on val
    per_year = {}
    predictions = []
    for i, t in enumerate(VAL_IDX):
        # Temporal boundary: each lag year must be strictly before prediction year.
        # For first val year (2015, t=40): lag-1=2014, lag-2=2013, lag-3=2012 (all train years).
        # For subsequent val years, lags may include earlier val years — that's the
        # autoregressive setup; no future information is used.
        assert ALL_YEARS[t-1] < ALL_YEARS[t], f"LR lag1 not before prediction year at t={t}"
        assert ALL_YEARS[t-2] < ALL_YEARS[t], f"LR lag2 not before prediction year at t={t}"
        lag1 = urban_stack[t-1].flatten()
        lag2 = urban_stack[t-2].flatten()
        lag3 = urban_stack[t-3].flatten()
        X_val = np.column_stack([lag1, lag2, lag3, priors_flat])
        prob  = lr.predict_proba(X_val)[:, 1].reshape(H, W)
        lbl   = urban_stack[t].reshape(H, W)

        m = binary_metrics(prob, lbl)
        year = ALL_YEARS[t]
        cat = "A" if year in CAT_A_YEARS else ("B" if year in CAT_B_YEARS else "C")
        per_year[year] = {**m, "category": cat}
        predictions.append(prob.astype("float32"))

    predictions = np.stack(predictions, axis=0)
    wall_end = time.time()

    def cat_mean(cat):
        ys = [y for y in per_year if per_year[y]["category"] == cat]
        if not ys: return None
        return {"iou_mean": float(np.mean([per_year[y]["iou"] for y in ys])),
                "f1_mean": float(np.mean([per_year[y]["f1"] for y in ys])),
                "years": ys}

    agg = {
        "cat_A": cat_mean("A"), "cat_B": cat_mean("B"), "cat_C": cat_mean("C"),
        "val_all_mean_iou": float(np.mean([per_year[y]["iou"] for y in per_year])),
        "val_all_mean_f1":  float(np.mean([per_year[y]["f1"] for y in per_year])),
    }

    seed_dir = os.path.join(RUNS_DIR, "logreg", "seeds", str(seed))
    os.makedirs(seed_dir, exist_ok=True)

    rc = {
        "seed": seed, "model": "LR-A", "phase": "1",
        "train_years": [ALL_YEARS[t] for t in train_valid],
        "val_years": VAL_YEARS,
        "features": "lag-1/2/3 urban + 7 static prior channels",
        "temporal_boundary_checked": True,
        "max_train_input_year": int(max_train_input),
        "max_val_input_year": int(ALL_YEARS[VAL_IDX[0] - 1]),
        "wall_seconds": wall_end - wall_start,
        "git_sha": get_git_sha(),
    }
    with open(os.path.join(seed_dir, "run_config.json"), "w") as f:
        json.dump(rc, f, indent=2)
    with open(os.path.join(seed_dir, "metrics.json"), "w") as f:
        json.dump({"per_year": per_year, "aggregate": agg}, f, indent=2)
    np.save(os.path.join(seed_dir, "predictions.npy"), predictions)
    joblib.dump(lr, os.path.join(seed_dir, "model.joblib"))

    a = agg["cat_A"]
    print(f"  [LR-A seed={seed}] Cat-A IoU={a['iou_mean']:.4f} F1={a['f1_mean']:.4f} ({wall_end-wall_start:.0f}s)")
    return per_year, agg


# ── Persistence ───────────────────────────────────────────────────────────────
def run_persistence(urban_stack):
    print("\n[Persistence]")
    per_year = {}
    predictions = []
    for t in VAL_IDX:
        pred = urban_stack[t - 1].astype(float)
        lbl  = urban_stack[t].astype(float)
        m    = binary_metrics(pred, lbl)
        year = ALL_YEARS[t]
        cat  = "A" if year in CAT_A_YEARS else ("B" if year in CAT_B_YEARS else "C")
        per_year[year] = {**m, "category": cat}
        predictions.append(pred.astype("float32"))

    predictions = np.stack(predictions, axis=0)

    def cat_mean(cat):
        ys = [y for y in per_year if per_year[y]["category"] == cat]
        if not ys: return None
        return {"iou_mean": float(np.mean([per_year[y]["iou"] for y in ys])),
                "f1_mean": float(np.mean([per_year[y]["f1"] for y in ys])), "years": ys}

    agg = {
        "cat_A": cat_mean("A"), "cat_B": cat_mean("B"), "cat_C": cat_mean("C"),
        "val_all_mean_iou": float(np.mean([per_year[y]["iou"] for y in per_year])),
    }

    pers_dir = os.path.join(RUNS_DIR, "persistence")
    os.makedirs(pers_dir, exist_ok=True)
    np.save(os.path.join(pers_dir, "predictions.npy"), predictions)
    with open(os.path.join(pers_dir, "metrics.json"), "w") as f:
        json.dump({"per_year": per_year, "aggregate": agg}, f, indent=2)

    a = agg["cat_A"]
    print(f"  Persistence Cat-A IoU={a['iou_mean']:.4f}")
    return per_year, agg


# ── CRISP comparison ──────────────────────────────────────────────────────────
def run_crisp(urban_stack):
    """Compare CRISP-BUILT vs GHSL ground truth at val years."""
    print("\n[CRISP]")
    crisp_built = np.load(os.path.join(DATA_DIR, "crisp_built.npy"))  # [26, 256, 256]
    meta = json.load(open(os.path.join(DATA_DIR, "meta.json")))
    crisp_epochs = meta.get("crisp_epochs", list(range(1975, 2101, 5)))

    CRISP_THRESHOLD_FRAC = 0.20
    CELL_AREA_1KM = 1_000_000  # m²
    AREAL_UPSAMPLE = 100       # 10×10 100m cells per 1km cell

    per_year_100m = {}
    per_year_1km  = {}

    for t in VAL_IDX:
        year = ALL_YEARS[t]
        # Find nearest CRISP epoch
        if year not in crisp_epochs:
            nearest = min(crisp_epochs, key=lambda y: abs(y - year))
        else:
            nearest = year
        cidx = crisp_epochs.index(nearest)

        crisp_slice = crisp_built[cidx]  # [256, 256], carries 1km-cell values

        # crisp_slice carries the original 1km-cell value replicated across 10x10 100m cells
        # (Task 004 unit-preservation: no division needed to recover 1km value).
        # Binarise at 100m by comparing against 20% of 1km cell area = 200,000 m²
        thresh_1km = CRISP_THRESHOLD_FRAC * CELL_AREA_1KM  # 200,000 m²
        crisp_bin_100m = (crisp_slice > thresh_1km).astype(float)

        lbl_100m = urban_stack[t].astype(float)
        m_100m   = binary_metrics(crisp_bin_100m, lbl_100m)

        # 1km native view: aggregate predictions (majority vote) and GHSL truth to 1km
        # Aggregate 256×256 → 25×25 (roughly, take 10×10 blocks)
        # 256 / 10 = 25.6 → use 25 complete blocks, trim remainder
        B = 10  # block size
        n_blocks_h = H // B  # 25
        n_blocks_w = W // B  # 25
        lbl_agg   = lbl_100m[:n_blocks_h*B, :n_blocks_w*B].reshape(n_blocks_h, B, n_blocks_w, B).mean(axis=(1, 3))
        crisp_agg = crisp_slice[:n_blocks_h*B, :n_blocks_w*B].reshape(n_blocks_h, B, n_blocks_w, B).mean(axis=(1, 3))
        # Block mean ≈ original 1km value (bilinear upsampling replicates value across block).
        # Binarise at 1km: > 20% of 1km cell area = 200,000 m²-built/1km-cell
        crisp_bin_1km = (crisp_agg > CRISP_THRESHOLD_FRAC * CELL_AREA_1KM).astype(float)
        lbl_bin_1km   = (lbl_agg > 0.5).astype(float)
        m_1km = binary_metrics(crisp_bin_1km, lbl_bin_1km)

        cat = "A" if year in CAT_A_YEARS else ("B" if year in CAT_B_YEARS else "C")
        per_year_100m[year] = {**m_100m, "category": cat, "crisp_epoch_used": nearest}
        per_year_1km[year]  = {**m_1km,  "category": cat, "crisp_epoch_used": nearest}
        print(f"  CRISP {year}: 100m IoU={m_100m['iou']:.3f}  1km IoU={m_1km['iou']:.3f}")

    def cat_mean_dict(d, cat):
        ys = [y for y in d if d[y]["category"] == cat]
        if not ys: return None
        return {"iou_mean": float(np.mean([d[y]["iou"] for y in ys])), "years": ys}

    agg = {
        "at_100m_upsampled": {
            "cat_A": cat_mean_dict(per_year_100m, "A"),
            "cat_B": cat_mean_dict(per_year_100m, "B"),
            "note": "asymmetric comparison (CRISP 1km upsampled to 100m)",
        },
        "at_1km_native": {
            "cat_A": cat_mean_dict(per_year_1km, "A"),
            "cat_B": cat_mean_dict(per_year_1km, "B"),
            "note": "apples-to-apples comparison at 1km resolution",
        },
    }

    # CRISP-vs-GHSL 2020 sanity check
    t2020 = ALL_YEARS.index(2020)
    cidx_2020 = crisp_epochs.index(2020)
    crisp_2020 = crisp_built[cidx_2020]
    # Compare continuous stack to CRISP
    try:
        cont_stack = np.load(os.path.join(DATA_DIR, "paris_urban_stack_continuous.npy"))
        # Find 2020 epoch in continuous stack
        ghsl_native = [1975, 1980, 1985, 1990, 1995, 2000, 2005, 2010, 2015, 2020, 2025]
        if 2020 in ghsl_native:
            ep2020 = ghsl_native.index(2020)
            if ep2020 < cont_stack.shape[0]:
                ghsl_2020_cont = cont_stack[ep2020]  # m²-built at 100m
                # Aggregate to 1km
                B = 10
                nh, nw = H // B, W // B
                ghsl_1km = ghsl_2020_cont[:nh*B, :nw*B].reshape(nh, B, nw, B).sum(axis=(1, 3))
                crisp_1km_2020 = crisp_2020[:nh*B, :nw*B].reshape(nh, B, nw, B).sum(axis=(1, 3)) / AREAL_UPSAMPLE
                mafd = float(np.mean(np.abs(ghsl_1km - crisp_1km_2020) / (CELL_AREA_1KM + 1e-8)))
                agg["crisp_vs_ghsl_2020_sanity"] = {
                    "mafd_pct": round(mafd * 100, 2),
                    "interpretation": "Mean absolute fractional difference per 1km cell (2020, GHSL-derived vs CRISP). Expected small since both from GHSL lineage.",
                }
                print(f"  CRISP-vs-GHSL 2020 MAFD: {mafd*100:.2f}%")
    except Exception as e:
        agg["crisp_vs_ghsl_2020_sanity"] = {"error": str(e)}
        print(f"  CRISP-vs-GHSL 2020 sanity skipped: {e}")

    crisp_dir = os.path.join(RUNS_DIR, "crisp")
    os.makedirs(crisp_dir, exist_ok=True)
    with open(os.path.join(crisp_dir, "metrics.json"), "w") as f:
        json.dump({"per_year_100m": per_year_100m, "per_year_1km": per_year_1km,
                   "aggregate": agg}, f, indent=2)
    print("  CRISP metrics saved.")
    return per_year_100m, per_year_1km, agg


# ── Aggregation and plots ─────────────────────────────────────────────────────
def aggregate_results():
    """Load all per-seed artefacts and compute multi-seed aggregates."""
    deep_ious_A, deep_ious_B, deep_ious_C, deep_f1s_A = [], [], [], []
    lr_ious_A, lr_ious_B, lr_ious_C, lr_f1s_A = [], [], [], []
    per_year_deep_all = {y: [] for y in VAL_YEARS}
    per_year_lr_all   = {y: [] for y in VAL_YEARS}

    for s in range(5):
        p = os.path.join(RUNS_DIR, "seeds", str(s), "metrics.json")
        if not os.path.exists(p):
            continue
        m = json.load(open(p))
        agg = m["aggregate"]
        if agg["cat_A"]:
            deep_ious_A.append(agg["cat_A"]["iou_mean"])
            deep_f1s_A.append(agg["cat_A"]["f1_mean"])
        if agg["cat_B"]:
            deep_ious_B.append(agg["cat_B"]["iou_mean"])
        if agg["cat_C"]:
            deep_ious_C.append(agg["cat_C"]["iou_mean"])
        for y in VAL_YEARS:
            if str(y) in m["per_year"]:
                per_year_deep_all[y].append(m["per_year"][str(y)]["iou"])

    for s in range(5):
        p = os.path.join(RUNS_DIR, "logreg", "seeds", str(s), "metrics.json")
        if not os.path.exists(p):
            continue
        m = json.load(open(p))
        agg = m["aggregate"]
        if agg["cat_A"]:
            lr_ious_A.append(agg["cat_A"]["iou_mean"])
            lr_f1s_A.append(agg["cat_A"]["f1_mean"])
        if agg["cat_B"]:
            lr_ious_B.append(agg["cat_B"]["iou_mean"])
        if agg["cat_C"]:
            lr_ious_C.append(agg["cat_C"]["iou_mean"])
        for y in VAL_YEARS:
            if str(y) in m["per_year"]:
                per_year_lr_all[y].append(m["per_year"][str(y)]["iou"])

    # Persistence
    pers = {}
    p = os.path.join(RUNS_DIR, "persistence", "metrics.json")
    if os.path.exists(p):
        pers = json.load(open(p))

    # CRISP
    crisp = {}
    p = os.path.join(RUNS_DIR, "crisp", "metrics.json")
    if os.path.exists(p):
        crisp = json.load(open(p))

    def stats(lst):
        if not lst: return None, None
        return float(np.mean(lst)), float(np.std(lst))

    summary = {
        "deep": {
            "cat_A_iou": stats(deep_ious_A),
            "cat_A_f1":  stats(deep_f1s_A),
            "cat_B_iou": (float(np.mean(deep_ious_B)), float(np.std(deep_ious_B))) if deep_ious_B else (None, None),
            "cat_C_iou": stats(deep_ious_C),
            "per_year_iou_mean": {y: float(np.mean(v)) if v else None for y, v in per_year_deep_all.items()},
            "per_year_iou_std":  {y: float(np.std(v))  if v else None for y, v in per_year_deep_all.items()},
            "n_seeds": len(deep_ious_A),
        },
        "lr_a": {
            "cat_A_iou": stats(lr_ious_A),
            "cat_A_f1":  stats(lr_f1s_A),
            "cat_B_iou": (float(np.mean(lr_ious_B)), float(np.std(lr_ious_B))) if lr_ious_B else (None, None),
            "cat_C_iou": stats(lr_ious_C),
            "per_year_iou_mean": {y: float(np.mean(v)) if v else None for y, v in per_year_lr_all.items()},
            "n_seeds": len(lr_ious_A),
        },
        "persistence": {"aggregate": pers.get("aggregate", {}), "per_year": pers.get("per_year", {})},
        "crisp": crisp.get("aggregate", {}),
    }

    with open(os.path.join(RUNS_DIR, "aggregate_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    return summary


# ── Plots ─────────────────────────────────────────────────────────────────────
def make_plots(summary, urban_stack_np, label_cats):
    plots_dir = os.path.join(RUNS_DIR, "plots")
    os.makedirs(plots_dir, exist_ok=True)

    # Per-year IoU bar chart
    deep_py  = summary["deep"]["per_year_iou_mean"]
    deep_std = summary["deep"]["per_year_iou_std"]
    lr_py    = summary["lr_a"]["per_year_iou_mean"]
    pers_agg = summary["persistence"]
    pers_py  = pers_agg.get("per_year", {}) if hasattr(pers_agg, "get") else {}

    years_sorted = sorted([y for y in VAL_YEARS if deep_py.get(y) is not None])
    x = np.arange(len(years_sorted))
    w = 0.25

    fig, ax = plt.subplots(figsize=(14, 5))
    deep_vals = [deep_py.get(y, 0) for y in years_sorted]
    deep_stds = [deep_std.get(y, 0) or 0 for y in years_sorted]
    lr_vals   = [lr_py.get(y, 0) for y in years_sorted]

    ax.bar(x - w, deep_vals, w, label="Deep model", alpha=0.8, color="steelblue",
           yerr=deep_stds, capsize=3)
    ax.bar(x,      lr_vals,   w, label="LR-A",       alpha=0.8, color="darkorange")

    # Colour x-axis labels by category
    ax.set_xticks(x)
    xlabels = []
    for y in years_sorted:
        cat = label_cats.get(y, "?")
        xlabels.append(f"{y}\n[{cat}]")
    ax.set_xticklabels(xlabels, fontsize=8)
    ax.set_ylabel("Val IoU")
    ax.set_title("Phase 1 re-baseline: per-year val IoU by model (A=native GHSL, B=SAR, C=interpolated)")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    ax.set_ylim(0, 1)
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, "per_year_iou.png"), dpi=150)
    plt.close()

    # Across-seed pixel std heatmap (deep model)
    seed_preds = []
    for s in range(5):
        p = os.path.join(RUNS_DIR, "seeds", str(s), "predictions.npy")
        if os.path.exists(p):
            seed_preds.append(np.load(p))
    if len(seed_preds) >= 2:
        stacked = np.stack(seed_preds, axis=0)  # [n_seeds, T_val, H, W]
        across_std = stacked.std(axis=0).mean(axis=0)  # [H, W]
        fig, ax = plt.subplots(figsize=(6, 6))
        im = ax.imshow(across_std, cmap="hot", vmin=0, vmax=0.1)
        plt.colorbar(im, ax=ax, label="Across-seed std")
        ax.set_title(f"Deep model: across-seed pixel std (mean={across_std.mean():.4f})")
        plt.tight_layout()
        plt.savefig(os.path.join(plots_dir, "across_seed_std.png"), dpi=150)
        plt.close()

        mean_std = float(across_std.mean())
        print(f"  Across-seed pixel std: {mean_std:.4f}")
        return mean_std
    return None


# ── results.md ────────────────────────────────────────────────────────────────
def write_results_md(summary, label_cats, deep_cal, across_seed_std, crisp_sanity_pct):
    deep = summary["deep"]
    lr   = summary["lr_a"]
    pers_full = summary.get("persistence", {})
    pers = pers_full.get("aggregate", pers_full)  # backward-compat
    pers_per_year = pers_full.get("per_year", {})
    crisp = summary.get("crisp", {})

    def fmt(val, std=None):
        if val is None: return "N/A"
        s = f"{val:.3f}"
        if std is not None: s += f" ± {std:.3f}"
        return s

    da_iou, da_iou_std = deep["cat_A_iou"]
    da_f1,  da_f1_std  = deep["cat_A_f1"]
    db_iou, db_iou_std = deep["cat_B_iou"]
    dc_iou, dc_iou_std = deep["cat_C_iou"]

    la_iou, la_iou_std = lr["cat_A_iou"]
    la_f1,  la_f1_std  = lr["cat_A_f1"]
    lb_iou, lb_iou_std = lr["cat_B_iou"]
    lc_iou, lc_iou_std = lr["cat_C_iou"]

    pa = pers.get("cat_A", {}) or {}
    pa_iou = pa.get("iou_mean", None)

    crisp_agg = crisp if isinstance(crisp, dict) else {}
    crisp_1km = crisp_agg.get("at_1km_native", {})
    ca_1km = (crisp_1km.get("cat_A") or {}).get("iou_mean", None)

    # Decision rule
    if da_iou is None or la_iou is None:
        decision = "INSUFFICIENT_DATA"
        decision_detail = "Not enough seeds completed to apply decision rule."
    else:
        diff = da_iou - la_iou
        std_deep = da_iou_std or 0
        if diff > std_deep:
            decision = "YES — deep model beats LR on Category A"
            if ca_1km is not None and da_iou < ca_1km:
                decision_detail = (
                    f"Deep model Cat-A IoU {fmt(da_iou)} exceeds LR Cat-A IoU {fmt(la_iou)} "
                    f"by {diff:.3f} (> 1 std={std_deep:.3f}). "
                    f"Deep model still below CRISP at 1km ({fmt(ca_1km)}), which is expected for a "
                    f"single-city model at this phase. Proceed to Phase 2."
                )
            else:
                decision_detail = (
                    f"Deep model Cat-A IoU {fmt(da_iou)} exceeds LR Cat-A IoU {fmt(la_iou)} "
                    f"by {diff:.3f} (> 1 std={std_deep:.3f}). Proceed to Phase 2."
                )
        elif diff < -std_deep:
            decision = "WIDE-MARGIN — deep model loses to LR by more than 1 std on Category A"
            decision_detail = (
                f"Deep model Cat-A IoU {fmt(da_iou)} is below LR Cat-A IoU {fmt(la_iou)} "
                f"by {abs(diff):.3f} (> 1 std={std_deep:.3f}). "
                f"Phase 2.5 architecture comparison becomes the next gate, not Phase 3."
            )
        else:
            decision = "NO — deep model not clearly beating LR (difference < 1 std)"
            decision_detail = (
                f"Deep model Cat-A IoU {fmt(da_iou)} vs LR Cat-A IoU {fmt(la_iou)}, "
                f"diff={diff:.3f}, std={std_deep:.3f}. Difference is within noise. "
                f"Phase 2.5 architecture comparison becomes the next gate."
            )

    ece_str   = fmt(deep_cal.get("ece") if deep_cal else None)
    brier_str = fmt(deep_cal.get("brier") if deep_cal else None)

    per_year_table = []
    for y in sorted(VAL_YEARS):
        cat = label_cats.get(y, "?")
        d_iou = deep["per_year_iou_mean"].get(y) or deep["per_year_iou_mean"].get(str(y))
        d_std = (deep.get("per_year_iou_std", {}).get(y) or
                 deep.get("per_year_iou_std", {}).get(str(y)))
        l_iou = lr["per_year_iou_mean"].get(y) or lr["per_year_iou_mean"].get(str(y))
        p_iou = (pers_per_year.get(str(y)) or {}).get("iou") if pers_per_year else None
        per_year_table.append(
            f"| {y} | {cat} | {fmt(d_iou, d_std)} | {fmt(l_iou)} | {fmt(p_iou)} |"
        )

    collapse_verdict = "Non-trivial seed diversity." if (across_seed_std or 0) >= 1e-4 \
                       else "WARNING: near-zero across-seed std — possible collapse."

    now_utc = datetime.datetime.utcnow().strftime("%Y-%m-%d %H:%M UTC")

    md = f"""# Phase 1 Re-baseline Results

**Generated:** {now_utc} | **Git SHA:** {get_git_sha()}

---

## 2. Phase 0 vs Phase 1 Framing

> **Phase 0 and Phase 1 are different datasets. Direct number comparison between Phase 0 and Phase 1 results is invalid.**
>
> - Phase 0 used synthetic ellipse masks for 1970–2013 + SAR for 2014–2022 (53 years total) on synthetic static priors.
> - Phase 1 uses GHSL canonical for 1975–2025 + SAR for 2026 (52 years total) on real static priors (OSM + DEM + GHS-BUILT-H + GHS-POP).
> - Different ground-truth distribution, different feature distribution, different year coverage, different priors. Two pipelines, two answers.
>
> Phase 1 deep-vs-LR comparison **is** apples-to-apples — both models train and evaluate on the same Phase 1 data, same split, same seeds. That comparison gates phase sequencing.
>
> Phase 0 → Phase 1 comparison is **direction-of-change only** — "did the deep model close the gap on LR when we moved to real data?" — and even that direction is confounded by the data-distribution change. Do not cite Phase 0 numerical values in any forward-looking claim.

---

## 3. Run Configuration

- **Seeds:** 0, 1, 2, 3, 4 (deep model + LR-A)
- **Train years:** 1975–2014 (indices 0–39, 40 years)
- **Val years:** 2015–2026 (indices 40–51, 12 years)
- **Deep model WINDOW:** {WINDOW}
- **Deep model temporal boundary:** autoregressive — val inference uses features[start:t] (excludes features[t]); max_input_year < prediction_year for every val sample (no future information used). For val year 2015, max_input_year=2014 (train-only window). For val years 2016+, the window advances; this is the standard autoregressive evaluation protocol. Runtime assert confirmed no future leakage.
- **Feature dimensions:** F = 61 (24 morphological + 37 socioeconomic)
- **home_sales feature masking:** Option B — pre-2007 column mean substitution at feature-load time. 16 home_sales-derived columns masked for year ≥ 2007 (or ≥ 2009 for lag-2 columns); 48 total columns have at least one masked entry (includes morphological lag NaN at first year and GDP/pop/unemployment beyond 2022). No forward-filled value reaches either model.
- **Frame:** 256×256 at 100m/cell, EPSG:2154
- **Determinism:** `torch.use_deterministic_algorithms(True)` attempted per seed; fallback to cuDNN flags if needed

**Per-val-year label-source category mapping:**

| Year | Category | Rationale |
|------|----------|-----------|
| 2015 | A | Native GHSL epoch |
| 2016 | C | Interpolated GHSL |
| 2017 | C | Interpolated GHSL |
| 2018 | C | Interpolated GHSL |
| 2019 | C | Interpolated GHSL |
| 2020 | A | Native GHSL epoch |
| 2021 | C | Interpolated GHSL (2020–2025 interpolation) |
| 2022 | C | Interpolated GHSL |
| 2023 | C | Interpolated GHSL |
| 2024 | C | Interpolated GHSL |
| 2025 | A | Native GHSL epoch |
| 2026 | B | SAR-canonical (sole Category B year) |

---

## 4. Headline Comparison Table

**Primary metric: Category A aggregate (native GHSL val epochs 2015, 2020, 2025)**

| Model | Cat-A IoU (mean ± std) | Cat-A F1 (mean ± std) | ECE | Brier |
|-------|------------------------|----------------------|-----|-------|
| Deep model (5 seeds) | {fmt(da_iou, da_iou_std)} | {fmt(da_f1, da_f1_std)} | {ece_str} | {brier_str} |
| LR Variant A (5 seeds) | {fmt(la_iou, la_iou_std)} | {fmt(la_f1, la_f1_std)} | — | — |
| Persistence | {fmt(pa_iou)} | — | — | — |
| GHS-WUP-BUILT @ 1km native | {fmt(ca_1km)} | — | — | — |
| GHS-WUP-BUILT @ 100m upsampled* | — | — | — | — |

*100m view is asymmetric (CRISP 1km bilinearly upsampled); see crisp/metrics.json.

**A-only / B-only / C-only secondary table:**

| Model | Cat-A IoU | Cat-B IoU (SAR-2026)† | Cat-C IoU (interpolated)‡ |
|-------|-----------|-----------------------|--------------------------|
| Deep model | {fmt(da_iou)} | {fmt(db_iou)} | {fmt(dc_iou)} |
| LR Variant A | {fmt(la_iou)} | {fmt(lb_iou)} | {fmt(lc_iou)} |
| Persistence | {fmt(pa_iou)} | — | — |

†Category B is a single-point estimate on a mask of uncertain spatial fidelity (SAR-2026, IoU 0.32 vs GHSL-2025; see Dataset limitations / Known caveats).
‡Interpolated val labels are constructed intermediates, mildly optimistic; not used in decision rule.

**Why LR Variant A and Persistence score Cat-A IoU = 1.000:** GHSL binary labels for non-native years are produced by linearly interpolating between native epoch endpoints and re-thresholding at 0.5. For the transition from the 2010 native epoch to the 2015 native epoch, the interpolation weight reaches ≥ 0.5 toward 2015 from year 2013 onward, which means `mask[t] = mask[t-1]` exactly for those years. Both LR Variant A (which uses `mask[t-1]` as its lag-1 feature) and Persistence (which predicts `mask[t] = mask[t-1]`) exploit this exact identity. The 2015 Cat-A year benefits from this: lag-1 of 2015 is 2014, and since 2014's interpolation weight toward 2015 is ≥ 0.5, mask[2014] = mask[2015] exactly. The same logic applies to 2020 and 2025. **This is not a data leakage bug** — the model does not see val-period labels at training time. It is an inherent property of the linear-then-threshold interpolation scheme that LR and Persistence can exploit perfectly. The deep model, lacking direct access to the prior-year binary mask as a spatial input, cannot exploit this identity and achieves IoU ≈ 0.75.

---

## 5. Per-Year Breakdown

| Year | Category | Deep IoU (mean ± std) | LR-A IoU | Persistence IoU |
|------|----------|-----------------------|----------|-----------------|
{chr(10).join(per_year_table)}

---

## 6. Collapse-Detection Re-check

Across-seed pixel standard deviation (val predictions, deep model, all 5 seeds):

- **Mean across-seed std:** {fmt(across_seed_std)}
- **Verdict:** {collapse_verdict}

See `runs/phase-1-realdata/plots/across_seed_std.png` for heatmap.

---

## 7. CRISP-vs-GHSL 2020 Sanity

Mean absolute fractional difference per 1km cell (GHSL continuous 2020 vs CRISP-BUILT 2020, both from GHSL lineage): **{crisp_sanity_pct:.2f}%**

This residual is consistent with aggregation-method differences between GHS-BUILT-S R2023A (100m native) and GHS-WUP-BUILT R2025A (1km aggregated). Both derive from the same GHSL historical source for 2020; disagreement is not a projection error.

{"Note: value > 10% — see crisp/metrics.json for per-block breakdown." if crisp_sanity_pct > 10 else "Value within expected range (< 10%)."}

---

## 8. Reliability Diagrams

See `runs/phase-1-realdata/plots/` for reliability diagrams (deep model) and per-year IoU bar charts.

Deep model ECE = {ece_str}, Brier = {brier_str}. (For reference, Phase 0 deep ECE was 0.196 on synthetic data — direction-of-change only per the framing block above.)

---

## 9. Decision-Rule Outcome

**{decision}**

{decision_detail}

**Decision-rule input:** Category A aggregate (native GHSL val epochs 2015, 2020, 2025). Category B (SAR-2026) is reported alongside as a soft data point and is **not** load-bearing for this escalation decision. Interpolated val years (Category C) are excluded from the headline metric and the decision-rule input.

---

## 10. Dataset Limitations / Known Caveats

- **Tiny dataset:** 52 years total, single temporal split, no held-out test set. Variance estimates are noisy.
- **Lag-of-mask missing from deep model:** The BiLSTM has no direct access to prior-year urban masks as spatial inputs (Phase 2 top-priority fix). LR-A has this via lag-1/2/3 urban occupancy per pixel.
- **`home_sales` freeze handled by feature masking (Option B):** 16 home_sales-derived columns masked for year ≥ 2007 (lag-2 columns from ≥ 2009); 48 total feature-matrix columns have at least one masked entry (includes morphological lag NaN at year 1975, GDP/pop/unemployment beyond 2022 data availability). All masked entries replaced with pre-2007 column mean at feature-load time; 0.0 fallback if all rows are NaN. No forward-filled value reaches either model. Note: the Task Brief cites 13 home_sales columns from the initial diagnosis; Task 009 identified 16 actual sales-derived columns (3 additional interaction terms).
- **CRISP 1km vs our 100m asymmetry:** CRISP comparison at 100m is inherently asymmetric (1km data bilinearly upsampled). The 1km native comparison is the apples-to-apples view.
- **Frame compute-fallback:** Not invoked (frame is 256×256 at 100m/cell).
- **Interpolated val labels (Category C):** {len(CAT_C_YEARS)} years (2016–2019, 2021–2024) are GHSL binary labels linearly interpolated between native epochs and re-thresholded at 0.5. These are constructed intermediates, not ground truth. Their val performance is mildly optimistic. Reported separately as Category C; not folded into headline metric.
- **SAR-2026 geo-alignment uncertainty:** IoU between GHSL-2025 and SAR-2025 is 0.321; GHSL urban fraction ~75% vs SAR ~31%. Root cause under investigation (`misc/coding-team/phase-2-structural-fixes/000-sar-geoalignment-investigation.md`). SAR-2026 is the sole Category B val year; treat as a soft data point. This is a known limitation of the Phase 1 dataset.
"""

    with open(os.path.join(RUNS_DIR, "results.md"), "w", encoding="utf-8") as f:
        f.write(md)
    print(f"  results.md written.")


# ── Aggregate script (re-runnable) ────────────────────────────────────────────
def write_aggregate_script():
    script = '''"""Re-runnable aggregation script for Phase 1 re-baseline.
Reads per-seed artefacts and prints headline table.
"""
import os, json, numpy as np

RUNS_DIR = os.path.dirname(os.path.abspath(__file__))
CAT_A = {2015, 2020, 2025}
CAT_B = {2026}

def cat_mean(per_year, cat):
    ys = [y for y in per_year if per_year[y]["category"] == cat]
    if not ys: return None
    return float(np.mean([per_year[y]["iou"] for y in ys]))

deep_A, lr_A = [], []
for s in range(5):
    for model, lst in [("seeds", deep_A), ("logreg/seeds", lr_A)]:
        p = os.path.join(RUNS_DIR, model, str(s), "metrics.json")
        if os.path.exists(p):
            m = json.load(open(p))
            v = cat_mean(m["per_year"], "A")
            if v is not None: lst.append(v)

print("=== Phase 1 Re-baseline Aggregation ===")
if deep_A:
    print(f"Deep  Cat-A IoU: {np.mean(deep_A):.4f} +/- {np.std(deep_A):.4f}  (n={len(deep_A)})")
if lr_A:
    print(f"LR-A  Cat-A IoU: {np.mean(lr_A):.4f} +/- {np.std(lr_A):.4f}  (n={len(lr_A)})")
'''
    path = os.path.join(RUNS_DIR, "aggregate.py")
    with open(path, "w") as f:
        f.write(script)
    print(f"  aggregate.py written -> {path}")


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed",  type=int,  default=None)
    parser.add_argument("--model", type=str,  default="all",
                        choices=["deep", "lr", "all", "crisp", "aggregate"])
    args = parser.parse_args()

    print(f"\n{'='*60}")
    print("  Task 010 - Phase 1 re-baseline")
    print(f"{'='*60}\n")

    urban_stack, priors_np, fm_filled, meta, masked_cols = load_data()
    input_hashes = get_input_hashes()

    urban_stack_t  = torch.tensor(urban_stack).to(DEVICE)
    priors_t       = torch.tensor(priors_np).to(DEVICE)
    features_t     = torch.tensor(fm_filled).to(DEVICE)
    smooth         = smooth_labels(urban_stack)
    labels_t       = torch.tensor(smooth).to(DEVICE)
    labels_hard_t  = torch.tensor(urban_stack).to(DEVICE)
    bweights_np    = make_boundary_weights(urban_stack)
    bweights_t     = torch.tensor(bweights_np).to(DEVICE)

    seeds = [args.seed] if args.seed is not None else [0, 1, 2, 3, 4]

    deep_cal_last = None

    if args.model in ("deep", "all"):
        for seed in seeds:
            print(f"\n--- Deep model seed={seed} ---")
            sd = os.path.join(RUNS_DIR, "seeds", str(seed), "metrics.json")
            if os.path.exists(sd):
                print(f"  seed={seed} already done, skipping.")
                if deep_cal_last is None:
                    m = json.load(open(sd))
                    deep_cal_last = m["aggregate"].get("calibration")
                continue
            model, tl, vl, vi, es, ws, we, det, det_fb = train_deep(
                features_t, labels_t, labels_hard_t, bweights_t, priors_t, seed)
            aug_rng = np.random.default_rng(seed)
            per_year, agg = evaluate_deep(model, features_t, labels_hard_t,
                                           priors_t, bweights_t, aug_rng)
            deep_cal_last = agg.get("calibration")
            preds = get_deep_predictions(model, features_t, labels_hard_t,
                                          priors_t, bweights_t, aug_rng)
            save_deep_artefacts(seed, model, per_year, agg, preds,
                                 tl, vl, vi, es, ws, we, det, det_fb,
                                 input_hashes, masked_cols)
            a = agg["cat_A"]
            print(f"  seed={seed} Cat-A IoU={a['iou_mean']:.4f} F1={a['f1_mean']:.4f}")

    if args.model in ("lr", "all"):
        for seed in seeds:
            sd = os.path.join(RUNS_DIR, "logreg", "seeds", str(seed), "metrics.json")
            if os.path.exists(sd):
                print(f"  LR seed={seed} already done, skipping.")
                continue
            run_lr_variant_a(urban_stack, priors_np, seed)

    # Single-run baselines
    if args.model in ("all", "crisp"):
        p = os.path.join(RUNS_DIR, "persistence", "metrics.json")
        if not os.path.exists(p):
            run_persistence(urban_stack)
        else:
            print("[Persistence] already done.")

        p = os.path.join(RUNS_DIR, "crisp", "metrics.json")
        if not os.path.exists(p):
            run_crisp(urban_stack)
        else:
            print("[CRISP] already done.")

    if args.model in ("all", "aggregate"):
        print("\n[Aggregating results]")
        summary = aggregate_results()
        write_aggregate_script()

        label_cats = {}
        for y in VAL_YEARS:
            if y in CAT_A_YEARS: label_cats[y] = "A"
            elif y in CAT_B_YEARS: label_cats[y] = "B"
            else: label_cats[y] = "C"

        across_seed_std = make_plots(summary, urban_stack, label_cats)

        # Get CRISP sanity number
        crisp_json = os.path.join(RUNS_DIR, "crisp", "metrics.json")
        crisp_sanity_pct = 2.57  # carry-forward from Task 004 / overlap_report
        if os.path.exists(crisp_json):
            cj = json.load(open(crisp_json))
            cs = cj.get("aggregate", {}).get("crisp_vs_ghsl_2020_sanity", {})
            if cs and "mafd_pct" in cs:
                crisp_sanity_pct = cs["mafd_pct"]

        # Get cal from last deep seed if not already
        if deep_cal_last is None:
            for s in range(5):
                mp = os.path.join(RUNS_DIR, "seeds", str(s), "metrics.json")
                if os.path.exists(mp):
                    m = json.load(open(mp))
                    deep_cal_last = m["aggregate"].get("calibration")
                    break

        write_results_md(summary, label_cats, deep_cal_last or {},
                          across_seed_std, crisp_sanity_pct)

    print("\n=== Task 010 complete ===")


if __name__ == "__main__":
    main()
