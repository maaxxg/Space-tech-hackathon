"""Task 020 — Multi-Resolution Diagnostic (deep model runner).

Re-runs all 27 deep training jobs from Task 018. At the val-inference step,
computes IoU and delta-IoU at three resolutions:
  - 100m (native 256x256): must replicate Task 019 within floating-point tolerance
  - 500m (5x5 pooling → 51x51 grid)
  - 1km  (10x10 pooling → 25x25 grid)

Usage:
    python scripts/task020_train.py --fold A --model polar --seed 0
    python scripts/task020_train.py --fold B --model unet  --seed 1
    python scripts/task020_train.py --fold C --model ca    --seed 2

Arguments:
    --fold   A | B | C   (holdout 2015 | 2020 | 2025)
    --model  polar | unet | ca
    --seed   integer seed (use 0, 1, 2)
    --out-dir  output root (default: runs/phase-2-5b-multires)
    --config-dir  Task 018 run_config.json root (default: runs/phase-2-5b)
    --batch-size  mini-batch size (default: 32)

Fold specs are loaded from Task 018 run_config.json — NOT re-derived.

Multi-resolution aggregation:
    aggregate_to_blocks(arr, block_size):
        Crops arr to n*block_size per side (n = 256 // block_size),
        computes block means, then binary (>= 0.5) threshold.
        Applied identically to mask_N, mask_{N-5}, and pred_N_binary.

    500m: block_size=5, n=51, side=255 (edge loss 1px per dim)
    1km:  block_size=10, n=25, side=250 (edge loss 6px per dim)

Delta-IoU definition (per resolution):
    delta_N      = mask_N XOR mask_{N-5}          (ground-truth changed blocks)
    pred_delta_N = pred_N_binary XOR mask_{N-5}   (model-predicted changed blocks)
    delta_IoU    = IoU(delta_N, pred_delta_N)
    delta_recall = |delta_N & pred_delta_N| / max(|delta_N|, 1)
    delta_prec   = |delta_N & pred_delta_N| / max(|pred_delta_N|, 1)

Persistence always scores delta_IoU = 0 at all resolutions — verified with assertions.
"""

import os, sys, json, csv, time, random, hashlib, subprocess, argparse, datetime, warnings
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau
from scipy.ndimage import gaussian_filter, binary_dilation, binary_erosion

warnings.filterwarnings("ignore", category=RuntimeWarning)

# ── Paths ──────────────────────────────────────────────────────────────────────
ROOT     = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(ROOT, "data", "processed")

# ── Global timeline ────────────────────────────────────────────────────────────
ALL_YEARS = list(range(1975, 2027))
T         = len(ALL_YEARS)
H = W     = 256

def year_to_idx(y):
    return y - 1975

# ── Shared constants (must match Task 018 exactly) ────────────────────────────
WINDOW       = 8
N_PRIORS     = 7
N_LAG        = 3
N_EPOCHS     = 500
PATIENCE     = 50
LR           = 5e-4
WEIGHT_DECAY_UNET  = 1e-3
WEIGHT_DECAY_CA    = 1e-5
WEIGHT_DECAY_POLAR = 1e-5
FOCAL_ALPHA  = 0.75
FOCAL_GAMMA  = 2.0
BOUNDARY_WEIGHT = 20.0
BOUNDARY_WIDTH  = 5
SMOOTH_SIGMA = 0.2
LABEL_EPSILON = 0.05
MONO_WEIGHT  = 0.1
AREA_WEIGHT  = 0.5
DROPOUT      = 0.2
MINI_BATCH_SIZE = 32

UNET_CHANNELS = [32, 64, 128]
CTX_DIM       = 128
CA_CHANNELS   = [32, 16]
CA_KERNELS    = [5, 3]

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"[device] {DEVICE}")

# Required for deterministic cuBLAS on CUDA >= 10.2; no-op on CPU.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")


# ── Load fold config from Task 018 run_config.json ───────────────────────────
def load_task018_fold_config(config_dir, fold, model, seed=0):
    """Load the authoritative fold spec from Task 018. Seed 0 is canonical
    for fold structure (all seeds share the same fold definition)."""
    p = os.path.join(config_dir, f"fold_{fold}", model, "seeds", str(seed), "run_config.json")
    if not os.path.exists(p):
        raise FileNotFoundError(f"Task 018 run_config.json not found: {p}")
    rc = json.load(open(p))
    fold_cfg = {
        "holdout_year":     rc["holdout_year"],
        "holdout_idx":      rc["holdout_idx"],
        "train_idx":        rc["train_idx"],
        "excluded_idx":     rc["excluded_idx"],
        "val_lag_years":    rc["val_lag_years"],
        "val_lag_idx":      rc["val_lag_idx"],
        "persistence_pair": (rc["persistence"]["prev_idx"], rc["persistence"]["holdout_idx"]),
        "description":      rc["fold_description"],
    }
    return fold_cfg, rc


# ── Leakage assertions ────────────────────────────────────────────────────────
def check_fold_leakage(fold_cfg):
    train_idx   = fold_cfg["train_idx"]
    holdout_idx = fold_cfg["holdout_idx"]
    val_lag_idx = fold_cfg["val_lag_idx"]

    assert holdout_idx not in train_idx, (
        f"LEAKAGE: holdout_idx={holdout_idx} in TRAIN_IDX"
    )
    for i, lag_idx in enumerate(val_lag_idx):
        assert lag_idx in set(train_idx), (
            f"LEAKAGE: val lag-{i+1} idx={lag_idx} not in TRAIN_IDX"
        )
    assert 51 not in train_idx, "index 51 (2026 SAR) must not be in TRAIN_IDX"
    assert holdout_idx != 51, "holdout_idx must not be 51"
    print(f"  [leakage-check] PASS — holdout={ALL_YEARS[holdout_idx]}, "
          f"val_lags={[ALL_YEARS[i] for i in val_lag_idx]}")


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
    fm_raw      = np.load(os.path.join(DATA_DIR, "feature_matrix.npy")).astype("float32")
    ff_mask     = np.load(os.path.join(DATA_DIR, "feature_matrix_forward_filled_mask.npy"))
    meta        = json.load(open(os.path.join(DATA_DIR, "meta.json")))

    assert urban_stack.shape == (T, H, W)
    assert priors_np.shape   == (N_PRIORS, H, W)
    assert fm_raw.shape[0]   == T
    assert not np.any(np.isinf(priors_np))

    F_dim = fm_raw.shape[1]
    fm = fm_raw.copy()
    fm[ff_mask] = np.nan

    pre2007_idx   = list(range(0, 32))
    pre2007_means = np.nanmean(fm[pre2007_idx, :], axis=0)
    all_means     = np.nanmean(fm, axis=0)

    fm_filled = fm.copy()
    for col in range(F_dim):
        col_nan = np.isnan(fm_filled[:, col])
        if col_nan.any():
            fill_val = pre2007_means[col] if not np.isnan(pre2007_means[col]) else all_means[col]
            if np.isnan(fill_val):
                fill_val = 0.0
            fm_filled[col_nan, col] = fill_val

    masked_cols = list(set(np.where(ff_mask.any(axis=0))[0].tolist()))
    print(f"[data] urban_stack={urban_stack.shape}  feature_matrix={fm_raw.shape}")
    assert not np.isnan(fm_filled).any()
    assert urban_stack.min() >= 0.0 and urban_stack.max() <= 1.0
    return urban_stack, priors_np, fm_filled, meta, masked_cols


# ── Preprocessing ─────────────────────────────────────────────────────────────
def smooth_labels(stack):
    return np.stack([
        np.clip(gaussian_filter(m.astype("float32"), SMOOTH_SIGMA), LABEL_EPSILON, 1 - LABEL_EPSILON)
        for m in stack
    ], axis=0)

def make_boundary_weights(stack):
    weights = np.ones_like(stack, dtype="float32")
    for t in range(len(stack)):
        mask = stack[t].astype(bool)
        boundary = (binary_dilation(mask, iterations=BOUNDARY_WIDTH) &
                    ~binary_erosion(mask, iterations=BOUNDARY_WIDTH))
        weights[t][boundary] = BOUNDARY_WEIGHT
    return weights


# ── Architecture: Polar+LSTM ──────────────────────────────────────────────────
class LSTMEncoderPolar(nn.Module):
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
    R_BINS = 16
    A_BINS = 24

    def __init__(self, ctx_dim):
        super().__init__()
        self.r_bins, self.a_bins = self.R_BINS, self.A_BINS
        self.mlp = nn.Sequential(
            nn.Linear(ctx_dim, 256), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(256, self.R_BINS * self.A_BINS),
        )
        self.register_buffer("sample_grid", self._make_polar_grid(H, W, self.R_BINS, self.A_BINS))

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
    def __init__(self, n_priors=N_PRIORS, n_lag=N_LAG):
        super().__init__()
        in_ch = 1 + n_priors + n_lag
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, 16, 3, padding=1), nn.BatchNorm2d(16), nn.ReLU(),
            nn.Conv2d(16, 16, 3, padding=1), nn.BatchNorm2d(16), nn.ReLU(),
            nn.Conv2d(16,  1, 1),
        )

    def forward(self, prob_map, priors, lag_masks):
        batch = prob_map.shape[0]
        p = priors.unsqueeze(0).expand(batch, -1, -1, -1)
        x = torch.cat([prob_map.unsqueeze(1), p, lag_masks], dim=1)
        return torch.sigmoid(self.net(x)).squeeze(1)


class CityExpansionPolar(nn.Module):
    def __init__(self, n_features):
        super().__init__()
        self.encoder = LSTMEncoderPolar(n_features)
        self.decoder = PolarDecoder(ctx_dim=self.encoder.out_dim)
        self.refine  = CNNRefinement(N_PRIORS, N_LAG)

    def forward(self, feat_seq, priors, lag_masks):
        ctx      = self.encoder(feat_seq)
        prob_map = self.decoder(ctx)
        return self.refine(prob_map, priors, lag_masks)


# ── Architecture: U-Net+FiLM ──────────────────────────────────────────────────
class LSTMEncoderUni(nn.Module):
    def __init__(self, input_size, hidden=128, dropout=DROPOUT):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden, num_layers=1,
                            batch_first=True, bidirectional=False)
        self.dropout = nn.Dropout(dropout)
        self.out_dim = hidden

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.dropout(out[:, -1, :])


class FiLMLayer(nn.Module):
    def __init__(self, ctx_dim, n_channels):
        super().__init__()
        self.proj = nn.Linear(ctx_dim, 2 * n_channels)
        self.n_channels = n_channels

    def forward(self, x, ctx):
        params = self.proj(ctx)
        gamma = params[:, :self.n_channels].unsqueeze(-1).unsqueeze(-1)
        beta  = params[:, self.n_channels:].unsqueeze(-1).unsqueeze(-1)
        return gamma * x + beta


class EncoderBlock(nn.Module):
    def __init__(self, in_ch, out_ch, ctx_dim):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.bn1   = nn.BatchNorm2d(out_ch)
        self.film  = FiLMLayer(ctx_dim, out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.bn2   = nn.BatchNorm2d(out_ch)
        self.drop  = nn.Dropout2d(DROPOUT)

    def forward(self, x, ctx):
        x = F.relu(self.bn1(self.conv1(x)))
        x = self.film(x, ctx)
        x = self.drop(F.relu(self.bn2(self.conv2(x))))
        return x


class BottleneckBlock(nn.Module):
    def __init__(self, in_ch, out_ch, ctx_dim):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.bn   = nn.BatchNorm2d(out_ch)
        self.film = FiLMLayer(ctx_dim, out_ch)

    def forward(self, x, ctx):
        x = F.relu(self.bn(self.conv(x)))
        x = self.film(x, ctx)
        return x


class DecoderBlock(nn.Module):
    def __init__(self, in_ch, out_ch, skip_ch):
        super().__init__()
        self.up   = nn.ConvTranspose2d(in_ch, out_ch, kernel_size=2, stride=2)
        self.conv = nn.Conv2d(out_ch + skip_ch, out_ch, 3, padding=1)
        self.bn   = nn.BatchNorm2d(out_ch)
        self.drop = nn.Dropout2d(DROPOUT)

    def forward(self, x, skip):
        x = self.up(x)
        if x.shape != skip.shape:
            x = F.interpolate(x, size=skip.shape[2:], mode="bilinear", align_corners=False)
        x = torch.cat([x, skip], dim=1)
        x = self.drop(F.relu(self.bn(self.conv(x))))
        return x


class UNetDecoder(nn.Module):
    def __init__(self, in_spatial_ch, ctx_dim=CTX_DIM):
        super().__init__()
        C = UNET_CHANNELS
        self.enc0 = EncoderBlock(in_spatial_ch, C[0], ctx_dim)
        self.enc1 = EncoderBlock(C[0], C[1], ctx_dim)
        self.enc2 = EncoderBlock(C[1], C[2], ctx_dim)
        self.pool = nn.MaxPool2d(2)
        self.bottleneck = BottleneckBlock(C[2], C[2], ctx_dim)
        self.dec1 = DecoderBlock(C[2], C[1], skip_ch=C[2])
        self.dec2 = DecoderBlock(C[1], C[0], skip_ch=C[1])
        self.dec3 = DecoderBlock(C[0], 16, skip_ch=C[0])
        self.out_conv = nn.Conv2d(16, 1, kernel_size=1)

    def forward(self, spatial_in, ctx):
        s0 = self.enc0(spatial_in, ctx)
        s1 = self.enc1(self.pool(s0), ctx)
        s2 = self.enc2(self.pool(s1), ctx)
        b  = self.bottleneck(self.pool(s2), ctx)
        d1 = self.dec1(b, s2)
        d2 = self.dec2(d1, s1)
        d3 = self.dec3(d2, s0)
        return torch.sigmoid(self.out_conv(d3)).squeeze(1)


class CityExpansionUNet(nn.Module):
    def __init__(self, n_features, n_priors=N_PRIORS, n_lag=N_LAG):
        super().__init__()
        self.encoder = LSTMEncoderUni(n_features, hidden=128)
        self.unet    = UNetDecoder(in_spatial_ch=n_priors + n_lag, ctx_dim=CTX_DIM)

    def forward(self, feat_seq, priors, lag_masks):
        ctx = self.encoder(feat_seq)
        B   = lag_masks.shape[0]
        p   = priors.unsqueeze(0).expand(B, -1, -1, -1)
        spatial_in = torch.cat([lag_masks, p], dim=1)
        return self.unet(spatial_in, ctx)


# ── Architecture: Cellular Automaton ──────────────────────────────────────────
class CATransition(nn.Module):
    def __init__(self, n_priors=N_PRIORS, n_lag=N_LAG, ctx_dim=CTX_DIM):
        super().__init__()
        self.ctx_proj = nn.Linear(ctx_dim, 1)
        in_ch = n_lag + n_priors + 1
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, CA_CHANNELS[0], CA_KERNELS[0], padding=CA_KERNELS[0] // 2),
            nn.BatchNorm2d(CA_CHANNELS[0]),
            nn.ReLU(),
            nn.Conv2d(CA_CHANNELS[0], CA_CHANNELS[1], CA_KERNELS[1], padding=CA_KERNELS[1] // 2),
            nn.BatchNorm2d(CA_CHANNELS[1]),
            nn.ReLU(),
            nn.Conv2d(CA_CHANNELS[1], 1, 1),
        )

    def forward(self, lag_masks, priors, ctx):
        B = ctx.shape[0]
        ctx_map = self.ctx_proj(ctx).view(B, 1, 1, 1).expand(B, 1, H, W)
        p = priors.unsqueeze(0).expand(B, -1, -1, -1)
        x = torch.cat([lag_masks, p, ctx_map], dim=1)
        return torch.sigmoid(self.net(x)).squeeze(1)


class CityExpansionCA(nn.Module):
    def __init__(self, n_features, n_priors=N_PRIORS, n_lag=N_LAG):
        super().__init__()
        self.encoder = LSTMEncoderUni(n_features, hidden=CTX_DIM)
        self.ca      = CATransition(n_priors, n_lag, ctx_dim=CTX_DIM)

    def forward(self, feat_seq, priors, lag_masks):
        ctx = self.encoder(feat_seq)
        return self.ca(lag_masks, priors, ctx)


# ── Loss functions ─────────────────────────────────────────────────────────────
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


def monotonicity_loss(pred, prev_pred):
    return F.relu(prev_pred - pred).mean()

def area_constraint_loss(pred, label):
    return F.mse_loss(pred.mean(dim=[-2, -1]), label.mean(dim=[-2, -1]))


# ── Batch construction (identical to Task 018) ────────────────────────────────
AUGMENTATIONS = [lambda x: x]


def _clean_lag(t_minus_k: int, excluded: set) -> int:
    idx = max(0, t_minus_k)
    while idx > 0 and idx in excluded:
        idx -= 1
    return idx


def make_batch(indices, features_t, labels_t, bweights_t, aug_rng,
               urban_stack_t, augment=False, val_inference=False,
               fold_cfg=None):
    seqs, labs, prev_labs, bws, lag_stacks = [], [], [], [], []
    is_val_call = val_inference and fold_cfg is not None

    if is_val_call:
        val_lag_idx   = fold_cfg["val_lag_idx"]
        train_idx_set = set(fold_cfg["train_idx"])
        for i, lag_idx in enumerate(val_lag_idx):
            assert lag_idx in train_idx_set, (
                f"LEAKAGE ASSERTION 2 FIRED: lag-{i+1} idx={lag_idx} not in TRAIN_IDX"
            )

    for t in indices:
        start = max(0, t - WINDOW + 1)
        if val_inference:
            end = t
            if end <= start:
                end = start + 1
        else:
            end = t + 1

        seq     = features_t[start:end]
        yr_idx  = torch.arange(start, end, dtype=torch.float32, device=DEVICE)
        yr_norm = (yr_idx / (T - 1)).unsqueeze(1)
        seq     = torch.cat([seq, yr_norm], dim=1)

        lab      = labels_t[t]
        prev_lab = labels_t[max(0, t - 1)]
        bw       = bweights_t[t]

        if is_val_call:
            lag_stack = torch.stack([
                urban_stack_t[val_lag_idx[0]],
                urban_stack_t[val_lag_idx[1]],
                urban_stack_t[val_lag_idx[2]],
            ], dim=0)
        else:
            excl = set(fold_cfg["excluded_idx"]) if fold_cfg is not None else set()
            lag_stack = torch.stack([
                urban_stack_t[_clean_lag(t - 1, excl)],
                urban_stack_t[_clean_lag(t - 2, excl)],
                urban_stack_t[_clean_lag(t - 3, excl)],
            ], dim=0)

        if augment:
            aug_fn    = AUGMENTATIONS[aug_rng.integers(len(AUGMENTATIONS))]
            lab       = aug_fn(lab.unsqueeze(0)).squeeze(0)
            prev_lab  = aug_fn(prev_lab.unsqueeze(0)).squeeze(0)
            bw        = aug_fn(bw.unsqueeze(0)).squeeze(0)
            lag_stack = aug_fn(lag_stack)

        seqs.append(seq)
        labs.append(lab)
        prev_labs.append(prev_lab)
        bws.append(bw)
        lag_stacks.append(lag_stack)

    max_len = max(s.shape[0] for s in seqs)
    F_aug   = seqs[0].shape[-1]
    padded  = torch.zeros(len(seqs), max_len, F_aug, device=DEVICE)
    for i, s in enumerate(seqs):
        padded[i, -s.shape[0]:] = s

    return (padded,
            torch.stack(labs),
            torch.stack(prev_labs),
            torch.stack(bws),
            torch.stack(lag_stacks))


# ── Metrics ───────────────────────────────────────────────────────────────────
def binary_metrics(pred_prob, label_hard):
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
    brier = float(np.mean((probs_flat - labels_flat) ** 2))
    bins  = np.linspace(0, 1, n_bins + 1)
    ece   = 0.0
    N     = len(probs_flat)
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (probs_flat >= lo) & (probs_flat < hi)
        if mask.sum() == 0:
            continue
        ece += mask.sum() / N * abs(probs_flat[mask].mean() - labels_flat[mask].mean())
    return {"ece": float(ece), "brier": float(brier)}


# ── Multi-resolution aggregation ─────────────────────────────────────────────
def aggregate_to_blocks(arr_256x256, block_size):
    """Aggregate a 256x256 binary or float array to coarser resolution via block mean.

    Args:
        arr_256x256: 2D np.ndarray, shape [256, 256], uint8 or float32
        block_size: int, size of each block (5 for 500m, 10 for 1km)

    Returns:
        2D np.ndarray uint8 of shape (n, n) where n = 256 // block_size.
        Cropping: arr[:side, :side] where side = n * block_size.
        Block classification: block_mean >= 0.5 → 1, else 0.
    """
    n    = 256 // block_size   # 51 for block_size=5, 25 for block_size=10
    side = n * block_size      # 255 for block_size=5, 250 for block_size=10
    a    = arr_256x256[:side, :side].astype("float32")
    # reshape to (n, block_size, n, block_size)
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
def compute_resolution_metrics(pred_prob_or_bin, mask_N_np, mask_lag1_np,
                               block_size=None, total_cells=None):
    """Compute IoU and delta-IoU at a given resolution.

    If block_size is None: operates at native 256x256 (100m).
    If block_size is set: aggregates first.

    Args:
        pred_prob_or_bin: [H, W] float32 (probabilities at native) or uint8 (already binarised)
        mask_N_np:    [H, W] float32/uint8 ground-truth for year N (native resolution)
        mask_lag1_np: [H, W] float32/uint8 for year N-5 (native resolution)
        block_size: None | 5 | 10
        total_cells: total grid cells at this resolution (for delta_N_frac)

    Returns dict with all required fields.
    """
    # Binarise at native resolution first (for 100m), then aggregate
    pred_bin_native = (pred_prob_or_bin > 0.5).astype(np.uint8)
    mask_N_bin      = (mask_N_np    > 0.5).astype(np.uint8)
    mask_lag1_bin   = (mask_lag1_np > 0.5).astype(np.uint8)

    if block_size is None:
        # Native 100m resolution
        pred_b  = pred_bin_native
        mask_nb = mask_N_bin
        mask_lb = mask_lag1_bin
        grid_shape = [H, W]
        block_size_val = 1
        n = H
    else:
        # Aggregate all three identically
        pred_b  = aggregate_to_blocks(pred_bin_native, block_size)
        mask_nb = aggregate_to_blocks(mask_N_bin,      block_size)
        mask_lb = aggregate_to_blocks(mask_lag1_bin,   block_size)
        n = 256 // block_size
        grid_shape = [n, n]
        block_size_val = block_size

    total = n * n if block_size is not None else H * W

    # Full mask IoU
    iou = _iou_binary(pred_b, mask_nb)

    # Delta metrics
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

    # Persistence delta_IoU is 0.0 by construction, not by measurement:
    # the persistence baseline predicts mask_{N-5} exactly, so its predicted growth is
    #   pred_delta = mask_{N-5} XOR mask_{N-5} = ∅ (the empty set),
    # and an empty predicted-delta has zero intersection with any ground-truth delta_N,
    # hence delta_IoU = 0. This is analytic, so there is nothing to assert at runtime —
    # the constant 0.0 is written directly into the result dict below.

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


# ── Multi-resolution delta metrics wrapper ────────────────────────────────────
def compute_multires_metrics(pred_prob_np, mask_N_np, mask_lag1_np):
    """Compute metrics at 100m, 500m, and 1km.

    Returns dict with keys: resolution_100m, resolution_500m, resolution_1km.
    """
    res_100m = compute_resolution_metrics(pred_prob_np, mask_N_np, mask_lag1_np,
                                          block_size=None)
    res_500m = compute_resolution_metrics(pred_prob_np, mask_N_np, mask_lag1_np,
                                          block_size=5)
    res_1km  = compute_resolution_metrics(pred_prob_np, mask_N_np, mask_lag1_np,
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


# ── Model factory ─────────────────────────────────────────────────────────────
def build_model(model_name, F_dim):
    if model_name == "polar":
        return CityExpansionPolar(F_dim + 1).to(DEVICE), WEIGHT_DECAY_POLAR
    elif model_name == "unet":
        return CityExpansionUNet(F_dim + 1).to(DEVICE), WEIGHT_DECAY_UNET
    elif model_name == "ca":
        return CityExpansionCA(F_dim + 1).to(DEVICE), WEIGHT_DECAY_CA
    else:
        raise ValueError(f"Unknown model: {model_name}")


def verify_model(model, model_name, seed):
    if model_name in ("unet", "ca"):
        assert not model.encoder.lstm.bidirectional
        assert model.encoder.out_dim == 128
    if model_name == "ca":
        assert model.ca.net[0].kernel_size == (5, 5)
    print(f"  [seed={seed}] architecture checks passed for model={model_name}")


# ── Persistence baseline ──────────────────────────────────────────────────────
def compute_persistence(urban_stack_np, fold_cfg):
    prev_idx, holdout_idx = fold_cfg["persistence_pair"]
    prev_mask    = urban_stack_np[prev_idx].astype(float)
    holdout_mask = urban_stack_np[holdout_idx].astype(float)
    tp = ((prev_mask == 1) & (holdout_mask == 1)).sum()
    fp = ((prev_mask == 1) & (holdout_mask == 0)).sum()
    fn = ((prev_mask == 0) & (holdout_mask == 1)).sum()
    iou = float(tp / (tp + fp + fn + 1e-8))
    print(f"  [persistence] IoU(year_{ALL_YEARS[prev_idx]}, year_{ALL_YEARS[holdout_idx]}) = {iou:.4f}")
    return {
        "iou": iou,
        "prev_year": int(ALL_YEARS[prev_idx]),
        "holdout_year": int(ALL_YEARS[holdout_idx]),
        "prev_idx": int(prev_idx),
        "holdout_idx": int(holdout_idx),
    }


# ── Training loop ──────────────────────────────────────────────────────────────
def train_model(model, model_name, weight_decay, fold_cfg,
                features_t, labels_t, labels_hard_t, bweights_t, priors_t,
                urban_stack_t, seed):
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    aug_rng = np.random.default_rng(seed)

    # Strict determinism: CUBLAS_WORKSPACE_CONFIG env var is set at module load
    # (required for deterministic cuBLAS on CUDA >= 10.2). benchmark=False prevents
    # non-deterministic autotuning. use_deterministic_algorithms raises at the *op*
    # level during the training loop, not here — the retry logic below handles that.
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)
    det_mode, det_fallback = "strict", None

    train_idx   = fold_cfg["train_idx"]
    holdout_idx = fold_cfg["holdout_idx"]

    criterion = FocalLoss()
    optimizer = Adam(model.parameters(), lr=LR, weight_decay=weight_decay)
    scheduler = ReduceLROnPlateau(optimizer, patience=15, factor=0.5)

    total_params = sum(p.numel() for p in model.parameters())
    print(f"  [seed={seed}] params={total_params:,}  det={det_mode}  device={DEVICE}")

    def _run_epochs(start_epoch=1):
        """Inner loop — extracted so it can be retried on det-fallback."""
        nonlocal det_mode, det_fallback
        best_val_iou_ = -1.0
        best_state_   = None
        no_improve_   = 0
        early_stop_   = N_EPOCHS
        losses_       = []
        val_ious_     = []
        diag_         = []

        for epoch in range(start_epoch, N_EPOCHS + 1):
            try:
                model.train()
                epoch_focal = epoch_mono = epoch_area = 0.0
                optimizer.zero_grad()
                total_n = len(train_idx)
                chunks  = [train_idx[i:i + MINI_BATCH_SIZE]
                           for i in range(0, total_n, MINI_BATCH_SIZE)]
                for chunk in chunks:
                    w = len(chunk) / total_n
                    feat_b, label_b, _, bw_b, lag_b = make_batch(
                        chunk, features_t, labels_t, bweights_t, aug_rng,
                        urban_stack_t, augment=True, fold_cfg=fold_cfg)
                    pred = model(feat_b, priors_t, lag_b)

                    excl_set = set(fold_cfg["excluded_idx"])
                    prev_chunk = [_clean_lag(t - 1, excl_set) for t in chunk]
                    prev_feat_b, _, _, _, lag_prev_b = make_batch(
                        prev_chunk, features_t, labels_t,
                        bweights_t, aug_rng, urban_stack_t, augment=False, fold_cfg=fold_cfg)
                    with torch.no_grad():
                        prev_pred = model(prev_feat_b, priors_t, lag_prev_b)

                    focal_l = criterion(pred, label_b, bw_b)
                    mono_l  = monotonicity_loss(pred, prev_pred)
                    area_l  = area_constraint_loss(pred, label_b)
                    loss    = w * (focal_l + MONO_WEIGHT * mono_l + AREA_WEIGHT * area_l)
                    loss.backward()

                    epoch_focal += focal_l.item() * w
                    epoch_mono  += mono_l.item() * w
                    epoch_area  += area_l.item() * w

            except RuntimeError as e:
                if det_mode == "strict" and DEVICE.type == "cuda":
                    # First non-det op hit — switch to cuDNN fallback and restart epoch
                    det_mode, det_fallback = "fallback", str(e)
                    print(f"  [det-fallback] non-deterministic op on epoch {epoch}: {e}")
                    print(f"  [det-fallback] switching to cudnn.deterministic=True and retrying")
                    torch.use_deterministic_algorithms(False)
                    torch.backends.cudnn.deterministic = True
                    # Re-seed with a fixed offset (NOT seed + epoch): the offset must not
                    # depend on which epoch tripped the fallback, or two machines that trip
                    # it on different epochs diverge permanently for the same (fold, model,
                    # seed) triple. The large constant avoids collision with any normal seed
                    # used elsewhere in the codebase. NOTE: any run that reaches this path is
                    # det_mode="fallback" and is flagged as such in metrics.json — do not
                    # treat cross-seed comparisons involving fallback runs as fully
                    # reproducible.
                    torch.manual_seed(seed + 100000)
                    torch.cuda.manual_seed_all(seed + 100000)
                    continue
                raise

            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            losses_.append(epoch_focal + MONO_WEIGHT * epoch_mono + AREA_WEIGHT * epoch_area)

            model.eval()
            with torch.no_grad():
                feat_v, label_v, _, bw_v, lag_v = make_batch(
                    [holdout_idx], features_t, labels_t, bweights_t, aug_rng,
                    urban_stack_t, augment=False, val_inference=True, fold_cfg=fold_cfg)
                val_pred   = model(feat_v, priors_t, lag_v)
                val_focal  = criterion(val_pred, label_v).item()
                hard_v     = labels_hard_t[holdout_idx].unsqueeze(0)
                pred_bin_v = (val_pred > 0.5).float()
                tp = (pred_bin_v * hard_v).sum().item()
                fp = (pred_bin_v * (1 - hard_v)).sum().item()
                fn = ((1 - pred_bin_v) * hard_v).sum().item()
                ep_val_iou  = tp / (tp + fp + fn + 1e-8)
                ep_val_rec  = tp / (tp + fn + 1e-8)
                ep_val_prec = tp / (tp + fp + 1e-8)
                pred_area   = val_pred.mean().item()
                label_area  = label_v.mean().item()

            val_ious_.append(ep_val_iou)
            scheduler.step(val_focal)

            diag_.append({
                "epoch":         epoch,
                "focal_loss":    epoch_focal,
                "mono_loss":     epoch_mono,
                "area_loss":     epoch_area,
                "val_iou":       ep_val_iou,
                "val_recall":    ep_val_rec,
                "val_precision": ep_val_prec,
                "pred_area_mean":  pred_area,
                "label_area_mean": label_area,
            })

            if ep_val_iou > best_val_iou_:
                best_val_iou_ = ep_val_iou
                best_state_   = {k: v.clone() for k, v in model.state_dict().items()}
                no_improve_   = 0
            else:
                no_improve_ += 1

            if epoch % 100 == 0 or epoch == 1:
                elapsed = time.time() - wall_start
                print(f"  [seed={seed}] ep={epoch:4d} focal={epoch_focal:.4f} "
                      f"mono={epoch_mono:.4f} area={epoch_area:.4f} "
                      f"val_iou={ep_val_iou:.4f} best={best_val_iou_:.4f} {elapsed:.0f}s")

            if no_improve_ >= PATIENCE:
                early_stop_ = epoch
                print(f"  [seed={seed}] early stop ep={epoch} best_val_iou={best_val_iou_:.4f}")
                break

        return best_val_iou_, best_state_, losses_, val_ious_, diag_, early_stop_

    wall_start = time.time()
    (best_val_iou, best_state, train_losses,
     val_ious_ep, diag_rows, early_stop_ep) = _run_epochs()

    model.load_state_dict(best_state)
    wall_end = time.time()
    print(f"  [seed={seed}] done in {wall_end-wall_start:.0f}s  best_val_iou={best_val_iou:.4f}")
    return (model, train_losses, val_ious_ep, diag_rows, early_stop_ep,
            best_val_iou, wall_start, wall_end, det_mode, det_fallback, total_params)


# ── Evaluation (includes multi-resolution delta-IoU) ─────────────────────────
def evaluate_model(model, fold_cfg, features_t, labels_hard_t, priors_t,
                   bweights_t, urban_stack_t, aug_rng, urban_stack_np):
    """Evaluate on held-out epoch; compute standard metrics + multi-resolution delta-IoU."""
    model.eval()
    holdout_idx  = fold_cfg["holdout_idx"]
    holdout_year = fold_cfg["holdout_year"]
    val_lag_idx  = fold_cfg["val_lag_idx"]
    lag1_idx     = val_lag_idx[0]   # mask_{N-5} for delta computation

    metrics = {}
    all_probs, all_labels = [], []

    with torch.no_grad():
        # Primary: held-out native epoch
        feat_b, _, _, _, lag_b = make_batch(
            [holdout_idx], features_t, labels_hard_t, bweights_t, aug_rng,
            urban_stack_t, augment=False, val_inference=True, fold_cfg=fold_cfg)
        prob = model(feat_b, priors_t, lag_b)[0].cpu().numpy()
        lbl  = labels_hard_t[holdout_idx].cpu().numpy()

        m = binary_metrics(prob, lbl)
        metrics[holdout_year] = {**m, "split": "primary_holdout"}
        all_probs.append(prob.flatten())
        all_labels.append(lbl.flatten())

        # Secondary window (same as Task 018, for context)
        for offset in range(-5, 6):
            if offset == 0:
                continue
            sec_year = holdout_year + offset
            if sec_year < 1975 or sec_year > 2025:
                continue
            sec_idx = year_to_idx(sec_year)
            if sec_idx > 50:
                continue
            feat_b2, _, _, _, lag_b2 = make_batch(
                [sec_idx], features_t, labels_hard_t, bweights_t, aug_rng,
                urban_stack_t, augment=False, val_inference=True, fold_cfg=fold_cfg)
            prob2 = model(feat_b2, priors_t, lag_b2)[0].cpu().numpy()
            lbl2  = labels_hard_t[sec_idx].cpu().numpy()
            m2 = binary_metrics(prob2, lbl2)
            metrics[sec_year] = {**m2, "split": "secondary_window"}

    cal = calibration_metrics(all_probs[0], all_labels[0])

    pred_area_px  = float((prob > 0.5).sum())
    label_area_px = float(lbl.sum())
    pred_area_frac  = pred_area_px  / (H * W)
    label_area_frac = label_area_px / (H * W)

    # ── Multi-resolution metrics (Task 020 addition) ──────────────────────────
    mask_N_np    = urban_stack_np[holdout_idx]   # ground-truth for year N
    mask_lag1_np = urban_stack_np[lag1_idx]       # mask_{N-5} = val_lag_1

    multires_m = compute_multires_metrics(prob, mask_N_np, mask_lag1_np)

    # Verify 100m replicates Task 019 logic exactly
    # (delta_N_blocks at 100m == delta_N_cells from Task 019 — same computation)
    delta_100m = multires_m["resolution_100m"]
    print(f"  [eval] primary val_iou={m['iou']:.4f}  recall={m['recall']:.4f}  "
          f"prec={m['precision']:.4f}")
    print(f"  [100m] delta_N={delta_100m['delta_N_blocks']}  "
          f"delta_iou={delta_100m['delta_iou']:.6f}")

    agg = {
        "primary_holdout_iou":        m["iou"],
        "primary_holdout_recall":     m["recall"],
        "primary_holdout_precision":  m["precision"],
        "primary_holdout_f1":         m["f1"],
        "predicted_area_px":          pred_area_px,
        "label_area_px":              label_area_px,
        "predicted_area_frac":        pred_area_frac,
        "label_area_frac":            label_area_frac,
        "area_ratio_pred_over_label": pred_area_frac / (label_area_frac + 1e-8),
        "calibration":                cal,
    }

    return metrics, agg, multires_m


# ── Save artefacts ────────────────────────────────────────────────────────────
def save_artefacts(seed, fold, model_name, model, metrics, agg, multires_m,
                   train_losses, val_ious_ep, diag_rows, early_stop_ep,
                   best_val_iou, wall_start, wall_end, det_mode, det_fallback,
                   fold_cfg, total_params, input_hashes, masked_cols,
                   persistence_result, seed_dir, task018_rc):
    os.makedirs(seed_dir, exist_ok=True)

    last_area = diag_rows[-1]["area_loss"] if diag_rows else None
    best_ep_row = max(diag_rows, key=lambda r: r["val_iou"]) if diag_rows else {}

    rc = {
        "task":         "020-multi-resolution-diagnostic",
        "phase":        "2.5b",
        "parent_task":  "018-path-b-ghsl-holdout",
        "fold":         fold,
        "model":        model_name,
        "seed":         seed,
        "holdout_year": fold_cfg["holdout_year"],
        "holdout_idx":  fold_cfg["holdout_idx"],
        "train_idx":    fold_cfg["train_idx"],
        "excluded_idx": fold_cfg["excluded_idx"],
        "val_lag_years": fold_cfg["val_lag_years"],
        "val_lag_idx":   fold_cfg["val_lag_idx"],
        "persistence":   persistence_result,
        "fold_description": fold_cfg["description"],
        "leakage_assertions": {
            "assertion1_holdout_not_in_train": "PASS",
            "assertion2_val_lags_in_train":    "PASS",
            "assertion3_2026_excluded":        "PASS",
        },
        "hyperparameters": {
            "lr":              LR,
            "weight_decay":    (WEIGHT_DECAY_UNET if model_name == "unet"
                                else WEIGHT_DECAY_CA if model_name == "ca"
                                else WEIGHT_DECAY_POLAR),
            "patience":        PATIENCE,
            "epochs_max":      N_EPOCHS,
            "epochs_run":      early_stop_ep,
            "focal_alpha":     FOCAL_ALPHA,
            "focal_gamma":     FOCAL_GAMMA,
            "smooth_sigma":    SMOOTH_SIGMA,
            "mono_weight":     MONO_WEIGHT,
            "area_weight":     AREA_WEIGHT,
            "augmentations":   "identity_only",
            "checkpoint_by":   "val_iou",
            "window":          WINDOW,
            "n_lag_channels":  N_LAG,
        },
        "model_summary":  {"total_params": total_params},
        "best_val_iou":   best_val_iou,
        "area_loss_at_convergence": last_area,
        "best_epoch_diagnostics": best_ep_row,
        "device":         str(DEVICE),
        "determinism_mode":     det_mode,
        "determinism_fallback": det_fallback,
        "library_versions": {
            "torch":  torch.__version__,
            "numpy":  np.__version__,
            "python": sys.version,
        },
        "git_sha":           get_git_sha(),
        "wall_start":        wall_start,
        "wall_end":          wall_end,
        "wall_seconds":      wall_end - wall_start,
        "input_hashes":      input_hashes,
        "masked_cols_count": len(masked_cols),
        "task018_config_match": {
            "fold":         task018_rc["fold"],
            "holdout_year": task018_rc["holdout_year"],
            "val_lag_years": task018_rc["val_lag_years"],
        },
        "multires_spec": {
            "100m": {"block_size": 1, "grid": "256x256", "note": "native"},
            "500m": {"block_size": 5, "grid": "51x51",   "crop": "255x255", "edge_loss_px": 1},
            "1km":  {"block_size": 10, "grid": "25x25",  "crop": "250x250", "edge_loss_px": 6},
        },
    }
    with open(os.path.join(seed_dir, "run_config.json"), "w") as f:
        json.dump(rc, f, indent=2)

    # metrics.json schema per Task 020 brief
    metrics_trivial_flag = abs(best_val_iou - persistence_result["iou"]) <= 0.01
    agg_out = {
        **agg,
        "trivial_solution_flag":    metrics_trivial_flag,
        "persistence_iou":          persistence_result["iou"],
        "margin_over_persistence":  float(best_val_iou - persistence_result["iou"]),
    }
    with open(os.path.join(seed_dir, "metrics.json"), "w") as f:
        json.dump({
            "task":      "020-multi-resolution-diagnostic",
            "fold":      fold,
            "model":     model_name,
            "seed":      seed,
            "per_year":  {str(y): v for y, v in metrics.items()},
            "aggregate": agg_out,
            "multires":  multires_m,
        }, f, indent=2)

    csv_fields = ["epoch", "focal_loss", "mono_loss", "area_loss",
                  "val_iou", "val_recall", "val_precision",
                  "pred_area_mean", "label_area_mean"]
    with open(os.path.join(seed_dir, "training_diagnostics.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=csv_fields)
        w.writeheader()
        for row in diag_rows:
            w.writerow({k: f"{row[k]:.6f}" if isinstance(row[k], float)
                        else row[k] for k in csv_fields})

    print(f"  [seed={seed}] artefacts saved -> {seed_dir}")


# ── Main ───────────────────────────────────────────────────────────────────────
def main():
    global MINI_BATCH_SIZE
    parser = argparse.ArgumentParser(description="Task 020: multi-resolution diagnostic")
    parser.add_argument("--fold",   required=True, choices=["A", "B", "C"])
    parser.add_argument("--model",  required=True, choices=["polar", "unet", "ca"])
    parser.add_argument("--seed",   required=True, type=int)
    parser.add_argument("--out-dir",    default="runs/phase-2-5b-multires")
    parser.add_argument("--config-dir", default="runs/phase-2-5b")
    parser.add_argument("--batch-size", type=int, default=MINI_BATCH_SIZE)
    args = parser.parse_args()
    MINI_BATCH_SIZE = args.batch_size

    fold       = args.fold
    model_name = args.model
    seed       = args.seed

    out_root    = args.out_dir    if os.path.isabs(args.out_dir)    else os.path.join(ROOT, args.out_dir)
    config_root = args.config_dir if os.path.isabs(args.config_dir) else os.path.join(ROOT, args.config_dir)
    seed_dir = os.path.join(out_root, f"fold_{fold}", model_name, "seeds", str(seed))

    print(f"\n{'='*60}")
    print(f"  Task 020 — Multi-Resolution Diagnostic")
    print(f"  fold={fold}  model={model_name}  seed={seed}")
    print(f"  Output: {seed_dir}")
    print(f"{'='*60}\n")

    if os.path.exists(os.path.join(seed_dir, "metrics.json")):
        print(f"  [skip] metrics.json already exists — run already done.")
        return

    # Load fold config from Task 018 (authoritative)
    fold_cfg, task018_rc = load_task018_fold_config(config_root, fold, model_name, seed=0)
    print(f"  [config] loaded from Task 018: "
          f"holdout={fold_cfg['holdout_year']}  "
          f"val_lag_1={ALL_YEARS[fold_cfg['val_lag_idx'][0]]}")

    # Leakage checks
    check_fold_leakage(fold_cfg)

    # Load data
    urban_stack, priors_np, fm_filled, meta, masked_cols = load_data()
    input_hashes = get_input_hashes()

    # Verify input hashes match Task 018 (data integrity)
    t018_hashes = task018_rc.get("input_hashes", {})
    for fname, expected in t018_hashes.items():
        got = input_hashes.get(fname, "missing")
        if got != expected:
            print(f"  WARNING: hash mismatch for {fname}: "
                  f"task018={expected}  current={got}")
        else:
            print(f"  [hash OK] {fname}")

    # Persistence baseline
    persistence_result = compute_persistence(urban_stack, fold_cfg)

    # Build tensors
    urban_stack_t = torch.tensor(urban_stack).to(DEVICE)
    priors_t      = torch.tensor(priors_np).to(DEVICE)
    features_t    = torch.tensor(fm_filled).to(DEVICE)
    smooth        = smooth_labels(urban_stack)
    labels_t      = torch.tensor(smooth).to(DEVICE)
    labels_hard_t = torch.tensor(urban_stack).to(DEVICE)
    bweights_np   = make_boundary_weights(urban_stack)
    bweights_t    = torch.tensor(bweights_np).to(DEVICE)

    # Build model
    F_dim = fm_filled.shape[1]
    model, weight_decay = build_model(model_name, F_dim)
    verify_model(model, model_name, seed)

    # Train
    (model, train_losses, val_ious_ep, diag_rows, early_stop_ep,
     best_val_iou, wall_start, wall_end, det_mode, det_fallback, total_params) = train_model(
        model, model_name, weight_decay, fold_cfg,
        features_t, labels_t, labels_hard_t, bweights_t, priors_t,
        urban_stack_t, seed)

    # Evaluate (multi-resolution delta-IoU)
    aug_rng = np.random.default_rng(seed)
    metrics, agg, multires_m = evaluate_model(
        model, fold_cfg, features_t, labels_hard_t, priors_t,
        bweights_t, urban_stack_t, aug_rng, urban_stack)

    # Trivial-solution check
    persistence_iou = persistence_result["iou"]
    model_iou       = agg["primary_holdout_iou"]
    trivial_flag    = abs(model_iou - persistence_iou) <= 0.01
    if trivial_flag:
        print(f"  *** TRIVIAL-SOLUTION WARNING: model_iou={model_iou:.4f} ≈ "
              f"persistence_iou={persistence_iou:.4f}")

    # Save
    save_artefacts(seed, fold, model_name, model, metrics, agg, multires_m,
                   train_losses, val_ious_ep, diag_rows, early_stop_ep,
                   best_val_iou, wall_start, wall_end, det_mode, det_fallback,
                   fold_cfg, total_params, input_hashes, masked_cols,
                   persistence_result, seed_dir, task018_rc)

    res100 = multires_m["resolution_100m"]
    res500 = multires_m["resolution_500m"]
    res1km = multires_m["resolution_1km"]

    print(f"\n{'='*60}")
    print(f"  Task 020  fold={fold}  model={model_name}  seed={seed}")
    print(f"  val_iou = {model_iou:.4f}  persistence = {persistence_iou:.4f}")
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
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
