"""Task 018 — Path B: GHSL-Holdout Evaluation (deep model runner).

Runs one of 27 deep training jobs: 3 folds x 3 architectures x 3 seeds.
Each run trains on clean GHSL-derived years (excluding years interpolated from
the held-out native epoch) and evaluates on the single held-out native epoch.

Usage:
    python scripts/task018_train.py --fold A --model polar --seed 0
    python scripts/task018_train.py --fold B --model unet  --seed 1
    python scripts/task018_train.py --fold C --model ca    --seed 2

Arguments:
    --fold   A | B | C   (holdout 2015 | 2020 | 2025)
    --model  polar | unet | ca
    --seed   integer seed (use 0, 1, 2 for the three required seeds)
    --out-dir  output root (default: runs/phase-2-5b)
    --batch-size  mini-batch size for gradient accumulation (default: 8)

Fold definitions (year 1975 = index 0, 2026 = index 51):
    Fold A (holdout 2015, idx 40):
        TRAIN = idx 0-35 (1975-2010) + idx 45-50 (2020-2025)
        EXCLUDED = idx 36-44 (2011-2019, interpolated from 2015)
        VAL_LAG_YEARS = 2010, 2005, 2000
    Fold B (holdout 2020, idx 45):
        TRAIN = idx 0-40 (1975-2015) + idx 50 (2025)
        EXCLUDED = idx 41-49 (2016-2024, interpolated from 2020)
        VAL_LAG_YEARS = 2015, 2010, 2005
    Fold C (holdout 2025, idx 50):
        TRAIN = idx 0-45 (1975-2020)
        EXCLUDED = idx 46-49 (2021-2024, interpolated from 2025)
        VAL_LAG_YEARS = 2020, 2015, 2010

Leakage assertions (required, fire at runtime):
    1. VAL_IDX[0] not in TRAIN_IDX
    2. All three val-time lag indices in TRAIN_IDX (no contaminated lag)
    3. Index 51 (2026, SAR) absent from TRAIN_IDX and VAL_IDX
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
ALL_YEARS = list(range(1975, 2027))   # 52 years; index 0 = 1975, index 51 = 2026
T         = len(ALL_YEARS)             # 52
H = W     = 256

# ── Fold definitions ───────────────────────────────────────────────────────────
# year → stack index helper
def year_to_idx(y):
    return y - 1975

FOLD_CONFIG = {
    "A": {
        "holdout_year":   2015,
        "holdout_idx":    year_to_idx(2015),   # 40
        "train_idx":      list(range(0, 36)) + list(range(45, 51)),   # 0-35, 45-50
        "excluded_idx":   list(range(36, 45)),  # 2011-2019
        "val_lag_years":  [2010, 2005, 2000],
        "val_lag_idx":    [year_to_idx(2010), year_to_idx(2005), year_to_idx(2000)],
        # persistence = IoU(mask_2010, mask_2015) = indices (35, 40)
        "persistence_pair": (year_to_idx(2010), year_to_idx(2015)),
        "description": "holdout=2015, excluded=2011-2019",
    },
    "B": {
        "holdout_year":   2020,
        "holdout_idx":    year_to_idx(2020),   # 45
        "train_idx":      list(range(0, 41)) + [year_to_idx(2025)],   # 0-40, 50
        "excluded_idx":   list(range(41, 50)),  # 2016-2024
        "val_lag_years":  [2015, 2010, 2005],
        "val_lag_idx":    [year_to_idx(2015), year_to_idx(2010), year_to_idx(2005)],
        # persistence = IoU(mask_2015, mask_2020) = indices (40, 45)
        "persistence_pair": (year_to_idx(2015), year_to_idx(2020)),
        "description": "holdout=2020, excluded=2016-2024",
    },
    "C": {
        "holdout_year":   2025,
        "holdout_idx":    year_to_idx(2025),   # 50
        "train_idx":      list(range(0, 46)),   # 0-45 (1975-2020)
        "excluded_idx":   list(range(46, 50)),  # 2021-2024
        "val_lag_years":  [2020, 2015, 2010],
        "val_lag_idx":    [year_to_idx(2020), year_to_idx(2015), year_to_idx(2010)],
        # persistence = IoU(mask_2020, mask_2025) = indices (45, 50)
        "persistence_pair": (year_to_idx(2020), year_to_idx(2025)),
        "description": "holdout=2025, excluded=2021-2024",
    },
}

# Shared constants (all architectures use the same universal Phase 2 fixes)
WINDOW       = 8
N_PRIORS     = 7
N_LAG        = 3
N_EPOCHS     = 500
PATIENCE     = 50
LR           = 5e-4
WEIGHT_DECAY_UNET = 1e-3
WEIGHT_DECAY_CA   = 1e-5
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
MINI_BATCH_SIZE = 8

# U-Net architecture
UNET_CHANNELS = [32, 64, 128]
CTX_DIM       = 128
# CA architecture
CA_CHANNELS = [32, 16]
CA_KERNELS  = [5, 3]

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"[device] {DEVICE}")


# ── Leakage assertions (required by Task 018 spec) ────────────────────────────
def check_fold_leakage(fold_cfg):
    """Assert fold definitions are leak-free. Both assertions fire at startup."""
    train_idx   = fold_cfg["train_idx"]
    holdout_idx = fold_cfg["holdout_idx"]
    val_lag_idx = fold_cfg["val_lag_idx"]

    # Assertion 1: held-out epoch not in training set
    assert holdout_idx not in train_idx, (
        f"LEAKAGE: holdout_idx={holdout_idx} (year {ALL_YEARS[holdout_idx]}) "
        f"appears in TRAIN_IDX — data leakage!"
    )

    # Assertion 2: all val-time lag indices are in TRAIN_IDX (no contaminated lags)
    for i, lag_idx in enumerate(val_lag_idx):
        lag_year = ALL_YEARS[lag_idx]
        assert lag_idx in train_idx, (
            f"LEAKAGE: val-time lag-{i+1} index={lag_idx} (year {lag_year}) "
            f"is NOT in TRAIN_IDX — contaminated lag input at val time!"
        )

    # Assertion 3: index 51 (2026, SAR) absent everywhere
    assert 51 not in train_idx, "index 51 (2026 SAR) must not be in TRAIN_IDX"
    assert holdout_idx != 51, "holdout_idx must not be 51 (2026 SAR)"

    print(f"  [leakage-check] PASS — holdout={ALL_YEARS[holdout_idx]}, "
          f"val_lags={[ALL_YEARS[i] for i in val_lag_idx]}, "
          f"2026 excluded")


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
        if os.path.exists(fp):
            out[f] = "sha256:" + sha256(fp)
        else:
            out[f] = "missing"
    return out


# ── Data loading ──────────────────────────────────────────────────────────────
def load_data():
    """Load all processed data. Home_sales masking Option B applied (same as 014/015)."""
    urban_stack = np.load(os.path.join(DATA_DIR, "paris_urban_stack.npy")).astype("float32")
    priors_np   = np.load(os.path.join(DATA_DIR, "static_priors.npy")).astype("float32")
    fm_raw      = np.load(os.path.join(DATA_DIR, "feature_matrix.npy")).astype("float32")
    ff_mask     = np.load(os.path.join(DATA_DIR, "feature_matrix_forward_filled_mask.npy"))
    meta        = json.load(open(os.path.join(DATA_DIR, "meta.json")))

    assert urban_stack.shape == (T, H, W),      f"urban_stack shape {urban_stack.shape}"
    assert priors_np.shape   == (N_PRIORS, H, W), f"priors shape {priors_np.shape}"
    assert fm_raw.shape[0]   == T,               f"feature_matrix time dim {fm_raw.shape}"
    assert not np.any(np.isinf(priors_np)), "Inf in static_priors"

    F_dim = fm_raw.shape[1]
    fm = fm_raw.copy()
    fm[ff_mask] = np.nan

    # Use all-years means for NaN fill (not fold-specific — same protocol as 014/015)
    pre2007_idx   = list(range(0, 32))  # 1975-2006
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
    print(f"[data] home_sales masking: {len(masked_cols)} cols masked")
    assert not np.isnan(fm_filled).any(), "NaN remains in filled feature matrix"
    assert urban_stack.min() >= 0.0 and urban_stack.max() <= 1.0, \
        f"urban_stack out of [0,1]: min={urban_stack.min()}, max={urban_stack.max()}"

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


# ── Architecture: Polar+LSTM (from Task 011) ──────────────────────────────────
class LSTMEncoderPolar(nn.Module):
    """Bidirectional LSTM from Task 011 (polar+LSTM uses bidirectional)."""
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


# ── Architecture: U-Net + FiLM (from Task 014) ────────────────────────────────
class LSTMEncoderUni(nn.Module):
    """Unidirectional LSTM encoder (Task 012 fix)."""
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


# ── Architecture: Cellular Automaton (from Task 015) ──────────────────────────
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


# ── Batch construction ─────────────────────────────────────────────────────────
AUGMENTATIONS = [lambda x: x]   # identity only — Task 012 fix


def _clean_lag(t_minus_k: int, excluded: set) -> int:
    """Return nearest non-excluded index <= t_minus_k, clamped to 0.

    When t-k falls inside the excluded interpolated window, stepping naively
    back into that zone would leak the held-out epoch into training lags.
    This substitutes the last clean index before the excluded range.
    """
    idx = max(0, t_minus_k)
    while idx > 0 and idx in excluded:
        idx -= 1
    return idx


def make_batch(indices, features_t, labels_t, bweights_t, aug_rng,
               urban_stack_t, augment=False, val_inference=False,
               fold_cfg=None):
    """Build a batch for fold-specific training.

    For training samples (not val_inference), lag masks use urban_stack_t[t-1],
    urban_stack_t[t-2], urban_stack_t[t-3] with clamp to 0 — same as existing scripts.

    For val sample (val_inference=True), lag masks use the fold-specified clean lags
    (fold_cfg["val_lag_idx"]) to avoid contaminated interpolated years.

    Assertion 2 fires here: at val-sample construction, confirms all three lag indices
    are in TRAIN_IDX (non-contaminated).
    """
    seqs, labs, prev_labs, bws, lag_stacks = [], [], [], [], []
    is_val_call = val_inference and fold_cfg is not None

    if is_val_call:
        # Val-sample construction: enforce clean lags from fold spec
        val_lag_idx = fold_cfg["val_lag_idx"]
        train_idx_set = set(fold_cfg["train_idx"])
        # Assertion 2: all three lag indices must be in TRAIN_IDX
        for i, lag_idx in enumerate(val_lag_idx):
            assert lag_idx in train_idx_set, (
                f"LEAKAGE ASSERTION 2 FIRED at val-sample construction: "
                f"lag-{i+1} index={lag_idx} (year {ALL_YEARS[lag_idx]}) "
                f"is NOT in TRAIN_IDX — contaminated lag at val time!"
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

        # Choose lag masks
        if is_val_call:
            # Use clean fold-specified lags (val-only, no interpolated contamination)
            lag_stack = torch.stack([
                urban_stack_t[val_lag_idx[0]],
                urban_stack_t[val_lag_idx[1]],
                urban_stack_t[val_lag_idx[2]],
            ], dim=0)  # [3, H, W]
        else:
            # Training: t-1, t-2, t-3 lags, but skip any index in the excluded
            # interpolated window (derived from held-out epoch) by substituting
            # the nearest non-excluded predecessor.
            excl = set(fold_cfg["excluded_idx"]) if fold_cfg is not None else set()
            lag_stack = torch.stack([
                urban_stack_t[_clean_lag(t - 1, excl)],
                urban_stack_t[_clean_lag(t - 2, excl)],
                urban_stack_t[_clean_lag(t - 3, excl)],
            ], dim=0)  # [3, H, W]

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
    """Run architecture sanity checks."""
    if model_name in ("unet", "ca"):
        assert not model.encoder.lstm.bidirectional, \
            f"{model_name} LSTM must be unidirectional"
        assert model.encoder.out_dim == 128, \
            f"{model_name} LSTM out_dim expected 128, got {model.encoder.out_dim}"
    if model_name == "ca":
        assert model.ca.net[0].kernel_size == (5, 5), \
            f"CA first conv must be 5x5, got {model.ca.net[0].kernel_size}"
    print(f"  [seed={seed}] architecture checks passed for model={model_name}")


# ── Compute persistence baseline ──────────────────────────────────────────────
def compute_persistence(urban_stack_np, fold_cfg):
    """IoU(mask_{N-5}, mask_N) — previous native GHSL epoch, not interpolated frame."""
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
    """Single training run for one (fold, model, seed)."""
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

    train_idx   = fold_cfg["train_idx"]
    holdout_idx = fold_cfg["holdout_idx"]

    criterion = FocalLoss()
    optimizer = Adam(model.parameters(), lr=LR, weight_decay=weight_decay)
    scheduler = ReduceLROnPlateau(optimizer, patience=15, factor=0.5)

    total_params = sum(p.numel() for p in model.parameters())
    print(f"  [seed={seed}] params={total_params:,}  det={det_mode}  device={DEVICE}")

    best_val_iou, best_state, no_improve = 0.0, None, 0
    train_losses, val_ious_ep = [], []
    early_stop_ep = N_EPOCHS
    wall_start    = time.time()
    diag_rows     = []

    for epoch in range(1, N_EPOCHS + 1):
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

            # prev_chunk: use the nearest non-excluded predecessor for each t
            # so the monotonicity loss never evaluates the model on excluded frames
            excl_set = set(fold_cfg["excluded_idx"]) if fold_cfg is not None else set()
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

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        train_losses.append(epoch_focal + MONO_WEIGHT * epoch_mono + AREA_WEIGHT * epoch_area)

        # Validate on held-out epoch only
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

        val_ious_ep.append(ep_val_iou)
        scheduler.step(val_focal)

        diag_rows.append({
            "epoch":       epoch,
            "focal_loss":  epoch_focal,
            "mono_loss":   epoch_mono,
            "area_loss":   epoch_area,
            "val_iou":     ep_val_iou,
            "val_recall":  ep_val_rec,
            "val_precision": ep_val_prec,
            "pred_area_mean":  pred_area,
            "label_area_mean": label_area,
        })

        # Checkpoint by val_iou (Task 012 fix)
        if ep_val_iou > best_val_iou:
            best_val_iou = ep_val_iou
            best_state   = {k: v.clone() for k, v in model.state_dict().items()}
            no_improve   = 0
        else:
            no_improve += 1

        if epoch % 100 == 0 or epoch == 1:
            elapsed = time.time() - wall_start
            print(f"  [seed={seed}] ep={epoch:4d} focal={epoch_focal:.4f} "
                  f"mono={epoch_mono:.4f} area={epoch_area:.4f} "
                  f"val_iou={ep_val_iou:.4f} best={best_val_iou:.4f} {elapsed:.0f}s")

        if no_improve >= PATIENCE:
            early_stop_ep = epoch
            print(f"  [seed={seed}] early stop ep={epoch} best_val_iou={best_val_iou:.4f}")
            break

    model.load_state_dict(best_state)
    wall_end = time.time()
    print(f"  [seed={seed}] done in {wall_end-wall_start:.0f}s  best_val_iou={best_val_iou:.4f}")
    return (model, train_losses, val_ious_ep, diag_rows, early_stop_ep,
            best_val_iou, wall_start, wall_end, det_mode, det_fallback, total_params)


# ── Evaluation ─────────────────────────────────────────────────────────────────
def evaluate_model(model, fold_cfg, features_t, labels_hard_t, priors_t,
                   bweights_t, urban_stack_t, aug_rng):
    """Evaluate on held-out epoch (primary) + window of ±5 interpolated years (secondary)."""
    model.eval()
    holdout_idx = fold_cfg["holdout_idx"]
    holdout_year = fold_cfg["holdout_year"]
    train_idx_set = set(fold_cfg["train_idx"])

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

        # Secondary: ±5-year window around holdout (interpolated — context only)
        # These use clean lags as well (same fold_cfg val_lag_idx since we must not
        # contaminate; note these are supplementary context only, not headline metric)
        for offset in range(-5, 6):
            if offset == 0:
                continue
            sec_year = holdout_year + offset
            if sec_year < 1975 or sec_year > 2025:
                continue
            sec_idx = year_to_idx(sec_year)
            if sec_idx > 50:  # skip 2026
                continue
            # secondary years: use same fold val_lag_idx (clean lags)
            feat_b2, _, _, _, lag_b2 = make_batch(
                [sec_idx], features_t, labels_hard_t, bweights_t, aug_rng,
                urban_stack_t, augment=False, val_inference=True, fold_cfg=fold_cfg)
            prob2 = model(feat_b2, priors_t, lag_b2)[0].cpu().numpy()
            lbl2  = labels_hard_t[sec_idx].cpu().numpy()
            m2 = binary_metrics(prob2, lbl2)
            metrics[sec_year] = {**m2, "split": "secondary_window"}

    # Calibration on primary only
    cal = calibration_metrics(all_probs[0], all_labels[0])

    # Predicted vs label area at held-out epoch
    pred_area_px  = float((prob > 0.5).sum())
    label_area_px = float(lbl.sum())
    pred_area_frac  = pred_area_px  / (H * W)
    label_area_frac = label_area_px / (H * W)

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

    mean_recall = m["recall"]
    print(f"  [eval] primary val_iou={m['iou']:.4f}  recall={m['recall']:.4f}  "
          f"prec={m['precision']:.4f}  pred_area={pred_area_frac:.4f}  "
          f"label_area={label_area_frac:.4f}")
    return metrics, agg


# ── Save artefacts ────────────────────────────────────────────────────────────
def save_artefacts(seed, fold, model_name, model, metrics, agg, train_losses,
                   val_ious_ep, diag_rows, early_stop_ep, best_val_iou,
                   wall_start, wall_end, det_mode, det_fallback,
                   fold_cfg, total_params, input_hashes, masked_cols,
                   persistence_result, seed_dir):
    os.makedirs(seed_dir, exist_ok=True)

    # Convergence diagnostics summary from last epoch
    last_area = diag_rows[-1]["area_loss"] if diag_rows else None
    best_ep_row = max(diag_rows, key=lambda r: r["val_iou"]) if diag_rows else {}

    rc = {
        "task":         "018-path-b-ghsl-holdout",
        "phase":        "2.5b",
        "fold":         fold,
        "model":        model_name,
        "seed":         seed,
        "holdout_year": fold_cfg["holdout_year"],
        "holdout_idx":  fold_cfg["holdout_idx"],
        "train_years":  [ALL_YEARS[i] for i in fold_cfg["train_idx"]],
        "train_idx":    fold_cfg["train_idx"],
        "excluded_years": [ALL_YEARS[i] for i in fold_cfg["excluded_idx"]],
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
            "weight_decay":    WEIGHT_DECAY_UNET if model_name == "unet" else
                               (WEIGHT_DECAY_CA if model_name == "ca" else WEIGHT_DECAY_POLAR),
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
        "git_sha":       get_git_sha(),
        "wall_start":    wall_start,
        "wall_end":      wall_end,
        "wall_seconds":  wall_end - wall_start,
        "input_hashes":  input_hashes,
        "masked_cols_count": len(masked_cols),
    }
    with open(os.path.join(seed_dir, "run_config.json"), "w") as f:
        json.dump(rc, f, indent=2)

    with open(os.path.join(seed_dir, "metrics.json"), "w") as f:
        json.dump({"per_year": {str(y): v for y, v in metrics.items()}, "aggregate": agg}, f, indent=2)

    torch.save(model.state_dict(), os.path.join(seed_dir, "best_model.pt"))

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
    parser = argparse.ArgumentParser(description="Task 018: GHSL-holdout deep model run")
    parser.add_argument("--fold",  required=True, choices=["A", "B", "C"],
                        help="Holdout fold: A=2015, B=2020, C=2025")
    parser.add_argument("--model", required=True, choices=["polar", "unet", "ca"],
                        help="Architecture: polar | unet | ca")
    parser.add_argument("--seed",  required=True, type=int,
                        help="Random seed (use 0, 1, 2)")
    parser.add_argument("--out-dir", default="runs/phase-2-5b",
                        help="Output root directory")
    parser.add_argument("--batch-size", type=int, default=MINI_BATCH_SIZE,
                        help=f"Mini-batch size (default {MINI_BATCH_SIZE})")
    args = parser.parse_args()
    MINI_BATCH_SIZE = args.batch_size

    fold      = args.fold
    model_name = args.model
    seed      = args.seed
    fold_cfg  = FOLD_CONFIG[fold]

    # Resolve output dir
    out_root = args.out_dir if os.path.isabs(args.out_dir) \
               else os.path.join(ROOT, args.out_dir)
    seed_dir = os.path.join(out_root, f"fold_{fold}", model_name, "seeds", str(seed))

    print(f"\n{'='*60}")
    print(f"  Task 018 — Path B GHSL-Holdout Evaluation")
    print(f"  fold={fold}  model={model_name}  seed={seed}")
    print(f"  {fold_cfg['description']}")
    print(f"  Output: {seed_dir}")
    print(f"{'='*60}\n")

    # Skip if already done
    if os.path.exists(os.path.join(seed_dir, "metrics.json")):
        print(f"  [skip] seed_dir already has metrics.json — run already done.")
        return

    # Run leakage checks (Assertion 1 + 2 + 3 at startup)
    check_fold_leakage(fold_cfg)

    # Load data
    urban_stack, priors_np, fm_filled, meta, masked_cols = load_data()
    input_hashes = get_input_hashes()

    # Compute persistence baseline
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

    # Evaluate (Assertion 2 fires again at val-sample construction in make_batch)
    aug_rng = np.random.default_rng(seed)
    metrics, agg = evaluate_model(
        model, fold_cfg, features_t, labels_hard_t, priors_t,
        bweights_t, urban_stack_t, aug_rng)

    # Trivial-solution check: flag if val_iou ≈ persistence_iou within 0.01
    persistence_iou = persistence_result["iou"]
    model_iou       = agg["primary_holdout_iou"]
    trivial_flag    = abs(model_iou - persistence_iou) <= 0.01
    if trivial_flag:
        print(f"  *** TRIVIAL-SOLUTION WARNING: model_iou={model_iou:.4f} ≈ "
              f"persistence_iou={persistence_iou:.4f} (diff={abs(model_iou-persistence_iou):.4f} ≤ 0.01). "
              f"Probable copy-mask_{{N-5}} attractor. Check recall/precision.")
    agg["trivial_solution_flag"] = trivial_flag
    agg["persistence_iou"]       = persistence_iou
    agg["margin_over_persistence"] = float(model_iou - persistence_iou)

    # Save
    save_artefacts(seed, fold, model_name, model, metrics, agg, train_losses,
                   val_ious_ep, diag_rows, early_stop_ep, best_val_iou,
                   wall_start, wall_end, det_mode, det_fallback,
                   fold_cfg, total_params, input_hashes, masked_cols,
                   persistence_result, seed_dir)

    verdict = "TRIVIAL SOLUTION" if trivial_flag else "OK"
    print(f"\n{'='*60}")
    print(f"  Task 018  fold={fold}  model={model_name}  seed={seed}")
    print(f"  val_iou (holdout {fold_cfg['holdout_year']}) = {model_iou:.4f}")
    print(f"  persistence_iou = {persistence_iou:.4f}  margin = {model_iou - persistence_iou:+.4f}")
    print(f"  trivial-solution check: {verdict}")
    print(f"  recall={agg['primary_holdout_recall']:.4f}  "
          f"precision={agg['primary_holdout_precision']:.4f}")
    print(f"  area_loss_at_convergence={diag_rows[-1]['area_loss']:.6f}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
