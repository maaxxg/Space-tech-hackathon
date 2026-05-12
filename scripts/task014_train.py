"""Task 014 — U-Net + Temporal FiLM Conditioning.

Replaces PolarDecoder + CNNRefinement with UNetDecoder using Feature-wise Linear
Modulation (FiLM) for temporal context injection from the LSTM encoder.

Architecture:
  - LSTMEncoder: unidirectional, hidden=128, out_dim=128
  - UNetDecoder: 3-scale encoder-decoder (32→64→128 channels, bottleneck 128)
  - FiLM conditioning at every encoder scale and bottleneck
  - Spatial input: [B, 10, H, W] = lag_masks [3] + static_priors [7]

Universal Task 012 fixes applied:
  - AUGMENTATIONS = [identity only]
  - SMOOTH_SIGMA = 0.2
  - Checkpoint by val_iou (not val_loss)
  - MONO_WEIGHT = 0.1, AREA_WEIGHT = 0.5
  - weight_decay = 1e-3
  - Dropout 0.2 after BN→ReLU blocks

Usage:
    python scripts/task014_train.py --seeds 0 1 2 --out-dir runs/phase-2-fixes/unet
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

WINDOW     = 8    # LSTM input window
N_PRIORS   = 7
N_LAG      = 3    # number of lag mask channels
H = W      = 256

# Hyperparameters (Task 012 fixes applied)
N_EPOCHS      = 500
PATIENCE      = 50        # ≤ 50 per Task 014 spec
LR            = 5e-4
WEIGHT_DECAY  = 1e-3      # Task 012 fix: stronger regularisation (was 1e-5)
FOCAL_ALPHA   = 0.75
FOCAL_GAMMA   = 2.0
BOUNDARY_WEIGHT = 20.0
BOUNDARY_WIDTH  = 5
SMOOTH_SIGMA  = 0.2       # Task 012 fix: was 0.5
LABEL_EPSILON = 0.05
MONO_WEIGHT   = 0.1       # Task 012 fix: monotonicity loss weight
AREA_WEIGHT   = 0.5       # Task 012 fix: area constraint loss weight
DROPOUT       = 0.2       # dropout after BN→ReLU blocks
MINI_BATCH_SIZE = 8       # gradient accumulation batch size — reduce if OOM

# U-Net architecture parameters
UNET_CHANNELS = [32, 64, 128]
CTX_DIM       = 128       # LSTM output dimension (unidirectional hidden=128)
SPATIAL_IN_CH = N_LAG + N_PRIORS  # 3 + 7 = 10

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

    # Fill NaN: use pre-2007 column mean for home_sales-derived cols
    pre2007_idx = list(range(0, 32))  # 1975-2006
    pre2007_means = np.nanmean(fm[pre2007_idx, :], axis=0)
    train_means   = np.nanmean(fm[TRAIN_IDX, :], axis=0)

    fm_filled = fm.copy()
    for col in range(F_dim):
        col_nan = np.isnan(fm_filled[:, col])
        if col_nan.any():
            fill_val = pre2007_means[col] if not np.isnan(pre2007_means[col]) else train_means[col]
            if np.isnan(fill_val):
                fill_val = 0.0
            fm_filled[col_nan, col] = fill_val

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


# ── Architecture ──────────────────────────────────────────────────────────────

class LSTMEncoder(nn.Module):
    """Unidirectional LSTM encoder (Task 012 fix: bidirectional=False, out_dim=128)."""
    def __init__(self, input_size, hidden=128, dropout=DROPOUT):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden, num_layers=1,
                            batch_first=True, bidirectional=False)
        self.dropout = nn.Dropout(dropout)
        self.out_dim = hidden  # 128 (unidirectional)

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.dropout(out[:, -1, :])  # [B, 128]


class FiLMLayer(nn.Module):
    """Feature-wise Linear Modulation: out = gamma * BN(conv_out) + beta.

    ctx_dim: dimension of the context vector (128)
    n_channels: number of channels to modulate (C)
    Projects ctx to (2*C) -> split into gamma and beta.
    """
    def __init__(self, ctx_dim, n_channels):
        super().__init__()
        self.proj = nn.Linear(ctx_dim, 2 * n_channels)
        self.n_channels = n_channels

    def forward(self, x, ctx):
        """
        x:   [B, C, H, W] — feature map after BN
        ctx: [B, ctx_dim]  — temporal context vector
        Returns: [B, C, H, W]
        """
        params = self.proj(ctx)  # [B, 2*C]
        gamma = params[:, :self.n_channels].unsqueeze(-1).unsqueeze(-1)  # [B, C, 1, 1]
        beta  = params[:, self.n_channels:].unsqueeze(-1).unsqueeze(-1)  # [B, C, 1, 1]
        return gamma * x + beta


class EncoderBlock(nn.Module):
    """Single encoder block: Conv → BN → ReLU → FiLM → Conv → BN → ReLU → Dropout."""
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
        x = self.film(x, ctx)               # FiLM after first BN→ReLU
        x = self.drop(F.relu(self.bn2(self.conv2(x))))
        return x


class BottleneckBlock(nn.Module):
    """Bottleneck: Conv → BN → ReLU → FiLM."""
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
    """Single decoder block: ConvTranspose → cat(skip) → Conv → BN → ReLU → Dropout."""
    def __init__(self, in_ch, out_ch, skip_ch):
        super().__init__()
        self.up   = nn.ConvTranspose2d(in_ch, out_ch, kernel_size=2, stride=2)
        self.conv = nn.Conv2d(out_ch + skip_ch, out_ch, 3, padding=1)
        self.bn   = nn.BatchNorm2d(out_ch)
        self.drop = nn.Dropout2d(DROPOUT)

    def forward(self, x, skip):
        x = self.up(x)
        # Handle potential size mismatches from odd input dims
        if x.shape != skip.shape:
            x = F.interpolate(x, size=skip.shape[2:], mode="bilinear", align_corners=False)
        x = torch.cat([x, skip], dim=1)
        x = self.drop(F.relu(self.bn(self.conv(x))))
        return x


class UNetDecoder(nn.Module):
    """U-Net with 3-scale encoder-decoder and FiLM temporal conditioning.

    Encoder:
      scale 0 (256×256): Conv(10→32) → BN → ReLU → FiLM → Conv(32→32) → BN → ReLU → Dropout
      scale 1 (128×128): MaxPool → Conv(32→64) → BN → ReLU → FiLM → Conv(64→64) → BN → ReLU → Dropout
      scale 2 (64×64):   MaxPool → Conv(64→128) → BN → ReLU → FiLM → Conv(128→128) → BN → ReLU → Dropout
      bottleneck (32×32): MaxPool → Conv(128→128) → BN → ReLU → FiLM

    Decoder:
      up1 (64×64):   ConvTranspose(128→64) → cat(skip scale 2, 128ch) → Conv(192→64) → BN → ReLU → Dropout
      up2 (128×128): ConvTranspose(64→32)  → cat(skip scale 1, 64ch)  → Conv(96→32)  → BN → ReLU → Dropout
      up3 (256×256): ConvTranspose(32→16)  → cat(skip scale 0, 32ch)  → Conv(48→16)  → BN → ReLU → Dropout

    Output: Conv(16→1, 1×1) → sigmoid → [B, H, W]
    """
    def __init__(self, in_spatial_ch=SPATIAL_IN_CH, ctx_dim=CTX_DIM):
        super().__init__()
        C = UNET_CHANNELS  # [32, 64, 128]

        # Encoder
        self.enc0 = EncoderBlock(in_spatial_ch, C[0], ctx_dim)   # 256×256, 32ch
        self.enc1 = EncoderBlock(C[0], C[1], ctx_dim)             # 128×128, 64ch
        self.enc2 = EncoderBlock(C[1], C[2], ctx_dim)             # 64×64, 128ch
        self.pool = nn.MaxPool2d(2)

        # Bottleneck (32×32)
        self.bottleneck = BottleneckBlock(C[2], C[2], ctx_dim)    # 32×32, 128ch

        # Decoder
        # up1: ConvTranspose(128→64) → cat(skip enc2, 128ch) → Conv(192→64)
        self.dec1 = DecoderBlock(C[2], C[1], skip_ch=C[2])        # 64→64+128→64
        # up2: ConvTranspose(64→32) → cat(skip enc1, 64ch) → Conv(96→32)
        self.dec2 = DecoderBlock(C[1], C[0], skip_ch=C[1])        # 32→32+64→32
        # up3: ConvTranspose(32→16) → cat(skip enc0, 32ch) → Conv(48→16)
        self.dec3 = DecoderBlock(C[0], 16, skip_ch=C[0])          # 16→16+32→16

        # Output head
        self.out_conv = nn.Conv2d(16, 1, kernel_size=1)

    def forward(self, spatial_in, ctx):
        """
        spatial_in: [B, 10, H, W] = lag_masks[3] + static_priors[7]
        ctx:        [B, 128]       = LSTM temporal context
        Returns:    [B, H, W]      sigmoid probabilities
        """
        # Encoder path (save skips)
        s0 = self.enc0(spatial_in, ctx)     # [B, 32, 256, 256]
        s1 = self.enc1(self.pool(s0), ctx)  # [B, 64, 128, 128]
        s2 = self.enc2(self.pool(s1), ctx)  # [B, 128, 64, 64]

        # Bottleneck
        b = self.bottleneck(self.pool(s2), ctx)  # [B, 128, 32, 32]

        # Decoder path
        d1 = self.dec1(b, s2)    # [B, 64, 64, 64]
        d2 = self.dec2(d1, s1)   # [B, 32, 128, 128]
        d3 = self.dec3(d2, s0)   # [B, 16, 256, 256]

        # Output
        out = torch.sigmoid(self.out_conv(d3)).squeeze(1)  # [B, H, W]
        return out


class CityExpansionUNet(nn.Module):
    """Top-level model: LSTMEncoder + UNetDecoder with FiLM conditioning."""
    def __init__(self, n_features, n_priors=N_PRIORS, n_lag=N_LAG):
        super().__init__()
        self.encoder = LSTMEncoder(n_features, hidden=128)
        self.unet    = UNetDecoder(in_spatial_ch=n_priors + n_lag, ctx_dim=CTX_DIM)

    def forward(self, feat_seq, priors, lag_masks):
        """
        feat_seq:  [B, seq_len, F+1]   — tabular features with year_norm appended
        priors:    [N_PRIORS, H, W]    — static priors (shared, not batched)
        lag_masks: [B, 3, H, W]        — lag mask channels float32 in [0, 1]
        Returns:   [B, H, W]           — sigmoid probability map
        """
        ctx = self.encoder(feat_seq)  # [B, 128]
        B   = lag_masks.shape[0]
        p   = priors.unsqueeze(0).expand(B, -1, -1, -1)  # [B, 7, H, W]
        spatial_in = torch.cat([lag_masks, p], dim=1)     # [B, 10, H, W]
        return self.unet(spatial_in, ctx)                  # [B, H, W]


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
    """Penalise pixels where prediction decreases over time.
    pred, prev_pred: [B, H, W] float32 in [0, 1].
    Loss = mean of max(0, prev_pred - pred).
    """
    return F.relu(prev_pred - pred).mean()


def area_constraint_loss(pred, label):
    """Penalise difference in predicted vs label total area.
    pred, label: [B, H, W] float32 in [0, 1].
    """
    pred_area  = pred.mean(dim=[-2, -1])   # [B]
    label_area = label.mean(dim=[-2, -1])  # [B]
    return F.mse_loss(pred_area, label_area)


# ── Batch construction ─────────────────────────────────────────────────────────
# Task 012 fix: identity-only augmentation (no spatial aug)
AUGMENTATIONS = [lambda x: x]


def make_batch(indices, features_t, labels_t, bweights_t, aug_rng,
               urban_stack_t, augment=False, val_inference=False):
    """Build a batch.

    Returns 5 values: (padded, labs, prev_labs, bws, lag_stacks).
    lag_stacks: [B, 3, H, W] — the 3 lag mask channels for each sample.

    Temporal boundary asserts: lag years strictly before current year for val.
    val_inference=True: use features[start:t] (exclude t) to enforce temporal
    boundary on the LSTM feature sequence.
    """
    seqs, labs, prev_labs, bws, lag_stacks = [], [], [], [], []
    for t in indices:
        # ── Feature sequence ──────────────────────────────────────────────────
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

        # ── Lag masks ─────────────────────────────────────────────────────────
        # Temporal boundary asserts
        assert ALL_YEARS[max(0, t - 1)] <= ALL_YEARS[t], \
            f"Lag-1 temporal boundary violated at t={t}"
        assert ALL_YEARS[max(0, t - 2)] <= ALL_YEARS[t], \
            f"Lag-2 temporal boundary violated at t={t}"
        assert ALL_YEARS[max(0, t - 3)] <= ALL_YEARS[t], \
            f"Lag-3 temporal boundary violated at t={t}"
        if t >= 1:
            assert ALL_YEARS[max(0, t - 1)] < ALL_YEARS[t], \
                f"Lag-1 future leak at t={t}"
        if t >= 2:
            assert ALL_YEARS[max(0, t - 2)] < ALL_YEARS[t], \
                f"Lag-2 future leak at t={t}"
        if t >= 3:
            assert ALL_YEARS[max(0, t - 3)] < ALL_YEARS[t], \
                f"Lag-3 future leak at t={t}"

        lag_stack = torch.stack([
            urban_stack_t[max(0, t - 1)],
            urban_stack_t[max(0, t - 2)],
            urban_stack_t[max(0, t - 3)],
        ], dim=0)  # [3, H, W] float32

        # ── Augmentation (identity only — Task 012 fix) ───────────────────────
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
            torch.stack(lag_stacks))  # [B, 3, H, W]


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
    """ECE and Brier score."""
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
def train_unet(features_t, labels_t, labels_hard_t, bweights_t, priors_t,
               urban_stack_t, seed, runs_dir):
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
    model     = CityExpansionUNet(F_dim + 1).to(DEVICE)
    criterion = FocalLoss()
    optimizer = Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = ReduceLROnPlateau(optimizer, patience=15, factor=0.5)

    total_params = sum(p.numel() for p in model.parameters())
    print(f"  [seed={seed}] params={total_params:,}  det={det_mode}  device={DEVICE}")

    # Verify unidirectional LSTM
    assert not model.encoder.lstm.bidirectional, \
        "LSTMEncoder must be unidirectional (bidirectional=False)"
    assert model.encoder.out_dim == 128, \
        f"LSTMEncoder out_dim expected 128, got {model.encoder.out_dim}"
    print(f"  [seed={seed}] LSTM unidirectional: OK  out_dim={model.encoder.out_dim}")

    # Verify no PolarDecoder or CNNRefinement in model
    for name, module in model.named_modules():
        assert "PolarDecoder" not in type(module).__name__, \
            f"PolarDecoder found in model at {name}"
        assert "CNNRefinement" not in type(module).__name__, \
            f"CNNRefinement found in model at {name}"
    print(f"  [seed={seed}] No PolarDecoder/CNNRefinement: OK")

    # Sanity: check UNetDecoder uses ctx (FiLM)
    assert hasattr(model.unet, 'enc0') and hasattr(model.unet.enc0, 'film'), \
        "FiLM conditioning missing from encoder"
    print(f"  [seed={seed}] FiLM conditioning present: OK")

    # Task 014: checkpoint by val_iou (not val_loss)
    best_val_iou, best_state, no_improve = 0.0, None, 0
    train_losses, val_losses, val_ious_ep = [], [], []
    early_stop_ep = N_EPOCHS
    wall_start = time.time()

    # Per-epoch diagnostics (Task 014 requirement)
    diag_rows = []

    for epoch in range(1, N_EPOCHS + 1):
        model.train()
        epoch_focal = 0.0
        epoch_mono  = 0.0
        epoch_area  = 0.0

        # Mini-batch gradient accumulation (reduces peak memory vs full-batch).
        # Gradients are weighted by chunk_size/total so the aggregate is identical
        # to a single full-batch gradient step.
        optimizer.zero_grad()
        total_n = len(TRAIN_IDX)
        chunks  = [TRAIN_IDX[i:i + MINI_BATCH_SIZE]
                   for i in range(0, total_n, MINI_BATCH_SIZE)]
        for chunk in chunks:
            w = len(chunk) / total_n  # weight for this chunk

            feat_b, label_b, _, bw_b, lag_b = make_batch(
                chunk, features_t, labels_t, bweights_t, aug_rng,
                urban_stack_t, augment=True)
            pred = model(feat_b, priors_t, lag_b)

            prev_chunk = [max(0, t - 1) for t in chunk]
            prev_feat_b, _, _, _, lag_prev_b = make_batch(
                prev_chunk, features_t, labels_t,
                bweights_t, aug_rng, urban_stack_t, augment=False)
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

        model.eval()
        with torch.no_grad():
            tp = fp = fn = 0.0
            val_focal_acc = pred_area_acc = label_area_acc = 0.0
            val_n = len(VAL_IDX)
            val_chunks = [VAL_IDX[i:i + MINI_BATCH_SIZE]
                          for i in range(0, val_n, MINI_BATCH_SIZE)]
            for vchunk in val_chunks:
                vw = len(vchunk) / val_n
                feat_v, label_v, _, bw_v, lag_v = make_batch(
                    vchunk, features_t, labels_t, bweights_t, aug_rng,
                    urban_stack_t, augment=False, val_inference=True)
                val_pred = model(feat_v, priors_t, lag_v)
                val_focal_acc += criterion(val_pred, label_v).item() * vw

                val_hard_v = labels_hard_t[vchunk]
                pred_bin_v = (val_pred > 0.5).float()
                tp += (pred_bin_v * val_hard_v).sum().item()
                fp += (pred_bin_v * (1 - val_hard_v)).sum().item()
                fn += ((1 - pred_bin_v) * val_hard_v).sum().item()
                pred_area_acc  += val_pred.mean().item() * vw
                label_area_acc += label_v.mean().item() * vw

            val_loss_item = val_focal_acc
            ep_val_iou    = tp / (tp + fp + fn + 1e-8)
            ep_val_recall = tp / (tp + fn + 1e-8)
            ep_val_prec   = tp / (tp + fp + 1e-8)
            pred_area_mean  = pred_area_acc
            label_area_mean = label_area_acc

        val_losses.append(val_loss_item)
        val_ious_ep.append(ep_val_iou)
        scheduler.step(val_loss_item)

        # Record per-epoch diagnostics
        diag_rows.append({
            "epoch": epoch,
            "focal_loss": epoch_focal,
            "mono_loss": epoch_mono,
            "area_loss": epoch_area,
            "val_iou": ep_val_iou,
            "val_recall": ep_val_recall,
            "val_precision": ep_val_prec,
            "pred_area_mean": pred_area_mean,
            "label_area_mean": label_area_mean,
        })

        # Task 014 fix: checkpoint by val_iou (not val_loss)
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
                  f"val_iou={ep_val_iou:.4f} best_iou={best_val_iou:.4f} {elapsed:.0f}s")

        if no_improve >= PATIENCE:
            early_stop_ep = epoch
            print(f"  [seed={seed}] early stop ep={epoch} best_val_iou={best_val_iou:.4f}")
            break

    model.load_state_dict(best_state)
    wall_end = time.time()
    print(f"  [seed={seed}] done in {wall_end-wall_start:.0f}s  best_val_iou={best_val_iou:.4f}")
    return model, train_losses, val_losses, val_ious_ep, diag_rows, early_stop_ep, \
           best_val_iou, wall_start, wall_end, det_mode, det_fallback


def evaluate_unet(model, features_t, labels_hard_t, priors_t, bweights_t,
                  urban_stack_t, aug_rng):
    """Evaluate per-year metrics on val set using val_inference=True."""
    model.eval()
    per_year = {}
    all_probs, all_labels = [], []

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

            assert ALL_YEARS[max(0, t - 1)] < ALL_YEARS[t], \
                f"Lag-1 future leak in evaluate_unet at t={t}"
            assert ALL_YEARS[max(0, t - 2)] < ALL_YEARS[t], \
                f"Lag-2 future leak in evaluate_unet at t={t}"
            assert ALL_YEARS[max(0, t - 3)] < ALL_YEARS[t], \
                f"Lag-3 future leak in evaluate_unet at t={t}"

            feat_b, _, _, _, lag_b = make_batch(
                [t], features_t, labels_hard_t, bweights_t, aug_rng,
                urban_stack_t, augment=False, val_inference=True)
            prob = model(feat_b, priors_t, lag_b)[0].cpu().numpy()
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

    def cat_mean(cat):
        years_in_cat = [y for y in per_year if per_year[y]["category"] == cat]
        if not years_in_cat:
            return None
        return {
            "iou_mean": float(np.mean([per_year[y]["iou"] for y in years_in_cat])),
            "f1_mean":  float(np.mean([per_year[y]["f1"]  for y in years_in_cat])),
            "recall_mean": float(np.mean([per_year[y]["recall"] for y in years_in_cat])),
            "precision_mean": float(np.mean([per_year[y]["precision"] for y in years_in_cat])),
            "years": years_in_cat,
        }

    mean_recall_all = float(np.mean([per_year[y]["recall"] for y in per_year]))

    agg = {
        "cat_A": cat_mean("A"),
        "cat_B": cat_mean("B"),
        "cat_C": cat_mean("C"),
        "val_all_mean_iou":    float(np.mean([per_year[y]["iou"]    for y in per_year])),
        "val_all_mean_f1":     float(np.mean([per_year[y]["f1"]     for y in per_year])),
        "val_all_mean_recall": mean_recall_all,
        "calibration": cal,
        "max_input_year_per_val_sample": dict(zip([ALL_YEARS[t] for t in VAL_IDX],
                                                   max_input_years)),
    }
    print(f"  Mean recall across all val years: {mean_recall_all:.4f} "
          f"({'OK — trivial basin broken' if mean_recall_all < 0.990 else 'WARNING: recall >= 0.990, trivial basin may persist'})")
    return per_year, agg


def get_unet_predictions(model, features_t, labels_hard_t, priors_t, bweights_t,
                          urban_stack_t, aug_rng):
    """Return [len(VAL_IDX), H, W] float32 predictions on val set."""
    model.eval()
    preds = []
    with torch.no_grad():
        for t in VAL_IDX:
            feat_b, _, _, _, lag_b = make_batch(
                [t], features_t, labels_hard_t, bweights_t, aug_rng,
                urban_stack_t, augment=False, val_inference=True)
            prob = model(feat_b, priors_t, lag_b)[0].cpu().numpy().astype("float32")
            preds.append(prob)
    return np.stack(preds, axis=0)


def check_overfitting_signature(diag_rows):
    """Check for overfitting: Cat-A IoU rises while 2026 IoU falls monotonically.

    Since per-epoch by-year metrics are expensive to compute, we use val_iou (all val)
    as a proxy. If total val_iou degrades while the model optimises further, flag it.

    Returns a string description of the finding.
    """
    if len(diag_rows) < 10:
        return "insufficient_epochs_for_check"

    # Check whether val_iou trends downward in later epochs after initial peak
    val_ious = [r["val_iou"] for r in diag_rows]
    peak_ep  = int(np.argmax(val_ious))
    if peak_ep < len(val_ious) - 5:
        tail_ious = val_ious[peak_ep:]
        # Check if tail is monotonically decreasing (with tolerance)
        is_mono_decr = all(tail_ious[i] >= tail_ious[i+1] - 0.005
                           for i in range(len(tail_ious) - 1))
        if is_mono_decr and len(tail_ious) >= 5:
            return (f"OVERFITTING_SIGNATURE_DETECTED: val_iou peaked at epoch {peak_ep+1} "
                    f"({val_ious[peak_ep]:.4f}) then monotonically decreased over "
                    f"{len(tail_ious)-1} epochs. This may indicate the model is "
                    f"persistence-copying even harder than the polar model. "
                    f"Check Cat-A vs Cat-B (2026) IoU split.")
    return "no_clear_overfitting_signature"


# ── Save artefacts ────────────────────────────────────────────────────────────
def save_unet_artefacts(seed, model, per_year, agg, predictions,
                         train_losses, val_losses, val_ious_ep, diag_rows,
                         early_stop_ep, best_val_iou, wall_start, wall_end,
                         det_mode, det_fallback, input_hashes, masked_cols,
                         runs_dir, total_params):
    seed_dir = os.path.join(runs_dir, "seeds", str(seed))
    os.makedirs(seed_dir, exist_ok=True)

    overfit_check = check_overfitting_signature(diag_rows)

    rc = {
        "seed": seed,
        "phase": "2.5",
        "task": "014-unet-film-conditioning",
        "architecture": "unet",
        "unet_channels": UNET_CHANNELS,
        "film_conditioning": True,
        "ctx_dim": CTX_DIM,
        "spatial_in_ch": SPATIAL_IN_CH,
        "weight_decay": WEIGHT_DECAY,
        "dropout": DROPOUT,
        "train_years": [ALL_YEARS[i] for i in TRAIN_IDX],
        "val_years": VAL_YEARS,
        "train_idx": TRAIN_IDX,
        "val_idx": VAL_IDX,
        "window": WINDOW,
        "val_inference_temporal_boundary": (
            "autoregressive: features[start:t] (excludes features[t]); "
            "max_input_year < prediction_year for all val samples. "
            "Lag masks also use actual ground-truth masks (teacher forcing); "
            "lag years are strictly before prediction year for all val samples."
        ),
        "home_sales_masking": (
            "Option B — feature masking; forward-filled entries replaced with "
            "pre-2007 column mean at feature-load time."
        ),
        "device": str(DEVICE),
        "determinism_mode": det_mode,
        "determinism_fallback_op": det_fallback,
        "lag_of_mask": {
            "n_lag_channels": N_LAG,
            "lags": [1, 2, 3],
            "protocol": "teacher-forcing (actual masks at val time)",
        },
        "hyperparameters": {
            "lr": LR,
            "patience": PATIENCE,
            "epochs_max": N_EPOCHS,
            "epochs_run": early_stop_ep,
            "focal_alpha": FOCAL_ALPHA,
            "focal_gamma": FOCAL_GAMMA,
            "boundary_weight": BOUNDARY_WEIGHT,
            "boundary_width": BOUNDARY_WIDTH,
            "smooth_sigma": SMOOTH_SIGMA,
            "label_epsilon": LABEL_EPSILON,
            "mono_weight": MONO_WEIGHT,
            "area_weight": AREA_WEIGHT,
            "n_lag_channels": N_LAG,
            "augmentations": "identity_only",
            "checkpoint_by": "val_iou",
        },
        "model_summary": {
            "total_params": total_params,
            "unet_channels": UNET_CHANNELS,
            "spatial_in_ch": SPATIAL_IN_CH,
            "lstm_hidden": 128,
            "lstm_bidirectional": False,
        },
        "best_val_iou": best_val_iou,
        "overfitting_check": overfit_check,
        "library_versions": {
            "torch": torch.__version__,
            "numpy": np.__version__,
            "python": sys.version
        },
        "git_sha": get_git_sha(),
        "wall_start": wall_start,
        "wall_end": wall_end,
        "wall_seconds": wall_end - wall_start,
        "input_hashes": input_hashes,
        "masked_cols_count": len(masked_cols),
    }
    with open(os.path.join(seed_dir, "run_config.json"), "w") as f:
        json.dump(rc, f, indent=2)

    with open(os.path.join(seed_dir, "metrics.json"), "w") as f:
        json.dump({"per_year": per_year, "aggregate": agg}, f, indent=2)

    # Per-val-year diagnostics JSON (Task 014 requirement)
    val_year_diag = {
        str(year): {
            "iou": per_year[year]["iou"],
            "recall": per_year[year]["recall"],
            "precision": per_year[year]["precision"],
            "f1": per_year[year]["f1"],
            "category": per_year[year]["category"],
        }
        for year in per_year
    }
    with open(os.path.join(seed_dir, "val_year_diagnostics.json"), "w") as f:
        json.dump(val_year_diag, f, indent=2)

    np.save(os.path.join(seed_dir, "predictions.npy"), predictions)
    torch.save(model.state_dict(), os.path.join(seed_dir, "best_model.pt"))

    # Per-epoch diagnostics CSV (Task 014 requirement)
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
    if "OVERFITTING" in overfit_check:
        print(f"  [seed={seed}] *** {overfit_check} ***")


# ── Aggregation ───────────────────────────────────────────────────────────────
def aggregate_results(runs_dir, n_seeds):
    """Load per-seed artefacts and compute multi-seed aggregates."""
    ious_A, ious_B, ious_C, f1s_A = [], [], [], []
    recalls_all = []
    per_year_all = {y: [] for y in VAL_YEARS}
    overfit_flags = []

    for s in range(n_seeds):
        p = os.path.join(runs_dir, "seeds", str(s), "metrics.json")
        rc_p = os.path.join(runs_dir, "seeds", str(s), "run_config.json")
        if not os.path.exists(p):
            continue
        m  = json.load(open(p))
        rc = json.load(open(rc_p)) if os.path.exists(rc_p) else {}
        agg = m["aggregate"]
        if agg["cat_A"]:
            ious_A.append(agg["cat_A"]["iou_mean"])
            f1s_A.append(agg["cat_A"]["f1_mean"])
        if agg["cat_B"]:
            ious_B.append(agg["cat_B"]["iou_mean"])
        if agg["cat_C"]:
            ious_C.append(agg["cat_C"]["iou_mean"])
        if "val_all_mean_recall" in agg:
            recalls_all.append(agg["val_all_mean_recall"])
        for y in VAL_YEARS:
            if str(y) in m["per_year"]:
                per_year_all[y].append(m["per_year"][str(y)]["iou"])
        overfit_check = rc.get("overfitting_check", "")
        if overfit_check and "OVERFITTING" in overfit_check:
            overfit_flags.append(f"seed={s}: {overfit_check}")

    def stats(lst):
        if not lst: return None, None
        return float(np.mean(lst)), float(np.std(lst))

    cat_a_iou_mean, cat_a_iou_std = stats(ious_A)
    cat_b_iou_mean, cat_b_iou_std = stats(ious_B)
    recall_mean, recall_std       = stats(recalls_all)

    summary = {
        "task": "014-unet-film-conditioning",
        "architecture": "unet",
        "film_conditioning": True,
        "n_seeds": len(ious_A),
        "seeds": list(range(n_seeds)),
        # Primary metric is 2026 IoU (cat_B)
        "cat_B_iou": {
            "mean": cat_b_iou_mean,
            "std": cat_b_iou_std,
            "note": "2026 SAR-canonical — PRIMARY METRIC"
        },
        # Secondary
        "cat_A_iou": {
            "mean": cat_a_iou_mean,
            "std": cat_a_iou_std,
            "note": "GHSL val epochs (2015, 2020, 2025) — secondary context"
        },
        "cat_C_iou": stats(ious_C),
        "recall_all_mean": {
            "mean": recall_mean,
            "std": recall_std,
        },
        "per_year_iou_mean": {y: float(np.mean(v)) if v else None for y, v in per_year_all.items()},
        "per_year_iou_std":  {y: float(np.std(v))  if v else None for y, v in per_year_all.items()},
        "overfitting_flags": overfit_flags if overfit_flags else [],
        "task011_polar_reference": {
            "cat_A_iou": 1.000,
            "cat_B_iou_2026": 0.316,
            "note": "Task 011 (polar+LSTM) reference values for comparison"
        },
    }

    with open(os.path.join(runs_dir, "aggregate_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    return summary


def make_plots(summary, runs_dir):
    plots_dir = os.path.join(runs_dir, "plots")
    os.makedirs(plots_dir, exist_ok=True)

    py_mean = summary["per_year_iou_mean"]
    py_std  = summary["per_year_iou_std"]

    years_sorted = sorted([y for y in VAL_YEARS if py_mean.get(y) is not None])
    x = np.arange(len(years_sorted))

    label_cats = {y: ("A" if y in CAT_A_YEARS else ("B" if y in CAT_B_YEARS else "C"))
                  for y in VAL_YEARS}

    fig, ax = plt.subplots(figsize=(14, 5))
    vals = [py_mean.get(y, 0) for y in years_sorted]
    stds = [py_std.get(y, 0) or 0 for y in years_sorted]
    ax.bar(x, vals, 0.6, label="UNet+FiLM (Task 014)", alpha=0.8,
           color="mediumseagreen", yerr=stds, capsize=3)
    ax.axhline(0.316, color="steelblue", linestyle="--", alpha=0.8,
               label="Task 011 polar Cat-B (2026) IoU = 0.316")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{y}\n[{label_cats[y]}]" for y in years_sorted], fontsize=8)
    ax.set_ylabel("Val IoU")
    ax.set_title("Task 014: per-year val IoU (UNet+FiLM, A=GHSL, B=SAR, C=interp)")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    ax.set_ylim(0, 1)
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, "per_year_iou.png"), dpi=150)
    plt.close()

    # Across-seed pixel std heatmap
    seed_preds = []
    for s in range(10):
        p = os.path.join(runs_dir, "seeds", str(s), "predictions.npy")
        if os.path.exists(p):
            seed_preds.append(np.load(p))
    if len(seed_preds) >= 2:
        stacked = np.stack(seed_preds, axis=0)
        across_std = stacked.std(axis=0).mean(axis=0)
        fig, ax = plt.subplots(figsize=(6, 6))
        im = ax.imshow(across_std, cmap="hot", vmin=0, vmax=0.1)
        plt.colorbar(im, ax=ax, label="Across-seed std")
        ax.set_title(f"Task 014 UNet: across-seed pixel std (mean={across_std.mean():.4f})")
        plt.tight_layout()
        plt.savefig(os.path.join(plots_dir, "across_seed_std.png"), dpi=150)
        plt.close()
        print(f"  Across-seed pixel std: {float(across_std.mean()):.4f}")


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    global MINI_BATCH_SIZE
    parser = argparse.ArgumentParser(description="Task 014: U-Net + FiLM conditioning")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2],
                        help="Seeds to run (default: 0 1 2)")
    parser.add_argument("--out-dir", type=str, default="runs/phase-2-fixes/unet",
                        help="Output directory (relative to project root or absolute)")
    parser.add_argument("--batch-size", type=int, default=MINI_BATCH_SIZE,
                        help=f"Mini-batch size for gradient accumulation (default: {MINI_BATCH_SIZE}). "
                             "Reduce to 4 or 2 if RAM is insufficient.")
    args = parser.parse_args()
    MINI_BATCH_SIZE = args.batch_size

    if os.path.isabs(args.out_dir):
        runs_dir = args.out_dir
    else:
        runs_dir = os.path.join(ROOT, args.out_dir)
    os.makedirs(runs_dir, exist_ok=True)

    print(f"\n{'='*60}")
    print("  Task 014 - U-Net + Temporal FiLM Conditioning (Phase 2.5)")
    print(f"  Output: {runs_dir}")
    print(f"  Seeds: {args.seeds}")
    print(f"  Architecture: U-Net {UNET_CHANNELS} + FiLM (ctx_dim={CTX_DIM})")
    print(f"  Task 012 fixes: aug=identity, sigma={SMOOTH_SIGMA}, "
          f"ckpt=val_iou, mono_w={MONO_WEIGHT}, area_w={AREA_WEIGHT}, "
          f"wd={WEIGHT_DECAY}, dropout={DROPOUT}")
    print(f"  Mini-batch size: {MINI_BATCH_SIZE} (grad accumulation)")
    print(f"{'='*60}\n")

    urban_stack, priors_np, fm_filled, meta, masked_cols = load_data()
    input_hashes = get_input_hashes()

    urban_stack_t = torch.tensor(urban_stack).to(DEVICE)
    priors_t      = torch.tensor(priors_np).to(DEVICE)
    features_t    = torch.tensor(fm_filled).to(DEVICE)
    smooth        = smooth_labels(urban_stack)
    labels_t      = torch.tensor(smooth).to(DEVICE)
    labels_hard_t = torch.tensor(urban_stack).to(DEVICE)
    bweights_np   = make_boundary_weights(urban_stack)
    bweights_t    = torch.tensor(bweights_np).to(DEVICE)

    assert urban_stack.min() >= 0.0 and urban_stack.max() <= 1.0, \
        f"urban_stack out of [0,1]: min={urban_stack.min()}, max={urban_stack.max()}"
    assert not np.isnan(urban_stack).any(), "NaN in urban_stack"

    for seed in args.seeds:
        print(f"\n--- UNet seed={seed} ---")
        sd = os.path.join(runs_dir, "seeds", str(seed), "metrics.json")
        if os.path.exists(sd):
            print(f"  seed={seed} already done, skipping.")
            continue

        (model, tl, vl, vi, diag_rows, es, best_iou,
         ws, we, det, det_fb) = train_unet(
            features_t, labels_t, labels_hard_t, bweights_t, priors_t,
            urban_stack_t, seed, runs_dir)

        total_params = sum(p.numel() for p in model.parameters())
        aug_rng = np.random.default_rng(seed)
        per_year, agg = evaluate_unet(model, features_t, labels_hard_t,
                                       priors_t, bweights_t, urban_stack_t, aug_rng)
        preds = get_unet_predictions(model, features_t, labels_hard_t,
                                      priors_t, bweights_t, urban_stack_t, aug_rng)
        save_unet_artefacts(seed, model, per_year, agg, preds,
                             tl, vl, vi, diag_rows, es, best_iou, ws, we,
                             det, det_fb, input_hashes, masked_cols, runs_dir,
                             total_params)

        a = agg["cat_A"]
        b = agg["cat_B"]
        b_iou_str = f"{b['iou_mean']:.4f}" if b else "N/A"
        print(f"  seed={seed} Cat-A IoU={a['iou_mean']:.4f} "
              f"Cat-B(2026) IoU={b_iou_str} "
              f"recall={agg['val_all_mean_recall']:.4f}")

    print("\n[Aggregating results]")
    n_seeds = max(args.seeds) + 1
    summary = aggregate_results(runs_dir, n_seeds)
    make_plots(summary, runs_dir)

    # Print summary
    cat_a = summary["cat_A_iou"]
    cat_b = summary["cat_B_iou"]
    recall = summary["recall_all_mean"]
    print(f"\n{'='*60}")
    print(f"  Task 014 Summary ({summary['n_seeds']} seeds)")
    print(f"  PRIMARY: Cat-B (2026) IoU: "
          f"{cat_b['mean']:.4f} ± {(cat_b['std'] or 0):.4f}" if cat_b["mean"] else
          f"  PRIMARY: Cat-B (2026) IoU: N/A")
    print(f"  Secondary: Cat-A IoU: "
          f"{cat_a['mean']:.4f} ± {(cat_a['std'] or 0):.4f}" if cat_a["mean"] else
          f"  Secondary: Cat-A IoU: N/A")
    print(f"  Task 011 polar reference: Cat-B=0.316, Cat-A=1.000")
    if recall["mean"] is not None:
        print(f"  Mean recall: {recall['mean']:.4f} "
              f"({'OK' if recall['mean'] < 0.990 else 'WARNING: trivial basin may persist'})")
    if summary.get("overfitting_flags"):
        print(f"\n  *** OVERFITTING WARNINGS ***")
        for flag in summary["overfitting_flags"]:
            print(f"  {flag}")
    print(f"{'='*60}")

    print("\n=== Task 014 complete ===")


if __name__ == "__main__":
    main()
