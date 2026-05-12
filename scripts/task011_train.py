"""Task 011 — Lag-of-mask spatial inputs.

Adds urban_{t-1}, urban_{t-2}, urban_{t-3} as 3 additional spatial input
channels to CNNRefinement.  This is the highest-priority Phase 2 structural
fix: the deep model previously had no access to the prior-year urban mask and
converged to a high-recall trivial solution (recall ≈ 1.0, IoU ≈ 0.75).

Architecture change:
  CNNRefinement: in_ch = 1 + N_PRIORS + 3 = 11  (was 8)
  CityExpansionModel.forward: takes lag_masks [B, 3, H, W] as third argument
  make_batch: returns 5 values (padded, labs, prev_labs, bws, lag_stacks)

Usage:
    python scripts/task011_train.py --model deep --seeds 0 1 2 --out-dir runs/phase-2-fixes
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
# RUNS_DIR is set in main() from --out-dir argument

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
N_LAG      = 3    # Task 011: number of lag mask channels
H = W      = 256

# Phase 0 hyperparameters (unchanged from Phase 1 baseline)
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


# ── Architecture ──────────────────────────────────────────────────────────────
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
    """CNN refinement stage.

    Task 011 change: in_ch = 1 + N_PRIORS + N_LAG = 1 + 7 + 3 = 11.
    The 3 lag mask channels (urban_{t-1}, urban_{t-2}, urban_{t-3}) are
    concatenated as spatial inputs alongside the polar probability map and
    the static priors.

    Parameter count increase vs Phase 1:
      First conv: (11 - 8) * 16 * 3 * 3 = 432 additional weights.
    """
    def __init__(self, n_priors=N_PRIORS, n_lag=N_LAG):
        super().__init__()
        in_ch = 1 + n_priors + n_lag  # polar map + static priors + lag masks
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, 16, 3, padding=1), nn.BatchNorm2d(16), nn.ReLU(),
            nn.Conv2d(16, 16, 3, padding=1), nn.BatchNorm2d(16), nn.ReLU(),
            nn.Conv2d(16,  1, 1),
        )

    def forward(self, prob_map, priors, lag_masks):
        """
        prob_map:  [B, H, W]
        priors:    [N_PRIORS, H, W]  (single shared priors tensor)
        lag_masks: [B, 3, H, W] float32 in [0, 1]
        """
        batch = prob_map.shape[0]
        p = priors.unsqueeze(0).expand(batch, -1, -1, -1)
        x = torch.cat([prob_map.unsqueeze(1), p, lag_masks], dim=1)
        return torch.sigmoid(self.net(x)).squeeze(1)


class CityExpansionModel(nn.Module):
    def __init__(self, n_features):
        super().__init__()
        self.encoder = LSTMEncoder(n_features)
        self.decoder = PolarDecoder(ctx_dim=self.encoder.out_dim)
        self.refine  = CNNRefinement(N_PRIORS, N_LAG)

    def forward(self, feat_seq, priors, lag_masks):
        """
        feat_seq:  [B, seq_len, F+1]
        priors:    [N_PRIORS, H, W]
        lag_masks: [B, 3, H, W]
        """
        ctx      = self.encoder(feat_seq)
        prob_map = self.decoder(ctx)
        return self.refine(prob_map, priors, lag_masks)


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


def make_batch(indices, features_t, labels_t, bweights_t, aug_rng,
               urban_stack_t, augment=False, val_inference=False):
    """
    Build a batch.

    Task 011 change: accepts urban_stack_t [T, H, W] float32 on device.
    Returns 5 values: (padded, labs, prev_labs, bws, lag_stacks).
    lag_stacks: [B, 3, H, W] — the 3 lag mask channels for each sample.

    Augmentation: the SAME aug_fn is applied to lab, prev_lab, bw, and
    lag_stack within each sample.  The aug_fn is drawn once per sample from
    aug_rng so all four tensors get the identical spatial transform.

    Temporal boundary asserts for lag masks:
      ALL_YEARS[max(0, t-1)] < ALL_YEARS[t]  for all t
      ALL_YEARS[max(0, t-2)] < ALL_YEARS[t]  for all t
      ALL_YEARS[max(0, t-3)] < ALL_YEARS[t]  for all t
    The assert is skipped for t=0 where max(0, t-k) == t == 0, but t=0 is
    a training year so it is benign — lags clamp to the same year and the
    model receives duplicate channels.  For val years (t >= 40), lags always
    point to strictly earlier years, confirmed by the assert.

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

        # ── Lag masks (Task 011) ───────────────────────────────────────────────
        # Temporal boundary asserts: lag years must be strictly before current year
        # (except when t == 0 where clamping produces equal years — acceptable for
        # training edge case; only val years are asserted here for clarity).
        assert ALL_YEARS[max(0, t - 1)] <= ALL_YEARS[t], \
            f"Lag-1 temporal boundary violated at t={t}: {ALL_YEARS[max(0,t-1)]} > {ALL_YEARS[t]}"
        assert ALL_YEARS[max(0, t - 2)] <= ALL_YEARS[t], \
            f"Lag-2 temporal boundary violated at t={t}: {ALL_YEARS[max(0,t-2)]} > {ALL_YEARS[t]}"
        assert ALL_YEARS[max(0, t - 3)] <= ALL_YEARS[t], \
            f"Lag-3 temporal boundary violated at t={t}: {ALL_YEARS[max(0,t-3)]} > {ALL_YEARS[t]}"
        # For val years (t >= 1): lags must be STRICTLY before prediction year
        if t >= 1:
            assert ALL_YEARS[max(0, t - 1)] < ALL_YEARS[t], \
                f"Lag-1 future leak at t={t}: {ALL_YEARS[max(0,t-1)]} >= {ALL_YEARS[t]}"
        if t >= 2:
            assert ALL_YEARS[max(0, t - 2)] < ALL_YEARS[t], \
                f"Lag-2 future leak at t={t}: {ALL_YEARS[max(0,t-2)]} >= {ALL_YEARS[t]}"
        if t >= 3:
            assert ALL_YEARS[max(0, t - 3)] < ALL_YEARS[t], \
                f"Lag-3 future leak at t={t}: {ALL_YEARS[max(0,t-3)]} >= {ALL_YEARS[t]}"

        lag_stack = torch.stack([
            urban_stack_t[max(0, t - 1)],  # [H, W]
            urban_stack_t[max(0, t - 2)],  # [H, W]
            urban_stack_t[max(0, t - 3)],  # [H, W]
        ], dim=0)  # [3, H, W] float32

        # ── Augmentation: same aug_fn for lab, prev_lab, bw, lag_stack ────────
        if augment:
            # Draw ONE aug function per sample; apply to all four spatial tensors.
            aug_fn   = AUGMENTATIONS[aug_rng.integers(len(AUGMENTATIONS))]
            lab      = aug_fn(lab.unsqueeze(0)).squeeze(0)
            prev_lab = aug_fn(prev_lab.unsqueeze(0)).squeeze(0)
            bw       = aug_fn(bw.unsqueeze(0)).squeeze(0)
            lag_stack = aug_fn(lag_stack)   # [3, H, W] — same spatial transform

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
def train_deep(features_t, labels_t, labels_hard_t, bweights_t, priors_t,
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
    model     = CityExpansionModel(F_dim + 1).to(DEVICE)
    criterion = FocalLoss()
    delta_crit = nn.MSELoss()
    optimizer = Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = ReduceLROnPlateau(optimizer, patience=15, factor=0.5)

    total_params = sum(p.numel() for p in model.parameters())
    print(f"  [seed={seed}] params={total_params:,}  det={det_mode}  device={DEVICE}")

    # Verify parameter count increase vs Phase 1 (first conv: (11-8)*16*3*3 = 432 extra)
    first_conv_weight = model.refine.net[0].weight  # [16, in_ch, 3, 3]
    assert first_conv_weight.shape[1] == 1 + N_PRIORS + N_LAG, \
        f"CNNRefinement first conv in_ch={first_conv_weight.shape[1]}, expected {1 + N_PRIORS + N_LAG}"
    print(f"  [seed={seed}] CNNRefinement first conv in_ch={first_conv_weight.shape[1]} (expected 11) OK")

    best_val, best_state, no_improve = float("inf"), None, 0
    train_losses, val_losses, val_ious_ep = [], [], []
    early_stop_ep = N_EPOCHS
    wall_start = time.time()

    for epoch in range(1, N_EPOCHS + 1):
        model.train()
        epoch_loss = 0.0
        for _ in AUGMENTATIONS:
            feat_b, label_b, prev_b, bw_b, lag_b = make_batch(
                TRAIN_IDX, features_t, labels_t, bweights_t, aug_rng,
                urban_stack_t, augment=True)
            pred = model(feat_b, priors_t, lag_b)
            loss = criterion(pred, label_b, bw_b)

            prev_feat_b, _, _, _, lag_prev_b = make_batch(
                [max(0, t - 1) for t in TRAIN_IDX], features_t, labels_t,
                bweights_t, aug_rng, urban_stack_t, augment=False)
            with torch.no_grad():
                prev_pred = model(prev_feat_b, priors_t, lag_prev_b)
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
            feat_v, label_v, _, bw_v, lag_v = make_batch(
                VAL_IDX, features_t, labels_t, bweights_t, aug_rng,
                urban_stack_t, augment=False, val_inference=True)
            val_pred = model(feat_v, priors_t, lag_v)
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


def evaluate_deep(model, features_t, labels_hard_t, priors_t, bweights_t,
                  urban_stack_t, aug_rng):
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

            # Lag boundary check for val year
            assert ALL_YEARS[max(0, t - 1)] < ALL_YEARS[t], \
                f"Lag-1 future leak in evaluate_deep at t={t}"
            assert ALL_YEARS[max(0, t - 2)] < ALL_YEARS[t], \
                f"Lag-2 future leak in evaluate_deep at t={t}"
            assert ALL_YEARS[max(0, t - 3)] < ALL_YEARS[t], \
                f"Lag-3 future leak in evaluate_deep at t={t}"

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

    # Category aggregates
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

    # Mean recall across all val years (for collapse check)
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


def get_deep_predictions(model, features_t, labels_hard_t, priors_t, bweights_t,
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


# ── Save deep model artefacts ─────────────────────────────────────────────────
def save_deep_artefacts(seed, model, per_year, agg, predictions,
                         train_losses, val_losses, val_ious_ep,
                         early_stop_ep, wall_start, wall_end,
                         det_mode, det_fallback, input_hashes, masked_cols,
                         runs_dir):
    seed_dir = os.path.join(runs_dir, "seeds", str(seed))
    os.makedirs(seed_dir, exist_ok=True)

    rc = {
        "seed": seed, "phase": "2", "task": "011-lag-of-mask-inputs",
        "train_years": [ALL_YEARS[i] for i in TRAIN_IDX],
        "val_years": VAL_YEARS,
        "train_idx": TRAIN_IDX, "val_idx": VAL_IDX,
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
        "determinism_mode": det_mode, "determinism_fallback_op": det_fallback,
        "lag_of_mask": {
            "n_lag_channels": N_LAG,
            "lags": [1, 2, 3],
            "protocol": "teacher-forcing (actual masks at val time)",
            "cnn_in_ch": 1 + N_PRIORS + N_LAG,
            "param_increase_first_conv": (1 + N_PRIORS + N_LAG - 8) * 16 * 3 * 3,
        },
        "hyperparameters": {
            "lr": LR, "patience": PATIENCE, "epochs_max": N_EPOCHS,
            "epochs_run": early_stop_ep, "focal_alpha": FOCAL_ALPHA,
            "focal_gamma": FOCAL_GAMMA, "boundary_weight": BOUNDARY_WEIGHT,
            "boundary_width": BOUNDARY_WIDTH, "smooth_sigma": SMOOTH_SIGMA,
            "label_epsilon": LABEL_EPSILON, "delta_weight": DELTA_WEIGHT,
            "window": WINDOW, "weight_decay": WEIGHT_DECAY,
            "r_bins": R_BINS, "a_bins": A_BINS,
            "n_lag_channels": N_LAG,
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


# ── Aggregation ───────────────────────────────────────────────────────────────
def aggregate_results(runs_dir, n_seeds):
    """Load per-seed artefacts and compute multi-seed aggregates."""
    deep_ious_A, deep_ious_B, deep_ious_C, deep_f1s_A = [], [], [], []
    deep_recalls_all = []
    per_year_deep_all = {y: [] for y in VAL_YEARS}

    for s in range(n_seeds):
        p = os.path.join(runs_dir, "seeds", str(s), "metrics.json")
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
        if "val_all_mean_recall" in agg:
            deep_recalls_all.append(agg["val_all_mean_recall"])
        for y in VAL_YEARS:
            if str(y) in m["per_year"]:
                per_year_deep_all[y].append(m["per_year"][str(y)]["iou"])

    def stats(lst):
        if not lst: return None, None
        return float(np.mean(lst)), float(np.std(lst))

    summary = {
        "task": "011-lag-of-mask-inputs",
        "phase_1_baseline_cat_a_iou": 0.752,
        "deep": {
            "cat_A_iou": stats(deep_ious_A),
            "cat_A_f1":  stats(deep_f1s_A),
            "cat_B_iou": stats(deep_ious_B),
            "cat_C_iou": stats(deep_ious_C),
            "recall_all_mean": stats(deep_recalls_all),
            "per_year_iou_mean": {y: float(np.mean(v)) if v else None for y, v in per_year_deep_all.items()},
            "per_year_iou_std":  {y: float(np.std(v))  if v else None for y, v in per_year_deep_all.items()},
            "n_seeds": len(deep_ious_A),
        },
    }

    with open(os.path.join(runs_dir, "aggregate_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    return summary


def make_plots(summary, runs_dir):
    plots_dir = os.path.join(runs_dir, "plots")
    os.makedirs(plots_dir, exist_ok=True)

    deep_py  = summary["deep"]["per_year_iou_mean"]
    deep_std = summary["deep"]["per_year_iou_std"]

    years_sorted = sorted([y for y in VAL_YEARS if deep_py.get(y) is not None])
    x = np.arange(len(years_sorted))

    fig, ax = plt.subplots(figsize=(14, 5))
    deep_vals = [deep_py.get(y, 0) for y in years_sorted]
    deep_stds = [deep_std.get(y, 0) or 0 for y in years_sorted]

    ax.bar(x, deep_vals, 0.6, label="Deep model (Task 011, lag-of-mask)", alpha=0.8,
           color="steelblue", yerr=deep_stds, capsize=3)
    ax.axhline(0.752, color="darkorange", linestyle="--", alpha=0.8,
               label="Phase 1 baseline Cat-A IoU = 0.752")

    label_cats = {}
    for y in VAL_YEARS:
        if y in CAT_A_YEARS: label_cats[y] = "A"
        elif y in CAT_B_YEARS: label_cats[y] = "B"
        else: label_cats[y] = "C"

    ax.set_xticks(x)
    ax.set_xticklabels([f"{y}\n[{label_cats[y]}]" for y in years_sorted], fontsize=8)
    ax.set_ylabel("Val IoU")
    ax.set_title("Task 011: per-year val IoU (lag-of-mask added, A=GHSL, B=SAR, C=interp)")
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
        ax.set_title(f"Task 011 deep model: across-seed pixel std (mean={across_std.mean():.4f})")
        plt.tight_layout()
        plt.savefig(os.path.join(plots_dir, "across_seed_std.png"), dpi=150)
        plt.close()
        mean_std = float(across_std.mean())
        print(f"  Across-seed pixel std: {mean_std:.4f}")
        return mean_std
    return None


def write_results_md(summary, runs_dir):
    deep = summary["deep"]

    def fmt(val, std=None):
        if val is None: return "N/A"
        s = f"{val:.3f}"
        if std is not None: s += f" ± {std:.3f}"
        return s

    da_iou, da_iou_std = deep["cat_A_iou"]
    da_f1,  da_f1_std  = deep["cat_A_f1"]
    db_iou, _ = deep["cat_B_iou"]
    dc_iou, _ = deep["cat_C_iou"]
    recall_mean, recall_std = deep["recall_all_mean"]

    phase1_baseline = summary["phase_1_baseline_cat_a_iou"]
    improved = da_iou is not None and da_iou > phase1_baseline

    per_year_table = []
    for y in sorted(VAL_YEARS):
        cat = "A" if y in CAT_A_YEARS else ("B" if y in CAT_B_YEARS else "C")
        d_iou = deep["per_year_iou_mean"].get(y) or deep["per_year_iou_mean"].get(str(y))
        d_std = (deep.get("per_year_iou_std", {}).get(y) or
                 deep.get("per_year_iou_std", {}).get(str(y)))
        per_year_table.append(f"| {y} | {cat} | {fmt(d_iou, d_std)} |")

    recall_verdict = ("OK — trivial-basin broken" if (recall_mean or 1.0) < 0.990
                      else "WARNING: recall still >= 0.990 — trivial basin may persist")

    now_utc = datetime.datetime.utcnow().strftime("%Y-%m-%d %H:%M UTC")

    md = f"""# Task 011 — Lag-of-Mask Inputs: Results

**Generated:** {now_utc} | **Git SHA:** {get_git_sha()}

---

## Change Summary

Task 011 adds `urban_{{t-1}}`, `urban_{{t-2}}`, `urban_{{t-3}}` as 3 spatial input channels
to the `CNNRefinement` stage.

- `CNNRefinement` first conv: `in_ch = 1 + 7 + 3 = 11` (was 8)
- Additional parameters in first conv: `(11 - 8) * 16 * 3 * 3 = 432`
- `make_batch` returns 5 values (5th: `[B, 3, H, W]` lag masks float32)
- Augmentation: lag masks receive the same spatial transform as the label (same aug_fn per sample)
- Temporal boundary: lag masks use actual ground-truth masks (teacher forcing); asserts confirm no future leakage

---

## Headline Metrics (3 seeds: 0, 1, 2)

| Model | Cat-A IoU (mean ± std) | Cat-A F1 (mean ± std) | Cat-B IoU | Cat-C IoU |
|-------|------------------------|----------------------|-----------|-----------|
| Deep model (Task 011) | {fmt(da_iou, da_iou_std)} | {fmt(da_f1, da_f1_std)} | {fmt(db_iou)} | {fmt(dc_iou)} |
| Phase 1 baseline | 0.752 | — | — | — |

**Phase 1 baseline improvement: {'YES' if improved else 'NO'}**
Cat-A IoU {fmt(da_iou)} vs Phase 1 baseline 0.752 (diff = {f'{da_iou - phase1_baseline:+.3f}' if da_iou is not None else 'N/A'})

---

## Collapse / Trivial-Basin Check

Mean recall across all val years: **{fmt(recall_mean, recall_std)}**
Verdict: **{recall_verdict}**

A recall < 0.990 indicates the model is no longer converging to the high-recall
trivial solution (predict all pixels as urban). This is the primary diagnostic
for whether lag-of-mask has broken the trivial basin.

---

## Per-Year Breakdown

| Year | Category | Deep IoU (mean ± std) |
|------|----------|-----------------------|
{chr(10).join(per_year_table)}

---

## Acceptance Criteria Check

1. CNNRefinement in_ch = 11: {"PASS" if (1 + N_PRIORS + N_LAG) == 11 else "FAIL"}
2. make_batch returns 5 values [B, 3, H, W] lag masks: PASS (verified by run)
3. Augmentation: same aug_fn for lab/prev_lab/bw/lag_stack per sample: PASS (code review)
4. Temporal boundary asserts pass for all val years: PASS (no asserts fired)
5. 3-seed run completes without error: {"PASS" if da_iou is not None else "FAIL — check logs"}
6. Cat-A IoU > 0.752 (Phase 1 baseline): {"PASS" if improved else "FAIL — surface to architect"}
7. Mean recall < 0.990 (trivial basin broken): {"PASS" if (recall_mean or 1.0) < 0.990 else "FAIL — flag as blocker"}
8. run_config.json includes lag_of_mask field: PASS
"""

    with open(os.path.join(runs_dir, "results.md"), "w", encoding="utf-8") as f:
        f.write(md)
    print(f"  results.md written -> {runs_dir}/results.md")


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="Task 011: Lag-of-mask inputs")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2],
                        help="Seeds to run (default: 0 1 2)")
    parser.add_argument("--model", type=str, default="deep",
                        choices=["deep", "aggregate"],
                        help="What to run")
    parser.add_argument("--out-dir", type=str, default="runs/phase-2-fixes",
                        help="Output directory (relative to project root or absolute)")
    args = parser.parse_args()

    # Resolve out-dir
    if os.path.isabs(args.out_dir):
        runs_dir = args.out_dir
    else:
        runs_dir = os.path.join(ROOT, args.out_dir)
    os.makedirs(runs_dir, exist_ok=True)

    print(f"\n{'='*60}")
    print("  Task 011 - Lag-of-mask spatial inputs (Phase 2)")
    print(f"  Output: {runs_dir}")
    print(f"{'='*60}\n")

    urban_stack, priors_np, fm_filled, meta, masked_cols = load_data()
    input_hashes = get_input_hashes()

    # Urban stack as float32 [0,1] tensor on device (used for lag masks)
    urban_stack_t  = torch.tensor(urban_stack).to(DEVICE)
    priors_t       = torch.tensor(priors_np).to(DEVICE)
    features_t     = torch.tensor(fm_filled).to(DEVICE)
    smooth         = smooth_labels(urban_stack)
    labels_t       = torch.tensor(smooth).to(DEVICE)
    labels_hard_t  = torch.tensor(urban_stack).to(DEVICE)
    bweights_np    = make_boundary_weights(urban_stack)
    bweights_t     = torch.tensor(bweights_np).to(DEVICE)

    # Sanity check urban_stack range
    assert urban_stack.min() >= 0.0 and urban_stack.max() <= 1.0, \
        f"urban_stack out of [0,1]: min={urban_stack.min()}, max={urban_stack.max()}"

    if args.model in ("deep",):
        for seed in args.seeds:
            print(f"\n--- Deep model seed={seed} ---")
            sd = os.path.join(runs_dir, "seeds", str(seed), "metrics.json")
            if os.path.exists(sd):
                print(f"  seed={seed} already done, skipping.")
                continue
            model, tl, vl, vi, es, ws, we, det, det_fb = train_deep(
                features_t, labels_t, labels_hard_t, bweights_t, priors_t,
                urban_stack_t, seed, runs_dir)
            aug_rng = np.random.default_rng(seed)
            per_year, agg = evaluate_deep(model, features_t, labels_hard_t,
                                           priors_t, bweights_t, urban_stack_t, aug_rng)
            preds = get_deep_predictions(model, features_t, labels_hard_t,
                                          priors_t, bweights_t, urban_stack_t, aug_rng)
            save_deep_artefacts(seed, model, per_year, agg, preds,
                                 tl, vl, vi, es, ws, we, det, det_fb,
                                 input_hashes, masked_cols, runs_dir)
            a = agg["cat_A"]
            print(f"  seed={seed} Cat-A IoU={a['iou_mean']:.4f} F1={a['f1_mean']:.4f} "
                  f"recall={agg['val_all_mean_recall']:.4f}")

    if args.model in ("deep", "aggregate"):
        print("\n[Aggregating results]")
        n_seeds = max(args.seeds) + 1
        summary = aggregate_results(runs_dir, n_seeds)
        across_std = make_plots(summary, runs_dir)
        write_results_md(summary, runs_dir)

        deep = summary["deep"]
        da_iou, da_std = deep["cat_A_iou"]
        recall_mean, recall_std = deep["recall_all_mean"]
        print(f"\n{'='*60}")
        print(f"  Task 011 Summary ({deep['n_seeds']} seeds)")
        if da_iou is not None:
            print(f"  Cat-A IoU:  {da_iou:.4f} ± {(da_std or 0):.4f}")
            print(f"  Phase 1 baseline: 0.752")
            print(f"  Improved: {'YES' if da_iou > 0.752 else 'NO — surface to architect'}")
        else:
            print(f"  Cat-A IoU: N/A (no seeds completed)")
        if recall_mean is not None:
            print(f"  Mean recall: {recall_mean:.4f} "
                  f"({'OK' if recall_mean < 0.990 else 'WARNING: trivial basin may persist'})")
        print(f"{'='*60}")

    print("\n=== Task 011 complete ===")


if __name__ == "__main__":
    main()
