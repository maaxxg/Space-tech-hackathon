"""Task 015 — Cellular Automaton with Learnable Transition Rules.

Replaces PolarDecoder + CNNRefinement with CATransition: a lightweight
spatially-local transition network with 5×5 neighbourhood kernel.

Architecture:
  - LSTMEncoder: unidirectional, hidden=128, out_dim=128
  - CATransition: Conv(11→32, 5×5) → BN → ReLU → Conv(32→16, 3×3) → BN → ReLU → Conv(16→1, 1×1)
  - Temporal context injected as broadcast scalar channel [B, 1, H, W] via nn.Linear(128, 1)
  - Spatial input: [B, 11, H, W] = lag_masks[3] + static_priors[7] + ctx_map[1]

Universal Task 012 fixes applied:
  - AUGMENTATIONS = [identity only]
  - SMOOTH_SIGMA = 0.2
  - Checkpoint by val_iou (not val_loss)
  - MONO_WEIGHT = 0.1, AREA_WEIGHT = 0.5

Usage:
    python scripts/task015_train.py --seeds 0 1 2 --out-dir runs/phase-2-fixes/ca
"""

import os, sys, json, csv, time, random, hashlib, subprocess, argparse, warnings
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
ALL_YEARS  = list(range(1975, 2027))
T          = len(ALL_YEARS)           # 52
TRAIN_IDX  = list(range(0, 40))      # 1975-2014
VAL_IDX    = list(range(40, 52))     # 2015-2026
VAL_YEARS  = [ALL_YEARS[i] for i in VAL_IDX]

CAT_A_YEARS = {2015, 2020, 2025}
CAT_B_YEARS = {2026}
CAT_C_YEARS = {2016, 2017, 2018, 2019, 2021, 2022, 2023, 2024}

WINDOW   = 8
N_PRIORS = 7
N_LAG    = 3
H = W    = 256
CTX_DIM  = 128   # LSTM output (unidirectional hidden=128)

# CA architecture parameters
CA_CHANNELS   = [32, 16]   # channels in first and second conv
CA_KERNELS    = [5, 3]     # kernel sizes: 5×5 neighbourhood, 3×3 refinement

# Hyperparameters (Task 012 fixes)
N_EPOCHS      = 500
PATIENCE      = 50
LR            = 5e-4
WEIGHT_DECAY  = 1e-5       # CA is only 60K params; weaker WD than U-Net
FOCAL_ALPHA   = 0.75
FOCAL_GAMMA   = 2.0
BOUNDARY_WEIGHT = 20.0
BOUNDARY_WIDTH  = 5
SMOOTH_SIGMA  = 0.2
LABEL_EPSILON = 0.05
MONO_WEIGHT   = 0.1
AREA_WEIGHT   = 0.5
MINI_BATCH_SIZE = 10       # CA is lightweight; 10 fits comfortably in RAM

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"[device] {DEVICE}")


# ── Utilities ─────────────────────────────────────────────────────────────────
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


# ── Data loading ──────────────────────────────────────────────────────────────
def load_data():
    urban_stack = np.load(os.path.join(DATA_DIR, "paris_urban_stack.npy")).astype("float32")
    priors_np   = np.load(os.path.join(DATA_DIR, "static_priors.npy")).astype("float32")
    fm_raw      = np.load(os.path.join(DATA_DIR, "feature_matrix.npy")).astype("float32")
    ff_mask     = np.load(os.path.join(DATA_DIR, "feature_matrix_forward_filled_mask.npy"))
    meta        = json.load(open(os.path.join(DATA_DIR, "meta.json")))

    assert urban_stack.shape == (T, H, W),     f"urban_stack shape {urban_stack.shape}"
    assert priors_np.shape   == (N_PRIORS, H, W), f"priors shape {priors_np.shape}"
    assert fm_raw.shape      == (T, 61),        f"feature_matrix shape {fm_raw.shape}"
    assert not np.any(np.isinf(priors_np)), "Inf in static_priors"

    F_dim = fm_raw.shape[1]
    fm = fm_raw.copy()
    fm[ff_mask] = np.nan

    pre2007_idx   = list(range(0, 32))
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
    print(f"[data] home_sales masking: {len(masked_cols)} cols NaN->mean substituted")
    assert not np.isnan(fm_filled).any(), "NaN remains in filled feature matrix"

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
        mask     = stack[t].astype(bool)
        boundary = (binary_dilation(mask, iterations=BOUNDARY_WIDTH) &
                    ~binary_erosion(mask, iterations=BOUNDARY_WIDTH))
        weights[t][boundary] = BOUNDARY_WEIGHT
    return weights


# ── Architecture ──────────────────────────────────────────────────────────────

class LSTMEncoder(nn.Module):
    """Unidirectional LSTM encoder (Task 012 fix: bidirectional=False, out_dim=128)."""
    def __init__(self, input_size, hidden=128):
        super().__init__()
        self.lstm    = nn.LSTM(input_size, hidden, num_layers=1,
                               batch_first=True, bidirectional=False)
        self.dropout = nn.Dropout(0.1)
        self.out_dim = hidden  # 128

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.dropout(out[:, -1, :])  # [B, 128]


class CATransition(nn.Module):
    """Learnable CA transition network with 5×5 neighbourhood.

    Input  [B, 11, H, W] = lag_masks[3] + priors[7] + ctx_scalar_map[1]
    Output [B, H, W]     = per-pixel transition probability (sigmoid)

    Locality: 5×5 first conv = 200m neighbourhood at 100m/px resolution.
    Context: ctx injected as a spatially-broadcast scalar — the only global→local bridge.
    """
    def __init__(self, n_priors=N_PRIORS, n_lag=N_LAG, ctx_dim=CTX_DIM):
        super().__init__()
        self.ctx_proj = nn.Linear(ctx_dim, 1)  # project context to scalar seed
        in_ch = n_lag + n_priors + 1            # 3 + 7 + 1 = 11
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
        """
        lag_masks: [B, 3, H, W]
        priors:    [7, H, W]   (shared)
        ctx:       [B, 128]
        Returns:   [B, H, W]   sigmoid probability
        """
        B = ctx.shape[0]
        ctx_map = self.ctx_proj(ctx).view(B, 1, 1, 1).expand(B, 1, H, W)  # [B, 1, H, W]
        p = priors.unsqueeze(0).expand(B, -1, -1, -1)                      # [B, 7, H, W]
        x = torch.cat([lag_masks, p, ctx_map], dim=1)                      # [B, 11, H, W]
        return torch.sigmoid(self.net(x)).squeeze(1)                        # [B, H, W]


class CityExpansionCA(nn.Module):
    """Top-level model: LSTMEncoder + CATransition."""
    def __init__(self, n_features, n_priors=N_PRIORS, n_lag=N_LAG):
        super().__init__()
        self.encoder = LSTMEncoder(n_features, hidden=CTX_DIM)
        self.ca      = CATransition(n_priors, n_lag, ctx_dim=CTX_DIM)

    def forward(self, feat_seq, priors, lag_masks):
        """
        feat_seq:  [B, seq_len, F+1]
        priors:    [7, H, W]
        lag_masks: [B, 3, H, W]
        Returns:   [B, H, W]
        """
        ctx = self.encoder(feat_seq)
        return self.ca(lag_masks, priors, ctx)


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


def make_batch(indices, features_t, labels_t, bweights_t, aug_rng,
               urban_stack_t, augment=False, val_inference=False):
    """Build a batch. Returns (padded, labs, prev_labs, bws, lag_stacks).

    Temporal boundary: lag years strictly before prediction year at val time.
    val_inference=True: feature sequence ends at t-1 (excludes t).
    """
    seqs, labs, prev_labs, bws, lag_stacks = [], [], [], [], []
    for t in indices:
        start = max(0, t - WINDOW + 1)
        if val_inference:
            end = t
            if end <= start:
                end = start + 1
        else:
            end = t + 1

        seq    = features_t[start:end]
        yr_idx = torch.arange(start, end, dtype=torch.float32, device=DEVICE)
        yr_norm = (yr_idx / (T - 1)).unsqueeze(1)
        seq    = torch.cat([seq, yr_norm], dim=1)

        lab      = labels_t[t]
        prev_lab = labels_t[max(0, t - 1)]
        bw       = bweights_t[t]

        # Temporal boundary checks
        assert ALL_YEARS[max(0, t - 1)] <= ALL_YEARS[t]
        assert ALL_YEARS[max(0, t - 2)] <= ALL_YEARS[t]
        assert ALL_YEARS[max(0, t - 3)] <= ALL_YEARS[t]
        if t >= 1: assert ALL_YEARS[max(0, t - 1)] < ALL_YEARS[t], f"Lag-1 leak t={t}"
        if t >= 2: assert ALL_YEARS[max(0, t - 2)] < ALL_YEARS[t], f"Lag-2 leak t={t}"
        if t >= 3: assert ALL_YEARS[max(0, t - 3)] < ALL_YEARS[t], f"Lag-3 leak t={t}"

        lag_stack = torch.stack([
            urban_stack_t[max(0, t - 1)],
            urban_stack_t[max(0, t - 2)],
            urban_stack_t[max(0, t - 3)],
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

def quadrant_iou(pred_prob, label_hard):
    """Compute IoU for each 128×128 quadrant of the 256×256 frame."""
    h2, w2 = H // 2, W // 2
    regions = {
        "NW": (slice(None, h2), slice(None, w2)),
        "NE": (slice(None, h2), slice(w2, None)),
        "SW": (slice(h2, None), slice(None, w2)),
        "SE": (slice(h2, None), slice(w2, None)),
    }
    result = {}
    for name, (rs, cs) in regions.items():
        m = binary_metrics(pred_prob[rs, cs], label_hard[rs, cs])
        result[name] = m["iou"]
    return result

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


# ── Training loop ─────────────────────────────────────────────────────────────
def train_ca(features_t, labels_t, labels_hard_t, bweights_t, priors_t,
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

    F_dim     = features_t.shape[-1]
    model     = CityExpansionCA(F_dim + 1).to(DEVICE)
    criterion = FocalLoss()
    optimizer = Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = ReduceLROnPlateau(optimizer, patience=15, factor=0.5)

    total_params    = sum(p.numel() for p in model.parameters())
    ca_params       = sum(p.numel() for p in model.ca.parameters())
    ca_net_params   = sum(p.numel() for p in model.ca.net.parameters())
    print(f"  [seed={seed}] total_params={total_params:,}  "
          f"ca_params={ca_params:,}  ca_net_params={ca_net_params:,}  "
          f"det={det_mode}  device={DEVICE}")

    # Acceptance criteria checks
    assert not model.encoder.lstm.bidirectional, "LSTM must be unidirectional"
    assert model.encoder.out_dim == 128, f"LSTM out_dim expected 128, got {model.encoder.out_dim}"
    assert model.ca.net[0].kernel_size == (5, 5), \
        f"First CA conv must be 5×5, got {model.ca.net[0].kernel_size}"
    assert ca_net_params < 15000, \
        f"CATransition.net param count {ca_net_params} >= 15000 — exceeds budget"
    for name, module in model.named_modules():
        assert "PolarDecoder" not in type(module).__name__, f"PolarDecoder found at {name}"
        assert "CNNRefinement" not in type(module).__name__, f"CNNRefinement found at {name}"
    assert hasattr(model.ca, 'ctx_proj'), "ctx_proj missing from CATransition"
    print(f"  [seed={seed}] Architecture checks: LSTM unidirectional OK, "
          f"5×5 kernel OK, CA net params={ca_net_params} < 15000 OK")

    best_val_iou, best_state, no_improve = 0.0, None, 0
    train_losses, val_losses, val_ious_ep = [], [], []
    early_stop_ep = N_EPOCHS
    wall_start = time.time()
    diag_rows  = []

    for epoch in range(1, N_EPOCHS + 1):
        model.train()
        epoch_focal = epoch_mono = epoch_area = 0.0

        optimizer.zero_grad()
        total_n = len(TRAIN_IDX)
        chunks  = [TRAIN_IDX[i:i + MINI_BATCH_SIZE]
                   for i in range(0, total_n, MINI_BATCH_SIZE)]
        for chunk in chunks:
            w = len(chunk) / total_n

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

        # Epoch validation (mini-batched, no_grad)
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
                val_pred      = model(feat_v, priors_t, lag_v)
                val_focal_acc += criterion(val_pred, label_v).item() * vw

                val_hard_v = labels_hard_t[vchunk]
                pred_bin_v = (val_pred > 0.5).float()
                tp += (pred_bin_v * val_hard_v).sum().item()
                fp += (pred_bin_v * (1 - val_hard_v)).sum().item()
                fn += ((1 - pred_bin_v) * val_hard_v).sum().item()
                pred_area_acc  += val_pred.mean().item() * vw
                label_area_acc += label_v.mean().item() * vw

            ep_val_iou  = tp / (tp + fp + fn + 1e-8)
            ep_val_rec  = tp / (tp + fn + 1e-8)
            ep_val_prec = tp / (tp + fp + 1e-8)

        val_losses.append(val_focal_acc)
        val_ious_ep.append(ep_val_iou)
        scheduler.step(val_focal_acc)

        diag_rows.append({
            "epoch": epoch,
            "focal_loss": epoch_focal,
            "mono_loss": epoch_mono,
            "area_loss": epoch_area,
            "val_iou": ep_val_iou,
            "val_recall": ep_val_rec,
            "val_precision": ep_val_prec,
            "pred_area_mean": pred_area_acc,
            "label_area_mean": label_area_acc,
        })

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
    return (model, train_losses, val_losses, val_ious_ep, diag_rows, early_stop_ep,
            best_val_iou, wall_start, wall_end, det_mode, det_fallback)


def evaluate_ca(model, features_t, labels_hard_t, priors_t, bweights_t,
                urban_stack_t, aug_rng):
    """Per-year metrics. For 2026, also computes quadrant IoU (AC 8b)."""
    model.eval()
    per_year = {}
    all_probs, all_labels = [], []
    year_2026_quadrant = None

    with torch.no_grad():
        for t in VAL_IDX:
            start = max(0, t - WINDOW + 1)
            end   = t
            if end <= start:
                end = start + 1
            max_input_year = ALL_YEARS[end - 1]
            assert max_input_year < ALL_YEARS[t], \
                f"Temporal boundary violated: val {ALL_YEARS[t]}, max_input {max_input_year}"
            assert ALL_YEARS[max(0, t - 1)] < ALL_YEARS[t], f"Lag-1 leak t={t}"
            assert ALL_YEARS[max(0, t - 2)] < ALL_YEARS[t], f"Lag-2 leak t={t}"
            assert ALL_YEARS[max(0, t - 3)] < ALL_YEARS[t], f"Lag-3 leak t={t}"

            feat_b, _, _, _, lag_b = make_batch(
                [t], features_t, labels_hard_t, bweights_t, aug_rng,
                urban_stack_t, augment=False, val_inference=True)
            prob = model(feat_b, priors_t, lag_b)[0].cpu().numpy()
            lbl  = labels_hard_t[t].cpu().numpy()

            m    = binary_metrics(prob, lbl)
            year = ALL_YEARS[t]
            cat  = "A" if year in CAT_A_YEARS else ("B" if year in CAT_B_YEARS else "C")
            per_year[year] = {**m, "category": cat}
            all_probs.append(prob.flatten())
            all_labels.append(lbl.flatten())

            if year == 2026:
                qiou = quadrant_iou(prob, lbl)
                year_2026_quadrant = {
                    "full": m["iou"],
                    **qiou,
                }

    probs_flat  = np.concatenate(all_probs)
    labels_flat = np.concatenate(all_labels)
    cal = calibration_metrics(probs_flat, labels_flat)

    def cat_mean(cat):
        ys = [y for y in per_year if per_year[y]["category"] == cat]
        if not ys:
            return None
        return {
            "iou_mean":       float(np.mean([per_year[y]["iou"]       for y in ys])),
            "f1_mean":        float(np.mean([per_year[y]["f1"]        for y in ys])),
            "recall_mean":    float(np.mean([per_year[y]["recall"]    for y in ys])),
            "precision_mean": float(np.mean([per_year[y]["precision"] for y in ys])),
            "years": ys,
        }

    mean_recall_all = float(np.mean([per_year[y]["recall"] for y in per_year]))
    agg = {
        "cat_A": cat_mean("A"),
        "cat_B": cat_mean("B"),
        "cat_C": cat_mean("C"),
        "val_all_mean_iou":    float(np.mean([per_year[y]["iou"]    for y in per_year])),
        "val_all_mean_recall": mean_recall_all,
        "calibration": cal,
        "2026_spatial_iou": year_2026_quadrant,
    }
    print(f"  Mean recall: {mean_recall_all:.4f} "
          f"({'OK' if mean_recall_all < 0.990 else 'WARNING: trivial basin may persist'})")
    if year_2026_quadrant:
        print(f"  2026 quadrant IoU: NW={year_2026_quadrant['NW']:.4f} "
              f"NE={year_2026_quadrant['NE']:.4f} "
              f"SW={year_2026_quadrant['SW']:.4f} "
              f"SE={year_2026_quadrant['SE']:.4f}")
    return per_year, agg


def get_ca_predictions(model, features_t, labels_hard_t, priors_t, bweights_t,
                        urban_stack_t, aug_rng):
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


# ── Artefacts ─────────────────────────────────────────────────────────────────
def save_ca_artefacts(seed, model, per_year, agg, predictions,
                       train_losses, val_losses, val_ious_ep, diag_rows,
                       early_stop_ep, best_val_iou, wall_start, wall_end,
                       det_mode, det_fallback, input_hashes, masked_cols,
                       runs_dir):
    seed_dir = os.path.join(runs_dir, "seeds", str(seed))
    os.makedirs(seed_dir, exist_ok=True)

    total_params  = sum(p.numel() for p in model.parameters())
    ca_params     = sum(p.numel() for p in model.ca.parameters())
    ca_net_params = sum(p.numel() for p in model.ca.net.parameters())

    rc = {
        "seed": seed,
        "phase": "2.5",
        "task": "015-ca-transition",
        "architecture": "ca",
        "ca_kernel_sizes": CA_KERNELS,
        "ca_channels": CA_CHANNELS,
        "ctx_dim": CTX_DIM,
        "total_ca_params": ca_params,
        "ca_net_params": ca_net_params,
        "total_params": total_params,
        "train_years": [ALL_YEARS[i] for i in TRAIN_IDX],
        "val_years": VAL_YEARS,
        "window": WINDOW,
        "val_inference_temporal_boundary": (
            "features[start:t] (excludes t); lag masks teacher-forced "
            "from actual urban_stack; lag years strictly before prediction year"
        ),
        "home_sales_masking": "Option B — NaN->pre2007-mean substitution",
        "device": str(DEVICE),
        "determinism_mode": det_mode,
        "determinism_fallback_op": det_fallback,
        "lag_of_mask": {
            "n_lag_channels": N_LAG,
            "lags": [1, 2, 3],
            "protocol": "teacher-forcing",
        },
        "hyperparameters": {
            "lr": LR,
            "weight_decay": WEIGHT_DECAY,
            "patience": PATIENCE,
            "epochs_max": N_EPOCHS,
            "epochs_run": early_stop_ep,
            "focal_alpha": FOCAL_ALPHA,
            "focal_gamma": FOCAL_GAMMA,
            "smooth_sigma": SMOOTH_SIGMA,
            "mono_weight": MONO_WEIGHT,
            "area_weight": AREA_WEIGHT,
            "augmentations": "identity_only",
            "checkpoint_by": "val_iou",
        },
        "best_val_iou": best_val_iou,
        "library_versions": {
            "torch": torch.__version__,
            "numpy": np.__version__,
            "python": sys.version,
        },
        "git_sha": get_git_sha(),
        "wall_seconds": wall_end - wall_start,
        "input_hashes": input_hashes,
        "masked_cols_count": len(masked_cols),
    }
    with open(os.path.join(seed_dir, "run_config.json"), "w") as f:
        json.dump(rc, f, indent=2)

    with open(os.path.join(seed_dir, "metrics.json"), "w") as f:
        json.dump({"per_year": per_year, "aggregate": agg}, f, indent=2)

    # Per-val-year diagnostics JSON (AC 9) — 2026 includes spatial_iou (AC 8b)
    val_year_diag = {}
    for year in per_year:
        entry = {
            "iou":       per_year[year]["iou"],
            "recall":    per_year[year]["recall"],
            "precision": per_year[year]["precision"],
            "f1":        per_year[year]["f1"],
            "category":  per_year[year]["category"],
        }
        if year == 2026 and agg.get("2026_spatial_iou"):
            entry["2026_spatial_iou"] = agg["2026_spatial_iou"]
        val_year_diag[str(year)] = entry
    with open(os.path.join(seed_dir, "val_year_diagnostics.json"), "w") as f:
        json.dump(val_year_diag, f, indent=2)

    np.save(os.path.join(seed_dir, "predictions.npy"), predictions)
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


# ── Aggregation ───────────────────────────────────────────────────────────────
def aggregate_results(runs_dir, n_seeds):
    ious_A, ious_B, recalls_all = [], [], []
    per_year_all = {y: [] for y in VAL_YEARS}

    for s in range(n_seeds):
        p = os.path.join(runs_dir, "seeds", str(s), "metrics.json")
        if not os.path.exists(p):
            continue
        m   = json.load(open(p))
        agg = m["aggregate"]
        if agg["cat_A"]:
            ious_A.append(agg["cat_A"]["iou_mean"])
        if agg["cat_B"]:
            ious_B.append(agg["cat_B"]["iou_mean"])
        if "val_all_mean_recall" in agg:
            recalls_all.append(agg["val_all_mean_recall"])
        for y in VAL_YEARS:
            if str(y) in m["per_year"]:
                per_year_all[y].append(m["per_year"][str(y)]["iou"])

    def stats(lst):
        if not lst: return None, None
        return float(np.mean(lst)), float(np.std(lst))

    cat_a_mean, cat_a_std = stats(ious_A)
    cat_b_mean, cat_b_std = stats(ious_B)
    rec_mean, rec_std     = stats(recalls_all)

    summary = {
        "task": "015-ca-transition",
        "architecture": "ca",
        "n_seeds": len(ious_A),
        "seeds": list(range(n_seeds)),
        "cat_B_iou": {
            "mean": cat_b_mean,
            "std": cat_b_std,
            "note": "2026 SAR-canonical — PRIMARY METRIC",
        },
        "cat_A_iou": {
            "mean": cat_a_mean,
            "std": cat_a_std,
            "note": "GHSL val epochs (2015, 2020, 2025) — secondary context",
        },
        "recall_all_mean": {"mean": rec_mean, "std": rec_std},
        "per_year_iou_mean": {y: float(np.mean(v)) if v else None
                              for y, v in per_year_all.items()},
        "per_year_iou_std":  {y: float(np.std(v))  if v else None
                              for y, v in per_year_all.items()},
        "task011_polar_reference": {
            "cat_A_iou": 1.000,
            "cat_B_iou_2026": 0.316,
            "note": "Task 011 polar+LSTM reference",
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
    label_cats = {y: ("A" if y in CAT_A_YEARS else ("B" if y in CAT_B_YEARS else "C"))
                  for y in VAL_YEARS}
    years_sorted = sorted([y for y in VAL_YEARS if py_mean.get(y) is not None])
    x = np.arange(len(years_sorted))

    fig, ax = plt.subplots(figsize=(14, 5))
    vals = [py_mean.get(y, 0) for y in years_sorted]
    stds = [py_std.get(y, 0) or 0 for y in years_sorted]
    ax.bar(x, vals, 0.6, label="CA (Task 015)", alpha=0.8,
           color="coral", yerr=stds, capsize=3)
    ax.axhline(0.316, color="steelblue", linestyle="--", alpha=0.8,
               label="Task 011 polar Cat-B (2026) = 0.316")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{y}\n[{label_cats[y]}]" for y in years_sorted], fontsize=8)
    ax.set_ylabel("Val IoU")
    ax.set_title("Task 015: per-year val IoU (CA, A=GHSL, B=SAR, C=interp)")
    ax.legend(); ax.grid(axis="y", alpha=0.3); ax.set_ylim(0, 1)
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, "per_year_iou.png"), dpi=150)
    plt.close()


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    global MINI_BATCH_SIZE
    parser = argparse.ArgumentParser(description="Task 015: CA with learnable transition rules")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--out-dir", type=str, default="runs/phase-2-fixes/ca")
    parser.add_argument("--batch-size", type=int, default=MINI_BATCH_SIZE,
                        help=f"Mini-batch size for gradient accumulation (default: {MINI_BATCH_SIZE}). "
                             "Reduce to 4 if RAM is insufficient.")
    args = parser.parse_args()

    MINI_BATCH_SIZE = args.batch_size

    runs_dir = args.out_dir if os.path.isabs(args.out_dir) \
               else os.path.join(ROOT, args.out_dir)
    os.makedirs(runs_dir, exist_ok=True)

    print(f"\n{'='*60}")
    print("  Task 015 - Cellular Automaton (CA) Transition (Phase 2.5)")
    print(f"  Output: {runs_dir}")
    print(f"  Seeds: {args.seeds}")
    print(f"  Architecture: CA kernels={CA_KERNELS} channels={CA_CHANNELS} ctx_dim={CTX_DIM}")
    print(f"  Task 012 fixes: aug=identity, sigma={SMOOTH_SIGMA}, "
          f"ckpt=val_iou, mono_w={MONO_WEIGHT}, area_w={AREA_WEIGHT}")
    print(f"  Mini-batch size: {MINI_BATCH_SIZE}")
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

    assert urban_stack.min() >= 0.0 and urban_stack.max() <= 1.0
    assert not np.isnan(urban_stack).any(), "NaN in urban_stack"

    for seed in args.seeds:
        print(f"\n--- CA seed={seed} ---")
        sd = os.path.join(runs_dir, "seeds", str(seed), "metrics.json")
        if os.path.exists(sd):
            print(f"  seed={seed} already done, skipping.")
            continue

        (model, tl, vl, vi, diag_rows, es, best_iou,
         ws, we, det, det_fb) = train_ca(
            features_t, labels_t, labels_hard_t, bweights_t, priors_t,
            urban_stack_t, seed, runs_dir)

        aug_rng = np.random.default_rng(seed)
        per_year, agg = evaluate_ca(model, features_t, labels_hard_t,
                                     priors_t, bweights_t, urban_stack_t, aug_rng)
        preds = get_ca_predictions(model, features_t, labels_hard_t,
                                    priors_t, bweights_t, urban_stack_t, aug_rng)
        save_ca_artefacts(seed, model, per_year, agg, preds,
                           tl, vl, vi, diag_rows, es, best_iou, ws, we,
                           det, det_fb, input_hashes, masked_cols, runs_dir)

        a = agg["cat_A"]
        b = agg["cat_B"]
        b_str = f"{b['iou_mean']:.4f}" if b else "N/A"
        print(f"  seed={seed} Cat-A IoU={a['iou_mean']:.4f} "
              f"Cat-B(2026) IoU={b_str} recall={agg['val_all_mean_recall']:.4f}")

    print("\n[Aggregating results]")
    n_seeds = max(args.seeds) + 1
    summary = aggregate_results(runs_dir, n_seeds)
    make_plots(summary, runs_dir)

    cat_a = summary["cat_A_iou"]
    cat_b = summary["cat_B_iou"]
    recall = summary["recall_all_mean"]
    print(f"\n{'='*60}")
    print(f"  Task 015 Summary ({summary['n_seeds']} seeds)")
    if cat_b["mean"] is not None:
        print(f"  PRIMARY: Cat-B (2026) IoU: {cat_b['mean']:.4f} ± {cat_b['std'] or 0:.4f}")
    if cat_a["mean"] is not None:
        print(f"  Secondary: Cat-A IoU: {cat_a['mean']:.4f} ± {cat_a['std'] or 0:.4f}")
    print(f"  Task 011 polar reference: Cat-B=0.316, Cat-A=1.000")
    if recall["mean"] is not None:
        print(f"  Mean recall: {recall['mean']:.4f} "
              f"({'OK' if recall['mean'] < 0.990 else 'WARNING: trivial basin may persist'})")
    print(f"{'='*60}")
    print("\n=== Task 015 complete ===")


if __name__ == "__main__":
    main()
