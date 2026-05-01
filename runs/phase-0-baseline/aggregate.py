"""
aggregate.py — Phase 0 aggregation and plot generation.

Reads all artifacts from runs/phase-0-baseline/seeds/*/  and
runs/phase-0-baseline/logreg/ and writes:
  - plots/bar_iou_per_seed.png      (per-seed val IoU bar chart + mean line)
  - plots/std_map_2014.png          (across-seed pixel std for val year 2014)
  - plots/reliability_diagram.png   (reliability diagram averaged across seeds)

Run from the project root or from this file's directory — it uses absolute-
relative paths anchored to the location of this script.
"""

import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ── paths ──────────────────────────────────────────────────────────────────
HERE = os.path.dirname(os.path.abspath(__file__))
SEEDS_DIR = os.path.join(HERE, "seeds")
LOGREG_DIR = os.path.join(HERE, "logreg")
PLOTS_DIR = os.path.join(HERE, "plots")
os.makedirs(PLOTS_DIR, exist_ok=True)

SEEDS = [0, 1, 2, 3, 4]
VAL_YEARS = [2014, 2015, 2016, 2017, 2018, 2019, 2020, 2021, 2022]

# ── load seed metrics ───────────────────────────────────────────────────────
seed_iou = {}
seed_f1  = {}
all_preds = []   # shape (5, 9, 128, 128)

for s in SEEDS:
    with open(os.path.join(SEEDS_DIR, str(s), "metrics.json")) as f:
        m = json.load(f)
    seed_iou[s] = m["aggregate"]["val_mean_iou"]
    seed_f1[s]  = m["aggregate"]["val_mean_f1"]
    preds = np.load(os.path.join(SEEDS_DIR, str(s), "predictions.npy"))  # (9,128,128)
    all_preds.append(preds)

all_preds = np.stack(all_preds, axis=0)   # (5, 9, 128, 128)
mean_iou  = np.mean(list(seed_iou.values()))
# ddof=0 (population std) — matches the values recorded in meta.json and results.md section 2/3.
std_iou   = np.std(list(seed_iou.values()), ddof=0)

# ── plot 1: per-seed val IoU bar chart ─────────────────────────────────────
fig, ax = plt.subplots(figsize=(7, 4))
bar_colors = ["#4C72B0"] * 5
bars = ax.bar(
    [f"Seed {s}" for s in SEEDS],
    [seed_iou[s] for s in SEEDS],
    color=bar_colors,
    width=0.55,
    zorder=3,
)
ax.axhline(mean_iou, color="#DD4444", linestyle="--", linewidth=1.5,
           label=f"Mean = {mean_iou:.4f}")
# annotate each bar
for bar, s in zip(bars, SEEDS):
    ax.text(bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.003,
            f"{seed_iou[s]:.4f}",
            ha="center", va="bottom", fontsize=8)
ax.set_ylim(0.40, 0.55)
ax.set_ylabel("Val IoU")
ax.set_title("Deep model — val IoU per seed (Phase 0, synthetic labels)")
ax.legend(fontsize=9)
ax.grid(axis="y", alpha=0.4, zorder=0)
fig.tight_layout()
bar_path = os.path.join(PLOTS_DIR, "bar_iou_per_seed.png")
fig.savefig(bar_path, dpi=150)
plt.close(fig)
print(f"Saved: {bar_path}")

# ── plot 2: across-seed pixel std map for 2014 (val year index 0) ──────────
# all_preds shape: (5, 9, 128, 128); year index 0 = 2014
year_idx = 0   # 2014
std_map   = np.std(all_preds[:, year_idx, :, :], axis=0, ddof=1)  # (128,128)

fig, ax = plt.subplots(figsize=(5, 5))
im = ax.imshow(std_map, cmap="viridis", vmin=0.0, vmax=std_map.max())
plt.colorbar(im, ax=ax, label="Pixel std across seeds")
ax.set_title(f"Across-seed pixel std — val year {VAL_YEARS[year_idx]}\n"
             f"(mean std={std_map.mean():.4f}, "
             f"frac < 0.01 = {(std_map < 0.01).mean():.4f})")
ax.axis("off")
fig.tight_layout()
std_path = os.path.join(PLOTS_DIR, "std_map_2014.png")
fig.savefig(std_path, dpi=150)
plt.close(fig)
print(f"Saved: {std_path}")

# ── plot 3: reliability diagram (averaged across seeds) ─────────────────────
# Build reliability diagram from continuous predictions vs binary labels.
# Labels come from paris_urban_stack.npy (val slice).
stack_path = os.path.normpath(
    os.path.join(HERE, "..", "..", "notebooks", "data", "paris_urban_stack.npy")
)

# val indices 44..52 → years 2014-2022
VAL_IDX = list(range(44, 53))

if os.path.exists(stack_path):
    urban_stack = np.load(stack_path)        # (T, 128, 128)
    labels_val  = urban_stack[VAL_IDX]       # (9, 128, 128)

    n_bins = 10
    bin_edges  = np.linspace(0, 1, n_bins + 1)
    bin_centers= 0.5 * (bin_edges[:-1] + bin_edges[1:])

    # average predictions across seeds for reliability diagram
    mean_preds = all_preds.mean(axis=0)   # (9, 128, 128)
    preds_flat  = mean_preds.ravel()
    labels_flat = labels_val.ravel().astype(float)

    bin_acc   = np.full(n_bins, np.nan)
    bin_conf  = np.full(n_bins, np.nan)
    bin_count = np.zeros(n_bins, dtype=int)

    for i in range(n_bins):
        mask = (preds_flat >= bin_edges[i]) & (preds_flat < bin_edges[i + 1])
        if mask.sum() > 0:
            bin_acc[i]   = labels_flat[mask].mean()
            bin_conf[i]  = preds_flat[mask].mean()
            bin_count[i] = mask.sum()

    valid = ~np.isnan(bin_acc)

    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot([0, 1], [0, 1], "k--", linewidth=1, label="Perfect calibration")
    ax.bar(bin_centers[valid], bin_acc[valid],
           width=0.1, alpha=0.6, color="#4C72B0", align="center",
           label="Fraction positive")
    ax.plot(bin_conf[valid], bin_acc[valid],
            "o-", color="#DD4444", markersize=5, label="Mean predicted conf.")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Fraction of positives")
    ax.set_title("Reliability diagram — deep model\n(mean predictions across 5 seeds, val 2014–2022)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.4)
    fig.tight_layout()
    rel_path = os.path.join(PLOTS_DIR, "reliability_diagram.png")
    fig.savefig(rel_path, dpi=150)
    plt.close(fig)
    print(f"Saved: {rel_path}")

    # Brier score and ECE
    brier = np.mean((preds_flat - labels_flat) ** 2)
    ece   = np.nansum(
        bin_count[valid] / len(preds_flat) * np.abs(bin_acc[valid] - bin_conf[valid])
    )
    print(f"Deep model (mean-seed predictions) — Brier={brier:.4f}, ECE={ece:.4f}")
else:
    print(f"WARNING: paris_urban_stack.npy not found at {stack_path}. "
          f"Reliability diagram skipped. Brier/ECE not computable.")

print("Done.")
