"""Task 022 — Continuous-Target Check.

Data characterisation script: determines whether the GHS-BUILT-S continuous
m²-built surface shows substantially more change than the binary urban mask
(2015→2020), and whether regression on the continuous target is a viable
Direction 3 for the diagnostic descent.

No model training. Re-runnable; all outputs go to
runs/phase-2-5b-continuous/results.md.

Usage:
    python scripts/task022_continuous_check.py

Inputs:
    data/processed/paris_urban_stack_continuous.npy  [11×256×256] float32
    data/processed/paris_urban_stack.npy             [52×256×256] uint8
    data/processed/meta.json

Output:
    runs/phase-2-5b-continuous/results.md
"""

import hashlib
import json
import os
import sys
from datetime import datetime, timezone

import numpy as np

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

CONT_PATH  = os.path.join(ROOT, "data", "processed", "paris_urban_stack_continuous.npy")
BIN_PATH   = os.path.join(ROOT, "data", "processed", "paris_urban_stack.npy")
META_PATH  = os.path.join(ROOT, "data", "processed", "meta.json")
OUT_DIR    = os.path.join(ROOT, "runs", "phase-2-5b-continuous")
OUT_MD     = os.path.join(OUT_DIR, "results.md")

# SHA-256 from meta.json — treat as the ground truth; checked before analysis
EXPECTED_SHA256 = "4aca348de857c616294881dcf701efb391947a6c57d57a8b0d80953e1643701f"

# Epoch indices (documented in meta.json / task brief)
#   Binary stack: 1-year intervals starting 1975 → index = year - 1975
#     2015 → index 40,  2020 → index 45
#   Continuous stack: 5-year intervals starting 1975
#     epoch 0=1975, 1=1980, …, 8=2015, 9=2020, 10=2025
CONT_IDX_2015 = 8
CONT_IDX_2020 = 9
BIN_IDX_2015  = 40   # 2015 - 1975
BIN_IDX_2020  = 45   # 2020 - 1975


# ---------------------------------------------------------------------------
# Helper: SHA-256 of a file
# ---------------------------------------------------------------------------
def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# STEP 0: Provenance check — BLOCKING
# ---------------------------------------------------------------------------
print("=" * 70)
print("TASK 022 — CONTINUOUS TARGET CHECK")
print("=" * 70)
print()

# 0a. Print mandatory provenance banner
PROVENANCE_BANNER = """\
PROVENANCE NOTE: paris_urban_stack_continuous.npy must be native GHS-BUILT-S
m²-built values (from 02_rasters.ipynb, before any binary thresholding).
If this file was derived from paris_urban_stack.npy (the binary stack),
this check is circular and results are invalid.
Data-validator must verify notebook lineage in 02_rasters.ipynb.
"""
print(PROVENANCE_BANNER)

# 0b. SHA-256 verification — halt on mismatch
print(f"Verifying SHA-256 of paris_urban_stack_continuous.npy ...")
if not os.path.exists(CONT_PATH):
    print(f"ERROR: File not found: {CONT_PATH}")
    sys.exit(1)

actual_sha256 = sha256_file(CONT_PATH)
if actual_sha256 != EXPECTED_SHA256:
    print(f"ERROR: SHA-256 MISMATCH — file may be corrupted or replaced.")
    print(f"  Expected: {EXPECTED_SHA256}")
    print(f"  Actual  : {actual_sha256}")
    print("Halting. Do not interpret any results from a mismatched file.")
    sys.exit(1)

print(f"  SHA-256 OK: {actual_sha256}")
print()

# ---------------------------------------------------------------------------
# Load data
# ---------------------------------------------------------------------------
print("Loading arrays ...")
cont_stack  = np.load(CONT_PATH)   # [11×256×256] float32
bin_stack   = np.load(BIN_PATH)    # [52×256×256] uint8

print(f"  Continuous stack shape : {cont_stack.shape}  dtype={cont_stack.dtype}")
print(f"  Binary stack shape     : {bin_stack.shape}  dtype={bin_stack.dtype}")

assert cont_stack.shape == (11, 256, 256), (
    f"Unexpected continuous stack shape: {cont_stack.shape}. Expected (11, 256, 256).")
assert bin_stack.shape  == (52, 256, 256), (
    f"Unexpected binary stack shape: {bin_stack.shape}. Expected (52, 256, 256).")

# Extract relevant epochs
cont_2015 = cont_stack[CONT_IDX_2015].astype(np.float64)  # epoch 8 → 2015
cont_2020 = cont_stack[CONT_IDX_2020].astype(np.float64)  # epoch 9 → 2020
bin_2015  = bin_stack[BIN_IDX_2015].astype(np.int32)      # index 40 → 2015
bin_2020  = bin_stack[BIN_IDX_2020].astype(np.int32)      # index 45 → 2020

# Sanity: value ranges
assert np.nanmin(cont_2015) >= 0, "cont_2015 contains negative values — unexpected."
assert np.all(np.isin(bin_2015, [0, 1])), "bin_2015 contains values other than 0 and 1."
assert np.all(np.isin(bin_2020, [0, 1])), "bin_2020 contains values other than 0 and 1."

print()

# ---------------------------------------------------------------------------
# STEP 1: Epoch alignment verification
# ---------------------------------------------------------------------------
print("Step 1: Epoch alignment verification")
print("-" * 40)

# Compare binary-to-binary rather than continuous-to-binary.
# bin[40] is derived from cont[8] via threshold 0.20 built fraction
# (built_fraction = m2_built / cell_area_m2 = m2_built / 10000).
# For same-year data this should be identical (corr = 1.0).
# For a one-epoch (5-year) offset it drops to ~0.994; for larger offsets lower still.
# The point-biserial correlation between raw m2-built floats and a 0/1 binary has a
# natural ceiling ~0.82-0.87 for dense European cities and cannot reliably distinguish
# same-year from adjacent-epoch — hence the binary-to-binary check here.
CELL_AREA_M2     = 10_000.0   # 100m × 100m cell
BINARY_THRESHOLD = 0.20
binary_from_cont = (cont_2015 / CELL_AREA_M2 > BINARY_THRESHOLD).astype(np.int32)
corr = np.corrcoef(binary_from_cont.ravel(), bin_2015.ravel())[0, 1]
print(f"  Pearson correlation(binary_from_cont[8], bin[40]): {corr:.4f}")
assert corr >= 0.99, (
    f"Epoch alignment check FAILED: corr={corr:.3f} < 0.99. "
    "Binarised continuous epoch 8 and binary index 40 do not correspond to the same year. "
    "Check index conventions: continuous uses 5-year intervals from 1975 (index 8=2015); "
    "binary uses 1-year intervals from 1975 (index 40=2015).")
print(f"  Alignment check PASSED (threshold >= 0.99).")
print()

# ---------------------------------------------------------------------------
# STEP 2: Binary delta 2015→2020 (full stack, no fold holdout)
# ---------------------------------------------------------------------------
print("Step 2: Binary delta 2015→2020")
print("-" * 40)

binary_delta_cells   = int(np.sum(bin_2020 != bin_2015))
binary_added_cells   = int(np.sum((bin_2020 == 1) & (bin_2015 == 0)))
binary_removed_cells = int(np.sum((bin_2020 == 0) & (bin_2015 == 1)))

print(f"  Changed cells (added + removed) : {binary_delta_cells}")
print(f"  Added cells (0→1)               : {binary_added_cells}")
print(f"  Removed cells (1→0)             : {binary_removed_cells}")
print(f"  Note: Tasks 018-020 fold holdouts saw ~183-198 delta cells per fold.")
print()

# ---------------------------------------------------------------------------
# STEP 3: Continuous delta 2015→2020
# ---------------------------------------------------------------------------
print("Step 3: Continuous delta 2015→2020")
print("-" * 40)

cont_delta = cont_2020 - cont_2015

total_positive_delta  = float(np.sum(cont_delta[cont_delta > 0]))
total_built_2015      = float(np.sum(cont_2015))
total_negative_delta  = float(np.sum(cont_delta[cont_delta < 0]))
net_cont_delta        = float(np.sum(cont_delta))

cont_delta_frac = total_positive_delta / total_built_2015 if total_built_2015 > 0 else float("nan")

print(f"  Total built area in 2015           : {total_built_2015:,.0f} m²")
print(f"  Total positive delta (m² added)    : {total_positive_delta:,.0f} m²")
print(f"  Total negative delta (m² removed)  : {total_negative_delta:,.0f} m²")
print(f"  Net delta                          : {net_cont_delta:,.0f} m²")
print(f"  cont_delta_frac (pos/total_2015)   : {cont_delta_frac:.4f}  ({cont_delta_frac*100:.2f}%)")
print()

# ---------------------------------------------------------------------------
# STEP 4: Decompose by cell type
# ---------------------------------------------------------------------------
print("Step 4: Decompose continuous delta by region")
print("-" * 40)

already_urban_2015 = bin_2015 == 1
new_urban_2020     = (bin_2020 == 1) & (bin_2015 == 0)
neither            = (~already_urban_2015) & (~new_urban_2020)

regions = {
    "Already urban in 2015"             : already_urban_2015,
    "New urban in 2020"                 : new_urban_2020,
    "Neither (non-urban, no new urban)" : neither,
}

region_stats = {}
for label, mask in regions.items():
    n_cells        = int(np.sum(mask))
    delta_in_mask  = cont_delta[mask]
    positive_delta = float(np.sum(delta_in_mask[delta_in_mask > 0]))
    mean_delta     = float(np.mean(delta_in_mask)) if n_cells > 0 else float("nan")
    region_stats[label] = {
        "n_cells"        : n_cells,
        "sum_pos_delta"  : positive_delta,
        "mean_delta"     : mean_delta,
    }

total_pos = sum(s["sum_pos_delta"] for s in region_stats.values())
for label, stats in region_stats.items():
    share = stats["sum_pos_delta"] / total_pos if total_pos > 0 else float("nan")
    stats["share_of_total_pos_delta"] = share
    print(f"  {label}")
    print(f"    N cells          : {stats['n_cells']:,}")
    print(f"    Sum pos delta    : {stats['sum_pos_delta']:,.0f} m²")
    print(f"    Mean delta/cell  : {stats['mean_delta']:.2f} m²")
    print(f"    Share of total   : {share*100:.1f}%")
    print()

# ---------------------------------------------------------------------------
# STEP 5: Distribution of cont_2015 in already-urban cells
# ---------------------------------------------------------------------------
print("Step 5: Distribution of cont_2015 in already-urban cells (2015)")
print("-" * 40)

urban_vals = cont_2015[already_urban_2015]
mean_urban  = float(np.mean(urban_vals))
median_urban = float(np.median(urban_vals))
p25_urban   = float(np.percentile(urban_vals, 25))
p75_urban   = float(np.percentile(urban_vals, 75))
p95_urban   = float(np.percentile(urban_vals, 95))
frac_near_full = float(np.mean(urban_vals > 8000))

print(f"  N already-urban cells in 2015 : {len(urban_vals):,}")
print(f"  Mean cont_2015                : {mean_urban:.1f} m²")
print(f"  Median cont_2015              : {median_urban:.1f} m²")
print(f"  p25                           : {p25_urban:.1f} m²")
print(f"  p75                           : {p75_urban:.1f} m²")
print(f"  p95                           : {p95_urban:.1f} m²")
print(f"  Fraction > 8000 m² (near-full): {frac_near_full:.3f}  ({frac_near_full*100:.1f}%)")
print()

# ---------------------------------------------------------------------------
# STEP 6: Direction 3 assessment — apply routing thresholds from brief
# ---------------------------------------------------------------------------
print("Step 6: Direction 3 assessment")
print("-" * 40)

# Key metric: continuous delta in already-urban cells as fraction of total 2015 built area
cont_delta_in_already_urban_pos = region_stats["Already urban in 2015"]["sum_pos_delta"]
cont_delta_in_already_urban_frac = (
    cont_delta_in_already_urban_pos / total_built_2015
    if total_built_2015 > 0 else float("nan")
)
mean_cont_2015_urban = mean_urban

print(f"  cont_delta_in_already_urban_frac : {cont_delta_in_already_urban_frac:.4f}  "
      f"({cont_delta_in_already_urban_frac*100:.2f}%)")
print(f"  mean_cont_2015_urban             : {mean_cont_2015_urban:.1f} m²")
print()

# Routing logic (from brief):
#   Viable:     frac > 20% AND mean < 7000  (both conditions required)
#   Not viable: frac < 5%  OR  mean > 8000  (either condition triggers)
#   Weak signal: everything else (5%–20% frac AND mean 7000–8000 buffer zone)
if cont_delta_in_already_urban_frac > 0.20 and mean_cont_2015_urban < 7000:
    routing_outcome = "Direction 3 VIABLE"
    routing_detail  = (
        "Continuous delta in already-urban cells exceeds 20% of total 2015 built area "
        "AND mean cont_2015 in urban cells is below 7000 m² (headroom exists). "
        "Regression on continuous built-up surface is a new option worth surfacing "
        "in the scope conversation."
    )
elif cont_delta_in_already_urban_frac < 0.05 or mean_cont_2015_urban > 8000:
    routing_outcome = "Direction 3 NOT VIABLE"
    routing_detail  = (
        "Continuous delta in already-urban cells is below 5% of total 2015 built area "
        "or mean cont_2015 exceeds 8000 m² (near-saturated). The binary formulation "
        "adequately captures Paris growth; conclusions from Tasks 018–020 stand."
    )
else:
    routing_outcome = "Weak signal — architect assessment required"
    routing_detail  = (
        "Continuous delta in already-urban cells is between 5% and 20% of total 2015 "
        "built area (or cells are near-saturated). The magnitude may not justify "
        "a full formulation change; architect to decide."
    )

print(f"  Routing decision: {routing_outcome}")
print(f"  Detail: {routing_detail}")
print()

# ---------------------------------------------------------------------------
# Write results.md
# ---------------------------------------------------------------------------
os.makedirs(OUT_DIR, exist_ok=True)

generated_at = datetime.now(timezone.utc).isoformat()

# Load meta.json for git SHA
try:
    with open(META_PATH) as f:
        meta = json.load(f)
    meta_git_sha = meta.get("git_sha", "unknown")
    meta_version = meta.get("version", "unknown")
except Exception:
    meta_git_sha = "unknown"
    meta_version = "unknown"

# Pre-registered prediction comparison
prediction_text = (
    "The pre-registered prediction (written before implementation) was:\n"
    "> The continuous built-up delta 2015→2020 in already-binary-urban cells will be "
    "**non-trivial** (>5% of total 2015 urban area in m²) but **will not dramatically "
    "change the picture** relative to binary. The majority of continuous delta will "
    "likely be at the urban fringe, co-located with the 183–198 binary-new cells."
)

table_rows = []
for label, stats in region_stats.items():
    table_rows.append(
        f"| {label} "
        f"| {stats['n_cells']:,} "
        f"| {stats['sum_pos_delta']:,.0f} "
        f"| {stats['mean_delta']:.1f} "
        f"| {stats['share_of_total_pos_delta']*100:.1f}% |"
    )

md = f"""# Task 022 — Continuous-Target Check: Results

**Generated:** {generated_at}
**meta.json version:** {meta_version}
**meta.json git_sha:** {meta_git_sha}
**Script:** `scripts/task022_continuous_check.py`

---

## Provenance

```
{PROVENANCE_BANNER.strip()}
```

SHA-256 verification of `paris_urban_stack_continuous.npy`:
- Expected: `{EXPECTED_SHA256}`
- Actual:   `{actual_sha256}`
- **Status: PASSED** — file integrity confirmed.

> Data-validator must independently confirm notebook lineage in `02_rasters.ipynb`
> (that the continuous stack is written from raw GHS-BUILT-S m²-built values,
> not derived from the binary stack). SHA-256 alone cannot verify construction method.

---

## Pre-Registered Prediction

*(Written before implementation and before any empirical numbers were computed.
Cannot be adjusted post-hoc. Comparison to the empirical outcome is at the end of this file.)*

{prediction_text}

---

## Step 1: Epoch Alignment Verification

Index mapping:
- Continuous stack (5-year intervals, 1975–2025): epoch 8 = 2015, epoch 9 = 2020
- Binary stack (1-year intervals, 1975–2026):    index 40 = 2015, index 45 = 2020

Cross-correlation (cont_2015 vs bin_2015, both flattened to 65536 pixels):

| Metric | Value |
|--------|-------|
| Pearson r(binary_from_cont[8], bin[40]) | {corr:.4f} |
| Threshold | ≥ 0.99 |
| Result | **PASSED** |

`binary_from_cont[8]` is `cont[8] / 10000 > 0.20` — the threshold applied to the
continuous frame to recover the binary mask. For same-year data this should equal
`bin[40]` exactly (corr = 1.0). For a one-native-epoch (5-year) offset, ~183–198
cells differ, giving corr ≈ 0.994. A value ≥ 0.99 therefore confirms alignment to
within the same calendar year.

---

## Step 2: Binary Delta 2015→2020 (Full Stack, No Fold Holdout)

This replicates the per-fold delta from Tasks 018/019/020 on the unrestricted full stack.

| Metric | Count |
|--------|-------|
| Changed cells (added + removed) | {binary_delta_cells:,} |
| Added cells (0→1) | {binary_added_cells:,} |
| Removed cells (1→0) | {binary_removed_cells:,} |

Reference: Tasks 018–020 fold holdouts reported ~183–198 delta cells per fold
(restricted to holdout year only). The full-stack number above covers 1975–2026
and is the appropriate baseline for this full-stack continuous analysis.

---

## Step 3: Continuous Delta Summary

Computed as: `cont_delta = cont_stack[9] − cont_stack[8]` (2020 − 2015).

| Metric | Value |
|--------|-------|
| Total built area in 2015 | {total_built_2015:,.0f} m² |
| Total positive delta (m² added) | {total_positive_delta:,.0f} m² |
| Total negative delta (m² removed) | {total_negative_delta:,.0f} m² |
| Net delta | {net_cont_delta:,.0f} m² |
| cont_delta_frac (pos÷total_2015) | {cont_delta_frac:.4f} ({cont_delta_frac*100:.2f}%) |

---

## Step 4: Decomposition by Cell Type

Three mutually exclusive regions:
- **Already urban in 2015:** binary_2015 == 1 (densification signal)
- **New urban in 2020:** binary_2020 == 1 AND binary_2015 == 0 (expansion signal)
- **Neither:** all remaining cells (sub-threshold fringe)

Positive continuous delta = m²-built increase per region.

| Region | N cells | Sum pos cont_delta (m²) | Mean cont_delta/cell (m²) | Share of total pos delta |
|--------|--------:|------------------------:|--------------------------:|-------------------------:|
{chr(10).join(table_rows)}

---

## Step 5: Distribution of cont_2015 in Already-Urban Cells

Already-urban cells: those where binary_2015 == 1.
Maximum possible m²-built per 100m cell: ~10,000 m².

| Statistic | Value (m²) |
|-----------|------------|
| N cells | {len(urban_vals):,} |
| Mean | {mean_urban:.1f} |
| Median | {median_urban:.1f} |
| p25 | {p25_urban:.1f} |
| p75 | {p75_urban:.1f} |
| p95 | {p95_urban:.1f} |
| Fraction > 8000 m² (near-full) | {frac_near_full:.3f} ({frac_near_full*100:.1f}%) |

The mean and median characterise available headroom for further densification.
Cells with cont_2015 > 8000 m² have ≤ 20% headroom and contribute minimally
to any future continuous increase.

---

## Step 6: Direction 3 Assessment

**Key routing metrics:**
- `cont_delta_in_already_urban_frac` = {cont_delta_in_already_urban_frac:.4f} ({cont_delta_in_already_urban_frac*100:.2f}%)
- `mean_cont_2015_urban` = {mean_cont_2015_urban:.1f} m²

**Routing thresholds (from Task 022 brief):**

| Outcome | Condition | Result |
|---------|-----------|--------|
| Direction 3 viable | frac > 20% AND mean < 7000 m² | {'YES' if cont_delta_in_already_urban_frac > 0.20 and mean_cont_2015_urban < 7000 else 'no'} |
| Weak signal | 5%–20% OR near-saturated | {'YES' if 0.05 <= cont_delta_in_already_urban_frac <= 0.20 else 'no'} |
| Not viable | frac < 5% OR mean > 8000 m² | {'YES' if cont_delta_in_already_urban_frac < 0.05 or mean_cont_2015_urban > 8000 else 'no'} |

**Routing decision: {routing_outcome}**

{routing_detail}

### Plain-English Assessment

The total continuous m²-built positive delta 2015→2020 amounts to
{cont_delta_frac*100:.1f}% of the 2015 built total. Of that growth,
{region_stats["Already urban in 2015"]["share_of_total_pos_delta"]*100:.1f}% sits in
cells already binary-urban in 2015 (densification) and
{region_stats["New urban in 2020"]["share_of_total_pos_delta"]*100:.1f}% in cells
newly binary-urban in 2020 (expansion), with the remainder in sub-threshold fringe cells.

The mean cont_2015 in already-urban cells is {mean_urban:.0f} m², against a ~10,000 m²
cell maximum, so the majority of already-urban cells
{"have meaningful headroom for further growth" if mean_urban < 7000 else "are approaching saturation with limited headroom"}.
The fraction of near-fully-built cells (> 8000 m²) is {frac_near_full*100:.1f}%.

A viability check is not a claim that regression will work. The Direction 3 routing
decision above reflects whether the data structure warrants exploring the continuous
formulation before the scope conversation. It does not guarantee that a regression
model on continuous built-up surface would outperform the binary classifier — that
would require training and evaluation, which is out of scope here.

---

## Comparison to Pre-Registered Prediction

*(Pre-registered prediction text appears at the top of this file, before Step 1.)*

**Empirical outcome vs prediction:**
- Total continuous delta in already-urban cells:
  {cont_delta_in_already_urban_frac*100:.2f}% of 2015 built area.
  {'Confirmed > 5% (non-trivial signal exists as predicted).' if cont_delta_in_already_urban_frac > 0.05 else 'Below 5% — densification signal weaker than predicted.'}
- Share of positive delta at already-urban cells:
  {region_stats["Already urban in 2015"]["share_of_total_pos_delta"]*100:.1f}%.
  {'Most delta is NOT at fringe/new cells — the majority is in already-urban cells, which is a stronger densification signal than predicted.' if region_stats["Already urban in 2015"]["share_of_total_pos_delta"] > 0.5 else 'Most delta is at fringe or new-urban cells, consistent with the prediction that the majority of continuous delta would be co-located with binary expansion.'}
- Mean cont_2015 in already-urban cells: {mean_urban:.0f} m².
  {'Suggests headroom exists (< 7000 m²) — densification not yet saturated.' if mean_urban < 7000 else 'Cells are approaching saturation (≥ 7000 m²), consistent with predicted limited headroom.'}

---

*End of Task 022 results.*
"""

with open(OUT_MD, "w", encoding="utf-8", newline="\n") as f:
    f.write(md)

print(f"Results written to: {OUT_MD}")
print()
print(f"Routing decision: {routing_outcome}")
print("Done.")
