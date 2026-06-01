"""Task 021 — Fast-City Growth Signal Check.

Checks whether the signal sparsity that kills single-city Paris spatial
forecasting is Paris-specific (mature, densifying city) or universal.

For 4 fast-growing cities (Warsaw, Bucharest, Istanbul, Kyiv) this script:
  1. Loads GHS-BUILT-S R2023A binary masks for native epochs 1975–2020
     (10 epochs, 5-year steps) using the same pipeline as Paris Phase 1:
     reproject → resample 256×256 @ 100m → binary threshold at >0.20.
  2. Computes delta_N_frac per 5-year window (XOR method, identical to
     Task 020).
  3. Compares to Paris Fold A/B mean of 0.00290.
  4. Writes:
       runs/phase-2-5b-fastcity/city_delta_n_frac.csv
       runs/phase-2-5b-fastcity/results.md

DATA ACCESS:
  Option A (preferred): GHS-BUILT-S R2023A global mosaic TIFs present in
    GHSL_RAW_DIR with filenames containing 'GLOBE'. Windowed read per city.
  Option C (fallback): GHS-WUP-R2025A 1km global raster in
    GHS_WUP_BUILT_DIR. Coarser resolution; relative ratios still valid.
    If neither is found, the script exits with download instructions.

Usage:
    python scripts/task021_fast_city_signal.py
    python scripts/task021_fast_city_signal.py --ghsl-dir /path/to/ghsl

No model training. Pure data characterisation.
"""

# ── DATA ACCESS CONFIG ───────────────────────────────────────────────────────
# Set GHSL_RAW_DIR to the directory containing GHS-BUILT-S R2023A global
# mosaic TIFs (filenames must contain 'GLOBE'). Change if needed on the data
# machine.
GHSL_RAW_DIR = "data/raw/ghsl"

# GHS-WUP-R2025A 1km built global raster (Option C fallback).
# Expected filename pattern: GHS_BUILT_S_*_GLOBE_R2025A_*_1000_*.tif
# or similar. Adjust the directory if the layout differs on the data machine.
GHS_WUP_BUILT_DIR = "data/raw/ghs_wup/built"

# Paris processed files (always required — Paris is the reference baseline).
PARIS_STACK_PATH = "data/processed/paris_urban_stack.npy"
META_JSON_PATH   = "data/processed/meta.json"

# Output directory (relative to project root).
OUT_DIR = "runs/phase-2-5b-fastcity"
# ─────────────────────────────────────────────────────────────────────────────

import os
import sys
import json
import hashlib
import argparse
import datetime
import glob

import numpy as np

# Seeds — no randomness in this script, but set for hygiene.
np.random.seed(0)

# ── CONSTANTS ─────────────────────────────────────────────────────────────────

# GHS-BUILT-S R2023A native epochs (10 epochs, 1975–2020 inclusive).
GHSL_EPOCHS = [1975, 1980, 1985, 1990, 1995, 2000, 2005, 2010, 2015, 2020]

# Binary threshold: built-up fraction > 0.20 → urban (same as Paris Phase 1).
BINARY_THRESHOLD = 0.20

# Grid size: 256×256 @ 100m (same as Paris).
GRID_SIZE     = 256
CELL_SIZE_M   = 100        # metres per cell at 100m
TOTAL_CELLS   = GRID_SIZE * GRID_SIZE  # 65,536

# GHS-BUILT-S native projected CRS (Mollweide, ESRI:54009).
# rasterio accepts this as EPSG-like or as proj4 / WKT.
GHSL_CRS = "ESRI:54009"

# Working CRS for frame extraction from GHS-BUILT-S in ETRS89-LAEA (EPSG:3035).
# Both are equal-area projections; 3035 is ETRS89-LAEA, preferred for Europe.
# GHS-BUILT-S R2023A is published in ESRI:54009 (Mollweide). We reproject the
# window to EPSG:3035 during extraction, matching the Paris Phase 1 pipeline.
FRAME_CRS = "EPSG:3035"

# City centroids (EPSG:4326 lon, lat).
CITIES = {
    "Warsaw":    {"lon": 21.0122, "lat": 52.2297},
    "Bucharest": {"lon": 26.0963, "lat": 44.4268},
    "Istanbul":  {"lon": 28.9784, "lat": 41.0082},  # European core, Sultanahmet/Fatih
    "Kyiv":      {"lon": 30.5234, "lat": 50.4501},
}

# Paris reference: Task 019 Fold A=183, Fold B=198 → mean 190.5 ≈ 190.
# delta_N_frac = 190.5 / 65536 = 0.00291 → rounded per brief to 0.00290.
PARIS_REF_FOLD_A_DELTA_N   = 183
PARIS_REF_FOLD_B_DELTA_N   = 198
PARIS_REF_DELTA_N_MEAN     = (PARIS_REF_FOLD_A_DELTA_N + PARIS_REF_FOLD_B_DELTA_N) / 2.0  # 190.5
PARIS_REF_DELTA_N_FRAC     = PARIS_REF_DELTA_N_MEAN / TOTAL_CELLS                          # ~0.00291

# Paris indices in paris_urban_stack.npy for 2015 and 2020.
# Stack covers 1975–2025 (51 frames, 1 per year). Index = year - 1975.
PARIS_IDX_2015 = 2015 - 1975  # 40
PARIS_IDX_2020 = 2020 - 1975  # 45

# Routing thresholds from Task 021 brief.
THRESHOLD_PHASE3_JUSTIFIED  = 0.030   # ≥2 cities ≥ 0.030 → Phase 3 justified
THRESHOLD_AMBIGUOUS_LOW     = 0.015   # [0.015, 0.030) → ambiguous
THRESHOLD_NOT_JUSTIFIED_LOW = 0.009   # ≤ 0.009 all cities → Phase 3 not justified

# Pre-registered prediction (must not change after implementation).
PRE_REGISTERED_PREDICTION = (
    "At least 2 of the 4 selected cities (Warsaw, Bucharest, Istanbul, Kyiv) will "
    "show delta_N_frac >= 0.030 (10x Paris) in at least one 5-year window between "
    "1990 and 2020."
)


# ── UTILITIES ─────────────────────────────────────────────────────────────────

def sha256_file(path):
    """Compute SHA-256 of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return "sha256:" + h.hexdigest()


def verify_paris_stack(paris_stack_path, meta_json_path):
    """SHA-256 verify paris_urban_stack.npy against meta.json before reading.

    Raises RuntimeError if hash mismatches. Returns hash string on success.
    """
    with open(meta_json_path, "r") as f:
        meta = json.load(f)
    expected = meta.get("file_hashes", {}).get("paris_urban_stack.npy")
    if expected is None:
        raise RuntimeError(
            "meta.json has no 'file_hashes.paris_urban_stack.npy' entry. "
            "Cannot verify Paris stack integrity."
        )
    actual = sha256_file(paris_stack_path)
    if actual != expected:
        raise RuntimeError(
            f"SHA-256 mismatch for paris_urban_stack.npy:\n"
            f"  expected: {expected}\n"
            f"  actual:   {actual}\n"
            "Data file may have been modified. Aborting."
        )
    print(f"  [sha256 OK] paris_urban_stack.npy: {actual}")
    return actual


def compute_paris_reference(paris_stack_path, meta_json_path):
    """Load paris_urban_stack.npy and compute delta_N for 2015→2020.

    Returns dict with delta_N_abs, delta_N_frac, urban_frac_2015.
    Also verifies SHA-256 against meta.json.
    """
    verify_paris_stack(paris_stack_path, meta_json_path)
    stack = np.load(paris_stack_path)

    assert stack.ndim == 3, f"Expected 3D paris_urban_stack, got shape {stack.shape}"
    T = stack.shape[0]
    assert T >= PARIS_IDX_2020 + 1, (
        f"paris_urban_stack has {T} frames; need at least {PARIS_IDX_2020 + 1} "
        f"(for year 2020 at index {PARIS_IDX_2020})."
    )
    assert stack.shape[1] == GRID_SIZE and stack.shape[2] == GRID_SIZE, (
        f"Expected {GRID_SIZE}x{GRID_SIZE} frames, got {stack.shape[1]}x{stack.shape[2]}"
    )

    mask_2015 = stack[PARIS_IDX_2015].astype(bool)
    mask_2020 = stack[PARIS_IDX_2020].astype(bool)

    # XOR: cells that changed (either direction) between 2015 and 2020.
    changed = np.logical_xor(mask_2015, mask_2020)
    delta_N_abs  = int(changed.sum())
    delta_N_frac = delta_N_abs / TOTAL_CELLS
    urban_frac   = float(mask_2015.sum()) / TOTAL_CELLS

    print(f"  [Paris reference] 2015→2020: delta_N={delta_N_abs}, "
          f"delta_N_frac={delta_N_frac:.5f}, urban_frac_2015={urban_frac:.4f}")
    return {
        "delta_N_abs":  delta_N_abs,
        "delta_N_frac": delta_N_frac,
        "urban_frac_start": urban_frac,
    }


def find_ghsl_globe_files(ghsl_raw_dir):
    """Return list of GHS-BUILT-S R2023A global mosaic TIF paths found.

    Filters strictly to BUILT_S product (not BUILT_H or POP) and requires
    'GLOBE' in the filename. This prevents accidental use of height or
    population rasters that share the same directory.
    """
    patterns = [
        os.path.join(ghsl_raw_dir, "**", "*.tif"),
        os.path.join(ghsl_raw_dir, "*.tif"),
    ]
    found = set()
    for pat in patterns:
        for p in glob.glob(pat, recursive=True):
            bn = os.path.basename(p).upper()
            # Must be BUILT_S (not BUILT_H, BUILT_V, or POP) and must be a
            # global mosaic (GLOBE in name).
            if "BUILT_S" in bn and "GLOBE" in bn:
                found.add(p)
    return sorted(found)


def find_ghsl_file_for_epoch(ghsl_files, year):
    """Return the GHS-BUILT-S file for a given epoch year, or None.

    Filename convention: GHS_BUILT_S_E{year}_GLOBE_R2023A_54009_100_V1_0.tif

    Files list is already filtered to BUILT_S+GLOBE by find_ghsl_globe_files().
    Prefers R2023A when multiple matches exist.
    """
    year_tag = f"_E{year}_"
    matches = [p for p in ghsl_files if year_tag in os.path.basename(p)]
    if not matches:
        return None
    if len(matches) > 1:
        # Prefer R2023A if present.
        r2023 = [p for p in matches if "R2023A" in os.path.basename(p).upper()]
        if r2023:
            return r2023[0]
    return matches[0]


def city_centroid_to_frame_crs(lon, lat, frame_crs="EPSG:3035"):
    """Convert city centroid (lon/lat EPSG:4326) to frame_crs coordinates.

    Returns (x_centre, y_centre) in the frame CRS.
    Requires rasterio (and therefore pyproj).
    """
    from pyproj import Transformer
    transformer = Transformer.from_crs("EPSG:4326", frame_crs, always_xy=True)
    x, y = transformer.transform(lon, lat)
    return float(x), float(y)


def build_city_bbox(x_centre, y_centre, grid_size=256, cell_size_m=100):
    """Build axis-aligned bounding box for a city grid centred on (x, y).

    Returns (west, south, east, north) in the frame CRS units (metres).
    """
    half = grid_size * cell_size_m / 2.0
    west  = x_centre - half
    east  = x_centre + half
    south = y_centre - half
    north = y_centre + half
    return (west, south, east, north)


def extract_city_mask_from_ghsl(ghsl_path, bbox_frame_crs, frame_crs,
                                 grid_size=256, cell_size_m=100,
                                 binary_threshold=0.20):
    """Extract a 256x256 binary mask for one city from one GHS-BUILT-S TIF.

    The TIF is in ESRI:54009 (Mollweide). We:
      1. Use rasterio.warp.transform_bounds to convert bbox from frame_crs
         to the TIF's native CRS.
      2. Reproject the windowed region to frame_crs at the target resolution.
      3. Threshold at binary_threshold.

    bbox_frame_crs: (west, south, east, north) in frame_crs coordinates.
    Returns np.ndarray bool [grid_size, grid_size] or None on failure.
    """
    try:
        import rasterio
        import rasterio.windows
        import rasterio.transform
        from rasterio.warp import reproject, Resampling, transform_bounds
    except ImportError as e:
        raise ImportError(
            "rasterio is required for Option A. Install with: pip install rasterio"
        ) from e

    west, south, east, north = bbox_frame_crs

    with rasterio.open(ghsl_path) as src:
        src_crs = src.crs

        # Convert bbox from frame_crs to source CRS for windowed read.
        bbox_src = transform_bounds(
            frame_crs, src_crs,
            west, south, east, north,
        )
        bbox_src_left, bbox_src_bottom, bbox_src_right, bbox_src_top = bbox_src

        # Build a window in the source raster covering the bbox.
        window = rasterio.windows.from_bounds(
            bbox_src_left, bbox_src_bottom, bbox_src_right, bbox_src_top,
            transform=src.transform,
        )
        # Clamp window to raster bounds.
        window = window.intersection(rasterio.windows.Window(
            0, 0, src.width, src.height
        ))

        # Target transform and shape in frame_crs.
        dst_transform = rasterio.transform.from_bounds(
            west, south, east, north,
            width=grid_size, height=grid_size,
        )
        dst_shape = (grid_size, grid_size)

        # Read the windowed data.
        data = src.read(1, window=window)

        if data.size == 0:
            print(f"    WARNING: empty window for {os.path.basename(ghsl_path)}")
            return None

        # Build a temporary in-memory array to hold the source window.
        # We need the transform of this window (not the full raster transform).
        window_transform = src.window_transform(window)
        src_data = data.astype(np.float32)

        # Handle nodata.
        nodata_val = src.nodata
        if nodata_val is not None:
            src_data[src_data == nodata_val] = 0.0

        # GHS-BUILT-S R2023A values are m² of built surface per 100m cell
        # (cell area = 10,000 m²). Normalise to [0,1] fraction.
        # Max possible value per 100m cell is 10,000 m² (fully built).
        cell_area_m2 = float(cell_size_m) ** 2  # 10,000
        src_data = src_data / cell_area_m2
        # Clip to [0,1] in case of sensor noise.
        src_data = np.clip(src_data, 0.0, 1.0)

        # Reproject from source window to target frame.
        dst_data = np.zeros(dst_shape, dtype=np.float32)
        reproject(
            source=src_data,
            destination=dst_data,
            src_transform=window_transform,
            src_crs=src_crs,
            dst_transform=dst_transform,
            dst_crs=frame_crs,
            resampling=Resampling.bilinear,
        )

    # Binary threshold.
    binary = (dst_data > binary_threshold).astype(np.uint8)
    return binary


def find_ghs_wup_global_files(ghs_wup_built_dir):
    """Return list of GHS-WUP-R2025A 1km global built TIF paths found."""
    patterns = [
        os.path.join(ghs_wup_built_dir, "**", "*.tif"),
        os.path.join(ghs_wup_built_dir, "*.tif"),
    ]
    found = []
    for pat in patterns:
        for p in glob.glob(pat, recursive=True):
            found.append(p)
    return sorted(found)


def find_ghs_wup_file_for_epoch(wup_files, year):
    """Return the GHS-WUP built TIF for a given epoch year, or None.

    GHS-WUP-R2025A filename pattern varies; try common conventions.
    """
    year_tag = f"_{year}_"
    year_tag2 = f"_E{year}_"
    matches = [p for p in wup_files
               if (year_tag in os.path.basename(p)
                   or year_tag2 in os.path.basename(p))]
    if not matches:
        return None
    return matches[0]


def extract_city_mask_from_ghs_wup(wup_path, lon, lat,
                                    grid_size=256, cell_size_m=1000,
                                    frame_crs="EPSG:3035",
                                    binary_threshold=None):
    """Extract a patch from a GHS-WUP 1km global raster centred on a city.

    Returns (mask [grid_size x grid_size], actual_resolution_m).
    binary_threshold: if None, returns raw float values; if set, applies threshold.
    Note: at 1km, grid_size x cell_size_m = 256km side — a very large patch.
    We use a smaller patch: 64x64 @ 1km = 64km side, which covers a major city.
    """
    try:
        import rasterio
        import rasterio.windows
        import rasterio.transform
        from rasterio.warp import reproject, Resampling, transform_bounds
    except ImportError as e:
        raise ImportError(
            "rasterio is required for Option C. Install with: pip install rasterio"
        ) from e

    # For 1km resolution, use a 64x64 grid to capture roughly the city area
    # (~64x64 km). delta_N_frac is still computed as count / (64*64) consistently.
    wup_grid = 64
    wup_cell_m = 1000

    x_centre, y_centre = city_centroid_to_frame_crs(lon, lat, frame_crs)
    half = wup_grid * wup_cell_m / 2.0
    west  = x_centre - half
    east  = x_centre + half
    south = y_centre - half
    north = y_centre + half

    with rasterio.open(wup_path) as src:
        src_crs = src.crs
        bbox_src = transform_bounds(frame_crs, src_crs, west, south, east, north)
        bbox_src_left, bbox_src_bottom, bbox_src_right, bbox_src_top = bbox_src

        window = rasterio.windows.from_bounds(
            bbox_src_left, bbox_src_bottom, bbox_src_right, bbox_src_top,
            transform=src.transform,
        )
        window = window.intersection(
            rasterio.windows.Window(0, 0, src.width, src.height)
        )

        dst_transform = rasterio.transform.from_bounds(
            west, south, east, north,
            width=wup_grid, height=wup_grid,
        )
        dst_shape = (wup_grid, wup_grid)

        data = src.read(1, window=window)
        if data.size == 0:
            return None, wup_cell_m

        window_transform = src.window_transform(window)
        src_data = data.astype(np.float32)
        nodata_val = src.nodata
        if nodata_val is not None:
            src_data[src_data == nodata_val] = 0.0

        # GHS-WUP built is m² per 1km cell (max 1e6 m²).
        cell_area_m2 = float(wup_cell_m) ** 2
        src_data = np.clip(src_data / cell_area_m2, 0.0, 1.0)

        dst_data = np.zeros(dst_shape, dtype=np.float32)
        reproject(
            source=src_data,
            destination=dst_data,
            src_transform=window_transform,
            src_crs=src_crs,
            dst_transform=dst_transform,
            dst_crs=frame_crs,
            resampling=Resampling.bilinear,
        )

    if binary_threshold is not None:
        return (dst_data > binary_threshold).astype(np.uint8), wup_cell_m
    return dst_data, wup_cell_m


def compute_delta_n_frac(mask_t0, mask_t1):
    """Compute delta_N_frac = XOR(mask_t0, mask_t1).sum() / total_cells.

    XOR counts cells that changed in either direction (gain or loss of urban).
    This is identical to the method used in Tasks 018, 019, 020.
    """
    changed = np.logical_xor(mask_t0.astype(bool), mask_t1.astype(bool))
    total   = mask_t0.size
    delta_N_abs  = int(changed.sum())
    delta_N_frac = delta_N_abs / total
    urban_frac   = float(mask_t0.astype(bool).sum()) / total
    return delta_N_abs, delta_N_frac, urban_frac


def routing_recommendation(best_per_city_post1985, paris_ref_frac, access_method,
                           best_per_city_all=None):
    """Produce routing recommendation text from best delta_N_frac per city.

    best_per_city_post1985: dict {city: float} — best over post-1985 windows only
        (window_start >= 1985). Used for tier pass/fail logic.
    paris_ref_frac: float (Paris reference delta_N_frac)
    access_method: str — if "Option C", suppresses definitive tier label.
    best_per_city_all: dict {city: float} or None — best over all windows (for
        the Option C ratio display; if None, falls back to best_per_city_post1985).

    The routing table in the brief says "in any post-1985 window" and the
    pre-registered prediction covers 1990–2020. Pre-1985 windows (e.g. communist-era
    urbanisation spikes) are excluded from the routing decision to prevent false
    positives. Pre-1985 data is still reported in the full results table.

    Option C note: the 0.030 threshold is calibrated for a 256×256 @ 100m grid
    (65,536 cells). Option C uses a 64×64 @ 1km grid (4,096 cells), making the
    threshold ~6× easier to clear on a per-area basis. Option C cannot produce a
    definitive routing decision.
    """
    best_per_city = best_per_city_post1985
    ratios_all    = best_per_city_all if best_per_city_all is not None else best_per_city

    cities_above_threshold = [
        c for c, f in best_per_city.items() if f >= THRESHOLD_PHASE3_JUSTIFIED
    ]
    cities_ambiguous = [
        c for c, f in best_per_city.items()
        if THRESHOLD_AMBIGUOUS_LOW <= f < THRESHOLD_PHASE3_JUSTIFIED
    ]

    max_frac  = max(best_per_city.values()) if best_per_city else 0.0
    max_ratio = max_frac / paris_ref_frac if paris_ref_frac > 0 else float("inf")

    filter_note = (
        "Routing based on post-1985 windows only (pre-1985 pre-transition windows are "
        "reported in the table but excluded from the routing decision)."
    )

    # Option C: cannot produce a definitive routing decision — emit indicative only.
    if access_method == "Option C":
        ratio_lines = "\n".join(
            f"  {c}: delta_N_frac={f:.5f} ({f/paris_ref_frac:.1f}x Paris)"
            for c, f in sorted(ratios_all.items(), key=lambda x: -x[1])
        )
        tier   = "OPTION C — INDICATIVE ONLY"
        detail = (
            "The 0.030 routing threshold is calibrated for a 256×256 @ 100m grid.\n"
            "Option C used a 64×64 @ 1km grid — the threshold is ~6× easier to\n"
            "clear on a per-area basis and the \"vs Paris\" ratio is not directly\n"
            "comparable. Results show relative city-to-city signal differences\n"
            "(which are valid) but cannot produce a definitive Phase 3 routing\n"
            "decision. Re-run with Option A (GHSL 100m global files) for a\n"
            "definitive result.\n\n"
            f"City-to-city delta_N_frac ratios (post-1985 best window):\n{ratio_lines}"
        )
        return tier, detail

    if len(cities_above_threshold) >= 2:
        tier   = "PHASE 3 JUSTIFIED"
        detail = (
            f"{filter_note} "
            f"Phase 3 multi-city pretraining is justified: {len(cities_above_threshold)} "
            f"cities ({', '.join(cities_above_threshold)}) show delta_N_frac >= "
            f"{THRESHOLD_PHASE3_JUSTIFIED} (>= 10x Paris) in at least one post-1985 window. "
            f"This gives the model an order-of-magnitude more spatial growth signal than "
            f"Paris alone. Proceed to Phase 3 scope discussion with empirical evidence."
        )
    elif len(cities_ambiguous) >= 1 or (
        len(cities_above_threshold) == 1
    ) or (
        sum(1 for f in best_per_city.values() if f >= THRESHOLD_NOT_JUSTIFIED_LOW) >= 2
    ):
        tier   = "AMBIGUOUS — ARCHITECT DECIDES"
        detail = (
            f"{filter_note} "
            f"Results are in the ambiguous range. Best city is {max_ratio:.1f}x Paris "
            f"(delta_N_frac = {max_frac:.5f}). "
            f"Cities in [{THRESHOLD_AMBIGUOUS_LOW}, {THRESHOLD_PHASE3_JUSTIFIED}): "
            f"{', '.join(cities_ambiguous) if cities_ambiguous else 'none'}. "
            f"Cities >= {THRESHOLD_PHASE3_JUSTIFIED}: "
            f"{', '.join(cities_above_threshold) if cities_above_threshold else 'none'}. "
            f"The architect should evaluate: is the signal large enough to justify Phase 3 "
            f"engineering cost (1-2 weeks)? Is there spatial clustering? Would a 3-epoch "
            f"warm-start on a high-signal city before Paris fine-tune be worth it? "
            f"A 5-6x result (~900-1100 cells) with good spatial clustering may justify "
            f"a limited Phase 3 experiment even without hitting {THRESHOLD_PHASE3_JUSTIFIED}."
        )
    else:
        tier   = "PHASE 3 NOT JUSTIFIED"
        detail = (
            f"{filter_note} "
            f"All 4 cities show delta_N_frac <= {THRESHOLD_NOT_JUSTIFIED_LOW} "
            f"(<= 3x Paris) in all windows. Multi-city spatial forecasting is ruled out. "
            f"Phase 3b (aggregate-area forecasting) is confirmed as the path. "
            f"Best observed: {max_ratio:.1f}x Paris (delta_N_frac = {max_frac:.5f})."
        )

    return tier, detail


def write_csv(out_path, rows):
    """Write city_delta_n_frac.csv."""
    header = "city,window_start,window_end,delta_N_abs,delta_N_frac,urban_frac_start,resolution_m"
    lines  = [header]
    for r in rows:
        lines.append(
            f"{r['city']},{r['window_start']},{r['window_end']},"
            f"{r['delta_N_abs']},{r['delta_N_frac']:.5f},"
            f"{r['urban_frac_start']:.4f},{r['resolution_m']}"
        )
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"  [csv written] {out_path}")


def write_results_md(out_path, access_method, access_detail, csv_rows,
                     paris_ref, routing_tier, routing_detail,
                     data_found_files, resolution_m, generated_at,
                     best_per_city_post1985=None):
    """Write the human-readable results.md.

    best_per_city_post1985: dict {city: float} — best over post-1985 windows only.
        Used for the Section 5 outcome table (consistent with the routing tier).
        If None, falls back to all-windows best (for backwards compatibility).
    """

    cities_ordered = list(CITIES.keys())

    # Build full 9-window delta_N table (all cities, all windows).
    window_pairs = [(GHSL_EPOCHS[i], GHSL_EPOCHS[i+1])
                    for i in range(len(GHSL_EPOCHS) - 1)]

    # Index csv_rows by (city, window_start).
    row_index = {}
    for r in csv_rows:
        row_index[(r["city"], r["window_start"])] = r

    # Build table.
    city_table_header = (
        "| City | Window | delta_N_abs | delta_N_frac | urban_frac_start | "
        "vs Paris (0.00290) |"
    )
    city_table_sep = "|------|--------|-------------|-------------|------------------|----|"
    city_table_rows = []
    for city in cities_ordered:
        for (t0, t1) in window_pairs:
            row = row_index.get((city, t0))
            if row is None:
                city_table_rows.append(
                    f"| {city} | {t0}→{t1} | N/A | N/A | N/A | N/A |"
                )
            else:
                ratio = row["delta_N_frac"] / PARIS_REF_DELTA_N_FRAC
                city_table_rows.append(
                    f"| {city} | {t0}→{t1} | {row['delta_N_abs']} | "
                    f"{row['delta_N_frac']:.5f} | {row['urban_frac_start']:.4f} | "
                    f"{ratio:.1f}x |"
                )

    # Paris reference row.
    paris_ratio = paris_ref["delta_N_frac"] / PARIS_REF_DELTA_N_FRAC
    city_table_rows.insert(
        0,
        f"| **Paris (reference)** | 2015→2020 | {paris_ref['delta_N_abs']} | "
        f"{paris_ref['delta_N_frac']:.5f} | {paris_ref['urban_frac_start']:.4f} | "
        f"1.0x |"
    )

    # Best-window summary per city (ALL windows — for the Section 4 display table).
    best_rows = []
    best_per_city_all_windows = {}
    for city in cities_ordered:
        windows_for_city = [row_index[(city, t0)] for (t0, _) in window_pairs
                             if (city, t0) in row_index]
        if not windows_for_city:
            best_rows.append(f"| {city} | N/A | N/A | N/A | N/A | N/A |")
            best_per_city_all_windows[city] = 0.0
        else:
            best = max(windows_for_city, key=lambda r: r["delta_N_frac"])
            ratio = best["delta_N_frac"] / PARIS_REF_DELTA_N_FRAC
            best_per_city_all_windows[city] = best["delta_N_frac"]
            best_rows.append(
                f"| {city} | {best['window_start']}→{best['window_end']} | "
                f"{best['delta_N_abs']} | {best['delta_N_frac']:.5f} | "
                f"{ratio:.1f}x |"
            )

    # For Section 5 outcome table: use post-1985 best if provided (consistent with
    # routing tier); fall back to all-windows if not supplied.
    routing_best = best_per_city_post1985 if best_per_city_post1985 is not None \
                   else best_per_city_all_windows

    # Pre-registered prediction assessment.
    # The prediction covers 1990–2020, which is a subset of post-1985 windows.
    # Use routing_best (post-1985) so the assessment is consistent with the tier.
    cities_above_0030 = [c for c, f in routing_best.items()
                          if f >= THRESHOLD_PHASE3_JUSTIFIED]
    pred_met = len(cities_above_0030) >= 2
    pred_assessment = (
        f"**{'CONFIRMED' if pred_met else 'NOT CONFIRMED'}**. "
        f"{len(cities_above_0030)} of 4 cities reached delta_N_frac >= "
        f"{THRESHOLD_PHASE3_JUSTIFIED} in a post-1985 window "
        f"({'met' if pred_met else 'did not meet'} the >=2 threshold). "
        + (f"Cities above threshold: {', '.join(cities_above_0030)}."
           if cities_above_0030 else "No city reached the threshold.")
    )

    # Files found section.
    if data_found_files:
        files_section = "\n".join(f"  - `{f}`" for f in data_found_files[:20])
        if len(data_found_files) > 20:
            files_section += f"\n  - ... ({len(data_found_files) - 20} more)"
    else:
        files_section = "  (none)"

    resolution_note = (
        "100m (GHS-BUILT-S R2023A native resolution, same as Paris Phase 1)"
        if resolution_m == 100
        else f"{resolution_m}m (GHS-WUP-R2025A fallback; relative ratios valid, "
             f"absolute delta_N_frac not directly comparable to Paris 100m numbers)"
    )

    # Centroid table.
    centroid_table_rows = "\n".join(
        f"| {city} | {info['lon']} | {info['lat']} |"
        for city, info in CITIES.items()
    )

    md = f"""# Task 021 — Fast-City Growth Signal Check: Results

**Generated:** {generated_at}

**Pre-registered prediction (cannot be adjusted post-hoc):**
> {PRE_REGISTERED_PREDICTION}

---

## 1. City Selection

All 4 planned cities were used. No substitutions required.

| City | Country | Rationale | Lon (EPSG:4326) | Lat (EPSG:4326) |
|------|---------|-----------|-----------------|-----------------|
| Warsaw | Poland | Fast periurban expansion post-EU accession (2004+) | 21.0122 | 52.2297 |
| Bucharest | Romania | Significant greenfield sprawl post-1989 liberalisation | 26.0963 | 44.4268 |
| Istanbul | Turkey | Rapid metropolitan expansion 1980s–2020; centred on European core (Sultanahmet/Fatih) | 28.9784 | 41.0082 |
| Kyiv | Ukraine | Large city, eastern European periurban growth | 30.5234 | 50.4501 |

Frame specification: 256×256 @ {resolution_m}m centred on each city centroid, EPSG:3035 working CRS.
Binary threshold: built-up fraction > {BINARY_THRESHOLD} → urban (identical to Paris Phase 1).

---

## 2. Data Access Method

**Method used: {access_method}**

{access_detail}

**Resolution note:** {resolution_note}

**Files found:**
{files_section}

**Paris reference:** SHA-256 verified against `data/processed/meta.json` before reading.

---

## 3. Full delta_N_frac Table (all 9 windows × 4 cities)

Paris 2015→2020 row is the reference baseline (computed from `paris_urban_stack.npy`
indices {PARIS_IDX_2015} and {PARIS_IDX_2020}, SHA-256 verified).

**Method:** delta_N_frac[t] = count(mask[t] XOR mask[t-5]) / (grid_size²)
XOR counts cells that changed in either direction (gain or loss of urban coverage).
This is identical to the XOR method used in Tasks 018, 019, and 020.
"Already urban" cells are not counted in delta_N — XOR naturally excludes them.

{city_table_header}
{city_table_sep}
{chr(10).join(city_table_rows)}

---

## 4. Best-Window Summary Per City

| City | Best window | delta_N_abs | delta_N_frac | vs Paris (1.0× = 0.00290) |
|------|------------|-------------|--------------|---------------------------|
{chr(10).join(best_rows)}

Paris reference: delta_N_abs ≈ {paris_ref['delta_N_abs']} ({paris_ref['delta_N_frac']:.5f})
for 2015→2020, from paris_urban_stack.npy (SHA-256 verified).
(Task 019 Fold A=183, Fold B=198; stack-computed value may differ slightly due to
the stack including interpolated frames; the stack-derived value is the canonical one.)

---

## 5. Routing Recommendation

**Tier: {routing_tier}**

{routing_detail}

*Note: outcome table uses post-1985 windows only (window_start ≥ 1985), consistent
with the routing tier. Pre-1985 windows are in the full table above.*

| Outcome | Condition | Status |
|---------|-----------|--------|
| Phase 3 justified | ≥2 cities at delta_N_frac ≥ {THRESHOLD_PHASE3_JUSTIFIED} (10x Paris) | {'YES' if len(cities_above_0030) >= 2 else 'NO'} |
| Ambiguous | Any city at delta_N_frac ∈ [{THRESHOLD_AMBIGUOUS_LOW}, {THRESHOLD_PHASE3_JUSTIFIED}) | {'YES' if any(THRESHOLD_AMBIGUOUS_LOW <= f < THRESHOLD_PHASE3_JUSTIFIED for f in routing_best.values()) else 'NO'} |
| Phase 3 not justified | All cities ≤ {THRESHOLD_NOT_JUSTIFIED_LOW} | {'YES' if all(f <= THRESHOLD_NOT_JUSTIFIED_LOW for f in routing_best.values()) else 'NO'} |

Best observed delta_N_frac (post-1985): {max(routing_best.values()):.5f}
({max(routing_best.values()) / PARIS_REF_DELTA_N_FRAC:.1f}x Paris reference of {PARIS_REF_DELTA_N_FRAC:.5f})

---

## 6. Comparison to Pre-Registered Prediction

**Pre-registered prediction:** {PRE_REGISTERED_PREDICTION}

**Assessment:** {pred_assessment}

The prediction specified ≥2 of 4 cities reaching delta_N_frac ≥ 0.030 (10x Paris)
in at least one 5-year window between 1990 and 2020. Results are not adjusted post-hoc —
the threshold was set before implementation.

---

## 7. Data Provenance

- **GHS-BUILT-S:** R2023A, BUILT_S product (not BUILT_H or POP), 100m native resolution.
  Epochs: 1975, 1980, 1985, 1990, 1995, 2000, 2005, 2010, 2015, 2020 (10 native epochs).
- **Binary threshold:** >0.20 built-up fraction (same as Paris Phase 1).
  GHS-BUILT-S values (m² built per 100m cell) divided by 10,000 m² cell area,
  then thresholded at 0.20.
- **Paris stack:** `data/processed/paris_urban_stack.npy`, SHA-256 verified against
  `data/processed/meta.json` before reading.
- **No SAR data used.** This task is GHSL-only.
- **No model training.** Pure data characterisation.
- **XOR computation** counts all changed cells (gains + losses), denominator is total
  grid cells (grid_size²). Pre-existing urban cells are not double-counted — XOR
  naturally excludes cells that are urban in both frames.
- **Seeds:** numpy.random.seed(0) set at top (no stochastic operations in this script).
"""

    with open(out_path, "w", encoding="utf-8") as f:
        f.write(md)
    print(f"  [results.md written] {out_path}")


# ── MAIN ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Task 021 — Fast-City Growth Signal Check"
    )
    parser.add_argument(
        "--ghsl-dir", default=None,
        help="Path to GHS-BUILT-S R2023A raw directory (overrides GHSL_RAW_DIR config)"
    )
    parser.add_argument(
        "--wup-dir", default=None,
        help="Path to GHS-WUP-R2025A built directory (overrides GHS_WUP_BUILT_DIR config)"
    )
    parser.add_argument(
        "--out-dir", default=None,
        help="Output directory (overrides OUT_DIR config)"
    )
    parser.add_argument(
        "--paris-stack", default=None,
        help="Path to paris_urban_stack.npy (overrides PARIS_STACK_PATH config)"
    )
    parser.add_argument(
        "--meta-json", default=None,
        help="Path to meta.json (overrides META_JSON_PATH config)"
    )
    args = parser.parse_args()

    # Resolve paths relative to project root (script lives in scripts/).
    script_dir  = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(script_dir)

    def resolve(cfg_val, arg_val):
        path = arg_val if arg_val is not None else cfg_val
        return path if os.path.isabs(path) else os.path.join(project_root, path)

    ghsl_raw_dir     = resolve(GHSL_RAW_DIR,        args.ghsl_dir)
    ghs_wup_dir      = resolve(GHS_WUP_BUILT_DIR,   args.wup_dir)
    out_dir          = resolve(OUT_DIR,              args.out_dir)
    paris_stack_path = resolve(PARIS_STACK_PATH,     args.paris_stack)
    meta_json_path   = resolve(META_JSON_PATH,       args.meta_json)

    os.makedirs(out_dir, exist_ok=True)
    generated_at = datetime.datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ")

    print(f"\n{'='*70}")
    print("  Task 021 — Fast-City Growth Signal Check")
    print(f"  Generated at: {generated_at}")
    print(f"  GHSL raw dir:       {ghsl_raw_dir}")
    print(f"  GHS-WUP built dir:  {ghs_wup_dir}")
    print(f"  Output dir:         {out_dir}")
    print(f"{'='*70}\n")

    # ── Step 1: Verify Paris stack ────────────────────────────────────────────
    print("[Step 1] Verifying Paris urban stack (SHA-256)...")
    if not os.path.exists(paris_stack_path):
        sys.exit(
            f"ERROR: paris_urban_stack.npy not found at {paris_stack_path}.\n"
            "Run 02_rasters.ipynb to regenerate it."
        )
    if not os.path.exists(meta_json_path):
        sys.exit(
            f"ERROR: meta.json not found at {meta_json_path}.\n"
            "Run 02_rasters.ipynb to regenerate it."
        )
    paris_ref = compute_paris_reference(paris_stack_path, meta_json_path)

    # ── Step 2: Detect data access option ────────────────────────────────────
    print("\n[Step 2] Detecting available GHSL data...")

    # Check Option A: GHS-BUILT-S R2023A global mosaic TIFs.
    ghsl_globe_files = find_ghsl_globe_files(ghsl_raw_dir) if os.path.isdir(ghsl_raw_dir) else []

    # Count how many epochs are covered by Option A files.
    option_a_epochs_found = []
    for year in GHSL_EPOCHS:
        f = find_ghsl_file_for_epoch(ghsl_globe_files, year)
        if f is not None:
            option_a_epochs_found.append(year)

    if len(option_a_epochs_found) == len(GHSL_EPOCHS):
        access_method = "Option A"
        access_detail = (
            f"GHS-BUILT-S R2023A global mosaic TIFs found for all {len(GHSL_EPOCHS)} "
            f"epochs ({GHSL_EPOCHS[0]}–{GHSL_EPOCHS[-1]}) in `{ghsl_raw_dir}`. "
            f"Windowed reads in ESRI:54009, reprojected to EPSG:3035, resampled to "
            f"256×256 @ 100m per city. Binary threshold: >{BINARY_THRESHOLD}. "
            f"This is the preferred option — same pipeline as Paris Phase 1."
        )
        resolution_m    = 100
        data_found_files = ghsl_globe_files
        print(f"  [Option A] All {len(GHSL_EPOCHS)} GHSL epochs found. Proceeding with "
              f"100m extraction.")

    elif len(option_a_epochs_found) > 0:
        print(f"  [Option A] PARTIAL: only {len(option_a_epochs_found)} of "
              f"{len(GHSL_EPOCHS)} epochs found "
              f"({option_a_epochs_found}). Will attempt Option A for available epochs "
              f"and flag missing ones.")
        access_method = "Option A (partial)"
        access_detail = (
            f"GHS-BUILT-S R2023A global mosaic TIFs found for {len(option_a_epochs_found)} "
            f"of {len(GHSL_EPOCHS)} epochs. Missing epochs: "
            f"{[y for y in GHSL_EPOCHS if y not in option_a_epochs_found]}. "
            f"Delta_N_frac computed only for windows where both epochs are available."
        )
        resolution_m    = 100
        data_found_files = ghsl_globe_files

    else:
        # Check Option C: GHS-WUP-R2025A 1km global TIFs.
        print("  [Option A] No GHSL globe files found.")
        print("  [Option C] Checking for GHS-WUP-R2025A 1km global TIFs...")

        wup_files = find_ghs_wup_global_files(ghs_wup_dir) if os.path.isdir(ghs_wup_dir) else []
        wup_epochs_found = []
        for year in GHSL_EPOCHS:
            f = find_ghs_wup_file_for_epoch(wup_files, year)
            if f is not None:
                wup_epochs_found.append(year)

        if len(wup_epochs_found) >= 2:
            access_method = "Option C"
            access_detail = (
                f"GHS-WUP-R2025A 1km built TIFs found for {len(wup_epochs_found)} "
                f"epochs in `{ghs_wup_dir}`. "
                f"Extraction at 1km resolution (64×64 grid per city). "
                f"**Note: resolution is 1km, not 100m.** Relative ratios between cities "
                f"are valid; absolute delta_N_frac values differ from Paris 100m numbers. "
                f"This is the accepted fallback per Task 021 brief."
            )
            resolution_m    = 1000
            data_found_files = wup_files
            print(f"  [Option C] {len(wup_epochs_found)} GHS-WUP epochs found. "
                  f"Proceeding with 1km extraction.")
        else:
            # Neither option available — exit with instructions.
            print("\n" + "="*70)
            print("ERROR: No usable GHSL data found.")
            print("="*70)
            print(
                "\nNeither GHS-BUILT-S R2023A global TIFs (Option A) nor "
                "GHS-WUP-R2025A 1km TIFs (Option C) were found.\n"
            )
            print("To run Option A (preferred, 100m resolution):")
            print(
                "  Download GHS-BUILT-S R2023A global mosaics from:\n"
                "    https://human-settlement.emergency.copernicus.eu/download.php"
                "?ds=builtS\n"
                "  Files needed (one per epoch, 1975–2020):\n"
                "    GHS_BUILT_S_E1975_GLOBE_R2023A_54009_100_V1_0.tif\n"
                "    GHS_BUILT_S_E1980_GLOBE_R2023A_54009_100_V1_0.tif\n"
                "    ... (10 files total)\n"
                f"  Place them in: {ghsl_raw_dir}\n"
            )
            print("To run Option C (fallback, 1km resolution):")
            print(
                "  Download GHS-WUP-R2025A built global rasters from:\n"
                "    https://human-settlement.emergency.copernicus.eu/ghs_wup2025.php\n"
                "  Product: GHS-WUP-BUILT (built-up surface, 1975–2020, 1km)\n"
                "  Files needed: one TIF per epoch (1975, 1980, …, 2020)\n"
                f"  Place them in: {ghs_wup_dir}\n"
            )
            sys.exit(1)

    # ── Step 3: Extract masks and compute delta_N_frac ───────────────────────
    print(f"\n[Step 3] Extracting city masks and computing delta_N_frac ({access_method})...")

    window_pairs = [(GHSL_EPOCHS[i], GHSL_EPOCHS[i+1])
                    for i in range(len(GHSL_EPOCHS) - 1)]

    csv_rows = []

    # Paris reference row (from paris_urban_stack.npy directly).
    csv_rows.append({
        "city":              "Paris",
        "window_start":      2015,
        "window_end":        2020,
        "delta_N_abs":       paris_ref["delta_N_abs"],
        "delta_N_frac":      paris_ref["delta_N_frac"],
        "urban_frac_start":  paris_ref["urban_frac_start"],
        "resolution_m":      100,  # Paris is always 100m
    })

    # Process each city.
    for city, centroid in CITIES.items():
        print(f"\n  Processing {city} (lon={centroid['lon']}, lat={centroid['lat']})...")

        if access_method.startswith("Option A"):
            # Build bounding box in EPSG:3035.
            x_c, y_c = city_centroid_to_frame_crs(
                centroid["lon"], centroid["lat"], FRAME_CRS
            )
            bbox = build_city_bbox(x_c, y_c, GRID_SIZE, CELL_SIZE_M)
            print(f"    EPSG:3035 centroid: ({x_c:.0f}, {y_c:.0f}), "
                  f"bbox: W={bbox[0]:.0f} S={bbox[1]:.0f} E={bbox[2]:.0f} N={bbox[3]:.0f}")

            # Load mask for each epoch.
            epoch_masks = {}
            for year in GHSL_EPOCHS:
                ghsl_path = find_ghsl_file_for_epoch(ghsl_globe_files, year)
                if ghsl_path is None:
                    print(f"    WARNING: No GHSL file for epoch {year} — skipping")
                    continue
                mask = extract_city_mask_from_ghsl(
                    ghsl_path, bbox, FRAME_CRS,
                    GRID_SIZE, CELL_SIZE_M, BINARY_THRESHOLD
                )
                if mask is None:
                    print(f"    WARNING: extraction returned None for {year} — skipping")
                    continue
                urban_count = int(mask.sum())
                urban_frac  = urban_count / TOTAL_CELLS
                epoch_masks[year] = mask
                print(f"    {year}: urban_frac={urban_frac:.4f} ({urban_count} cells)")

            # Assertions.
            assert all(
                np.isin(epoch_masks[y], [0, 1]).all()
                for y in epoch_masks
            ), f"Non-binary values in masks for {city}"

            # Compute delta_N per window.
            for (t0, t1) in window_pairs:
                if t0 not in epoch_masks or t1 not in epoch_masks:
                    print(f"    Skipping {t0}→{t1} (missing epoch)")
                    continue
                delta_N_abs, delta_N_frac, urban_frac_start = compute_delta_n_frac(
                    epoch_masks[t0], epoch_masks[t1]
                )
                ratio = delta_N_frac / PARIS_REF_DELTA_N_FRAC
                print(f"    {t0}→{t1}: delta_N={delta_N_abs}, "
                      f"delta_N_frac={delta_N_frac:.5f} ({ratio:.1f}x Paris)")
                csv_rows.append({
                    "city":              city,
                    "window_start":      t0,
                    "window_end":        t1,
                    "delta_N_abs":       delta_N_abs,
                    "delta_N_frac":      delta_N_frac,
                    "urban_frac_start":  urban_frac_start,
                    "resolution_m":      resolution_m,
                })

        else:
            # Option C: GHS-WUP 1km global rasters.
            wup_grid_size = 64
            wup_cell_m    = 1000
            total_cells_c = wup_grid_size ** 2

            epoch_masks = {}
            for year in GHSL_EPOCHS:
                wup_path = find_ghs_wup_file_for_epoch(wup_files, year)
                if wup_path is None:
                    print(f"    WARNING: No GHS-WUP file for epoch {year} — skipping")
                    continue
                mask, actual_res = extract_city_mask_from_ghs_wup(
                    wup_path, centroid["lon"], centroid["lat"],
                    grid_size=wup_grid_size, cell_size_m=wup_cell_m,
                    frame_crs=FRAME_CRS,
                    binary_threshold=BINARY_THRESHOLD,
                )
                if mask is None:
                    print(f"    WARNING: extraction returned None for {year} — skipping")
                    continue
                urban_count = int(mask.sum())
                urban_frac  = urban_count / total_cells_c
                epoch_masks[year] = mask
                print(f"    {year}: urban_frac={urban_frac:.4f} ({urban_count} cells)")

            # Assertions — same binary-value check as Option A path.
            assert all(
                np.isin(epoch_masks[y], [0, 1]).all()
                for y in epoch_masks
            ), f"Non-binary values in Option C masks for {city}"

            for (t0, t1) in window_pairs:
                if t0 not in epoch_masks or t1 not in epoch_masks:
                    print(f"    Skipping {t0}→{t1} (missing epoch)")
                    continue
                changed      = np.logical_xor(epoch_masks[t0].astype(bool),
                                              epoch_masks[t1].astype(bool))
                delta_N_abs  = int(changed.sum())
                delta_N_frac = delta_N_abs / total_cells_c
                urban_frac   = float(epoch_masks[t0].astype(bool).sum()) / total_cells_c
                ratio = delta_N_frac / PARIS_REF_DELTA_N_FRAC
                print(f"    {t0}→{t1}: delta_N={delta_N_abs}, "
                      f"delta_N_frac={delta_N_frac:.5f} ({ratio:.1f}x Paris) "
                      f"[1km resolution]")
                csv_rows.append({
                    "city":              city,
                    "window_start":      t0,
                    "window_end":        t1,
                    "delta_N_abs":       delta_N_abs,
                    "delta_N_frac":      delta_N_frac,
                    "urban_frac_start":  urban_frac,
                    "resolution_m":      resolution_m,
                })

    # ── Step 4: Routing recommendation ───────────────────────────────────────
    print("\n[Step 4] Computing routing recommendation...")

    # Best delta_N_frac per city over ALL windows (used for summary display).
    city_rows_all = {c: [] for c in CITIES}
    for r in csv_rows:
        if r["city"] in city_rows_all:
            city_rows_all[r["city"]].append(r["delta_N_frac"])

    best_per_city_all = {
        c: max(fracs) if fracs else 0.0
        for c, fracs in city_rows_all.items()
    }

    # Best delta_N_frac per city over POST-1985 windows only (window_start >= 1985).
    # The routing table in the brief specifies "in any post-1985 window" and the
    # pre-registered prediction covers 1990–2020. Pre-1985 windows are excluded to
    # prevent communist-era urbanisation spikes from falsely triggering PHASE 3 JUSTIFIED.
    # The full 9-window table is still reported in results.md.
    city_rows_post1985 = {c: [] for c in CITIES}
    for r in csv_rows:
        if r["city"] in city_rows_post1985 and r["window_start"] >= 1985:
            city_rows_post1985[r["city"]].append(r["delta_N_frac"])

    best_per_city_post1985 = {
        c: max(fracs) if fracs else 0.0
        for c, fracs in city_rows_post1985.items()
    }

    routing_tier, routing_detail = routing_recommendation(
        best_per_city_post1985, PARIS_REF_DELTA_N_FRAC,
        access_method=access_method,
        best_per_city_all=best_per_city_all,
    )
    print(f"\n  ROUTING: {routing_tier}")
    print(f"  {routing_detail}\n")

    # Use all-windows best for summary display in terminal and results.md tables;
    # post-1985 best for the tier decision (already applied above).
    best_per_city = best_per_city_all

    # ── Step 5: Write outputs ─────────────────────────────────────────────────
    print("[Step 5] Writing outputs...")

    csv_path = os.path.join(out_dir, "city_delta_n_frac.csv")
    write_csv(csv_path, csv_rows)

    md_path = os.path.join(out_dir, "results.md")
    write_results_md(
        out_path              = md_path,
        access_method         = access_method,
        access_detail         = access_detail,
        csv_rows              = csv_rows,
        paris_ref             = paris_ref,
        routing_tier          = routing_tier,
        routing_detail        = routing_detail,
        data_found_files      = data_found_files,
        resolution_m          = resolution_m,
        generated_at          = generated_at,
        best_per_city_post1985 = best_per_city_post1985,
    )

    # ── Summary ───────────────────────────────────────────────────────────────
    print(f"\n{'='*70}")
    print("  Task 021 — Fast-City Growth Signal Check: COMPLETE")
    print(f"  Data access method: {access_method}")
    print(f"  Resolution: {resolution_m}m")
    print()
    print("  Best delta_N_frac per city:")
    for city, frac in best_per_city.items():
        ratio = frac / PARIS_REF_DELTA_N_FRAC if PARIS_REF_DELTA_N_FRAC > 0 else float("inf")
        print(f"    {city:12s}: {frac:.5f}  ({ratio:.1f}x Paris)")
    print()
    print(f"  Paris reference: {paris_ref['delta_N_frac']:.5f} "
          f"(delta_N={paris_ref['delta_N_abs']}, 2015→2020)")
    print()
    print(f"  ROUTING TIER: {routing_tier}")
    print()
    print(f"  Outputs:")
    print(f"    {csv_path}")
    print(f"    {md_path}")
    print(f"{'='*70}\n")


if __name__ == "__main__":
    main()
