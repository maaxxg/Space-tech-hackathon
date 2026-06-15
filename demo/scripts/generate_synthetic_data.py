#!/usr/bin/env python3
"""
Synthetic growth-probability generator for the Paris urban-expansion DEMO.

THIS IS NOT MODEL OUTPUT. It fabricates plausible-but-fake urban growth
probability fields so a stakeholder/buyer can see what the finished
interactive product will look like before the real ML pipeline is trained.

The fabricated physics:
  - An anisotropic radial growth front emanates from the Paris core
    (lon 2.3522, lat 48.8566), biased toward real corridor directions
    (La Defense / west, Saclay / south-west, Marne-la-Vallee / east).
  - A urbanisation "potential" field grows monotonic-ish over time with a
    logistic saturation envelope, plus spatially-correlated noise so the
    front looks organic, not like a clean circle.
  - Three "views" of the same fabricated truth are emitted to imitate three
    sensor/methodology lenses:
        ghsl : our 100m forecast       -> full-resolution field
        sar  : Sentinel-1 observation  -> coarser + speckle, decorrelated
        wup  : GHS-WUP-R2025A at 1km    -> heavily block-averaged (1km cells)
  - Years 1975..2100 at 5-year steps. Pivot at 2025: <=2025 = "observed"
    (history), >2025 = "extrapolated" (forecast). The frontend styles them
    differently; the data itself just carries an `observed` flag per frame.

Output: ../assets/synthetic_growth.json  (baked, self-contained, no Python
needed at view time).

Reproducible: fixed RNG seed. Re-run to regenerate the identical asset.

Usage:
    python3 generate_synthetic_data.py
"""

import json
import math
import os
import random

# ----------------------------------------------------------------------------
# Config
# ----------------------------------------------------------------------------
SEED = 20260615
GRID = 96                      # native (GHSL-view) grid resolution, GRID x GRID
YEAR_START = 1975
YEAR_END = 2100
YEAR_STEP = 5
PIVOT_YEAR = 2025             # <= pivot = observed history; > pivot = forecast

# Geographic frame — matches the existing project UI (ui/index.html) so the
# demo sits in the same Paris bounding box.
BOUNDS = {                    # [lat, lon]
    "sw": [48.750, 2.180],
    "ne": [49.010, 2.580],
}
CORE_LON = 2.3522
CORE_LAT = 48.8566

# Inter-sensor agreement factoid surfaced in the CLAUDE.md narrative.
SAR_GHSL_IOU = 0.316

random.seed(SEED)

# ----------------------------------------------------------------------------
# Deterministic value-noise field (no numpy dependency — pure stdlib)
# ----------------------------------------------------------------------------
def _hash(ix, iy, salt):
    h = (ix * 374761393 + iy * 668265263 + salt * 2147483647) & 0xFFFFFFFF
    h = (h ^ (h >> 13)) * 1274126177 & 0xFFFFFFFF
    h ^= h >> 16
    return (h & 0xFFFFFFFF) / 0xFFFFFFFF


def _smooth(t):
    return t * t * (3 - 2 * t)


def value_noise(x, y, freq, salt):
    """Smooth value noise in [0,1] at (x,y) in grid coords."""
    gx, gy = x * freq, y * freq
    x0, y0 = math.floor(gx), math.floor(gy)
    fx, fy = _smooth(gx - x0), _smooth(gy - y0)
    v00 = _hash(x0, y0, salt)
    v10 = _hash(x0 + 1, y0, salt)
    v01 = _hash(x0, y0 + 1, salt)
    v11 = _hash(x0 + 1, y0 + 1, salt)
    a = v00 + (v10 - v00) * fx
    b = v01 + (v11 - v01) * fx
    return a + (b - a) * fy


def fbm(x, y, salt, freq0=0.05):
    """Fractal noise — a few octaves of value noise."""
    total, amp, freq, norm = 0.0, 1.0, freq0, 0.0
    for o in range(4):
        total += amp * value_noise(x, y, freq, salt + o * 17)
        norm += amp
        amp *= 0.5
        freq *= 2.0
    return total / norm


# ----------------------------------------------------------------------------
# Directional anisotropy — bias the growth front toward real corridors.
# Angles in degrees, 0 = east, 90 = north (standard math convention).
# ----------------------------------------------------------------------------
CORRIDORS = [
    # (angle_deg, weight, angular_width_deg)
    (180.0, 1.00, 55),   # west  -> La Defense / Nanterre
    (210.0, 0.85, 45),   # south-west -> Saclay / Versailles plateau
    (0.0,   0.70, 50),   # east  -> Marne-la-Vallee
    (300.0, 0.55, 40),   # south-east -> Creteil / Orly
    (90.0,  0.45, 60),   # north -> Roissy axis (weaker, airport-constrained)
]


def directional_gain(angle_deg):
    """Anisotropy multiplier in ~[0.55, 1.6] for a given bearing."""
    g = 0.6
    for (ca, w, width) in CORRIDORS:
        d = abs((angle_deg - ca + 180) % 360 - 180)
        g += w * math.exp(-(d * d) / (2 * width * width))
    return g


# Core position in grid coords.
LAT_R = BOUNDS["ne"][0] - BOUNDS["sw"][0]
LON_R = BOUNDS["ne"][1] - BOUNDS["sw"][1]
CORE_GX = (CORE_LON - BOUNDS["sw"][1]) / LON_R * (GRID - 1)
CORE_GY = (BOUNDS["ne"][0] - CORE_LAT) / LAT_R * (GRID - 1)  # row 0 = north


def logistic(t, k, t0):
    return 1.0 / (1.0 + math.exp(-k * (t - t0)))


# ----------------------------------------------------------------------------
# Build the per-year probability field on the native grid.
# ----------------------------------------------------------------------------
def build_field(year):
    """Return GRID*GRID list of growth-probability values in [0,1]."""
    # Normalised time 0..1 across the full span.
    t = (year - YEAR_START) / (YEAR_END - YEAR_START)

    # Growth-front radius (in grid cells) expands with a logistic envelope.
    # Midpoint placed late (t0=0.62 ~ year 2053) with a gentle slope so the
    # front keeps visibly advancing through the whole 1975..2100 span and only
    # approaches saturation near the very end — no early flat-lining.
    max_radius = GRID * 0.74
    radius = max_radius * logistic(t, 4.4, 0.62)
    # Small extra push in the forecast era so the trend reads as "continuing".
    if year > PIVOT_YEAR:
        radius *= 1.0 + 0.06 * ((year - PIVOT_YEAR) / (YEAR_END - PIVOT_YEAR))

    front_soft = 4.5 + 6.5 * t      # softer (blurrier) front later = uncertainty

    field = []
    for row in range(GRID):
        for col in range(GRID):
            dx = col - CORE_GX
            dy = -(row - CORE_GY)   # flip so +y = north
            dist = math.hypot(dx, dy)
            angle = math.degrees(math.atan2(dy, dx)) % 360

            eff_radius = radius * directional_gain(angle)

            # Logistic radial falloff: ~1 inside the front, ~0 outside.
            p = 1.0 / (1.0 + math.exp((dist - eff_radius) / front_soft))

            # Dense, near-certain historic core.
            core_p = math.exp(-(dist * dist) / (2 * (GRID * 0.12) ** 2))
            p = max(p, core_p * min(1.0, 0.5 + 1.0 * t))

            # Organic texture: spatially-correlated noise modulates the front.
            n = fbm(col, row, salt=11)
            p *= 0.80 + 0.38 * n
            # Seine / non-buildable gap: faint diagonal low-prob band.
            seine = abs((col - row * 0.35) - GRID * 0.55)
            p *= 0.82 + 0.18 * _smooth(min(1.0, seine / (GRID * 0.10)))

            field.append(max(0.0, min(1.0, p)))
    return field


# ----------------------------------------------------------------------------
# Sensor-view transforms — three fabricated lenses on the same truth.
# ----------------------------------------------------------------------------
def downsample(field, factor):
    """Block-average the GRID field to GRID/factor, return (coarse, n)."""
    n = GRID // factor
    out = [0.0] * (n * n)
    for r in range(n):
        for c in range(n):
            s = cnt = 0
            for dr in range(factor):
                for dc in range(factor):
                    s += field[(r * factor + dr) * GRID + (c * factor + dc)]
                    cnt += 1
            out[r * n + c] = s / cnt
    return out, n


def make_sar_view(field):
    """Coarser + heavily speckled + spatially decorrelated, to read as a
    genuinely different sensor. The SAR R-channel-threshold methodology
    disagrees substantially with the GHSL optical methodology by construction
    (the project's ~0.316 inter-sensor IoU factoid) — so this view deliberately
    diverges: strong multiplicative speckle, a displaced/decorrelated footprint,
    and a hard threshold that drops and adds patches relative to the GHSL view."""
    coarse, n = downsample(field, 3)
    out = []
    for r in range(n):
        for c in range(n):
            v = coarse[r * n + c]
            # Strong multiplicative speckle (SAR signature).
            speckle = 0.25 + 1.55 * fbm(c * 3 + 40, r * 3 + 40, salt=777, freq0=0.13)
            # Additive decorrelating field — invents urban where GHSL sees none
            # and erases some GHSL urban, mimicking a different "definition".
            decor = fbm(c * 3 - 25, r * 3 - 25, salt=999, freq0=0.10) - 0.5
            v = v * speckle + 0.55 * decor
            # Hard-ish R-channel threshold feel: push toward 0/1.
            v = 1.0 / (1.0 + math.exp(-9.0 * (v - 0.58)))
            out.append(max(0.0, min(1.0, v)))
    return {"grid": n, "values": _quantize(out)}


def make_wup_view(field):
    """Heavily block-averaged to imitate GHS-WUP-R2025A 1km blocky cells."""
    coarse, n = downsample(field, 8)      # big blocky cells = 1km look
    out = []
    for r in range(n):
        for c in range(n):
            v = coarse[r * n + c]
            v = math.pow(v, 1.12)         # slightly tighter than our forecast
            out.append(max(0.0, min(1.0, v)))
    return {"grid": n, "values": _quantize(out)}


def _quantize(values):
    """8-bit quantise to keep the JSON asset compact."""
    return [round(v * 255) for v in values]


# ----------------------------------------------------------------------------
# Aggregate trajectory (urban area added per window) — for the chart strip.
# ----------------------------------------------------------------------------
def urban_area_fraction(field, thr=0.5):
    return sum(1 for v in field if v >= thr) / len(field)


def iou_between(view_a_vals, grid_a, field):
    """IoU of a coarse view (thresholded) vs the GHSL field block-max'd to the
    same grid. Used only to report the demo's own inter-view agreement."""
    fac = GRID // grid_a
    A = set()
    B = set()
    for r in range(grid_a):
        for c in range(grid_a):
            m = max(field[(r * fac + dr) * GRID + (c * fac + dc)]
                    for dr in range(fac) for dc in range(fac))
            if m >= 0.5:
                A.add(r * grid_a + c)
            if view_a_vals[r * grid_a + c] >= 128:
                B.add(r * grid_a + c)
    if not (A | B):
        return 1.0
    return len(A & B) / len(A | B)


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def main():
    years = list(range(YEAR_START, YEAR_END + 1, YEAR_STEP))
    frames = []
    prev_area = None
    for y in years:
        field = build_field(y)
        ghsl = {"grid": GRID, "values": _quantize(field)}
        sar = make_sar_view(field)
        wup = make_wup_view(field)
        area = urban_area_fraction(field)
        added = 0.0 if prev_area is None else max(0.0, area - prev_area)
        prev_area = area
        frames.append({
            "year": y,
            "observed": y <= PIVOT_YEAR,
            "area_fraction": round(area, 4),
            "area_added_fraction": round(added, 4),
            "ghsl": ghsl,
            "sar": sar,
            "wup": wup,
        })

    payload = {
        "_disclaimer": (
            "SYNTHETIC DEMO DATA. Fabricated by generate_synthetic_data.py. "
            "NOT the output of the real ML pipeline. Illustrative only."
        ),
        "meta": {
            "seed": SEED,
            "generator": "demo/scripts/generate_synthetic_data.py",
            "native_grid": GRID,
            "year_start": YEAR_START,
            "year_end": YEAR_END,
            "year_step": YEAR_STEP,
            "pivot_year": PIVOT_YEAR,
            "bounds": BOUNDS,
            "core_lonlat": [CORE_LON, CORE_LAT],
            "sar_ghsl_iou_factoid": SAR_GHSL_IOU,
            "sar_ghsl_iou_note": "0.316 is the REAL-DATA inter-sensor coefficient (GHSL vs Sentinel-1) from the project; it is a displayed factoid, not a measurement on this synthetic data.",
            "value_encoding": "uint8 0..255 == probability 0..1",
            "views": {
                "ghsl": "Our 100m GHSL-methodology forecast (synthetic).",
                "sar": "Sentinel-1 SAR observation, coarser/speckled (synthetic).",
                "wup": "GHS-WUP-R2025A 1km comparator, blocky (synthetic).",
            },
        },
        "frames": frames,
    }

    out_dir = os.path.join(os.path.dirname(__file__), "..", "assets")
    out_dir = os.path.abspath(out_dir)
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "synthetic_growth.json")
    with open(out_path, "w") as f:
        json.dump(payload, f, separators=(",", ":"))

    size_kb = os.path.getsize(out_path) / 1024
    print(f"Wrote {out_path} ({size_kb:.1f} KB)")
    print(f"  {len(frames)} frames, years {years[0]}..{years[-1]} step {YEAR_STEP}")
    print(f"  native grid {GRID}x{GRID}, sar {frames[0]['sar']['grid']}^2, "
          f"wup {frames[0]['wup']['grid']}^2")


if __name__ == "__main__":
    main()
