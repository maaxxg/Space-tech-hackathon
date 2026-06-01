# Task 021 — Fast-City Growth Signal Check

**Phase:** 2.5b diagnostic descent (pre-scope-conversation)
**Effort:** ~1 day
**Gates:** Determines whether Phase 3 (multi-city spatial forecasting) is worth 1–2 weeks of engineering
**Dependencies:** None — pure data analysis on existing GHSL, no model training

---

## Motivation

Task 020 proved that **single-city Paris spatial forecasting is dead at all resolutions** (1km cross-fold mean delta_IoU = 0.0000 for all architectures). The Task 020 routing rule fired Step 2b (aggregate-area). However, Task 020 tested Paris only.

The root cause of the Paris failure is **signal sparsity**: ~183–198 cells changed per 5-year window out of 65,536 (delta_N_frac ≈ 0.003). Mature Paris is a densifying city, not an expanding one. This sparsity is a Paris-specific property, not a universal fact about urban forecasting.

Fast-growing cities — particularly post-1990 Eastern European cities and Turkish metropolises — may have 10–50× Paris's growth signal per window. If they do, the correct path is Phase 3 multi-city pretraining where Paris learns spatial patterns from cities that actually expand, then fine-tunes on local Paris data. If they show the same sparsity, spatial forecasting is dead everywhere and Phase 3 is ruled out.

**This diagnostic costs ~1 day. Phase 3 costs 1–2 weeks. Running this first is the right discipline.**

---

## Pre-Registered Prediction

*(Written before implementation. Cannot be adjusted post-hoc.)*

Post-1990 Eastern European cities (Warsaw, Bucharest) and Istanbul underwent significant greenfield expansion after political/economic transition. GHS-BUILT-S R2023A natively captures this — it is not extrapolated or synthetic, it is a real GHSL observation.

**Prediction:** At least 2 of the 4 selected cities will show delta_N_frac ≥ 0.03 (10× Paris) in at least one 5-year window between 1990 and 2020.

**Learnability rationale for the 0.030 threshold:** 10× Paris = ~1,800 changed cells per window, still only 2.7% of the 256×256 grid. This is a reasonable estimate of the learnability floor, not a known one — there is no established minimum changed-cell count for a spatial model to learn growth patterns. The threshold is chosen because (a) it gives the model an order-of-magnitude more signal than Paris, which is the qualitative claim being tested, and (b) it is conservative: if even 10× Paris is marginal, 3× or 5× is almost certainly not enough. The true floor depends on spatial clustering, model architecture, and training set size — none of which are known ahead of Phase 3. Results in the 5×–9× range (delta_N_frac ≈ 0.015–0.027) are genuinely ambiguous and must be reasoned about on their merits, not auto-routed.

If the empirical result contradicts this prediction (all 4 cities show delta_N_frac ≤ 0.006, i.e., ≤ 2× Paris), that is a finding that forecloses Phase 3 with high confidence — document it explicitly rather than explaining it away.

---

## Scope

**Input:** GHS-BUILT-S R2023A native epochs (1975, 1980, …, 2020) for 4 cities, extracted to 256×256 @ 100m grids in their native CRS. Same pipeline as Paris Phase 1 (reproject + resample + binary threshold at 0.20).

**No model training.** This is a data characterisation task.

**No static priors.** Only the binary urban masks are needed for delta_N_frac computation.

---

## City Selection

Pick **4 cities** from the following candidates, chosen to represent different growth regimes:

| City | Country | Rationale |
|------|---------|-----------|
| Warsaw | Poland | Fast periurban expansion post-EU accession (2004+) |
| Bucharest | Romania | Significant greenfield sprawl post-1989 liberalisation |
| Istanbul | Turkey | Rapid metropolitan expansion, 1980s–2020 |
| Kyiv | Ukraine | Large city, eastern European periurban growth |

If any city has incomplete GHSL coverage (missing native epoch due to geographic tiling), substitute with Krakow, Sofia, or Łódź.

Document the final selection and any substitutions.

---

## Method

### Step 1: Frame extraction per city

For each city, define a 256×256 @ ~100m bounding box centred on the historical city centroid (from a lookup table — see below). Use EPSG:3035 (ETRS89-LAEA) as the working CRS for Eastern European cities; this is GHS-BUILT-S's projected CRS and avoids an extra reprojection step.

City centroids (approximate, EPSG:4326 lon/lat):

| City | Lon | Lat |
|------|-----|-----|
| Warsaw | 21.0122 | 52.2297 |
| Bucharest | 26.0963 | 44.4268 |
| Istanbul | 28.9784 | 41.0082 |
| Kyiv | 30.5234 | 50.4501 |

For Istanbul, note the city straddles two continents; centre on the European core (Sultanahmet / Fatih).

### Step 2: Binary mask construction

Same pipeline as Paris Phase 1:
- Load GHS-BUILT-S R2023A (BUILT_S_E{year}_GLOBE_R2023A_54009_100) for each relevant GHSL epoch (1975, 1980, …, 2020 = 10 epochs)
- Reproject to city working CRS (EPSG:3035 or EPSG:4326 → EPSG:3035)
- Resample (bilinear) to 256×256 @ 100m centred on city centroid
- Threshold at >20% built-up (same as Paris)
- No interpolation of intermediate years needed — this task only needs native GHSL epochs

### Step 3: delta_N_frac per 5-year window

For each city, compute:
```
delta_N_frac[t] = count(mask[t] XOR mask[t-5]) / (256 * 256)
```

for each consecutive native-epoch pair:
- 1975→1980, 1980→1985, …, 2015→2020 (9 windows per city)

Also compute:
- `urban_frac[t]` = fraction of cells that are urban at each epoch (characterises maturity)
- `delta_N_abs[t]` = absolute count of changed cells

### Step 4: Comparison table

Report as a table with Paris as the reference:

| City | Window | delta_N_frac | delta_N_abs | urban_frac_start | vs Paris (Fold A/B mean 0.00290) |
|------|---------|-------------|-------------|-----------------|----------------------------------|
| Paris | 2015→2020 | 0.00290 | 190 | … | 1.0× |
| Warsaw | [best window] | … | … | … | [ratio] |
| … | … | … | … | … | … |

Report the **best-window** (highest delta_N_frac) for each city, plus the Paris 2015→2020 window as the reference baseline. Also report the full 9-window time series for each city to show whether growth peaked pre- or post-1990.

---

## GHSL Data Access

GHS-BUILT-S R2023A is published as global mosaics. Two strategies depending on what is already downloaded:

**Option A (preferred if global files are available):** The Paris Phase 1 download may have pulled the global GHSL mosaic files. Check `data/raw/ghsl/` for files with `GLOBE` in the name. If present, extract city patches using rasterio windowed reads — no new download needed.

**Option B (if only Paris-region tiles are present):** Download the relevant GHSL tiles for each city. The GHSL portal at `human-settlement.emergency.copernicus.eu` provides tiled downloads. Each native epoch is a separate download; the 10 epochs × 4 cities may require ~40 tile downloads of ~50–200 MB each depending on tile size. Budget ~2–4 GB total. Document download date per city in the output.

**Option C (fallback, ~1 day less effort):** Use GHS-WUP-R2025A `crisp_built.npy` at 1km. This data is already downloaded for Paris; if the global 1km file is available, extract city patches at 1km resolution. The delta_N_frac comparison is still valid at 1km — the scale changes but the relative ratio between cities is preserved. This option is acceptable if GHSL tile downloads are not feasible within the time budget; note explicitly in results that comparison is at 1km not 100m.

---

## Acceptance Criteria

A completed task produces:
1. `runs/phase-2-5b-fastcity/results.md` containing:
   - City selection table (which 4 cities, why, any substitutions)
   - Data access method used (Option A/B/C)
   - delta_N_frac table — all 9 windows × 4 cities, plus Paris 2015→2020 reference
   - "Best window" summary — each city's peak delta_N_frac and the year range
   - Ratio vs Paris for each city's best window
   - Comparison to pre-registered prediction (did ≥2 cities hit 0.030+?)
   - **Routing recommendation** written in plain English: "Phase 3 is justified / Phase 3 is not justified — reason"
2. `runs/phase-2-5b-fastcity/city_delta_n_frac.csv` — machine-readable table of all city/window data
3. No model artefacts — this is a data characterisation task

### Routing threshold

**0.030 is a reasonable estimate, not a hard line.** The architect evaluates results in the 5×–9× range (delta_N_frac ≈ 0.015–0.027) on their merits. Report the exact numbers and let the reasoning be transparent — do not round results up to the nearest tier.

| Outcome | Condition | Next step |
|---------|-----------|-----------|
| Phase 3 justified | ≥2 cities show delta_N_frac ≥ 0.030 (10× Paris) in any post-1985 window | Proceed to Phase 3 scope discussion with empirical evidence |
| Ambiguous — architect decides | Any city shows delta_N_frac ∈ [0.015, 0.030), or ≥2 cities in [0.009, 0.015) | Report the exact values. Architect reasons: is the signal plausibly an order-of-magnitude above Paris after accounting for city size and extent? Is there a spatial clustering argument? Would a 3-epoch warm-start on a high-signal city before Paris fine-tune be worth the engineering cost? A 5–6× result (~900–1100 cells) with good spatial clustering may justify a limited Phase 3 experiment even if it doesn't hit 0.030. |
| Phase 3 not justified | All cities show delta_N_frac ≤ 0.009 (≤ 3× Paris) in all windows | Multi-city spatial forecasting ruled out; Phase 3b (aggregate-area) confirmed as the path |

---

## What NOT to do

- Do not train any model. This is signal characterisation only.
- Do not attempt full multi-city pipeline engineering (multi-CRS grids, static priors, feature matrices). The only artefacts needed are binary masks for the native 10 GHSL epochs.
- Do not cherry-pick the best window post-hoc to confirm the prediction. The pre-registered prediction specifies ≥2 cities at ≥0.030 — this is the pass/fail criterion.
- Do not include SAR data. This task is GHSL-only, same as Tasks 018/019/020.

---

## Parallelisable with

Task 022 (continuous-target check) — both are independent diagnostics. They can run in parallel and should complete before the scope conversation.

---

## Review requirements

ml-reviewer: confirm the delta_N_frac computation is identical to Task 020's method (XOR of binary masks, count of True cells, divide by total cells). Confirm the pre-registered prediction was not updated post-implementation.

data-validator: confirm GHSL source files are the correct product (BUILT_S, not BUILT_H or POP), correct release (R2023A), correct threshold (0.20), correct epoch list (10 native epochs, 1975–2020). Confirm city centroids are documented. Confirm "already urban" cells are not counted in delta_N (XOR naturally handles this).
