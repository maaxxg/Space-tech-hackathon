# Task 021 — Fast-City Growth Signal Check: Results

**Generated:** 2026-06-02T20:57:28Z

**Pre-registered prediction (cannot be adjusted post-hoc):**
> At least 2 of the 4 selected cities (Warsaw, Bucharest, Istanbul, Kyiv) will show delta_N_frac >= 0.030 (10x Paris) in at least one 5-year window between 1990 and 2020.

---

## 1. City Selection

All 4 planned cities were used. No substitutions required.

| City | Country | Rationale | Lon (EPSG:4326) | Lat (EPSG:4326) |
|------|---------|-----------|-----------------|-----------------|
| Warsaw | Poland | Fast periurban expansion post-EU accession (2004+) | 21.0122 | 52.2297 |
| Bucharest | Romania | Significant greenfield sprawl post-1989 liberalisation | 26.0963 | 44.4268 |
| Istanbul | Turkey | Rapid metropolitan expansion 1980s–2020; centred on European core (Sultanahmet/Fatih) | 28.9784 | 41.0082 |
| Kyiv | Ukraine | Large city, eastern European periurban growth | 30.5234 | 50.4501 |

Frame specification: 256×256 @ 100m centred on each city centroid, EPSG:3035 working CRS.
Binary threshold: built-up fraction > 0.2 → urban (identical to Paris Phase 1).

---

## 2. Data Access Method

**Method used: Option A**

GHS-BUILT-S R2023A global mosaic TIFs found for all 10 epochs (1975–2020) in `C:\Users\darkb\downloads\Space-tech-hackathon\data/raw/ghsl`. Windowed reads in ESRI:54009, reprojected to EPSG:3035, resampled to 256×256 @ 100m per city. Binary threshold: >0.2. This is the preferred option — same pipeline as Paris Phase 1.

**Resolution note:** 100m (GHS-BUILT-S R2023A native resolution, same as Paris Phase 1)

**Files found:**
  - `C:\Users\darkb\downloads\Space-tech-hackathon\data/raw/ghsl\GHS_BUILT_S_E1975_GLOBE_R2023A_54009_100_V1_0.tif`
  - `C:\Users\darkb\downloads\Space-tech-hackathon\data/raw/ghsl\GHS_BUILT_S_E1980_GLOBE_R2023A_54009_100_V1_0.tif`
  - `C:\Users\darkb\downloads\Space-tech-hackathon\data/raw/ghsl\GHS_BUILT_S_E1985_GLOBE_R2023A_54009_100_V1_0.tif`
  - `C:\Users\darkb\downloads\Space-tech-hackathon\data/raw/ghsl\GHS_BUILT_S_E1990_GLOBE_R2023A_54009_100_V1_0.tif`
  - `C:\Users\darkb\downloads\Space-tech-hackathon\data/raw/ghsl\GHS_BUILT_S_E1995_GLOBE_R2023A_54009_100_V1_0.tif`
  - `C:\Users\darkb\downloads\Space-tech-hackathon\data/raw/ghsl\GHS_BUILT_S_E2000_GLOBE_R2023A_54009_100_V1_0.tif`
  - `C:\Users\darkb\downloads\Space-tech-hackathon\data/raw/ghsl\GHS_BUILT_S_E2005_GLOBE_R2023A_54009_100_V1_0.tif`
  - `C:\Users\darkb\downloads\Space-tech-hackathon\data/raw/ghsl\GHS_BUILT_S_E2010_GLOBE_R2023A_54009_100_V1_0.tif`
  - `C:\Users\darkb\downloads\Space-tech-hackathon\data/raw/ghsl\GHS_BUILT_S_E2015_GLOBE_R2023A_54009_100_V1_0.tif`
  - `C:\Users\darkb\downloads\Space-tech-hackathon\data/raw/ghsl\GHS_BUILT_S_E2020_GLOBE_R2023A_54009_100_V1_0.tif`
  - `C:\Users\darkb\downloads\Space-tech-hackathon\data/raw/ghsl\GHS_BUILT_S_E2025_GLOBE_R2023A_54009_100_V1_0.tif`

**Paris reference:** SHA-256 verified against `data/processed/meta.json` before reading.

---

## 3. Full delta_N_frac Table (all 9 windows × 4 cities)

Paris 2015→2020 row is the reference baseline (computed from `paris_urban_stack.npy`
indices 40 and 45, SHA-256 verified).

**Method:** delta_N_frac[t] = count(mask[t] XOR mask[t-5]) / (grid_size²)
XOR counts cells that changed in either direction (gain or loss of urban coverage).
This is identical to the XOR method used in Tasks 018, 019, and 020.
"Already urban" cells are not counted in delta_N — XOR naturally excludes them.

| City | Window | delta_N_abs | delta_N_frac | urban_frac_start | vs Paris (0.00290) |
|------|--------|-------------|-------------|------------------|----|
| **Paris (reference)** | 2015→2020 | 198 | 0.00302 | 0.7498 | 1.0x |
| Warsaw | 1975→1980 | 1107 | 0.01689 | 0.1816 | 5.8x |
| Warsaw | 1980→1985 | 1197 | 0.01826 | 0.1985 | 6.3x |
| Warsaw | 1985→1990 | 1283 | 0.01958 | 0.2168 | 6.7x |
| Warsaw | 1990→1995 | 1918 | 0.02927 | 0.2363 | 10.1x |
| Warsaw | 1995→2000 | 2165 | 0.03304 | 0.2656 | 11.4x |
| Warsaw | 2000→2005 | 1181 | 0.01802 | 0.2986 | 6.2x |
| Warsaw | 2005→2010 | 1632 | 0.02490 | 0.3167 | 8.6x |
| Warsaw | 2010→2015 | 1593 | 0.02431 | 0.3416 | 8.4x |
| Warsaw | 2015→2020 | 1264 | 0.01929 | 0.3659 | 6.6x |
| Bucharest | 1975→1980 | 740 | 0.01129 | 0.1807 | 3.9x |
| Bucharest | 1980→1985 | 748 | 0.01141 | 0.1920 | 3.9x |
| Bucharest | 1985→1990 | 670 | 0.01022 | 0.2034 | 3.5x |
| Bucharest | 1990→1995 | 1100 | 0.01678 | 0.2137 | 5.8x |
| Bucharest | 1995→2000 | 1130 | 0.01724 | 0.2304 | 5.9x |
| Bucharest | 2000→2005 | 1209 | 0.01845 | 0.2477 | 6.3x |
| Bucharest | 2005→2010 | 2188 | 0.03339 | 0.2661 | 11.5x |
| Bucharest | 2010→2015 | 2160 | 0.03296 | 0.2995 | 11.3x |
| Bucharest | 2015→2020 | 1674 | 0.02554 | 0.3325 | 8.8x |
| Istanbul | 1975→1980 | 211 | 0.00322 | 0.3125 | 1.1x |
| Istanbul | 1980→1985 | 258 | 0.00394 | 0.3157 | 1.4x |
| Istanbul | 1985→1990 | 306 | 0.00467 | 0.3197 | 1.6x |
| Istanbul | 1990→1995 | 669 | 0.01021 | 0.3243 | 3.5x |
| Istanbul | 1995→2000 | 714 | 0.01089 | 0.3345 | 3.7x |
| Istanbul | 2000→2005 | 258 | 0.00394 | 0.3454 | 1.4x |
| Istanbul | 2005→2010 | 309 | 0.00471 | 0.3494 | 1.6x |
| Istanbul | 2010→2015 | 321 | 0.00490 | 0.3541 | 1.7x |
| Istanbul | 2015→2020 | 314 | 0.00479 | 0.3590 | 1.6x |
| Kyiv | 1975→1980 | 1147 | 0.01750 | 0.1680 | 6.0x |
| Kyiv | 1980→1985 | 1149 | 0.01753 | 0.1855 | 6.0x |
| Kyiv | 1985→1990 | 1108 | 0.01691 | 0.2030 | 5.8x |
| Kyiv | 1990→1995 | 1799 | 0.02745 | 0.2200 | 9.4x |
| Kyiv | 1995→2000 | 2297 | 0.03505 | 0.2474 | 12.1x |
| Kyiv | 2000→2005 | 699 | 0.01067 | 0.2825 | 3.7x |
| Kyiv | 2005→2010 | 1155 | 0.01762 | 0.2931 | 6.1x |
| Kyiv | 2010→2015 | 1321 | 0.02016 | 0.3107 | 6.9x |
| Kyiv | 2015→2020 | 1448 | 0.02209 | 0.3309 | 7.6x |

---

## 4. Best-Window Summary Per City

| City | Best window | delta_N_abs | delta_N_frac | vs Paris (1.0× = 0.00290) |
|------|------------|-------------|--------------|---------------------------|
| Warsaw | 1995→2000 | 2165 | 0.03304 | 11.4x |
| Bucharest | 2005→2010 | 2188 | 0.03339 | 11.5x |
| Istanbul | 1995→2000 | 714 | 0.01089 | 3.7x |
| Kyiv | 1995→2000 | 2297 | 0.03505 | 12.1x |

Paris reference: delta_N_abs ≈ 198 (0.00302)
for 2015→2020, from paris_urban_stack.npy (SHA-256 verified).
(Task 019 Fold A=183, Fold B=198; stack-computed value may differ slightly due to
the stack including interpolated frames; the stack-derived value is the canonical one.)

---

## 5. Routing Recommendation

**Tier: PHASE 3 JUSTIFIED**

Routing based on post-1985 windows only (pre-1985 pre-transition windows are reported in the table but excluded from the routing decision). Phase 3 multi-city pretraining is justified: 3 cities (Warsaw, Bucharest, Kyiv) show delta_N_frac >= 0.03 (>= 10x Paris) in at least one post-1985 window. This gives the model an order-of-magnitude more spatial growth signal than Paris alone. Proceed to Phase 3 scope discussion with empirical evidence.

*Note: outcome table uses post-1985 windows only (window_start ≥ 1985), consistent
with the routing tier. Pre-1985 windows are in the full table above.*

| Outcome | Condition | Status |
|---------|-----------|--------|
| Phase 3 justified | ≥2 cities at delta_N_frac ≥ 0.03 (10x Paris) | YES |
| Ambiguous | Any city at delta_N_frac ∈ [0.015, 0.03) | NO |
| Phase 3 not justified | All cities ≤ 0.009 | NO |

Best observed delta_N_frac (post-1985): 0.03505
(12.1x Paris reference of 0.00291)

---

## 6. Comparison to Pre-Registered Prediction

**Pre-registered prediction:** At least 2 of the 4 selected cities (Warsaw, Bucharest, Istanbul, Kyiv) will show delta_N_frac >= 0.030 (10x Paris) in at least one 5-year window between 1990 and 2020.

**Assessment:** **CONFIRMED**. 3 of 4 cities reached delta_N_frac >= 0.03 in a post-1985 window (met the >=2 threshold). Cities above threshold: Warsaw, Bucharest, Kyiv.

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
