# Task 023 — Multi-City GHSL Corpus Build (data only, no training)

**Phase:** 3 — Multi-city pretraining
**Effort:** ~2–3 days. Pure data plumbing; no model training.
**Gates:** Produces the pretraining corpus consumed by Task 024. No decision gate of its own — but Task 024's learnability check is meaningless if the corpus is wrong, so data-validator sign-off is load-bearing here.
**Dependencies:** Task 021 (PASSED — Warsaw 11.4×, Bucharest 11.5×, Kyiv 12.1× over Paris growth signal; Phase 3 empirically justified). Reuses `scripts/task021_fast_city_signal.py` extraction code and the Task 003 frame conventions.

---

## Goal

Build a multi-city GHSL binary-mask corpus for spatial-growth pretraining: 30–50 European cities, each on its own 256×256 @ 100m grid centred on the historical core, 11 native GHSL epochs (1975–2025) per city, binary-thresholded at >0.20 built-up fraction. Reserve a fixed held-out transfer set of **6 cities (5 high-signal post-communist + 1 low-signal Western)** for transfer evaluation in Tasks 024/025. This task produces **data artefacts and a corpus manifest only** — it does not train anything.

## Background

Task 020 proved single-city Paris spatial forecasting is dead at all resolutions (Paris adds ~190 changed cells per 5-year window, 0.3% of the grid — below the learnability floor). Task 021 confirmed the failure is Paris-specific, not universal: Warsaw, Bucharest and Kyiv each show ~10–12× Paris's per-window growth signal in their peak post-1985 windows (delta_N_frac ≈ 0.033–0.035). Phase 3's thesis is that a model can learn spatial growth patterns from cities that actually expand, then transfer/fine-tune to Paris. This task assembles the corpus that thesis requires.

Per CLAUDE.md and the required design constraints: **post-communist / rapidly-developing cities carry the learnable signal and dominate the pretraining set; mature Western European cities (Paris, Vienna, Amsterdam) are low-signal and are reserved as fine-tune targets, not primary pretraining signal.** Istanbul (3.7× in Task 021, densification-dominated) is a borderline case — include it in pretraining but tag it low-signal in the manifest.

**Held-out set revision (architect, 2026-06-03).** The held-out transfer set is now **6 cities, split by signal regime**: 5 high-signal post-communist cities (Sofia, Bratislava, Kraków, Vilnius, **Wrocław**) plus 1 low-signal Western city (**Lyon**). Two changes from the prior design:
1. **Kharkiv removed.** Wartime destruction since 2022 creates an uninterpretable confound — a poor transfer number could be model limitation or city anomaly — and is a defensibility risk in buyer-facing evaluation. Replaced with **Wrocław** (Poland, strong post-1990 growth, already a candidate in the pretraining list, no confound).
2. **Lyon added as a low-signal Western holdout.** The deployment target (Paris) is low-signal; the old held-out set was all high-signal Eastern European cities and tested only "transfer to cities like training," not "transfer to a low-signal city like the actual target." Lyon is the French peer to Paris and the most defensible low-signal stand-in. Its transfer number is reported as a **separate diagnostic** in Task 024 — it answers a different transfer question and does not enter the kill-switch go/no-go (see Task 024).

**Kyiv-in-pretraining caveat.** Kyiv remains in the pretraining corpus (Task 021-confirmed 12.1× signal, post-communist, high-signal). Its GHSL native training epochs are all pre-2022 (1975–2020; the 2025 frame is the GHSL R2023A forward projection of the 2015→2020 trend, not a post-invasion observation), so the wartime confound does not contaminate the learnable growth windows. Because pretraining dilutes any single-city anomaly across ~35 cities, this is far less acute than putting Kyiv in a held-out transfer slot. **Required:** the corpus_report.md and corpus_manifest.json must carry an explicit Kyiv caveat note documenting that (a) Kyiv's training epochs are pre-2022, (b) the post-2022 wartime period is not in the GHSL R2023A record used here, and (c) Kyiv is retained in pretraining (not held out) precisely because pretraining dilutes single-city anomalies.

## Pre-Registered Prediction

*(Written before implementation. Cannot be adjusted post-hoc.)*

Reusing the Task 021 extraction at 256×256 @ 100m for a 30–50 city list:

1. **Coverage:** ≥ 90% of the candidate cities will have complete 11-epoch GHSL coverage (no missing native epoch from tiling gaps). Eastern-European and Balkan cities all fall within standard GHSL global-mosaic tiles; we expect 0–3 substitutions.
2. **Signal distribution:** The corpus best-window delta_N_frac will be bimodal — a high-signal cluster of post-communist cities (Warsaw, Bucharest, Kyiv, Sofia, Bratislava, Tirana, etc.) at ≈ 0.02–0.04, and a low-signal cluster of mature Western cities at ≈ 0.003–0.01. At least **15 cities** will exceed delta_N_frac ≥ 0.015 (≥ 5× Paris) in at least one post-1985 window. This is the pretraining-signal floor: if fewer than 15 cities clear it, the corpus is too signal-poor and Task 024's learnability check is at risk — flag to architect before proceeding.
3. **Low-signal holdout (Lyon):** Lyon's best-window post-1985 delta_N_frac is expected to be low (≈ 0.003–0.01, mature-Western cluster). This is by design — Lyon is the low-signal holdout. It is NOT required to clear the 5× Paris threshold (that requirement applies to the 5 high-signal holdouts only).

If the empirical corpus has < 15 cities above 5× Paris, that is a finding: it means even fast-growing-Europe is signal-sparse at 100m/5yr, which weakens the Phase 3 thesis. Document and surface to architect rather than padding the list to hit the number.

## Scope

**Inputs (Option A — already on disk):** GHS-BUILT-S R2023A global mosaic TIFs in `data/raw/ghsl/` — the same 11 files (1975–2025, ESRI:54009, 100m) Task 021 used. Task 021 confirmed these are present and SHA-256-verified against `meta.json`. No new download expected. If any candidate city falls outside the available mosaic extent, document and substitute per the substitution rule below.

**Reuse:** `scripts/task021_fast_city_signal.py` already implements windowed read → reproject → resample to 256×256 @ 100m → binary threshold for a city centroid. Factor the per-city extraction into a reusable function and call it for the full city list. Do NOT rewrite the extraction from scratch — the Task 021 path is dual-approved and produces the canonical numbers.

**Working CRS:** EPSG:3035 (ETRS89-LAEA), as in Task 021, for all European cities. This is the standard equal-area CRS for pan-European analysis and avoids per-city projected-CRS bookkeeping. (Paris in the main pipeline uses EPSG:2154; the multi-city corpus is a separate artefact and uses EPSG:3035 uniformly. Paris is re-extracted into the corpus under EPSG:3035 as well so all cities share one CRS — see "Paris-in-corpus" below.)

**No static priors in this task.** The corpus is binary urban masks + the continuous m²-built native stack per city. OSM/DEM/POP priors are NOT extracted per-city in Phase 3 — they are Paris-specific and unavailable at consistent quality across 50 cities. Pretraining uses lag-of-mask inputs + (optionally) GHS-WUP-DEGURBA as the only cross-city-consistent categorical feature. See "DEGURBA" below. If Task 024 needs priors, that is a separate decision; do not pre-build them speculatively (YAGNI).

**No model training.** This is corpus construction and characterisation only.

## City Selection

Target **40 cities** (within the 30–50 band). Selection criteria, in priority order:

1. **High-signal core (must include all):** Warsaw, Bucharest, Kyiv — the three Task-021-confirmed 10×+ cities.
2. **Post-communist / rapidly-developing expansion (prioritised — these carry the signal):** Sofia, Bratislava, Bucharest, Belgrade, Tirana, Skopje, Zagreb, Ljubljana, Vilnius, Riga, Tallinn, Kraków, Łódź, Wrocław, Poznań, Katowice, Dnipro, Minsk, Chișinău, Budapest, Prague, Brno, Cluj-Napoca, Timișoara, Plovdiv, Thessaloniki.
3. **Mature Western / Southern Europe (fewer — low signal, included for distributional coverage and so the model sees "stable city" examples, NOT as primary signal):** Madrid, Barcelona, Milan, Berlin, Hamburg, Lyon, Munich, Rome, Vienna, Amsterdam.
4. **Borderline (include, tag low-signal):** Istanbul (3.7× in Task 021).

**Held-out cities are removed from the pretraining list, not double-counted.** Sofia, Bratislava, Kraków, Vilnius, Wrocław (high-signal holdouts) and Lyon (low-signal holdout) are reserved as held-out transfer cities (see below) and **must not appear in the pretrain split**. They are listed in category 2/3 above as candidates but are routed to `holdout_transfer`, not `pretrain`. **Kharkiv is removed entirely** from the candidate list (wartime confound — see Background); do not substitute it back in.

The exact final list is the developer's to assemble to 40, honouring the priority order: high-signal cities are not droppable; if substitutions are needed, drop from category 3 (mature Western) first. **Mature Western cities must not exceed ~10 of the 40** — the corpus must be signal-dominant, not balanced. (Note Lyon is a mature-Western city routed to holdout, not pretrain, so it does not count toward the pretrain mature-Western cap.)

### Held-out transfer cities (reserved, never in pretraining)

Reserve **6 cities** as a held-out transfer set, fixed now and recorded in the manifest, split by signal regime. None may appear in the pretraining split:

- **High-signal holdouts (5):** Sofia, Bratislava, Kraków, Vilnius, **Wrocław** — all post-communist, expected to carry strong post-1985 expansion signal (validated empirically in this task — see acceptance criteria). These 5 drive the Task 024 kill-switch decision.
- **Low-signal holdout (1):** **Lyon** — mature Western city, low signal by design, the French peer to the deployment target Paris. Reported as a **separate diagnostic** in Task 024 (different transfer question), explicitly **excluded from the kill-switch go/no-go**.

Rationale: the 5 high-signal cities make the headline transfer eval a real test of "did the model learn growth," not an artefact of a stable city. Lyon tests the failure mode the kill-switch alone would miss — "model only transfers to high-signal cities, not to a low-signal target like Paris" — 3–4 days before Task 025 Paris fine-tuning. **All 6 are excluded from the pretraining corpus split.** Paris is NOT in this set — Paris is the fine-tune target (Task 025), evaluated separately.

The manifest must tag held-out cities with their signal regime so Task 024 can route the high-signal-5 to the kill-switch and Lyon to the separate diagnostic. Use a `holdout_signal_class` field (`high` / `low`) on each `holdout_transfer` city.

### City centroid lookup

Build an explicit `city_centroids.csv` (city, country, lon, lat, EPSG:4326) committed alongside the manifest. Use authoritative centroids (historical city core, not modern administrative centroid where they differ materially — e.g. Istanbul centred on the European core per Task 021). Document the source of each centroid.

### Paris-in-corpus

Re-extract Paris into the corpus under the same EPSG:3035 / 256×256 / 100m / >0.20 pipeline as every other city, so the corpus is CRS-homogeneous. Tag Paris `role=finetune_target` in the manifest and **exclude it from the pretraining split**. (The main-pipeline Paris stack stays EPSG:2154 and is untouched — this is a corpus-local Paris frame for consistency. Document the dual representation.)

## Method

### Step 1 — Per-city extraction (reuse Task 021)

For each city in the list (pretraining + held-out + Paris):
- Windowed read of each of the 11 GHSL native-epoch TIFs (1975–2025) around the city centroid
- Reproject ESRI:54009 → EPSG:3035
- Resample (`average`, area-preserving, matching Task 003) to 256×256 @ 100m
- Produce: continuous m²-built native stack `[11, 256, 256]` float32, and binary stack `[11, 256, 256]` uint8 at >0.20 threshold
- **Interpolate the binary stack to all years 1975–2025** (51 frames) per the Task 003 method (per-pixel linear interpolation between native epochs, re-threshold at 0.5). This gives Task 024 the same dense temporal sampling Paris has. Native epochs only carry continuous values.

### Step 2 — Per-city signal characterisation

For each city compute, per native-epoch 5-year window (same as Task 021):
- `delta_N_frac[t] = count(mask[t] XOR mask[t-5]) / (256*256)`
- `urban_frac[t]`
- best-window delta_N_frac and its year range

### Step 3 — Corpus manifest

Write a machine-readable manifest recording, per city: role (`pretrain` / `holdout_transfer` / `finetune_target`), `holdout_signal_class` (`high` / `low`, for holdout cities only), centroid, signal tier (`high` ≥ 0.015 / `low` < 0.015 best-window post-1985), best-window delta_N_frac, coverage completeness, file paths, and per-array SHA-256. Include the Kyiv pre-2022-epochs caveat note (see Background) as a top-level `notes` field.

### Step 4 — DEGURBA (optional cross-city feature)

GHS-WUP-DEGURBA R2025A is globally consistent at 1km and is the only categorical feature comparable across all cities. **Extract it per city only if the global DEGURBA file is already on disk** (check `data/raw/ghs_wup/degurba/`). Nearest-neighbour upsample to each city's 256×256 frame, save as `degurba_[city].npy [11_or_N_epochs, 256, 256]` uint8. If the global file is not present, **skip DEGURBA in this task and note it** — do not download it speculatively; Task 024 will decide whether it is worth fetching. (Task 021 used only binary masks and was sufficient; DEGURBA is a Task 024 nice-to-have, not a corpus blocker.)

## Outputs

```
data/processed/multicity/
├── masks_binary/
│   └── {city}_binary_1975_2025.npy        [51, 256, 256] uint8, interpolated+thresholded
├── masks_continuous/
│   └── {city}_continuous_native.npy        [11, 256, 256] float32, native epochs only
├── degurba/                                (only if global DEGURBA on disk)
│   └── {city}_degurba.npy                  [N, 256, 256] uint8
├── city_centroids.csv                      city, country, lon, lat, centroid_source
├── corpus_manifest.json                    per-city role/tier/coverage/paths/hashes (schema below)
└── corpus_frame.json                       CRS=EPSG:3035, shape=[256,256], cell_size=[100,100]

runs/phase-3-multicity/
└── corpus_report.md                        characterisation report (sections below)
```

`data/processed/multicity/` artefacts are `.npy` and gitignored per project convention. `corpus_manifest.json`, `corpus_frame.json`, `city_centroids.csv` and `corpus_report.md` are small and tracked.

### corpus_manifest.json schema

```json
{
  "version": "phase-3-corpus-v1.0",
  "generated_at": "ISO 8601",
  "git_sha": "...",
  "working_crs": "EPSG:3035",
  "frame": { "shape": [256, 256], "cell_size_m": [100.0, 100.0], "extent_km": 25.6 },
  "ghsl_source": { "product": "GHS-BUILT-S", "release": "R2023A", "resolution_m": 100,
                   "native_epochs": [1975, 1980, ..., 2025], "threshold": 0.20 },
  "notes": {
    "kyiv_caveat": "Kyiv training epochs are pre-2022 (GHSL R2023A native 1975-2020; 2025 = forward projection of 2015->2020 trend, not a post-invasion observation). Post-2022 wartime period is not in this record. Kyiv is retained in pretraining (not held out) because pretraining dilutes single-city anomalies."
  },
  "splits": {
    "pretrain": ["Warsaw", "Bucharest", "Kyiv", "..."],
    "holdout_transfer": ["Sofia", "Bratislava", "Kraków", "Vilnius", "Wrocław", "Lyon"],
    "finetune_target": ["Paris"]
  },
  "cities": [
    { "name": "Warsaw", "country": "Poland", "role": "pretrain",
      "centroid_lonlat": [21.0122, 52.2297], "centroid_source": "...",
      "coverage_complete": true, "signal_tier": "high",
      "best_window": "1995-2000", "best_window_delta_n_frac": 0.03304,
      "files": { "binary": "...", "continuous": "...", "degurba": "..." },
      "sha256": { "binary": "...", "continuous": "..." } },
    { "name": "Lyon", "country": "France", "role": "holdout_transfer",
      "holdout_signal_class": "low", "signal_tier": "low",
      "centroid_lonlat": [4.8357, 45.7640], "centroid_source": "...",
      "coverage_complete": true, "best_window": "...", "best_window_delta_n_frac": 0.00x,
      "files": { "...": "..." }, "sha256": { "...": "..." } }
  ]
}
```

Held-out high-signal cities carry `"holdout_signal_class": "high"`; Lyon carries `"low"`. `finetune_target` and `pretrain` cities omit the field (or set it null).

## corpus_report.md required sections

1. **Pre-registered prediction** (verbatim, not edited after running).
2. **Final city list** — 40 cities with role, country, signal tier, coverage, any substitutions and why.
3. **Split table** — pretrain / holdout_transfer / finetune_target membership. Held-out_transfer rows must show `holdout_signal_class` (5 high + 1 low = Lyon). The 6 holdouts and Paris explicitly excluded from pretrain.
4. **Signal distribution table** — per-city best-window delta_N_frac, sorted descending; mark the 15-city ≥ 5× Paris threshold line. Lyon's low number is expected and noted as by-design.
5. **Coverage report** — which cities had complete 11-epoch coverage, any tiling gaps, substitutions.
6. **DEGURBA status** — extracted or skipped (with reason).
7. **Comparison to pre-registered prediction** — did ≥ 15 cities clear 5× Paris? Did the 5 high-signal holdouts clear 5× Paris (≥4/5)? Did coverage hit ≥ 90%?
8. **Kyiv caveat** — explicit note: Kyiv training epochs pre-2022, post-2022 wartime period absent, retained in pretraining (not holdout) because pretraining dilutes single-city anomalies.
9. **Data provenance** — GHSL product/release/threshold, CRS, centroid sources, SHA-256s.

## Acceptance criteria (binary, pass/fail)

**ML / signal:**
1. Held-out transfer set is **exactly** Sofia, Bratislava, Kraków, Vilnius, Wrocław (high-signal) + Lyon (low-signal) = 6 cities, and all 6 are **absent** from the `pretrain` split. Kharkiv is **absent from every split** (removed). Assert in manifest-build code.
2. Paris is `finetune_target`, absent from `pretrain` and `holdout_transfer`.
3. Each of the **5 high-signal** held-out cities' best-window post-1985 delta_N_frac is reported; **at least 4 of the 5 exceed delta_N_frac ≥ 0.015** (5× Paris) so the Task 024 kill-switch eval has genuine signal. If fewer than 4 clear it, swap in another high-signal post-communist city (e.g. Poznań, Cluj-Napoca, Timișoara, Tallinn) and document. **Lyon is exempt from this threshold** — it is the low-signal holdout by design; report its number but do NOT swap it for failing to clear 5× Paris.
4. ≥ 15 pretrain cities clear delta_N_frac ≥ 0.015 in a post-1985 window (pre-registered floor). If not, flag to architect before Task 024.
5. delta_N_frac computation is byte-identical method to Task 021/020 (XOR of binary masks, count True, divide by 65536). Confirm by reproducing Paris 2015→2020 = 0.00302 from the corpus Paris extraction (matches Task 021 §3).
6. Held-out cities carry `holdout_signal_class` (`high` for the 5, `low` for Lyon) in the manifest. Kyiv carries the pre-2022-epochs caveat note in the manifest `notes` and corpus_report.md §8.

**Data-validator invariants:**
7. Every `{city}_binary_1975_2025.npy` is `[51, 256, 256]` uint8 ∈ {0,1}; every `{city}_continuous_native.npy` is `[11, 256, 256]` float32, no NaN, no negatives.
8. All cities share identical `corpus_frame.json` (CRS=EPSG:3035, shape=[256,256], cell_size=[100,100]). Per-city grids differ only in geographic centre.
9. GHSL source is BUILT_S (not BUILT_H, not POP), R2023A, threshold 0.20 — identical to Task 021/Phase 1.
10. Interpolation correctness: for any non-native year, binary value = round(linear interp between flanking native epochs); native years match threshold-of-continuous directly (same assert as Task 003 criterion 4).
11. Determinism: re-running extraction for one city produces byte-identical `.npy` (rasterio with fixed params is deterministic). Validator confirms via SHA-256 on a re-run of one pretrain city.
12. `corpus_manifest.json` is internally consistent: every listed file exists, every SHA-256 matches the file on disk, split membership has no overlaps; Kharkiv appears in no split.

Both @ml-reviewer and @data-validator must approve before completion.

## What NOT to do

- Do not train any model — Task 024 does that.
- Do not extract OSM/DEM/POP static priors per city. Lag-of-mask (+ optional DEGURBA) is the cross-city-consistent feature set; per-city priors are out of scope (YAGNI; Paris-specific anyway).
- Do not download new GHSL or DEGURBA data unless a candidate city is genuinely outside the on-disk mosaic — document the gap and substitute from the high-signal list first.
- Do not put held-out transfer cities or Paris in the pretrain split. The whole Task 024 gate depends on this separation.
- Do not re-add Kharkiv to any split — it is removed for the wartime confound.
- Do not swap Lyon out for failing the 5× Paris threshold — it is the low-signal holdout by design; a low number is the expected, correct result.
- Do not balance the corpus toward mature Western cities — it must be signal-dominant (≤ ~10 of 40 mature Western in the pretrain split).
- Do not modify the main-pipeline Paris artefacts (`data/processed/paris_urban_stack.npy`, EPSG:2154 frame). The corpus Paris is a separate EPSG:3035 artefact.

## Reviewers

**@ml-reviewer:** (a) held-out (6: 5 high + Lyon low) / finetune cities absent from pretrain, Kharkiv absent from all splits — confirm in code and manifest; (b) delta_N_frac method identical to Task 021 (reproduce Paris 0.00302); (c) ≥4/5 high-signal held-out cities and ≥15 pretrain cities clear 5× Paris, else flagged; Lyon exempt from the threshold; (d) `holdout_signal_class` tagging present; Kyiv caveat present; (e) pre-registered prediction present and not edited after running; (f) no static-prior leakage / scope creep.

**@data-validator:** (a) array shapes/dtypes/ranges per criterion 7; (b) CRS/frame homogeneity per criterion 8; (c) GHSL product/release/threshold per criterion 9; (d) interpolation correctness per criterion 10; (e) determinism via SHA-256 re-run; (f) manifest internal consistency, no split overlap, Kharkiv in no split.

## Handoff

When `runs/phase-3-multicity/corpus_report.md` is complete, report to @architect: corpus size, signal-distribution summary (how many cities cleared 5× Paris), high-signal held-out-set confirmation (≥4/5 ≥ 5× Paris?), Lyon's (expected-low) number, the Kyiv caveat, and any substitutions. Task 024 (pretraining + learnability check) is written only after this corpus is dual-approved.
