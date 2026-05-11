# Task 001 — Directory restructure and file renames

## Goal

Move existing artefacts into the canonical `data/{raw,interim,processed,archive}/` layout from `CLAUDE.md`, rename the four raw socioeconomic CSVs and READMEs to canonical lowercase names, archive the misplaced `city_expansion_timeseries.csv`, rename the DEM file, and verify `preprocessing.ipynb` still runs from a clean kernel.

## Context

This is mechanical plumbing that must land first because every downstream Phase 1 task assumes the canonical layout. No data transformations happen here — only moves, renames, and read-path updates.

## Decisions baked in (do not re-litigate)

- Rename raw CSVs to lowercase, parens-stripped, no year-range:
  - `data/raw/socioeconomic/Population(1970-2022).csv` → `data/raw/socioeconomic/population.csv`
  - `data/raw/socioeconomic/GDP(1970-2022).csv` → `data/raw/socioeconomic/gdp.csv`
  - `data/raw/socioeconomic/Unemployment(1970-2022).csv` → `data/raw/socioeconomic/unemployment.csv`
  - `data/raw/socioeconomic/Home_sales(1970-2022).csv` → `data/raw/socioeconomic/home_sales.csv`
- Rename per-source READMEs to plain `README.md`:
  - `data/raw/socioeconomic/raw_socioeconomic_README.md` → `data/raw/socioeconomic/README.md`
  - `data/raw/satellite-images/raw_satellite-images_README.md` → `data/raw/satellite-images/README.md`
  - `data/archive/archive_README.md` → `data/archive/README.md`
- Archive the misplaced timeseries with `synthetic_` prefix:
  - `data/archive/city_expansion_timeseries.csv` → `data/archive/synthetic_city_expansion_timeseries.csv`
  - (file is already in `data/archive/`; this is a rename, not a move from `data/raw/`. The old `data/raw/city_expansion_timeseries.csv` location referenced in `CLAUDE.md` is already cleared.)
- Rename DEM:
  - `data/raw/dem/output_hh.tif` → `data/raw/dem/paris_dem.tif`
- Keep date in OSM filename: `data/raw/osm/ile-de-france-260505.osm.pbf` stays as-is. Reproducibility outranks tidiness.
- Use `git mv` for tracked files where possible to preserve history.

## Inputs

- `data/raw/socioeconomic/{Population,GDP,Unemployment,Home_sales}(1970-2022).csv` — 4 raw CSVs, INSEE-sourced.
- `data/raw/socioeconomic/raw_socioeconomic_README.md`
- `data/raw/satellite-images/raw_satellite-images_README.md`
- `data/archive/archive_README.md`
- `data/archive/city_expansion_timeseries.csv` — already in archive, needs rename.
- `data/raw/dem/output_hh.tif`
- `notebooks/preprocessing.ipynb` — currently reads the old CSV paths.

## Outputs

After this task:

```
data/raw/socioeconomic/
├── population.csv
├── gdp.csv
├── unemployment.csv
├── home_sales.csv
└── README.md

data/raw/satellite-images/
├── paris_2014.jpg ... paris_2026.jpg
└── README.md

data/archive/
├── README.md
└── synthetic_city_expansion_timeseries.csv

data/raw/dem/
└── paris_dem.tif
```

`notebooks/preprocessing.ipynb` updated to read from the new lowercase CSV paths. No other notebook touched in this task.

## Acceptance criteria

1. **All file renames executed** as specified above. `git status` shows the renames as renames (not delete+add) where the file was tracked.
2. **`preprocessing.ipynb` restart-and-run-all** passes from a clean kernel. The output `data/processed/socioeconomic.csv` is byte-identical (or numerically identical to <1e-9) to the pre-rename version. Verified by SHA-256 comparison of the regenerated file against the existing `data/processed/socioeconomic.csv`.
3. **No grep hits for old paths** in any notebook in `notebooks/` (except inside markdown cells that explicitly reference history). Specifically: `Population(1970-2022)`, `GDP(1970-2022)`, `Unemployment(1970-2022)`, `Home_sales(1970-2022)`, `output_hh.tif`, `raw_socioeconomic_README`, `raw_satellite-images_README`, `archive_README` should produce zero hits in active notebook code cells.
4. **No giant outputs committed.** Notebook output cells stripped before commit per project convention.
5. **`data/archive/` and `data/raw/*/` README contents unchanged** by the rename — only the filenames change. data-validator will diff content.

## Dependencies

None. This is the first task.

## Effort

0.5 day.

## Reviewers

- **@data-validator** (primary): file-system layout matches CLAUDE.md spec, no path hits remaining in notebooks, README content preserved across rename, gitignore still excludes the right paths.
- **@ml-reviewer** (light): `preprocessing.ipynb` output unchanged — confirm via SHA-256 diff of `data/processed/socioeconomic.csv`.
