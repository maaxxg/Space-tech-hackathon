# Handoff: Phase 2.5 + Phase 2.5b training runs

Two sets of scripts to run. Phase 2.5 (Tasks 014/015) is the original handoff.
Phase 2.5b (Task 018) is the new Path B GHSL-holdout evaluation — **this is the
priority**. Read the Phase 2.5b section first.

---

## 1. Setup

Clone the repo on the `dev` branch:

```bash
git clone --branch dev https://github.com/maaxxg/Space-tech-hackathon.git
cd Space-tech-hackathon
```

Create a Python environment (3.10 or 3.11 recommended) and install
dependencies:

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS / Linux:
source .venv/bin/activate

pip install --upgrade pip
pip install numpy scipy matplotlib scikit-learn
```

Install PyTorch with CUDA support. Check your CUDA version first:

```bash
nvidia-smi   # look for "CUDA Version: XX.X" in the top-right corner
```

Then install the matching PyTorch wheel from https://pytorch.org/get-started/locally/ — for example, for CUDA 12.1:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu121
```

Common CUDA versions and their index URLs:
| CUDA | URL |
|------|-----|
| 11.8 | `https://download.pytorch.org/whl/cu118` |
| 12.1 | `https://download.pytorch.org/whl/cu121` |
| 12.4 | `https://download.pytorch.org/whl/cu124` |

Verify GPU is visible to PyTorch before running:

```bash
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

This should print `True` and your GPU name. If it prints `False`, the CPU-only wheel was installed — reinstall with the correct CUDA URL above.

---

## 2. Data

Five `.npy` files are needed. They are **not in the repo** (gitignored
because they are large). I will share them with you separately (e.g. via
cloud storage or zip).

Place them under `data/processed/` so the directory looks like:

```
data/processed/
├── paris_urban_stack.npy                      (52, 256, 256) uint8
├── static_priors.npy                          (7, 256, 256) float32
├── feature_matrix.npy                         (52, 61) float32
├── feature_matrix_forward_filled_mask.npy     (52, 61) bool
├── crisp_built.npy                            (26, 256, 256) float32
└── meta.json                                  (already in the repo)
```

You don't need to verify shapes manually; the scripts will fail loudly at
load time if any file is missing or the wrong size.

---

## 3. Phase 2.5b — Task 018 (PRIORITY — run these first)

**What this is:** Three-fold cross-validation on native GHSL epochs.
Three holdout folds (2015, 2020, 2025), three architectures (Polar+LSTM,
U-Net+FiLM, CA), 3 seeds each = 27 deep runs. Plus 3 LR baseline runs.
30 runs total.

Each run is a single Python command accepting `--fold`, `--model`, `--seed`.
Run all 30 sequentially (or in parallel if you have multiple GPUs).

### 3a. Run the 3 LR baseline runs (fast — seconds each on CPU)

```bash
python scripts/task018_lr.py --fold A
python scripts/task018_lr.py --fold B
python scripts/task018_lr.py --fold C
```

### 3b. Run the 27 deep model runs

Each run takes roughly 5–20 minutes on GPU (smaller train sets for Fold A,
similar for Fold C). Run them in any order — they are independent. If a run
crashes, just re-run the same command (it will skip if already done).

**Fold A (holdout 2015):**

```bash
python scripts/task018_train.py --fold A --model polar --seed 0
python scripts/task018_train.py --fold A --model polar --seed 1
python scripts/task018_train.py --fold A --model polar --seed 2
python scripts/task018_train.py --fold A --model unet  --seed 0
python scripts/task018_train.py --fold A --model unet  --seed 1
python scripts/task018_train.py --fold A --model unet  --seed 2
python scripts/task018_train.py --fold A --model ca    --seed 0
python scripts/task018_train.py --fold A --model ca    --seed 1
python scripts/task018_train.py --fold A --model ca    --seed 2
```

**Fold B (holdout 2020):**

```bash
python scripts/task018_train.py --fold B --model polar --seed 0
python scripts/task018_train.py --fold B --model polar --seed 1
python scripts/task018_train.py --fold B --model polar --seed 2
python scripts/task018_train.py --fold B --model unet  --seed 0
python scripts/task018_train.py --fold B --model unet  --seed 1
python scripts/task018_train.py --fold B --model unet  --seed 2
python scripts/task018_train.py --fold B --model ca    --seed 0
python scripts/task018_train.py --fold B --model ca    --seed 1
python scripts/task018_train.py --fold B --model ca    --seed 2
```

**Fold C (holdout 2025):**

```bash
python scripts/task018_train.py --fold C --model polar --seed 0
python scripts/task018_train.py --fold C --model polar --seed 1
python scripts/task018_train.py --fold C --model polar --seed 2
python scripts/task018_train.py --fold C --model unet  --seed 0
python scripts/task018_train.py --fold C --model unet  --seed 1
python scripts/task018_train.py --fold C --model unet  --seed 2
python scripts/task018_train.py --fold C --model ca    --seed 0
python scripts/task018_train.py --fold C --model ca    --seed 1
python scripts/task018_train.py --fold C --model ca    --seed 2
```

### 3c. Aggregate results (run after all 30 jobs complete)

```bash
python scripts/task018_aggregate.py
```

This reads all `metrics.json` files and writes:
- `runs/phase-2-5b/aggregate_summary.json`
- `runs/phase-2-5b/results.md`

You can also run it after partial completion to see interim results —
it will report which runs are still missing.

### 3d. If a run crashes (VRAM)

If you see `torch.cuda.OutOfMemoryError` or `CUDA out of memory`, reduce the
batch size:

```bash
# First retry:
python scripts/task018_train.py --fold A --model unet --seed 0 --batch-size 4

# If that still OOMs:
python scripts/task018_train.py --fold A --model unet --seed 0 --batch-size 2
```

The default batch size is 8. The CA model is lightweight and rarely OOMs.
The U-Net+FiLM is the most memory-hungry.

### 3e. Expected output

Each seed run prints something like:

```
  [leakage-check] PASS — holdout=2015, val_lags=[2010, 2005, 2000], 2026 excluded
  [data] urban_stack=(52, 256, 256)  feature_matrix=(52, 61)
  [persistence] IoU(year_2010, year_2015) = 0.xxx
  [seed=0] params=...  det=strict  device=cuda
  [seed=0] ep=   1 focal=...  mono=...  area=...  val_iou=0.xxx ...
  ...
  [seed=0] early stop ep=... best_val_iou=0.xxx
  [eval] primary val_iou=0.xxx  recall=0.xxx  prec=0.xxx ...
```

The leakage-check `PASS` line and persistence IoU line confirm the fold
definitions are correct. If either assertion fails, the script will raise an
`AssertionError` with a clear message — don't ignore it.

---

## 4. Task 019 — Delta-IoU Diagnostic (run this after Task 018)

**What this is:** Re-runs all 27 Task 018 deep model training jobs + 3 LR baseline
runs with one addition: at the val-inference step, compute delta-IoU — how well did
the model predict *which cells grew*, not just the total urban extent.

Same data files as Task 018. Same seeds and fold configs (loaded directly from the
Task 018 `run_config.json` files — not re-derived). Results go to
`runs/phase-2-5b-delta/` (separate from Task 018).

Each run is about the same speed as Task 018 (~150s on CPU or faster on GPU).

### 4a. Run the 3 LR baseline runs (fast — seconds on CPU)

```bash
python scripts/task019_lr.py --fold A
python scripts/task019_lr.py --fold B
python scripts/task019_lr.py --fold C
```

### 4b. Run the 27 deep model runs

Each run is independent. Re-run any that crash.

**Fold A (holdout 2015):**

```bash
python scripts/task019_train.py --fold A --model polar --seed 0
python scripts/task019_train.py --fold A --model polar --seed 1
python scripts/task019_train.py --fold A --model polar --seed 2
python scripts/task019_train.py --fold A --model unet  --seed 0
python scripts/task019_train.py --fold A --model unet  --seed 1
python scripts/task019_train.py --fold A --model unet  --seed 2
python scripts/task019_train.py --fold A --model ca    --seed 0
python scripts/task019_train.py --fold A --model ca    --seed 1
python scripts/task019_train.py --fold A --model ca    --seed 2
```

**Fold B (holdout 2020):**

```bash
python scripts/task019_train.py --fold B --model polar --seed 0
python scripts/task019_train.py --fold B --model polar --seed 1
python scripts/task019_train.py --fold B --model polar --seed 2
python scripts/task019_train.py --fold B --model unet  --seed 0
python scripts/task019_train.py --fold B --model unet  --seed 1
python scripts/task019_train.py --fold B --model unet  --seed 2
python scripts/task019_train.py --fold B --model ca    --seed 0
python scripts/task019_train.py --fold B --model ca    --seed 1
python scripts/task019_train.py --fold B --model ca    --seed 2
```

**Fold C (holdout 2025):**

```bash
python scripts/task019_train.py --fold C --model polar --seed 0
python scripts/task019_train.py --fold C --model polar --seed 1
python scripts/task019_train.py --fold C --model polar --seed 2
python scripts/task019_train.py --fold C --model unet  --seed 0
python scripts/task019_train.py --fold C --model unet  --seed 1
python scripts/task019_train.py --fold C --model unet  --seed 2
python scripts/task019_train.py --fold C --model ca    --seed 0
python scripts/task019_train.py --fold C --model ca    --seed 1
python scripts/task019_train.py --fold C --model ca    --seed 2
```

### 4c. Aggregate results (run after all 30 jobs complete)

```bash
python scripts/task019_aggregate.py
```

This reads all `metrics.json` files from `runs/phase-2-5b-delta/` and writes:
- `runs/phase-2-5b-delta/aggregate_summary.json`
- `runs/phase-2-5b-delta/results.md`

You can also run it mid-way to see interim output — it prints which runs are still
missing.

### 4d. Expected output per run

Each run prints an extra delta block at the end:

```
  [delta] delta_N_cells=182  delta_N_frac=0.00278  delta_iou=0.0000  pred_delta_N_cells=0
  Task 019  fold=A  model=polar  seed=0
  val_iou = 0.9963  persistence = 0.9963
  delta_N_cells = 182  delta_N_frac = 0.00278
  delta_iou = 0.0000  pred_delta_N_cells = 0
  persistence_delta_iou = 0.0  (always 0)
```

`delta_N_cells` will be the same value for every run within a fold — it's a property
of the data, not the model. If you see different values across seeds within the same
fold, something is wrong (flag it).

### 4e. If a run crashes (VRAM)

Same fix as Task 018 — reduce batch size:

```bash
python scripts/task019_train.py --fold A --model unet --seed 0 --batch-size 4
```

---

## 5. Task 020 — Multi-Resolution Diagnostic (run this after Task 019)

**What this is:** Re-runs all 27 Task 018 deep model training jobs + 3 LR runs with one
addition: at val-inference time, aggregate binary predictions and labels to 500m (5×5 blocks
→ 51×51 grid) and 1km (10×10 blocks → 25×25 grid) via majority vote, then compute IoU and
delta-IoU at each of the three resolutions (100m, 500m, 1km). This is a ~3-hour run; results
go to `runs/phase-2-5b-multires/`.

**Why:** Task 019 confirmed delta_IoU ≈ 0 at 100m. The question is whether models show
non-zero signal at coarser resolution (1km ≈ CRISP's native resolution). This determines
whether the project routes to multi-city pretraining (Step 2a) or aggregate-area forecasting
(Step 2b).

Same data files as Tasks 018/019. Same seeds and fold configs (loaded from Task 018
`run_config.json` files — not re-derived).

### 5a. Run the 3 LR baseline runs (fast — seconds on CPU)

```bash
python scripts/task020_lr.py --fold A
python scripts/task020_lr.py --fold B
python scripts/task020_lr.py --fold C
```

### 5b. Run the 27 deep model runs

Each run is independent (~150s on CPU). Run them in any order.

**Fold A (holdout 2015):**

```bash
python scripts/task020_train.py --fold A --model polar --seed 0
python scripts/task020_train.py --fold A --model polar --seed 1
python scripts/task020_train.py --fold A --model polar --seed 2
python scripts/task020_train.py --fold A --model unet  --seed 0
python scripts/task020_train.py --fold A --model unet  --seed 1
python scripts/task020_train.py --fold A --model unet  --seed 2
python scripts/task020_train.py --fold A --model ca    --seed 0
python scripts/task020_train.py --fold A --model ca    --seed 1
python scripts/task020_train.py --fold A --model ca    --seed 2
```

**Fold B (holdout 2020):**

```bash
python scripts/task020_train.py --fold B --model polar --seed 0
python scripts/task020_train.py --fold B --model polar --seed 1
python scripts/task020_train.py --fold B --model polar --seed 2
python scripts/task020_train.py --fold B --model unet  --seed 0
python scripts/task020_train.py --fold B --model unet  --seed 1
python scripts/task020_train.py --fold B --model unet  --seed 2
python scripts/task020_train.py --fold B --model ca    --seed 0
python scripts/task020_train.py --fold B --model ca    --seed 1
python scripts/task020_train.py --fold B --model ca    --seed 2
```

**Fold C (holdout 2025):**

```bash
python scripts/task020_train.py --fold C --model polar --seed 0
python scripts/task020_train.py --fold C --model polar --seed 1
python scripts/task020_train.py --fold C --model polar --seed 2
python scripts/task020_train.py --fold C --model unet  --seed 0
python scripts/task020_train.py --fold C --model unet  --seed 1
python scripts/task020_train.py --fold C --model unet  --seed 2
python scripts/task020_train.py --fold C --model ca    --seed 0
python scripts/task020_train.py --fold C --model ca    --seed 1
python scripts/task020_train.py --fold C --model ca    --seed 2
```

### 5c. Aggregate results (run after all 30 jobs complete)

```bash
python scripts/task020_aggregate.py
```

This reads all `metrics.json` files from `runs/phase-2-5b-multires/` and writes:
- `runs/phase-2-5b-multires/aggregate_summary.json`
- `runs/phase-2-5b-multires/results.md`

You can also run it mid-way to see interim output.

### 5d. Expected output per run

Each run prints a multi-resolution block at the end:

```
  [multires 100m] delta_N=183  delta_iou=0.0000  pred_delta_N=0
  [multires 500m] delta_N=XX   delta_iou=0.0000  pred_delta_N=XX
  [multires 1km]  delta_N=XX   delta_iou=0.0000  pred_delta_N=XX
```

`delta_N` at 100m must match Task 019 exactly (A=183, B=198, C=23). If it doesn't,
the run_config.json loading has a bug — flag it before continuing.

### 5e. If a run crashes (VRAM)

```bash
python scripts/task020_train.py --fold A --model unet --seed 0 --batch-size 4
```

### 5f. What to send back (Task 020 outputs)

```
runs/phase-2-5b-multires/
├── aggregate_summary.json
├── results.md
├── fold_A/
│   ├── polar/seeds/{0,1,2}/{metrics,run_config}.json
│   ├── unet/seeds/{0,1,2}/...
│   ├── ca/seeds/{0,1,2}/...
│   └── lr/{metrics,run_config}.json
├── fold_B/ (same structure)
└── fold_C/ (same structure)
```

Omit `best_model.pt` and `training_diagnostics.csv` (not needed for routing decision).

---

## 6. Phase 2.5 — Tasks 014/015 (original handoff, lower priority)

These are the original training runs. If Phase 2.5b runs are all done and you
have time, also run these.

### 4a. Run task014 (U-Net + FiLM)

From the repo root:

```bash
python scripts/task014_train.py --seeds 0 1 2 --out-dir runs/phase-2-fixes/unet
```

Expected behaviour:

- Three seeds run sequentially. Each prints per-epoch train/val loss and IoU.
- Each seed early-stops once val IoU stops improving for 50 epochs. You will
  see a line like `[seed=0] early stop ep=187 best_val_iou=0.xxxx`. Max
  500 epochs per seed if no early stop.
- At the end, you'll see a summary like:

  ```
  seed=0 Cat-A IoU=0.xxxx Cat-B(2026) IoU=0.xxxx
  seed=1 Cat-A IoU=0.xxxx Cat-B(2026) IoU=0.xxxx
  seed=2 Cat-A IoU=0.xxxx Cat-B(2026) IoU=0.xxxx

  PRIMARY:   Cat-B (2026) IoU: 0.xxxx ± 0.xxxx
  Secondary: Cat-A IoU:        0.xxxx ± 0.xxxx
  ```

Runtime: roughly 5–15 minutes total on GPU.

Outputs land in `runs/phase-2-fixes/unet/`.

### 4b. Run task015 (Cellular Automaton)

```bash
python scripts/task015_train.py --seeds 0 1 2 --out-dir runs/phase-2-fixes/ca
```

Same behaviour and output format as task014. Lighter model, so it should be
faster: roughly 3–8 minutes total on GPU.

Outputs land in `runs/phase-2-fixes/ca/`.

### 4c. If it crashes (VRAM)

If you see `torch.cuda.OutOfMemoryError` or `CUDA out of memory`, lower the
batch size (the scripts use gradient accumulation so results are equivalent):

```bash
# First retry:
python scripts/task014_train.py --seeds 0 1 2 --out-dir runs/phase-2-fixes/unet --batch-size 4
python scripts/task015_train.py --seeds 0 1 2 --out-dir runs/phase-2-fixes/ca   --batch-size 4

# If that still OOMs:
python scripts/task014_train.py --seeds 0 1 2 --out-dir runs/phase-2-fixes/unet --batch-size 2
python scripts/task015_train.py --seeds 0 1 2 --out-dir runs/phase-2-fixes/ca   --batch-size 2
```

The default is 8 for task014 and 10 for task015.

If a single seed crashes mid-run, you can re-run just the failed seeds:

```bash
python scripts/task014_train.py --seeds 1 --out-dir runs/phase-2-fixes/unet
```

---

## 7. What to send back

### Task 020 outputs (highest priority — routes the project)

See section 5f above.

### Task 019 outputs

The files I need from the Task 019 runs. For each seed directory
(`fold_A/polar/seeds/0/`, etc.):

- `metrics.json`
- `run_config.json`
- `training_diagnostics.csv`

And the top-level:
- `runs/phase-2-5b-delta/aggregate_summary.json`
- `runs/phase-2-5b-delta/results.md`

Minimal zip:

```
runs/phase-2-5b-delta/
├── aggregate_summary.json
├── results.md
├── fold_A/
│   ├── polar/seeds/{0,1,2}/{metrics,run_config}.json + training_diagnostics.csv
│   ├── unet/seeds/{0,1,2}/...
│   ├── ca/seeds/{0,1,2}/...
│   └── lr/{metrics,run_config}.json
├── fold_B/ (same structure)
└── fold_C/ (same structure)
```

Omit `best_model.pt` (large, not needed).

### Phase 2.5b (Task 018) outputs

The files I need from the Phase 2.5b runs. For each seed directory
(`fold_A/polar/seeds/0/`, etc.):

- `metrics.json`
- `run_config.json`
- `training_diagnostics.csv`

And the top-level:
- `runs/phase-2-5b/aggregate_summary.json`
- `runs/phase-2-5b/results.md`

You can **omit** the following (large, regenerable):
- `best_model.pt` (~10–50 MB each)

Minimal zip:

```
runs/phase-2-5b/
├── aggregate_summary.json
├── results.md
├── fold_A/
│   ├── polar/seeds/{0,1,2}/{metrics,run_config}.json + training_diagnostics.csv
│   ├── unet/seeds/{0,1,2}/...
│   ├── ca/seeds/{0,1,2}/...
│   └── lr/{metrics,run_config}.json
├── fold_B/ (same structure)
└── fold_C/ (same structure)
```

### Phase 2.5 (Tasks 014/015) outputs

Please zip and return the two output directories:

- `runs/phase-2-fixes/unet/`
- `runs/phase-2-fixes/ca/`

To keep the zip small, you can **omit** the following per-seed files:

- `predictions.npy` (~3 MB each)
- `best_model.pt` (model weights)

The files I do need from each seed directory (`seeds/0/`, `seeds/1/`,
`seeds/2/`):

- `metrics.json`
- `run_config.json`
- `training_diagnostics.csv`
- `val_year_diagnostics.json`

And from each top-level run directory (`runs/phase-2-fixes/unet/` and
`runs/phase-2-fixes/ca/`):

- `aggregate_summary.json`
- anything in `plots/` (small PNGs)

---

Thanks!
