# Handoff: Phase 2.5 training run

Two PyTorch training scripts to run on your machine. You have an NVIDIA GPU —
the scripts will use it automatically. Total wall time: roughly 10–30 minutes
for both on GPU.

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
pip install numpy scipy matplotlib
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

## 3. Run task014 (U-Net + FiLM)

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

---

## 4. Run task015 (Cellular Automaton)

```bash
python scripts/task015_train.py --seeds 0 1 2 --out-dir runs/phase-2-fixes/ca
```

Same behaviour and output format as task014. Lighter model, so it should be
faster: roughly 3–8 minutes total on GPU.

Outputs land in `runs/phase-2-fixes/ca/`.

---

## 5. If it crashes (VRAM)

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

The default is 8 for task014 and 10 for task015. Both should comfortably fit
on any GPU with ≥ 4 GB VRAM at the default batch size.

If a single seed crashes mid-run, you can re-run just the failed seeds:

```bash
python scripts/task014_train.py --seeds 1 --out-dir runs/phase-2-fixes/unet
```

---

## 6. What to send back

Please zip and return the two output directories:

- `runs/phase-2-fixes/unet/`
- `runs/phase-2-fixes/ca/`

To keep the zip small, you can **omit** the following per-seed files (they
are large and I can regenerate them locally if needed):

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

So a minimal zip looks like:

```
runs/phase-2-fixes/
├── unet/
│   ├── aggregate_summary.json
│   ├── plots/*.png
│   └── seeds/
│       ├── 0/{metrics,run_config,val_year_diagnostics}.json + training_diagnostics.csv
│       ├── 1/...
│       └── 2/...
└── ca/
    └── (same structure)
```

Thanks!
