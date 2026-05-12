# Task 014 — U-Net + Temporal FiLM Conditioning

**Phase:** 2.5 — Architecture sanity check  
**Priority:** High. This and Task 015 run before the comparison gate (Task 016).  
**Depends on:** Task 011 complete (lag-of-mask established, `task011_train.py` as base)  
**Blocks:** Task 016 (comparison report needs all three architecture results)  
**Agents:** @developer implements; @ml-reviewer and @data-validator review in parallel

---

## Context

Task 011 showed the polar+LSTM model achieves Cat-A IoU = 1.000 but 2026 SAR IoU = 0.316 — identical to persistence/LR. The model learned to copy lag-1 masks. Phase 2.5 tests whether this persistence-copy is an architectural failure (polar+LSTM cannot learn spatial patterns on this data) or a universal data-limited outcome that all architectures share.

The **primary comparator is 2026 SAR IoU**, not Cat-A IoU. All architectures will trivially hit Cat-A ≈ 1.000 by copying lag-1. 2026 is the only year where genuine spatial learning would manifest.

U-Net is the standard spatial generation architecture and the most natural alternative to the polar decoder. The temporal context from the LSTM encoder is preserved — the U-Net replaces only the polar decoder + CNN refinement stage.

---

## Architecture

### Shared components (unchanged from Task 011)

- **LSTMEncoder** — unidirectional (Task 012 fix, apply here): input = tabular features (62-dim including year_norm), hidden=128, `bidirectional=False`, output_dim=128.
- **Lag masks** — `[B, 3, H, W]` float32 from `urban_stack_t`, same as Task 011.
- **Static priors** — `[7, H, W]` float32, same as Task 011.
- **Losses** — focal + monotonicity (MONO_WEIGHT=0.1) + area constraint (AREA_WEIGHT=0.5), same as Task 012 spec.
- **Training setup** — no spatial augmentation, SMOOTH_SIGMA=0.2, checkpoint by val_IoU, same seeds (0, 1, 2).

### New component: `UNetDecoder`

Replace `PolarDecoder + CNNRefinement` with a single `UNetDecoder` module.

**Spatial input:** `[B, 10, H, W]` = lag masks [3] + static priors [7], concatenated.

**Temporal context injection:** FiLM (Feature-wise Linear Modulation). At each U-Net scale, the 128-dim LSTM context vector is projected to (2 × channels_at_scale) via a small linear layer, then split into scale (γ) and shift (β). Applied after each conv block: `out = γ * bn(conv(x)) + β`.

**Architecture:**

```
Encoder:
  scale 0 (full res, 256×256): Conv(10→32, 3×3) → BN → ReLU → FiLM(128→64) → Conv(32→32) → BN → ReLU
  scale 1 (128×128):  MaxPool2d(2) → Conv(32→64) → BN → ReLU → FiLM(128→128) → Conv(64→64) → BN → ReLU
  scale 2 (64×64):    MaxPool2d(2) → Conv(64→128) → BN → ReLU → FiLM(128→256) → Conv(128→128) → BN → ReLU
  bottleneck (32×32): MaxPool2d(2) → Conv(128→128) → BN → ReLU → FiLM(128→256)

Decoder:
  up1 (64×64):   ConvTranspose2d(128→64, stride=2) → cat(skip from scale 2) → Conv(192→64) → BN → ReLU
  up2 (128×128): ConvTranspose2d(64→32, stride=2)  → cat(skip from scale 1) → Conv(96→32)  → BN → ReLU
  up3 (256×256): ConvTranspose2d(32→16, stride=2)  → cat(skip from scale 0) → Conv(48→16)  → BN → ReLU

Output head:
  Conv(16→1, 1×1) → sigmoid → [B, H, W]
```

FiLM projection for scale with `C` channels: `nn.Linear(128, 2*C)` → split → γ ∈ ℝᶜ, β ∈ ℝᶜ, broadcast over spatial dims.

**`CityExpansionUNet` module:**

```python
class CityExpansionUNet(nn.Module):
    def __init__(self, n_features, n_priors=N_PRIORS, n_lag=N_LAG):
        self.encoder = LSTMEncoder(n_features, hidden=128, bidirectional=False)
        self.unet    = UNetDecoder(in_spatial_ch=n_priors + n_lag, ctx_dim=128)
    
    def forward(self, feat_seq, priors, lag_masks):
        ctx        = self.encoder(feat_seq)          # [B, 128]
        spatial_in = torch.cat([lag_masks,            # [B, 3, H, W]
                                priors.unsqueeze(0)   # [1, 7, H, W]
                                .expand(B, -1, -1, -1)], dim=1)  # [B, 10, H, W]
        return self.unet(spatial_in, ctx)             # [B, H, W]
```

**Parameter budget:** Aim for < 500K parameters total. U-Net at this scale should be ~300–400K; LSTM adds ~100K. If over budget, reduce encoder to 32→64→64 channels.

**Regularisation (required — do not omit):** ~50 training samples with a 400K-parameter model is a meaningful overfitting risk. Apply:
- `weight_decay = 1e-3` in the Adam optimizer (stronger than Task 011's 1e-5; justified by the 50-sample regime)
- Dropout 0.2 after each BN→ReLU block in both encoder and decoder (not inside FiLM layers)
- Early stopping on val_IoU (already specified via checkpoint-by-val_IoU + PATIENCE; confirm PATIENCE ≤ 50 so training doesn't run to N_EPOCHS on overfit models)
- Record `weight_decay` and `dropout` in `run_config.json`

If 2026 val_IoU degrades monotonically while Cat-A val_IoU improves monotonically during training (visible in the per-epoch diagnostics CSV), that is the signature of overfitting to the interpolated years. Flag this explicitly in the run summary — it means the U-Net learned to persistence-copy even harder than the polar model, not that it's genuinely worse on 2026.

---

## Training script

Base on `scripts/task011_train.py`. Create `scripts/task014_train.py` with the following changes:

1. Replace `PolarDecoder + CNNRefinement + CityExpansionModel` with `UNetDecoder + CityExpansionUNet`.
2. Apply universal Task 012 fixes that were not in Task 011:
   - `LSTMEncoder`: `bidirectional=False`, `out_dim=128` (was 256 bidirectional — Task 011 still used BiLSTM; apply fix here)
   - `AUGMENTATIONS = [lambda x: x]` (identity only)
   - `SMOOTH_SIGMA = 0.2`
   - Checkpoint by `val_iou` (best_val_iou tracked, not best_val_loss)
   - Monotonicity loss: `MONO_WEIGHT = 0.1`
   - Area constraint loss: `AREA_WEIGHT = 0.5`
3. Required diagnostics CSV per epoch: `focal_loss`, `mono_loss`, `area_loss`, `val_iou`, `val_recall`, `val_precision`, `pred_area_mean`, `label_area_mean`.
4. Per-val-year diagnostics JSON at final checkpoint (same schema as Task 012 spec).
5. Output directory: `runs/phase-2-fixes/unet/seeds/{seed}/`.
6. `run_config.json` must record: `architecture: "unet"`, `unet_channels: [32, 64, 128]`, `film_conditioning: true`, `ctx_dim: 128`, `spatial_in_ch: 10`.

---

## Required Outputs

- `runs/phase-2-fixes/unet/seeds/{0,1,2}/metrics.json` — per-year IoU, recall, precision, F1
- `runs/phase-2-fixes/unet/seeds/{0,1,2}/run_config.json`
- `runs/phase-2-fixes/unet/seeds/{0,1,2}/training_diagnostics.csv`
- `runs/phase-2-fixes/unet/seeds/{0,1,2}/val_year_diagnostics.json`
- `runs/phase-2-fixes/unet/aggregate_summary.json` — cat_A_iou, cat_B_iou (2026), recall_all_mean across 3 seeds

---

## Acceptance Criteria

1. `CityExpansionUNet` has no `PolarDecoder` or `CNNRefinement` in its forward path.
2. FiLM conditioning applies at every encoder and decoder scale — verify by checking that `ctx` is used in `UNetDecoder.forward`.
3. Lag masks and static priors enter as spatial channels (not concatenated to LSTM input).
4. LSTM is **unidirectional** (`bidirectional=False`). Verify `encoder.lstm.bidirectional == False`.
5. All universal Task 012 fixes applied: no spatial aug, SMOOTH_SIGMA=0.2, checkpoint by val_IoU, monotonicity + area losses.
6. Temporal boundary: val inference uses `val_inference=True` in `make_batch`, same asserts as Task 011.
7. 3-seed run completes without error.
8. Per-epoch diagnostics CSV present for all 3 seeds. Check for overfitting signature: if Cat-A IoU improves monotonically while 2026 IoU degrades monotonically across epochs, flag before Task 016.
8b. `run_config.json` records `weight_decay: 1e-3` and `dropout: 0.2`.
9. `runs/phase-2-fixes/unet/aggregate_summary.json` contains `cat_B_iou` (2026) alongside `cat_A_iou`.
10. 2026 IoU result reported explicitly in `run_config.json` or `aggregate_summary.json`; not buried.
11. @ml-reviewer and @data-validator both approve before reporting completion to @architect.

---

## What NOT to do

- Do not add positional embeddings or anything that encodes the Paris grid centre — that reintroduces the polar prior's Paris-specific geometry assumption.
- Do not use the polar decoder at any stage. The whole point of this task is to test without it.
- Do not increase U-Net depth beyond 3 encoder scales — we have 52 training samples; overfitting is a real risk.
- Do not cite Cat-A IoU as the primary result in the review or comparison. 2026 IoU is the diagnostic. Cat-A is secondary context.
- Do not compare against Phase 1 baseline (no lag-of-mask). Compare against Task 011 polar+LSTM (with lag-of-mask, no Task 012 fixes) and against the CA result from Task 015.
