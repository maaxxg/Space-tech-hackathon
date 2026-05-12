# Task 015 — Cellular Automaton with Learnable Transition Rules

**Phase:** 2.5 — Architecture sanity check  
**Priority:** High. Runs in parallel with Task 014 (independent implementation).  
**Depends on:** Task 011 complete (lag-of-mask established, `task011_train.py` as base)  
**Blocks:** Task 016 (comparison report needs all three architecture results)  
**Agents:** @developer implements; @ml-reviewer and @data-validator review in parallel

---

## Context

Same as Task 014. The CA architecture is the lightweight physically-grounded alternative. Its inductive biases:

1. **Locality** — each pixel's next state depends on its spatial neighbourhood, not a global polar prior. Growth propagates outward from existing urban areas.
2. **Translation invariance** — no Paris-specific geometry assumption; the same transition rules apply everywhere. Transfers more naturally to multi-city pretraining.
3. **Change prediction** — predicts the *new urban pixels added* rather than the full urban mask. More honest about what is uncertain (the edges and growth frontier) vs what is not (established urban core).
4. **Few parameters** — 2–3 convolutional layers. On a 52-sample dataset this is a significant advantage over deep decoders.

Primary comparator: **2026 SAR IoU**. Same reasoning as Task 014.

---

## Architecture

### Shared components (identical to Task 014)

- **LSTMEncoder** — unidirectional, hidden=128. Temporal context = 128-dim vector.
- **Lag masks** — `[B, 3, H, W]` float32.
- **Static priors** — `[7, H, W]` float32.
- **Universal Task 012 fixes** — no spatial aug, SMOOTH_SIGMA=0.2, checkpoint by val_IoU, MONO_WEIGHT=0.1, AREA_WEIGHT=0.5.

### New component: `CATransition`

The CA predicts the probability that each pixel transitions to urban in year t, conditioned on the neighbourhood state and temporal context.

**Spatial input to CA:** `[B, 11, H, W]` = lag_mask_1 [1] + lag_mask_2 [1] + lag_mask_3 [1] + static_priors [7] + delta_feature_map [1].

The `delta_feature_map` is the temporal context projected to a per-pixel scalar via a 1×1 conv on a spatially-broadcast version of the 128-dim context: `nn.Linear(128, 1)` applied to ctx, then expanded to [B, 1, H, W]. This injects global temporal information (economic trends, year) into the local transition rule without breaking spatial locality.

**Transition network:**

```python
class CATransition(nn.Module):
    def __init__(self, n_priors=N_PRIORS, n_lag=N_LAG, ctx_dim=128):
        super().__init__()
        self.ctx_proj = nn.Linear(ctx_dim, 1)  # project context to scalar heat map seed
        in_ch = n_lag + n_priors + 1           # lag masks + priors + ctx channel = 11
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, 32, 5, padding=2), nn.BatchNorm2d(32), nn.ReLU(),  # 5x5 neighbourhood
            nn.Conv2d(32,    16, 3, padding=1), nn.BatchNorm2d(16), nn.ReLU(),  # 3x3 refinement
            nn.Conv2d(16,     1, 1),                                             # per-pixel logit
        )
    
    def forward(self, lag_masks, priors, ctx):
        B = ctx.shape[0]
        ctx_map = self.ctx_proj(ctx).view(B, 1, 1, 1).expand(B, 1, H, W)  # [B, 1, H, W]
        p = priors.unsqueeze(0).expand(B, -1, -1, -1)                       # [B, 7, H, W]
        x = torch.cat([lag_masks, p, ctx_map], dim=1)                       # [B, 11, H, W]
        return torch.sigmoid(self.net(x)).squeeze(1)                         # [B, H, W]
```

**`CityExpansionCA` module:**

```python
class CityExpansionCA(nn.Module):
    def __init__(self, n_features, n_priors=N_PRIORS, n_lag=N_LAG):
        self.encoder = LSTMEncoder(n_features, hidden=128, bidirectional=False)
        self.ca      = CATransition(n_priors, n_lag, ctx_dim=128)
    
    def forward(self, feat_seq, priors, lag_masks):
        ctx = self.encoder(feat_seq)
        return self.ca(lag_masks, priors, ctx)
```

**Neighbourhood size:** 5×5 for the first conv (captures two-cell growth radius at 100m resolution = 200m = plausible annual urban expansion rate at Paris fringe). 3×3 for refinement.

**Parameter budget:** CATransition ≈ 32×5×5×11 + 16×3×3×32 + 1×16 ≈ 9,000 parameters. LSTMEncoder ≈ 50K. Total ≈ 60K — far fewer than polar+LSTM (~300K) or U-Net (~400K). This is intentional.

---

## Training script

Base on `scripts/task011_train.py`. Create `scripts/task015_train.py` with:

1. Replace `LSTMEncoder + PolarDecoder + CNNRefinement + CityExpansionModel` with `LSTMEncoder + CATransition + CityExpansionCA`.
2. Apply all universal Task 012 fixes (same as Task 014: unidirectional LSTM, no aug, SMOOTH_SIGMA=0.2, checkpoint by val_IoU, MONO_WEIGHT=0.1, AREA_WEIGHT=0.5).
3. Required diagnostics CSV per epoch (same schema as Task 014).
4. Per-val-year diagnostics JSON (same schema as Task 014).
5. Output: `runs/phase-2-fixes/ca/seeds/{seed}/`.
6. `run_config.json` must record: `architecture: "ca"`, `ca_kernel_sizes: [5, 3]`, `ca_channels: [32, 16]`, `ctx_dim: 128`, `total_ca_params: (computed)`.

---

## Required Outputs

- `runs/phase-2-fixes/ca/seeds/{0,1,2}/metrics.json`
- `runs/phase-2-fixes/ca/seeds/{0,1,2}/run_config.json`
- `runs/phase-2-fixes/ca/seeds/{0,1,2}/training_diagnostics.csv`
- `runs/phase-2-fixes/ca/seeds/{0,1,2}/val_year_diagnostics.json`
- `runs/phase-2-fixes/ca/aggregate_summary.json`

---

## Acceptance Criteria

1. `CityExpansionCA` has no `PolarDecoder` or `CNNRefinement`.
2. First conv is 5×5 (neighbourhood kernel). Verify by inspecting `ca.net[0].kernel_size`.
3. Temporal context enters as a spatially-broadcast scalar channel (`ctx_proj` output [B,1,H,W]) — not concatenated to LSTM input, not used as FiLM (deliberately simpler than Task 014).
4. LSTM is unidirectional (`bidirectional=False`).
5. All universal Task 012 fixes applied.
6. Temporal boundary: same asserts as Task 011.
7. 3-seed run completes without error.
8. Total `CATransition` parameter count < 15,000. Record in `run_config.json`.
8b. `val_year_diagnostics.json` for 2026 includes per-quadrant IoU (NW/NE/SW/SE of the 256×256 frame, each 128×128). This is required for Task 016's spatial breakdown analysis of CA failure modes. Compute as: `iou(pred[:128,:128], label[:128,:128])` etc. Five values total (full + 4 quadrants) under key `"2026_spatial_iou"`.
9. Per-epoch diagnostics CSV and per-val-year JSON present for all 3 seeds.
10. `aggregate_summary.json` contains `cat_B_iou` (2026) and `cat_A_iou`.
11. @ml-reviewer and @data-validator both approve.

---

## What NOT to do

- Do not add more than 3 conv layers to `CATransition`. The CA's value is its simplicity and locality; a deep refinement network turns it into a CNN, not a CA.
- Do not use global pooling or any operation that breaks spatial locality inside `CATransition`. The ctx_map injection is the only global-to-local bridge.
- Do not use FiLM conditioning (that's Task 014's approach). The CA injects context via the broadcast scalar map.
- Do not increase kernel sizes beyond 5×5 in the first layer. Larger kernels at 100m resolution would represent > 250m growth radius per year — physically implausible for Paris.
- Do not cite Cat-A IoU as the primary result. 2026 IoU is the diagnostic.
- Do not compare against the Phase 1 polar+LSTM (no lag). Compare against Task 011 (with lag) and Task 014 (U-Net with lag).
