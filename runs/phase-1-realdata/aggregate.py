"""Re-runnable aggregation script for Phase 1 re-baseline.
Reads per-seed artefacts and prints headline table.
"""
import os, json, numpy as np

RUNS_DIR = os.path.dirname(os.path.abspath(__file__))
CAT_A = {2015, 2020, 2025}
CAT_B = {2026}

def cat_mean(per_year, cat):
    ys = [y for y in per_year if per_year[y]["category"] == cat]
    if not ys: return None
    return float(np.mean([per_year[y]["iou"] for y in ys]))

deep_A, lr_A = [], []
for s in range(5):
    for model, lst in [("seeds", deep_A), ("logreg/seeds", lr_A)]:
        p = os.path.join(RUNS_DIR, model, str(s), "metrics.json")
        if os.path.exists(p):
            m = json.load(open(p))
            v = cat_mean(m["per_year"], "A")
            if v is not None: lst.append(v)

print("=== Phase 1 Re-baseline Aggregation ===")
if deep_A:
    print(f"Deep  Cat-A IoU: {np.mean(deep_A):.4f} +/- {np.std(deep_A):.4f}  (n={len(deep_A)})")
if lr_A:
    print(f"LR-A  Cat-A IoU: {np.mean(lr_A):.4f} +/- {np.std(lr_A):.4f}  (n={len(lr_A)})")
