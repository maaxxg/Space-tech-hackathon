"""Task 020 — run all 30 jobs then aggregate.

Runs the 3 LR jobs and 27 deep model jobs sequentially (or in parallel
with --workers N), then calls the aggregator.

Usage:
    python scripts/task020_run_all.py                  # sequential
    python scripts/task020_run_all.py --workers 4      # 4 parallel jobs
    python scripts/task020_run_all.py --batch-size 16  # override batch size
    python scripts/task020_run_all.py --skip-done      # skip completed runs (default: on)

Jobs that already have a metrics.json are skipped automatically.
"""

import os, sys, subprocess, argparse, time
from concurrent.futures import ThreadPoolExecutor, as_completed

ROOT    = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPTS = os.path.join(ROOT, "scripts")

FOLDS  = ["A", "B", "C"]
MODELS = ["polar", "unet", "ca"]
SEEDS  = [0, 1, 2]


def job_done(out_dir, fold, model, seed):
    p = os.path.join(ROOT, out_dir, f"fold_{fold}", model, "seeds", str(seed), "metrics.json")
    return os.path.exists(p)


def lr_done(out_dir, fold):
    p = os.path.join(ROOT, out_dir, f"fold_{fold}", "lr", "metrics.json")
    return os.path.exists(p)


def run_cmd(cmd, label):
    start = time.time()
    print(f"\n[START] {label}")
    result = subprocess.run(cmd, cwd=ROOT)
    elapsed = time.time() - start
    status = "OK" if result.returncode == 0 else f"FAILED (rc={result.returncode})"
    print(f"[{status}] {label}  ({elapsed:.0f}s)")
    return label, result.returncode


def main():
    parser = argparse.ArgumentParser(description="Task 020: run all 30 jobs + aggregate")
    parser.add_argument("--workers",    type=int, default=1,
                        help="parallel workers (default: 1 = sequential)")
    parser.add_argument("--batch-size", type=int, default=None,
                        help="override batch size for deep model runs")
    parser.add_argument("--out-dir",    default="runs/phase-2-5b-multires")
    parser.add_argument("--config-dir", default="runs/phase-2-5b")
    parser.add_argument("--no-skip",    action="store_true",
                        help="re-run jobs even if metrics.json already exists")
    args = parser.parse_args()

    py = sys.executable

    # ── Build job list ────────────────────────────────────────────────────────
    lr_jobs = []
    for fold in FOLDS:
        if args.no_skip or not lr_done(args.out_dir, fold):
            cmd = [py, os.path.join(SCRIPTS, "task020_lr.py"),
                   "--fold", fold,
                   "--out-dir", args.out_dir,
                   "--config-dir", args.config_dir]
            lr_jobs.append((cmd, f"LR fold={fold}"))
        else:
            print(f"[skip] LR fold={fold} — already done")

    deep_jobs = []
    for fold in FOLDS:
        for model in MODELS:
            for seed in SEEDS:
                if args.no_skip or not job_done(args.out_dir, fold, model, seed):
                    cmd = [py, os.path.join(SCRIPTS, "task020_train.py"),
                           "--fold", fold, "--model", model, "--seed", str(seed),
                           "--out-dir", args.out_dir,
                           "--config-dir", args.config_dir]
                    if args.batch_size is not None:
                        cmd += ["--batch-size", str(args.batch_size)]
                    deep_jobs.append((cmd, f"fold={fold} model={model} seed={seed}"))
                else:
                    print(f"[skip] fold={fold} model={model} seed={seed} — already done")

    total = len(lr_jobs) + len(deep_jobs)
    print(f"\n{'='*60}")
    print(f"  Task 020 — run all")
    print(f"  {len(lr_jobs)} LR jobs + {len(deep_jobs)} deep jobs = {total} to run")
    print(f"  workers={args.workers}  batch_size={args.batch_size or 'default (32)'}")
    print(f"  out_dir={args.out_dir}")
    print(f"{'='*60}\n")

    if total == 0:
        print("Nothing to run — all jobs already done. Running aggregator.\n")
    else:
        # ── Run LR jobs first (fast, always sequential) ───────────────────────
        if lr_jobs:
            print(f"--- LR baseline ({len(lr_jobs)} jobs) ---")
            for cmd, label in lr_jobs:
                _, rc = run_cmd(cmd, label)
                if rc != 0:
                    print(f"  WARNING: {label} failed — continuing anyway")

        # ── Run deep model jobs ───────────────────────────────────────────────
        if deep_jobs:
            print(f"\n--- Deep model runs ({len(deep_jobs)} jobs, workers={args.workers}) ---")
            failed = []
            if args.workers == 1:
                for i, (cmd, label) in enumerate(deep_jobs, 1):
                    print(f"  [{i}/{len(deep_jobs)}]", end="")
                    _, rc = run_cmd(cmd, label)
                    if rc != 0:
                        failed.append(label)
            else:
                with ThreadPoolExecutor(max_workers=args.workers) as pool:
                    futures = {pool.submit(run_cmd, cmd, label): label
                               for cmd, label in deep_jobs}
                    done_count = 0
                    for future in as_completed(futures):
                        label, rc = future.result()
                        done_count += 1
                        print(f"  [{done_count}/{len(deep_jobs)} done]", flush=True)
                        if rc != 0:
                            failed.append(label)

            if failed:
                print(f"\n  {len(failed)} job(s) FAILED:")
                for f in failed:
                    print(f"    {f}")
                print("  Fix and re-run — failed jobs will be skipped if metrics.json exists.\n")

    # ── Aggregate ─────────────────────────────────────────────────────────────
    print(f"\n--- Aggregating results ---")
    agg_cmd = [py, os.path.join(SCRIPTS, "task020_aggregate.py"),
               "--runs-dir", args.out_dir]
    _, rc = run_cmd(agg_cmd, "aggregate")
    if rc != 0:
        print("  Aggregator failed — check that all jobs completed successfully.")
        sys.exit(1)

    print(f"\n{'='*60}")
    print(f"  Task 020 complete.")
    print(f"  Results: {os.path.join(ROOT, args.out_dir, 'results.md')}")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
