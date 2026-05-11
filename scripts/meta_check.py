"""
meta_check.py — SHA-256 integrity check for data/processed/meta.json file_hashes.

Reads data/processed/meta.json, recomputes SHA-256 for every file listed in
the file_hashes block, and asserts equality.

Usage:
    python scripts/meta_check.py

Exit codes:
    0  — all hashes match
    1  — one or more mismatches or missing files

Can be re-run at any time. The data-validator uses this script for ongoing
enforcement. Prints a clear per-file pass/fail report.
"""

import hashlib
import json
import pathlib
import sys


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return "sha256:" + h.hexdigest()


def main() -> int:
    # Locate project root: script is in scripts/, root is parent
    script_dir = pathlib.Path(__file__).resolve().parent
    project_root = script_dir.parent
    processed_dir = project_root / "data" / "processed"
    meta_path = processed_dir / "meta.json"

    if not meta_path.exists():
        print(f"ERROR: meta.json not found at {meta_path}", file=sys.stderr)
        return 1

    with open(meta_path) as f:
        meta = json.load(f)

    file_hashes = meta.get("file_hashes", {})
    if not file_hashes:
        print("ERROR: meta.json contains no file_hashes block", file=sys.stderr)
        return 1

    print(f"Checking {len(file_hashes)} file(s) in {processed_dir}")
    print("-" * 60)

    failures = []
    for filename, expected_hash in sorted(file_hashes.items()):
        fpath = processed_dir / filename
        if not fpath.exists():
            print(f"  MISSING  {filename}")
            failures.append(filename)
            continue

        actual_hash = sha256_file(fpath)
        if actual_hash == expected_hash:
            print(f"  OK       {filename}")
        else:
            print(f"  MISMATCH {filename}")
            print(f"           expected: {expected_hash}")
            print(f"           actual:   {actual_hash}")
            failures.append(filename)

    print("-" * 60)
    if failures:
        print(f"FAILED: {len(failures)} file(s) with mismatch or missing: {failures}")
        return 1
    else:
        print(f"OK: all {len(file_hashes)} file hashes verified.")
        return 0


if __name__ == "__main__":
    sys.exit(main())
