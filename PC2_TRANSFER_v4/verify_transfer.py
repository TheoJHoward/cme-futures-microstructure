"""Verify the PC2 transfer against manifest.csv.

Default mode: check every file exists with correct size (fast; a few
seconds on SSD). With --full: additionally compute MD5 for a random 10
percent sample and compare against the manifest (slow; ~30 min on SSD
across the full 9 GB package).

Usage:
    python verify_transfer.py          # size + presence
    python verify_transfer.py --full   # + MD5 spot check

Exits 0 on success, 1 on any failure. Prints a summary table either way.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
MANIFEST = HERE / "manifest.csv"


def md5_of(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description="Verify PC2 transfer vs manifest.csv")
    ap.add_argument("--full", action="store_true",
                    help="Also MD5-check a random 10%% sample of files")
    ap.add_argument("--seed", type=int, default=20260417,
                    help="Random seed for the 10%% sample (default: 20260417)")
    args = ap.parse_args()

    if not MANIFEST.exists():
        print(f"ERROR: {MANIFEST} not found. Is this the correct directory?")
        return 1

    rows = []
    with MANIFEST.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for r in reader:
            rows.append(r)

    if not rows:
        print("ERROR: manifest.csv is empty")
        return 1

    print(f"Manifest: {len(rows)} files listed")
    print(f"Root:     {HERE}")
    print()

    errors = []
    n_ok_size = 0
    n_missing = 0
    n_bad_size = 0

    for r in rows:
        rel = r["relative_path"]
        expected_size = int(r["size_bytes"])
        p = HERE / rel
        if not p.exists():
            errors.append(f"MISSING  {rel}")
            n_missing += 1
            continue
        actual = p.stat().st_size
        if actual != expected_size:
            errors.append(f"BAD_SIZE {rel}  expected={expected_size}  actual={actual}")
            n_bad_size += 1
            continue
        n_ok_size += 1

    print(f"Size check:   OK={n_ok_size}   MISSING={n_missing}   BAD_SIZE={n_bad_size}")

    n_md5_ok = 0
    n_md5_bad = 0
    if args.full:
        random.seed(args.seed)
        present = [r for r in rows if (HERE / r["relative_path"]).exists()]
        sample_size = max(1, len(present) // 10)
        sample = random.sample(present, sample_size)
        print(f"MD5 spot check on {len(sample)} files (~10% sample):")
        for i, r in enumerate(sample, 1):
            rel = r["relative_path"]
            expected = r.get("md5_hash", "").strip().lower()
            if not expected:
                continue
            actual = md5_of(HERE / rel)
            if actual == expected:
                n_md5_ok += 1
                if i % 10 == 0 or i == len(sample):
                    print(f"  [{i}/{len(sample)}] OK")
            else:
                n_md5_bad += 1
                errors.append(f"BAD_MD5  {rel}  expected={expected}  actual={actual}")
        print(f"MD5 check:    OK={n_md5_ok}   BAD_MD5={n_md5_bad}")

    if errors:
        print()
        print(f"{len(errors)} FAILURES:")
        for e in errors[:50]:
            print(f"  {e}")
        if len(errors) > 50:
            print(f"  ... and {len(errors)-50} more")
        return 1

    print()
    if args.full:
        print(f"VERIFY PASS: all {len(rows)} files present/sized correctly; "
              f"{n_md5_ok}/{len(sample)} MD5-sampled OK")
    else:
        print(f"VERIFY PASS: all {len(rows)} files present/sized correctly")
        print("Run with --full to additionally MD5-sample 10%% of files.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
