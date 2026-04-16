#!/usr/bin/env python3
"""
Parallel snapshot reconstruction for ES and NQ.
Launches multiple months simultaneously using subprocess.
"""
import subprocess
import sys
import time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed

import os
os.environ["PYTHONIOENCODING"] = "utf-8"

SCRIPT = Path(__file__).parent / "reconstruct_snapshots.py"
PROC_DIR = Path(r"C:\Users\ttbea\OneDrive\Desktop\MBO_2025\processed")
MAX_WORKERS = 5  # parallel processes


def needs_processing(sym: str, month: str) -> bool:
    snap_file = PROC_DIR / sym / f"{sym}_snapshots_{month}.parquet"
    return not snap_file.exists()


def run_month(sym: str, month: str) -> tuple[str, str, float, bool]:
    """Run one month in a subprocess. Returns (sym, month, elapsed, success)."""
    t0 = time.time()
    try:
        result = subprocess.run(
            [sys.executable, str(SCRIPT), sym, month],
            capture_output=True, text=True, timeout=7200  # 2hr max per month
        )
        elapsed = time.time() - t0
        success = result.returncode == 0

        # Print stdout (contains progress)
        if result.stdout:
            for line in result.stdout.strip().split("\n"):
                print(f"[{sym.upper()} {month}] {line}")
        if result.stderr and not success:
            print(f"[{sym.upper()} {month}] STDERR: {result.stderr[-500:]}")

        return (sym, month, elapsed, success)
    except subprocess.TimeoutExpired:
        elapsed = time.time() - t0
        print(f"[{sym.upper()} {month}] TIMEOUT after {elapsed:.0f}s")
        return (sym, month, elapsed, False)
    except Exception as e:
        elapsed = time.time() - t0
        print(f"[{sym.upper()} {month}] ERROR: {e}")
        return (sym, month, elapsed, False)


def main():
    # Build task list
    tasks = []
    for sym in ["es", "nq"]:
        for m in range(1, 13):
            month = f"2025-{m:02d}"
            if needs_processing(sym, month):
                tasks.append((sym, month))

    print(f"{'='*70}")
    print(f"PARALLEL SNAPSHOT RECONSTRUCTION")
    print(f"  Tasks: {len(tasks)} months to process")
    print(f"  Workers: {MAX_WORKERS} parallel")
    print(f"{'='*70}")

    for sym, month in tasks:
        print(f"  - {sym.upper()} {month}")

    print(f"\nStarting...\n")
    t_total = time.time()
    completed = 0
    failed = 0

    with ProcessPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = {
            executor.submit(run_month, sym, month): (sym, month)
            for sym, month in tasks
        }

        for future in as_completed(futures):
            sym, month, elapsed, success = future.result()
            completed += 1
            if not success:
                failed += 1
            status = "OK" if success else "FAIL"
            print(f"\n  {status} {sym.upper()} {month}: {elapsed:.0f}s ({elapsed/60:.1f} min) "
                  f"[{completed}/{len(tasks)} done]\n")

    total_elapsed = time.time() - t_total
    print(f"\n{'='*70}")
    print(f"ALL DONE: {completed - failed}/{len(tasks)} succeeded, "
          f"{failed} failed")
    print(f"Total wall time: {total_elapsed:.0f}s ({total_elapsed/60:.1f} min, "
          f"{total_elapsed/3600:.1f} hr)")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()
