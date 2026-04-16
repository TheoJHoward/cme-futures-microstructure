#!/usr/bin/env python3
"""Run process_mbo.py for multiple months in parallel using subprocesses."""
import subprocess
import sys
import time
import threading
from pathlib import Path

SCRIPT_DIR = Path(__file__).parent
MAX_WORKERS = 5


def run_month(instrument, month):
    t0 = time.time()
    result = subprocess.run(
        [sys.executable, "-u", str(SCRIPT_DIR / "process_mbo.py"), instrument, month],
        capture_output=True, text=True, timeout=7200,
        encoding="utf-8", errors="replace",
    )
    elapsed = time.time() - t0
    lines = (result.stdout or "").split("\n")
    summary = [l for l in lines if any(k in l for k in
               ["Total MBO", "Total trades", "Total snapshots", "Avg spread", "FATAL"])]
    status = "OK" if result.returncode == 0 else "FAIL"
    return month, status, elapsed, "\n".join(summary), result.stderr if result.returncode != 0 else ""


def main():
    if len(sys.argv) < 2:
        print("Usage: python run_parallel.py <instrument> [month1 month2 ...]")
        sys.exit(1)

    instrument = sys.argv[1].lower()
    months = sys.argv[2:] if len(sys.argv) > 2 else [f"2025-{m:02d}" for m in range(1, 13)]

    # Filter to months that still need processing
    proc_dir = SCRIPT_DIR.parent.parent / "processed" / instrument
    remaining = []
    for m in months:
        snap = proc_dir / f"{instrument}_snapshots_{m}.parquet"
        if not snap.exists():
            remaining.append(m)

    if not remaining:
        print(f"All months already processed for {instrument.upper()}!")
        return

    print(f"Running {len(remaining)} {instrument.upper()} months with {MAX_WORKERS} parallel workers...")
    print(f"  Months: {', '.join(remaining)}")
    print(flush=True)

    # Use ThreadPoolExecutor to manage subprocess launches
    from concurrent.futures import ThreadPoolExecutor, as_completed
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
        futures = {pool.submit(run_month, instrument, m): m for m in remaining}
        done = 0
        for future in as_completed(futures):
            month, status, elapsed, summary, err = future.result()
            done += 1
            print(f"[{done}/{len(remaining)}] [{status}] {instrument.upper()} {month} - {elapsed:.0f}s ({elapsed/60:.1f}m)")
            if summary:
                for line in summary.split("\n"):
                    print(f"  {line.strip()}")
            if err:
                print(f"  ERROR: {err[:300]}")
            print(flush=True)

    print(f"\nAll {instrument.upper()} months complete.")


if __name__ == "__main__":
    main()
