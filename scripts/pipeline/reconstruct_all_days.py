#!/usr/bin/env python3
"""
Reconstruct All Days -- builds 1-second order book snapshots for every
trading day in the January 2026 MBO dataset.

Processes 20 trading days sequentially (memory-safe: one-time parquet load,
per-day filtering).  Each day produces ~7,200 snapshots at 1-second intervals.

Outputs:
    book_snapshots/snapshots_YYYYMMDD.parquet  -- per-day files
    book_snapshots/all_snapshots_202601.parquet -- concatenated master file

Usage:
    python reconstruct_all_days.py
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd

from mbo_loader import load_parquet
from book_engine import reconstruct_day

# ── Paths ─────────────────────────────────────────────────────────────────
BASE = Path(r"C:\Users\ttbea\OneDrive\Desktop\MBO_2025\processed\es")
OUT_DIR = BASE / "book_snapshots_2026-01"
MASTER_PATH = OUT_DIR / "all_snapshots_202601.parquet"
SNAPSHOT_INTERVAL = 1.0  # seconds
LEVELS = 5


def filter_date_fast(df: pd.DataFrame, date_str: str) -> pd.DataFrame:
    """Filter to a single UTC date without print output (for batch use)."""
    target = pd.Timestamp(date_str, tz="UTC")
    day_start = target.normalize()
    day_end = day_start + pd.Timedelta(days=1)
    return df.loc[(df["ts_event"] >= day_start) & (df["ts_event"] < day_end)]


def main() -> None:
    # Create output directory
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # ── Load master parquet once ──────────────────────────────────────────
    print("=" * 70)
    print("RECONSTRUCT ALL DAYS -- January 2026")
    print("=" * 70)
    df = load_parquet()

    # ── Get unique trading dates ──────────────────────────────────────────
    dates = sorted(df["ts_event"].dt.date.unique())
    print(f"\nTrading days found: {len(dates)}")
    for d in dates:
        print(f"  {d}")

    # ── Process each day ──────────────────────────────────────────────────
    daily_results: list[dict] = []
    daily_dfs: list[pd.DataFrame] = []
    t_total_start = time.time()

    print(f"\n{'='*70}")
    print(f"{'Day':>4}  {'Date':>12}  {'Events':>12}  {'Snaps':>8}  "
          f"{'Time':>7}  {'Rate':>10}  {'AvgSprd':>8}  {'MidRange':>20}")
    print(f"{'-'*4}  {'-'*12}  {'-'*12}  {'-'*8}  "
          f"{'-'*7}  {'-'*10}  {'-'*8}  {'-'*20}")

    for i, date in enumerate(dates):
        date_str = str(date)
        tag = date_str.replace("-", "")

        # Filter
        day_df = filter_date_fast(df, date_str)
        n_events = len(day_df)

        if n_events == 0:
            print(f"  {i+1:>2}/{len(dates)}  {date_str}  -- NO DATA, skipped")
            continue

        # Reconstruct
        t0 = time.time()
        snaps = reconstruct_day(
            day_df, date_str,
            snapshot_interval_seconds=SNAPSHOT_INTERVAL,
            levels=LEVELS,
        )
        elapsed = time.time() - t0
        rate = n_events / elapsed if elapsed > 0 else 0

        # Stats
        avg_spread = snaps["spread"].mean()
        mid_lo = snaps["mid_price"].min()
        mid_hi = snaps["mid_price"].max()

        # Save daily file
        out_path = OUT_DIR / f"snapshots_{tag}.parquet"
        snaps.to_parquet(out_path, index=False, engine="pyarrow")

        # Summary line
        print(f"  {i+1:>2}/{len(dates)}  {date_str}  {n_events:>12,}  "
              f"{len(snaps):>8,}  {elapsed:>6.1f}s  {rate:>9,.0f}/s  "
              f"{avg_spread:>8.4f}  {mid_lo:.2f}-{mid_hi:.2f}")

        daily_results.append({
            "date": date_str,
            "events": n_events,
            "snapshots": len(snaps),
            "elapsed_s": round(elapsed, 1),
            "rate_per_s": int(rate),
            "avg_spread": round(avg_spread, 4),
            "mid_low": mid_lo,
            "mid_high": mid_hi,
            "file": out_path.name,
        })
        daily_dfs.append(snaps)

    total_elapsed = time.time() - t_total_start

    # ── Concatenate master file ───────────────────────────────────────────
    print(f"\n{'='*70}")
    print("Concatenating all daily snapshots...")
    master = pd.concat(daily_dfs, ignore_index=True)
    master.to_parquet(MASTER_PATH, index=False, engine="pyarrow")
    master_size = MASTER_PATH.stat().st_size

    # ── Final summary ─────────────────────────────────────────────────────
    total_events = sum(r["events"] for r in daily_results)
    total_snaps = sum(r["snapshots"] for r in daily_results)

    print(f"\n{'='*70}")
    print("FINAL SUMMARY")
    print(f"{'='*70}")
    print(f"  Days processed:    {len(daily_results)}")
    print(f"  Total events:      {total_events:,}")
    print(f"  Total snapshots:   {total_snaps:,}")
    print(f"  Total elapsed:     {total_elapsed:.1f}s ({total_elapsed/60:.1f} min)")
    print(f"  Avg rate:          {total_events/total_elapsed:,.0f} events/s")
    print(f"  Master file:       {MASTER_PATH}")
    print(f"  Master file size:  {master_size:,} bytes ({master_size/1e6:.1f} MB)")
    print(f"\n  Per-day files in:  {OUT_DIR}")

    # Daily breakdown table
    print(f"\n  {'Date':>12}  {'Events':>12}  {'Snaps':>8}  {'Time':>7}  "
          f"{'AvgSpread':>10}  {'Mid Range':>20}")
    print(f"  {'-'*12}  {'-'*12}  {'-'*8}  {'-'*7}  {'-'*10}  {'-'*20}")
    for r in daily_results:
        print(f"  {r['date']:>12}  {r['events']:>12,}  {r['snapshots']:>8,}  "
              f"{r['elapsed_s']:>6.1f}s  {r['avg_spread']:>10.4f}  "
              f"{r['mid_low']:.2f}-{r['mid_high']:.2f}")

    print(f"{'='*70}")


if __name__ == "__main__":
    main()
