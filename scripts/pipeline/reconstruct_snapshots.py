#!/usr/bin/env python3
"""
Reconstruct L2 order book snapshots from existing MBO parquets.

For instruments that were processed with --load-only (ES, NQ),
this reads the merged MBO parquet day-by-day, replays the order
book, and generates 1-second L2 snapshots.

Usage:
    python reconstruct_snapshots.py es 2025-01    # single month
    python reconstruct_snapshots.py nq             # all months
"""
from __future__ import annotations

import gc as gc_collect
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

sys.stdout.reconfigure(encoding="utf-8")

# Import shared components from the main pipeline
sys.path.insert(0, str(Path(__file__).parent))
from process_mbo import (
    INSTRUMENTS, SNAP_INTERVAL, SNAP_LEVELS,
    OrderBook, reconstruct_day, filter_front_month,
)

PROJECT = Path(r"C:\Users\ttbea\OneDrive\Desktop\MBO_2025")
DAY_NS = 86_400 * 10**9  # nanoseconds in a day


def get_trading_dates_from_parquet(parquet_path: str) -> list[str]:
    """Extract unique trading dates from a parquet file using pyarrow compute.
    Avoids loading the full dataframe — reads only ts_event column.
    """
    tbl = pq.read_table(parquet_path, columns=["ts_event"])
    ts_col = tbl.column("ts_event")

    # Convert to int64 nanoseconds, divide by day length, get unique
    ts_int = pc.cast(ts_col, pa.int64())
    day_ids = pc.divide(ts_int, DAY_NS)
    unique_days = pc.unique(day_ids)

    del tbl, ts_col, ts_int, day_ids
    gc_collect.collect()

    # Convert back to dates
    dates = []
    for day_id in unique_days.to_pylist():
        ts_ns = day_id * DAY_NS
        dt = pd.Timestamp(ts_ns, unit="ns", tz="UTC")
        dates.append(dt.strftime("%Y-%m-%d"))

    dates.sort()
    return dates


def process_day_snaps(day_df, date_str, cfg, tmp_dir):
    """Reconstruct book for one day, save snapshot parquet, return stats."""
    if cfg.has_multi_contract:
        day_df = filter_front_month(day_df)

    snaps = reconstruct_day(day_df, date_str,
                            interval=SNAP_INTERVAL, levels=SNAP_LEVELS)
    n_snaps = len(snaps)
    avg_spr = float("nan")

    if n_snaps > 0:
        snap_path = tmp_dir / f"snap_{date_str}.parquet"
        snaps.to_parquet(snap_path, index=False, engine="pyarrow")
        avg_spr = snaps["spread"].dropna().mean()

    del snaps
    return n_snaps, avg_spr


def reconstruct_month(symbol: str, month: str):
    """Reconstruct snapshots for one month from existing MBO parquet.
    Reads per-day slices using pyarrow row filters, then reconstructs
    the order book for each day independently.
    """
    cfg = INSTRUMENTS[symbol]
    sym_lc = cfg.symbol.lower()
    proc_dir = PROJECT / "processed" / sym_lc

    mbo_path = proc_dir / f"{sym_lc}_mbo_{month}.parquet"
    snap_out = proc_dir / f"{sym_lc}_snapshots_{month}.parquet"

    if not mbo_path.exists():
        print(f"  ERROR: {mbo_path} not found")
        return None

    if snap_out.exists():
        print(f"  SKIP: {snap_out.name} already exists")
        return None

    mbo_size = mbo_path.stat().st_size
    print(f"\n{'='*70}")
    print(f"RECONSTRUCTING {cfg.symbol.upper()} {month}")
    print(f"{'='*70}")
    print(f"  Source: {mbo_path.name} ({mbo_size/1e9:.1f} GB)")

    t_month = time.time()

    # Get unique trading dates (memory-efficient via pyarrow compute)
    print(f"  Extracting trading dates...")
    t0 = time.time()
    dates = get_trading_dates_from_parquet(str(mbo_path))
    print(f"  Found {len(dates)} trading days ({time.time()-t0:.1f}s)")

    tmp_dir = proc_dir / f"_tmp_snap_{month}"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    total_snaps = 0
    spread_sum = 0.0
    spread_count = 0
    day_count = 0

    for i, date_str in enumerate(dates):
        t0 = time.time()

        # Read this day's data via pyarrow filter
        day_start_ns = int(pd.Timestamp(date_str, tz="UTC").value)
        day_end_ns = day_start_ns + DAY_NS
        ts_start = pa.scalar(day_start_ns, type=pa.timestamp("ns", tz="UTC"))
        ts_end = pa.scalar(day_end_ns, type=pa.timestamp("ns", tz="UTC"))

        day_table = pq.read_table(
            str(mbo_path),
            filters=[
                ("ts_event", ">=", ts_start),
                ("ts_event", "<",  ts_end),
            ]
        )
        day_df = day_table.to_pandas()
        del day_table
        n_rows = len(day_df)

        if n_rows == 0:
            del day_df
            gc_collect.collect()
            continue

        # Sort by ts_event (parquet may not be perfectly sorted within day)
        day_df.sort_values("ts_event", kind="mergesort", inplace=True)
        day_df.reset_index(drop=True, inplace=True)

        n_snaps, avg_spr = process_day_snaps(day_df, date_str, cfg, tmp_dir)
        del day_df
        gc_collect.collect()

        day_count += 1
        snap_info = ""
        if n_snaps > 0:
            total_snaps += n_snaps
            if not np.isnan(avg_spr):
                spread_sum += avg_spr * n_snaps
                spread_count += n_snaps
            snap_info = f"  snaps={n_snaps:>6,} spread={avg_spr/cfg.tick_size:.1f}T"

        elapsed = time.time() - t0
        mem_mb = get_process_memory_mb()
        print(f"  {i+1:>3}/{len(dates)} {date_str}: "
              f"rows={n_rows:>12,} {elapsed:>6.1f}s{snap_info}  mem={mem_mb:.0f}MB")

    # Merge daily snapshots
    print(f"\n  Merging daily snapshots...")
    snap_files = sorted(tmp_dir.glob("snap_*.parquet"))

    if snap_files:
        writer = None
        for f in snap_files:
            table = pq.read_table(str(f))
            if writer is None:
                writer = pq.ParquetWriter(str(snap_out), table.schema)
            writer.write_table(table)
            del table
        if writer:
            writer.close()

        snap_size = snap_out.stat().st_size
        print(f"    Saved: {snap_out.name} ({snap_size/1e6:.1f} MB)")
        print(f"    Total snapshots: {total_snaps:,}")
    else:
        print(f"    WARNING: No snapshot files generated!")

    # Cleanup temp
    for f in snap_files:
        f.unlink()
    try:
        tmp_dir.rmdir()
    except OSError:
        pass

    avg_spread = spread_sum / spread_count if spread_count > 0 else float("nan")

    elapsed_total = time.time() - t_month
    print(f"\n  {'─'*50}")
    print(f"  {cfg.symbol.upper()} {month} SNAPSHOT RECONSTRUCTION")
    print(f"  {'─'*50}")
    print(f"    Total snapshots:      {total_snaps:,}")
    print(f"    Trading days:         {day_count}")
    print(f"    Avg spread (ticks):   {avg_spread/cfg.tick_size:.2f}")
    print(f"    Elapsed:              {elapsed_total:.1f}s ({elapsed_total/60:.1f} min)")
    print(f"    Memory:               {get_process_memory_mb():.0f} MB")
    print(f"  {'─'*50}")

    gc_collect.collect()
    return total_snaps


def get_process_memory_mb():
    """Get current process memory usage in MB."""
    try:
        import psutil
        return psutil.Process(os.getpid()).memory_info().rss / 1e6
    except ImportError:
        return 0.0


def main():
    if len(sys.argv) < 2:
        print("Usage: python reconstruct_snapshots.py <instrument> [YYYY-MM]")
        print("       python reconstruct_snapshots.py es 2025-01")
        print("       python reconstruct_snapshots.py nq")
        sys.exit(1)

    instrument = sys.argv[1].lower()
    if instrument not in INSTRUMENTS:
        print(f"Unknown instrument: {instrument}")
        print(f"Available: {', '.join(INSTRUMENTS.keys())}")
        sys.exit(1)

    cfg = INSTRUMENTS[instrument]
    months_arg = sys.argv[2] if len(sys.argv) > 2 else None

    if months_arg:
        months = [months_arg]
    else:
        months = [f"2025-{m:02d}" for m in range(1, 13)]

    print(f"{'='*70}")
    print(f"{cfg.symbol.upper()} L2 SNAPSHOT RECONSTRUCTION")
    print(f"  {cfg.contract_desc}")
    print(f"  Tick: {cfg.tick_size} = ${cfg.tick_value}/tick")
    print(f"{'='*70}")
    print(f"  Months: {', '.join(months)}")

    t_total = time.time()
    results = {}

    for month in months:
        try:
            n = reconstruct_month(instrument, month)
            results[month] = n
        except Exception as e:
            print(f"\n  ERROR processing {month}: {e}")
            import traceback
            traceback.print_exc()
            results[month] = None

    elapsed = time.time() - t_total
    print(f"\n{'='*70}")
    print(f"COMPLETE: {len([v for v in results.values() if v]):,} months processed")
    print(f"Total elapsed: {elapsed:.1f}s ({elapsed/60:.1f} min)")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()
