#!/usr/bin/env python3
"""
Process Jan 2025 gap-fill data separately.

Jan has 15-min .dbn.zst chunks (1,365 overnight + 447 midday = 1,812 files),
which is too large to load all at once. Process day by day instead:
  - For each trading day, load overnight + existing + midday files for THAT day
  - Concat, dedup, save per-day parquet
  - At the end, concat all daily parquets into one month parquet
"""
from __future__ import annotations

import gc
import sys
import time
from pathlib import Path
from datetime import date, timedelta

import databento as db
import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")

PROJECT  = Path(r"C:\Users\ttbea\OneDrive\Desktop\MBO_2025")
RAW_ES   = PROJECT / "raw_data" / "es"
PROC_ES  = PROJECT / "processed" / "es"

OV_JAN = RAW_ES / "overnight_1800_0930_NY" / "es_2025-01_mbo_15m"
MD_JAN = RAW_ES / "midday_1130_1700_NY" / "es_2025-01_mbo_15m"

MONTH = "2025-01"


def load_files_for_date(directory: Path, date_str: str) -> pd.DataFrame:
    """Load all .dbn.zst files whose filename contains the given date."""
    if not directory.exists():
        return pd.DataFrame()

    files = sorted([f for f in directory.iterdir()
                    if f.is_file() and date_str in f.name
                    and f.name.endswith((".dbn", ".dbn.zst"))])

    if not files:
        return pd.DataFrame()

    dfs = []
    for f in files:
        store = db.DBNStore.from_file(str(f))
        dfs.append(store.to_df())

    result = pd.concat(dfs, ignore_index=False).reset_index()
    result.sort_values("ts_event", kind="mergesort", inplace=True)
    result.reset_index(drop=True, inplace=True)
    return result


def tag_aggressor(df):
    trades = df.loc[df["action"] == "T"].copy()
    trades["aggressor_side"] = trades["side"].map(
        {"B": "BUY_AGGRESSOR", "A": "SELL_AGGRESSOR"}
    )
    trades["is_buy_aggressor"] = trades["side"] == "B"
    still_na = trades["aggressor_side"].isna()
    if still_na.any():
        trades.loc[still_na, "aggressor_side"] = "UNKNOWN"
        trades.loc[still_na, "is_buy_aggressor"] = False
    return trades


def main():
    t_start = time.time()
    print("=" * 70)
    print("PROCESS JAN 2025 GAP-FILL (day by day)")
    print("=" * 70)

    # Load existing Jan parquet
    existing_path = PROC_ES / f"es_mbo_{MONTH}.parquet"
    existing = pd.DataFrame()
    if existing_path.exists():
        print(f"Loading existing {existing_path.name}...")
        existing = pd.read_parquet(existing_path)
        print(f"  {len(existing):,} rows")
        print(f"  Range: {existing['ts_event'].min()} to {existing['ts_event'].max()}")

    # Get all unique dates from filenames
    all_dates = set()
    for d in [OV_JAN, MD_JAN]:
        if d.exists():
            for f in d.iterdir():
                if f.is_file():
                    # Extract date from ES_2025-01-02_mbo_...
                    parts = f.name.split("_")
                    if len(parts) >= 2:
                        date_part = parts[1]  # 2025-01-02
                        all_dates.add(date_part)

    all_dates = sorted(all_dates)
    print(f"\nDates with gap-fill data: {len(all_dates)}")
    print(f"  {all_dates[0]} to {all_dates[-1]}")

    # Process day by day
    daily_parts = []
    total_ov = 0
    total_md = 0
    total_ex = 0

    for i, date_str in enumerate(all_dates):
        t0 = time.time()

        # Load overnight files for this date
        ov = load_files_for_date(OV_JAN, date_str)
        n_ov = len(ov)

        # Load midday files for this date
        md = load_files_for_date(MD_JAN, date_str)
        n_md = len(md)

        # Extract existing data for this date
        ex = pd.DataFrame()
        n_ex = 0
        if len(existing) > 0:
            day_start = pd.Timestamp(date_str, tz="UTC").normalize()
            day_end = day_start + pd.Timedelta(days=1)
            # Overnight spans midnight, so also include previous day's evening
            prev_start = day_start - pd.Timedelta(hours=6)  # catch 18:00 prev day
            mask = (existing["ts_event"] >= prev_start) & (existing["ts_event"] < day_end)
            ex = existing.loc[mask].copy()
            n_ex = len(ex)

        # Concat parts in time order
        parts = []
        for df in [ov, ex, md]:
            if len(df) > 0:
                if "ts_recv" not in df.columns and df.index.name == "ts_recv":
                    df = df.reset_index()
                parts.append(df)

        if not parts:
            continue

        day_merged = pd.concat(parts, ignore_index=True)
        day_merged.sort_values("ts_event", kind="mergesort", inplace=True)
        n_before = len(day_merged)
        day_merged.drop_duplicates(subset=["ts_event", "order_id", "action"],
                                    keep="first", inplace=True)
        day_merged.reset_index(drop=True, inplace=True)
        n_dupes = n_before - len(day_merged)

        daily_parts.append(day_merged)
        total_ov += n_ov
        total_md += n_md
        total_ex += n_ex

        elapsed = time.time() - t0
        print(f"  {i+1:>2}/{len(all_dates)} {date_str}: "
              f"ov={n_ov:>8,} ex={n_ex:>8,} md={n_md:>8,} "
              f"merged={len(day_merged):>10,} dupes={n_dupes:>6,} "
              f"{elapsed:.1f}s")

        del ov, md, ex, parts
        gc.collect()

    # Concat all days
    print(f"\nConcatenating {len(daily_parts)} days...")
    merged = pd.concat(daily_parts, ignore_index=True)
    del daily_parts
    gc.collect()

    # Final dedup (cross-day boundary)
    n_before = len(merged)
    merged.drop_duplicates(subset=["ts_event", "order_id", "action"],
                            keep="first", inplace=True)
    merged.reset_index(drop=True, inplace=True)
    n_dupes_final = n_before - len(merged)

    print(f"  Total rows: {len(merged):,}")
    print(f"  Final cross-day dupes: {n_dupes_final:,}")
    print(f"  Overnight: {total_ov:,}, Existing: {total_ex:,}, Midday: {total_md:,}")

    # Save
    print(f"\nSaving merged parquet...")
    merged.to_parquet(existing_path, index=False, engine="pyarrow")
    fsize = existing_path.stat().st_size
    print(f"  {existing_path.name}: {fsize/1e9:.2f} GB")

    # Tag aggressors
    print(f"\nTagging aggressors...")
    trades = tag_aggressor(merged)
    trades_path = PROC_ES / f"es_trades_tagged_{MONTH}.parquet"
    trades.to_parquet(trades_path, index=False, engine="pyarrow")
    n_buy = int(trades["is_buy_aggressor"].sum())
    print(f"  {len(trades):,} trades (buy={n_buy:,} sell={len(trades)-n_buy:,})")
    print(f"  {trades_path.name}: {trades_path.stat().st_size/1e6:.1f} MB")
    del trades

    # Verify
    print(f"\n{'='*70}")
    print(f"VERIFICATION")
    print(f"{'='*70}")
    ts_min = merged["ts_event"].min()
    ts_max = merged["ts_event"].max()
    dates = sorted(merged["ts_event"].dt.date.unique())
    print(f"  Time range: {ts_min} to {ts_max}")
    print(f"  Trading days: {len(dates)}")
    print(f"  Total events: {len(merged):,}")
    print(f"  Events/day: {len(merged)//len(dates):,}")

    # Hourly (Jan = EST, offset 5)
    df_copy = merged[["ts_event"]].copy()
    df_copy["hour_et"] = (df_copy["ts_event"] - pd.Timedelta(hours=5)).dt.hour
    hourly = df_copy.groupby("hour_et").size()
    total = len(merged)
    print(f"\n  Hourly distribution (ET):")
    for h in range(24):
        cnt = hourly.get(h, 0)
        pct = cnt / total * 100
        bar = "#" * int(pct * 2)
        print(f"    {h:>2}h  {cnt:>12,}  {pct:>5.1f}%  {bar}")

    gaps = [h for h in range(24) if h != 17 and hourly.get(h, 0) == 0]
    if gaps:
        print(f"  GAPS: {gaps}")
    else:
        print(f"  Coverage: COMPLETE")

    elapsed = time.time() - t_start
    print(f"\n  Total time: {elapsed:.1f}s ({elapsed/60:.1f} min)")
    print("=" * 70)

    del merged
    gc.collect()


if __name__ == "__main__":
    main()
