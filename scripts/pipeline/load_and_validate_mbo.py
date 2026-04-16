#!/usr/bin/env python3
"""
Load all ES MBO .dbn files, concatenate, validate, and save as parquet.
Expects unzipped .dbn files in subdirectories of the Unzipped folder.
"""
import time
import sys
from pathlib import Path
import databento as db
import numpy as np
import pandas as pd

UNZIPPED = Path(r"C:\Users\ttbea\OneDrive\Desktop\MBO_2025\raw_data_TO_MOVE\es\ES_2026-01_mbo\Unzipped")
OUT_PARQUET = Path(r"C:\Users\ttbea\OneDrive\Desktop\MBO_2025\processed\es\es_mbo_master.parquet")
OUT_REPORT = Path(r"C:\Users\ttbea\OneDrive\Desktop\MBO_2025\processed\es\data_validation_report.txt")

report = []
def p(s=""):
    print(s, flush=True)
    report.append(s)

def main():
    t0 = time.time()

    # ========== 1. Find all .dbn files ==========
    dbn_files = sorted([f for f in UNZIPPED.rglob("*.dbn") if f.is_file()])
    p(f"Found {len(dbn_files)} .dbn files in {UNZIPPED}")

    if not dbn_files:
        p("ERROR: No .dbn files found!")
        sys.exit(1)

    # ========== 2. Load all files ==========
    p()
    p("=" * 100)
    p("LOADING ALL .dbn FILES")
    p("=" * 100)

    all_dfs = []
    for i, f in enumerate(dbn_files):
        t1 = time.time()
        store = db.DBNStore.from_file(str(f))
        df = store.to_df()
        all_dfs.append(df)
        elapsed = time.time() - t1
        if (i + 1) % 20 == 0 or i == 0 or i == len(dbn_files) - 1:
            p(f"  [{i+1:>3}/{len(dbn_files)}] {f.name:55s}  {len(df):>10,} rows  ({elapsed:.1f}s)")

    p(f"\n  All files loaded in {time.time() - t0:.1f}s")

    # ========== 3. Concatenate and sort ==========
    p("\nConcatenating...")
    t_concat = time.time()
    master = pd.concat(all_dfs, ignore_index=False)
    p(f"  Concatenated: {len(master):,} rows in {time.time() - t_concat:.1f}s")

    # Reset index so ts_recv becomes a column, then sort by ts_event
    master = master.reset_index()  # ts_recv was the index
    p("Sorting by ts_event...")
    t_sort = time.time()
    master = master.sort_values("ts_event", kind="mergesort").reset_index(drop=True)
    p(f"  Sorted in {time.time() - t_sort:.1f}s")

    # ========== 4. Summary statistics ==========
    p()
    p("=" * 100)
    p("SUMMARY STATISTICS")
    p("=" * 100)

    p(f"\n  Total rows:        {len(master):,}")
    p(f"  Total columns:     {len(master.columns)}")
    p(f"  Columns:           {list(master.columns)}")
    p(f"  Memory usage:      {master.memory_usage(deep=True).sum() / 1e9:.2f} GB")

    # Date range
    ts_min = master["ts_event"].min()
    ts_max = master["ts_event"].max()
    p(f"\n  ts_event range:    {ts_min} to {ts_max}")
    ts_recv_min = master["ts_recv"].min()
    ts_recv_max = master["ts_recv"].max()
    p(f"  ts_recv range:     {ts_recv_min} to {ts_recv_max}")

    # Unique order_ids
    n_orders = master["order_id"].nunique()
    p(f"\n  Unique order_ids:  {n_orders:,}")

    # Action counts
    p(f"\n  ACTION counts:")
    action_counts = master["action"].value_counts()
    for act, cnt in action_counts.items():
        label = {"A": "Add", "C": "Cancel", "M": "Modify", "T": "Trade", "F": "Fill"}.get(act, act)
        p(f"    {act} ({label:>6}): {cnt:>12,}  ({cnt/len(master)*100:>5.1f}%)")

    # Side counts
    p(f"\n  SIDE counts:")
    side_counts = master["side"].value_counts()
    for s, cnt in side_counts.items():
        label = {"A": "Ask/Sell", "B": "Bid/Buy"}.get(s, s)
        p(f"    {s} ({label:>8}): {cnt:>12,}  ({cnt/len(master)*100:>5.1f}%)")

    # Trade-only stats
    trades = master[master["action"].isin(["T", "F"])]
    p(f"\n  TRADE messages (action=T or F): {len(trades):,}")
    if len(trades) > 0:
        p(f"    Trade price range: {trades['price'].min():.2f} to {trades['price'].max():.2f}")
        p(f"    Trade volume (sum of size): {trades['size'].sum():,} contracts")

    # Price range
    p(f"\n  PRICE range (all actions): {master['price'].min():.2f} to {master['price'].max():.2f}")
    # Check tick size
    prices = master["price"].dropna().unique()
    remainders = np.unique(np.round(prices % 0.25, 6))
    tick_ok = len(remainders) == 1 and remainders[0] == 0.0
    p(f"  Tick size check (all prices mod 0.25 == 0): {'PASS' if tick_ok else 'FAIL'}")
    if not tick_ok:
        p(f"    Unique remainders: {remainders[:20]}")

    # Size stats
    p(f"\n  SIZE stats:")
    p(f"    min={master['size'].min()}, max={master['size'].max()}, "
      f"mean={master['size'].mean():.2f}, median={master['size'].median():.0f}")
    size_dist = master["size"].value_counts().head(10)
    p(f"    Top 10 size values:")
    for sz, cnt in size_dist.items():
        p(f"      size={sz}: {cnt:>12,}  ({cnt/len(master)*100:.1f}%)")

    # Flags
    p(f"\n  FLAGS distribution:")
    for fl, cnt in master["flags"].value_counts().items():
        p(f"    {fl:>3}: {cnt:>12,}  ({cnt/len(master)*100:.1f}%)")

    # NULL checks
    p(f"\n  NULL / NaN counts per column:")
    has_nulls = False
    for col in master.columns:
        nc = master[col].isna().sum()
        if nc > 0:
            p(f"    {col:>20}: {nc:,} nulls ({nc/len(master)*100:.2f}%)")
            has_nulls = True
    if not has_nulls:
        p(f"    (none -- all columns fully populated)")

    # ========== 5. Data quality checks ==========
    p()
    p("=" * 100)
    p("DATA QUALITY CHECKS")
    p("=" * 100)

    # 5a. Duplicate rows
    p(f"\n  5a. Duplicate rows:")
    t_dup = time.time()
    n_dups = master.duplicated().sum()
    p(f"      Duplicates: {n_dups:,} ({time.time() - t_dup:.1f}s to check)")
    if n_dups > 0:
        p(f"      WARNING: {n_dups:,} duplicate rows found!")

    # 5b. Out-of-sequence timestamps
    p(f"\n  5b. Timestamp ordering (ts_event):")
    ts_diff = master["ts_event"].diff()
    n_backwards = (ts_diff < pd.Timedelta(0)).sum()
    p(f"      Backwards jumps in ts_event: {n_backwards:,}")
    if n_backwards > 0:
        p(f"      NOTE: Some backwards jumps are normal within the same nanosecond")
        p(f"            (multiple events at same exchange timestamp)")

    # Also check ts_recv ordering within each original file's data
    p(f"\n  5b2. Timestamp ordering (ts_recv):")
    ts_recv_diff = master["ts_recv"].diff()
    n_recv_back = (ts_recv_diff < pd.Timedelta(0)).sum()
    p(f"      Backwards jumps in ts_recv: {n_recv_back:,}")
    if n_recv_back > 0:
        p(f"      NOTE: Expected when merging files -- ts_recv order differs from ts_event order")

    # 5c. Orders with size <= 0
    p(f"\n  5c. Size validation:")
    n_zero = (master["size"] == 0).sum()
    n_neg = (master["size"] < 0).sum() if master["size"].dtype in ["int64", "int32", "float64"] else 0
    p(f"      Rows with size == 0: {n_zero:,}")
    p(f"      Rows with size < 0:  {n_neg:,}")

    # 5d. Trading date gaps
    p(f"\n  5d. Trading date coverage:")
    master["_date"] = master["ts_event"].dt.date
    trading_dates = sorted(master["_date"].unique())
    p(f"      Trading dates found: {len(trading_dates)}")
    p(f"      First date: {trading_dates[0]}")
    p(f"      Last date:  {trading_dates[-1]}")

    # Check for gaps (weekdays only)
    all_dates = []
    for d in trading_dates:
        p(f"        {d} ({d.strftime('%A'):>9s})")

    # Find expected weekdays
    from datetime import timedelta
    expected = set()
    d = trading_dates[0]
    while d <= trading_dates[-1]:
        if d.weekday() < 5:  # Monday-Friday
            expected.add(d)
        d += timedelta(days=1)

    actual = set(trading_dates)
    missing = sorted(expected - actual)
    extra = sorted(actual - expected)

    if missing:
        p(f"\n      Missing weekdays ({len(missing)}):")
        for d in missing:
            p(f"        {d} ({d.strftime('%A')})")
            # Check if known holiday
    else:
        p(f"\n      No missing weekdays (all business days covered)")

    if extra:
        p(f"      Weekend dates found ({len(extra)}): {extra}")

    # 5e. Rows per day
    p(f"\n  5e. Rows per trading day:")
    daily = master.groupby("_date").size()
    p(f"      {'Date':>12s}  {'Rows':>12s}  {'Trades(T+F)':>12s}")
    p(f"      {'-'*12}  {'-'*12}  {'-'*12}")
    daily_trades = master[master["action"].isin(["T", "F"])].groupby("_date").size()
    for d in trading_dates:
        n_rows = daily.get(d, 0)
        n_tr = daily_trades.get(d, 0)
        p(f"      {str(d):>12s}  {n_rows:>12,}  {n_tr:>12,}")
    p(f"      {'TOTAL':>12s}  {daily.sum():>12,}  {daily_trades.sum():>12,}")
    p(f"      {'MEAN':>12s}  {daily.mean():>12,.0f}  {daily_trades.mean():>12,.0f}")

    # 5f. Latency stats (ts_in_delta)
    p(f"\n  5f. Latency (ts_in_delta, nanoseconds):")
    delta = master["ts_in_delta"]
    p(f"      min={delta.min():,}, max={delta.max():,}")
    p(f"      mean={delta.mean():,.0f}, median={delta.median():,.0f}")
    p(f"      P1={np.percentile(delta, 1):,.0f}, P99={np.percentile(delta, 99):,.0f}")
    n_neg_delta = (delta < 0).sum()
    if n_neg_delta > 0:
        p(f"      WARNING: {n_neg_delta:,} rows with negative ts_in_delta")

    # Drop temp column before saving
    master.drop(columns=["_date"], inplace=True)

    # ========== 6. Save to parquet ==========
    p()
    p("=" * 100)
    p("SAVING TO PARQUET")
    p("=" * 100)

    t_save = time.time()
    master.to_parquet(OUT_PARQUET, index=False, engine="pyarrow")
    save_time = time.time() - t_save
    file_size = OUT_PARQUET.stat().st_size
    p(f"  Saved: {OUT_PARQUET}")
    p(f"  File size: {file_size:,} bytes ({file_size/1e9:.2f} GB)")
    p(f"  Save time: {save_time:.1f}s")
    p(f"  Rows: {len(master):,}")
    p(f"  Columns: {list(master.columns)}")

    # ========== 7. Final summary ==========
    total_time = time.time() - t0
    p()
    p("=" * 100)
    p(f"COMPLETE -- Total time: {total_time:.1f}s ({total_time/60:.1f} min)")
    p("=" * 100)

    # Save report
    with open(OUT_REPORT, "w", encoding="utf-8") as f:
        f.write("\n".join(report))
    print(f"\nValidation report saved to: {OUT_REPORT}")

if __name__ == "__main__":
    main()
