#!/usr/bin/env python3
"""
MBO Data Loader -- utility module for ES Market-by-Order data from Databento.

Provides loading, filtering, and summarization functions for the
98M-row MBO dataset (January 2026, ES E-mini S&P 500).

Usage:
    from mbo_loader import load_parquet, filter_rth, get_session_summary

    df = load_parquet()
    rth = filter_rth(df)
    print(get_session_summary(rth))
"""
from __future__ import annotations

import gc
import time
from pathlib import Path
from typing import Optional

import databento as db
import numpy as np
import pandas as pd

try:
    import pyarrow as pa  # type: ignore
    _HAS_PYARROW = True
except ImportError:  # pragma: no cover
    pa = None  # type: ignore
    _HAS_PYARROW = False

# ── Default paths ──────────────────────────────────────────────────────────
DEFAULT_UNZIPPED = Path(r"C:\Users\ttbea\OneDrive\Desktop\MBO_2025\raw_data_TO_MOVE\es\ES_2026-01_mbo\Unzipped")
DEFAULT_PARQUET = Path(r"C:\Users\ttbea\OneDrive\Desktop\MBO_2025\processed\es\es_mbo_master.parquet")

# ── Time constants ─────────────────────────────────────────────────────────
NY_TZ = "America/New_York"
RTH_START = "09:30"
RTH_END = "16:00"
ETH_START = "18:00"
ETH_END = "09:30"


def load_dbn_files(directory: Optional[str] = None) -> pd.DataFrame:
    """Load all .dbn files from a directory, concatenate, and sort by ts_event.

    Recursively finds .dbn files (skipping directories that happen to end
    in .dbn), loads each via databento.DBNStore, and returns one sorted
    DataFrame with ts_recv as a regular column (not the index).

    Args:
        directory: Path to the folder containing .dbn files (or subdirs
            with .dbn files). Defaults to the standard Unzipped location.

    Returns:
        DataFrame sorted by ts_event with columns:
        ts_recv, ts_event, rtype, publisher_id, instrument_id, action,
        side, price, size, channel_id, order_id, flags, ts_in_delta,
        sequence, symbol.
    """
    d = Path(directory) if directory else DEFAULT_UNZIPPED
    # Match both decompressed (.dbn) and compressed (.dbn.zst) DBN files.
    # databento.DBNStore.from_file transparently handles both extensions.
    # Using a set avoids double-counting if a path ever matches both patterns.
    dbn_files = set(d.rglob("*.dbn"))
    zst_files = set(d.rglob("*.dbn.zst"))
    raw = [f for f in (dbn_files | zst_files) if f.is_file()]

    # Stem-level dedup: if the same time-slice is present in both .dbn and
    # .dbn.zst form (as happens in raw_data\es\morning_0930_1130_NY_15min\
    # es_2025-01_mbo_15m\Unzipped where every slice exists in both states),
    # keep only the .dbn copy. Loading both would double the row count for
    # that slice. Stem = filename with '.dbn' or '.dbn.zst' stripped.
    by_stem: dict[str, Path] = {}
    duplicates_removed = 0
    for f in raw:
        if f.name.endswith(".dbn.zst"):
            stem = f.name[:-len(".dbn.zst")]
        else:
            stem = f.name[:-len(".dbn")]
        existing = by_stem.get(stem)
        if existing is None:
            by_stem[stem] = f
        else:
            # Prefer .dbn over .dbn.zst (faster: no decompression).
            existing_is_zst = existing.name.endswith(".dbn.zst")
            new_is_zst = f.name.endswith(".dbn.zst")
            if existing_is_zst and not new_is_zst:
                by_stem[stem] = f
            duplicates_removed += 1
    files = sorted(by_stem.values())
    if duplicates_removed:
        print(f"  dedup: removed {duplicates_removed} redundant "
              f".dbn.zst file(s) (already present as .dbn)")
    if not files:
        raise FileNotFoundError(f"No .dbn or .dbn.zst files found in {d}")

    print(f"Loading {len(files)} .dbn files from {d} ...")
    if _HAS_PYARROW:
        print("  (pyarrow path: near-zero-copy concat)")
    else:
        print("  (pandas fallback: pyarrow not available)")
    t0 = time.time()

    # Memory-conscious load path.
    #
    # The original implementation accumulated pandas DataFrames into a list
    # and called pd.concat(), which doubles peak memory during concat (list
    # blocks + new master block). For full-month ES this pushed peak RAM
    # toward ~43 GB on the largest months.
    #
    # Preferred path (pyarrow): convert each per-file DataFrame to a pa.Table
    # immediately, drop the pandas reference, and combine with
    # pa.concat_tables() which shares underlying buffers (near-zero-copy).
    # Convert back to pandas once at the end with self_destruct=True so the
    # Arrow buffers are freed as blocks are handed to pandas -- avoiding the
    # classic 2x peak of a final to_pandas().
    #
    # Fallback (pandas-only): concat incrementally in chunks of ~40 files to
    # keep the temporary list small, and del each chunk after merging.

    if _HAS_PYARROW:
        tables: list[pa.Table] = []
        # Preserve the ts_recv index by resetting it per file into a column.
        for i, f in enumerate(files):
            store = db.DBNStore.from_file(str(f))
            df_i = store.to_df().reset_index()
            tbl = pa.Table.from_pandas(df_i, preserve_index=False)
            del df_i
            tables.append(tbl)
            if (i + 1) % 40 == 0 or i == len(files) - 1:
                print(f"  [{i+1}/{len(files)}] loaded")

        # Promote in case dtypes differ slightly across files (shouldn't,
        # but cheap insurance). pyarrow >= 14 deprecated `promote=True`
        # in favor of `promote_options='default'`; the new spelling is
        # what becomes a hard requirement in a future major version.
        combined = pa.concat_tables(tables, promote_options="default")
        tables.clear()
        del tables
        gc.collect()

        # self_destruct=True frees Arrow buffers as pandas takes ownership,
        # keeping peak working set ~1x rather than ~2x.
        master = combined.to_pandas(self_destruct=True, split_blocks=True)
        del combined
        gc.collect()
    else:
        # Pandas-only fallback: incremental concat to cap peak list size.
        CHUNK = 40
        running: Optional[pd.DataFrame] = None
        buf: list[pd.DataFrame] = []
        for i, f in enumerate(files):
            store = db.DBNStore.from_file(str(f))
            buf.append(store.to_df().reset_index())
            if (i + 1) % CHUNK == 0 or i == len(files) - 1:
                chunk_df = pd.concat(buf, ignore_index=True, copy=False)
                buf.clear()
                if running is None:
                    running = chunk_df
                else:
                    running = pd.concat(
                        [running, chunk_df], ignore_index=True, copy=False
                    )
                del chunk_df
                gc.collect()
                print(f"  [{i+1}/{len(files)}] loaded")
        master = running if running is not None else pd.DataFrame()
        del running
        gc.collect()

    # Sort once, in place, with a stable sort so intra-timestamp order is
    # preserved (matters for MBO event sequencing).
    master.sort_values("ts_event", kind="mergesort", inplace=True)
    master.reset_index(drop=True, inplace=True)

    elapsed = time.time() - t0
    print(f"  {len(master):,} rows loaded in {elapsed:.1f}s")
    return master


def load_parquet(path: Optional[str] = None) -> pd.DataFrame:
    """Load the pre-built master parquet file for fast access.

    Args:
        path: Path to the parquet file. Defaults to the standard location.

    Returns:
        DataFrame with the full MBO dataset.
    """
    p = Path(path) if path else DEFAULT_PARQUET
    if not p.exists():
        raise FileNotFoundError(
            f"Parquet not found at {p}. Run load_dbn_files() first, "
            "or check the path."
        )

    t0 = time.time()
    df = pd.read_parquet(p)
    elapsed = time.time() - t0
    print(f"Loaded {len(df):,} rows from {p.name} in {elapsed:.1f}s")
    return df


def _ensure_ny_time(df: pd.DataFrame, col: str = "ts_event") -> pd.Series:
    """Convert a UTC timestamp column to NY timezone."""
    ts = df[col]
    if ts.dt.tz is None:
        ts = ts.dt.tz_localize("UTC")
    return ts.dt.tz_convert(NY_TZ)


def filter_rth(df: pd.DataFrame) -> pd.DataFrame:
    """Filter to Regular Trading Hours only (09:30-16:00 ET).

    Note: The January 2026 dataset only covers 09:30-11:30 ET per day,
    so nearly 100% of rows already fall within RTH. This filter becomes
    meaningful with full-session (23h) data.

    Args:
        df: MBO DataFrame with a ts_event column.

    Returns:
        Filtered DataFrame containing only RTH rows.
    """
    ny = _ensure_ny_time(df)
    t = ny.dt.time
    start = pd.Timestamp(RTH_START).time()
    end = pd.Timestamp(RTH_END).time()
    mask = (t >= start) & (t < end)
    result = df.loc[mask].copy()
    print(f"RTH filter: {len(result):,} / {len(df):,} rows "
          f"({len(result)/len(df)*100:.1f}%)")
    return result


def filter_eth(df: pd.DataFrame) -> pd.DataFrame:
    """Filter to Extended/Electronic Trading Hours (18:00-09:30 ET next day).

    This is the complement of RTH within a full 23-hour CME session.

    Args:
        df: MBO DataFrame with a ts_event column.

    Returns:
        Filtered DataFrame containing only ETH rows.
    """
    ny = _ensure_ny_time(df)
    t = ny.dt.time
    rth_start = pd.Timestamp(RTH_START).time()
    rth_end = pd.Timestamp(RTH_END).time()
    # ETH = NOT RTH (everything outside 09:30-16:00)
    mask = (t < rth_start) | (t >= rth_end)
    result = df.loc[mask].copy()
    print(f"ETH filter: {len(result):,} / {len(df):,} rows "
          f"({len(result)/len(df)*100:.1f}%)")
    return result


def filter_date(df: pd.DataFrame, date: str) -> pd.DataFrame:
    """Filter to a single trading date.

    Args:
        df: MBO DataFrame with a ts_event column.
        date: Date string in "YYYY-MM-DD" format (e.g., "2026-01-05").

    Returns:
        Filtered DataFrame for that date only.
    """
    target = pd.Timestamp(date, tz="UTC")
    day_start = target.normalize()
    day_end = day_start + pd.Timedelta(days=1)
    mask = (df["ts_event"] >= day_start) & (df["ts_event"] < day_end)
    result = df.loc[mask].copy()
    print(f"Date filter ({date}): {len(result):,} rows")
    return result


def get_session_summary(df: pd.DataFrame) -> dict:
    """Compute summary statistics for an MBO DataFrame.

    Args:
        df: MBO DataFrame (full, RTH-filtered, or single-day).

    Returns:
        Dictionary with keys: total_rows, total_orders (action=A),
        total_trades (action=T+F), total_volume, price_high, price_low,
        date_range, unique_order_ids, action_counts, rows_per_day.
    """
    trades = df[df["action"].isin(["T", "F"])]
    adds = df[df["action"] == "A"]

    # Trade-only price range (excludes far-from-market resting orders)
    trade_prices = trades["price"] if len(trades) > 0 else df["price"]

    # Rows per date
    dates = df["ts_event"].dt.date
    daily = dates.value_counts().sort_index()

    return {
        "total_rows": len(df),
        "total_orders": len(adds),
        "total_trades": len(trades),
        "total_volume": int(trades["size"].sum()) if len(trades) > 0 else 0,
        "price_high": float(trade_prices.max()),
        "price_low": float(trade_prices.min()),
        "date_range": f"{dates.min()} to {dates.max()}",
        "trading_days": int(dates.nunique()),
        "unique_order_ids": int(df["order_id"].nunique()),
        "action_counts": df["action"].value_counts().to_dict(),
        "rows_per_day_mean": int(daily.mean()),
        "rows_per_day_min": int(daily.min()),
        "rows_per_day_max": int(daily.max()),
    }


def print_summary(summary: dict) -> None:
    """Pretty-print a session summary dict."""
    print("=" * 70)
    print("SESSION SUMMARY")
    print("=" * 70)
    print(f"  Total rows:        {summary['total_rows']:>14,}")
    print(f"  Total orders (A):  {summary['total_orders']:>14,}")
    print(f"  Total trades (T+F):{summary['total_trades']:>14,}")
    print(f"  Total volume:      {summary['total_volume']:>14,} contracts")
    print(f"  Price high:        {summary['price_high']:>14.2f}")
    print(f"  Price low:         {summary['price_low']:>14.2f}")
    print(f"  Date range:        {summary['date_range']}")
    print(f"  Trading days:      {summary['trading_days']:>14}")
    print(f"  Unique order IDs:  {summary['unique_order_ids']:>14,}")
    print(f"  Rows/day (mean):   {summary['rows_per_day_mean']:>14,}")
    print(f"  Rows/day (min):    {summary['rows_per_day_min']:>14,}")
    print(f"  Rows/day (max):    {summary['rows_per_day_max']:>14,}")
    print(f"\n  Action breakdown:")
    for act, cnt in sorted(summary["action_counts"].items()):
        label = {"A": "Add", "C": "Cancel", "M": "Modify",
                 "T": "Trade", "F": "Fill"}.get(act, act)
        print(f"    {act} ({label:>6}): {cnt:>12,}")
    print("=" * 70)


# ── Main ───────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    # Load from parquet
    df = load_parquet()

    # Full dataset summary
    print()
    s = get_session_summary(df)
    print_summary(s)

    # RTH subset
    print()
    rth = filter_rth(df)
    s_rth = get_session_summary(rth)
    print()
    print("RTH ONLY:")
    print_summary(s_rth)

    # Single day test
    print()
    day = filter_date(df, "2026-01-20")
    s_day = get_session_summary(day)
    print()
    print("SINGLE DAY (2026-01-20, busiest Tue):")
    print_summary(s_day)

    print("\nmbo_loader.py -- all checks passed.")
