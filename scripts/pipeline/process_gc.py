#!/usr/bin/env python3
"""
Process GC (Gold COMEX) MBO data — full Globex session.

For each month (Jan-Dec 2025):
  1. Load overnight (18:00-08:20 ET) and day (08:20-17:00 ET) .dbn.zst files
  2. Merge into full-session MBO parquet
  3. Tag trades with aggressor side
  4. Reconstruct 1-second L2 order book snapshots (5-level)
  5. Verify completeness

GC specs:
  - Tick size: $0.10/oz ($10.00 per tick, 100 oz/contract)
  - Full Globex session: 18:00 ET prev day - 17:00 ET (23 hours)
  - Settlement break: 17:00-18:00 ET

Usage:
    python process_gc.py                       # process all months
    python process_gc.py 2025-01               # process single month
    python process_gc.py 2025-01 --load-only   # skip book reconstruction
"""
from __future__ import annotations

import gc as gc_collect
import sys
import time
import traceback
from pathlib import Path

import databento as db
import numpy as np
import pandas as pd
from sortedcontainers import SortedDict

sys.stdout.reconfigure(encoding="utf-8")

# ── Paths ──────────────────────────────────────────────────────────────
PROJECT  = Path(r"C:\Users\ttbea\OneDrive\Desktop\MBO_2025")
RAW_GC   = PROJECT / "raw_data" / "gc"
PROC_GC  = PROJECT / "processed" / "gc"
PROC_GC.mkdir(parents=True, exist_ok=True)

OV_DIR = RAW_GC / "overnight_1800-0820"
DAY_DIR = RAW_GC / "day_0820-1700"

# GC instrument specs
GC_TICK = 0.10          # $0.10/oz
GC_TICK_VALUE = 10.00   # $10.00 per tick (100 oz * $0.10)
CONTRACT_SIZE = 100     # troy ounces

SNAP_INTERVAL = 1.0     # seconds
SNAP_LEVELS   = 5

ALL_MONTHS = [f"2025-{m:02d}" for m in range(1, 13)]


# ═══════════════════════════════════════════════════════════════
#  Load .dbn.zst files — day-by-day (memory safe)
# ═══════════════════════════════════════════════════════════════

def load_dbn_file(filepath: Path) -> pd.DataFrame:
    """Load a single .dbn/.dbn.zst file into a DataFrame."""
    store = db.DBNStore.from_file(str(filepath))
    df = store.to_df().reset_index()
    return df


def find_files_for_date(directory: Path, date_str: str) -> list[Path]:
    """Find all .dbn.zst files whose filename contains date_str."""
    if not directory.exists():
        return []
    return sorted([f for f in directory.iterdir()
                   if f.is_file() and date_str in f.name
                   and f.name.endswith((".dbn", ".dbn.zst"))])


def get_month_dates(ov_dir: Path, day_dir: Path) -> list[str]:
    """Get sorted unique date strings from filenames in both directories."""
    dates = set()
    for d in [ov_dir, day_dir]:
        if not d.exists():
            continue
        for f in d.iterdir():
            if f.is_file() and f.name.endswith((".dbn", ".dbn.zst")):
                # Filename: GC_2025-01-02_mbo_....dbn.zst
                parts = f.name.split("_")
                if len(parts) >= 2:
                    dates.add(parts[1])  # "2025-01-02"
    return sorted(dates)


# ═══════════════════════════════════════════════════════════════
#  Order book reconstruction
# ═══════════════════════════════════════════════════════════════

class OrderBook:
    def __init__(self):
        self._bids = SortedDict()
        self._asks = SortedDict()
        self._orders = {}
        self._bid_sizes = {}
        self._ask_sizes = {}
        self.events_processed = 0
        self.unknown_order_events = 0

    def process_event(self, action, side, order_id, price, size):
        self.events_processed += 1
        if action == "A":
            self._add(side, order_id, price, size)
        elif action == "C":
            self._remove(order_id)
        elif action == "M":
            self._modify(side, order_id, price, size)
        elif action in ("T", "F"):
            self._trade(order_id, size)

    def _add(self, side, oid, price, size):
        if oid in self._orders:
            self._remove(oid)
        self._orders[oid] = (side, price)
        key = -price if side == "B" else price
        book = self._bids if side == "B" else self._asks
        sizes = self._bid_sizes if side == "B" else self._ask_sizes
        if key not in book:
            book[key] = {}
        book[key][oid] = size
        sizes[price] = sizes.get(price, 0) + size

    def _remove(self, oid):
        if oid not in self._orders:
            self.unknown_order_events += 1
            return
        side, price = self._orders.pop(oid)
        key = -price if side == "B" else price
        book = self._bids if side == "B" else self._asks
        sizes = self._bid_sizes if side == "B" else self._ask_sizes
        if key in book and oid in book[key]:
            sz = book[key].pop(oid)
            sizes[price] = sizes.get(price, 0) - sz
            if sizes.get(price, 0) <= 0:
                sizes.pop(price, None)
            if not book[key]:
                del book[key]

    def _modify(self, side, oid, price, size):
        if oid not in self._orders:
            self.unknown_order_events += 1
            self._add(side, oid, price, size)
            return
        old_side, old_price = self._orders[oid]
        if old_price != price or old_side != side:
            self._remove(oid)
            self._add(side, oid, price, size)
        else:
            key = -price if side == "B" else price
            book = self._bids if side == "B" else self._asks
            sizes = self._bid_sizes if side == "B" else self._ask_sizes
            if key in book and oid in book[key]:
                old = book[key][oid]
                book[key][oid] = size
                sizes[price] = sizes.get(price, 0) - old + size
                if sizes.get(price, 0) <= 0:
                    sizes.pop(price, None)

    def _trade(self, oid, trade_size):
        if oid not in self._orders:
            self.unknown_order_events += 1
            return
        side, price = self._orders[oid]
        key = -price if side == "B" else price
        book = self._bids if side == "B" else self._asks
        sizes = self._bid_sizes if side == "B" else self._ask_sizes
        if key in book and oid in book[key]:
            current = book[key][oid]
            new_size = current - trade_size
            if new_size <= 0:
                book[key].pop(oid)
                self._orders.pop(oid, None)
                sizes[price] = sizes.get(price, 0) - current
                if sizes.get(price, 0) <= 0:
                    sizes.pop(price, None)
                if not book[key]:
                    del book[key]
            else:
                book[key][oid] = new_size
                sizes[price] = sizes.get(price, 0) - trade_size
                if sizes.get(price, 0) <= 0:
                    sizes.pop(price, None)

    def snapshot(self, levels=5):
        row = {}
        bid_keys = list(self._bids.keys())
        for i in range(levels):
            idx = i + 1
            if i < len(bid_keys):
                p = -bid_keys[i]
                row[f"bid_price_{idx}"] = p
                row[f"bid_size_{idx}"] = self._bid_sizes.get(p, 0)
            else:
                row[f"bid_price_{idx}"] = np.nan
                row[f"bid_size_{idx}"] = 0
        ask_keys = list(self._asks.keys())
        for i in range(levels):
            idx = i + 1
            if i < len(ask_keys):
                p = ask_keys[i]
                row[f"ask_price_{idx}"] = p
                row[f"ask_size_{idx}"] = self._ask_sizes.get(p, 0)
            else:
                row[f"ask_price_{idx}"] = np.nan
                row[f"ask_size_{idx}"] = 0
        bp = row.get("bid_price_1")
        ap = row.get("ask_price_1")
        if bp and ap and not np.isnan(bp) and not np.isnan(ap):
            row["spread"] = ap - bp
            row["mid_price"] = (bp + ap) / 2.0
        else:
            row["spread"] = np.nan
            row["mid_price"] = np.nan
        bt = sum(row.get(f"bid_size_{i+1}", 0) for i in range(levels))
        at = sum(row.get(f"ask_size_{i+1}", 0) for i in range(levels))
        row["book_imbalance"] = (bt - at) / (bt + at) if (bt + at) > 0 else 0.0
        return row


def filter_front_month(df: pd.DataFrame) -> pd.DataFrame:
    """Filter to the most active instrument_id (front-month contract).

    GC data contains multiple contract months (e.g., GCG5 and GCJ5).
    We keep only the one with the most events per day to avoid mixing
    price levels from different contracts in the order book.
    """
    if "instrument_id" not in df.columns or df["instrument_id"].nunique() <= 1:
        return df

    # Pick the instrument_id with the most rows
    counts = df["instrument_id"].value_counts()
    front_id = counts.index[0]
    n_removed = len(df) - counts.iloc[0]
    if n_removed > 0:
        df = df[df["instrument_id"] == front_id].copy()
    return df


def reconstruct_day(df, date_str, interval=1.0, levels=5):
    """Reconstruct book for one day, producing 1-sec snapshots.

    Handles gaps (weekends, settlement breaks) by skipping forward
    rather than generating thousands of stale snapshots.
    """
    if len(df) == 0:
        return pd.DataFrame()

    book = OrderBook()
    snapshots = []
    interval_ns = int(interval * 1e9)
    max_gap_ns = 60 * 1e9  # skip gaps > 60 seconds

    ts_events = df["ts_event"].values
    actions = df["action"].values
    sides = df["side"].values
    order_ids = df["order_id"].values
    prices = df["price"].values
    sizes = df["size"].values
    n = len(df)

    next_snap = ts_events[0] + np.timedelta64(interval_ns, "ns")

    for i in range(n):
        ts = ts_events[i]

        # If there's a large gap (weekend, settlement break), jump forward
        gap = (ts - next_snap).astype("int64")
        if gap > max_gap_ns:
            # Take one snapshot at the boundary, then jump
            snap = book.snapshot(levels)
            snap["timestamp"] = pd.Timestamp(next_snap)
            snapshots.append(snap)
            next_snap = ts  # jump to current event time

        while ts >= next_snap:
            snap = book.snapshot(levels)
            snap["timestamp"] = pd.Timestamp(next_snap)
            snapshots.append(snap)
            next_snap += np.timedelta64(interval_ns, "ns")

        book.process_event(
            str(actions[i]), str(sides[i]), int(order_ids[i]),
            float(prices[i]), int(sizes[i])
        )

    if snapshots:
        snap = book.snapshot(levels)
        snap["timestamp"] = pd.Timestamp(ts_events[-1])
        snapshots.append(snap)

    return pd.DataFrame(snapshots)


# ═══════════════════════════════════════════════════════════════
#  Main processing
# ═══════════════════════════════════════════════════════════════

def fmt(nbytes):
    if nbytes >= 1e9: return f"{nbytes/1e9:.2f} GB"
    if nbytes >= 1e6: return f"{nbytes/1e6:.1f} MB"
    return f"{nbytes/1e3:.1f} KB"


def process_month(month: str, skip_recon: bool = False):
    """Full pipeline for one GC month: load, merge, tag, reconstruct."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    print(f"\n{'='*70}")
    print(f"PROCESSING GC {month}")
    print(f"{'='*70}")
    t_month = time.time()

    month_tag = f"gc_{month}_mbo"
    ov_dir = OV_DIR / month_tag
    day_dir = DAY_DIR / month_tag

    all_dates = get_month_dates(ov_dir, day_dir)
    if not all_dates:
        print(f"  No data found for {month}, skipping")
        return None

    print(f"  Dates: {len(all_dates)} ({all_dates[0]} to {all_dates[-1]})")

    # ── Process day by day ──
    print(f"\n  Loading and merging day by day...")
    tmp_dir = PROC_GC / f"_tmp_{month}"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    total_ov = 0
    total_day = 0
    total_merged = 0
    total_dupes = 0
    sample_prices = []

    for i, date_str in enumerate(all_dates):
        t0 = time.time()

        # Load overnight files for this date
        ov_files = find_files_for_date(ov_dir, date_str)
        ov_dfs = [load_dbn_file(f) for f in ov_files]
        ov = pd.concat(ov_dfs, ignore_index=True) if ov_dfs else pd.DataFrame()
        n_ov = len(ov)
        del ov_dfs

        # Load day session files for this date
        day_files = find_files_for_date(day_dir, date_str)
        day_dfs = [load_dbn_file(f) for f in day_files]
        day = pd.concat(day_dfs, ignore_index=True) if day_dfs else pd.DataFrame()
        n_day = len(day)
        del day_dfs

        # Collect sample prices from early dates
        if len(sample_prices) < 5:
            for df_tmp in [ov, day]:
                if len(df_tmp) > 0:
                    trades_tmp = df_tmp[df_tmp["action"] == "T"]
                    if len(trades_tmp) > 0:
                        sample_prices.extend(trades_tmp["price"].head(5).tolist())

        # Merge overnight + day for this date
        parts = [df for df in [ov, day] if len(df) > 0]
        del ov, day

        if not parts:
            continue

        day_merged = pd.concat(parts, ignore_index=True)
        del parts

        day_merged.sort_values("ts_event", kind="mergesort", inplace=True)
        n_before = len(day_merged)
        day_merged.drop_duplicates(subset=["ts_event", "order_id", "action"],
                                    keep="first", inplace=True)
        day_merged.reset_index(drop=True, inplace=True)
        n_dupes = n_before - len(day_merged)

        # Save per-day parquet
        day_path = tmp_dir / f"day_{date_str}.parquet"
        day_merged.to_parquet(day_path, index=False, engine="pyarrow")

        # Reconstruct book inline (fresh book per day, no cross-day bleed)
        snap_df = None
        if not skip_recon:
            front = filter_front_month(day_merged)
            snaps = reconstruct_day(front, date_str,
                                     interval=SNAP_INTERVAL, levels=SNAP_LEVELS)
            if len(snaps) > 0:
                snap_path = tmp_dir / f"snap_{date_str}.parquet"
                snaps.to_parquet(snap_path, index=False, engine="pyarrow")
                avg_spr = snaps["spread"].dropna().mean()
                snap_info = f"snaps={len(snaps):>6,} spread=${avg_spr:.2f}"
            else:
                snap_info = "snaps=0"
            del front, snaps
        else:
            snap_info = ""

        total_ov += n_ov
        total_day += n_day
        total_merged += len(day_merged)
        total_dupes += n_dupes

        elapsed = time.time() - t0
        recon_str = f"  {snap_info}" if snap_info else ""
        print(f"    {i+1:>2}/{len(all_dates)} {date_str}: "
              f"ov={n_ov:>8,} day={n_day:>8,} "
              f"merged={len(day_merged):>9,} dupes={n_dupes:>5,} "
              f"{elapsed:.1f}s{recon_str}")

        del day_merged
        gc_collect.collect()

    # ── Merge all per-day parquets into master ──
    print(f"\n  Merging {len(all_dates)} daily parquets...")
    day_files = sorted(tmp_dir.glob("day_*.parquet"))

    existing_path = PROC_GC / f"gc_mbo_{month}.parquet"
    writer = None
    total_rows_written = 0

    for f in day_files:
        table = pq.read_table(str(f))
        if writer is None:
            writer = pq.ParquetWriter(str(existing_path), table.schema)
        writer.write_table(table)
        total_rows_written += table.num_rows
        del table

    if writer is not None:
        writer.close()

    fsize = existing_path.stat().st_size
    print(f"    Saved: {existing_path.name} ({fmt(fsize)})")
    print(f"    Total rows: {total_rows_written:,}")

    # Clean up day parquets (keep snap files for merging later)
    for f in day_files:
        f.unlink()

    # ── Tag aggressors ──
    print(f"\n  Tagging aggressors...")
    t0 = time.time()
    trades_table = pq.read_table(str(existing_path), filters=[("action", "=", "T")])
    trades_df = trades_table.to_pandas()
    del trades_table

    trades_df["aggressor_side"] = trades_df["side"].map(
        {"B": "BUY_AGGRESSOR", "A": "SELL_AGGRESSOR"}
    )
    trades_df["is_buy_aggressor"] = trades_df["side"] == "B"
    still_na = trades_df["aggressor_side"].isna()
    if still_na.any():
        trades_df.loc[still_na, "aggressor_side"] = "UNKNOWN"
        trades_df.loc[still_na, "is_buy_aggressor"] = False

    n_trades = len(trades_df)
    n_buy = int(trades_df["is_buy_aggressor"].sum())
    trades_path = PROC_GC / f"gc_trades_tagged_{month}.parquet"
    trades_df.to_parquet(trades_path, index=False, engine="pyarrow")
    print(f"    Trades: {n_trades:,} (buy={n_buy:,} sell={n_trades-n_buy:,}) "
          f"in {time.time()-t0:.1f}s")
    print(f"    Saved: {trades_path.name} ({fmt(trades_path.stat().st_size)})")

    # Zero-size events
    n_zero_size = 0
    for f_path in sorted((PROC_GC / f"gc_mbo_{month}.parquet",)):
        tbl = pq.read_table(str(f_path), columns=["size"])
        sizes = tbl.column("size").to_pylist()
        n_zero_size = sum(1 for s in sizes if s == 0)
        del tbl, sizes
    zero_pct = n_zero_size / total_rows_written * 100 if total_rows_written > 0 else 0

    del trades_df
    gc_collect.collect()

    # ── Merge per-day snapshots (already built inline above) ──
    if skip_recon:
        print(f"\n  Book reconstruction: SKIPPED (--load-only)")
        all_snap_rows = 0
        avg_spread_ticks = float("nan")
        avg_depth = float("nan")
    else:
        print(f"\n  Merging daily snapshots...")
        snap_files = sorted(tmp_dir.glob("snap_*.parquet"))

        if snap_files:
            snap_tables = [pq.read_table(str(f)) for f in snap_files]
            master_snap = pa.concat_tables(snap_tables)
            snap_path = PROC_GC / f"gc_snapshots_{month}.parquet"
            pq.write_table(master_snap, str(snap_path))

            # Compute stats
            snap_df = master_snap.to_pandas()
            spreads = snap_df["spread"].dropna()
            avg_spread_ticks = spreads.mean() / GC_TICK if len(spreads) > 0 else float("nan")

            bid_cols = [f"bid_size_{i}" for i in range(1, SNAP_LEVELS + 1)]
            ask_cols = [f"ask_size_{i}" for i in range(1, SNAP_LEVELS + 1)]
            avg_bid_depth = snap_df[bid_cols].sum(axis=1).mean()
            avg_ask_depth = snap_df[ask_cols].sum(axis=1).mean()
            avg_depth = (avg_bid_depth + avg_ask_depth) / 2

            all_snap_rows = len(snap_df)

            print(f"    Saved: {snap_path.name} ({fmt(snap_path.stat().st_size)})")
            print(f"    Total snapshots: {all_snap_rows:,}")

            del snap_df, master_snap, snap_tables
        else:
            all_snap_rows = 0
            avg_spread_ticks = float("nan")
            avg_depth = float("nan")

    # Clean up remaining temp files
    if tmp_dir.exists():
        for f in tmp_dir.glob("*.parquet"):
            f.unlink()
        tmp_dir.rmdir()

    # ── Print summary stats ──
    elapsed_total = time.time() - t_month
    n_days = len(all_dates)

    print(f"\n  {'─'*50}")
    print(f"  GC {month} SUMMARY")
    print(f"  {'─'*50}")
    print(f"    Total MBO events:     {total_rows_written:,}")
    print(f"    Total trades:         {n_trades:,}")
    print(f"    Zero-size events:     {n_zero_size:,} ({zero_pct:.1f}%)")
    print(f"    Trading days:         {n_days}")
    print(f"    Sample prices:        {sample_prices[:5]}")
    print(f"    Avg spread (ticks):   {avg_spread_ticks:.2f}")
    print(f"    Avg book depth/side:  {avg_depth:.1f}")
    print(f"    Trades/day avg:       {n_trades // max(n_days, 1):,}")
    print(f"    Overnight events:     {total_ov:,}")
    print(f"    Day session events:   {total_day:,}")
    print(f"    Duplicates removed:   {total_dupes:,}")
    print(f"    Elapsed:              {elapsed_total:.1f}s ({elapsed_total/60:.1f} min)")
    print(f"  {'─'*50}")

    gc_collect.collect()

    return {
        "month": month,
        "total_rows": total_rows_written,
        "trades": n_trades,
        "days": n_days,
        "overnight": total_ov,
        "day_session": total_day,
        "dupes": total_dupes,
        "elapsed_min": round(elapsed_total / 60, 1),
    }


# ═══════════════════════════════════════════════════════════════
#  CLI
# ═══════════════════════════════════════════════════════════════

if __name__ == "__main__":
    t_start = time.perf_counter()

    print("=" * 70)
    print("GC (GOLD) MBO PROCESSING PIPELINE")
    print(f"  Tick: ${GC_TICK}/oz = ${GC_TICK_VALUE}/tick ({CONTRACT_SIZE} oz/contract)")
    print("=" * 70)

    skip_recon = "--load-only" in sys.argv
    target_month = None
    for arg in sys.argv[1:]:
        if arg.startswith("2025-"):
            target_month = arg

    if target_month:
        months = [target_month]
    else:
        months = ALL_MONTHS

    print(f"  Months: {', '.join(months)}")
    print(f"  Skip reconstruction: {skip_recon}")
    print(f"  Raw data: {RAW_GC}")
    print(f"  Output:   {PROC_GC}")

    summaries = []
    for month in months:
        try:
            s = process_month(month, skip_recon=skip_recon)
            if s:
                summaries.append(s)
        except Exception as e:
            print(f"\n  FATAL ERROR on {month}: {e}")
            traceback.print_exc()

    # Summary table
    if len(summaries) > 1:
        print(f"\n{'='*70}")
        print("SUMMARY")
        print(f"{'='*70}")
        print(f"  {'Month':>8}  {'Events':>12}  {'Trades':>10}  "
              f"{'Days':>5}  {'OV':>10}  {'Day':>10}  {'Time':>6}")
        for s in summaries:
            print(f"  {s['month']:>8}  {s['total_rows']:>12,}  "
                  f"{s['trades']:>10,}  {s['days']:>5}  "
                  f"{s['overnight']:>10,}  {s['day_session']:>10,}  "
                  f"{s['elapsed_min']:>5.1f}m")

        total_events = sum(s["total_rows"] for s in summaries)
        total_trades = sum(s["trades"] for s in summaries)
        print(f"\n  Grand total: {total_events:,} events, {total_trades:,} trades")

    elapsed = time.perf_counter() - t_start
    print(f"\n  Total: {elapsed:.1f}s ({elapsed/60:.1f} min)")
    print("=" * 70)
