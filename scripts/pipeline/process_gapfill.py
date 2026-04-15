#!/usr/bin/env python3
"""
Process ES gap-fill MBO data and merge with existing 09:30-11:30 sessions.

For each month:
  1. Load new overnight (18:00-09:30) and midday (11:30-17:00) .dbn.zst files
  2. Load existing es_mbo_YYYY-MM.parquet (09:30-11:30 data)
  3. Concatenate, sort by ts_event, deduplicate
  4. Overwrite master parquet with complete full-session data
  5. Regenerate trades_tagged parquet
  6. Regenerate book snapshots (1-sec, 5-level)
  7. Verify completeness

Usage:
    python process_gapfill.py                    # process all months
    python process_gapfill.py 2025-02            # process single month
    python process_gapfill.py 2025-02 --load-only  # just load+merge, skip book recon
"""
from __future__ import annotations

import gc
import sys
import time
import traceback
from pathlib import Path

import databento as db
import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")

# ── Paths ──────────────────────────────────────────────────────────────
PROJECT  = Path(r"C:\Users\ttbea\OneDrive\Desktop\MBO_2025")
RAW_ES   = PROJECT / "raw_data" / "es"
PROC_ES  = PROJECT / "processed" / "es"

OV_DIR = RAW_ES / "overnight_1800_0930_NY"
MD_DIR = RAW_ES / "midday_1130_1700_NY"

SNAP_INTERVAL = 1.0  # seconds
SNAP_LEVELS   = 5

ALL_MONTHS = [f"2025-{m:02d}" for m in range(4, 13)]  # Jan, Feb, Mar already complete


# ═══════════════════════════════════════════════════════════════
#  Load .dbn.zst files — day-by-day to avoid OOM
# ═══════════════════════════════════════════════════════════════

def load_dbn_file(filepath: Path) -> pd.DataFrame:
    """Load a single .dbn/.dbn.zst file into a DataFrame."""
    store = db.DBNStore.from_file(str(filepath))
    df = store.to_df().reset_index()
    return df


def find_files_for_date(directory: Path, date_str: str) -> list[Path]:
    """Find all .dbn.zst files in directory whose filename contains date_str."""
    if not directory.exists():
        return []
    return sorted([f for f in directory.iterdir()
                   if f.is_file() and date_str in f.name
                   and f.name.endswith((".dbn", ".dbn.zst"))])


def get_dates_from_dir(directory: Path) -> set[str]:
    """Extract unique date strings (YYYY-MM-DD) from filenames in a directory."""
    dates = set()
    if not directory.exists():
        return dates
    for f in directory.iterdir():
        if f.is_file() and f.name.endswith((".dbn", ".dbn.zst")):
            # Filename like ES_2025-03-03_mbo_2300-1430UTC.dbn.zst
            parts = f.name.split("_")
            if len(parts) >= 2:
                dates.add(parts[1])  # e.g. "2025-03-03"
    return dates


# ═══════════════════════════════════════════════════════════════
#  Tag aggressors (inline, no import needed)
# ═══════════════════════════════════════════════════════════════

def tag_aggressor(df: pd.DataFrame) -> pd.DataFrame:
    """Tag trades using the side field on action=T messages."""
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


# ═══════════════════════════════════════════════════════════════
#  Order book reconstruction (inline)
# ═══════════════════════════════════════════════════════════════

from sortedcontainers import SortedDict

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


def reconstruct_day(df, date_str, interval=1.0, levels=5):
    """Reconstruct book for one day."""
    if len(df) == 0:
        return pd.DataFrame()

    book = OrderBook()
    snapshots = []
    interval_ns = int(interval * 1e9)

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
#  Main: merge + process
# ═══════════════════════════════════════════════════════════════

def fmt(nbytes):
    if nbytes >= 1e9: return f"{nbytes/1e9:.2f} GB"
    if nbytes >= 1e6: return f"{nbytes/1e6:.1f} MB"
    return f"{nbytes/1e3:.1f} KB"


def process_month(month: str, skip_recon: bool = False):
    """Full pipeline for one month: day-by-day merge to avoid OOM.

    For each trading day:
      - Load overnight .dbn.zst file(s) for that date (~3-5M rows)
      - Read existing parquet filtered to that date (~5-6M rows)
      - Load midday .dbn.zst file(s) for that date (~5-13M rows)
      - Concat, dedup, write per-day parquet
    Then merge all per-day parquets into the master month parquet.
    """
    import pyarrow as pa
    import pyarrow.parquet as pq

    print(f"\n{'='*70}")
    print(f"PROCESSING {month}")
    print(f"{'='*70}")
    t_month = time.time()

    month_tag = f"es_{month}_mbo_15m"
    ov_dir = OV_DIR / month_tag
    md_dir = MD_DIR / month_tag

    # Collect all unique dates from overnight + midday directories
    all_dates = get_dates_from_dir(ov_dir) | get_dates_from_dir(md_dir)
    if not all_dates:
        print(f"  No gap-fill data found for {month}, skipping")
        return None

    all_dates = sorted(all_dates)
    print(f"  Dates with gap-fill data: {len(all_dates)}")
    print(f"    {all_dates[0]} to {all_dates[-1]}")

    # Load existing parquet (read metadata first to check if it exists)
    existing_path = PROC_ES / f"es_mbo_{month}.parquet"
    has_existing = existing_path.exists()
    n_existing = 0
    if has_existing:
        # Read just the metadata to report size without loading everything
        pf = pq.ParquetFile(str(existing_path))
        n_existing = pf.metadata.num_rows
        print(f"  Existing parquet: {n_existing:,} rows")
        del pf

    # ── Process day by day ──
    print(f"\n  Processing day by day...")
    tmp_dir = PROC_ES / f"_tmp_{month}"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    total_ov = 0
    total_md = 0
    total_ex = 0
    total_merged = 0
    total_dupes = 0

    for i, date_str in enumerate(all_dates):
        t0 = time.time()

        # Load overnight files for this date
        ov_files = find_files_for_date(ov_dir, date_str)
        ov_dfs = []
        for f in ov_files:
            ov_dfs.append(load_dbn_file(f))
        ov = pd.concat(ov_dfs, ignore_index=True) if ov_dfs else pd.DataFrame()
        n_ov = len(ov)
        del ov_dfs

        # Load midday files for this date
        md_files = find_files_for_date(md_dir, date_str)
        md_dfs = []
        for f in md_files:
            md_dfs.append(load_dbn_file(f))
        md = pd.concat(md_dfs, ignore_index=True) if md_dfs else pd.DataFrame()
        n_md = len(md)
        del md_dfs

        # Read existing data for this date (filtered read — only rows for this day)
        ex = pd.DataFrame()
        n_ex = 0
        if has_existing:
            # Overnight spans midnight, so include previous evening (18:00 UTC-5)
            day_start = pd.Timestamp(date_str, tz="UTC").normalize()
            prev_start = day_start - pd.Timedelta(hours=6)
            day_end = day_start + pd.Timedelta(days=1)

            # Use pyarrow for filtered read to save memory
            table = pq.read_table(
                str(existing_path),
                filters=[
                    ("ts_event", ">=", prev_start),
                    ("ts_event", "<", day_end),
                ],
            )
            ex = table.to_pandas()
            n_ex = len(ex)
            del table

        # Merge parts for this day
        parts = []
        for df in [ov, ex, md]:
            if len(df) > 0:
                if "ts_recv" not in df.columns and df.index.name == "ts_recv":
                    df = df.reset_index()
                parts.append(df)

        del ov, ex, md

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

        total_ov += n_ov
        total_md += n_md
        total_ex += n_ex
        total_merged += len(day_merged)
        total_dupes += n_dupes

        elapsed = time.time() - t0
        print(f"    {i+1:>2}/{len(all_dates)} {date_str}: "
              f"ov={n_ov:>8,} ex={n_ex:>8,} md={n_md:>8,} "
              f"merged={len(day_merged):>10,} dupes={n_dupes:>6,} "
              f"{elapsed:.1f}s")

        del day_merged
        gc.collect()

    # ── Merge all per-day parquets into master (via pyarrow, no pandas) ──
    print(f"\n  Merging {len(all_dates)} daily parquets...")
    day_files = sorted(tmp_dir.glob("day_*.parquet"))

    # Write merged parquet directly using pyarrow ParquetWriter (streaming)
    # Each daily parquet is already sorted and deduped internally.
    # Cross-day dupes are rare (boundary overlaps only).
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

    n_after = total_rows_written
    fsize = existing_path.stat().st_size

    print(f"    Total rows:     {n_after:,}")
    print(f"    Overnight: {total_ov:,}, Existing: {total_ex:,}, Midday: {total_md:,}")
    print(f"    Growth: {n_after/max(n_existing,1):.1f}x vs existing")
    print(f"    Saved: {existing_path.name} ({fmt(fsize)})")

    # Clean up temp directory
    for f in day_files:
        f.unlink()
    tmp_dir.rmdir()

    gc.collect()

    # ── Tag aggressors (read only action=T rows) ──
    print(f"\n  Tagging aggressors...")
    t0 = time.time()
    # Read only trade rows from the merged parquet to save memory
    trades_table = pq.read_table(
        str(existing_path),
        filters=[("action", "=", "T")],
    )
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
    trades_path = PROC_ES / f"es_trades_tagged_{month}.parquet"
    trades_df.to_parquet(trades_path, index=False, engine="pyarrow")
    print(f"    Trades: {n_trades:,} (buy={n_buy:,} sell={n_trades-n_buy:,}) "
          f"in {time.time()-t0:.1f}s")
    print(f"    Saved: {trades_path.name} ({fmt(trades_path.stat().st_size)})")
    del trades_df

    # ── Reconstruct order books ──
    if skip_recon:
        print(f"\n  Book reconstruction: SKIPPED (--load-only)")
    else:
        print(f"\n  Reconstructing order books (day by day from parquet)...")
        snap_dir = PROC_ES / f"book_snapshots_{month}"
        snap_dir.mkdir(parents=True, exist_ok=True)
        t_recon = time.time()

        # Read unique dates from parquet metadata
        ts_col = pq.read_table(str(existing_path), columns=["ts_event"])
        dates_arr = ts_col.column("ts_event").to_pandas().dt.date.unique()
        dates = sorted(dates_arr)
        del ts_col, dates_arr
        gc.collect()

        n_days = len(dates)
        print(f"    {n_days} trading days")

        all_snap_files = []
        for i, date_val in enumerate(dates):
            date_str = str(date_val)
            day_start = pd.Timestamp(date_str, tz="UTC").normalize()
            day_end = day_start + pd.Timedelta(days=1)

            day_table = pq.read_table(
                str(existing_path),
                filters=[
                    ("ts_event", ">=", day_start),
                    ("ts_event", "<", day_end),
                ],
            )
            day_df = day_table.to_pandas()
            del day_table

            if len(day_df) == 0:
                continue

            t0 = time.time()
            snaps = reconstruct_day(day_df, date_str,
                                     interval=SNAP_INTERVAL, levels=SNAP_LEVELS)
            elapsed = time.time() - t0

            if len(snaps) > 0:
                tag = date_str.replace("-", "")
                out = snap_dir / f"snapshots_{tag}.parquet"
                snaps.to_parquet(out, index=False, engine="pyarrow")
                all_snap_files.append(out)

                avg_spr = snaps["spread"].dropna().mean()
                print(f"      {i+1:>2}/{n_days} {date_str}  "
                      f"events={len(day_df):>10,}  snaps={len(snaps):>7,}  "
                      f"{elapsed:>6.1f}s  spread={avg_spr:.4f}")

            del day_df, snaps
            gc.collect()

        if all_snap_files:
            # Merge daily snapshots
            snap_tables = [pq.read_table(str(f)) for f in all_snap_files]
            master_snap = pa.concat_tables(snap_tables)
            master_snap_path = snap_dir / f"all_snapshots_{month}.parquet"
            pq.write_table(master_snap, str(master_snap_path))
            print(f"    Master snapshots: {master_snap_path.name} "
                  f"({fmt(master_snap_path.stat().st_size)})")
            print(f"    Reconstruction: {time.time()-t_recon:.1f}s total")
            del master_snap, snap_tables

    # ── Verify completeness ──
    print(f"\n  Verifying completeness...")
    verify_month_from_parquet(existing_path, month)

    elapsed = time.time() - t_month
    print(f"\n  Month {month} complete in {elapsed:.1f}s ({elapsed/60:.1f} min)")

    gc.collect()

    return {
        "month": month,
        "total_rows": n_after,
        "existing_rows": n_existing,
        "overnight_rows": total_ov,
        "midday_rows": total_md,
        "duplicates": total_dupes,
        "elapsed_min": round(elapsed / 60, 1),
    }


def verify_month_from_parquet(parquet_path: Path, month: str):
    """Print completeness verification using pyarrow compute (no pandas OOM)."""
    import pyarrow.parquet as pq
    import pyarrow.compute as pc

    # Read only ts_event column as arrow (not pandas — avoids 2.7GB alloc)
    table = pq.read_table(str(parquet_path), columns=["ts_event"])
    ts_col = table.column("ts_event")
    total = len(ts_col)

    ts_min = pc.min(ts_col).as_py()
    ts_max = pc.max(ts_col).as_py()
    print(f"    Time range: {ts_min} to {ts_max}")

    # Convert to int64 nanoseconds for all compute (avoids timezone issues)
    ts_ns = pc.cast(ts_col, "int64")  # nanoseconds since epoch
    del ts_col, table

    # Count unique dates: divide by 86400e9 to get day number
    DAY_NS = 86400 * 10**9
    HOUR_NS = 3600 * 10**9
    day_nums = pc.divide(ts_ns, DAY_NS)
    n_days = len(pc.unique(day_nums))
    print(f"    Trading days: {n_days}")

    # Hourly distribution in ET
    m = int(month.split("-")[1])
    et_offset = 5 if m in (1, 2, 3, 11, 12) else 4  # EST vs EDT

    # Subtract ET offset in nanoseconds, then extract hour
    ts_et_ns = pc.subtract(ts_ns, et_offset * HOUR_NS)
    del ts_ns

    # Hour = (ts_ns % 86400e9) / 3600e9
    remainder = pc.subtract(ts_et_ns, pc.multiply(pc.divide(ts_et_ns, DAY_NS), DAY_NS))
    hours = pc.divide(remainder, HOUR_NS)
    del ts_et_ns, remainder

    # Count per hour using value_counts
    vc = pc.value_counts(hours)
    hourly = {}
    for item in vc.to_pylist():
        hourly[item["values"]] = item["counts"]

    del hours, vc, day_nums

    print(f"\n    Hourly distribution (ET, % of total):")
    print(f"    {'Hour':>6}  {'Events':>12}  {'%':>6}  {'Bar'}")
    for h in range(24):
        cnt = hourly.get(h, 0)
        pct = cnt / total * 100
        bar = "#" * int(pct * 2)
        print(f"    {h:>5}h  {cnt:>12,}  {pct:>5.1f}%  {bar}")

    print(f"\n    Total events:  {total:,}")
    print(f"    Events/day:    {total // n_days:,}")

    gaps = [h for h in range(24) if h != 17 and hourly.get(h, 0) == 0]
    if gaps:
        print(f"    GAPS: Hours with zero events: {gaps}")
    else:
        print(f"    Coverage: COMPLETE (all session hours have data)")


# ═══════════════════════════════════════════════════════════════
#  CLI
# ═══════════════════════════════════════════════════════════════

if __name__ == "__main__":
    t_start = time.perf_counter()

    print("=" * 70)
    print("ES MBO GAP-FILL PROCESSING PIPELINE")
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
    print(f"  Raw data: {RAW_ES}")
    print(f"  Processed: {PROC_ES}")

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
        print(f"  {'Month':>8}  {'Existing':>12}  {'Overnight':>12}  "
              f"{'Midday':>12}  {'Merged':>12}  {'Dupes':>8}  {'Time':>6}")
        for s in summaries:
            print(f"  {s['month']:>8}  {s['existing_rows']:>12,}  "
                  f"{s['overnight_rows']:>12,}  {s['midday_rows']:>12,}  "
                  f"{s['total_rows']:>12,}  {s['duplicates']:>8,}  "
                  f"{s['elapsed_min']:>5.1f}m")

    elapsed = time.perf_counter() - t_start
    print(f"\n  Total: {elapsed:.1f}s ({elapsed/60:.1f} min)")
    print("=" * 70)
