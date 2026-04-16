#!/usr/bin/env python3
"""
Process ZC (Corn) MBO data through the full pipeline.

For each month (Jul 2025, Dec 2025):
  1. Load .dbn files → master parquet
  2. Tag aggressors (side-based)
  3. Reconstruct order books (1-sec snapshots, 5-level depth)
  4. Print diagnostics

ZC specifics:
  - Tick size: 0.25 cents/bushel ($12.50/tick, 5000 bu/contract)
  - Day session: 8:30 AM - 1:20 PM CT
  - We have ~2 hours/day (8:30-10:30 AM CT)
  - Pro Rata matching (not FIFO like ES)
"""
from __future__ import annotations

import gc
import sys
import time
import traceback
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import databento as db
from sortedcontainers import SortedDict

sys.stdout.reconfigure(encoding="utf-8")

# ── Paths ──────────────────────────────────────────────────────────────
BASE = Path(r"C:\Users\ttbea\OneDrive\Desktop\MBO_2025\raw_data_TO_MOVE")
OUT  = Path(r"C:\Users\ttbea\OneDrive\Desktop\MBO_2025\processed\zc")
OUT.mkdir(parents=True, exist_ok=True)

MONTHS = [
    {
        "label": "2025-07",
        "dbn_dir": BASE / "zc" / "zc_2025-07_mbo_15m" / "Unzipped",
        "parquet_out": OUT / "zc_mbo_2025-07.parquet",
        "trades_out": OUT / "zc_trades_tagged_2025-07.parquet",
        "snap_out": OUT / "zc_snapshots_2025-07.parquet",
    },
    {
        "label": "2025-12",
        "dbn_dir": BASE / "zc" / "zc_2025-12_mbo_15m" / "Unzipped",
        "parquet_out": OUT / "zc_mbo_2025-12.parquet",
        "trades_out": OUT / "zc_trades_tagged_2025-12.parquet",
        "snap_out": OUT / "zc_snapshots_2025-12.parquet",
    },
]

ZC_TICK = 0.25   # cents/bushel
SNAPSHOT_INTERVAL = 1.0
LEVELS = 5


# ═══════════════════════════════════════════════════════════════
#  1. Load .dbn files
# ═══════════════════════════════════════════════════════════════

def load_dbn_files(directory: Path) -> pd.DataFrame:
    files = sorted([f for f in directory.rglob("*.dbn") if f.is_file()])
    if not files:
        raise FileNotFoundError(f"No .dbn files in {directory}")

    print(f"  Loading {len(files)} .dbn files...")
    t0 = time.time()
    dfs = []
    for i, f in enumerate(files):
        store = db.DBNStore.from_file(str(f))
        dfs.append(store.to_df())
        if (i + 1) % 40 == 0 or i == len(files) - 1:
            print(f"    [{i+1}/{len(files)}]")

    master = pd.concat(dfs, ignore_index=False).reset_index()
    master.sort_values("ts_event", kind="mergesort", inplace=True)
    master.reset_index(drop=True, inplace=True)
    print(f"    {len(master):,} rows in {time.time()-t0:.1f}s")
    return master


# ═══════════════════════════════════════════════════════════════
#  2. Tag aggressors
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
#  3. Order Book Reconstruction (adapted from book_engine.py)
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
            self._add_order(side, order_id, price, size)
        elif action == "C":
            self._remove_order(order_id)
        elif action == "M":
            self._modify_order(side, order_id, price, size)
        elif action in ("T", "F"):
            self._trade_order(order_id, size)

    def _add_order(self, side, order_id, price, size):
        if order_id in self._orders:
            self._remove_order(order_id)
        self._orders[order_id] = (side, price)
        if side == "B":
            key, book, sizes = -price, self._bids, self._bid_sizes
        else:
            key, book, sizes = price, self._asks, self._ask_sizes
        if key not in book:
            book[key] = {}
        book[key][order_id] = size
        sizes[price] = sizes.get(price, 0) + size

    def _remove_order(self, order_id):
        if order_id not in self._orders:
            self.unknown_order_events += 1
            return
        side, price = self._orders.pop(order_id)
        if side == "B":
            key, book, sizes = -price, self._bids, self._bid_sizes
        else:
            key, book, sizes = price, self._asks, self._ask_sizes
        if key in book and order_id in book[key]:
            order_size = book[key].pop(order_id)
            sizes[price] = sizes.get(price, 0) - order_size
            if sizes.get(price, 0) <= 0:
                sizes.pop(price, None)
            if not book[key]:
                del book[key]

    def _modify_order(self, side, order_id, price, size):
        if order_id not in self._orders:
            self.unknown_order_events += 1
            self._add_order(side, order_id, price, size)
            return
        old_side, old_price = self._orders[order_id]
        if old_price != price or old_side != side:
            self._remove_order(order_id)
            self._add_order(side, order_id, price, size)
        else:
            if side == "B":
                key, book, sizes = -price, self._bids, self._bid_sizes
            else:
                key, book, sizes = price, self._asks, self._ask_sizes
            if key in book and order_id in book[key]:
                old_size = book[key][order_id]
                book[key][order_id] = size
                sizes[price] = sizes.get(price, 0) - old_size + size
                if sizes.get(price, 0) <= 0:
                    sizes.pop(price, None)

    def _trade_order(self, order_id, trade_size):
        if order_id not in self._orders:
            self.unknown_order_events += 1
            return
        side, price = self._orders[order_id]
        if side == "B":
            key, book, sizes = -price, self._bids, self._bid_sizes
        else:
            key, book, sizes = price, self._asks, self._ask_sizes
        if key in book and order_id in book[key]:
            current = book[key][order_id]
            new_size = current - trade_size
            if new_size <= 0:
                book[key].pop(order_id)
                self._orders.pop(order_id, None)
                sizes[price] = sizes.get(price, 0) - current
                if sizes.get(price, 0) <= 0:
                    sizes.pop(price, None)
                if not book[key]:
                    del book[key]
            else:
                book[key][order_id] = new_size
                sizes[price] = sizes.get(price, 0) - trade_size
                if sizes.get(price, 0) <= 0:
                    sizes.pop(price, None)

    def get_snapshot(self, levels=5):
        row = {}
        # Bids
        bid_keys = list(self._bids.keys())
        for i in range(levels):
            idx = i + 1
            if i < len(bid_keys):
                price = -bid_keys[i]
                row[f"bid_price_{idx}"] = price
                row[f"bid_size_{idx}"] = self._bid_sizes.get(price, 0)
            else:
                row[f"bid_price_{idx}"] = np.nan
                row[f"bid_size_{idx}"] = 0
        # Asks
        ask_keys = list(self._asks.keys())
        for i in range(levels):
            idx = i + 1
            if i < len(ask_keys):
                price = ask_keys[i]
                row[f"ask_price_{idx}"] = price
                row[f"ask_size_{idx}"] = self._ask_sizes.get(price, 0)
            else:
                row[f"ask_price_{idx}"] = np.nan
                row[f"ask_size_{idx}"] = 0

        bp = row.get("bid_price_1")
        ap = row.get("ask_price_1")
        if bp is not None and ap is not None and not np.isnan(bp) and not np.isnan(ap):
            row["spread"] = ap - bp
            row["mid_price"] = (bp + ap) / 2.0
        else:
            row["spread"] = np.nan
            row["mid_price"] = np.nan

        # Imbalance
        bid_total = sum(row.get(f"bid_size_{i+1}", 0) for i in range(levels))
        ask_total = sum(row.get(f"ask_size_{i+1}", 0) for i in range(levels))
        denom = bid_total + ask_total
        row["book_imbalance"] = (bid_total - ask_total) / denom if denom > 0 else 0.0

        return row


def reconstruct_day(df, date_str, snapshot_interval=1.0, levels=5):
    """Reconstruct book for one day, return snapshot DataFrame."""
    if len(df) == 0:
        return pd.DataFrame()

    book = OrderBook()
    snapshots = []
    interval_ns = int(snapshot_interval * 1e9)

    ts_events = df["ts_event"].values
    actions = df["action"].values
    sides = df["side"].values
    order_ids = df["order_id"].values
    prices = df["price"].values
    sizes = df["size"].values
    n_rows = len(df)

    next_snap_ts = ts_events[0] + np.timedelta64(interval_ns, "ns")

    for i in range(n_rows):
        ts = ts_events[i]
        while ts >= next_snap_ts:
            snap = book.get_snapshot(levels)
            snap["timestamp"] = pd.Timestamp(next_snap_ts)
            snapshots.append(snap)
            next_snap_ts += np.timedelta64(interval_ns, "ns")

        book.process_event(
            str(actions[i]), str(sides[i]), int(order_ids[i]),
            float(prices[i]), int(sizes[i])
        )

    # Final snapshot
    if snapshots:
        snap = book.get_snapshot(levels)
        snap["timestamp"] = pd.Timestamp(ts_events[-1])
        snapshots.append(snap)

    return pd.DataFrame(snapshots), book


# ═══════════════════════════════════════════════════════════════
#  Main pipeline
# ═══════════════════════════════════════════════════════════════

def fmt_size(nbytes):
    if nbytes >= 1e9: return f"{nbytes/1e9:.2f} GB"
    if nbytes >= 1e6: return f"{nbytes/1e6:.1f} MB"
    if nbytes >= 1e3: return f"{nbytes/1e3:.1f} KB"
    return f"{nbytes} B"


def process_month(cfg):
    label = cfg["label"]
    print(f"\n{'='*70}")
    print(f"ZC {label}")
    print(f"{'='*70}")

    # ── Phase 1: Load ──
    master = load_dbn_files(cfg["dbn_dir"])

    # ── Validate ──
    n_rows = len(master)
    ts_min = master["ts_event"].min()
    ts_max = master["ts_event"].max()
    dates = sorted(master["ts_event"].dt.date.unique())
    n_days = len(dates)

    action_counts = master["action"].value_counts()
    trades_mask = master["action"].isin(["T", "F"])
    n_trades = int(trades_mask.sum())
    trade_vol = int(master.loc[trades_mask, "size"].sum())
    prices = master.loc[trades_mask, "price"]
    p_min, p_max = float(prices.min()), float(prices.max())

    # Zero-size check
    n_zero_size = int((master["size"] == 0).sum())

    # Tick validation
    remainders = np.unique(np.round(prices.unique() % ZC_TICK, 6))
    tick_ok = len(remainders) == 1 and remainders[0] == 0.0

    print(f"\n  DIAGNOSTICS:")
    print(f"    Total MBO events:  {n_rows:,}")
    print(f"    Trading days:      {n_days}")
    print(f"    Date range:        {dates[0]} to {dates[-1]}")
    print(f"    Trade msgs (T+F):  {n_trades:,}")
    print(f"    Trade volume:      {trade_vol:,} contracts")
    print(f"    Zero-size events:  {n_zero_size:,}")
    print(f"    Price range:       {p_min:.2f} to {p_max:.2f} cents/bu")
    print(f"    Tick check:        {'PASS' if tick_ok else 'FAIL'}")
    print(f"    Events/day:        {n_rows/n_days:,.0f}")
    print(f"    Action breakdown:")
    for act in ["A", "C", "M", "T", "F"]:
        cnt = action_counts.get(act, 0)
        pct = cnt / n_rows * 100
        lbl = {"A":"Add","C":"Cancel","M":"Modify","T":"Trade","F":"Fill"}.get(act, act)
        print(f"      {act} ({lbl:>6}): {cnt:>10,} ({pct:>5.1f}%)")

    # Cancel rate
    n_adds = action_counts.get("A", 0)
    n_cancels = action_counts.get("C", 0)
    cancel_rate = n_cancels / n_adds * 100 if n_adds > 0 else 0
    print(f"    Cancel/Add ratio:  {cancel_rate:.1f}%")

    # ── Save master parquet ──
    master.to_parquet(cfg["parquet_out"], index=False, engine="pyarrow")
    fsize = cfg["parquet_out"].stat().st_size
    print(f"\n    Saved: {cfg['parquet_out'].name} ({fmt_size(fsize)})")

    # ── Phase 2: Tag aggressors ──
    print(f"\n  Tagging aggressors...")
    trades = tag_aggressor(master)
    n_t = len(trades)
    n_buy = int(trades["is_buy_aggressor"].sum())
    n_sell = n_t - n_buy
    buy_vol = int(trades.loc[trades["is_buy_aggressor"], "size"].sum())
    sell_vol = int(trades.loc[~trades["is_buy_aggressor"], "size"].sum())

    print(f"    Trades tagged:   {n_t:,}")
    print(f"    BUY:  {n_buy:>8,} ({n_buy/n_t*100:.1f}%)  vol={buy_vol:,}")
    print(f"    SELL: {n_sell:>8,} ({n_sell/n_t*100:.1f}%)  vol={sell_vol:,}")

    trades.to_parquet(cfg["trades_out"], index=False, engine="pyarrow")
    fsize = cfg["trades_out"].stat().st_size
    print(f"    Saved: {cfg['trades_out'].name} ({fmt_size(fsize)})")

    # ── Phase 3: Reconstruct order books ──
    print(f"\n  Reconstructing order books ({n_days} days)...")
    all_snaps = []
    t_total = time.time()

    for i, date in enumerate(dates):
        date_str = str(date)
        day_start = pd.Timestamp(date_str, tz="UTC").normalize()
        day_end = day_start + pd.Timedelta(days=1)
        day_df = master.loc[(master["ts_event"] >= day_start) &
                            (master["ts_event"] < day_end)]

        if len(day_df) == 0:
            continue

        t0 = time.time()
        snaps, book = reconstruct_day(day_df, date_str,
                                       snapshot_interval=SNAPSHOT_INTERVAL,
                                       levels=LEVELS)
        elapsed = time.time() - t0

        if len(snaps) > 0:
            avg_spr = snaps["spread"].mean()
            mid_lo = snaps["mid_price"].min()
            mid_hi = snaps["mid_price"].max()
            all_snaps.append(snaps)
            print(f"    {i+1:>2}/{n_days}  {date_str}  "
                  f"events={len(day_df):>8,}  snaps={len(snaps):>6,}  "
                  f"{elapsed:>5.1f}s  spread={avg_spr:.4f}  "
                  f"mid={mid_lo:.2f}-{mid_hi:.2f}  "
                  f"unk={book.unknown_order_events:,}")

    total_elapsed = time.time() - t_total

    if all_snaps:
        master_snaps = pd.concat(all_snaps, ignore_index=True)
        master_snaps.to_parquet(cfg["snap_out"], index=False, engine="pyarrow")
        fsize = cfg["snap_out"].stat().st_size

        # Summary stats
        avg_spread = master_snaps["spread"].dropna().mean()
        med_spread = master_snaps["spread"].dropna().median()
        avg_l1_bid = master_snaps["bid_size_1"].mean()
        avg_l1_ask = master_snaps["ask_size_1"].mean()

        print(f"\n    Snapshots saved: {cfg['snap_out'].name} ({fmt_size(fsize)})")
        print(f"    Total snapshots: {len(master_snaps):,}")
        print(f"    Spread: mean={avg_spread:.4f} median={med_spread:.4f} "
              f"({avg_spread/ZC_TICK:.1f} ticks)")
        print(f"    L1 depth: bid={avg_l1_bid:.0f} ask={avg_l1_ask:.0f}")
        print(f"    Reconstruction time: {total_elapsed:.1f}s")

        # Sample prices
        sample = master_snaps.iloc[:5]
        print(f"\n    Sample snapshots (first 5):")
        print(f"    {'timestamp':>30}  {'bid':>8}  {'bsz':>5}  "
              f"{'ask':>8}  {'asz':>5}  {'spread':>7}")
        for _, r in sample.iterrows():
            print(f"    {str(r['timestamp']):>30}  "
                  f"{r['bid_price_1']:>8.2f}  {int(r['bid_size_1']):>5}  "
                  f"{r['ask_price_1']:>8.2f}  {int(r['ask_size_1']):>5}  "
                  f"{r['spread']:>7.2f}")

        del master_snaps
    else:
        print("    No snapshots produced!")

    del master, trades
    gc.collect()

    return {
        "label": label,
        "n_rows": n_rows,
        "n_days": n_days,
        "n_trades": n_trades,
        "trade_vol": trade_vol,
        "price_range": f"{p_min:.2f}-{p_max:.2f}",
        "cancel_rate": cancel_rate,
        "elapsed": total_elapsed,
    }


if __name__ == "__main__":
    t_start = time.perf_counter()
    print("=" * 70)
    print("ZC (CORN) MBO DATA PROCESSING PIPELINE")
    print("=" * 70)
    print(f"  Output: {OUT}")

    summaries = []
    for cfg in MONTHS:
        try:
            s = process_month(cfg)
            summaries.append(s)
        except Exception as e:
            print(f"\n  FATAL ERROR: {e}")
            traceback.print_exc()

    # Cross-month summary
    elapsed = time.perf_counter() - t_start
    print(f"\n{'='*70}")
    print("CROSS-MONTH SUMMARY")
    print(f"{'='*70}")
    print(f"  {'Month':>8}  {'MBO Rows':>12}  {'Days':>5}  {'Trades':>10}  "
          f"{'Volume':>10}  {'Prices':>18}  {'Cancel%':>8}")
    for s in summaries:
        print(f"  {s['label']:>8}  {s['n_rows']:>12,}  {s['n_days']:>5}  "
              f"{s['n_trades']:>10,}  {s['trade_vol']:>10,}  "
              f"{s['price_range']:>18}  {s['cancel_rate']:>7.1f}%")
    print(f"\n  Total time: {elapsed:.1f}s ({elapsed/60:.1f} min)")
    print("=" * 70)
