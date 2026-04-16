#!/usr/bin/env python3
"""
Order Book Reconstruction Engine -- replays MBO events to build a limit order book.

Reconstructs the full L2 order book from Market-by-Order messages by tracking
every individual order through its lifecycle (Add -> Modify/Cancel/Fill/Trade).

Usage:
    from book_engine import OrderBook, reconstruct_day
    from mbo_loader import load_parquet, filter_date

    df = load_parquet()
    day = filter_date(df, "2026-01-15")
    snapshots = reconstruct_day(day, "2026-01-15", snapshot_interval_seconds=1.0)
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from sortedcontainers import SortedDict

from mbo_loader import load_parquet, filter_date


class OrderBook:
    """Limit order book reconstructed from MBO event stream.

    Maintains two sides (bids and asks) as SortedDicts keyed by price level.
    Each price level maps to a dict of {order_id: size}.

    Bids are stored with negated keys so that iterating the SortedDict
    yields best (highest) bid first.
    """

    def __init__(self) -> None:
        # SortedDict: key = price (asks) or -price (bids), value = {order_id: size}
        self._bids: SortedDict = SortedDict()  # key = -price (so first key = best bid)
        self._asks: SortedDict = SortedDict()  # key = +price (so first key = best ask)

        # O(1) lookup: order_id -> (side, price)
        self._orders: dict[int, tuple[str, float]] = {}

        # Aggregate size cache per price level: side -> {price: total_size}
        self._bid_sizes: dict[float, int] = {}
        self._ask_sizes: dict[float, int] = {}

        # Counters for diagnostics
        self.events_processed: int = 0
        self.unknown_order_events: int = 0

    def process_event(self, action: str, side: str, order_id: int,
                      price: float, size: int) -> None:
        """Process a single MBO event and update the book.

        Args:
            action: 'A' (Add), 'C' (Cancel), 'M' (Modify), 'T' (Trade), 'F' (Fill)
            side: 'B' (Bid) or 'A' (Ask)
            order_id: CME order ID
            price: Order price in USD
            size: Number of contracts
        """
        self.events_processed += 1

        if action == "A":
            self._add_order(side, order_id, price, size)
        elif action == "C":
            self._remove_order(order_id)
        elif action == "M":
            self._modify_order(side, order_id, price, size)
        elif action in ("T", "F"):
            self._trade_order(order_id, size)

    def _add_order(self, side: str, order_id: int, price: float, size: int) -> None:
        """Add a new order to the book."""
        # If order already exists (shouldn't happen, but be safe), remove first
        if order_id in self._orders:
            self._remove_order(order_id)

        self._orders[order_id] = (side, price)

        if side == "B":
            key = -price
            book = self._bids
            sizes = self._bid_sizes
        else:
            key = price
            book = self._asks
            sizes = self._ask_sizes

        if key not in book:
            book[key] = {}
        book[key][order_id] = size
        sizes[price] = sizes.get(price, 0) + size

    def _remove_order(self, order_id: int) -> None:
        """Remove an order from the book (cancel or full fill)."""
        if order_id not in self._orders:
            self.unknown_order_events += 1
            return

        side, price = self._orders.pop(order_id)

        if side == "B":
            key = -price
            book = self._bids
            sizes = self._bid_sizes
        else:
            key = price
            book = self._asks
            sizes = self._ask_sizes

        if key in book and order_id in book[key]:
            order_size = book[key].pop(order_id)
            sizes[price] = sizes.get(price, 0) - order_size
            if sizes.get(price, 0) <= 0:
                sizes.pop(price, None)
            if not book[key]:
                del book[key]

    def _modify_order(self, side: str, order_id: int, price: float, size: int) -> None:
        """Modify an existing order (price and/or size change)."""
        if order_id not in self._orders:
            # Treat as a new add if unknown
            self.unknown_order_events += 1
            self._add_order(side, order_id, price, size)
            return

        old_side, old_price = self._orders[order_id]

        # If price or side changed, remove and re-add
        if old_price != price or old_side != side:
            self._remove_order(order_id)
            self._add_order(side, order_id, price, size)
        else:
            # Same price level -- just update size in place
            if side == "B":
                key = -price
                book = self._bids
                sizes = self._bid_sizes
            else:
                key = price
                book = self._asks
                sizes = self._ask_sizes

            if key in book and order_id in book[key]:
                old_size = book[key][order_id]
                book[key][order_id] = size
                sizes[price] = sizes.get(price, 0) - old_size + size
                if sizes.get(price, 0) <= 0:
                    sizes.pop(price, None)

    def _trade_order(self, order_id: int, trade_size: int) -> None:
        """Handle a trade/fill event: reduce size or remove if fully filled."""
        if order_id not in self._orders:
            self.unknown_order_events += 1
            return

        side, price = self._orders[order_id]

        if side == "B":
            key = -price
            book = self._bids
            sizes = self._bid_sizes
        else:
            key = price
            book = self._asks
            sizes = self._ask_sizes

        if key in book and order_id in book[key]:
            current_size = book[key][order_id]
            new_size = current_size - trade_size

            if new_size <= 0:
                # Fully filled -- remove
                book[key].pop(order_id)
                self._orders.pop(order_id, None)
                sizes[price] = sizes.get(price, 0) - current_size
                if sizes.get(price, 0) <= 0:
                    sizes.pop(price, None)
                if not book[key]:
                    del book[key]
            else:
                # Partially filled -- reduce
                book[key][order_id] = new_size
                sizes[price] = sizes.get(price, 0) - trade_size
                if sizes.get(price, 0) <= 0:
                    sizes.pop(price, None)

    def get_bbo(self) -> dict:
        """Get the Best Bid and Offer (top of book).

        Returns:
            Dict with keys: bid_price, bid_size, ask_price, ask_size,
            spread, mid_price. Values are None if side is empty.
        """
        bid_price = bid_size = ask_price = ask_size = None

        if self._bids:
            neg_bp = self._bids.keys()[0]
            bid_price = -neg_bp
            bid_size = self._bid_sizes.get(bid_price, 0)

        if self._asks:
            ask_price = self._asks.keys()[0]
            ask_size = self._ask_sizes.get(ask_price, 0)

        spread = None
        mid = None
        if bid_price is not None and ask_price is not None:
            spread = ask_price - bid_price
            mid = (bid_price + ask_price) / 2.0

        return {
            "bid_price": bid_price,
            "bid_size": bid_size,
            "ask_price": ask_price,
            "ask_size": ask_size,
            "spread": spread,
            "mid_price": mid,
        }

    def get_depth(self, levels: int = 10) -> dict:
        """Get the top N price levels on each side.

        Args:
            levels: Number of price levels to return per side.

        Returns:
            Dict with keys:
                bids: list of (price, total_size) tuples, best first
                asks: list of (price, total_size) tuples, best first
        """
        bids = []
        for i, neg_price in enumerate(self._bids.keys()):
            if i >= levels:
                break
            price = -neg_price
            total = self._bid_sizes.get(price, 0)
            if total > 0:
                bids.append((price, total))

        asks = []
        for i, price in enumerate(self._asks.keys()):
            if i >= levels:
                break
            total = self._ask_sizes.get(price, 0)
            if total > 0:
                asks.append((price, total))

        return {"bids": bids, "asks": asks}

    def get_book_snapshot(self, levels: int = 5) -> dict:
        """Get a flat snapshot suitable for DataFrame rows.

        Args:
            levels: Number of price levels per side.

        Returns:
            Dict with keys like bid_price_1, bid_size_1, ..., ask_price_5,
            ask_size_5, spread, mid_price, book_imbalance.
        """
        depth = self.get_depth(levels=levels)
        bbo = self.get_bbo()

        row: dict = {}
        for i in range(levels):
            idx = i + 1
            if i < len(depth["bids"]):
                row[f"bid_price_{idx}"] = depth["bids"][i][0]
                row[f"bid_size_{idx}"] = depth["bids"][i][1]
            else:
                row[f"bid_price_{idx}"] = np.nan
                row[f"bid_size_{idx}"] = 0

            if i < len(depth["asks"]):
                row[f"ask_price_{idx}"] = depth["asks"][i][0]
                row[f"ask_size_{idx}"] = depth["asks"][i][1]
            else:
                row[f"ask_price_{idx}"] = np.nan
                row[f"ask_size_{idx}"] = 0

        row["spread"] = bbo["spread"]
        row["mid_price"] = bbo["mid_price"]
        row["book_imbalance"] = self.get_book_imbalance(levels=levels)

        return row

    def get_book_imbalance(self, levels: int = 5) -> float:
        """Compute order book imbalance across top N levels.

        Imbalance = (bid_size - ask_size) / (bid_size + ask_size)
        Range: -1.0 (all asks) to +1.0 (all bids). 0.0 = balanced.

        Args:
            levels: Number of price levels per side to include.

        Returns:
            Imbalance ratio, or 0.0 if book is empty.
        """
        depth = self.get_depth(levels=levels)
        bid_total = sum(s for _, s in depth["bids"])
        ask_total = sum(s for _, s in depth["asks"])
        denom = bid_total + ask_total
        if denom == 0:
            return 0.0
        return (bid_total - ask_total) / denom


def reconstruct_day(
    df: pd.DataFrame,
    date: str,
    snapshot_interval_seconds: float = 1.0,
    levels: int = 5,
) -> pd.DataFrame:
    """Reconstruct the order book for one trading day and produce time-series snapshots.

    Replays all MBO events in ts_event order, taking a snapshot of the book
    state at regular intervals.

    Args:
        df: MBO DataFrame for a single day (pre-filtered via filter_date).
        date: Date string for labeling (e.g. "2026-01-15").
        snapshot_interval_seconds: Seconds between consecutive snapshots.
        levels: Number of price levels per side in each snapshot.

    Returns:
        DataFrame with columns: timestamp, bid_price_1..N, bid_size_1..N,
        ask_price_1..N, ask_size_1..N, spread, mid_price, book_imbalance.
    """
    if len(df) == 0:
        raise ValueError(f"No data for date {date}")

    book = OrderBook()
    snapshots: list[dict] = []
    interval_ns = int(snapshot_interval_seconds * 1e9)

    # Pre-extract columns as numpy arrays for speed
    ts_events = df["ts_event"].values  # datetime64[ns]
    actions = df["action"].values
    sides = df["side"].values
    order_ids = df["order_id"].values
    prices = df["price"].values
    sizes = df["size"].values

    n_rows = len(df)
    next_snapshot_ts = ts_events[0] + np.timedelta64(interval_ns, "ns")

    t0 = time.time()
    print(f"Reconstructing book for {date}: {n_rows:,} events, "
          f"interval={snapshot_interval_seconds}s, levels={levels}")

    for i in range(n_rows):
        ts = ts_events[i]

        # Take snapshot(s) if we've passed the interval boundary
        while ts >= next_snapshot_ts:
            snap = book.get_book_snapshot(levels=levels)
            snap["timestamp"] = pd.Timestamp(next_snapshot_ts)
            snapshots.append(snap)
            next_snapshot_ts += np.timedelta64(interval_ns, "ns")

        # Process the event
        book.process_event(
            action=str(actions[i]),
            side=str(sides[i]),
            order_id=int(order_ids[i]),
            price=float(prices[i]),
            size=int(sizes[i]),
        )

        # Progress counter
        if (i + 1) % 500_000 == 0:
            elapsed = time.time() - t0
            rate = (i + 1) / elapsed
            eta = (n_rows - i - 1) / rate
            print(f"  [{i+1:>10,} / {n_rows:,}]  "
                  f"{elapsed:.1f}s elapsed, {rate:,.0f} events/s, "
                  f"ETA {eta:.0f}s  |  "
                  f"orders_tracked={len(book._orders):,}  "
                  f"bid_levels={len(book._bids):,}  "
                  f"ask_levels={len(book._asks):,}  "
                  f"unknown={book.unknown_order_events:,}")

    # Final snapshot
    if ts_events[-1] >= next_snapshot_ts - np.timedelta64(interval_ns, "ns"):
        snap = book.get_book_snapshot(levels=levels)
        snap["timestamp"] = pd.Timestamp(ts_events[-1])
        snapshots.append(snap)

    elapsed = time.time() - t0
    print(f"\n  Done: {n_rows:,} events in {elapsed:.1f}s "
          f"({n_rows/elapsed:,.0f} events/s)")
    print(f"  Snapshots: {len(snapshots):,}")
    print(f"  Final book state: "
          f"{len(book._orders):,} live orders, "
          f"{len(book._bids):,} bid levels, "
          f"{len(book._asks):,} ask levels")
    print(f"  Unknown order events (stale/pre-session): "
          f"{book.unknown_order_events:,}")

    # Build DataFrame
    snap_df = pd.DataFrame(snapshots)

    # Reorder columns: timestamp first, then bids, asks, derived
    col_order = ["timestamp"]
    for j in range(1, levels + 1):
        col_order.extend([f"bid_price_{j}", f"bid_size_{j}"])
    for j in range(1, levels + 1):
        col_order.extend([f"ask_price_{j}", f"ask_size_{j}"])
    col_order.extend(["spread", "mid_price", "book_imbalance"])
    snap_df = snap_df[col_order]

    return snap_df


# ── Main ───────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    TARGET_DATE = "2026-01-15"
    SNAPSHOT_INTERVAL = 1.0  # seconds
    LEVELS = 5
    OUT_PATH = Path(r"C:\Users\ttbea\OneDrive\Desktop\MBO_2025\processed\es\book_snapshots_20260115.parquet")

    # Load
    df = load_parquet()

    # Filter to target day
    day = filter_date(df, TARGET_DATE)

    # Reconstruct
    snapshots = reconstruct_day(day, TARGET_DATE,
                                snapshot_interval_seconds=SNAPSHOT_INTERVAL,
                                levels=LEVELS)

    # Print summary stats
    print("\n" + "=" * 70)
    print(f"BOOK SNAPSHOT SUMMARY -- {TARGET_DATE}")
    print("=" * 70)
    print(f"  Rows:          {len(snapshots):,}")
    print(f"  Time range:    {snapshots['timestamp'].min()} to {snapshots['timestamp'].max()}")
    print(f"  Interval:      {SNAPSHOT_INTERVAL}s")
    print(f"  Levels:        {LEVELS} per side")

    # BBO stats
    print(f"\n  Spread stats:")
    print(f"    mean:   {snapshots['spread'].mean():.4f}")
    print(f"    median: {snapshots['spread'].median():.4f}")
    print(f"    min:    {snapshots['spread'].min():.4f}")
    print(f"    max:    {snapshots['spread'].max():.4f}")

    print(f"\n  Mid-price stats:")
    print(f"    mean:   {snapshots['mid_price'].mean():.2f}")
    print(f"    min:    {snapshots['mid_price'].min():.2f}")
    print(f"    max:    {snapshots['mid_price'].max():.2f}")

    print(f"\n  Book imbalance stats:")
    print(f"    mean:   {snapshots['book_imbalance'].mean():.4f}")
    print(f"    std:    {snapshots['book_imbalance'].std():.4f}")
    print(f"    min:    {snapshots['book_imbalance'].min():.4f}")
    print(f"    max:    {snapshots['book_imbalance'].max():.4f}")

    # L1 best bid/ask sample
    print(f"\n  First 10 snapshots (L1):")
    print(f"  {'timestamp':>30s}  {'bid':>10s}  {'bsz':>6s}  {'ask':>10s}  {'asz':>6s}  {'spread':>8s}  {'imbal':>7s}")
    print(f"  {'-'*30}  {'-'*10}  {'-'*6}  {'-'*10}  {'-'*6}  {'-'*8}  {'-'*7}")
    for _, r in snapshots.head(10).iterrows():
        print(f"  {str(r['timestamp']):>30s}  "
              f"{r['bid_price_1']:>10.2f}  {int(r['bid_size_1']):>6d}  "
              f"{r['ask_price_1']:>10.2f}  {int(r['ask_size_1']):>6d}  "
              f"{r['spread']:>8.2f}  {r['book_imbalance']:>7.4f}")

    # Save
    snapshots.to_parquet(OUT_PATH, index=False, engine="pyarrow")
    sz = OUT_PATH.stat().st_size
    print(f"\n  Saved: {OUT_PATH}")
    print(f"  File size: {sz:,} bytes ({sz/1e6:.1f} MB)")
    print("=" * 70)
