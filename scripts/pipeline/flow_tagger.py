#!/usr/bin/env python3
"""
Aggressive vs Passive Flow Tagger -- classifies every ES trade by aggressor side.

Every trade has a maker (resting/passive) and a taker (aggressive/incoming).
The aggressor determines short-term direction pressure.

Provides:
  - tag_aggressor():      label each trade as BUY or SELL aggressor
  - compute_delta_bars(): aggregate into time/volume/tick bars with delta
  - compute_delta_profile(): volume-at-price delta (footprint foundation)

Usage:
    from flow_tagger import tag_aggressor, compute_delta_bars, compute_delta_profile
    from mbo_loader import load_parquet

    df = load_parquet()
    trades = tag_aggressor(df)
    bars = compute_delta_bars(trades, bar_type="time", bar_size=60)
    profile = compute_delta_profile(trades)
"""
from __future__ import annotations

import time
import warnings
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from mbo_loader import load_parquet, filter_date

# ── Paths ─────────────────────────────────────────────────────────────────
BASE = Path(r"C:\Users\ttbea\OneDrive\Desktop\MBO_2025\processed\es")
SNAP_PATH = BASE / "book_snapshots_2026-01" / "all_snapshots_202601.parquet"
TAGGED_PATH = BASE / "es_trades_tagged.parquet"
DELTA_BARS_PATH = BASE / "delta_bars_20260115.parquet"

# ── Per-instrument tick sizes (CME) ───────────────────────────────────────
# Registry used by compute_delta_profile to bin prices. Passing the wrong
# tick silently corrupts price buckets, so callers MUST supply the right
# one for their instrument.
#
# Source: CME contract specifications (minimum price fluctuation).
# Added 2026-04-15 as part of A2.3 pre-requisite fix (BLOCKER 1+2 in
# A2.1_pipeline_audit.csv).
TICK_SIZES = {
    "ES": 0.25,
    "NQ": 0.25,
    "CL": 0.01,
    "GC": 0.10,
    "ZC": 0.25,
    "ZS": 0.25,
    "HE": 0.025,
    "LE": 0.025,
}

# Module-level default kept ONLY for the __main__ demo block (ES, Jan 2026),
# which predates the registry. New code must not read this; call
# compute_delta_profile(..., tick=TICK_SIZES[instrument]) instead.
TICK = 0.25


# ═══════════════════════════════════════════════════════════════════════════
#  1.  Tag Aggressor
# ═══════════════════════════════════════════════════════════════════════════
def tag_aggressor(
    df: pd.DataFrame,
    snapshots: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """Tag each trade with the aggressor side.

    Primary method: uses the ``side`` field on Trade (action=T) messages.
    In Databento MBO the T message records the **aggressor** order, so::

        T side = 'B' (Bid)  →  BUY_AGGRESSOR   (aggressive buy lifted the ask)
        T side = 'A' (Ask)  →  SELL_AGGRESSOR   (aggressive sell hit the bid)

    Empirically verified against this dataset:
        • T side=B and F side=A share the same match timestamp, confirming
          T = aggressor order, F = resting order (opposite sides).
        • Consecutive T side=B trades correlate with price *increases*,
          T side=A with *decreases* — correct for buy/sell aggression.

    Fallback: if ``side`` is missing or ambiguous, compares trade price
    to the nearest BBO snapshot (trade ≥ ask → BUY, trade ≤ bid → SELL).

    Args:
        df: Full MBO DataFrame (all actions).
        snapshots: Optional book snapshots for BBO fallback.  If None and
            fallback is needed, loads from the default path.

    Returns:
        DataFrame of Trade (action=T) rows with added columns:
            aggressor_side  — 'BUY_AGGRESSOR' | 'SELL_AGGRESSOR' | 'UNKNOWN'
            is_buy_aggressor — bool
    """
    trades = df.loc[df["action"] == "T"].copy()

    # ── Primary: direct side mapping ──────────────────────────────────────
    trades["aggressor_side"] = trades["side"].map(
        {"B": "BUY_AGGRESSOR", "A": "SELL_AGGRESSOR"}
    )
    trades["is_buy_aggressor"] = trades["side"] == "B"

    # ── Fallback for missing / ambiguous side ─────────────────────────────
    unknown_mask = trades["aggressor_side"].isna()
    n_unknown = int(unknown_mask.sum())

    if n_unknown > 0 and snapshots is None:
        if SNAP_PATH.exists():
            snapshots = pd.read_parquet(SNAP_PATH)

    if n_unknown > 0 and snapshots is not None:
        snap_ts = snapshots["timestamp"].values.astype("int64")
        snap_bids = snapshots["bid_price_1"].values
        snap_asks = snapshots["ask_price_1"].values

        unk_idx = trades.index[unknown_mask]
        for ix in unk_idx:
            row = trades.loc[ix]
            ts_val = np.int64(row["ts_event"].value)
            px = float(row["price"])

            si = np.searchsorted(snap_ts, ts_val)
            si = min(max(si, 0), len(snap_ts) - 1)
            bid = snap_bids[si]
            ask = snap_asks[si]

            if px >= ask:
                trades.at[ix, "aggressor_side"] = "BUY_AGGRESSOR"
                trades.at[ix, "is_buy_aggressor"] = True
            elif px <= bid:
                trades.at[ix, "aggressor_side"] = "SELL_AGGRESSOR"
                trades.at[ix, "is_buy_aggressor"] = False
            else:
                trades.at[ix, "aggressor_side"] = "UNKNOWN"
                trades.at[ix, "is_buy_aggressor"] = False

    # Any still-NaN → UNKNOWN
    still_na = trades["aggressor_side"].isna()
    if still_na.any():
        trades.loc[still_na, "aggressor_side"] = "UNKNOWN"
        trades.loc[still_na, "is_buy_aggressor"] = False

    return trades


# ═══════════════════════════════════════════════════════════════════════════
#  2.  Delta Bars
# ═══════════════════════════════════════════════════════════════════════════
def compute_delta_bars(
    trades_df: pd.DataFrame,
    bar_type: str = "time",
    bar_size: int = 60,
) -> pd.DataFrame:
    """Aggregate tagged trades into delta bars.

    Args:
        trades_df: Output of tag_aggressor() — must have columns
            ts_event, price, size, is_buy_aggressor.
        bar_type:
            'time'   — group by *bar_size*-second intervals (default 60).
            'volume' — new bar every *bar_size* contracts (e.g. 5000).
            'tick'   — new bar every *bar_size* trades (e.g. 500).
        bar_size: Interval size (seconds, contracts, or trades).

    Returns:
        DataFrame with columns: timestamp, open, high, low, close,
        volume, buy_volume, sell_volume, delta, cumulative_delta.
    """
    if bar_type == "time":
        return _time_bars(trades_df, bar_size)
    elif bar_type == "volume":
        return _volume_bars(trades_df, bar_size)
    elif bar_type == "tick":
        return _tick_bars(trades_df, bar_size)
    else:
        raise ValueError(f"Unknown bar_type: {bar_type!r}. "
                         f"Use 'time', 'volume', or 'tick'.")


def _agg_bar(group: pd.DataFrame) -> dict:
    """Compute OHLCV + delta for one bar from a group of trades."""
    buy_mask = group["is_buy_aggressor"]
    buy_vol = int(group.loc[buy_mask, "size"].sum())
    sell_vol = int(group.loc[~buy_mask, "size"].sum())
    return {
        "open": float(group["price"].iloc[0]),
        "high": float(group["price"].max()),
        "low": float(group["price"].min()),
        "close": float(group["price"].iloc[-1]),
        "volume": int(group["size"].sum()),
        "buy_volume": buy_vol,
        "sell_volume": sell_vol,
        "delta": buy_vol - sell_vol,
    }


def _time_bars(trades_df: pd.DataFrame, seconds: int) -> pd.DataFrame:
    """Time-based bars."""
    df = trades_df.copy()
    df = df.sort_values("ts_event")

    # Floor timestamps to bar boundaries
    ts = df["ts_event"]
    if ts.dt.tz is not None:
        ts_floor = ts.dt.floor(f"{seconds}s")
    else:
        ts_floor = ts.dt.floor(f"{seconds}s")

    df["_bar_ts"] = ts_floor

    bars = []
    for bar_ts, grp in df.groupby("_bar_ts"):
        row = _agg_bar(grp)
        row["timestamp"] = bar_ts
        bars.append(row)

    result = pd.DataFrame(bars)
    result = result.sort_values("timestamp").reset_index(drop=True)

    # Cumulative delta
    result["cumulative_delta"] = result["delta"].cumsum()

    # Reorder columns
    cols = ["timestamp", "open", "high", "low", "close", "volume",
            "buy_volume", "sell_volume", "delta", "cumulative_delta"]
    return result[cols]


def _volume_bars(trades_df: pd.DataFrame, target_vol: int) -> pd.DataFrame:
    """Volume-based bars — new bar every target_vol contracts."""
    df = trades_df.sort_values("ts_event").reset_index(drop=True)
    prices = df["price"].values
    sizes = df["size"].values
    is_buy = df["is_buy_aggressor"].values
    ts = df["ts_event"].values

    bars = []
    cum_vol = 0
    bar_start = 0

    for i in range(len(df)):
        cum_vol += sizes[i]
        if cum_vol >= target_vol:
            grp = df.iloc[bar_start : i + 1]
            row = _agg_bar(grp)
            row["timestamp"] = pd.Timestamp(ts[bar_start])
            bars.append(row)
            bar_start = i + 1
            cum_vol = 0

    # Trailing partial bar
    if bar_start < len(df):
        grp = df.iloc[bar_start:]
        row = _agg_bar(grp)
        row["timestamp"] = pd.Timestamp(ts[bar_start])
        bars.append(row)

    result = pd.DataFrame(bars)
    result["cumulative_delta"] = result["delta"].cumsum()

    cols = ["timestamp", "open", "high", "low", "close", "volume",
            "buy_volume", "sell_volume", "delta", "cumulative_delta"]
    return result[cols]


def _tick_bars(trades_df: pd.DataFrame, n_ticks: int) -> pd.DataFrame:
    """Tick-based bars — new bar every n_ticks trades."""
    df = trades_df.sort_values("ts_event").reset_index(drop=True)
    ts = df["ts_event"].values

    bars = []
    for start in range(0, len(df), n_ticks):
        end = min(start + n_ticks, len(df))
        grp = df.iloc[start:end]
        row = _agg_bar(grp)
        row["timestamp"] = pd.Timestamp(ts[start])
        bars.append(row)

    result = pd.DataFrame(bars)
    result["cumulative_delta"] = result["delta"].cumsum()

    cols = ["timestamp", "open", "high", "low", "close", "volume",
            "buy_volume", "sell_volume", "delta", "cumulative_delta"]
    return result[cols]


# ═══════════════════════════════════════════════════════════════════════════
#  3.  Delta Profile (Volume at Price)
# ═══════════════════════════════════════════════════════════════════════════
def compute_delta_profile(
    trades_df: pd.DataFrame,
    tick: Optional[float] = None,
    instrument: Optional[str] = None,
) -> pd.DataFrame:
    """Compute volume-at-price delta profile (footprint chart foundation).

    Groups trades by price level and computes buy/sell volume and delta at
    each price. The price-bin width is the instrument's tick size.

    Args:
        trades_df: Output of tag_aggressor().
        tick: Tick size in price units (e.g. 0.25 for ES, 0.01 for CL).
            Exactly one of ``tick`` or ``instrument`` should be supplied.
        instrument: Instrument symbol (e.g. "ES", "CL"); looked up in
            ``TICK_SIZES``. Alternative to passing ``tick`` directly.

    Precedence: if both are supplied, ``tick`` wins and must match
    ``TICK_SIZES[instrument]``; mismatches raise ``ValueError``.

    If neither is supplied, falls back to the legacy module-level
    ``TICK = 0.25`` with a ``DeprecationWarning``. New code (post
    A2.3 pre-requisite fix) must supply one of the two parameters
    explicitly — the silent-ES-default is preserved only so existing
    ES-only call sites do not break immediately.

    Returns:
        DataFrame indexed by price with columns: total_volume, buy_volume,
        sell_volume, delta, trade_count.
    """
    # ── Resolve tick size ────────────────────────────────────────────────
    if instrument is not None:
        if instrument not in TICK_SIZES:
            raise ValueError(
                f"Unknown instrument {instrument!r}; "
                f"expected one of {sorted(TICK_SIZES)}"
            )
        inst_tick = TICK_SIZES[instrument]
        if tick is not None and tick != inst_tick:
            raise ValueError(
                f"tick={tick} does not match TICK_SIZES[{instrument!r}]="
                f"{inst_tick}; pass only one, or ensure they agree"
            )
        resolved_tick = inst_tick
    elif tick is not None:
        resolved_tick = float(tick)
    else:
        warnings.warn(
            "compute_delta_profile called without tick or instrument; "
            "falling back to module-level TICK=0.25 (ES). This fallback "
            "is retained only for the ES __main__ demo and for legacy "
            "ES-only call sites; multi-instrument code must pass tick "
            "or instrument explicitly. This warning will become an "
            "error in a future release.",
            DeprecationWarning,
            stacklevel=2,
        )
        resolved_tick = TICK

    df = trades_df.copy()
    buy_mask = df["is_buy_aggressor"]

    # Round prices to tick (should already be, but ensure)
    df["price_tick"] = (df["price"] / resolved_tick).round() * resolved_tick

    grouped = df.groupby("price_tick")

    profile = pd.DataFrame({
        "total_volume": grouped["size"].sum(),
        "buy_volume": df.loc[buy_mask].groupby("price_tick")["size"].sum(),
        "sell_volume": df.loc[~buy_mask].groupby("price_tick")["size"].sum(),
        "trade_count": grouped.size(),
    }).fillna(0).astype({"buy_volume": int, "sell_volume": int,
                          "total_volume": int, "trade_count": int})

    profile["delta"] = profile["buy_volume"] - profile["sell_volume"]
    profile.index.name = "price"
    profile = profile.sort_index()

    return profile


# ═══════════════════════════════════════════════════════════════════════════
#  Main
# ═══════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    t_start = time.time()

    # ── Load ──────────────────────────────────────────────────────────────
    print("=" * 70)
    print("AGGRESSIVE vs PASSIVE FLOW TAGGER")
    print("=" * 70)
    df = load_parquet()

    # ── Tag all trades ────────────────────────────────────────────────────
    print("\nTagging aggressor on all Trade (action=T) rows...")
    t0 = time.time()
    trades = tag_aggressor(df)
    print(f"  Tagged {len(trades):,} trades in {time.time()-t0:.1f}s")

    # ── Aggressor stats ───────────────────────────────────────────────────
    n_total = len(trades)
    n_buy = int(trades["is_buy_aggressor"].sum())
    n_sell = int((trades["aggressor_side"] == "SELL_AGGRESSOR").sum())
    n_unk = int((trades["aggressor_side"] == "UNKNOWN").sum())

    buy_vol = int(trades.loc[trades["is_buy_aggressor"], "size"].sum())
    sell_vol = int(trades.loc[trades["aggressor_side"] == "SELL_AGGRESSOR", "size"].sum())
    total_vol = int(trades["size"].sum())

    print(f"\n  AGGRESSOR BREAKDOWN (Trade rows):")
    print(f"  {'':>25} {'Trades':>12} {'Volume':>14}")
    print(f"  {'-'*25} {'-'*12} {'-'*14}")
    print(f"  {'BUY_AGGRESSOR':>25} {n_buy:>12,} {buy_vol:>14,}")
    print(f"  {'SELL_AGGRESSOR':>25} {n_sell:>12,} {sell_vol:>14,}")
    print(f"  {'UNKNOWN':>25} {n_unk:>12,} {'':>14}")
    print(f"  {'-'*25} {'-'*12} {'-'*14}")
    print(f"  {'TOTAL':>25} {n_total:>12,} {total_vol:>14,}")

    pct_buy_trades = n_buy / n_total * 100
    pct_sell_trades = n_sell / n_total * 100
    pct_unk_trades = n_unk / n_total * 100
    pct_buy_vol = buy_vol / total_vol * 100
    pct_sell_vol = sell_vol / total_vol * 100

    print(f"\n  By trade count:  buy={pct_buy_trades:.2f}%  "
          f"sell={pct_sell_trades:.2f}%  unknown={pct_unk_trades:.2f}%")
    print(f"  By volume:       buy={pct_buy_vol:.2f}%  "
          f"sell={pct_sell_vol:.2f}%")

    # ── Balance verification ──────────────────────────────────────────────
    imbalance = abs(buy_vol - sell_vol) / total_vol * 100
    print(f"\n  BALANCE VERIFICATION:")
    print(f"    |buy_vol - sell_vol| / total_vol = {imbalance:.2f}%")
    if imbalance < 5:
        print(f"    PASS — within 5% tolerance (balanced as expected)")
    else:
        print(f"    WARNING — {imbalance:.2f}% imbalance exceeds 5% threshold!")
        print(f"    Check aggressor tagging logic.")

    # ── Direction correlation verification ────────────────────────────────
    # If tagging is correct, positive delta should predict price increases.
    # Compute 5-minute bar delta vs price change across all days.
    print(f"\n  DIRECTION CORRELATION VERIFICATION:")
    bars_5m = compute_delta_bars(trades, bar_type="time", bar_size=300)
    dp = bars_5m["close"] - bars_5m["open"]
    corr = bars_5m["delta"].corr(dp)
    print(f"    5-min delta vs price change correlation: {corr:.4f}")
    if corr > 0:
        print(f"    PASS — positive correlation confirms correct aggressor tagging")
    else:
        print(f"    WARNING — negative correlation suggests inverted tagging!")

    # ── Jan 15 delta bars (1-minute) ──────────────────────────────────────
    print(f"\n{'='*70}")
    print(f"JAN 15 DELTA BARS (1-minute)")
    print(f"{'='*70}")

    jan15_trades = trades[
        (trades["ts_event"] >= pd.Timestamp("2026-01-15", tz="UTC")) &
        (trades["ts_event"] < pd.Timestamp("2026-01-16", tz="UTC"))
    ]
    print(f"  Jan 15 trades: {len(jan15_trades):,}")

    bars_1m = compute_delta_bars(jan15_trades, bar_type="time", bar_size=60)
    print(f"  1-minute bars: {len(bars_1m):,}")
    print(f"  Max delta bar:      {bars_1m['delta'].max():>+8,} contracts")
    print(f"  Min delta bar:      {bars_1m['delta'].min():>+8,} contracts")
    print(f"  Mean |delta|:       {bars_1m['delta'].abs().mean():>8,.1f} contracts")
    print(f"  Cumulative delta EOD: {bars_1m['cumulative_delta'].iloc[-1]:>+8,} contracts")

    # Price range
    print(f"  Price range:        {bars_1m['low'].min():.2f} — {bars_1m['high'].max():.2f}")

    # First/last bars
    print(f"\n  First 5 bars:")
    print(f"  {'timestamp':>30}  {'O':>8}  {'H':>8}  {'L':>8}  {'C':>8}  "
          f"{'vol':>6}  {'buy':>6}  {'sell':>6}  {'delta':>7}  {'cum_d':>7}")
    for _, r in bars_1m.head(5).iterrows():
        print(f"  {str(r['timestamp']):>30}  "
              f"{r['open']:>8.2f}  {r['high']:>8.2f}  "
              f"{r['low']:>8.2f}  {r['close']:>8.2f}  "
              f"{int(r['volume']):>6}  {int(r['buy_volume']):>6}  "
              f"{int(r['sell_volume']):>6}  {int(r['delta']):>+7}  "
              f"{int(r['cumulative_delta']):>+7}")

    print(f"\n  Last 5 bars:")
    for _, r in bars_1m.tail(5).iterrows():
        print(f"  {str(r['timestamp']):>30}  "
              f"{r['open']:>8.2f}  {r['high']:>8.2f}  "
              f"{r['low']:>8.2f}  {r['close']:>8.2f}  "
              f"{int(r['volume']):>6}  {int(r['buy_volume']):>6}  "
              f"{int(r['sell_volume']):>6}  {int(r['delta']):>+7}  "
              f"{int(r['cumulative_delta']):>+7}")

    # ── Delta profile for Jan 15 ─────────────────────────────────────────
    print(f"\n  Delta profile (top 10 most-traded prices, Jan 15):")
    profile = compute_delta_profile(jan15_trades)
    top10 = profile.sort_values("total_volume", ascending=False).head(10)
    print(f"  {'price':>10}  {'total_vol':>10}  {'buy_vol':>10}  "
          f"{'sell_vol':>10}  {'delta':>8}  {'trades':>8}")
    for px, r in top10.iterrows():
        print(f"  {px:>10.2f}  {int(r['total_volume']):>10,}  "
              f"{int(r['buy_volume']):>10,}  {int(r['sell_volume']):>10,}  "
              f"{int(r['delta']):>+8,}  {int(r['trade_count']):>8,}")

    # ── Save ──────────────────────────────────────────────────────────────
    print(f"\n{'='*70}")
    print("SAVING FILES")
    print(f"{'='*70}")

    trades.to_parquet(TAGGED_PATH, index=False, engine="pyarrow")
    sz1 = TAGGED_PATH.stat().st_size
    print(f"  Tagged trades: {TAGGED_PATH}")
    print(f"    {len(trades):,} rows, {sz1:,} bytes ({sz1/1e6:.1f} MB)")

    bars_1m.to_parquet(DELTA_BARS_PATH, index=False, engine="pyarrow")
    sz2 = DELTA_BARS_PATH.stat().st_size
    print(f"  Jan 15 bars:   {DELTA_BARS_PATH}")
    print(f"    {len(bars_1m):,} rows, {sz2:,} bytes ({sz2/1e3:.1f} KB)")

    elapsed = time.time() - t_start
    print(f"\n  Total elapsed: {elapsed:.1f}s")
    print("=" * 70)
