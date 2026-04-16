#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""mm_utils.py — Shared utilities for ES market making backtest."""
from __future__ import annotations
import warnings
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=FutureWarning)

BASE = Path(r"C:\Users\ttbea\OneDrive\Desktop\MBO_2025\processed\es")

TICK         = 0.25
TICK_VALUE   = 12.50    # $12.50 per tick
COMMISSION   = 2.48     # round-trip
SLIPPAGE_MKT = 0.5 * TICK  # 0.5 tick slippage on market exits (in price points)
NS           = 1_000_000_000


def et_offset(month_key: str) -> int:
    m = int(month_key.split("-")[1])
    return 4 if 3 <= m <= 11 else 5


def window_bounds_for_date(date_str: str, offset: int) -> Tuple[int, int]:
    """Return (win_s_ns, win_e_ns) for 10:00-11:15 ET."""
    day = pd.Timestamp(date_str, tz="UTC")
    s = int((day + pd.Timedelta(hours=10 + offset)).value)
    e = int((day + pd.Timedelta(hours=11 + offset, minutes=15)).value)
    return s, e


def load_month(month_key: str) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Load trades and snapshots for one month. Returns (trades_df, snaps_df)."""
    tp = BASE / f"es_trades_tagged_{month_key}.parquet"
    sp = BASE / f"book_snapshots_{month_key}/all_snapshots_{month_key}.parquet"
    trades = pd.read_parquet(tp)
    snaps  = pd.read_parquet(sp)
    for df, col in [(trades, "ts_event"), (snaps, "timestamp")]:
        if df[col].dt.tz is None:
            df[col] = pd.to_datetime(df[col], utc=True)
        else:
            df[col] = df[col].dt.tz_convert("UTC")
    trades.sort_values("ts_event", inplace=True)
    snaps.sort_values("timestamp",  inplace=True)
    trades.reset_index(drop=True, inplace=True)
    snaps.reset_index(drop=True,  inplace=True)
    return trades, snaps


def load_cancel_arrays(month_key: str) -> Tuple[np.ndarray, np.ndarray]:
    """
    Load MBO cancel events (action='C') only.
    Returns (c_ts_ns [int64], c_is_bid [int8])
    c_is_bid: 1 if bid cancel (side='B'), 0 if ask cancel (side='A').
    """
    mp = BASE / f"es_mbo_{month_key}.parquet"
    try:
        import pyarrow.parquet as pq
        table = pq.read_table(str(mp), columns=["ts_event", "side"],
                              filters=[("action", "==", "C")])
        df = table.to_pandas()
    except Exception:
        df = pd.read_parquet(mp, columns=["ts_event", "action", "side"])
        df = df[df["action"] == "C"].reset_index(drop=True)

    if df["ts_event"].dt.tz is None:
        df["ts_event"] = pd.to_datetime(df["ts_event"], utc=True)
    c_ts = df["ts_event"].values.astype("int64")
    c_bid = (df["side"].values == "B").astype(np.int8)
    return c_ts, c_bid


def prep_arrays(trades_df: pd.DataFrame, snaps_df: pd.DataFrame):
    """
    Convert dataframes to numpy arrays for fast computation.
    Returns dict with:
      t_ts, t_price, t_size, t_is_sell  — trade arrays
      s_ts, s_bid1, s_ask1, s_bidsz1, s_mid, s_spread  — snapshot arrays
    """
    t_ts    = trades_df["ts_event"].values.astype("int64")
    t_price = trades_df["price"].values.astype("float64")
    t_size  = trades_df["size"].values.astype("int64")

    # Aggressor side: is_buy_aggressor=True → buyer aggressor → side='B'
    # Sell aggressor = someone selling into bids → fills limit buys
    if "is_buy_aggressor" in trades_df.columns:
        t_is_sell = (~trades_df["is_buy_aggressor"].values).astype(np.int8)
    elif "side" in trades_df.columns:
        t_is_sell = (trades_df["side"].values == "A").astype(np.int8)  # 'A' = sell aggressor
    else:
        t_is_sell = np.zeros(len(trades_df), dtype=np.int8)

    s_ts     = snaps_df["timestamp"].values.astype("int64")
    s_bid1   = snaps_df["bid_price_1"].values.astype("float64")
    s_ask1   = snaps_df["ask_price_1"].values.astype("float64")
    s_bidsz1 = snaps_df["bid_size_1"].values.astype("float64")
    s_mid    = ((s_bid1 + s_ask1) / 2.0)
    s_spread = (s_ask1 - s_bid1)

    return dict(
        t_ts=t_ts, t_price=t_price, t_size=t_size, t_is_sell=t_is_sell,
        s_ts=s_ts, s_bid1=s_bid1, s_ask1=s_ask1, s_bidsz1=s_bidsz1,
        s_mid=s_mid, s_spread=s_spread,
    )


def queue_fill_time(t_ts: np.ndarray, t_price: np.ndarray, t_size: np.ndarray,
                    t_is_sell: np.ndarray,
                    t_place_ns: int, bid_price: float, queue_pos: float,
                    max_s: float = 120.0) -> Tuple[float, float]:
    """
    Estimate time-to-fill for a limit buy at bid_price with queue_pos contracts ahead.
    Scan sell-aggressor trades at price <= bid_price from t_place_ns onward.
    Returns (fill_time_ns, ttf_seconds). fill_time_ns=NaN if not filled within max_s.
    """
    max_ns = int(max_s * NS)
    deadline_ns = t_place_ns + max_ns

    # Find trades after placement
    i0 = int(np.searchsorted(t_ts, t_place_ns, "right"))
    i1 = int(np.searchsorted(t_ts, deadline_ns, "right"))

    cum = 0.0
    for i in range(i0, i1):
        if t_is_sell[i] and t_price[i] <= bid_price + 1e-9:
            cum += float(t_size[i])
            if cum >= queue_pos:
                fill_ns = float(t_ts[i])
                return fill_ns, (fill_ns - t_place_ns) / NS
    return float("nan"), float("nan")


def get_mid_at(s_ts: np.ndarray, s_mid: np.ndarray, query_ns: int) -> float:
    """Return mid price at or just before query_ns."""
    idx = int(np.searchsorted(s_ts, query_ns, "right")) - 1
    if idx < 0:
        return float("nan")
    return float(s_mid[idx])
