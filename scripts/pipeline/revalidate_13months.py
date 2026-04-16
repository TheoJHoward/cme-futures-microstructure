#!/usr/bin/env python3
"""
Re-run full 13-month validation after DST bug fix.

The DST fix (strategy_improvements.py, pool_fade_strategy.py) replaces
hardcoded EST UTC times with DST-aware ET conversion. This means EDT months
(Mar-Oct) now get signals from 9:45-11:15 AM ET instead of 10:45-11:15 AM ET.

Runs production config on all 13 months and compares against old results.

Usage:
    python -u revalidate_13months.py
"""
from __future__ import annotations

import gc
import sys
import time
import warnings
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
warnings.filterwarnings("ignore", category=FutureWarning)

BASE = Path(r"C:\Users\ttbea\OneDrive\Desktop\MBO_2025\processed\es")

from strategy_improvements import (
    ImprovementFlags, ImprovedStrategy, run_day_improved,
    _empty_result, TICK, MONTH_DATA,
)
from backtest_engine import Position
from event_annotator import classify_regime, classify_regime_causal
from flow_tagger import compute_delta_bars

# ── Import event calendar ────────────────────────────────────────────
try:
    from oos_events import (
        get_events_for_month,
        event_times_utc as oos_event_times_utc,
        MONTH_UTC_OFFSET,
    )
    HAS_EVENTS = True
except ImportError:
    HAS_EVENTS = False
    MONTH_UTC_OFFSET = {}

# ═══════════════════════════════════════════════════════════════════════
#  All 13 months
# ═══════════════════════════════════════════════════════════════════════

# Original 9 months from MONTH_DATA
# Plus 4 OOS months
OOS_MONTHS = {
    "2025-01": {
        "trades": BASE / "es_trades_tagged_2025-01.parquet",
        "snaps":  BASE / "book_snapshots_2025-01" / "all_snapshots_2025-01.parquet",
    },
    "2025-05": {
        "trades": BASE / "es_trades_tagged_2025-05.parquet",
        "snaps":  BASE / "book_snapshots_2025-05" / "all_snapshots_2025-05.parquet",
    },
    "2025-07": {
        "trades": BASE / "es_trades_tagged_2025-07.parquet",
        "snaps":  BASE / "book_snapshots_2025-07" / "all_snapshots_2025-07.parquet",
    },
    "2025-12": {
        "trades": BASE / "es_trades_tagged_2025-12.parquet",
        "snaps":  BASE / "book_snapshots_2025-12" / "all_snapshots_2025-12.parquet",
    },
}

NEW_MONTH_UTC_OFFSET = {
    "2025-01": 5, "2025-05": 4, "2025-07": 4, "2025-12": 5,
}

ALL_MONTHS = {**MONTH_DATA, **OOS_MONTHS}

# DST classification for reference
DST_TYPE = {}
for mk in ALL_MONTHS:
    month_num = int(mk.split("-")[1])
    DST_TYPE[mk] = "EDT" if 3 <= month_num <= 10 else "EST"


# ═══════════════════════════════════════════════════════════════════════
#  DynamicStopStrategy
# ═══════════════════════════════════════════════════════════════════════

class DynamicStopStrategy(ImprovedStrategy):
    """Production strategy with 8-tick dynamic stops in HV+TRENDING."""

    def __init__(self, wide_stop_ticks: int = 8, **kwargs):
        super().__init__(**kwargs)
        self.wide_stop_ticks = wide_stop_ticks

    def on_snapshot(self, timestamp, snap, delta_bars, position, context):
        signal = super().on_snapshot(timestamp, snap, delta_bars,
                                     position, context)
        if signal is None:
            return None

        signal_type = signal.get("_signal_type", "")
        action = signal.get("action", "")
        mid = float(snap["mid_price"])

        if signal_type not in ("VACUUM", "SPOOF_FADE"):
            return signal

        ts = pd.Timestamp(timestamp)
        regime = self._get_regime(ts.value)

        if regime in ("HIGH_VOLATILITY", "TRENDING_UP", "TRENDING_DOWN"):
            if action == "BUY":
                signal["stop_loss"] = mid - self.wide_stop_ticks * TICK
            elif action == "SELL":
                signal["stop_loss"] = mid + self.wide_stop_ticks * TICK

        return signal


# ═══════════════════════════════════════════════════════════════════════
#  Production parameters (FROZEN)
# ═══════════════════════════════════════════════════════════════════════

PRODUCTION_FLAGS = ImprovementFlags(
    dynamic_stops=False,        # DynamicStopStrategy handles it
    time_filter=True,
    strict_depth=False,
    kill_low_vol=False,
    trailing_stop=False,
    delta_confirm_spoof=True,
    delayed_entry=False,
    stacked_signals=False,
)

PRODUCTION_KWARGS = {
    "vacuum_target": 8,
    "vacuum_stop": 6,
    "min_delta_threshold": 200,
    "pool_threshold": 4.0,
}


# ═══════════════════════════════════════════════════════════════════════
#  Helpers
# ═══════════════════════════════════════════════════════════════════════

def load_month(month_key: str, paths: dict) -> dict:
    """Load trades + snapshots for one month."""
    t0 = time.time()
    trades = pd.read_parquet(paths["trades"])
    snaps = pd.read_parquet(paths["snaps"])

    if not hasattr(snaps["timestamp"].dtype, "tz") or snaps["timestamp"].dt.tz is None:
        snaps["timestamp"] = pd.to_datetime(snaps["timestamp"], utc=True)
    if not hasattr(trades["ts_event"].dtype, "tz") or trades["ts_event"].dt.tz is None:
        trades["ts_event"] = pd.to_datetime(trades["ts_event"], utc=True)

    elapsed = time.time() - t0
    print(f"    {month_key} ({DST_TYPE.get(month_key, '?')}): "
          f"{len(trades):>10,} trades  {len(snaps):>8,} snaps  ({elapsed:.1f}s)")
    return {"trades": trades, "snaps": snaps}


def get_dates(snaps: pd.DataFrame) -> list[str]:
    return sorted(str(d) for d in snaps["timestamp"].dt.date.unique())


def compute_regimes(snaps, trades, dates):
    regime_dfs = {}
    for date in dates:
        try:
            rdf = classify_regime_causal(snaps, trades, date)
            if len(rdf) > 0:
                regime_dfs[date] = rdf
        except Exception:
            pass
    return regime_dfs


def build_event_times(dates):
    event_times = {}
    if not HAS_EVENTS:
        return event_times

    all_offsets = {**MONTH_UTC_OFFSET, **NEW_MONTH_UTC_OFFSET}
    for date_str in dates:
        date_obj = pd.Timestamp(date_str).date()
        mk = f"{date_obj.year:04d}-{date_obj.month:02d}"
        if mk in all_offsets:
            try:
                events = get_events_for_month(date_obj.year, date_obj.month)
                day_events = events.get(date_str, [])
                if day_events:
                    times = oos_event_times_utc(date_str, day_events, all_offsets[mk])
                    if times:
                        event_times[date_str] = times
            except Exception:
                pass
    return event_times


def compute_stats(results):
    trades = sum(r["num_trades"] for r in results)
    wins = sum(r["wins"] for r in results)
    losses = sum(r["losses"] for r in results)
    timeouts = sum(r["timeouts"] for r in results)
    net = sum(r["net_pnl"] for r in results)
    wr = wins / trades if trades > 0 else 0.0
    per_trade = net / trades if trades > 0 else 0.0

    daily_pnls = [r["net_pnl"] for r in results]
    cum = np.cumsum(daily_pnls)
    peak = np.maximum.accumulate(cum)
    max_dd = float((peak - cum).max()) if len(cum) > 0 else 0.0

    if len(daily_pnls) > 1:
        std = np.std(daily_pnls, ddof=1)
        sharpe = (np.mean(daily_pnls) / std * np.sqrt(252)) if std > 0 else 0.0
    else:
        sharpe = 0.0

    return {
        "days": len(results),
        "trades": trades,
        "wins": wins,
        "losses": losses,
        "timeouts": timeouts,
        "wr": wr,
        "net_pnl": net,
        "per_trade": per_trade,
        "max_dd": max_dd,
        "sharpe": sharpe,
    }


# ═══════════════════════════════════════════════════════════════════════
#  MAIN
# ═══════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    t_grand = time.perf_counter()

    print("=" * 90)
    print("13-MONTH CONSERVATIVE RE-VALIDATION")
    print("=" * 90)
    print(f"  Two bias-removal changes applied:")
    print(f"    1. CAUSAL regime classifier (no lookahead) — rolling 12-window")
    print(f"       percentiles instead of full-day retroactive classification")
    print(f"    2. 0.5-tick adverse slippage on ALL entries — models real fills")
    print(f"  Parameters: FROZEN production config")
    print(f"    vacuum_target=8, vacuum_stop=6, min_delta=200")
    print(f"    pool_threshold=4.0, dynamic_stops=8-tick (HV+TRENDING)")
    print(f"    delta_confirm_spoof=True, time_filter=True")

    # Previous results (optimistic baseline with lookahead + no slippage)
    OLD_RESULTS = {
        "trades": 2323, "wr": 0.714, "per_trade": 34.98,
        "net_pnl": 81264.0, "sharpe": 12.16,
    }

    # ── Load all 13 months ───────────────────────────────────────────
    print(f"\n{'=' * 90}")
    print("PHASE 1: LOADING ALL 13 MONTHS")
    print(f"{'=' * 90}")

    all_data: dict[str, dict] = {}
    for month_key in sorted(ALL_MONTHS.keys()):
        paths = ALL_MONTHS[month_key]
        # Check files exist
        if not Path(paths["trades"]).exists():
            print(f"    {month_key}: MISSING trades file, skipping")
            continue
        if not Path(paths["snaps"]).exists():
            print(f"    {month_key}: MISSING snaps file, skipping")
            continue
        all_data[month_key] = load_month(month_key, paths)

    print(f"\n  Loaded {len(all_data)} months")

    # ── Compute regimes and event times ──────────────────────────────
    print(f"\n{'=' * 90}")
    print("PHASE 2: COMPUTING REGIMES + EVENT TIMES")
    print(f"{'=' * 90}")

    all_regime_dfs: dict[str, pd.DataFrame] = {}
    all_dates_by_month: dict[str, list[str]] = {}

    for month_key in sorted(all_data.keys()):
        d = all_data[month_key]
        dates = get_dates(d["snaps"])
        all_dates_by_month[month_key] = dates
        rdfs = compute_regimes(d["snaps"], d["trades"], dates)
        all_regime_dfs.update(rdfs)
        print(f"    {month_key}: {len(dates)} days, {len(rdfs)} with regimes")

    all_dates = sorted(
        date for dates in all_dates_by_month.values() for date in dates)
    event_times = build_event_times(all_dates)
    print(f"\n  Total: {len(all_dates)} trading days, "
          f"{len(all_regime_dfs)} with regimes, "
          f"{len(event_times)} with events")

    # ── Run backtest ─────────────────────────────────────────────────
    print(f"\n{'=' * 90}")
    print("PHASE 3: RUNNING PRODUCTION STRATEGY ON ALL 13 MONTHS")
    print(f"{'=' * 90}")

    strategy = DynamicStopStrategy(
        wide_stop_ticks=8,
        flags=PRODUCTION_FLAGS,
        regime_dfs=all_regime_dfs,
        event_times=event_times,
        **PRODUCTION_KWARGS,
    )

    month_results: dict[str, list[dict]] = {}
    total_progress = 0

    for month_key in sorted(all_data.keys()):
        dates = all_dates_by_month[month_key]
        d = all_data[month_key]
        day_results = []

        for date_str in dates:
            r = run_day_improved(
                strategy=strategy,
                trades_df=d["trades"],
                snapshots_df=d["snaps"],
                date=date_str,
                flags=PRODUCTION_FLAGS,
            )
            day_results.append(r)
            total_progress += 1

        month_results[month_key] = day_results
        stats = compute_stats(day_results)
        print(f"    {month_key} ({DST_TYPE.get(month_key, '?')}): "
              f"{stats['trades']:>4} trades  WR={stats['wr']:>5.1%}  "
              f"$/tr=${stats['per_trade']:>+7.2f}  "
              f"Net=${stats['net_pnl']:>+9,.2f}  "
              f"[{total_progress}/{len(all_dates)} days done]")

    # ── Per-month results table ──────────────────────────────────────
    print(f"\n{'=' * 90}")
    print("PHASE 4: PER-MONTH RESULTS")
    print(f"{'=' * 90}")

    print(f"\n  {'Month':>8}  {'DST':>4}  {'Days':>5}  {'Trades':>7}  "
          f"{'WR%':>6}  {'$/Trade':>9}  {'Net PnL':>11}  "
          f"{'Sharpe':>7}  {'MaxDD':>9}")
    print(f"  {'-'*8}  {'-'*4}  {'-'*5}  {'-'*7}  {'-'*6}  {'-'*9}  "
          f"{'-'*11}  {'-'*7}  {'-'*9}")

    month_stats: dict[str, dict] = {}
    for month_key in sorted(month_results.keys()):
        s = compute_stats(month_results[month_key])
        month_stats[month_key] = s
        dst = DST_TYPE.get(month_key, "?")
        print(f"  {month_key:>8}  {dst:>4}  {s['days']:>5}  {s['trades']:>7}  "
              f"{s['wr']:>5.1%}  ${s['per_trade']:>+8.2f}  "
              f"${s['net_pnl']:>+10,.2f}  {s['sharpe']:>7.2f}  "
              f"${s['max_dd']:>8,.2f}")

    # ── Combined totals ──────────────────────────────────────────────
    print(f"\n{'=' * 90}")
    print("PHASE 5: COMBINED 13-MONTH TOTALS")
    print(f"{'=' * 90}")

    all_day_results = [r for results in month_results.values()
                       for r in results]
    combined = compute_stats(all_day_results)

    print(f"\n  Trading days:  {combined['days']}")
    print(f"  Total trades:  {combined['trades']}")
    print(f"  Win rate:      {combined['wr']:.1%}")
    print(f"  $/trade:       ${combined['per_trade']:+.2f}")
    print(f"  Net PnL:       ${combined['net_pnl']:+,.2f}")
    print(f"  Sharpe:        {combined['sharpe']:.2f}")
    print(f"  Max DD:        ${combined['max_dd']:,.2f}")

    # ── EDT vs EST breakdown ─────────────────────────────────────────
    print(f"\n  EDT months (Mar-Oct):")
    edt_results = [r for mk, results in month_results.items()
                   for r in results if DST_TYPE.get(mk) == "EDT"]
    edt = compute_stats(edt_results)
    print(f"    Days={edt['days']}  Trades={edt['trades']}  "
          f"WR={edt['wr']:.1%}  $/trade=${edt['per_trade']:+.2f}  "
          f"Net=${edt['net_pnl']:+,.2f}")

    print(f"\n  EST months (Nov-Feb+Jan'26):")
    est_results = [r for mk, results in month_results.items()
                   for r in results if DST_TYPE.get(mk) == "EST"]
    est = compute_stats(est_results)
    print(f"    Days={est['days']}  Trades={est['trades']}  "
          f"WR={est['wr']:.1%}  $/trade=${est['per_trade']:+.2f}  "
          f"Net=${est['net_pnl']:+,.2f}")

    # ── Old vs New comparison ────────────────────────────────────────
    print(f"\n{'=' * 90}")
    print("PHASE 6: OLD vs NEW COMPARISON")
    print(f"{'=' * 90}")

    print(f"\n  {'Metric':<20} {'OPTIMISTIC':>14} {'CONSERVATIVE':>16} "
          f"{'Delta':>12} {'Change%':>9}")
    print(f"  {'-'*20} {'-'*14} {'-'*16} {'-'*12} {'-'*9}")

    comparisons = [
        ("Trades", "trades", "d"),
        ("Win Rate", "wr", "%"),
        ("$/Trade", "per_trade", "$"),
        ("Net PnL", "net_pnl", "$"),
    ]

    for label, key, fmt in comparisons:
        old_val = OLD_RESULTS[key]
        new_val = combined[key]

        if fmt == "d":
            delta = new_val - old_val
            pct = delta / old_val * 100 if old_val != 0 else 0
            print(f"  {label:<20} {old_val:>14,.0f} {new_val:>16,.0f} "
                  f"{delta:>+12,.0f} {pct:>+8.1f}%")
        elif fmt == "%":
            delta_pp = (new_val - old_val) * 100
            print(f"  {label:<20} {old_val:>13.1%} {new_val:>15.1%} "
                  f"{delta_pp:>+11.1f}pp {'':>9}")
        elif fmt == "$":
            delta = new_val - old_val
            pct = delta / abs(old_val) * 100 if old_val != 0 else 0
            print(f"  {label:<20} ${old_val:>+13,.2f} ${new_val:>+15,.2f} "
                  f"${delta:>+11,.2f} {pct:>+8.1f}%")

    # ── Monthly profitability ────────────────────────────────────────
    print(f"\n{'=' * 90}")
    print("PHASE 7: MONTHLY PROFITABILITY CHECK")
    print(f"{'=' * 90}")

    n_profitable = sum(1 for s in month_stats.values() if s["net_pnl"] > 0)
    print(f"\n  Profitable months: {n_profitable}/{len(month_stats)}")
    for mk in sorted(month_stats.keys()):
        s = month_stats[mk]
        status = "PROFIT" if s["net_pnl"] > 0 else "LOSS"
        marker = "" if s["net_pnl"] > 0 else " <-- NEGATIVE"
        print(f"    {mk} ({DST_TYPE.get(mk, '?')}): ${s['net_pnl']:>+10,.2f}  "
              f"{status}{marker}")

    # ── Verdict ──────────────────────────────────────────────────────
    print(f"\n{'=' * 90}")
    print("VERDICT")
    print(f"{'=' * 90}")

    trade_change_pct = (combined["trades"] - OLD_RESULTS["trades"]) / OLD_RESULTS["trades"] * 100
    per_trade_change_pct = (combined["per_trade"] - OLD_RESULTS["per_trade"]) / OLD_RESULTS["per_trade"] * 100
    wr_change_pp = (combined["wr"] - OLD_RESULTS["wr"]) * 100

    needs_reopt = (abs(per_trade_change_pct) > 10 or abs(wr_change_pp) > 5)

    print(f"\n  Trade count change:  {trade_change_pct:+.1f}%")
    print(f"  $/trade change:      {per_trade_change_pct:+.1f}%")
    print(f"  WR change:           {wr_change_pp:+.1f}pp")

    if needs_reopt:
        print(f"\n  SIGNIFICANT CHANGE DETECTED (>10% $/trade or >5pp WR)")
        print(f"  RECOMMENDATION: Re-run full parameter optimization")
        print(f"    - Re-run train/test parameter sweep")
        print(f"    - Re-validate on test set")
        print(f"    - Re-run 4-month OOS")
    else:
        print(f"\n  Changes within tolerance (<10% $/trade and <5pp WR)")
        print(f"  Current parameters remain valid")

    elapsed = time.perf_counter() - t_grand
    print(f"\n  Total elapsed: {elapsed:.1f}s ({elapsed / 60:.1f} min)")
    print(f"{'=' * 90}")
