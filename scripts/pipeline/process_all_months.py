#!/usr/bin/env python3
"""
Process ES MBO morning-chunk months (A2.3) through the full pipeline.

Per Deviation Entry 4 (MASTER_FINDINGS/v4/deviations_log.txt), the
canonical ES source is morning-chunk Databento delivery
(09:30-11:30 NY) at raw_data/es/morning_0930_1130_NY_15min/.
A2.3 reprocesses all 12 ES 2025 months from this source into a
NEW output directory (processed/es/v4_morning_chunk/) without
disturbing the v3-LOCKED full-session parquets in processed/es/.

For each month:
  1. Inventory .dbn files
  2. Load & validate (row count, date range, action mix, ticks, nulls, etc.)
  3. Save master parquet
  4. Tag aggressors (side-based: B -> BUY, A -> SELL)
  5. Reconstruct order books (1-sec snapshots, 5-level depth)
  6. Print cross-month summary table (including Jan 2026 reference)

Usage:
    # Process all 12 months (A2.3 full run, ~4-7 hours):
    python process_all_months.py

    # Process a subset:
    python process_all_months.py --months 2025-06
    python process_all_months.py --months 2025-01,2025-02,2025-03

    # Dry-run (print plan, do not process):
    python process_all_months.py --dry-run
    python process_all_months.py --months 2025-06,2025-01 --dry-run

    # Force reprocessing of months whose outputs already exist:
    python process_all_months.py --months 2025-06 --force
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
import traceback
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")

# ── Project root ─────────────────────────────────────────────────────────
# A2.3: morning-chunk source per Deviation Entry 4.
BASE = Path(
    r"C:\Users\ttbea\OneDrive\Desktop\MBO_2025\raw_data\es"
    r"\morning_0930_1130_NY_15min"
)
# v3-LOCKED parquets live here; A2.3 must NOT clobber them.
V3_LOCKED_OUT = Path(r"C:\Users\ttbea\OneDrive\Desktop\MBO_2025\processed\es")
# A2.3 outputs go here. Directory is created on demand.
OUT = V3_LOCKED_OUT / "v4_morning_chunk"

from mbo_loader import load_dbn_files
from flow_tagger import tag_aggressor
from book_engine import reconstruct_day

# ── Month configurations ────────────────────────────────────────────────
# All 12 ES 2025 months from morning-chunk delivery. Verified pre-flight
# (this session): each Unzipped/ subdir exists with 479-551 .dbn files.
def _make_month_cfg(yyyy_mm: str) -> dict:
    return {
        "label": yyyy_mm,
        "dbn_dir": BASE / f"es_{yyyy_mm}_mbo_15m" / "Unzipped",
        "parquet_out": OUT / f"es_mbo_{yyyy_mm}.parquet",
        "trades_out": OUT / f"es_trades_tagged_{yyyy_mm}.parquet",
        "snap_dir": OUT / f"book_snapshots_{yyyy_mm}",
    }


MONTHS = [_make_month_cfg(f"2025-{mm:02d}") for mm in range(1, 13)]


def month_outputs_exist(cfg: dict) -> bool:
    """True iff all three primary outputs for this month already exist.

    Used by the skip-if-exists guard. The three outputs together signify
    a complete month: master parquet (phase 3), trades parquet (phase 4),
    and the all_snapshots aggregate (phase 5 final write).
    """
    label = cfg["label"]
    master_ok = cfg["parquet_out"].exists()
    trades_ok = cfg["trades_out"].exists()
    all_snaps = cfg["snap_dir"] / f"all_snapshots_{label}.parquet"
    snaps_ok = all_snaps.exists()
    return master_ok and trades_ok and snaps_ok

SNAPSHOT_INTERVAL = 1.0  # seconds
LEVELS = 5


# ═══════════════════════════════════════════════════════════════════════
#  Helpers
# ═══════════════════════════════════════════════════════════════════════

def filter_date_fast(df: pd.DataFrame, date_str: str) -> pd.DataFrame:
    """Filter to a single UTC date without print output."""
    target = pd.Timestamp(date_str, tz="UTC")
    day_start = target.normalize()
    day_end = day_start + pd.Timedelta(days=1)
    return df.loc[(df["ts_event"] >= day_start) & (df["ts_event"] < day_end)]


def fmt_size(nbytes: int) -> str:
    """Human-readable file size."""
    if nbytes >= 1e9:
        return f"{nbytes / 1e9:.2f} GB"
    elif nbytes >= 1e6:
        return f"{nbytes / 1e6:.1f} MB"
    elif nbytes >= 1e3:
        return f"{nbytes / 1e3:.1f} KB"
    return f"{nbytes} B"


# ═══════════════════════════════════════════════════════════════════════
#  Phase 1: Inventory
# ═══════════════════════════════════════════════════════════════════════

def phase_inventory(cfg: dict) -> list[Path]:
    """List .dbn files, print count and total size."""
    dbn_dir = cfg["dbn_dir"]
    files = sorted([f for f in dbn_dir.rglob("*.dbn") if f.is_file()])
    total_bytes = sum(f.stat().st_size for f in files)

    print(f"\n  Inventory: {len(files)} .dbn files, {fmt_size(total_bytes)}")
    if files:
        print(f"    First: {files[0].name}")
        print(f"    Last:  {files[-1].name}")
    return files


# ═══════════════════════════════════════════════════════════════════════
#  Phase 2: Load & Validate
# ═══════════════════════════════════════════════════════════════════════

def phase_load_validate(cfg: dict) -> pd.DataFrame:
    """Load all .dbn files, concatenate, validate."""
    label = cfg["label"]
    dbn_dir = cfg["dbn_dir"]

    print(f"\n  Loading .dbn files from {dbn_dir.name}/...")
    t0 = time.time()
    master = load_dbn_files(str(dbn_dir))
    load_time = time.time() - t0
    print(f"    Loaded {len(master):,} rows in {load_time:.1f}s "
          f"({len(master) / 1e6:.1f}M rows)")

    # ── Validation checks ──────────────────────────────────────────────
    print(f"\n  Validating {label}...")
    issues: list[str] = []

    # a) Total row count
    n_rows = len(master)
    print(f"    Total rows:      {n_rows:,}")

    # b) Date range
    ts_min = master["ts_event"].min()
    ts_max = master["ts_event"].max()
    print(f"    ts_event range:  {ts_min} to {ts_max}")

    master["_date"] = master["ts_event"].dt.date
    trading_dates = sorted(master["_date"].unique())
    n_days = len(trading_dates)
    print(f"    Trading days:    {n_days}  ({trading_dates[0]} to {trading_dates[-1]})")

    # c) Action mix
    print(f"    Action mix:")
    action_counts = master["action"].value_counts()
    action_labels = {"A": "Add", "C": "Cancel", "M": "Modify",
                     "T": "Trade", "F": "Fill"}
    for act in ["A", "C", "M", "T", "F"]:
        cnt = action_counts.get(act, 0)
        pct = cnt / n_rows * 100 if n_rows > 0 else 0
        print(f"      {act} ({action_labels.get(act, act):>6}): "
              f"{cnt:>12,}  ({pct:>5.1f}%)")

    # d) Price range + tick validation
    prices = master["price"].dropna()
    p_min, p_max = prices.min(), prices.max()
    print(f"    Price range:     {p_min:.2f} to {p_max:.2f}")

    remainders = np.unique(np.round(prices.unique() % 0.25, 6))
    tick_ok = len(remainders) == 1 and remainders[0] == 0.0
    print(f"    Tick check:      {'PASS' if tick_ok else 'FAIL'}")
    if not tick_ok:
        issues.append(f"Tick validation failed: remainders={remainders[:10]}")

    # e) Null check
    null_cols = []
    for col in master.columns:
        if col == "_date":
            continue
        nc = master[col].isna().sum()
        if nc > 0:
            null_cols.append((col, nc))
    if null_cols:
        print(f"    Nulls:")
        for col, nc in null_cols:
            print(f"      {col}: {nc:,}")
    else:
        print(f"    Nulls:           none")

    # f) Duplicate check
    n_dups = master.duplicated(subset=["ts_event", "order_id", "action"]).sum()
    print(f"    Duplicates:      {n_dups:,}")
    if n_dups > n_rows * 0.01:  # >1% is suspicious
        issues.append(f"High duplicate rate: {n_dups:,}")

    # g) Timestamp ordering
    ts_diff = master["ts_event"].diff()
    n_backwards = (ts_diff < pd.Timedelta(0)).sum()
    print(f"    Backwards ts:    {n_backwards:,}")

    # h) Zero/negative size
    n_zero_size = (master["size"] == 0).sum()
    n_neg_size = (master["size"] < 0).sum()
    print(f"    Size==0:         {n_zero_size:,}")
    print(f"    Size<0:          {n_neg_size:,}")
    if n_neg_size > 0:
        issues.append(f"Negative sizes found: {n_neg_size:,}")

    # i) Missing weekdays (holidays)
    if len(trading_dates) >= 2:
        expected = set()
        d = trading_dates[0]
        while d <= trading_dates[-1]:
            if d.weekday() < 5:
                expected.add(d)
            d += timedelta(days=1)
        missing = sorted(expected - set(trading_dates))
        if missing:
            print(f"    Missing weekdays ({len(missing)}):")
            for d in missing:
                print(f"      {d} ({d.strftime('%A')}) -- likely holiday")
        else:
            print(f"    Missing weekdays: none")

    # Rows per day (summary)
    daily_counts = master.groupby("_date").size()
    print(f"    Rows/day:        min={daily_counts.min():,}, "
          f"max={daily_counts.max():,}, avg={daily_counts.mean():,.0f}")

    # Drop temp column
    master.drop(columns=["_date"], inplace=True)

    if issues:
        print(f"\n    VALIDATION ISSUES ({len(issues)}):")
        for iss in issues:
            print(f"      WARNING: {iss}")
    else:
        print(f"    Validation:      ALL CHECKS PASSED")

    return master


# ═══════════════════════════════════════════════════════════════════════
#  Phase 3: Save Master Parquet
# ═══════════════════════════════════════════════════════════════════════

def phase_save_parquet(master: pd.DataFrame, cfg: dict) -> int:
    """Save master DataFrame to parquet. Returns file size in bytes."""
    out_path = cfg["parquet_out"]
    print(f"\n  Saving parquet: {out_path.name}")
    t0 = time.time()
    master.to_parquet(out_path, index=False, engine="pyarrow")
    elapsed = time.time() - t0
    fsize = out_path.stat().st_size
    print(f"    {fmt_size(fsize)} in {elapsed:.1f}s")
    return fsize


# ═══════════════════════════════════════════════════════════════════════
#  Phase 4: Tag Aggressors
# ═══════════════════════════════════════════════════════════════════════

def phase_tag_aggressors(master: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Tag trade aggressors and save."""
    print(f"\n  Tagging aggressors...")
    t0 = time.time()

    # tag_aggressor expects full df, filters to action=T internally
    trades = tag_aggressor(master, snapshots=None)
    elapsed = time.time() - t0

    n_trades = len(trades)
    n_buy = trades["is_buy_aggressor"].sum()
    n_sell = n_trades - n_buy
    buy_pct = n_buy / n_trades * 100 if n_trades > 0 else 0
    sell_pct = n_sell / n_trades * 100 if n_trades > 0 else 0
    total_vol = trades["size"].sum()

    print(f"    {n_trades:,} trades tagged in {elapsed:.1f}s")
    print(f"    BUY:  {n_buy:>10,} ({buy_pct:.1f}%)")
    print(f"    SELL: {n_sell:>10,} ({sell_pct:.1f}%)")
    print(f"    Total volume: {total_vol:,} contracts")

    # Balance check
    if abs(buy_pct - 50) > 5:
        print(f"    WARNING: Buy/sell imbalance > 5% ({buy_pct:.1f}% buy)")

    # Save
    out_path = cfg["trades_out"]
    trades.to_parquet(out_path, index=False, engine="pyarrow")
    fsize = out_path.stat().st_size
    print(f"    Saved: {out_path.name} ({fmt_size(fsize)})")

    return trades


# ═══════════════════════════════════════════════════════════════════════
#  Phase 5: Reconstruct Order Books
# ═══════════════════════════════════════════════════════════════════════

def phase_reconstruct(master: pd.DataFrame, cfg: dict) -> dict:
    """Reconstruct order books for all trading days."""
    label = cfg["label"]
    snap_dir = cfg["snap_dir"]
    snap_dir.mkdir(parents=True, exist_ok=True)

    # Get trading dates
    dates = sorted(master["ts_event"].dt.date.unique())
    n_days = len(dates)
    print(f"\n  Reconstructing order books: {n_days} days")

    print(f"    {'Day':>4}  {'Date':>12}  {'Events':>12}  {'Snaps':>8}  "
          f"{'Time':>7}  {'Rate':>10}  {'AvgSprd':>8}  {'MidRange':>22}")
    print(f"    {'-'*4}  {'-'*12}  {'-'*12}  {'-'*8}  "
          f"{'-'*7}  {'-'*10}  {'-'*8}  {'-'*22}")

    daily_dfs: list[pd.DataFrame] = []
    total_events = 0
    total_snaps = 0
    t_total = time.time()

    for i, date in enumerate(dates):
        date_str = str(date)
        tag = date_str.replace("-", "")

        day_df = filter_date_fast(master, date_str)
        n_events = len(day_df)

        if n_events == 0:
            print(f"    {i+1:>3}/{n_days}  {date_str}  -- NO DATA")
            continue

        t0 = time.time()
        try:
            snaps = reconstruct_day(
                day_df, date_str,
                snapshot_interval_seconds=SNAPSHOT_INTERVAL,
                levels=LEVELS,
            )
        except Exception as e:
            print(f"    {i+1:>3}/{n_days}  {date_str}  -- ERROR: {e}")
            continue

        elapsed = time.time() - t0
        rate = n_events / elapsed if elapsed > 0 else 0

        avg_spread = snaps["spread"].mean() if len(snaps) > 0 else 0
        mid_lo = snaps["mid_price"].min() if len(snaps) > 0 else 0
        mid_hi = snaps["mid_price"].max() if len(snaps) > 0 else 0

        # Save per-day file
        out_path = snap_dir / f"snapshots_{tag}.parquet"
        snaps.to_parquet(out_path, index=False, engine="pyarrow")
        daily_dfs.append(snaps)

        total_events += n_events
        total_snaps += len(snaps)

        print(f"    {i+1:>3}/{n_days}  {date_str}  {n_events:>12,}  "
              f"{len(snaps):>8,}  {elapsed:>6.1f}s  {rate:>9,.0f}/s  "
              f"{avg_spread:>8.4f}  {mid_lo:.2f}-{mid_hi:.2f}")

    total_elapsed = time.time() - t_total

    # Concatenate into master
    if daily_dfs:
        master_snaps = pd.concat(daily_dfs, ignore_index=True)
        master_snap_path = snap_dir / f"all_snapshots_{label}.parquet"
        master_snaps.to_parquet(master_snap_path, index=False, engine="pyarrow")
        ms_size = master_snap_path.stat().st_size
        print(f"\n    Master snapshots: {master_snap_path.name} ({fmt_size(ms_size)})")
    else:
        total_snaps = 0

    print(f"    Total: {total_events:,} events, {total_snaps:,} snapshots, "
          f"{total_elapsed:.1f}s ({total_elapsed / 60:.1f} min)")

    return {
        "total_events": total_events,
        "total_snaps": total_snaps,
        "elapsed_s": total_elapsed,
    }


# ═══════════════════════════════════════════════════════════════════════
#  Main
# ═══════════════════════════════════════════════════════════════════════

def process_month(cfg: dict, force: bool = False) -> dict:
    """Process one month through the full pipeline.

    Returns a summary dict for the cross-month table.

    If force=False (default) and all three primary outputs already
    exist on disk (master parquet, trades parquet,
    all_snapshots_LABEL.parquet), the month is skipped and a
    minimal summary with status='SKIPPED' is returned. Pass
    force=True to reprocess.
    """
    label = cfg["label"]
    summary: dict = {"label": label, "status": "FAILED"}

    # Skip-if-exists guard.
    if not force and month_outputs_exist(cfg):
        print(f"\n  SKIP: {label} -- all three outputs already exist:")
        print(f"    {cfg['parquet_out'].name}")
        print(f"    {cfg['trades_out'].name}")
        print(f"    {cfg['snap_dir'].name}/all_snapshots_{label}.parquet")
        print(f"  (use --force to reprocess)")
        summary.update({
            "status": "SKIPPED",
            "n_rows": None,
            "n_days": None,
        })
        return summary

    # Phase 1: Inventory
    files = phase_inventory(cfg)
    if not files:
        print(f"  ERROR: No .dbn files found!")
        return summary

    # Phase 2: Load & Validate
    master = phase_load_validate(cfg)

    # Collect stats before phases that might modify the df
    n_rows = len(master)
    trade_mask = master["action"].isin(["T", "F"])
    n_trade_msgs = int(trade_mask.sum())
    trade_volume = int(master.loc[trade_mask, "size"].sum())
    prices = master["price"].dropna()
    p_min, p_max = float(prices.min()), float(prices.max())
    n_days = len(master["ts_event"].dt.date.unique())

    # Phase 3: Save master parquet
    file_size = phase_save_parquet(master, cfg)

    # Phase 4: Tag aggressors
    trades = phase_tag_aggressors(master, cfg)
    del trades  # free trade copy

    # Phase 5: Reconstruct order books
    recon = phase_reconstruct(master, cfg)

    # Phase 6: Cleanup
    del master
    gc.collect()
    print(f"\n  Memory freed (gc.collect)")

    summary.update({
        "status": "OK",
        "n_rows": n_rows,
        "n_days": n_days,
        "n_trade_msgs": n_trade_msgs,
        "trade_volume": trade_volume,
        "price_min": p_min,
        "price_max": p_max,
        "file_size": file_size,
        "avg_spread": 0.0,  # will fill from snapshots if needed
        "recon_events": recon["total_events"],
        "recon_snaps": recon["total_snaps"],
    })

    return summary


def load_jan2026_summary() -> dict:
    """Load Jan 2026 stats from existing files for comparison table."""
    summary = {
        "label": "2026-01",
        "status": "EXISTING",
    }

    # Master parquet (Jan 2026 reference lives in the v3-LOCKED tree,
    # not the v4_morning_chunk A2.3 tree).
    jan_path = V3_LOCKED_OUT / "es_mbo_master.parquet"
    if jan_path.exists():
        fsize = jan_path.stat().st_size
        df = pd.read_parquet(jan_path, columns=["ts_event", "action", "price", "size"])
        n_rows = len(df)
        n_days = len(df["ts_event"].dt.date.unique())
        trade_mask = df["action"].isin(["T", "F"])
        n_trade_msgs = int(trade_mask.sum())
        trade_volume = int(df.loc[trade_mask, "size"].sum())
        prices = df["price"].dropna()
        p_min, p_max = float(prices.min()), float(prices.max())
        del df
        gc.collect()

        summary.update({
            "n_rows": n_rows,
            "n_days": n_days,
            "n_trade_msgs": n_trade_msgs,
            "trade_volume": trade_volume,
            "price_min": p_min,
            "price_max": p_max,
            "file_size": fsize,
        })

    # Snapshots (Jan 2026 reference lives in v3-LOCKED tree).
    snap_path = (V3_LOCKED_OUT / "book_snapshots_2026-01"
                 / "all_snapshots_202601.parquet")
    if snap_path.exists():
        snaps = pd.read_parquet(snap_path, columns=["spread"])
        summary["avg_spread"] = float(snaps["spread"].mean())
        summary["recon_snaps"] = len(snaps)
        del snaps

    return summary


PROGRESS_PATH = Path(
    r"C:\Users\ttbea\OneDrive\Desktop\MBO_2025\MASTER_FINDINGS\v4"
    r"\A2.3_progress.json"
)


def _write_progress(summaries: list[dict], selected_labels: list[str]) -> None:
    """Write incremental progress after each month completes."""
    n_ok = sum(1 for s in summaries if s.get("status") == "OK")
    n_skip = sum(1 for s in summaries if s.get("status") == "SKIPPED")
    n_fail = sum(1 for s in summaries
                 if s.get("status", "").startswith("FAILED"))
    progress = {
        "updated": datetime.now().isoformat(timespec="seconds"),
        "months_requested": selected_labels,
        "months_completed": n_ok,
        "months_skipped": n_skip,
        "months_failed": n_fail,
        "months_remaining": len(selected_labels) - len(summaries),
        "per_month": [],
    }
    for s in summaries:
        entry = {
            "label": s["label"],
            "status": s.get("status", "UNKNOWN"),
            "elapsed_min": s.get("elapsed_min", 0),
        }
        if s.get("status") == "OK":
            entry.update({
                "rows": s.get("n_rows"),
                "trading_days": s.get("n_days"),
                "trade_messages": s.get("n_trade_msgs"),
                "trade_volume": s.get("trade_volume"),
                "price_min": s.get("price_min"),
                "price_max": s.get("price_max"),
                "recon_snapshots": s.get("recon_snaps"),
            })
        progress["per_month"].append(entry)
    PROGRESS_PATH.parent.mkdir(parents=True, exist_ok=True)
    PROGRESS_PATH.write_text(json.dumps(progress, indent=2), encoding="utf-8")


def _parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=("A2.3 driver: process ES morning-chunk months through "
                     "the full pipeline (.dbn -> parquet -> tag -> "
                     "reconstruct)."),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  python process_all_months.py\n"
            "  python process_all_months.py --months 2025-06\n"
            "  python process_all_months.py --months 2025-01,2025-02 --dry-run\n"
            "  python process_all_months.py --months 2025-06 --force\n"
        ),
    )
    p.add_argument(
        "--months",
        type=str,
        default=None,
        help=("Comma-separated month labels to process (e.g. "
              "'2025-06' or '2025-01,2025-02,2025-03'). Each token is "
              "matched against the 'label' field of MONTHS. "
              "Default: all 12 months."),
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help=("Print the processing plan (months, paths, skip status) "
              "and exit without doing any work."),
    )
    p.add_argument(
        "--force",
        action="store_true",
        help=("Reprocess months even if all three primary outputs "
              "already exist on disk. Without --force, complete months "
              "are skipped (use this for clean resumption)."),
    )
    return p.parse_args(argv)


def _filter_months(months_arg: Optional[str]) -> list[dict]:
    """Filter MONTHS by --months CLI argument; return list in MONTHS order."""
    if not months_arg:
        return list(MONTHS)
    requested = [tok.strip() for tok in months_arg.split(",") if tok.strip()]
    if not requested:
        return list(MONTHS)
    by_label = {m["label"]: m for m in MONTHS}
    unknown = [tok for tok in requested if tok not in by_label]
    if unknown:
        raise SystemExit(
            f"ERROR: --months contains unknown labels: {unknown}\n"
            f"  Valid labels: {sorted(by_label.keys())}"
        )
    # Preserve user-supplied order so processing order is explicit.
    return [by_label[tok] for tok in requested]


def _print_dry_run(selected: list[dict], force: bool) -> None:
    print("=" * 78)
    print("DRY-RUN -- A2.3 driver plan")
    print("=" * 78)
    print(f"  source base:        {BASE}")
    print(f"  v3-LOCKED out dir:  {V3_LOCKED_OUT}  (will NOT be touched)")
    print(f"  A2.3 out dir:       {OUT}  (will be created if missing)")
    print(f"  --force:            {force}")
    print(f"  months selected:    {len(selected)} of {len(MONTHS)} known")
    print()

    if not OUT.exists():
        print(f"  NOTE: output dir does not yet exist; will be created on "
              f"first real (non-dry-run) invocation.")

    print(f"  {'Month':>8}  {'.dbn':>5}  {'.dbn.zst':>9}  "
          f"{'master':>7}  {'trades':>7}  {'snaps':>7}  {'action':>10}")
    print(f"  {'-'*8}  {'-'*5}  {'-'*9}  {'-'*7}  {'-'*7}  {'-'*7}  {'-'*10}")
    n_to_process = 0
    n_to_skip = 0
    for cfg in selected:
        label = cfg["label"]
        d = cfg["dbn_dir"]
        if d.exists():
            # Mirror mbo_loader.load_dbn_files exactly: rglob both
            # patterns, dedup directories (Unzipped/ contains
            # directories named '*.dbn/' that rglob would otherwise
            # count), then dedup by stem so a slice present in both
            # .dbn and .dbn.zst form is counted once.
            dbn_set = set(d.rglob("*.dbn"))
            zst_set = set(d.rglob("*.dbn.zst"))
            raw = [f for f in (dbn_set | zst_set) if f.is_file()]
            by_stem: dict[str, Path] = {}
            for f in raw:
                if f.name.endswith(".dbn.zst"):
                    stem = f.name[:-8]
                else:
                    stem = f.name[:-4]
                ex = by_stem.get(stem)
                if ex is None or (ex.name.endswith(".dbn.zst")
                                  and not f.name.endswith(".dbn.zst")):
                    by_stem[stem] = f
            unique = list(by_stem.values())
            n_dbn = sum(1 for f in unique if f.name.endswith(".dbn"))
            n_zst = sum(1 for f in unique if f.name.endswith(".dbn.zst"))
        else:
            n_dbn = -1
            n_zst = -1
        m_ok = "YES" if cfg["parquet_out"].exists() else "no"
        t_ok = "YES" if cfg["trades_out"].exists() else "no"
        all_snaps = cfg["snap_dir"] / f"all_snapshots_{label}.parquet"
        s_ok = "YES" if all_snaps.exists() else "no"
        if not force and month_outputs_exist(cfg):
            action = "SKIP"
            n_to_skip += 1
        elif d.exists() and (n_dbn > 0 or n_zst > 0):
            action = "PROCESS"
            n_to_process += 1
        else:
            action = "MISSING_SRC"
        n_dbn_s = "MISSING" if n_dbn < 0 else f"{n_dbn}"
        n_zst_s = "MISSING" if n_zst < 0 else f"{n_zst}"
        print(f"  {label:>8}  {n_dbn_s:>5}  {n_zst_s:>9}  "
              f"{m_ok:>7}  {t_ok:>7}  {s_ok:>7}  {action:>10}")
    print()
    print(f"  TOTAL would process: {n_to_process}")
    print(f"  TOTAL would skip:    {n_to_skip}")
    print(f"  TOTAL missing src:   "
          f"{len(selected) - n_to_process - n_to_skip}")
    print()
    print("  Dry-run complete. No work performed. No files created.")


if __name__ == "__main__":
    args = _parse_args()
    selected_months = _filter_months(args.months)

    if args.dry_run:
        _print_dry_run(selected_months, args.force)
        sys.exit(0)

    # Real run: ensure the output directory exists.
    OUT.mkdir(parents=True, exist_ok=True)

    t_grand_start = time.perf_counter()

    print("=" * 78)
    print("PROCESS MONTHS -- A2.3 ES Morning-Chunk Pipeline")
    print("=" * 78)
    print(f"  Source:  {BASE}")
    print(f"  Output:  {OUT}")
    print(f"  Months:  {', '.join(m['label'] for m in selected_months)}")
    print(f"  Force:   {args.force}")
    print(f"  Pipeline: .dbn -> validate -> parquet -> tag -> reconstruct")

    # Process each month sequentially
    summaries: list[dict] = []
    errors: list[str] = []

    for mi, cfg in enumerate(selected_months):
        label = cfg["label"]
        print(f"\n{'=' * 78}")
        print(f"MONTH {mi + 1}/{len(selected_months)}: {label}")
        print(f"{'=' * 78}")

        t_month = time.perf_counter()
        try:
            summary = process_month(cfg, force=args.force)
        except Exception as e:
            print(f"\n  FATAL ERROR processing {label}: {e}")
            traceback.print_exc()
            summary = {"label": label, "status": f"FAILED: {e}"}
            errors.append(f"{label}: {e}")

        month_elapsed = time.perf_counter() - t_month
        summary["elapsed_min"] = round(month_elapsed / 60, 1)
        summaries.append(summary)

        print(f"\n  Month {label} completed in {month_elapsed:.1f}s "
              f"({month_elapsed / 60:.1f} min)")

        # Write incremental progress after each month
        _write_progress(
            summaries,
            [m["label"] for m in selected_months],
        )

    # Load Jan 2026 summary for comparison
    print(f"\n{'=' * 78}")
    print("Loading January 2026 stats for comparison...")
    jan_summary = load_jan2026_summary()
    jan_summary["elapsed_min"] = 0.0

    # ── Cross-Month Summary Table ──────────────────────────────────────
    all_summaries = summaries + [jan_summary]

    grand_elapsed = time.perf_counter() - t_grand_start

    print(f"\n{'=' * 78}")
    print("CROSS-MONTH SUMMARY TABLE")
    print(f"{'=' * 78}\n")

    header = (f"  {'Month':>8}  {'MBO Rows':>14}  {'Days':>5}  "
              f"{'Trade Msgs':>12}  {'Contracts':>12}  "
              f"{'Price Range':>18}  {'Parquet':>10}  {'Time':>6}")
    print(header)
    print(f"  {'-'*8}  {'-'*14}  {'-'*5}  {'-'*12}  {'-'*12}  "
          f"{'-'*18}  {'-'*10}  {'-'*6}")

    total_rows = 0
    total_days = 0
    total_trades = 0
    total_vol = 0

    for s in all_summaries:
        if s.get("n_rows") is None:
            print(f"  {s['label']:>8}  {'FAILED':>14}")
            continue

        n = s["n_rows"]
        d = s["n_days"]
        tm = s.get("n_trade_msgs", 0)
        vol = s.get("trade_volume", 0)
        plo = s.get("price_min", 0)
        phi = s.get("price_max", 0)
        fs = s.get("file_size", 0)
        el = s.get("elapsed_min", 0)

        total_rows += n
        total_days += d
        total_trades += tm
        total_vol += vol

        print(f"  {s['label']:>8}  {n:>14,}  {d:>5}  "
              f"{tm:>12,}  {vol:>12,}  "
              f"{plo:>8.2f}-{phi:<8.2f}  {fmt_size(fs):>10}  "
              f"{el:>5.1f}m")

    print(f"  {'TOTAL':>8}  {total_rows:>14,}  {total_days:>5}  "
          f"{total_trades:>12,}  {total_vol:>12,}  "
          f"{'':>18}  {'':>10}  {'':>6}")

    # ── Final summary ──────────────────────────────────────────────────
    print(f"\n{'=' * 78}")
    print("FINAL SUMMARY")
    print(f"{'=' * 78}")
    print(f"  Total elapsed:     {grand_elapsed:.1f}s ({grand_elapsed / 60:.1f} min)")
    n_ok = len([s for s in summaries if s.get('status') == 'OK'])
    n_skip = len([s for s in summaries if s.get('status') == 'SKIPPED'])
    n_total = len(selected_months)
    print(f"  Months processed:  {n_ok}/{n_total} OK ({n_skip} skipped)")
    print(f"  Total MBO rows:    {total_rows:,}")
    print(f"  Total trading days:{total_days}")
    print(f"  Total trade msgs:  {total_trades:,}")
    print(f"  Total contracts:   {total_vol:,}")

    if errors:
        print(f"\n  ERRORS ({len(errors)}):")
        for e in errors:
            print(f"    {e}")

    print(f"\n  Output files (this run):")
    for cfg in selected_months:
        label = cfg["label"]
        pq = cfg["parquet_out"]
        tr = cfg["trades_out"]
        sd = cfg["snap_dir"]
        pq_ok = "OK" if pq.exists() else "MISSING"
        tr_ok = "OK" if tr.exists() else "MISSING"
        sd_ok = "OK" if sd.exists() else "MISSING"
        print(f"    {label}:  parquet={pq_ok}  trades={tr_ok}  snapshots={sd_ok}")

    print(f"\n{'=' * 78}")
