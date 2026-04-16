#!/usr/bin/env python3
"""
Resume pipeline: complete Aug 2025 reconstruction + full Oct 2025 + summary.

Previous run completed:
  - Feb 2025: DONE (parquet + trades + all 20 snapshots + merged)
  - Apr 2025: DONE (parquet + trades + all 21 snapshots + merged)
  - Aug 2025: PARTIAL (parquet + trades OK, reconstruction at day 5/21)
  - Oct 2025: NOT STARTED
"""
from __future__ import annotations

import gc
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")

BASE = Path(r"C:\Users\ttbea\OneDrive\Desktop\MBO_2025\raw_data_TO_MOVE")
OUT  = Path(r"C:\Users\ttbea\OneDrive\Desktop\MBO_2025\processed\es")

from mbo_loader import load_dbn_files
from flow_tagger import tag_aggressor
from book_engine import reconstruct_day

SNAPSHOT_INTERVAL = 1.0
LEVELS = 5


def filter_date_fast(df: pd.DataFrame, date_str: str) -> pd.DataFrame:
    target = pd.Timestamp(date_str, tz="UTC")
    day_start = target.normalize()
    day_end = day_start + pd.Timedelta(days=1)
    return df.loc[(df["ts_event"] >= day_start) & (df["ts_event"] < day_end)]


def fmt_size(nbytes: int) -> str:
    if nbytes >= 1e9:
        return f"{nbytes / 1e9:.2f} GB"
    elif nbytes >= 1e6:
        return f"{nbytes / 1e6:.1f} MB"
    return f"{nbytes:,} B"


def reconstruct_month(master: pd.DataFrame, label: str, snap_dir: Path,
                      skip_existing: bool = True) -> dict:
    """Reconstruct order books, optionally skipping days with existing files."""
    snap_dir.mkdir(parents=True, exist_ok=True)

    dates = sorted(master["ts_event"].dt.date.unique())
    n_days = len(dates)

    # Check which days already exist
    existing = set()
    if skip_existing:
        for f in snap_dir.glob("snapshots_*.parquet"):
            tag = f.stem.replace("snapshots_", "")
            existing.add(tag)

    remaining = [d for d in dates
                 if str(d).replace("-", "") not in existing]
    print(f"\n  Reconstructing {label}: {n_days} total days, "
          f"{len(existing)} already done, {len(remaining)} remaining")

    if not remaining:
        print("    All days already reconstructed!")
        # Still merge if needed
        merged_path = snap_dir / f"all_snapshots_{label}.parquet"
        if not merged_path.exists():
            daily_dfs = []
            for f in sorted(snap_dir.glob("snapshots_*.parquet")):
                daily_dfs.append(pd.read_parquet(f))
            if daily_dfs:
                merged = pd.concat(daily_dfs, ignore_index=True)
                merged.to_parquet(merged_path, index=False, engine="pyarrow")
                print(f"    Merged: {merged_path.name} ({fmt_size(merged_path.stat().st_size)})")
        return {"total_events": 0, "total_snaps": 0, "elapsed_s": 0}

    print(f"    {'Day':>4}  {'Date':>12}  {'Events':>12}  {'Snaps':>8}  "
          f"{'Time':>7}  {'Rate':>10}  {'AvgSprd':>8}  {'MidRange':>22}")
    print(f"    {'-'*4}  {'-'*12}  {'-'*12}  {'-'*8}  "
          f"{'-'*7}  {'-'*10}  {'-'*8}  {'-'*22}")

    total_events = 0
    total_snaps = 0
    t_total = time.time()

    for i, date in enumerate(remaining):
        date_str = str(date)
        tag = date_str.replace("-", "")

        day_df = filter_date_fast(master, date_str)
        n_events = len(day_df)

        if n_events == 0:
            print(f"    {i+1:>3}/{len(remaining)}  {date_str}  -- NO DATA")
            continue

        t0 = time.time()
        try:
            snaps = reconstruct_day(
                day_df, date_str,
                snapshot_interval_seconds=SNAPSHOT_INTERVAL,
                levels=LEVELS,
            )
        except Exception as e:
            print(f"    {i+1:>3}/{len(remaining)}  {date_str}  -- ERROR: {e}")
            continue

        elapsed = time.time() - t0
        rate = n_events / elapsed if elapsed > 0 else 0

        avg_spread = snaps["spread"].mean() if len(snaps) > 0 else 0
        mid_lo = snaps["mid_price"].min() if len(snaps) > 0 else 0
        mid_hi = snaps["mid_price"].max() if len(snaps) > 0 else 0

        out_path = snap_dir / f"snapshots_{tag}.parquet"
        snaps.to_parquet(out_path, index=False, engine="pyarrow")

        total_events += n_events
        total_snaps += len(snaps)

        print(f"    {i+1:>3}/{len(remaining)}  {date_str}  {n_events:>12,}  "
              f"{len(snaps):>8,}  {elapsed:>6.1f}s  {rate:>9,.0f}/s  "
              f"{avg_spread:>8.4f}  {mid_lo:.2f}-{mid_hi:.2f}")

        # Free day_df after each day
        del day_df, snaps
        gc.collect()

    total_elapsed = time.time() - t_total

    # Merge all daily snapshots (existing + new)
    daily_dfs = []
    for f in sorted(snap_dir.glob("snapshots_*.parquet")):
        daily_dfs.append(pd.read_parquet(f))

    if daily_dfs:
        merged = pd.concat(daily_dfs, ignore_index=True)
        merged_path = snap_dir / f"all_snapshots_{label}.parquet"
        merged.to_parquet(merged_path, index=False, engine="pyarrow")
        ms_size = merged_path.stat().st_size
        total_snaps = len(merged)
        print(f"\n    Master snapshots: {merged_path.name} ({fmt_size(ms_size)})")
        del merged, daily_dfs

    print(f"    Reconstruction: {total_events:,} events, {total_snaps:,} snapshots, "
          f"{total_elapsed:.1f}s ({total_elapsed / 60:.1f} min)")

    return {
        "total_events": total_events,
        "total_snaps": total_snaps,
        "elapsed_s": total_elapsed,
    }


def print_summary_table(summaries: list[dict]) -> None:
    """Print cross-month summary table."""
    print(f"\n{'=' * 78}")
    print("CROSS-MONTH SUMMARY TABLE")
    print(f"{'=' * 78}\n")

    header = (f"  {'Month':>8}  {'MBO Rows':>14}  {'Days':>5}  "
              f"{'Trade Msgs':>12}  {'Contracts':>12}  "
              f"{'Price Range':>18}  {'Parquet':>10}  {'Snaps':>8}")
    print(header)
    print(f"  {'-'*8}  {'-'*14}  {'-'*5}  {'-'*12}  {'-'*12}  "
          f"{'-'*18}  {'-'*10}  {'-'*8}")

    total_rows = 0
    total_days = 0
    total_trades = 0
    total_vol = 0
    total_snaps = 0

    for s in summaries:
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
        ns = s.get("n_snaps", 0)

        total_rows += n
        total_days += d
        total_trades += tm
        total_vol += vol
        total_snaps += ns

        print(f"  {s['label']:>8}  {n:>14,}  {d:>5}  "
              f"{tm:>12,}  {vol:>12,}  "
              f"{plo:>8.2f}-{phi:<8.2f}  {fmt_size(fs):>10}  {ns:>8,}")

    print(f"  {'TOTAL':>8}  {total_rows:>14,}  {total_days:>5}  "
          f"{total_trades:>12,}  {total_vol:>12,}  "
          f"{'':>18}  {'':>10}  {total_snaps:>8,}")


def get_parquet_stats(parquet_path: Path, trades_path: Path,
                      snap_dir: Path, label: str) -> dict:
    """Read stats from existing parquet files."""
    summary: dict = {"label": label}

    if not parquet_path.exists():
        summary["status"] = "MISSING"
        return summary

    df = pd.read_parquet(parquet_path,
                         columns=["ts_event", "action", "price", "size"])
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
        "status": "OK",
        "n_rows": n_rows,
        "n_days": n_days,
        "n_trade_msgs": n_trade_msgs,
        "trade_volume": trade_volume,
        "price_min": p_min,
        "price_max": p_max,
        "file_size": parquet_path.stat().st_size,
    })

    # Count snapshots
    merged_snap = snap_dir / f"all_snapshots_{label}.parquet"
    if merged_snap.exists():
        snap_df = pd.read_parquet(merged_snap, columns=["spread"])
        summary["n_snaps"] = len(snap_df)
        summary["avg_spread"] = float(snap_df["spread"].mean())
        del snap_df
    else:
        snap_count = sum(1 for _ in snap_dir.glob("snapshots_*.parquet")) \
            if snap_dir.exists() else 0
        summary["n_snaps"] = snap_count * 7200  # estimate

    return summary


# ═══════════════════════════════════════════════════════════════════════
#  Main
# ═══════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    t_start = time.perf_counter()

    print("=" * 78)
    print("RESUME PIPELINE -- Completing Aug 2025 + Oct 2025")
    print("=" * 78)

    # ── STEP 1: Complete Aug 2025 book reconstruction ──────────────────
    print(f"\n{'=' * 78}")
    print("AUG 2025 -- Resuming book reconstruction (parquet + trades exist)")
    print(f"{'=' * 78}")

    aug_parquet = OUT / "es_mbo_2025-08.parquet"
    aug_snap_dir = OUT / "book_snapshots_2025-08"

    print("  Loading Aug 2025 parquet...")
    t0 = time.time()
    aug_master = pd.read_parquet(aug_parquet)
    print(f"  Loaded {len(aug_master):,} rows in {time.time()-t0:.1f}s")

    aug_recon = reconstruct_month(
        aug_master, "2025-08", aug_snap_dir, skip_existing=True
    )
    del aug_master
    gc.collect()
    print("  Aug 2025 memory freed")

    # ── STEP 2: Full pipeline for Oct 2025 ─────────────────────────────
    print(f"\n{'=' * 78}")
    print("OCT 2025 -- Full pipeline")
    print(f"{'=' * 78}")

    oct_cfg = {
        "label": "2025-10",
        "dbn_dir": BASE / "es" / "es_2025-10_mbo_15m" / "Unzipped",
        "parquet_out": OUT / "es_mbo_2025-10.parquet",
        "trades_out": OUT / "es_trades_tagged_2025-10.parquet",
        "snap_dir": OUT / "book_snapshots_2025-10",
    }

    # Phase 1: Load .dbn files
    dbn_dir = oct_cfg["dbn_dir"]
    files = sorted([f for f in dbn_dir.rglob("*.dbn") if f.is_file()])
    total_bytes = sum(f.stat().st_size for f in files)
    print(f"\n  Inventory: {len(files)} .dbn files, {fmt_size(total_bytes)}")

    print(f"  Loading .dbn files...")
    t0 = time.time()
    oct_master = load_dbn_files(str(dbn_dir))
    print(f"  Loaded {len(oct_master):,} rows in {time.time()-t0:.1f}s")

    # Phase 2: Validate
    n_rows = len(oct_master)
    ts_min = oct_master["ts_event"].min()
    ts_max = oct_master["ts_event"].max()
    n_days = len(oct_master["ts_event"].dt.date.unique())
    action_counts = oct_master["action"].value_counts()
    prices = oct_master["price"].dropna()
    p_min, p_max = prices.min(), prices.max()

    print(f"  Rows: {n_rows:,}  Days: {n_days}  "
          f"Range: {ts_min} to {ts_max}")
    print(f"  Actions: "
          + ", ".join(f"{k}={v:,}" for k, v in action_counts.items()))
    print(f"  Price: {p_min:.2f} to {p_max:.2f}")

    remainders = np.unique(np.round(prices.unique() % 0.25, 6))
    tick_ok = len(remainders) == 1 and remainders[0] == 0.0
    print(f"  Tick check: {'PASS' if tick_ok else 'FAIL'}")

    # Phase 3: Save parquet
    print(f"\n  Saving parquet: {oct_cfg['parquet_out'].name}")
    t0 = time.time()
    oct_master.to_parquet(oct_cfg["parquet_out"], index=False, engine="pyarrow")
    fsize = oct_cfg["parquet_out"].stat().st_size
    print(f"  {fmt_size(fsize)} in {time.time()-t0:.1f}s")

    # Phase 4: Tag aggressors
    print(f"\n  Tagging aggressors...")
    t0 = time.time()
    oct_trades = tag_aggressor(oct_master, snapshots=None)
    n_trades = len(oct_trades)
    n_buy = oct_trades["is_buy_aggressor"].sum()
    buy_pct = n_buy / n_trades * 100 if n_trades > 0 else 0
    print(f"  {n_trades:,} trades in {time.time()-t0:.1f}s  "
          f"({buy_pct:.1f}% buy / {100-buy_pct:.1f}% sell)")

    oct_trades.to_parquet(oct_cfg["trades_out"], index=False, engine="pyarrow")
    print(f"  Saved: {oct_cfg['trades_out'].name} "
          f"({fmt_size(oct_cfg['trades_out'].stat().st_size)})")
    del oct_trades

    # Phase 5: Reconstruct books
    oct_recon = reconstruct_month(
        oct_master, "2025-10", oct_cfg["snap_dir"], skip_existing=False
    )
    del oct_master
    gc.collect()
    print("  Oct 2025 memory freed")

    # ── STEP 3: Cross-month summary ───────────────────────────────────
    print(f"\n{'=' * 78}")
    print("Collecting stats from all 5 months...")
    print(f"{'=' * 78}")

    month_configs = [
        ("2025-02", OUT / "es_mbo_2025-02.parquet",
         OUT / "es_trades_tagged_2025-02.parquet",
         OUT / "book_snapshots_2025-02"),
        ("2025-04", OUT / "es_mbo_2025-04.parquet",
         OUT / "es_trades_tagged_2025-04.parquet",
         OUT / "book_snapshots_2025-04"),
        ("2025-08", OUT / "es_mbo_2025-08.parquet",
         OUT / "es_trades_tagged_2025-08.parquet",
         OUT / "book_snapshots_2025-08"),
        ("2025-10", OUT / "es_mbo_2025-10.parquet",
         OUT / "es_trades_tagged_2025-10.parquet",
         OUT / "book_snapshots_2025-10"),
        ("2026-01", OUT / "es_mbo_master.parquet",
         OUT / "es_trades_tagged.parquet",
         OUT / "book_snapshots_2026-01"),
    ]

    summaries = []
    for label, pq, tr, sd in month_configs:
        snap_label = label if label != "2026-01" else "202601"
        print(f"  Reading {label}...")
        s = get_parquet_stats(pq, tr, sd, label)
        summaries.append(s)
        gc.collect()

    print_summary_table(summaries)

    total_elapsed = time.perf_counter() - t_start
    print(f"\n  Resume pipeline completed in {total_elapsed:.1f}s "
          f"({total_elapsed / 60:.1f} min)")

    # Output file verification
    print(f"\n  Output files:")
    for label, pq, tr, sd in month_configs[:4]:
        pq_ok = "OK" if pq.exists() else "MISSING"
        tr_ok = "OK" if tr.exists() else "MISSING"
        merged = list(sd.glob("all_snapshots_*.parquet"))
        sd_ok = f"OK ({len(list(sd.glob('snapshots_*.parquet')))} days)" \
            if sd.exists() and merged else "MISSING"
        print(f"    {label}:  parquet={pq_ok}  trades={tr_ok}  snapshots={sd_ok}")

    print(f"\n{'=' * 78}")
