#!/usr/bin/env python3
"""
Process 4 NEW out-of-sample months of ES MBO data through the full pipeline.

Months: Jan 2025, May 2025, Jul 2025, Dec 2025
These are COMPLETELY NEW unseen data for true out-of-sample validation.

For each month:
  1. Inventory .dbn files
  2. Load & validate (row count, date range, action mix, ticks, nulls, etc.)
  3. Save master parquet
  4. Tag aggressors (side-based: B → BUY, A → SELL)
  5. Reconstruct order books (1-sec snapshots, 5-level depth)
  6. Print cross-month summary table

Usage:
    python -u process_new_months.py       # ~60-90 min for all 4 months
"""
from __future__ import annotations

import gc
import sys
import time
import traceback
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")

# ── Project root ─────────────────────────────────────────────────────────
BASE = Path(r"C:\Users\ttbea\OneDrive\Desktop\MBO_2025\raw_data_TO_MOVE")
OUT  = Path(r"C:\Users\ttbea\OneDrive\Desktop\MBO_2025\processed\es")

# Reuse all pipeline phases from existing script
from process_all_months import (
    phase_inventory,
    phase_load_validate,
    phase_save_parquet,
    phase_tag_aggressors,
    phase_reconstruct,
    fmt_size,
    process_month,
)

# ── Month configurations (4 NEW months) ─────────────────────────────────
MONTHS = [
    {
        "label": "2025-01",
        "dbn_dir": BASE / "es" / "es_2025-01_mbo_15m" / "Unzipped",
        "parquet_out": OUT / "es_mbo_2025-01.parquet",
        "trades_out": OUT / "es_trades_tagged_2025-01.parquet",
        "snap_dir": OUT / "book_snapshots_2025-01",
    },
    {
        "label": "2025-05",
        "dbn_dir": BASE / "es" / "es_2025-05_mbo_15m" / "Unzipped",
        "parquet_out": OUT / "es_mbo_2025-05.parquet",
        "trades_out": OUT / "es_trades_tagged_2025-05.parquet",
        "snap_dir": OUT / "book_snapshots_2025-05",
    },
    {
        "label": "2025-07",
        "dbn_dir": BASE / "es" / "es_2025-07_mbo_15m" / "Unzipped",
        "parquet_out": OUT / "es_mbo_2025-07.parquet",
        "trades_out": OUT / "es_trades_tagged_2025-07.parquet",
        "snap_dir": OUT / "book_snapshots_2025-07",
    },
    {
        "label": "2025-12",
        "dbn_dir": BASE / "es" / "es_2025-12_mbo_15m" / "Unzipped",
        "parquet_out": OUT / "es_mbo_2025-12.parquet",
        "trades_out": OUT / "es_trades_tagged_2025-12.parquet",
        "snap_dir": OUT / "book_snapshots_2025-12",
    },
]


if __name__ == "__main__":
    t_grand_start = time.perf_counter()

    print("=" * 78)
    print("PROCESS NEW MONTHS -- ES MBO Data Pipeline")
    print("  4 new out-of-sample months: Jan, May, Jul, Dec 2025")
    print("=" * 78)
    print(f"  Project: {BASE}")
    print(f"  Months:  {', '.join(m['label'] for m in MONTHS)}")
    print(f"  Pipeline: .dbn -> validate -> parquet -> tag -> reconstruct")

    # Process each month sequentially
    summaries: list[dict] = []
    errors: list[str] = []

    for mi, cfg in enumerate(MONTHS):
        label = cfg["label"]
        print(f"\n{'=' * 78}")
        print(f"MONTH {mi + 1}/4: {label}")
        print(f"{'=' * 78}")

        t_month = time.perf_counter()
        try:
            summary = process_month(cfg)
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

    # ── Cross-Month Summary Table ──────────────────────────────────────
    grand_elapsed = time.perf_counter() - t_grand_start

    print(f"\n{'=' * 78}")
    print("CROSS-MONTH SUMMARY TABLE (4 new months)")
    print(f"{'=' * 78}\n")

    header = (f"  {'Month':>8}  {'MBO Rows':>14}  {'Days':>5}  "
              f"{'Trade Msgs':>12}  {'Contracts':>12}  "
              f"{'Price Range':>18}  {'Snaps':>10}  {'Time':>6}")
    print(header)
    print(f"  {'-'*8}  {'-'*14}  {'-'*5}  {'-'*12}  {'-'*12}  "
          f"{'-'*18}  {'-'*10}  {'-'*6}")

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
        sn = s.get("recon_snaps", 0)
        el = s.get("elapsed_min", 0)

        total_rows += n
        total_days += d
        total_trades += tm
        total_vol += vol
        total_snaps += sn

        print(f"  {s['label']:>8}  {n:>14,}  {d:>5}  "
              f"{tm:>12,}  {vol:>12,}  "
              f"{plo:>8.2f}-{phi:<8.2f}  {sn:>10,}  "
              f"{el:>5.1f}m")

    print(f"  {'TOTAL':>8}  {total_rows:>14,}  {total_days:>5}  "
          f"{total_trades:>12,}  {total_vol:>12,}  "
          f"{'':>18}  {total_snaps:>10,}  {'':>6}")

    # ── Final summary ──────────────────────────────────────────────────
    print(f"\n{'=' * 78}")
    print("FINAL SUMMARY")
    print(f"{'=' * 78}")
    print(f"  Total elapsed:     {grand_elapsed:.1f}s ({grand_elapsed / 60:.1f} min)")
    print(f"  Months processed:  {len([s for s in summaries if s.get('status') == 'OK'])}/4 OK")
    print(f"  Total MBO rows:    {total_rows:,}")
    print(f"  Total trading days:{total_days}")
    print(f"  Total trade msgs:  {total_trades:,}")
    print(f"  Total contracts:   {total_vol:,}")
    print(f"  Total snapshots:   {total_snaps:,}")

    if errors:
        print(f"\n  ERRORS ({len(errors)}):")
        for e in errors:
            print(f"    {e}")

    print(f"\n  Output files:")
    for cfg in MONTHS:
        label = cfg["label"]
        pq = cfg["parquet_out"]
        tr = cfg["trades_out"]
        sd = cfg["snap_dir"]
        pq_ok = "OK" if pq.exists() else "MISSING"
        tr_ok = "OK" if tr.exists() else "MISSING"
        snap_file = sd / f"all_snapshots_{label}.parquet"
        sd_ok = "OK" if snap_file.exists() else "MISSING"
        print(f"    {label}:  parquet={pq_ok}  trades={tr_ok}  snapshots={sd_ok}")

    print(f"\n{'=' * 78}")
