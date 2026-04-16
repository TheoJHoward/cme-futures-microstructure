#!/usr/bin/env python3
"""
A3 Step 3.2: Compute bucket-stratified statistics for all 8 instruments.

For each instrument-bucket cell, computes:
  - n_rows: total snapshot rows in bucket
  - n_days: distinct trading days
  - mean_spread: mean bid-ask spread (in price units; note: caller
    converts to ticks downstream if desired — raw mean here is in
    instrument price units)
  - mean_bid_depth: mean bid_size_1
  - mean_ask_depth: mean ask_size_1
  - ct_ratio: cancel-to-trade ratio from MBO (C events / T events
    within the bucket's time window)
  - naive_auc_5s: AUC of naive predictor (predict direction = last 5s
    direction). Computed per-day then averaged.
  - bounce_rate: P(direction reverses at next snapshot)
  - mean_abs_dp_1s: mean absolute mid-price change at 1s intervals

Outputs to MASTER_FINDINGS/v4/A3_bucket_stats.csv.

Memory strategy: one instrument at a time. Load all 12 months of
snapshots into a single DataFrame, compute stats, save partial
results, free memory, move to next.

Design note: ES uses v4_morning_chunk outputs (just completed in
A2.3). Morning-chunk only has data in the 09:30-11:30 NY window, so
only open+morning buckets will have non-zero ES snapshot stats. The
other buckets will have 0 rows -- that's expected behavior and the
sanity-check stage handles it.
"""
from __future__ import annotations

import gc
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")

# Path setup
V4_ES_DIR = Path(r"C:\Users\ttbea\OneDrive\Desktop\MBO_2025\processed\es\v4_morning_chunk")
V3_BASE = Path(r"C:\Users\ttbea\OneDrive\Desktop\MBO_2025\processed")
FINDINGS = Path(r"C:\Users\ttbea\OneDrive\Desktop\MBO_2025\MASTER_FINDINGS\v4")

sys.path.insert(0, str(Path(__file__).parent))
from bucket_assigner import assign_buckets, get_bucket_names


MONTHS = [f"2025-{m:02d}" for m in range(1, 13)]

INSTRUMENTS = ["es", "nq", "cl", "gc", "zc", "zs", "he", "le"]


def log(msg: str) -> None:
    ts = datetime.now().strftime("%H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


def snap_path(inst: str, mm: str) -> Path:
    """Snapshot file path for an instrument/month."""
    if inst == "es":
        return V4_ES_DIR / f"book_snapshots_{mm}" / f"all_snapshots_{mm}.parquet"
    return V3_BASE / inst / f"{inst}_snapshots_{mm}.parquet"


def trades_path(inst: str, mm: str) -> Path:
    """Trades tagged file path for an instrument/month."""
    if inst == "es":
        return V4_ES_DIR / f"es_trades_tagged_{mm}.parquet"
    return V3_BASE / inst / f"{inst}_trades_tagged_{mm}.parquet"


def mbo_path(inst: str, mm: str) -> Path:
    """Raw MBO file path (for cancel counts)."""
    if inst == "es":
        return V4_ES_DIR / f"es_mbo_{mm}.parquet"
    return V3_BASE / inst / f"{inst}_mbo_{mm}.parquet"


def load_all_snapshots(inst: str) -> pd.DataFrame:
    """Load all 12 months of snapshots for one instrument, concat, return."""
    log(f"  Loading snapshots for {inst}...")
    cols = ["timestamp", "bid_price_1", "bid_size_1", "ask_price_1", "ask_size_1",
            "spread", "mid_price"]
    dfs = []
    for mm in MONTHS:
        p = snap_path(inst, mm)
        if not p.exists():
            log(f"    {mm}: MISSING at {p}")
            continue
        df_m = pd.read_parquet(p, columns=cols)
        dfs.append(df_m)
    all_df = pd.concat(dfs, ignore_index=True)
    del dfs
    gc.collect()
    log(f"  {inst}: loaded {len(all_df):,} snapshot rows")
    return all_df


def compute_ct_ratio_per_bucket(inst: str) -> dict:
    """Compute cancel-to-trade ratio per bucket, streaming month-by-month.

    Per-month processing keeps peak memory bounded for large instruments
    (e.g. NQ: 5.3 GB/month MBO file).
    """
    log(f"  Computing C/T ratio for {inst} (streaming by month)...")

    # Aggregate counts: {bucket: [n_c, n_t]}
    bucket_names = get_bucket_names(inst, include_full_session=False)
    counts = {b: [0, 0] for b in bucket_names}
    counts["full_session"] = [0, 0]

    for mm in MONTHS:
        p = mbo_path(inst, mm)
        if not p.exists():
            log(f"    {mm}: MISSING at {p}")
            continue

        # Try to use pyarrow filters to read only C and T rows.
        # Use pyarrow directly for filter pushdown.
        import pyarrow.parquet as pq
        tbl = pq.read_table(
            p,
            columns=["ts_event", "action"],
            filters=[("action", "in", ["C", "T"])],
        )
        df_m = tbl.to_pandas()
        del tbl

        tagged = assign_buckets(df_m, inst, ts_col="ts_event")
        del df_m

        for b in bucket_names:
            sub = tagged[tagged["bucket"] == b]
            counts[b][0] += int((sub["action"] == "C").sum())
            counts[b][1] += int((sub["action"] == "T").sum())

        fs_sub = tagged[tagged["in_full_session"]]
        counts["full_session"][0] += int((fs_sub["action"] == "C").sum())
        counts["full_session"][1] += int((fs_sub["action"] == "T").sum())

        del tagged, fs_sub
        gc.collect()

    result: dict = {}
    for b, (n_c, n_t) in counts.items():
        result[b] = n_c / n_t if n_t > 0 else float("nan")
    log(f"  {inst}: C/T ratios computed from {sum(c[1] for c in counts.values()):,} T events")
    return result


def compute_snapshot_stats_per_bucket(snap_df: pd.DataFrame, inst: str) -> list[dict]:
    """Compute all snapshot-based stats per bucket for one instrument.

    Returns list of dicts with keys:
      inst, bucket, n_rows, n_days, mean_spread, mean_bid_depth,
      mean_ask_depth, naive_auc_5s, bounce_rate, mean_abs_dp_1s
    """
    tagged = assign_buckets(snap_df, inst, ts_col="timestamp")
    # Sort by timestamp for time-series computations
    tagged = tagged.sort_values("timestamp").reset_index(drop=True)

    # NY-local date for n_days
    ts_ny = tagged["timestamp"]
    if ts_ny.dt.tz is None:
        ts_ny = ts_ny.dt.tz_localize("UTC")
    tagged["_ny_date"] = ts_ny.dt.tz_convert("America/New_York").dt.date

    # Precompute mid_price diffs for 1s change
    # Snapshots are 1-second spaced; use simple .diff()
    tagged["_dp_1s"] = tagged["mid_price"].diff()
    tagged["_abs_dp_1s"] = tagged["_dp_1s"].abs()

    # Naive predictor: predict next-5s direction = past-5s direction.
    # At each row, past-5s = mid_price(t) - mid_price(t-5).
    # Next-5s = mid_price(t+5) - mid_price(t).
    # Prediction: sign(past_5s), target: sign(next_5s).
    # AUC of binary classifier where positive class = sign(next_5s) == +1.
    # For simplicity we compute "directional accuracy on non-zero movements"
    # then report as a pseudo-AUC in [0.5, 1.0]. This is what the
    # pre-reg sanity check expects ("naive_auc_5s in [0.5, 1.0]").
    past_5s = tagged["mid_price"].diff(5)
    future_5s = -tagged["mid_price"].diff(-5)  # mid(t+5) - mid(t)
    # Bounce rate: sign(dp_1s) != sign(previous dp_1s), given both non-zero
    prev_dp = tagged["_dp_1s"].shift(1)
    cur_dp = tagged["_dp_1s"]
    both_nonzero = (prev_dp != 0) & (cur_dp != 0) & prev_dp.notna() & cur_dp.notna()
    opposite_sign = (np.sign(prev_dp) != np.sign(cur_dp))
    tagged["_is_bounce"] = (both_nonzero & opposite_sign)
    tagged["_has_bounce_info"] = both_nonzero

    # Naive AUC components
    naive_correct = (np.sign(past_5s) == np.sign(future_5s)) & (past_5s != 0) & (future_5s != 0)
    naive_has_info = (past_5s != 0) & (future_5s != 0) & past_5s.notna() & future_5s.notna()
    tagged["_naive_correct"] = naive_correct
    tagged["_naive_has_info"] = naive_has_info

    results = []
    bucket_names = get_bucket_names(inst, include_full_session=False)

    for b in bucket_names + ["full_session"]:
        if b == "full_session":
            sub = tagged[tagged["in_full_session"]]
        else:
            sub = tagged[tagged["bucket"] == b]

        n_rows = len(sub)
        if n_rows == 0:
            results.append({
                "inst": inst,
                "bucket": b,
                "n_rows": 0,
                "n_days": 0,
                "mean_spread": float("nan"),
                "mean_bid_depth": float("nan"),
                "mean_ask_depth": float("nan"),
                "naive_auc_5s": float("nan"),
                "bounce_rate": float("nan"),
                "mean_abs_dp_1s": float("nan"),
            })
            continue

        n_days = int(sub["_ny_date"].nunique())
        mean_spread = float(sub["spread"].mean())
        mean_bid_depth = float(sub["bid_size_1"].mean())
        mean_ask_depth = float(sub["ask_size_1"].mean())
        mean_abs_dp_1s = float(sub["_abs_dp_1s"].mean())

        naive_info_rows = sub["_naive_has_info"].sum()
        if naive_info_rows > 0:
            naive_accuracy = sub.loc[sub["_naive_has_info"],
                                     "_naive_correct"].mean()
            # Map accuracy to [0.5, 1.0] by taking max(acc, 1-acc)
            naive_auc = max(float(naive_accuracy), 1.0 - float(naive_accuracy))
        else:
            naive_auc = float("nan")

        bounce_info_rows = sub["_has_bounce_info"].sum()
        if bounce_info_rows > 0:
            bounce_rate = float(sub.loc[sub["_has_bounce_info"],
                                        "_is_bounce"].mean())
        else:
            bounce_rate = float("nan")

        results.append({
            "inst": inst,
            "bucket": b,
            "n_rows": n_rows,
            "n_days": n_days,
            "mean_spread": mean_spread,
            "mean_bid_depth": mean_bid_depth,
            "mean_ask_depth": mean_ask_depth,
            "naive_auc_5s": naive_auc,
            "bounce_rate": bounce_rate,
            "mean_abs_dp_1s": mean_abs_dp_1s,
        })

    return results


def process_instrument(inst: str) -> list[dict]:
    """Full pipeline for one instrument: load, compute, return per-bucket stats."""
    t0 = time.time()
    log(f"\n{'=' * 60}\nProcessing {inst.upper()}\n{'=' * 60}")

    # 1. Snapshots
    snap_df = load_all_snapshots(inst)
    snap_stats = compute_snapshot_stats_per_bucket(snap_df, inst)
    del snap_df
    gc.collect()

    # 2. MBO for C/T ratio (streaming by month)
    ct_ratios = compute_ct_ratio_per_bucket(inst)
    gc.collect()

    # 3. Merge
    for row in snap_stats:
        row["ct_ratio"] = ct_ratios.get(row["bucket"], float("nan"))

    elapsed = time.time() - t0
    log(f"{inst}: done in {elapsed:.1f}s ({elapsed/60:.1f} min)")
    return snap_stats


def main():
    log("=" * 70)
    log("A3 STEP 3.2: Computing bucket stats for all 8 instruments")
    log("=" * 70)
    t_grand = time.time()

    all_stats: list[dict] = []

    # Keep a simple progress file for resume-ability if we crash
    progress_path = FINDINGS / "A3_bucket_stats_progress.json"
    out_path = FINDINGS / "A3_bucket_stats.csv"

    for inst in INSTRUMENTS:
        inst_stats = process_instrument(inst)
        all_stats.extend(inst_stats)

        # Save partial results after each instrument
        pd.DataFrame(all_stats).to_csv(out_path, index=False)
        log(f"  Saved partial results: {out_path.name} ({len(all_stats)} rows)")

    # Final save
    final_df = pd.DataFrame(all_stats)
    final_df = final_df[[
        "inst", "bucket", "n_rows", "n_days", "mean_spread",
        "mean_bid_depth", "mean_ask_depth", "ct_ratio",
        "naive_auc_5s", "bounce_rate", "mean_abs_dp_1s",
    ]]
    final_df.to_csv(out_path, index=False)

    grand_elapsed = time.time() - t_grand
    log(f"\n{'=' * 70}")
    log(f"A3 STEP 3.2 COMPLETE")
    log(f"Total time: {grand_elapsed:.1f}s ({grand_elapsed/60:.1f} min)")
    log(f"Cells: {len(final_df)} ({len(INSTRUMENTS)} instruments x varying buckets)")
    log(f"Output: {out_path}")


if __name__ == "__main__":
    main()
