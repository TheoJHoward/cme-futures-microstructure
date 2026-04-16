# Pre-aggregate NQ MBO data for months 11-12 in parallel — last confirmed working 2026-04-04
"""Pre-aggregate NQ MBO data for months 11 and 12 in parallel."""
from __future__ import annotations

import sys, os
_sp = os.path.join(sys.prefix, "Lib", "site-packages")
if _sp not in sys.path:
    sys.path.insert(0, _sp)

import gc
import time
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

sys.stdout.reconfigure(encoding="utf-8")

DATA_DIR = Path(r"C:\MBO_data\nq")
OUT_DIR = Path(r"C:\MBO_data\nq_mbo_agg")
OUT_DIR.mkdir(exist_ok=True)


def aggregate_month(month: str):
    path = DATA_DIR / f"nq_mbo_{month}.parquet"
    out = OUT_DIR / f"nq_mbo_agg_{month}.parquet"
    if out.exists():
        print(f"  {month}: already done, skip", flush=True)
        return month, True

    t0 = time.time()
    print(f"  {month}: loading {path.name} ({path.stat().st_size / 1e9:.1f} GB)...", flush=True)

    pf = pq.ParquetFile(str(path))
    n_rows = pf.metadata.num_rows
    print(f"  {month}: {n_rows:,} rows, streaming...", flush=True)

    all_ts, all_ba, all_aa, all_bc, all_ac = [], [], [], [], []

    for batch in pf.iter_batches(batch_size=10_000_000, columns=["ts_event", "action", "side"]):
        ts = batch.column("ts_event").cast('int64').to_numpy()
        act = batch.column("action").to_numpy(zero_copy_only=False).astype('U1')
        sid = batch.column("side").to_numpy(zero_copy_only=False).astype('U1')

        ts_floor = (ts // 1_000_000_000) * 1_000_000_000
        is_bid = (sid == 'B')
        is_add = (act == 'A')
        is_cancel = (act == 'C')

        all_ts.append(ts_floor)
        all_ba.append((is_add & is_bid).astype(np.int8))
        all_aa.append((is_add & ~is_bid).astype(np.int8))
        all_bc.append((is_cancel & is_bid).astype(np.int8))
        all_ac.append((is_cancel & ~is_bid).astype(np.int8))

    ts_all = np.concatenate(all_ts)
    ba_all = np.concatenate(all_ba)
    aa_all = np.concatenate(all_aa)
    bc_all = np.concatenate(all_bc)
    ac_all = np.concatenate(all_ac)
    del all_ts, all_ba, all_aa, all_bc, all_ac
    gc.collect()

    df_tmp = pd.DataFrame({
        "ts_floor": ts_all,
        "ba": ba_all, "aa": aa_all, "bc": bc_all, "ac": ac_all,
    })
    del ts_all, ba_all, aa_all, bc_all, ac_all
    gc.collect()

    result = df_tmp.groupby("ts_floor").agg(
        bid_adds=("ba", "sum"), ask_adds=("aa", "sum"),
        bid_cancels=("bc", "sum"), ask_cancels=("ac", "sum"),
    ).reset_index()
    result["total_events"] = (result["bid_adds"] + result["ask_adds"] +
                               result["bid_cancels"] + result["ask_cancels"])
    result["ts_floor"] = pd.to_datetime(result["ts_floor"], unit="ns")
    del df_tmp
    gc.collect()

    result.to_parquet(str(out), index=False)
    elapsed = time.time() - t0
    print(f"  {month}: DONE — {len(result):,} agg rows, {elapsed:.0f}s, saved to {out.name}", flush=True)
    return month, True


if __name__ == "__main__":
    months = ["2025-11", "2025-12"]
    print(f"Pre-aggregating NQ MBO: {months}", flush=True)

    # Run sequentially to avoid double memory pressure (each month needs ~5GB)
    for m in months:
        try:
            aggregate_month(m)
        except Exception as e:
            print(f"  {m}: FAILED — {e}", flush=True)
        gc.collect()

    print("Pre-aggregation complete.", flush=True)
