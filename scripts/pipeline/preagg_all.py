# Pre-aggregate MBO data for ES (all months) and NQ (months 1-10) — last confirmed working 2026-04-04
"""Pre-aggregate MBO data for ES (all months) and NQ (months 1-10)."""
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

sys.stdout.reconfigure(encoding="utf-8")

LOCAL = Path(r"C:\MBO_data")


def aggregate_month(sym: str, month: str):
    data_dir = LOCAL / sym
    out_dir = LOCAL / f"{sym}_mbo_agg"
    out_dir.mkdir(exist_ok=True)
    out = out_dir / f"{sym}_mbo_agg_{month}.parquet"

    if out.exists():
        print(f"  {sym.upper()} {month}: cached, skip", flush=True)
        return

    path = data_dir / f"{sym}_mbo_{month}.parquet"
    if not path.exists():
        print(f"  {sym.upper()} {month}: no file, skip", flush=True)
        return

    t0 = time.time()
    pf = pq.ParquetFile(str(path))
    n_rows = pf.metadata.num_rows
    print(f"  {sym.upper()} {month}: {n_rows:,} rows ({path.stat().st_size/1e9:.1f}GB)...", flush=True)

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

    ts_all = np.concatenate(all_ts); del all_ts
    ba_all = np.concatenate(all_ba); del all_ba
    aa_all = np.concatenate(all_aa); del all_aa
    bc_all = np.concatenate(all_bc); del all_bc
    ac_all = np.concatenate(all_ac); del all_ac
    gc.collect()

    df = pd.DataFrame({"ts_floor": ts_all, "ba": ba_all, "aa": aa_all, "bc": bc_all, "ac": ac_all})
    del ts_all, ba_all, aa_all, bc_all, ac_all; gc.collect()

    result = df.groupby("ts_floor").agg(
        bid_adds=("ba","sum"), ask_adds=("aa","sum"),
        bid_cancels=("bc","sum"), ask_cancels=("ac","sum"),
    ).reset_index()
    result["total_events"] = result["bid_adds"] + result["ask_adds"] + result["bid_cancels"] + result["ask_cancels"]
    result["ts_floor"] = pd.to_datetime(result["ts_floor"], unit="ns")
    del df; gc.collect()

    result.to_parquet(str(out), index=False)
    print(f"  {sym.upper()} {month}: done in {time.time()-t0:.0f}s, {len(result):,} agg rows", flush=True)


if __name__ == "__main__":
    sym = sys.argv[1] if len(sys.argv) > 1 else "es"
    months = [f"2025-{m:02d}" for m in range(1, 13)]
    print(f"Pre-aggregating {sym.upper()} MBO ({len(months)} months)", flush=True)
    for m in months:
        try:
            aggregate_month(sym, m)
        except Exception as e:
            print(f"  {sym.upper()} {m}: FAILED — {e}", flush=True)
        gc.collect()
    print(f"{sym.upper()} pre-aggregation complete.", flush=True)
