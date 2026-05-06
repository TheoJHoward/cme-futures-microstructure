"""A12 per-bucket signal dAUC: replace instrument-level v3 phase9 broadcast
with bucket-specific values for OFI / VPIN / OFA / DAR.

For each of the 43 testable cells (46 minus 3 OOM full_session exclusions):
  1. Load instrument snapshots + trades (once per instrument).
  2. Filter to bucket via bucket_assigner.
  3. Build BFree feature set (a4_runner.BFREE_FEATURES) with shift(1)
     causal lag — these are the 16 baseline features.
  4. Build 4 academic signals: ofi_10s, vpin, flow_5s (proxy for OFA),
     dar — each shift(1)-lagged.
  5. Build target at horizon=5 (locked across all cells).
  6. Apply Design A split (same as a4).
  7. Train baseline LightGBM (BFree only).
  8. Train 4 augmented models (BFree + 1 signal each).
  9. Record dAUC = augmented - baseline for each signal.
 10. HARD STOP if any |dAUC| > 0.05.

Outputs:
  - results/final/a12_per_bucket_delta_auc.csv
  - results/final/a12_bucket_vs_instrument_comparison.csv

Sequential: 1 worker, no parallelism.
"""
from __future__ import annotations

import csv
import gc
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "v4"))

import a4_runner as r  # noqa: E402
from a12_academic_signals import (  # noqa: E402
    compute_ofi_columns, compute_dar, compute_vpin_per_snapshot,
    compute_ofa_lagged_signed,
)

OUT_CSV = ROOT / "results" / "final" / "a12_per_bucket_delta_auc.csv"
COMPARE_CSV = ROOT / "results" / "final" / "a12_bucket_vs_instrument_comparison.csv"

HORIZON = 5
HARD_STOP_THRESHOLD = 0.05


def log(m: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def csv_columns() -> list[str]:
    return ["inst", "bucket", "n_train", "n_test",
            "baseline_auc",
            "ofi_augmented_auc", "ofi_delta_auc",
            "vpin_augmented_auc", "vpin_delta_auc",
            "ofa_augmented_auc", "ofa_delta_auc",
            "dar_augmented_auc", "dar_delta_auc",
            "elapsed_seconds"]


def append_row(row: dict) -> None:
    new = not OUT_CSV.exists()
    with OUT_CSV.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=csv_columns())
        if new:
            w.writeheader()
        w.writerow(row)


def existing_done() -> set:
    if not OUT_CSV.exists():
        return set()
    df = pd.read_csv(OUT_CSV)
    return set(zip(df["inst"].astype(str).str.lower(), df["bucket"].astype(str)))


def cells_to_run() -> list[tuple[str, str]]:
    """43 testable cells = 46 minus the 3 OOM full_session cells."""
    a12 = pd.read_csv(ROOT / "results" / "final" / "a12_signals_vs_ml.csv")
    return [(i.lower(), b) for i, b in zip(a12["inst"], a12["bucket"])]


def train_lgbm_compute_auc(Xt, yt, Xe, ye) -> float:
    """Train LightGBM with the canonical hyperparameters (matches
    a4_runner.train_lightgbm) and return test AUC."""
    m = r.train_lightgbm(Xt, yt, None, None)
    p = r.predict_proba(m, Xe)
    auc = r._safe_auc(ye, p)
    return float(auc) if auc is not None else float("nan")


def process_cell(inst: str, bucket: str, snap: pd.DataFrame,
                   trades: pd.DataFrame | None) -> dict:
    log(f"  [{inst}/{bucket}] filter snap...")
    t0 = time.time()
    filt = r.filter_to_bucket(snap, inst, bucket)
    log(f"    {len(filt):,} rows after filter")
    if len(filt) < 1000:
        return {"inst": inst, "bucket": bucket, "n_train": 0, "n_test": 0}

    # ---- Build BFree features ----
    log(f"    build snapshot features...")
    feat = r.build_snapshot_features(filt, inst)
    feat = r.add_trade_features(feat, trades)

    # ---- Compute 4 academic signals ----
    log(f"    compute OFI...")
    feat = compute_ofi_columns(feat, n_levels=5)
    log(f"    compute DAR...")
    feat = compute_dar(feat)

    log(f"    compute VPIN...")
    if trades is not None and len(trades) > 0:
        t_min, t_max = filt["timestamp"].min(), filt["timestamp"].max()
        tr_in = trades[(trades["ts_event"] >= t_min) & (trades["ts_event"] <= t_max)]
        n_days = max(1, (t_max - t_min).days + 1)
        daily_vol = tr_in["size"].sum() / max(1, n_days)
        bucket_size = max(1.0, daily_vol * 0.01)
        vpin = compute_vpin_per_snapshot(trades, feat["timestamp"], bucket_size, N_window=50)
    else:
        vpin = pd.Series(np.nan, index=range(len(feat)))
    feat["vpin"] = vpin.values

    log(f"    compute OFA flow_5s...")
    _ofa, flow_5s = compute_ofa_lagged_signed(trades, feat["timestamp"], lags=[5])
    feat["flow_5s"] = flow_5s.values

    # ---- Apply shift(1) causal lag to BFree + 4 signals ----
    SIGNAL_COLS = ["ofi_10s", "vpin", "flow_5s", "dar"]
    all_lag_cols = list(set(r.BFREE_FEATURES) | set(SIGNAL_COLS))
    feat = r.apply_causal_lag(feat, all_lag_cols)

    # ---- Build target ----
    target_df = r.build_target(feat, HORIZON)
    bfree_cols = list(r.BFREE_FEATURES)
    valid = (target_df["y"].isin([0, 1]) &
              target_df[bfree_cols].notna().any(axis=1))
    sub = target_df[valid].copy()
    if len(sub) < 200:
        log(f"    too few valid rows ({len(sub)}); skipping")
        return {"inst": inst, "bucket": bucket, "n_train": 0, "n_test": 0}

    train_mask, val_mask, test_mask, _ = r.design_a_split(feat)
    tm = train_mask.loc[sub.index]
    em = test_mask.loc[sub.index]
    sub_train = sub[tm]
    sub_test = sub[em]
    n_train = len(sub_train); n_test = len(sub_test)
    log(f"    n_train={n_train:,}  n_test={n_test:,}")
    if min(n_train, n_test) < 50:
        return {"inst": inst, "bucket": bucket, "n_train": n_train, "n_test": n_test}

    yt = sub_train["y"].to_numpy(dtype=np.int32)
    ye = sub_test["y"].to_numpy(dtype=np.int32)

    # ---- Train baseline (BFree only) ----
    log(f"    train baseline LightGBM (BFree, {len(bfree_cols)} features)...")
    Xt_base = sub_train[bfree_cols].to_numpy(dtype=np.float32)
    Xe_base = sub_test[bfree_cols].to_numpy(dtype=np.float32)
    base_auc = train_lgbm_compute_auc(Xt_base, yt, Xe_base, ye)
    log(f"      baseline AUC = {base_auc:.4f}")

    # ---- Train 4 augmented models ----
    deltas: dict[str, float] = {}
    augmented_aucs: dict[str, float] = {}
    for sig in SIGNAL_COLS:
        cols = bfree_cols + [sig]
        log(f"    train augmented +{sig}...")
        Xt = sub_train[cols].to_numpy(dtype=np.float32)
        Xe = sub_test[cols].to_numpy(dtype=np.float32)
        aug_auc = train_lgbm_compute_auc(Xt, yt, Xe, ye)
        delta = aug_auc - base_auc if (pd.notna(aug_auc) and pd.notna(base_auc)) else float("nan")
        log(f"      augmented AUC = {aug_auc:.4f}  dAUC = {delta:+.4f}")
        augmented_aucs[sig] = aug_auc
        deltas[sig] = delta
        # HARD STOP guard
        if pd.notna(delta) and abs(delta) > HARD_STOP_THRESHOLD:
            raise RuntimeError(
                f"HARD STOP: cell={inst}/{bucket}  signal={sig}  "
                f"|dAUC|={abs(delta):.4f} exceeds {HARD_STOP_THRESHOLD}")

    elapsed = time.time() - t0
    row = {
        "inst": inst, "bucket": bucket,
        "n_train": n_train, "n_test": n_test,
        "baseline_auc": round(base_auc, 6) if pd.notna(base_auc) else None,
        "ofi_augmented_auc":  round(augmented_aucs["ofi_10s"], 6) if pd.notna(augmented_aucs["ofi_10s"]) else None,
        "ofi_delta_auc":      round(deltas["ofi_10s"], 6) if pd.notna(deltas["ofi_10s"]) else None,
        "vpin_augmented_auc": round(augmented_aucs["vpin"], 6) if pd.notna(augmented_aucs["vpin"]) else None,
        "vpin_delta_auc":     round(deltas["vpin"], 6) if pd.notna(deltas["vpin"]) else None,
        "ofa_augmented_auc":  round(augmented_aucs["flow_5s"], 6) if pd.notna(augmented_aucs["flow_5s"]) else None,
        "ofa_delta_auc":      round(deltas["flow_5s"], 6) if pd.notna(deltas["flow_5s"]) else None,
        "dar_augmented_auc":  round(augmented_aucs["dar"], 6) if pd.notna(augmented_aucs["dar"]) else None,
        "dar_delta_auc":      round(deltas["dar"], 6) if pd.notna(deltas["dar"]) else None,
        "elapsed_seconds": round(elapsed, 2),
    }
    log(f"    {inst}/{bucket} DONE in {elapsed/60:.1f} min")
    del feat, filt, sub, sub_train, sub_test
    gc.collect()
    return row


def write_comparison() -> None:
    """Build a12_bucket_vs_instrument_comparison.csv comparing per-bucket
    new dAUCs to v3 phase9 instrument-level broadcasts."""
    bb = pd.read_csv(OUT_CSV)
    p9 = pd.read_csv(ROOT / "results" / "phase9" / "final" / "phase9_master_final_v2.csv")
    p9["instrument"] = p9["instrument"].str.lower()
    p9 = p9.rename(columns={"instrument": "inst"})

    rows = []
    for _, row in bb.iterrows():
        for sig, p9_col in [("ofi", "delta_ofi"), ("vpin", "delta_vpin"),
                              ("ofa", "delta_ofa"), ("dar", "delta_dar")]:
            inst_delta = float(p9.loc[p9["inst"] == row["inst"], p9_col].values[0])
            bucket_delta = row[f"{sig}_delta_auc"]
            rows.append({
                "inst": row["inst"], "bucket": row["bucket"], "signal": sig,
                "instrument_level_delta": round(inst_delta, 6),
                "bucket_level_delta": (round(float(bucket_delta), 6)
                                          if pd.notna(bucket_delta) else None),
                "difference": (round(float(bucket_delta) - inst_delta, 6)
                                  if pd.notna(bucket_delta) else None),
            })
    pd.DataFrame(rows).to_csv(COMPARE_CSV, index=False)
    log(f"comparison saved -> {COMPARE_CSV}")


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    cells = cells_to_run()
    log(f"A12 per-bucket dAUC: {len(cells)} cells")
    done = existing_done()
    log(f"  resume: {len(done)} already done")

    # Group by inst, ordered small -> large to validate pipeline first
    order = ["he", "le", "zc", "zs", "gc", "cl", "nq", "es"]
    by_inst: dict[str, list[str]] = {}
    for i, b in cells:
        by_inst.setdefault(i, []).append(b)

    for inst in order:
        if inst not in by_inst:
            continue
        buckets = by_inst[inst]
        todo = [b for b in buckets if (inst, b) not in done]
        if not todo:
            log(f"=== {inst.upper()}: all done, skipping load ===")
            continue
        log(f"=== {inst.upper()}: {len(todo)} buckets ===")
        log(f"  loading {inst} snapshots...")
        snap = r.load_snapshots(inst)
        log(f"    {len(snap):,} rows")
        log(f"  loading {inst} trades...")
        trades = r.load_trades(inst)
        if trades is not None:
            log(f"    {len(trades):,} trades")

        for bucket in todo:
            try:
                row = process_cell(inst, bucket, snap, trades)
            except RuntimeError as e:
                log(str(e))
                log("Stopping.")
                return 2
            if row.get("n_train", 0) > 0 and row.get("n_test", 0) > 0:
                append_row(row)
            else:
                log(f"    SKIPPED (insufficient data)")
        del snap, trades
        gc.collect()

    log("ALL CELLS COMPLETE — building comparison CSV")
    write_comparison()
    log("DONE")
    return 0


if __name__ == "__main__":
    sys.exit(main())
