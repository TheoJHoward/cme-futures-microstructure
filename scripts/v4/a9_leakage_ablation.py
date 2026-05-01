"""A9: L3 ablation per cell — leakage re-verification.

For each (inst, bucket) cell in --cells, looks up the cell's best tree
architecture (LightGBM/XGBoost/LogReg) + horizon + feature_set in the
A4 master, rebuilds bucket-filtered features the same way A4 did,
trains the baseline, then runs N ablations (one feature removed at a
time). Records per-feature delta = full_edge - ablated_edge.

Tree-only ablation: per spec, DL ablation is too expensive and tree
ablation captures the same leakage risk (same features, same causal
lag). LogReg uses NaN imputation when needed.

Output: appends rows to results/final/a9_leakage_ablation.csv
"""
from __future__ import annotations

import argparse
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
from bucket_assigner import assign_buckets  # noqa: E402

OUT_CSV = ROOT / "results" / "final" / "a9_leakage_ablation.csv"
OUT_CSV.parent.mkdir(parents=True, exist_ok=True)


def log(m: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def csv_columns() -> list[str]:
    return ["inst", "bucket", "design", "architecture", "horizon", "feature_set",
            "feature_removed", "full_edge", "ablated_edge", "delta",
            "pct_of_signal", "full_test_auc", "ablated_test_auc",
            "naive_auc", "n_train", "n_test", "elapsed_seconds"]


def append_row(row: dict) -> None:
    new_file = not OUT_CSV.exists()
    with OUT_CSV.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=csv_columns())
        if new_file:
            w.writeheader()
        w.writerow(row)


def existing_done() -> set:
    if not OUT_CSV.exists():
        return set()
    df = pd.read_csv(OUT_CSV)
    return set(zip(df["inst"], df["bucket"], df["feature_removed"]))


def load_best_tree(inst: str, bucket: str) -> dict:
    """Find the best tree run (LightGBM/XGBoost/LogReg) for this cell in
    the A4 isolation master, by bfree_margin."""
    a4 = pd.read_csv(ROOT / "results" / "designA" / "a4_master_designA.csv")
    sub = a4[(a4["inst"].str.lower() == inst) &
              (a4["bucket"] == bucket) &
              (a4["architecture"].isin(["LightGBM", "XGBoost", "LogReg"])) &
              (a4["convergence_status"] == "CONVERGED")].dropna(subset=["bfree_margin"])
    if len(sub) == 0:
        raise RuntimeError(f"no converged tree run for {inst}/{bucket} in A4")
    best = sub.loc[sub["bfree_margin"].idxmax()]
    return {
        "architecture": best["architecture"],
        "horizon": int(best["horizon"]),
        "feature_set": best["feature_set"],
        "test_auc": float(best["test_auc_overall"]),
    }


def build_features_for_bucket(inst: str, bucket: str,
                                snap: pd.DataFrame, trades: pd.DataFrame) -> pd.DataFrame:
    """Replicate A4's per-cell feature build using already-loaded inst data."""
    log(f"  filtering snap to bucket={bucket}...")
    filt = r.filter_to_bucket(snap, inst, bucket)
    log(f"    {len(filt):,} rows")
    log(f"  building features...")
    feat = r.build_snapshot_features(filt, inst)
    feat = r.add_trade_features(feat, trades)
    del filt; gc.collect()
    feat = r.apply_causal_lag(feat, r.FULL_FEATURES)
    return feat


def run_one_ablation(feat_df: pd.DataFrame, feature_cols: list[str],
                      arch: str, horizon: int, train_mask, val_mask, test_mask,
                      block_masks) -> tuple[float, float, int, int]:
    """Train + return (test_auc, naive_auc, n_train, n_test)."""
    target_df = r.build_target(feat_df, horizon)
    valid = target_df["y"].isin([0, 1]) & target_df[feature_cols].notna().any(axis=1)
    sub = target_df[valid].copy()
    tm = train_mask.loc[sub.index]
    vm = val_mask.loc[sub.index]
    em = test_mask.loc[sub.index]
    Xt, yt, _ = r._prep_xy(sub[tm], feature_cols)
    Xv, yv, _ = r._prep_xy(sub[vm], feature_cols)
    Xe, ye, prev_e = r._prep_xy(sub[em], feature_cols)
    if min(len(Xt), len(Xv), len(Xe)) < 50:
        return float("nan"), float("nan"), len(Xt), len(Xe)

    if arch == "LogReg":
        from sklearn.impute import SimpleImputer
        imputer = SimpleImputer(strategy="median")
        Xt = imputer.fit_transform(Xt)
        Xv = imputer.transform(Xv)
        Xe = imputer.transform(Xe)
        m = r.train_logreg(Xt, yt, Xv, yv)
    elif arch == "LightGBM":
        m = r.train_lightgbm(Xt, yt, Xv, yv)
    elif arch == "XGBoost":
        m = r.train_xgboost(Xt, yt, Xv, yv)
    else:
        raise RuntimeError(f"unsupported tree arch {arch}")

    p_te = r.predict_proba(m, Xe)
    te_auc = r._safe_auc(ye, p_te)
    naive = r._safe_auc(ye, prev_e)
    return te_auc, naive, len(Xt), len(Xe)


def process_cell(inst: str, bucket: str, feat_df: pd.DataFrame, done: set) -> None:
    """Run baseline + ablate each feature."""
    best = load_best_tree(inst, bucket)
    arch = best["architecture"]
    horizon = best["horizon"]
    fset_name = best["feature_set"]
    feature_cols = r.FULL_FEATURES if fset_name == "Full" else r.BFREE_FEATURES
    log(f"  cell {inst}/{bucket}: best tree = {arch} h{horizon} {fset_name} "
        f"({len(feature_cols)} features)")

    train_mask, val_mask, test_mask, block_masks = r.design_a_split(feat_df)

    # Baseline: full feature set
    if (inst, bucket, "__BASELINE__") not in done:
        log(f"    baseline (no removal)...")
        t0 = time.time()
        full_auc, naive, n_train, n_test = run_one_ablation(
            feat_df, feature_cols, arch, horizon, train_mask, val_mask, test_mask, block_masks)
        full_edge = full_auc - 0.5 if pd.notna(full_auc) else float("nan")
        elapsed = time.time() - t0
        log(f"      full_test_auc={full_auc:.4f}  edge={full_edge:+.4f}  "
            f"naive={naive:.4f}  ({elapsed:.0f}s)")
        append_row({
            "inst": inst, "bucket": bucket, "design": "A",
            "architecture": arch, "horizon": horizon, "feature_set": fset_name,
            "feature_removed": "__BASELINE__",
            "full_edge": round(full_edge, 6),
            "ablated_edge": round(full_edge, 6),
            "delta": 0.0, "pct_of_signal": 0.0,
            "full_test_auc": round(full_auc, 6),
            "ablated_test_auc": round(full_auc, 6),
            "naive_auc": round(naive, 6),
            "n_train": n_train, "n_test": n_test,
            "elapsed_seconds": round(elapsed, 2),
        })
    else:
        # Read baseline from CSV
        df = pd.read_csv(OUT_CSV)
        bl = df[(df["inst"] == inst) & (df["bucket"] == bucket) &
                  (df["feature_removed"] == "__BASELINE__")].iloc[0]
        full_edge = float(bl["full_edge"])
        full_auc = float(bl["full_test_auc"])
        log(f"    baseline cached: full_edge={full_edge:+.4f}")

    # Ablate each feature
    for feat_name in feature_cols:
        if (inst, bucket, feat_name) in done:
            continue
        ablated_cols = [c for c in feature_cols if c != feat_name]
        log(f"    ablate '{feat_name}'...")
        t0 = time.time()
        try:
            ab_auc, naive, n_train, n_test = run_one_ablation(
                feat_df, ablated_cols, arch, horizon,
                train_mask, val_mask, test_mask, block_masks)
        except Exception as e:
            log(f"      train fail: {e}")
            ab_auc = float("nan"); naive = float("nan"); n_train = 0; n_test = 0
        elapsed = time.time() - t0
        ab_edge = ab_auc - 0.5 if pd.notna(ab_auc) else float("nan")
        delta = (full_edge - ab_edge) if (pd.notna(full_edge) and pd.notna(ab_edge)) else float("nan")
        pct = (100.0 * delta / full_edge) if (pd.notna(delta) and full_edge != 0) else float("nan")
        log(f"      ablated_auc={ab_auc:.4f}  delta={delta:+.4f}  pct={pct:+.1f}%  ({elapsed:.0f}s)")
        append_row({
            "inst": inst, "bucket": bucket, "design": "A",
            "architecture": arch, "horizon": horizon, "feature_set": fset_name,
            "feature_removed": feat_name,
            "full_edge": round(full_edge, 6),
            "ablated_edge": (round(ab_edge, 6) if pd.notna(ab_edge) else None),
            "delta": (round(delta, 6) if pd.notna(delta) else None),
            "pct_of_signal": (round(pct, 2) if pd.notna(pct) else None),
            "full_test_auc": round(full_auc, 6),
            "ablated_test_auc": (round(ab_auc, 6) if pd.notna(ab_auc) else None),
            "naive_auc": round(naive, 6),
            "n_train": n_train, "n_test": n_test,
            "elapsed_seconds": round(elapsed, 2),
        })


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cells", required=True,
                    help="comma-sep list of inst:bucket,...")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    cells = [tuple(s.split(":")) for s in args.cells.split(",") if s]
    log(f"A9 ablation worker: {len(cells)} cells")
    done = existing_done()
    log(f"  resume: {len(done)} (inst, bucket, feature) already in output")

    # Group by inst so we load each inst's data once
    by_inst: dict = {}
    for i, b in cells:
        by_inst.setdefault(i, []).append(b)

    for inst, buckets in by_inst.items():
        log(f"=== {inst.upper()}: {len(buckets)} buckets ===")
        # Load inst data ONCE, reuse across buckets
        log(f"  loading {inst} snapshots (once for all buckets)...")
        snap = r.load_snapshots(inst)
        log(f"    {len(snap):,} rows")
        log(f"  loading {inst} trades (once)...")
        trades = r.load_trades(inst)
        if trades is not None:
            log(f"    {len(trades):,} trades")

        for bucket in buckets:
            log(f"  --- {inst}/{bucket} ---")
            tcell = time.time()
            feat = build_features_for_bucket(inst, bucket, snap, trades)
            process_cell(inst, bucket, feat, done)
            log(f"  {inst}/{bucket} done in {(time.time()-tcell)/60:.1f} min")
            del feat; gc.collect()

        del snap, trades; gc.collect()

    log("WORKER DONE")
    return 0


if __name__ == "__main__":
    sys.exit(main())
