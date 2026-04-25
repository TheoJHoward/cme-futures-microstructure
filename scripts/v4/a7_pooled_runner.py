"""A7 / Phase 5b: pooled-with-features per-instrument runner.

Trains one model per instrument using ALL buckets combined, with bucket
as a one-hot encoded feature. Compared to A4-A6 isolation: tests
whether time-of-day context (via bucket indicators) helps prediction.

Per (instrument, design) does 48 model runs:
    6 archs (LightGBM, XGBoost, LogReg, LSTM, CNN, Transformer)
  x 4 horizons (5, 10, 30, 60 seconds)
  x 2 feature sets (Full, BFree) -- both augmented with 6 bucket dummies

Designs:
  A: single train/test split using A's 6 holdout blocks
  B: same as A but B's blocks
  C: 8 walk-forward folds; 48 runs PER FOLD = 384 runs per inst
     (this is proper rolling-origin retrain, NOT the simplified
     pooled-test approach used in A6 isolation Design C)

Tree-arch shuffle tests: ENABLED (5 seeds 1000-1004).
DL-arch shuffle tests:   DISABLED (per A7 spec; tree shuffles establish
                         the noise floor).

Usage:
    python a7_pooled_runner.py --inst es --pc PC1
    python a7_pooled_runner.py --inst nq --pc PC1 --resume

Output:
    results/pooled/a7_results_{PC}_{inst}.csv
    results/pooled/a7_progress_{PC}_{inst}.json
    results/pooled/a7_run_{PC}_{inst}.log
"""
from __future__ import annotations

import argparse
import csv
import gc
import json
import os
import sys
import time
import traceback
import warnings
from dataclasses import asdict
from itertools import product
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "scripts" / "v4"))

# Reuse trainers + helpers from a4_runner
import a4_runner as r  # noqa: E402
from bucket_assigner import assign_buckets, get_bucket_names  # noqa: E402

OUT_DIR = ROOT / "results" / "pooled"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------- helper functions ----------
def design_AB_split(df_dates: pd.Series, design: str) -> tuple[pd.Series, pd.Series, pd.Series]:
    """For Design A or B: returns (train_mask, val_mask, test_mask)."""
    spec = json.loads(r.HOLDOUT_JSON.read_text())
    test_days = set()
    embargo_days = set()
    for b in spec[f"design_{design}"]["blocks"]:
        test_days.update(b["block_days"])
        embargo_days.update(b.get("embargo_before", []))
        embargo_days.update(b.get("embargo_after", []))
    is_test = df_dates.isin(test_days)
    is_emb = df_dates.isin(embargo_days)
    is_train_pool = ~is_test & ~is_emb
    # Within-train chronological val: last 25%
    train_indices = df_dates[is_train_pool].index
    n = len(train_indices)
    n_val = max(1, n // 4)
    val_indices = train_indices[n - n_val:]
    train_indices = train_indices[:n - n_val]
    train_mask = pd.Series(False, index=df_dates.index)
    val_mask = pd.Series(False, index=df_dates.index)
    train_mask.loc[train_indices] = True
    val_mask.loc[val_indices] = True
    return train_mask, val_mask, is_test


def design_C_folds() -> list[dict]:
    """Return Design C's 8 folds with train_start, train_end, test_days, embargo_days."""
    spec = json.loads(r.HOLDOUT_JSON.read_text())
    return spec["design_C"]["folds"]


def design_C_fold_split(df_dates: pd.Series, fold: dict) -> tuple[pd.Series, pd.Series, pd.Series]:
    """For Design C fold: returns (train_mask, val_mask, test_mask)."""
    train_start = fold["train_start"]  # e.g. "2025-01-01"
    train_end = fold["train_end"]      # e.g. "2025-04-30"
    test_days = set(fold["test_days"])
    embargo_days = set(fold.get("embargo_days", []))
    is_train_pool = (df_dates >= train_start) & (df_dates <= train_end) & ~df_dates.isin(embargo_days)
    is_test = df_dates.isin(test_days)
    train_indices = df_dates[is_train_pool].index
    n = len(train_indices)
    n_val = max(1, n // 4)
    val_indices = train_indices[n - n_val:]
    train_indices = train_indices[:n - n_val]
    train_mask = pd.Series(False, index=df_dates.index)
    val_mask = pd.Series(False, index=df_dates.index)
    train_mask.loc[train_indices] = True
    val_mask.loc[val_indices] = True
    return train_mask, val_mask, is_test


# ---------- per-run training (modified from a4_runner.run_single) ----------
def run_one_pooled(
    inst: str,
    feat_df: pd.DataFrame,
    feature_cols: list[str],
    train_mask: pd.Series,
    val_mask: pd.Series,
    test_mask: pd.Series,
    arch: str,
    horizon: int,
    feature_set_name: str,
    design: str,
    fold: Optional[int],
    do_dl_shuffle: bool = False,
) -> dict:
    """One training run on the pooled dataset. Returns a row dict."""
    t0 = time.time()
    target_df = r.build_target(feat_df, horizon)
    valid = target_df["y"].isin([0, 1]) & target_df[feature_cols].notna().any(axis=1)
    sub = target_df[valid].copy()
    if len(sub) < 100:
        return _empty_row(inst, design, fold, arch, horizon, feature_set_name,
                           "EMPTY", time.time() - t0)
    tm = train_mask.loc[sub.index]
    vm = val_mask.loc[sub.index]
    em = test_mask.loc[sub.index]

    Xt, yt, _ = r._prep_xy(sub[tm], feature_cols)
    Xv, yv, _ = r._prep_xy(sub[vm], feature_cols)
    Xe, ye, prev_e = r._prep_xy(sub[em], feature_cols)

    if min(len(Xt), len(Xv), len(Xe)) < 50:
        return _empty_row(inst, design, fold, arch, horizon, feature_set_name,
                           "TOO_FEW_ROWS", time.time() - t0)

    # Fix 1: LogReg-specific NaN imputation. Pooled feat_df has NaN from
    # the H4 negative-spread mask, rolling windows at start of dataset,
    # causal lag at row 0, and missing trade-feature seconds. sklearn
    # LogisticRegression rejects NaN; LightGBM/XGBoost/LSTM/CNN/Transformer
    # tolerate it natively. Impute medians from the TRAINING fold only and
    # apply the same transform to val/test (no test-set leakage).
    if arch == "LogReg":
        from sklearn.impute import SimpleImputer
        imputer = SimpleImputer(strategy="median")
        Xt = imputer.fit_transform(Xt)
        Xv = imputer.transform(Xv)
        Xe = imputer.transform(Xe)

    status = "CONVERGED"
    try:
        if arch == "LightGBM":
            m = r.train_lightgbm(Xt, yt, Xv, yv)
            p_tr = r.predict_proba(m, Xt); p_va = r.predict_proba(m, Xv); p_te = r.predict_proba(m, Xe)
        elif arch == "XGBoost":
            m = r.train_xgboost(Xt, yt, Xv, yv)
            p_tr = r.predict_proba(m, Xt); p_va = r.predict_proba(m, Xv); p_te = r.predict_proba(m, Xe)
        elif arch == "LogReg":
            m = r.train_logreg(Xt, yt, Xv, yv)
            p_tr = r.predict_proba(m, Xt); p_va = r.predict_proba(m, Xv); p_te = r.predict_proba(m, Xe)
        else:
            pred_fn, status = r.train_dl(arch, Xt, yt, Xv, yv)
            p_tr = pred_fn(Xt); p_va = pred_fn(Xv); p_te = pred_fn(Xe)
    except Exception as e:
        log(f"    train fail {arch}: {e}")
        return _empty_row(inst, design, fold, arch, horizon, feature_set_name,
                           "FAILED", time.time() - t0)

    tr_auc = r._safe_auc(yt, p_tr)
    va_auc = r._safe_auc(yv, p_va)
    te_auc = r._safe_auc(ye, p_te)
    naive = r._safe_auc(ye, prev_e)
    margin = (te_auc - naive) if (te_auc is not None and naive is not None) else None

    # Shuffle tests
    shuffle_aucs = []
    if arch in ("LightGBM", "XGBoost", "LogReg"):
        for s in r.SHUFFLE_SEEDS:
            rng = np.random.default_rng(s)
            y_sh = yt.copy()
            rng.shuffle(y_sh)
            try:
                if arch == "LightGBM":
                    m2 = r.train_lightgbm(Xt, y_sh, Xv, yv)
                elif arch == "XGBoost":
                    m2 = r.train_xgboost(Xt, y_sh, Xv, yv)
                else:
                    m2 = r.train_logreg(Xt, y_sh, Xv, yv)
                shuffle_aucs.append(r._safe_auc(ye, r.predict_proba(m2, Xe)))
            except Exception:
                shuffle_aucs.append(None)
    elif do_dl_shuffle:
        for s in r.SHUFFLE_SEEDS:
            rng = np.random.default_rng(s)
            y_sh = yt.copy()
            rng.shuffle(y_sh)
            try:
                pf, _ = r.train_dl(arch, Xt, y_sh, Xv, yv)
                shuffle_aucs.append(r._safe_auc(ye, pf(Xe)))
            except Exception:
                shuffle_aucs.append(None)
    else:
        shuffle_aucs = [None] * 5

    valid_sh = [x for x in shuffle_aucs if x is not None]
    sh_mean = float(np.mean(valid_sh)) if valid_sh else None
    sh_std = float(np.std(valid_sh)) if len(valid_sh) > 1 else None

    return {
        "inst": inst, "design": design, "fold": fold,
        "architecture": arch, "horizon": horizon, "feature_set": feature_set_name,
        "train_auc": tr_auc, "val_auc": va_auc, "test_auc_overall": te_auc,
        "naive_auc": naive, "bfree_margin": margin,
        "n_train": int(len(Xt)), "n_val": int(len(Xv)), "n_test": int(len(Xe)),
        "shuffle_auc_seed1000": shuffle_aucs[0],
        "shuffle_auc_seed1001": shuffle_aucs[1],
        "shuffle_auc_seed1002": shuffle_aucs[2],
        "shuffle_auc_seed1003": shuffle_aucs[3],
        "shuffle_auc_seed1004": shuffle_aucs[4],
        "shuffle_mean": sh_mean, "shuffle_std": sh_std,
        "convergence_status": status,
        "elapsed_seconds": round(time.time() - t0, 2),
    }


def _empty_row(inst, design, fold, arch, horizon, fset, status, elapsed):
    cols = ["inst", "design", "fold", "architecture", "horizon", "feature_set",
            "train_auc", "val_auc", "test_auc_overall",
            "naive_auc", "bfree_margin",
            "n_train", "n_val", "n_test",
            "shuffle_auc_seed1000", "shuffle_auc_seed1001", "shuffle_auc_seed1002",
            "shuffle_auc_seed1003", "shuffle_auc_seed1004",
            "shuffle_mean", "shuffle_std",
            "convergence_status", "elapsed_seconds"]
    base = {c: None for c in cols}
    base.update({"inst": inst, "design": design, "fold": fold,
                  "architecture": arch, "horizon": horizon, "feature_set": fset,
                  "convergence_status": status,
                  "elapsed_seconds": round(elapsed, 2)})
    return base


# ---------- main per-instrument workflow ----------
def csv_columns() -> list[str]:
    return ["inst", "design", "fold", "architecture", "horizon", "feature_set",
            "train_auc", "val_auc", "test_auc_overall",
            "naive_auc", "bfree_margin",
            "n_train", "n_val", "n_test",
            "shuffle_auc_seed1000", "shuffle_auc_seed1001", "shuffle_auc_seed1002",
            "shuffle_auc_seed1003", "shuffle_auc_seed1004",
            "shuffle_mean", "shuffle_std",
            "convergence_status", "elapsed_seconds"]


def append_row(out_csv: Path, row: dict) -> None:
    new_file = not out_csv.exists()
    with out_csv.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=csv_columns())
        if new_file:
            w.writeheader()
        w.writerow(row)


def existing_done(out_csv: Path) -> set:
    """Return set of (design, fold, arch, horizon, fset) tuples already in out_csv."""
    if not out_csv.exists():
        return set()
    df = pd.read_csv(out_csv)
    df["fold"] = df["fold"].fillna(-1).astype(int)
    return set(zip(df["design"], df["fold"], df["architecture"],
                    df["horizon"], df["feature_set"]))


def build_pooled_features(inst: str) -> tuple[pd.DataFrame, list[str], list[str]]:
    """Load + tag + feature-build for one instrument. Returns (feat_df, full_features, bfree_features)."""
    log(f"loading snapshots for {inst}...")
    snap = r.load_snapshots(inst)
    log(f"  loaded {len(snap):,} snapshot rows")

    # Apply bucket assignment (snap has 'timestamp' column from load_snapshots)
    log(f"assigning buckets...")
    tagged = snap.rename(columns={"timestamp": "ts_event"}).copy()
    tagged = assign_buckets(tagged, inst.upper(), ts_col="ts_event")
    tagged = tagged.rename(columns={"ts_event": "timestamp"})
    # Filter to in_full_session=True (drop rows in maintenance breaks etc.)
    # Sort by timestamp + reset index so that downstream feature builders
    # (which reset_index internally) produce a row order that matches our
    # bucket_dummies.
    tagged = (tagged[tagged["in_full_session"]]
              .sort_values("timestamp")
              .reset_index(drop=True)
              .copy())
    log(f"  in-session rows: {len(tagged):,}")
    log(f"  bucket distribution: {dict(tagged['bucket'].value_counts())}")

    # One-hot encode bucket (drop one for collinearity).
    # Index will be 0..N-1 to match what build_snapshot_features produces.
    log(f"one-hot encoding bucket...")
    bucket_dummies = pd.get_dummies(tagged["bucket"], prefix="bkt", drop_first=True)
    bucket_dummies = bucket_dummies.reset_index(drop=True)
    bucket_cols = list(bucket_dummies.columns)
    log(f"  bucket dummy columns: {bucket_cols}")

    # Load trades + build snapshot features
    log(f"loading trades...")
    trades = r.load_trades(inst)
    log(f"  loaded {len(trades):,} trades" if trades is not None else "  no trades")
    log(f"building snapshot features...")
    feat = r.build_snapshot_features(tagged.drop(columns=["bucket", "in_full_session"]), inst)
    log(f"adding trade features...")
    feat = r.add_trade_features(feat, trades)
    del trades; gc.collect()

    # Both feat and bucket_dummies are now indexed 0..N-1 in the same order
    # (tagged was pre-sorted; build_snapshot_features sort+reset preserves
    # that same order).
    assert len(feat) == len(bucket_dummies), \
        f"row mismatch: feat={len(feat)} bucket_dummies={len(bucket_dummies)}"
    feat = pd.concat([feat, bucket_dummies], axis=1)
    log(f"  feature df shape: {feat.shape}")

    # MEMORY OPTIMIZATION: cast BEFORE apply_causal_lag (which copies via
    # shift). Float64 -> float32 halves memory; bucket dummies bool/int64
    # -> int8. Pooled feat_df is ~19M rows so the savings (from ~9 GB to
    # ~4.5 GB) are critical to avoid OOM during apply_causal_lag and the
    # subsequent sub = target_df[valid].copy() in run_one_pooled.
    log(f"casting feature dtypes to float32 / int8 for memory...")
    pre_mb = feat.memory_usage(deep=True).sum() / (1024**2)
    for c in feat.columns:
        if c in ("timestamp", "mid_price"):
            continue
        if c in bucket_cols:
            feat[c] = feat[c].astype("int8")
        elif feat[c].dtype == "float64":
            feat[c] = feat[c].astype("float32")
    post_mb = feat.memory_usage(deep=True).sum() / (1024**2)
    log(f"  feat memory: {pre_mb:.0f} MB -> {post_mb:.0f} MB")

    # Apply causal lag to ALL features including bucket dummies (now small)
    full_features = r.FULL_FEATURES + bucket_cols
    log(f"applying causal lag to {len(full_features)} features...")
    feat = r.apply_causal_lag(feat, full_features)

    bfree_features = r.BFREE_FEATURES + bucket_cols

    return feat, full_features, bfree_features


def run_design_AB(inst: str, design: str, feat: pd.DataFrame, fset_map: dict,
                  out_csv: Path, done: set, total_remaining: list[int],
                  total_for_inst: int) -> None:
    log(f"==== {inst.upper()} Design {design} (single split) ====")
    df_dates = feat["timestamp"].dt.tz_convert(r.NY_TZ).dt.date.astype(str)
    train_mask, val_mask, test_mask = design_AB_split(df_dates, design)
    log(f"  train: {int(train_mask.sum()):,}  val: {int(val_mask.sum()):,}  test: {int(test_mask.sum()):,}")
    cell_results = []
    for arch, horizon, fset in product(r.ARCHITECTURES, r.HORIZONS, list(r.FEATURE_SETS)):
        key = (design, -1, arch, horizon, fset)
        if key in done:
            continue
        log(f"  [{inst} {design}] {arch} h{horizon} {fset}...")
        row = run_one_pooled(inst, feat, fset_map[fset],
                              train_mask, val_mask, test_mask,
                              arch, horizon, fset, design, None)
        append_row(out_csv, row)
        cell_results.append(row)
        ta = row.get("test_auc_overall"); na = row.get("naive_auc"); ma = row.get("bfree_margin")
        log(f"    -> test_auc={ta} naive={na} margin={ma} elapsed={row['elapsed_seconds']}s")
        total_remaining[0] -= 1
        log(f"    progress: {total_for_inst-total_remaining[0]}/{total_for_inst}")

    valid = [c for c in cell_results if c.get("bfree_margin") is not None]
    if valid:
        best = max(valid, key=lambda c: c["bfree_margin"])
        log(f"[POOLED] {inst.upper()} Design {design}: {len(valid)} runs complete, "
            f"best margin: +{best['bfree_margin']:.4f} ({best['architecture']} h{best['horizon']} {best['feature_set']})  "
            f"edge_over_chance: +{best['test_auc_overall']-0.5:.4f}")


def run_design_C(inst: str, feat: pd.DataFrame, fset_map: dict, out_csv: Path,
                 done: set, total_remaining: list[int], total_for_inst: int) -> None:
    log(f"==== {inst.upper()} Design C (8 walk-forward folds) ====")
    df_dates = feat["timestamp"].dt.tz_convert(r.NY_TZ).dt.date.astype(str)
    folds = design_C_folds()
    for fold_idx, fold_spec in enumerate(folds, start=1):
        train_mask, val_mask, test_mask = design_C_fold_split(df_dates, fold_spec)
        log(f"  --- fold {fold_idx}/8: train_end={fold_spec['train_end']} test={fold_spec['test_start']}..{fold_spec['test_end']} "
            f"(n_train={int(train_mask.sum()):,} n_val={int(val_mask.sum()):,} n_test={int(test_mask.sum()):,}) ---")
        cell_results = []
        for arch, horizon, fset in product(r.ARCHITECTURES, r.HORIZONS, list(r.FEATURE_SETS)):
            key = ("C", fold_idx, arch, horizon, fset)
            if key in done:
                continue
            row = run_one_pooled(inst, feat, fset_map[fset],
                                  train_mask, val_mask, test_mask,
                                  arch, horizon, fset, "C", fold_idx)
            append_row(out_csv, row)
            cell_results.append(row)
            total_remaining[0] -= 1
        if cell_results:
            valid = [c for c in cell_results if c.get("bfree_margin") is not None]
            if valid:
                best = max(valid, key=lambda c: c["bfree_margin"])
                log(f"  fold {fold_idx} done: best margin +{best['bfree_margin']:.4f} "
                    f"({best['architecture']} h{best['horizon']} {best['feature_set']})  "
                    f"edge=+{best['test_auc_overall']-0.5:.4f}")
        log(f"    cumulative progress: {total_for_inst-total_remaining[0]}/{total_for_inst}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--inst", required=True, help="lowercase inst, e.g. es")
    ap.add_argument("--pc", default="PC1")
    ap.add_argument("--designs", default="A,B,C", help="comma-sep subset of A,B,C")
    args = ap.parse_args()
    inst = args.inst.lower()
    designs = args.designs.split(",")

    sys.stdout.reconfigure(encoding="utf-8")
    out_csv = OUT_DIR / f"a7_results_{args.pc}_{inst}.csv"
    log(f"A7 pooled runner: inst={inst} pc={args.pc} designs={designs} -> {out_csv.name}")

    done = existing_done(out_csv)
    log(f"  resume: {len(done)} runs already in output")

    feat, full_features, bfree_features = build_pooled_features(inst)
    fset_map = {"Full": full_features, "BFree": bfree_features}

    n_AB = sum(1 for d in designs if d in ("A", "B")) * 48
    n_C = (8 * 48) if "C" in designs else 0
    total_for_inst = n_AB + n_C - len(done)
    if total_for_inst < 0: total_for_inst = 0
    log(f"  total runs to do: {total_for_inst}  (n_AB={n_AB}, n_C={n_C}, already_done={len(done)})")
    total_remaining = [total_for_inst]

    t0 = time.time()
    for design in designs:
        if design in ("A", "B"):
            run_design_AB(inst, design, feat, fset_map, out_csv, done,
                           total_remaining, total_for_inst)
        elif design == "C":
            run_design_C(inst, feat, fset_map, out_csv, done,
                          total_remaining, total_for_inst)

    elapsed = (time.time() - t0) / 3600
    log(f"INST {inst.upper()} COMPLETE in {elapsed:.1f}h")
    return 0


if __name__ == "__main__":
    sys.exit(main())
