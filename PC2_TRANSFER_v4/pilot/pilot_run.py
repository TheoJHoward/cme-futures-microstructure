"""PC2 verification pilot (ES morning bucket, BFree snapshot subset).

Self-contained script: reads data from relative paths, writes results to
pilot_results.json next to this file. Run from PC2_TRANSFER_v4/pilot/.

Goal: produce a deterministic ML-training fingerprint. When PC2 runs the
same script with the same data, its pilot_results.json must match PC1's
pilot_results_pc1.json to 4+ decimal places on AUCs and be byte-identical
on predictions. If not, the environment is mis-matched and A4 should not
proceed.

Scope notes (documented for transparency; this is NOT the full A4):
  - Instrument:    ES
  - Bucket:        morning (10:00 - 12:00 America/New_York)
  - Feature set:   "BFree snapshot subset" -- a deterministic subset of
                   BFree that uses only snapshot-derived columns. Trades
                   and MBO aggregates are NOT used in the pilot to keep
                   it fully deterministic and independent of feature
                   pipeline complexity. The actual A4 BFree feature set
                   includes additional features from trades / MBO; those
                   are computed by the full A4 ML pipeline, not here.
  - Holdout:       Design A (6 blocks from holdout_specifications.json).
                   Test = rows on block days; Train = rows NOT on block
                   days AND NOT on the 5-day embargo_after days.
  - Mask:          spread <= 0  ->  spread feature set to NaN (H4 mask)
  - Target:        y = 1 if mid_price 30 seconds later > mid_price now
                       0 if lower; rows with tie or no future row dropped
  - Model:         LightGBM, n_estimators=500, learning_rate=0.05,
                   num_leaves=63, subsample=0.8, min_child_samples=50,
                   reg_lambda=1.0, random_state=42, n_jobs=1 (for
                   deterministic ordering across machines).
"""
from __future__ import annotations

import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PROC_ES = ROOT / "processed" / "es" / "v4_morning_chunk"
HOLDOUT_JSON = ROOT / "MASTER_FINDINGS" / "v4" / "holdout_specifications.json"
SCRIPTS_V4 = ROOT / "scripts" / "v4"
OUT_JSON = HERE / "pilot_results.json"

sys.path.insert(0, str(SCRIPTS_V4))
from bucket_assigner import assign_buckets  # noqa: E402

MONTHS = [f"2025-{m:02d}" for m in range(1, 13)]
NY_TZ = "America/New_York"
ES_TICK = 0.25

FEATURE_COLS = [
    "spread_ticks",
    "bid_size_1", "ask_size_1", "l1_imbalance",
    "minutes_since_open",
    "total_bid_depth", "total_ask_depth", "depth_imbalance",
    "book_slope_bid", "book_slope_ask",
    "depth_change_1s", "depth_change_5s", "depth_change_30s",
    "depth_pctile_60s", "depth_pctile_300s",
]


def log(msg: str) -> None:
    ts = time.strftime("%H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


def load_all_months() -> pd.DataFrame:
    dfs = []
    for m in MONTHS:
        p = PROC_ES / f"es_snapshots_{m}.parquet"
        if not p.exists():
            log(f"  MISSING {p.name} -- skipping")
            continue
        df = pq.read_table(str(p)).to_pandas()
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
        dfs.append(df)
        log(f"  loaded {p.name}: {len(df):,} rows")
    snap = pd.concat(dfs, ignore_index=True).sort_values("timestamp").reset_index(drop=True)
    return snap


def filter_morning_bucket(snap: pd.DataFrame) -> pd.DataFrame:
    """Apply ES 10:00-12:00 NY 'morning' bucket using bucket_assigner."""
    df = snap.rename(columns={"timestamp": "ts_event"}).copy()
    tagged = assign_buckets(df, "ES", ts_col="ts_event")
    mask = tagged["bucket"] == "morning"
    out = tagged[mask].drop(columns=["bucket", "in_full_session"]).copy()
    out = out.rename(columns={"ts_event": "timestamp"})
    return out.reset_index(drop=True)


def build_features(snap: pd.DataFrame) -> pd.DataFrame:
    """Snapshot-derived BFree subset. Deterministic per-row functions plus
    rolling windows with fixed periods; no randomness."""
    df = snap.sort_values("timestamp").reset_index(drop=True).copy()

    # H4 negative-spread mask
    bad_spread = df["spread"] <= 0
    df.loc[bad_spread, "spread"] = np.nan

    df["spread_ticks"] = df["spread"] / ES_TICK

    bid_ask_sum = (df["bid_size_1"] + df["ask_size_1"]).replace(0, np.nan)
    df["l1_imbalance"] = (df["bid_size_1"] - df["ask_size_1"]) / bid_ask_sum

    ts_ny = df["timestamp"].dt.tz_convert(NY_TZ)
    df["minutes_since_open"] = (ts_ny.dt.hour - 10) * 60 + ts_ny.dt.minute

    bid_cols = [f"bid_size_{i}" for i in range(1, 6)]
    ask_cols = [f"ask_size_{i}" for i in range(1, 6)]
    df["total_bid_depth"] = df[bid_cols].sum(axis=1)
    df["total_ask_depth"] = df[ask_cols].sum(axis=1)
    tot = (df["total_bid_depth"] + df["total_ask_depth"]).replace(0, np.nan)
    df["depth_imbalance"] = (df["total_bid_depth"] - df["total_ask_depth"]) / tot

    # Book slope: OLS slope of size vs (L_i - L_1) tick-distance, per side
    def compute_slope(side: str) -> pd.Series:
        prices = df[[f"{side}_price_{i}" for i in range(1, 6)]].to_numpy()
        sizes = df[[f"{side}_size_{i}" for i in range(1, 6)]].to_numpy()
        top = prices[:, :1]
        dist = np.abs(prices - top) / ES_TICK
        # linear-regression slope where x=dist, y=size (mean-centered)
        xm = dist.mean(axis=1, keepdims=True)
        ym = sizes.mean(axis=1, keepdims=True)
        num = ((dist - xm) * (sizes - ym)).sum(axis=1)
        den = ((dist - xm) ** 2).sum(axis=1)
        den = np.where(den == 0, np.nan, den)
        return pd.Series(num / den, index=df.index)

    df["book_slope_bid"] = compute_slope("bid")
    df["book_slope_ask"] = compute_slope("ask")

    df["depth_change_1s"] = (df["total_bid_depth"] + df["total_ask_depth"]).diff(1)
    df["depth_change_5s"] = (df["total_bid_depth"] + df["total_ask_depth"]).diff(5)
    df["depth_change_30s"] = (df["total_bid_depth"] + df["total_ask_depth"]).diff(30)

    total_depth = df["total_bid_depth"] + df["total_ask_depth"]
    df["depth_pctile_60s"] = total_depth.rolling(60, min_periods=10).rank(pct=True)
    df["depth_pctile_300s"] = total_depth.rolling(300, min_periods=60).rank(pct=True)

    # Target: mid at t+30s
    mid = df["mid_price"].replace(0, np.nan)
    df["mid_future_30s"] = mid.shift(-30)
    df["y"] = (df["mid_future_30s"] > mid).astype(np.int8)
    tie = df["mid_future_30s"] == mid
    df.loc[tie, "y"] = -1  # drop ties
    df["date_ny"] = ts_ny.dt.date.astype(str)

    return df


def load_holdout_days() -> tuple[set[str], set[str]]:
    spec = json.loads(Path(HOLDOUT_JSON).read_text())
    test_days = set()
    embargo_days = set()
    for b in spec["design_A"]["blocks"]:
        test_days.update(b["block_days"])
        embargo_days.update(b.get("embargo_after", []))
        embargo_days.update(b.get("embargo_before", []))
    return test_days, embargo_days


def split_and_train(feat_df: pd.DataFrame) -> dict:
    import lightgbm as lgb
    from sklearn.metrics import roc_auc_score

    test_days, embargo_days = load_holdout_days()
    log(f"  holdout test days: {len(test_days)} | embargo days: {len(embargo_days)}")

    df = feat_df[feat_df["y"].isin([0, 1])].copy()
    df["is_test"] = df["date_ny"].isin(test_days)
    df["is_embargo"] = df["date_ny"].isin(embargo_days)
    df["is_train"] = ~df["is_test"] & ~df["is_embargo"]

    X_cols = FEATURE_COLS
    train_mask = df["is_train"]
    test_mask = df["is_test"]

    # Within-train val split: last 20% of train rows by time for stable val
    train_df = df[train_mask].copy()
    n_train = len(train_df)
    n_val = max(1, int(n_train * 0.2))
    val_df = train_df.iloc[n_train - n_val:]
    train_df = train_df.iloc[:n_train - n_val]

    test_df = df[test_mask].copy()
    log(f"  train rows: {len(train_df):,}   val rows: {len(val_df):,}   test rows: {len(test_df):,}")

    X_tr = train_df[X_cols].to_numpy(dtype=np.float32)
    y_tr = train_df["y"].to_numpy(dtype=np.int32)
    X_va = val_df[X_cols].to_numpy(dtype=np.float32)
    y_va = val_df["y"].to_numpy(dtype=np.int32)
    X_te = test_df[X_cols].to_numpy(dtype=np.float32)
    y_te = test_df["y"].to_numpy(dtype=np.int32)

    model = lgb.LGBMClassifier(
        n_estimators=500,
        learning_rate=0.05,
        num_leaves=63,
        subsample=0.8,
        min_child_samples=50,
        reg_lambda=1.0,
        random_state=42,
        n_jobs=1,
        deterministic=True,
        verbose=-1,
    )
    t0 = time.time()
    model.fit(X_tr, y_tr, eval_set=[(X_va, y_va)])
    train_time = time.time() - t0

    p_tr = model.predict_proba(X_tr)[:, 1]
    p_va = model.predict_proba(X_va)[:, 1]
    p_te = model.predict_proba(X_te)[:, 1]

    train_auc = roc_auc_score(y_tr, p_tr)
    val_auc = roc_auc_score(y_va, p_va)
    test_auc = roc_auc_score(y_te, p_te) if len(set(y_te)) > 1 else float("nan")

    # Per-holdout-block AUCs
    per_block = {}
    spec = json.loads(Path(HOLDOUT_JSON).read_text())
    for b in spec["design_A"]["blocks"]:
        bname = f"{b['month']}_{b['half']}"
        bdays = set(b["block_days"])
        bmask = test_df["date_ny"].isin(bdays)
        sub_y = y_te[bmask.to_numpy()]
        sub_p = p_te[bmask.to_numpy()]
        auc = roc_auc_score(sub_y, sub_p) if len(set(sub_y)) > 1 and len(sub_y) > 10 else None
        per_block[bname] = {"n_rows": int(bmask.sum()),
                            "auc": (round(auc, 6) if auc is not None else None)}

    # Top 20 feature importances
    imps = model.feature_importances_
    order = np.argsort(imps)[::-1]
    top20 = [{"feature": X_cols[i], "importance": int(imps[i])} for i in order[:20]]

    # First 1000 test predictions (for byte-level verify)
    first_1000_pred = [round(float(x), 10) for x in p_te[:1000]]

    return {
        "train_auc": round(float(train_auc), 6),
        "val_auc": round(float(val_auc), 6),
        "test_auc": (round(float(test_auc), 6) if test_auc == test_auc else None),
        "per_holdout_block_auc": per_block,
        "n_train": int(len(train_df)),
        "n_val": int(len(val_df)),
        "n_test": int(len(test_df)),
        "top20_features": top20,
        "first_1000_test_predictions": first_1000_pred,
        "train_fit_seconds": round(train_time, 2),
        "lightgbm_best_iteration": int(getattr(model, "best_iteration_", 0) or 0),
    }


def env_info() -> dict:
    import lightgbm
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "node": platform.node(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "pyarrow": pq.__version__ if hasattr(pq, "__version__") else "unknown",
        "lightgbm": lightgbm.__version__,
    }


def main() -> int:
    log("Pilot start")
    log(f"  data root:     {PROC_ES}")
    log(f"  holdout spec:  {HOLDOUT_JSON}")
    log(f"  output file:   {OUT_JSON}")

    t0 = time.time()
    snap = load_all_months()
    log(f"  total loaded rows: {len(snap):,}")

    morn = filter_morning_bucket(snap)
    log(f"  morning bucket rows: {len(morn):,}")
    del snap

    feats = build_features(morn)
    log(f"  feature rows: {len(feats):,}")

    res = split_and_train(feats)

    out = {
        "schema_version": "pc2-pilot-v1",
        "generated_utc": pd.Timestamp.utcnow().isoformat(),
        "env": env_info(),
        "pilot_config": {
            "inst": "ES",
            "bucket": "morning",
            "feature_set": "BFree_snapshot_subset",
            "n_features": len(FEATURE_COLS),
            "features": FEATURE_COLS,
            "holdout_design": "A",
            "target": "mid_up_30s",
            "model": "lightgbm",
            "hyperparams": {
                "n_estimators": 500, "learning_rate": 0.05,
                "num_leaves": 63, "subsample": 0.8,
                "min_child_samples": 50, "reg_lambda": 1.0,
                "random_state": 42, "n_jobs": 1, "deterministic": True,
            },
        },
        "results": res,
        "total_elapsed_seconds": round(time.time() - t0, 2),
    }
    OUT_JSON.write_text(json.dumps(out, indent=2))
    log(f"Pilot complete in {out['total_elapsed_seconds']}s -> {OUT_JSON.name}")
    log(f"  train_auc = {res['train_auc']}")
    log(f"  val_auc   = {res['val_auc']}")
    log(f"  test_auc  = {res['test_auc']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
