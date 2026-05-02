"""A12: Academic signal replication per bucket — OFI, VPIN, OFA, DAR vs ML.

For each of the 46 cells:
  - Compute OFI (Order Flow Imbalance, Cont/Kukanov/Stoikov 2014)
    at top-of-book and 5-level, with rolling 10/30/60s sums.
  - Compute VPIN (Easley/Lopez-de-Prado/O'Hara 2012) on tick-classified
    trades, bucket size = 1% mean daily volume, N=50 rolling.
  - Compute OFA (signed-flow autocorrelation at 1/5/10/30s lags).
  - Compute DAR (Depth Asymmetry Ratio at top of book).
  - Train a simple LogReg with 4 features (OFI_10s, VPIN, OFA_5s, DAR)
    on the same Design A split as A4, get simple_edge.
  - Compare simple_edge to ML edge_median (master_findings_v4.csv).

Outputs:
  - results/final/a12_academic_signals.csv  (46 x signal metrics)
  - results/final/a12_signals_vs_ml.csv     (46 x simple_edge vs ml_edge)
  - results/final/a12_session_variation.csv (signal strength by session)
  - results/final/a12_summary.txt

CLI: python a12_academic_signals.py [--cells inst:bucket,...] [--resume]
     If --cells omitted, runs all 46 cells.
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
from scipy import stats

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "v4"))

import a4_runner as r  # noqa: E402
from bucket_assigner import assign_buckets  # noqa: E402

OUT_DIR = ROOT / "results" / "final"
OUT_DIR.mkdir(parents=True, exist_ok=True)
SIGNALS_CSV = OUT_DIR / "a12_academic_signals.csv"

K_ALGO = {"zc", "zs"}
OVERNIGHT_BUCKETS = {"asia_overnight", "europe_overnight", "overnight"}
RTH_BUCKETS = {"open", "morning", "midday", "afternoon", "afternoon_close"}


def log(m: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def session_type(b: str) -> str:
    if b in OVERNIGHT_BUCKETS:
        return "OVERNIGHT"
    if b in RTH_BUCKETS:
        return "RTH"
    return "FULL_SESSION"


# ---------------- signal computation ----------------

def compute_ofi_columns(snap: pd.DataFrame, n_levels: int = 5) -> pd.DataFrame:
    """Add OFI columns to snapshot frame (sorted by timestamp)."""
    df = snap.copy()
    # 1-level OFI
    bid_dp = df["bid_price_1"].diff()
    ask_dp = df["ask_price_1"].diff()
    bid_ds = df["bid_size_1"].diff()
    ask_ds = df["ask_size_1"].diff()
    bid_part = np.where(bid_dp > 0, df["bid_size_1"],
                          np.where(bid_dp < 0, -df["bid_size_1"].shift(1), bid_ds))
    ask_part = np.where(ask_dp < 0, df["ask_size_1"],
                          np.where(ask_dp > 0, -df["ask_size_1"].shift(1), ask_ds))
    df["ofi_1"] = bid_part - ask_part

    # 5-level OFI (sum of OFI_l for l=1..5)
    ofi_multi = df["ofi_1"].copy()
    for L in range(2, n_levels + 1):
        bp = df[f"bid_price_{L}"].diff()
        ap = df[f"ask_price_{L}"].diff()
        bs = df[f"bid_size_{L}"].diff()
        as_ = df[f"ask_size_{L}"].diff()
        b = np.where(bp > 0, df[f"bid_size_{L}"],
                       np.where(bp < 0, -df[f"bid_size_{L}"].shift(1), bs))
        a = np.where(ap < 0, df[f"ask_size_{L}"],
                       np.where(ap > 0, -df[f"ask_size_{L}"].shift(1), as_))
        ofi_multi = ofi_multi + (b - a)
    df["ofi_5"] = ofi_multi

    # rolling sums (snapshot index ~1s steps; use raw row count windows)
    for w in [10, 30, 60]:
        df[f"ofi_{w}s"] = df["ofi_5"].rolling(w, min_periods=1).sum()
    return df


def compute_dar(snap: pd.DataFrame) -> pd.DataFrame:
    df = snap.copy()
    bid = df["bid_size_1"]
    ask = df["ask_size_1"]
    tot = (bid + ask).replace(0, np.nan)
    df["dar"] = (bid - ask) / tot
    return df


def compute_vpin_per_snapshot(trades: pd.DataFrame | None,
                                snap_ts: pd.Series,
                                bucket_size: float, N_window: int = 50) -> pd.Series:
    """Tick-rule classify trades, group into volume buckets, compute
    rolling VPIN, broadcast to snapshot timestamps via merge_asof."""
    if trades is None or trades.empty or bucket_size <= 0:
        return pd.Series(np.nan, index=range(len(snap_ts)))
    tr = trades[["ts_event", "price", "size"]].sort_values("ts_event").reset_index(drop=True)
    dp = tr["price"].diff()
    sign = np.where(dp > 0, 1.0, np.where(dp < 0, -1.0, np.nan))
    sign = pd.Series(sign).ffill().fillna(0).to_numpy()
    tr["buy_sz"] = np.where(sign > 0, tr["size"], 0)
    tr["sell_sz"] = np.where(sign < 0, tr["size"], 0)

    # cumulative volume
    tr["cum_vol"] = tr["size"].cumsum()
    tr["bucket_idx"] = (tr["cum_vol"] // bucket_size).astype("int64")

    grp = tr.groupby("bucket_idx").agg(
        ts_end=("ts_event", "last"),
        v_buy=("buy_sz", "sum"),
        v_sell=("sell_sz", "sum"),
    ).reset_index()
    grp["abs_imb"] = (grp["v_buy"] - grp["v_sell"]).abs()
    grp["vpin_raw"] = grp["abs_imb"] / (grp["v_buy"] + grp["v_sell"]).replace(0, np.nan)
    grp["vpin"] = grp["vpin_raw"].rolling(N_window, min_periods=5).mean()

    # asof-merge VPIN onto snapshot timestamps
    snap_df = pd.DataFrame({"ts_event": pd.to_datetime(snap_ts.values, utc=True)})
    snap_df = snap_df.sort_values("ts_event").reset_index()
    grp_sorted = grp[["ts_end", "vpin"]].sort_values("ts_end")
    merged = pd.merge_asof(snap_df, grp_sorted,
                              left_on="ts_event", right_on="ts_end", direction="backward")
    out = pd.Series(np.nan, index=range(len(snap_ts)))
    out.iloc[merged["index"].values] = merged["vpin"].values
    return out


def compute_ofa_lagged(trades: pd.DataFrame | None,
                          snap_ts: pd.Series, lags: list[int]) -> dict:
    """Compute order-flow autocorrelation at given lags (in seconds).
    Returns {lag: autocorr_value} computed on per-second signed flow."""
    if trades is None or trades.empty:
        return {L: float("nan") for L in lags}
    tr = trades[["ts_event", "size", "is_buy_aggressor"]].copy()
    tr["sec"] = tr["ts_event"].dt.floor("1s")
    tr["signed"] = np.where(tr["is_buy_aggressor"].astype(bool), tr["size"], -tr["size"])
    flow = tr.groupby("sec")["signed"].sum().sort_index()
    # restrict to bucket window (use snap_ts range)
    if len(snap_ts):
        t_min = pd.to_datetime(snap_ts.min(), utc=True)
        t_max = pd.to_datetime(snap_ts.max(), utc=True)
        flow = flow.loc[(flow.index >= t_min) & (flow.index <= t_max)]
    if len(flow) < 100:
        return {L: float("nan") for L in lags}
    # ensure 1s contiguous index
    full_idx = pd.date_range(flow.index.min(), flow.index.max(), freq="1s", tz="UTC")
    flow = flow.reindex(full_idx, fill_value=0)
    out: dict = {}
    for L in lags:
        if L >= len(flow):
            out[L] = float("nan")
            continue
        out[L] = float(flow.autocorr(lag=L))
    return out


def compute_ofa_lagged_signed(trades: pd.DataFrame | None,
                                 snap_ts: pd.Series, lags: list[int]) -> tuple[dict, pd.Series]:
    """Same as compute_ofa_lagged but also returns per-second signed flow
    as a snapshot-aligned series for use as a model feature."""
    if trades is None or trades.empty:
        empty = pd.Series(np.nan, index=range(len(snap_ts)))
        return {L: float("nan") for L in lags}, empty
    tr = trades[["ts_event", "size", "is_buy_aggressor"]].copy()
    tr["sec"] = tr["ts_event"].dt.floor("1s")
    tr["signed"] = np.where(tr["is_buy_aggressor"].astype(bool), tr["size"], -tr["size"])
    flow = tr.groupby("sec")["signed"].sum().sort_index()
    if len(snap_ts):
        t_min = pd.to_datetime(snap_ts.min(), utc=True)
        t_max = pd.to_datetime(snap_ts.max(), utc=True)
        flow = flow.loc[(flow.index >= t_min) & (flow.index <= t_max)]
    if len(flow) < 100:
        empty = pd.Series(np.nan, index=range(len(snap_ts)))
        return {L: float("nan") for L in lags}, empty
    full_idx = pd.date_range(flow.index.min(), flow.index.max(), freq="1s", tz="UTC")
    flow_full = flow.reindex(full_idx, fill_value=0)
    out: dict = {}
    for L in lags:
        if L >= len(flow_full):
            out[L] = float("nan")
        else:
            out[L] = float(flow_full.autocorr(lag=L))
    # broadcast to snapshots: 5s rolling sum of signed flow at snapshot ts
    flow_5s = flow_full.rolling(5, min_periods=1).sum()
    snap_df = pd.DataFrame({"ts_event": pd.to_datetime(snap_ts.values, utc=True)})
    snap_df = snap_df.sort_values("ts_event").reset_index()
    flow_df = pd.DataFrame({"ts_event": flow_5s.index, "flow_5s": flow_5s.values}).sort_values("ts_event")
    merged = pd.merge_asof(snap_df, flow_df, on="ts_event", direction="backward")
    aligned = pd.Series(np.nan, index=range(len(snap_ts)))
    aligned.iloc[merged["index"].values] = merged["flow_5s"].values
    return out, aligned


# ---------------- per-cell pipeline ----------------

def process_cell(inst: str, bucket: str, snap: pd.DataFrame,
                   trades: pd.DataFrame | None) -> dict:
    """Compute all signals + run simple LR for one cell. Returns row dict."""
    log(f"  [{inst}/{bucket}] filter snap...")
    filt = r.filter_to_bucket(snap, inst, bucket)
    n_rows = len(filt)
    log(f"    {n_rows:,} rows after bucket filter")
    if n_rows < 1000:
        return {"inst": inst, "bucket": bucket, "n_rows": n_rows, "_skip": True}

    # Build canonical features (for mid_price, target, split alignment)
    log(f"    build snapshot features...")
    feat = r.build_snapshot_features(filt, inst)
    feat = r.add_trade_features(feat, trades)

    # Compute academic signals (no causal lag yet)
    log(f"    compute OFI...")
    feat = compute_ofi_columns(feat, n_levels=5)
    log(f"    compute DAR...")
    feat = compute_dar(feat)
    log(f"    compute VPIN...")
    # bucket size: 1% of total trade volume in this filtered window
    if trades is not None and len(trades) > 0:
        # estimate mean daily volume from trades inside snapshot window
        if len(filt) > 0:
            t_min = filt["timestamp"].min()
            t_max = filt["timestamp"].max()
            tr_in = trades[(trades["ts_event"] >= t_min) & (trades["ts_event"] <= t_max)]
            n_days = max(1, (t_max - t_min).days + 1)
            daily_vol = tr_in["size"].sum() / max(1, n_days)
            bucket_size = max(1.0, daily_vol * 0.01)
        else:
            bucket_size = -1.0
        vpin = compute_vpin_per_snapshot(trades, feat["timestamp"], bucket_size, N_window=50)
    else:
        vpin = pd.Series(np.nan, index=range(len(feat)))
    feat["vpin"] = vpin.values

    log(f"    compute OFA...")
    ofa, flow_5s = compute_ofa_lagged_signed(trades, feat["timestamp"], lags=[1, 5, 10, 30])
    feat["flow_5s"] = flow_5s.values

    # Predictive correlations (causal-lag the signal, vs forward 5s mid return)
    mid = feat["mid_price"]
    fwd_5s = mid.pct_change(5).shift(-5)  # return over t to t+5

    def corr(sig_name: str) -> float:
        sig = feat[sig_name].shift(1)  # causal
        m = np.isfinite(sig) & np.isfinite(fwd_5s)
        if m.sum() < 100:
            return float("nan")
        try:
            rho, _ = stats.spearmanr(sig[m], fwd_5s[m])
            return float(rho)
        except Exception:
            return float("nan")

    ofi_1l_corr = corr("ofi_1")
    ofi_5l_corr = corr("ofi_5")
    ofi_pred_corr = corr("ofi_10s")
    dar_corr = corr("dar")
    vpin_corr = corr("vpin")
    # for VPIN, also compute correlation with absolute return (volatility)
    abs_fwd = fwd_5s.abs()
    sig = feat["vpin"].shift(1)
    m = np.isfinite(sig) & np.isfinite(abs_fwd)
    vpin_vol_corr = (float(stats.spearmanr(sig[m], abs_fwd[m])[0])
                       if m.sum() >= 100 else float("nan"))

    # ---- Simple LR model ----
    log(f"    train simple LR (4 features: ofi_10s, vpin, flow_5s, dar)...")
    sig_cols = ["ofi_10s", "vpin", "flow_5s", "dar"]
    # apply causal lag to signal cols only
    for c in sig_cols:
        feat[c] = feat[c].shift(1)
    # build target with horizon=5 (canonical)
    target_df = r.build_target(feat, 5)
    valid = target_df["y"].isin([0, 1]) & target_df[sig_cols].notna().any(axis=1)
    sub = target_df[valid].copy()
    if len(sub) < 200:
        simple_auc = float("nan"); simple_edge = float("nan")
        n_train = 0; n_test = 0
    else:
        train_mask, val_mask, test_mask, _ = r.design_a_split(feat)
        tm = train_mask.loc[sub.index]
        vm = val_mask.loc[sub.index]
        em = test_mask.loc[sub.index]
        try:
            Xt, yt, _ = r._prep_xy(sub[tm], sig_cols)
            Xv, yv, _ = r._prep_xy(sub[vm], sig_cols)
            Xe, ye, _ = r._prep_xy(sub[em], sig_cols)
            from sklearn.impute import SimpleImputer
            imp = SimpleImputer(strategy="median")
            Xt = imp.fit_transform(Xt) if len(Xt) else Xt
            Xv = imp.transform(Xv) if len(Xv) else Xv
            Xe = imp.transform(Xe) if len(Xe) else Xe
            n_train = len(Xt); n_test = len(Xe)
            if min(len(Xt), len(Xv), len(Xe)) < 50:
                simple_auc = float("nan"); simple_edge = float("nan")
            else:
                m = r.train_logreg(Xt, yt, Xv, yv)
                p_te = r.predict_proba(m, Xe)
                simple_auc = r._safe_auc(ye, p_te)
                simple_edge = (simple_auc - 0.5) if (simple_auc is not None) else float("nan")
        except Exception as e:
            log(f"      LR fail: {e}")
            simple_auc = float("nan"); simple_edge = float("nan")
            n_train = 0; n_test = 0

    row = {
        "inst": inst, "bucket": bucket, "n_rows": n_rows,
        "ofi_1level_predcorr": round(ofi_1l_corr, 6) if pd.notna(ofi_1l_corr) else None,
        "ofi_5level_predcorr": round(ofi_5l_corr, 6) if pd.notna(ofi_5l_corr) else None,
        "ofi_10s_predcorr":    round(ofi_pred_corr, 6) if pd.notna(ofi_pred_corr) else None,
        "dar_predcorr":        round(dar_corr, 6) if pd.notna(dar_corr) else None,
        "vpin_dir_predcorr":   round(vpin_corr, 6) if pd.notna(vpin_corr) else None,
        "vpin_vol_predcorr":   round(vpin_vol_corr, 6) if pd.notna(vpin_vol_corr) else None,
        "ofa_1s":  round(ofa.get(1, float("nan")), 6) if pd.notna(ofa.get(1, float("nan"))) else None,
        "ofa_5s":  round(ofa.get(5, float("nan")), 6) if pd.notna(ofa.get(5, float("nan"))) else None,
        "ofa_10s": round(ofa.get(10, float("nan")), 6) if pd.notna(ofa.get(10, float("nan"))) else None,
        "ofa_30s": round(ofa.get(30, float("nan")), 6) if pd.notna(ofa.get(30, float("nan"))) else None,
        "simple_lr_test_auc": round(simple_auc, 6) if pd.notna(simple_auc) else None,
        "simple_lr_edge":     round(simple_edge, 6) if pd.notna(simple_edge) else None,
        "n_train": n_train, "n_test": n_test,
    }
    log(f"    DONE: ofi_pred={ofi_pred_corr:+.4f}  dar={dar_corr:+.4f}  "
        f"vpin_vol={vpin_vol_corr:+.4f}  ofa_5s={ofa.get(5,float('nan')):+.4f}  "
        f"simple_edge={simple_edge:+.4f}")
    del feat, filt; gc.collect()
    return row


def csv_columns() -> list[str]:
    return ["inst", "bucket", "n_rows",
            "ofi_1level_predcorr", "ofi_5level_predcorr", "ofi_10s_predcorr",
            "dar_predcorr", "vpin_dir_predcorr", "vpin_vol_predcorr",
            "ofa_1s", "ofa_5s", "ofa_10s", "ofa_30s",
            "simple_lr_test_auc", "simple_lr_edge",
            "n_train", "n_test"]


def append_signal_row(row: dict) -> None:
    new = not SIGNALS_CSV.exists()
    with SIGNALS_CSV.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=csv_columns())
        if new:
            w.writeheader()
        w.writerow({k: row.get(k) for k in csv_columns()})


def existing_done() -> set:
    if not SIGNALS_CSV.exists():
        return set()
    df = pd.read_csv(SIGNALS_CSV)
    return set(zip(df["inst"].astype(str), df["bucket"].astype(str)))


def all_46_cells() -> list[tuple[str, str]]:
    a3 = pd.read_csv(ROOT / "MASTER_FINDINGS" / "v4" / "A3_bucket_stats_v2.csv")
    a3["inst"] = a3["inst"].astype(str).str.lower()
    return list(zip(a3["inst"], a3["bucket"]))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cells", default=None,
                     help="comma-sep inst:bucket,... (default: all 46)")
    ap.add_argument("--summary-only", action="store_true",
                     help="skip per-cell processing, only write summary")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    if args.cells:
        cells = [tuple(s.split(":")) for s in args.cells.split(",") if s]
    else:
        cells = all_46_cells()

    if not args.summary_only:
        done = existing_done()
        log(f"A12 academic signals: {len(cells)} cells total, {len(done)} already done")

        by_inst: dict = {}
        for i, b in cells:
            by_inst.setdefault(i.lower(), []).append(b)

        for inst, buckets in by_inst.items():
            todo = [b for b in buckets if (inst, b) not in done]
            if not todo:
                log(f"=== {inst.upper()}: all done, skip load ===")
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
                t0 = time.time()
                try:
                    row = process_cell(inst, bucket, snap, trades)
                except Exception as e:
                    log(f"    ERR {inst}/{bucket}: {e}")
                    row = {"inst": inst, "bucket": bucket, "n_rows": 0}
                if row.get("_skip"):
                    log(f"    SKIPPED (n_rows < 1000)")
                append_signal_row(row)
                log(f"  {inst}/{bucket} done in {(time.time()-t0)/60:.1f} min")
            del snap, trades; gc.collect()

    # ---------------- Summary ----------------
    write_summary()
    return 0


def write_summary() -> None:
    OUT_LINES: list[str] = []

    def w(s: str = "") -> None:
        print(s); OUT_LINES.append(s)

    sig = pd.read_csv(SIGNALS_CSV)
    master = pd.read_csv(ROOT / "results" / "final" / "master_findings_v4.csv")
    master["inst"] = master["inst"].str.lower()
    sig["inst"] = sig["inst"].str.lower()

    df = sig.merge(master[["inst", "bucket", "edge_median"]],
                    on=["inst", "bucket"], how="left",
                    suffixes=("_sig", "_ml"))
    df["session"] = df["bucket"].map(session_type)
    df["match_algo"] = df["inst"].map(lambda i: "K-Algo" if i in K_ALGO else "FIFO")

    df["ml_edge"] = df["edge_median"]
    df["ratio_simple_over_ml"] = (df["simple_lr_edge"] / df["ml_edge"]).where(
        df["ml_edge"].abs() > 1e-6)
    df.to_csv(OUT_DIR / "a12_signals_vs_ml.csv", index=False)

    w("=" * 80)
    w("A12 ACADEMIC SIGNAL REPLICATION — OFI/VPIN/OFA/DAR per bucket vs ML")
    w("=" * 80)
    w(f"Cells with complete signals: {df['simple_lr_edge'].notna().sum()}/{len(df)}")
    w("")

    # ---- Q1: which signal has highest predictive power? ----
    w("-" * 80)
    w("Q1. Which academic signal has highest predictive power?")
    w("    (Spearman of causal-lagged signal vs forward 5s mid return)")
    w("-" * 80)
    cand = ["ofi_1level_predcorr", "ofi_5level_predcorr", "ofi_10s_predcorr",
             "dar_predcorr", "vpin_dir_predcorr"]
    for c in cand:
        s = df[c].abs()
        w(f"  |{c:<25}|  median={s.median():.4f}  max={s.max():.4f}  "
          f"n_cells_above_0.05={(s>0.05).sum()}")
    w("")

    # ---- Q2/Q3: overnight/RTH and K/F gradients per signal ----
    w("-" * 80)
    w("Q2/Q3. Same overnight>RTH and K-Algo>FIFO gradient as ML?")
    w("-" * 80)
    metrics = ["ofi_10s_predcorr", "dar_predcorr", "vpin_vol_predcorr", "ofa_5s"]
    rows = []
    for m in metrics + ["simple_lr_edge", "ml_edge"]:
        on_med = df[df["session"] == "OVERNIGHT"][m].abs().median()
        rth_med = df[df["session"] == "RTH"][m].abs().median()
        k_med = df[df["match_algo"] == "K-Algo"][m].abs().median()
        f_med = df[df["match_algo"] == "FIFO"][m].abs().median()
        rows.append({"metric": m, "overnight_abs_med": on_med, "rth_abs_med": rth_med,
                      "k_algo_abs_med": k_med, "fifo_abs_med": f_med,
                      "on_over_rth": (on_med / rth_med) if rth_med else float("nan"),
                      "k_over_f": (k_med / f_med) if f_med else float("nan")})
        w(f"  {m:<25} ON={on_med:.4f}  RTH={rth_med:.4f}  ratio={(on_med/rth_med if rth_med else float('nan')):.2f}x   "
          f"K={k_med:.4f}  F={f_med:.4f}  ratio={(k_med/f_med if f_med else float('nan')):.2f}x")
    pd.DataFrame(rows).to_csv(OUT_DIR / "a12_session_variation.csv", index=False)
    w("")

    # ---- Q4: simple_edge vs ml_edge ----
    w("-" * 80)
    w("Q4. What fraction of ML edge do simple academic signals capture?")
    w("-" * 80)
    valid = df.dropna(subset=["simple_lr_edge", "ml_edge"])
    if len(valid) > 5:
        rho, p = stats.spearmanr(valid["simple_lr_edge"], valid["ml_edge"])
        w(f"  Spearman simple_edge vs ml_edge: rho={rho:+.4f} (p={p:.6f}, n={len(valid)})")
    med_ratio = valid["ratio_simple_over_ml"].median()
    mean_ratio = valid["ratio_simple_over_ml"].mean()
    w(f"  median(simple_edge / ml_edge) = {med_ratio:+.4f}")
    w(f"  mean  (simple_edge / ml_edge) = {mean_ratio:+.4f}")
    n_high = (valid["ratio_simple_over_ml"] > 0.8).sum()
    n_low = (valid["ratio_simple_over_ml"] < 0.2).sum()
    w(f"  Cells where simple captures >80% of ML edge: {n_high}/{len(valid)}")
    w(f"  Cells where simple captures <20% of ML edge: {n_low}/{len(valid)}")
    w("")

    # ---- Q5: where does ML add the most value? ----
    w("-" * 80)
    w("Q5. Where does ML add the most value beyond academic signals?")
    w("    (Top 10 cells by ml_edge - simple_edge)")
    w("-" * 80)
    valid = valid.copy()
    valid["ml_minus_simple"] = valid["ml_edge"] - valid["simple_lr_edge"]
    top = valid.nlargest(10, "ml_minus_simple")[["inst", "bucket", "session", "match_algo",
                                                       "simple_lr_edge", "ml_edge", "ml_minus_simple"]]
    for _, rrow in top.iterrows():
        w(f"  {rrow['inst']:<3} {rrow['bucket']:<18} {rrow['session']:<12} "
          f"{rrow['match_algo']:<6}  simple={rrow['simple_lr_edge']:+.4f}  "
          f"ml={rrow['ml_edge']:+.4f}  diff={rrow['ml_minus_simple']:+.4f}")
    w("")
    w("    (Top 10 cells where simple matches ML: smallest |ml-simple|)")
    valid["abs_diff"] = valid["ml_minus_simple"].abs()
    bottom = valid.nsmallest(10, "abs_diff")[["inst", "bucket", "session", "match_algo",
                                                    "simple_lr_edge", "ml_edge", "ml_minus_simple"]]
    for _, rrow in bottom.iterrows():
        w(f"  {rrow['inst']:<3} {rrow['bucket']:<18} {rrow['session']:<12} "
          f"{rrow['match_algo']:<6}  simple={rrow['simple_lr_edge']:+.4f}  "
          f"ml={rrow['ml_edge']:+.4f}  diff={rrow['ml_minus_simple']:+.4f}")
    w("")

    # ---- Per-cell table ----
    w("-" * 80)
    w("PER-CELL TABLE (simple_edge, ml_edge, capture_ratio)")
    w("-" * 80)
    for _, rrow in df.sort_values("ml_edge", ascending=False).iterrows():
        s = rrow["simple_lr_edge"]; m = rrow["ml_edge"]
        rat = (s / m) if (pd.notna(s) and pd.notna(m) and abs(m) > 1e-6) else float("nan")
        w(f"  {rrow['inst']:<3} {rrow['bucket']:<18} {rrow['session']:<12} "
          f"{rrow['match_algo']:<6}  simple={s:+.4f}  ml={m:+.4f}  cap={rat:+.2f}")
    w("")

    (OUT_DIR / "a12_summary.txt").write_text("\n".join(OUT_LINES), encoding="utf-8")
    print(f"\nsaved -> a12_summary.txt")


if __name__ == "__main__":
    sys.exit(main())
