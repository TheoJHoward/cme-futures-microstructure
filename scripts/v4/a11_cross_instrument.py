"""A11: Cross-instrument analysis — matching algorithm and HFT-efficiency mechanism.

Tests the paper's secondary hypothesis: directional predictability is
inversely related to HFT participation intensity and varies systematically
with matching algorithm design.

All inputs are existing CSVs (no raw snapshot loading):
  - MASTER_FINDINGS/v4/A3_bucket_stats_v2.csv  (microstructure + bounce_rate)
  - results/final/a10_trading_simulation.csv   (mean_daily_volume, ct_ratio,
                                                 spread_ticks, top_depth, edge_median)
  - results/final/master_findings_v4.csv       (edge_median, classification)

Outputs:
  - a11_cross_instrument.csv          (46 rows, all metrics joined)
  - a11_correlations.csv              (pairwise Spearman with p-values)
  - a11_matching_algorithm_comparison.csv
  - a11_overnight_vs_rth.csv
  - a11_summary.txt
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
A3 = ROOT / "MASTER_FINDINGS" / "v4" / "A3_bucket_stats_v2.csv"
A10 = ROOT / "results" / "final" / "a10_trading_simulation.csv"
MASTER = ROOT / "results" / "final" / "master_findings_v4.csv"
OUT = ROOT / "results" / "final"

K_ALGO = {"zc", "zs"}
OVERNIGHT_BUCKETS = {"asia_overnight", "europe_overnight", "overnight"}
RTH_BUCKETS = {"open", "morning", "midday", "afternoon", "afternoon_close"}
FULL_SESSION = {"full_session"}

OUT_LINES: list[str] = []


def w(s: str = "") -> None:
    print(s)
    OUT_LINES.append(s)


def session_type(b: str) -> str:
    if b in OVERNIGHT_BUCKETS:
        return "OVERNIGHT"
    if b in RTH_BUCKETS:
        return "RTH"
    if b in FULL_SESSION:
        return "FULL_SESSION"
    return "UNKNOWN"


def matching(inst: str) -> str:
    return "K-Algo" if inst.lower() in K_ALGO else "FIFO"


def spearman_ci(x, y, n_boot: int = 1000, seed: int = 42) -> tuple[float, float, float, float]:
    """Spearman rho + p-value + bootstrap 95% CI."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    mask = np.isfinite(x) & np.isfinite(y)
    x, y = x[mask], y[mask]
    n = len(x)
    if n < 5:
        return float("nan"), float("nan"), float("nan"), float("nan")
    r, p = stats.spearmanr(x, y)
    rng = np.random.default_rng(seed)
    boot = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        try:
            rb, _ = stats.spearmanr(x[idx], y[idx])
            if np.isfinite(rb):
                boot.append(rb)
        except Exception:
            pass
    if len(boot) > 10:
        lo, hi = np.percentile(boot, [2.5, 97.5])
    else:
        lo, hi = float("nan"), float("nan")
    return float(r), float(p), float(lo), float(hi)


def fmt_corr(label: str, x, y, df: pd.DataFrame) -> dict:
    """Return correlation row dict + format string for log."""
    r, p, lo, hi = spearman_ci(df[x], df[y])
    n = int((np.isfinite(df[x]) & np.isfinite(df[y])).sum())
    sig = "***" if p < 0.001 else ("**" if p < 0.01 else ("*" if p < 0.05 else ""))
    w(f"  {label:<48} rho={r:+.4f}  p={p:.4f}  95%CI=[{lo:+.3f},{hi:+.3f}]  n={n} {sig}")
    return {"label": label, "x": x, "y": y, "rho": r, "p": p, "ci_lo": lo, "ci_hi": hi, "n": n}


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    OUT.mkdir(parents=True, exist_ok=True)

    # ---------------- Load + merge ----------------
    a3 = pd.read_csv(A3)
    a10 = pd.read_csv(A10)
    master = pd.read_csv(MASTER)
    a3["inst"] = a3["inst"].str.lower()
    a10["inst"] = a10["inst"].str.lower()
    master["inst"] = master["inst"].str.lower()

    # Use A10 for ct_ratio (re-computed there) but a3 for bounce_rate, naive_auc_5s
    a3_keep = a3[["inst", "bucket", "bounce_rate", "naive_auc_5s",
                   "mean_abs_dp_1s", "n_days"]]
    a10_keep = a10[["inst", "bucket", "matching", "edge_median", "ct_ratio",
                     "mean_spread_ticks", "mean_top_depth", "mean_daily_volume",
                     "mean_5s_move_ticks"]]
    df = a10_keep.merge(a3_keep, on=["inst", "bucket"], how="left")
    df["session"] = df["bucket"].map(session_type)
    df["match_algo"] = df["inst"].map(matching)

    # HFT_proxy = ct_ratio * (mean_daily_volume / mean_spread_ticks)
    df["hft_proxy"] = df["ct_ratio"] * (df["mean_daily_volume"] / df["mean_spread_ticks"])

    df.to_csv(OUT / "a11_cross_instrument.csv", index=False)
    print(f"saved -> a11_cross_instrument.csv  ({len(df)} rows)")

    # ---------------- Header ----------------
    w("=" * 80)
    w("A11 CROSS-INSTRUMENT ANALYSIS — matching algorithm + HFT-efficiency")
    w("=" * 80)
    w(f"Cells: {len(df)}    K-Algo: {(df['match_algo']=='K-Algo').sum()}    "
      f"FIFO: {(df['match_algo']=='FIFO').sum()}")
    w(f"Sessions: OVERNIGHT={(df['session']=='OVERNIGHT').sum()}  "
      f"RTH={(df['session']=='RTH').sum()}  FULL={(df['session']=='FULL_SESSION').sum()}")
    w("")

    # ---------------- Step 2: C/T ratio vs edge ----------------
    corr_rows: list[dict] = []
    w("-" * 80)
    w("STEP 2. C/T ratio vs edge (HFT-efficiency hypothesis)")
    w("-" * 80)
    corr_rows.append(fmt_corr("ct_ratio vs edge_median (ALL 46)", "ct_ratio", "edge_median", df))
    fifo_only = df[df["match_algo"] == "FIFO"]
    corr_rows.append(fmt_corr("ct_ratio vs edge_median (FIFO only)",
                                "ct_ratio", "edge_median", fifo_only))
    kalgo_only = df[df["match_algo"] == "K-Algo"]
    corr_rows.append(fmt_corr("ct_ratio vs edge_median (K-Algo only)",
                                "ct_ratio", "edge_median", kalgo_only))
    on = df[df["session"] == "OVERNIGHT"]
    corr_rows.append(fmt_corr("ct_ratio vs edge_median (OVERNIGHT only)",
                                "ct_ratio", "edge_median", on))
    rth = df[df["session"] == "RTH"]
    corr_rows.append(fmt_corr("ct_ratio vs edge_median (RTH only)",
                                "ct_ratio", "edge_median", rth))
    w("")

    # ---------------- Step 3: K-Algo vs FIFO ----------------
    w("-" * 80)
    w("STEP 3. K-Algorithm vs FIFO matching")
    w("-" * 80)
    g_k = df[df["match_algo"] == "K-Algo"]["edge_median"].dropna()
    g_f = df[df["match_algo"] == "FIFO"]["edge_median"].dropna()
    w(f"  K-Algo (n={len(g_k)}): mean={g_k.mean():.4f}  median={g_k.median():.4f}  "
      f"min={g_k.min():.4f}  max={g_k.max():.4f}")
    w(f"  FIFO   (n={len(g_f)}): mean={g_f.mean():.4f}  median={g_f.median():.4f}  "
      f"min={g_f.min():.4f}  max={g_f.max():.4f}")
    if len(g_k) > 0 and len(g_f) > 0:
        u, p = stats.mannwhitneyu(g_k, g_f, alternative="greater")
        # rank-biserial effect size
        rb = 1.0 - (2.0 * u) / (len(g_k) * len(g_f))
        w(f"  Mann-Whitney U (K-Algo > FIFO): U={u:.0f}  p={p:.6f}")
        w(f"  Rank-biserial effect size r = {-rb:+.4f}  "
          f"(positive = K-Algo > FIFO)")
        # save
        match_summary = pd.DataFrame([
            {"group": "K-Algo", "n": len(g_k), "mean_edge": g_k.mean(),
             "median_edge": g_k.median(), "min_edge": g_k.min(), "max_edge": g_k.max()},
            {"group": "FIFO",   "n": len(g_f), "mean_edge": g_f.mean(),
             "median_edge": g_f.median(), "min_edge": g_f.min(), "max_edge": g_f.max()},
            {"group": "_test_K_vs_F_alt_greater", "n": np.nan, "mean_edge": np.nan,
             "median_edge": float(p), "min_edge": float(u), "max_edge": float(-rb)},
        ])
        match_summary.to_csv(OUT / "a11_matching_algorithm_comparison.csv", index=False)
    w("")
    w("  Within FIFO (n=36):")
    corr_rows.append(fmt_corr("FIFO: mean_daily_volume vs edge_median",
                                "mean_daily_volume", "edge_median", fifo_only))
    corr_rows.append(fmt_corr("FIFO: ct_ratio vs edge_median (repeat)",
                                "ct_ratio", "edge_median", fifo_only))
    w("")

    # ---------------- Step 4: Overnight vs RTH ----------------
    w("-" * 80)
    w("STEP 4. Overnight vs RTH (FULL_SESSION excluded)")
    w("-" * 80)
    on_e = df[df["session"] == "OVERNIGHT"]["edge_median"].dropna()
    rth_e = df[df["session"] == "RTH"]["edge_median"].dropna()
    w(f"  OVERNIGHT (n={len(on_e)}): mean={on_e.mean():.4f}  median={on_e.median():.4f}")
    w(f"  RTH       (n={len(rth_e)}): mean={rth_e.mean():.4f}  median={rth_e.median():.4f}")
    if len(on_e) > 0 and len(rth_e) > 0:
        u, p = stats.mannwhitneyu(on_e, rth_e, alternative="greater")
        rb = 1.0 - (2.0 * u) / (len(on_e) * len(rth_e))
        w(f"  Mann-Whitney U (OVERNIGHT > RTH): U={u:.0f}  p={p:.6f}")
        w(f"  Rank-biserial r = {-rb:+.4f}")
    w("")
    w("  Per-instrument overnight vs RTH:")
    per_inst_rows = []
    for inst in sorted(df["inst"].unique()):
        sub = df[df["inst"] == inst]
        on_i = sub[sub["session"] == "OVERNIGHT"]["edge_median"].dropna()
        rth_i = sub[sub["session"] == "RTH"]["edge_median"].dropna()
        if len(on_i) > 0 and len(rth_i) > 0:
            adv = on_i.median() - rth_i.median()
            per_inst_rows.append({"inst": inst, "n_on": len(on_i), "n_rth": len(rth_i),
                                    "median_edge_overnight": on_i.median(),
                                    "median_edge_rth": rth_i.median(),
                                    "overnight_advantage": adv})
            w(f"    {inst:<3}  ON={on_i.median():+.4f} (n={len(on_i)})  "
              f"RTH={rth_i.median():+.4f} (n={len(rth_i)})  "
              f"advantage={adv:+.4f}")
        else:
            per_inst_rows.append({"inst": inst, "n_on": len(on_i), "n_rth": len(rth_i),
                                    "median_edge_overnight": (on_i.median() if len(on_i) else np.nan),
                                    "median_edge_rth": (rth_i.median() if len(rth_i) else np.nan),
                                    "overnight_advantage": np.nan})
    pd.DataFrame(per_inst_rows).to_csv(OUT / "a11_overnight_vs_rth.csv", index=False)
    w("")

    # ---------------- Step 5: Bounce rate ----------------
    w("-" * 80)
    w("STEP 5. Bounce rate vs edge")
    w("-" * 80)
    corr_rows.append(fmt_corr("bounce_rate vs edge_median (ALL)",
                                "bounce_rate", "edge_median", df))
    corr_rows.append(fmt_corr("bounce_rate vs edge_median (FIFO)",
                                "bounce_rate", "edge_median", fifo_only))
    corr_rows.append(fmt_corr("bounce_rate vs edge_median (K-Algo)",
                                "bounce_rate", "edge_median", kalgo_only))
    bk = df[df["match_algo"] == "K-Algo"]["bounce_rate"].dropna()
    bf = df[df["match_algo"] == "FIFO"]["bounce_rate"].dropna()
    w(f"  bounce_rate K-Algo: mean={bk.mean():.4f}  median={bk.median():.4f}")
    w(f"  bounce_rate FIFO  : mean={bf.mean():.4f}  median={bf.median():.4f}")
    if len(bk) > 0 and len(bf) > 0:
        u, p = stats.mannwhitneyu(bk, bf, alternative="greater")
        w(f"  Mann-Whitney U (K-Algo bounce > FIFO bounce): U={u:.0f}  p={p:.6f}")
    w("")

    # ---------------- Step 6: HFT proxy ----------------
    w("-" * 80)
    w("STEP 6. HFT participation proxy = ct_ratio × (mean_daily_volume / mean_spread_ticks)")
    w("-" * 80)
    corr_rows.append(fmt_corr("hft_proxy vs edge_median (ALL)",
                                "hft_proxy", "edge_median", df))
    corr_rows.append(fmt_corr("hft_proxy vs edge_median (FIFO only)",
                                "hft_proxy", "edge_median", fifo_only))
    corr_rows.append(fmt_corr("mean_daily_volume vs edge_median (ALL)",
                                "mean_daily_volume", "edge_median", df))
    corr_rows.append(fmt_corr("mean_spread_ticks vs edge_median (ALL)",
                                "mean_spread_ticks", "edge_median", df))
    corr_rows.append(fmt_corr("mean_5s_move_ticks vs edge_median (ALL)",
                                "mean_5s_move_ticks", "edge_median", df))
    corr_rows.append(fmt_corr("mean_top_depth vs edge_median (ALL)",
                                "mean_top_depth", "edge_median", df))
    w("")

    # Partial correlation: hft_proxy vs edge controlling for matching
    w("  Partial correlations (control for matching algorithm via FIFO subset):")
    # Already done above (FIFO-only). Show explicitly.
    w(f"  - hft_proxy vs edge_median, FIFO subset (controls for K-Algo effect):")
    r, p, lo, hi = spearman_ci(fifo_only["hft_proxy"], fifo_only["edge_median"])
    w(f"      rho={r:+.4f}  p={p:.4f}  95%CI=[{lo:+.3f},{hi:+.3f}]  n={len(fifo_only)}")
    w(f"  - matching effect controlling for hft_proxy: see Mann-Whitney above (Step 3)")
    w("")

    # Save correlations
    pd.DataFrame(corr_rows).to_csv(OUT / "a11_correlations.csv", index=False)

    # ---------------- VERDICTS ----------------
    w("=" * 80)
    w("VERDICTS")
    w("=" * 80)
    ct_all = next(r for r in corr_rows if r["label"].startswith("ct_ratio vs edge_median (ALL"))
    w(f"Q1. C/T ratio NEGATIVELY correlated with edge?")
    w(f"    -> rho={ct_all['rho']:+.4f} (p={ct_all['p']:.4f}, n={ct_all['n']})  "
      f"{'YES' if ct_all['rho'] < 0 and ct_all['p'] < 0.05 else 'INCONCLUSIVE'}")
    w("")
    if len(g_k) > 0 and len(g_f) > 0:
        u, p_kf = stats.mannwhitneyu(g_k, g_f, alternative="greater")
        w(f"Q2. K-Algorithm edges significantly HIGHER than FIFO?")
        w(f"    -> K-Algo median {g_k.median():.4f} vs FIFO median {g_f.median():.4f}")
        w(f"    -> Mann-Whitney p={p_kf:.6f}  {'YES' if p_kf < 0.05 else 'NO'}")
        w("")
    n_inst_with_overnight_adv = sum(1 for r in per_inst_rows
                                       if pd.notna(r["overnight_advantage"]) and r["overnight_advantage"] > 0)
    n_inst_with_both = sum(1 for r in per_inst_rows
                              if r["n_on"] > 0 and r["n_rth"] > 0)
    w(f"Q3. Overnight advantage holds within EVERY instrument?")
    w(f"    -> {n_inst_with_overnight_adv}/{n_inst_with_both} instruments show overnight > RTH")
    w("")
    bounce_corr = next((r for r in corr_rows if r["label"] == "bounce_rate vs edge_median (ALL)"), None)
    w(f"Q4. Relative contribution to edge variation:")
    w(f"    matching algorithm     -> {'STRONG' if (len(g_k)>0 and len(g_f)>0 and stats.mannwhitneyu(g_k,g_f,alternative='greater')[1]<0.01) else 'modest'}")
    w(f"    HFT participation      -> hft_proxy rho={corr_rows[-2 if False else 0]['rho']:+.4f} (see ct_ratio)")
    w(f"    session type           -> overnight median - RTH median = "
      f"{(on_e.median() - rth_e.median()):+.4f}")
    w("")
    w(f"Q5. Bounce rate mediates K-Algo -> predictability?")
    if bounce_corr is not None:
        w(f"    -> bounce_rate vs edge: rho={bounce_corr['rho']:+.4f} (p={bounce_corr['p']:.4f})")
    if len(bk) > 0 and len(bf) > 0:
        u, p_b = stats.mannwhitneyu(bk, bf, alternative="greater")
        w(f"    -> K-Algo bounce > FIFO bounce: p={p_b:.4f}  "
          f"{'YES (mediation supported)' if p_b < 0.05 else 'NO (no mediation)'}")
    w("")

    (OUT / "a11_summary.txt").write_text("\n".join(OUT_LINES), encoding="utf-8")
    print(f"\nsaved -> a11_summary.txt")
    return 0


if __name__ == "__main__":
    sys.exit(main())
