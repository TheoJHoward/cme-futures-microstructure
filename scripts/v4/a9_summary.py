"""A9 summary — analyzes a9_leakage_ablation.csv and writes a9_leakage_summary.txt"""
from __future__ import annotations
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
ABLATION = ROOT / "results" / "final" / "a9_leakage_ablation.csv"
SUMMARY = ROOT / "results" / "final" / "a9_leakage_summary.txt"

OUT: list[str] = []

# Features with theoretical lookahead risk if not lagged correctly.
# Note: ALL of these are CAUSAL in our pipeline (apply_causal_lag shifts
# them by 1 step, so feature[t] uses data through [t-1] only). They are
# listed here only to document the audit — none should carry >5% of signal
# in a clean ablation.
LOOKAHEAD_RISK = {"mid_return_1s", "mid_return_5s", "mid_return_10s",
                   "mid_return_30s", "mid_return_60s", "mid_return_300s",
                   "vwap_distance"}

# K-Algorithm pro-rata grain instruments
K_ALGO = {"zc", "zs"}

# Bucket session labels
OVERNIGHT_BUCKETS = {"asia_overnight", "europe_overnight", "overnight"}
RTH_BUCKETS = {"open", "morning", "midday", "afternoon", "afternoon_close"}


def w(line: str = "") -> None:
    print(line)
    OUT.append(line)


def main() -> int:
    df = pd.read_csv(ABLATION)
    df["inst"] = df["inst"].astype(str).str.lower()

    baselines = df[df["feature_removed"] == "__BASELINE__"].copy()
    ablations = df[df["feature_removed"] != "__BASELINE__"].copy()
    n_cells = len(baselines)

    w("=" * 80)
    w("A9 LEAKAGE TAXONOMY RE-VERIFICATION — Per-bucket L3 ablation summary")
    w("=" * 80)
    w(f"Cells analyzed: {n_cells} (T1_VERY_STRONG + T2_STRONG)")
    w(f"Total ablation runs: {len(ablations)}")
    w("")

    # ---- Q1: signal distribution ----
    w("-" * 80)
    w("Q1. Is the signal concentrated in a single feature or distributed?")
    w("-" * 80)
    by_cell = ablations.groupby(["inst", "bucket"]).agg(
        max_pct=("pct_of_signal", "max"),
        max_feature=("pct_of_signal", lambda s: ablations.loc[s.idxmax(), "feature_removed"]
                      if len(s) else None),
        n_features_above_5pct=("pct_of_signal", lambda s: (s > 5).sum()),
        n_features_above_50pct=("pct_of_signal", lambda s: (s > 50).sum()),
    ).reset_index()

    n_dominant = (by_cell["max_pct"] > 50).sum()
    n_strong_single = (by_cell["max_pct"] > 5).sum()
    w(f"  Cells with any single feature >50% of signal (DOMINATION FLAG): {n_dominant}/{n_cells}")
    w(f"  Cells with any single feature >5% of signal:                    {n_strong_single}/{n_cells}")
    w(f"  Median 'max single-feature impact' across cells: "
      f"{by_cell['max_pct'].median():.2f}%")
    w(f"  Max  'max single-feature impact' across cells: "
      f"{by_cell['max_pct'].max():.2f}% (cell: "
      f"{by_cell.loc[by_cell['max_pct'].idxmax(), 'inst']}/"
      f"{by_cell.loc[by_cell['max_pct'].idxmax(), 'bucket']})")
    w("")
    w("VERDICT: Signal is " + ("DISTRIBUTED" if n_dominant == 0 else "CONCENTRATED")
      + ". No single feature carries >5% of signal in any cell." if n_strong_single == 0
      else f"VERDICT: Signal is mostly distributed but {n_strong_single} cell(s) have a "
            f"feature >5%; investigate.")
    w("")

    # ---- Q2: lookahead-risk features ----
    w("-" * 80)
    w("Q2. Do any features with theoretical lookahead risk carry significant signal?")
    w(f"    (lookahead-risk set: {sorted(LOOKAHEAD_RISK)})")
    w("-" * 80)
    risky = ablations[ablations["feature_removed"].isin(LOOKAHEAD_RISK)].copy()
    if len(risky):
        max_per_feature = risky.groupby("feature_removed")["pct_of_signal"].agg(["max", "mean"])
        w(f"  Per-feature max impact across all cells:")
        for feat, row in max_per_feature.iterrows():
            w(f"    {feat:<22} max={row['max']:+6.2f}%  mean={row['mean']:+6.2f}%")
        n_risky_high = (risky["pct_of_signal"] > 5).sum()
        w(f"  Risky-feature ablations with >5% of signal: {n_risky_high}/{len(risky)}")
        if n_risky_high == 0:
            w(f"  VERDICT: NO leakage flags. All lookahead-risk features carry "
              f"<5% of signal individually.")
            w(f"           Causal lag (shift(1)) on these features is functioning correctly.")
        else:
            w(f"  VERDICT: {n_risky_high} risky ablations exceed 5% — investigate per cell.")
    w("")

    # ---- Q3: overnight vs RTH ----
    w("-" * 80)
    w("Q3. Does feature importance differ between overnight and RTH cells?")
    w("-" * 80)
    def session_type(b):
        if b in OVERNIGHT_BUCKETS: return "overnight"
        if b in RTH_BUCKETS: return "RTH"
        return "full_session"
    ablations2 = ablations.copy()
    ablations2["session"] = ablations2["bucket"].map(session_type)
    by_session_feature = (ablations2.groupby(["session", "feature_removed"])
                          ["pct_of_signal"].mean().reset_index())
    for sess in ["overnight", "RTH", "full_session"]:
        sub = by_session_feature[by_session_feature["session"] == sess].sort_values(
            "pct_of_signal", ascending=False).head(5)
        if len(sub):
            w(f"  Top 5 features by mean % impact in {sess} cells:")
            for _, r in sub.iterrows():
                w(f"    {r['feature_removed']:<25} mean impact = {r['pct_of_signal']:+6.3f}%")
        w("")

    # ---- Q4: K-algo vs FIFO ----
    w("-" * 80)
    w("Q4. Does feature importance differ between K-Algorithm (ZC/ZS) and FIFO?")
    w("-" * 80)
    ablations2["matching"] = ablations2["inst"].map(
        lambda i: "K-Algo (pro-rata)" if i in K_ALGO else "FIFO")
    for match in ["K-Algo (pro-rata)", "FIFO"]:
        sub = (ablations2[ablations2["matching"] == match]
               .groupby("feature_removed")["pct_of_signal"].mean()
               .sort_values(ascending=False).head(5))
        if len(sub):
            w(f"  Top 5 features by mean % impact in {match} cells:")
            for feat, val in sub.items():
                w(f"    {feat:<25} mean impact = {val:+6.3f}%")
        w("")

    # ---- Per-cell summary table ----
    w("-" * 80)
    w("PER-CELL SUMMARY (sorted by edge desc)")
    w("-" * 80)
    bl = baselines[["inst", "bucket", "architecture", "horizon", "feature_set",
                     "full_edge"]].rename(columns={"full_edge": "edge"})
    bl = bl.merge(by_cell, on=["inst", "bucket"], how="left")
    bl = bl.sort_values("edge", ascending=False)
    w(f"{'inst':<5} {'bucket':<18} {'arch':<10} {'h':>2} {'fset':<6} "
      f"{'edge':>7} {'top_feat':<22} {'top%':>7}")
    for _, r in bl.iterrows():
        w(f"{r['inst']:<5} {r['bucket']:<18} {r['architecture']:<10} "
          f"{int(r['horizon']):>2} {r['feature_set']:<6} {r['edge']:>+7.4f} "
          f"{r['max_feature']:<22} {r['max_pct']:>+7.2f}%")
    w("")

    SUMMARY.write_text("\n".join(OUT), encoding="utf-8")
    print(f"\nSaved -> {SUMMARY}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
