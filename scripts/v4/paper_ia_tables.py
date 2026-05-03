"""Generate Internet Appendix tables IA.1a / IA.1b / IA.3 / IA.4 for the
v4 paper. Each table -> CSV (machine-readable) + Markdown (paste-ready).

Outputs to paper/v4/ia_tables/.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
os.chdir(ROOT)
OUT = Path("paper/v4/ia_tables")
OUT.mkdir(parents=True, exist_ok=True)

# ============================================================
# Helpers
# ============================================================

def df_to_md(df: pd.DataFrame, float_cols: dict | None = None) -> str:
    """Convert DataFrame to a GitHub-style markdown table.

    float_cols: {colname: format_string e.g. '.4f'}.
    """
    cols = list(df.columns)
    f = float_cols or {}

    def fmt(val, c):
        if c in f and pd.notna(val):
            try:
                return f"{float(val):{f[c]}}"
            except (ValueError, TypeError):
                return str(val)
        if isinstance(val, float) and pd.isna(val):
            return ""
        return str(val)

    header = "| " + " | ".join(cols) + " |"
    sep = "| " + " | ".join(["---"] * len(cols)) + " |"
    body = []
    for _, r in df.iterrows():
        body.append("| " + " | ".join(fmt(r[c], c) for c in cols) + " |")
    return "\n".join([header, sep] + body) + "\n"


def tier_from_edge(e: float) -> str:
    if pd.isna(e):
        return "T5"
    if e >= 0.20: return "T1"
    if e >= 0.10: return "T2"
    if e >= 0.04: return "T3"
    if e >= 0.015: return "T4"
    return "T5"


# ============================================================
# Load common inputs
# ============================================================
synth = pd.read_csv("results/final/a7_three_design_synthesis.csv")
synth["inst"] = synth["inst"].str.lower()
master = pd.read_csv("results/final/master_findings_v4.csv")
master["inst"] = master["inst"].str.lower()
a12 = pd.read_csv("results/final/a12_signals_vs_ml.csv")
a12["inst"] = a12["inst"].str.lower()
a9 = pd.read_csv("results/final/a9_leakage_ablation.csv")
a9["inst"] = a9["inst"].str.lower()
ph9 = pd.read_csv("results/phase9/final/phase9_master_final_v2.csv")
ph9["instrument"] = ph9["instrument"].str.lower()

# ============================================================
# IA.1a — Results and Classification (46 rows × 8 cols)
# ============================================================
print("IA.1a — Results and Classification")
ia1a = synth[["inst", "bucket", "edge_median", "test_auc_A", "arch_A", "h_A"]].copy()
ia1a = ia1a.rename(columns={
    "edge_median": "median_edge",
    "test_auc_A": "auc_A",
    "arch_A": "best_arch",
    "h_A": "best_horizon",
})
ia1a["tier"] = ia1a["median_edge"].apply(tier_from_edge)
ia1a["classification"] = "EXPLORATORY"
ia1a["median_edge"] = ia1a["median_edge"].round(4)
ia1a["auc_A"] = ia1a["auc_A"].round(4)
ia1a = ia1a.sort_values("median_edge", ascending=False).reset_index(drop=True)

ia1a.to_csv(OUT / "ia_table_1a.csv", index=False)
md = df_to_md(ia1a, float_cols={"median_edge": ".4f", "auc_A": ".4f"})
(OUT / "ia_table_1a.md").write_text("# Table IA.1a: Results and Classification (46 cells)\n\n"
                                        "Median edge across three independent holdout designs (A: stratified blocks, "
                                        "B: alternative blocks, C: rolling-origin walk-forward). Tier: T1 ≥ 0.20, "
                                        "T2 [0.10, 0.20), T3 [0.04, 0.10), T4 [0.015, 0.04), T5 < 0.015. "
                                        "All 46 cells classified EXPLORATORY (criterion 5: transaction costs not met).\n\n"
                                        + md, encoding="utf-8")
tier_counts = ia1a["tier"].value_counts()
print(f"  rows: {len(ia1a)}; tier counts: {tier_counts.to_dict()}")


# ============================================================
# IA.1b — Cross-Design Consistency (46 rows × 9 cols)
# ============================================================
print("IA.1b — Cross-Design Consistency")
join = synth[["inst", "bucket", "edge_median", "edge_A", "edge_B", "edge_C"]].merge(
    master[["inst", "bucket", "blocks_pos_A", "blocks_pos_B", "folds_pos_C"]],
    on=["inst", "bucket"], how="left")
join["range"] = join[["edge_A", "edge_B", "edge_C"]].max(axis=1) - join[["edge_A", "edge_B", "edge_C"]].min(axis=1)
ia1b = join[["inst", "bucket", "edge_A", "edge_B", "edge_C", "range",
             "blocks_pos_A", "blocks_pos_B", "folds_pos_C"]].copy()
ia1b = ia1b.rename(columns={"blocks_pos_A": "blocks_pass_A",
                              "blocks_pos_B": "blocks_pass_B",
                              "folds_pos_C": "folds_pass_C"})
for c in ["edge_A", "edge_B", "edge_C", "range"]:
    ia1b[c] = ia1b[c].round(4)
# Sort by median edge (same order as IA.1a)
ia1b = ia1b.merge(synth[["inst", "bucket", "edge_median"]], on=["inst", "bucket"]) \
            .sort_values("edge_median", ascending=False).drop(columns=["edge_median"]) \
            .reset_index(drop=True)

ia1b.to_csv(OUT / "ia_table_1b.csv", index=False)
md = df_to_md(ia1b, float_cols={"edge_A": ".4f", "edge_B": ".4f", "edge_C": ".4f", "range": ".4f"})
(OUT / "ia_table_1b.md").write_text("# Table IA.1b: Cross-Design Consistency (46 cells)\n\n"
                                        "Per-cell edge under each of three independent designs, the spread (range) "
                                        "across designs, and the count of holdout blocks/folds in which edge > 0. "
                                        "blocks_pass_A and blocks_pass_B are out of 6 stratified blocks; "
                                        "folds_pass_C is out of 8 walk-forward folds. Sorted by median edge descending.\n\n"
                                        + md, encoding="utf-8")
print(f"  rows: {len(ia1b)}; mean range: {ia1b['range'].mean():.4f}")


# ============================================================
# IA.3 — Per-Bucket Academic Signal Results (46 rows × 11 cols)
# ============================================================
print("IA.3 — Per-Bucket Academic Signal Results")

# Broadcast phase9 instrument-level deltas to all 46 cells
ph9_keep = ph9[["instrument", "delta_ofi", "delta_vpin", "delta_ofa", "delta_dar"]].copy()
ph9_keep = ph9_keep.rename(columns={"instrument": "inst",
                                     "delta_ofi": "ofi_delta_auc",
                                     "delta_vpin": "vpin_delta_auc",
                                     "delta_ofa": "ofa_delta_auc",
                                     "delta_dar": "dar_delta_auc"})

# Build the per-cell skeleton from synth so all 46 cells appear
base = synth[["inst", "bucket"]].copy()
base = base.merge(ph9_keep, on="inst", how="left")
# Bring per-cell DAR correlation, simple_edge, ml_edge from a12
a12_keep = a12[["inst", "bucket", "dar_predcorr", "simple_lr_edge", "ml_edge"]].copy()
a12_keep = a12_keep.rename(columns={"dar_predcorr": "dar_abs_corr",
                                      "simple_lr_edge": "simple_edge"})
a12_keep["dar_abs_corr"] = a12_keep["dar_abs_corr"].abs()
ia3 = base.merge(a12_keep, on=["inst", "bucket"], how="left")
# capture_ratio capped at 1.0
ia3["capture_ratio"] = (ia3["simple_edge"] / ia3["ml_edge"]).where(ia3["ml_edge"].abs() > 1e-6)
ia3["capture_ratio"] = ia3["capture_ratio"].clip(upper=1.0)
ia3["ml_minus_simple"] = ia3["ml_edge"] - ia3["simple_edge"]
# Round
for c in ["ofi_delta_auc", "vpin_delta_auc", "ofa_delta_auc", "dar_delta_auc",
           "dar_abs_corr", "simple_edge", "ml_edge", "capture_ratio", "ml_minus_simple"]:
    ia3[c] = ia3[c].round(4)

ia3 = ia3[["inst", "bucket", "ofi_delta_auc", "vpin_delta_auc", "ofa_delta_auc",
           "dar_delta_auc", "dar_abs_corr", "simple_edge", "ml_edge",
           "capture_ratio", "ml_minus_simple"]]
ia3 = ia3.sort_values("ml_edge", ascending=False).reset_index(drop=True)

ia3.to_csv(OUT / "ia_table_3.csv", index=False)
md = df_to_md(ia3, float_cols={c: ".4f" for c in ["ofi_delta_auc", "vpin_delta_auc",
              "ofa_delta_auc", "dar_delta_auc", "dar_abs_corr", "simple_edge",
              "ml_edge", "capture_ratio", "ml_minus_simple"]})
(OUT / "ia_table_3.md").write_text(
    "# Table IA.3: Per-Bucket Academic Signal Results (46 cells)\n\n"
    "Sorted by ML edge descending. Empty cells (3) correspond to "
    "cl/full_session, nq/full_session, es/full_session — excluded from "
    "the simple-LR signal pipeline due to memory limits during snapshot "
    "feature build.\n\n"
    "**Footnote:** Signal ΔAUC values (ofi/vpin/ofa/dar) are instrument-level "
    "from the full-session analysis (v3 phase9, broadcast to all buckets of "
    "the instrument); per-bucket predictive correlations (dar_abs_corr) and "
    "simple/ML edges are bucket-specific.\n\n"
    + md, encoding="utf-8")
n_complete = ia3["simple_edge"].notna().sum()
med_cap = ia3["capture_ratio"].median()
print(f"  rows: {len(ia3)} ({n_complete} with simple_edge; 3 OOM-excluded)")
print(f"  median capture ratio (capped at 1.0): {med_cap:.3f}")


# ============================================================
# IA.4 — Leakage Ablation Summary (top 5 features per T1/T2 cell)
# ============================================================
print("IA.4 — Leakage Ablation Summary")
# Identify T1/T2 cells (median_edge >= 0.10)
t12 = synth[synth["edge_median"] >= 0.10][["inst", "bucket", "edge_median"]].copy()
print(f"  T1+T2 cells (edge_median >= 0.10): {len(t12)}")

# Filter A9 to non-baseline rows for these cells
a9_real = a9[a9["feature_removed"] != "__BASELINE__"].copy()
parts = []
for _, c in t12.iterrows():
    sub = a9_real[(a9_real["inst"] == c["inst"]) & (a9_real["bucket"] == c["bucket"])]
    if len(sub) == 0:
        continue
    sub = sub.sort_values("pct_of_signal", ascending=False).head(5).copy()
    sub["inst"] = c["inst"]
    sub["bucket"] = c["bucket"]
    parts.append(sub)

ia4 = pd.concat(parts, ignore_index=True)
ia4 = ia4[["inst", "bucket", "feature_removed", "full_edge", "ablated_edge",
           "delta", "pct_of_signal"]].rename(columns={"feature_removed": "feature_name"})
for c in ["full_edge", "ablated_edge", "delta"]:
    ia4[c] = ia4[c].round(4)
ia4["pct_of_signal"] = ia4["pct_of_signal"].round(2)
# Sort: by inst, then bucket, then pct desc within
ia4 = ia4.sort_values(["inst", "bucket", "pct_of_signal"],
                       ascending=[True, True, False]).reset_index(drop=True)

ia4.to_csv(OUT / "ia_table_4.csv", index=False)
md = df_to_md(ia4, float_cols={"full_edge": ".4f", "ablated_edge": ".4f",
              "delta": ".4f", "pct_of_signal": ".2f"})
(OUT / "ia_table_4.md").write_text(
    "# Table IA.4: Leakage Ablation Summary — Top 5 features per T1/T2 cell\n\n"
    f"For each of the {len(t12)} cells with median edge ≥ 0.10 (T1 and T2 "
    "tiers), the five features whose individual removal causes the largest "
    "drop in test AUC. `pct_of_signal` is in **percent** (0-100): it is "
    "100 × (full_edge - ablated_edge) / full_edge.\n\n"
    "**Verdict:** No single feature exceeds 5% of total signal in any cell, "
    "supporting the conclusion that the predictive signal is distributed "
    "across many features rather than concentrated in any one feature with "
    "potential lookahead risk.\n\n"
    + md, encoding="utf-8")
max_pct = ia4["pct_of_signal"].max()
print(f"  rows: {len(ia4)} (= {len(t12)} cells x 5 features)")
print(f"  max pct_of_signal: {max_pct:.3f} (must be < 5.0)")
top_feat_counts = ia4["feature_name"].value_counts()
print(f"  most common top-5 features: {top_feat_counts.head(5).to_dict()}")


# ============================================================
# Final verification
# ============================================================
print("\n" + "=" * 60)
print("VERIFICATION SUMMARY")
print("=" * 60)
t1a = pd.read_csv(OUT / "ia_table_1a.csv")
print(f"IA.1a: {len(t1a)} rows (expect 46)")
print(f"  Tier counts: {t1a['tier'].value_counts().to_dict()}")
print(f"  Expected (~9, 8, 9, 11, 9 for T1/T2/T3/T4/T5):")
expected = {"T1": 9, "T2": 8, "T3": 9, "T4": 11, "T5": 9}
for tier, exp in expected.items():
    got = int((t1a["tier"] == tier).sum())
    flag = "OK" if abs(got - exp) <= 1 else f"DIFF {got} vs {exp}!"
    print(f"    {tier}: got {got}, expected {exp}  {flag}")

t1b = pd.read_csv(OUT / "ia_table_1b.csv")
print(f"\nIA.1b: {len(t1b)} rows (expect 46)")
print(f"  Mean range: {t1b['range'].mean():.4f}")

t3 = pd.read_csv(OUT / "ia_table_3.csv")
print(f"\nIA.3: {len(t3)} rows (expect 46)")
print(f"  With simple_edge: {t3['simple_edge'].notna().sum()} (expect 43)")
med_cap = t3["capture_ratio"].median()
print(f"  Median capture ratio: {med_cap:.3f} (expect ~0.895)")
if abs(med_cap - 0.895) > 0.02:
    print(f"    FLAG: differs by {med_cap - 0.895:+.3f}")
else:
    print(f"    OK")
print(f"  Cells with capture > 0.80: {(t3['capture_ratio'] > 0.80).sum()}")

t4 = pd.read_csv(OUT / "ia_table_4.csv")
print(f"\nIA.4: {len(t4)} rows (expect 17 cells x 5 = 85)")
print(f"  Max pct_of_signal (percent scale): {t4['pct_of_signal'].max():.3f}")
if t4['pct_of_signal'].max() >= 5.0:
    print(f"    FLAG: max >= 5.0 violates the no-domination claim")
else:
    print(f"    OK (< 5.0)")
print(f"  Most common top-3 features: {t4['feature_name'].value_counts().head(3).to_dict()}")

print(f"\n{len(list(OUT.iterdir()))} files in {OUT.resolve()}")
for f in sorted(OUT.iterdir()):
    print(f"  {f.name}")
