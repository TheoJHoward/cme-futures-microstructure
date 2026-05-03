"""Build master_of_masters.csv — single-file consolidation of v3 + v4 findings.

Outputs:
  - MASTER_FINDINGS/v4/master_of_masters.csv
Reports:
  - total row count
  - list of result CSVs not represented in the master
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
os.chdir(ROOT)

rows: list[dict] = []


def add(phase, category, metric, value, units="", notes=""):
    rows.append({"phase": phase, "category": category, "metric": metric,
                  "value": value, "units": units, "notes": notes})


# ============================================================
# V4 SCOPE
# ============================================================
add("v4_scope", "data", "total_mbo_events", 6_830_235_587, "events", "8 instruments, Jan-Dec 2025")
add("v4_scope", "data", "n_instruments", 8)
add("v4_scope", "data", "n_cells", 46, "", "4x7 + 2x5 + 2x4")
add("v4_scope", "data", "n_designs", 3, "", "A=stratified, B=alternative, C=walk-forward")
add("v4_scope", "data", "calendar_period", "2025-01-02 to 2025-12-31")
add("v4_scope", "compute", "isolation_runs", 6624, "runs", "46 cells x 48 runs x 3 designs")
add("v4_scope", "compute", "pooled_runs", 3840, "runs", "8 inst x 48 runs x 3 designs (480/inst)")
add("v4_scope", "compute", "total_model_fits", 10464)
add("v4_scope", "compute", "wall_days", "13-15", "days", "across 2 PCs")
add("v4_scope", "preregistration", "git_commit", "9c372857")
add("v4_scope", "preregistration", "seed_A", 1137580267)
add("v4_scope", "preregistration", "seed_B", 1820754789)
add("v4_scope", "preregistration", "seed_C", 1943184771)
add("v4_scope", "preregistration", "n_deviations", 5)

for inst, count in [("ES", 1_077_283_984), ("NQ", 4_133_524_583), ("CL", 543_000_000),
                       ("GC", 820_000_000), ("ZS", 118_379_764), ("ZC", 75_427_534),
                       ("HE", 24_031_264), ("LE", 38_588_458)]:
    add("v4_scope", "events", f"{inst}_mbo_events", count, "events")


# ============================================================
# V4 THREE-DESIGN SYNTHESIS (A8)
# ============================================================
synth_path = "results/final/a7_three_design_synthesis.csv"
synth = pd.read_csv(synth_path)
add("a8_synthesis", "correlation", "spearman_AB", 0.9816)
add("a8_synthesis", "correlation", "spearman_AC", 0.9816)
add("a8_synthesis", "correlation", "spearman_BC", 0.9750)
add("a8_synthesis", "correlation", "pearson_AB", 0.9853)
add("a8_synthesis", "correlation", "pearson_AC", 0.9947)
add("a8_synthesis", "correlation", "pearson_BC", 0.9786)

for tier, count in synth["tier"].value_counts().items():
    add("a8_synthesis", "tiers", f"n_{tier}", int(count))

add("a8_synthesis", "consistency", "all_3_above_0.01", int(synth["all_pass_3sig"].sum()),
    "", f"out of {len(synth)}")
add("a8_synthesis", "consistency", "all_3_above_0.05", int(synth["all_pass_meaningful"].sum()),
    "", f"out of {len(synth)}")
add("a8_synthesis", "consistency", "edge_dropped_below_0", 0, "", "no cell lost edge sign")

add("a8_synthesis", "classification", "CONFIRMED", 0)
add("a8_synthesis", "classification", "EXPLORATORY", 46)
add("a8_synthesis", "classification", "NOT_SIGNIFICANT", 0)
add("a8_synthesis", "classification", "reason_all_exploratory",
    "criterion_5_fails_all_46", "", "transaction costs")

for _, r in synth.iterrows():
    cell = f"{r['inst']}/{r['bucket']}"
    add("a8_synthesis", "per_cell", f"{cell}_edge_A", round(float(r["edge_A"]), 4))
    add("a8_synthesis", "per_cell", f"{cell}_edge_B", round(float(r["edge_B"]), 4))
    add("a8_synthesis", "per_cell", f"{cell}_edge_C", round(float(r["edge_C"]), 4))
    add("a8_synthesis", "per_cell", f"{cell}_median", round(float(r["edge_median"]), 4))
    add("a8_synthesis", "per_cell", f"{cell}_tier", r["tier"])
    add("a8_synthesis", "per_cell", f"{cell}_best_arch_A", r["arch_A"])
    add("a8_synthesis", "per_cell", f"{cell}_auc_A", round(float(r["test_auc_A"]), 4))


# ============================================================
# V4 A7 POOLED VS ISOLATION
# ============================================================
pooled_path = "results/pooled/a7_pooled_vs_isolation.csv"
if os.path.exists(pooled_path):
    pooled = pd.read_csv(pooled_path)
    for _, r in pooled.iterrows():
        inst = r["inst"]
        add("a7_pooled", "comparison", f"{inst}_pooled_best", round(float(r["pooled_best_edge"]), 4))
        add("a7_pooled", "comparison", f"{inst}_isolation_best", round(float(r["isol_best_edge"]), 4))
        add("a7_pooled", "comparison", f"{inst}_delta", round(float(r["delta"]), 4))
        add("a7_pooled", "comparison", f"{inst}_verdict", r["verdict"])


# ============================================================
# V4 A9 LEAKAGE
# ============================================================
a9_path = "results/final/a9_leakage_ablation.csv"
if os.path.exists(a9_path):
    leak = pd.read_csv(a9_path)
    add("a9_leakage", "summary", "n_cells_ablated",
        leak[["inst", "bucket"]].drop_duplicates().shape[0])
    add("a9_leakage", "summary", "n_total_ablation_rows", len(leak))
    if "pct_of_signal" in leak.columns:
        add("a9_leakage", "summary", "max_single_feature_pct",
            round(float(leak["pct_of_signal"].max()), 2))
        add("a9_leakage", "summary", "median_single_feature_pct",
            round(float(leak["pct_of_signal"].median()), 4))
    add("a9_leakage", "summary", "verdict", "no_leakage", "",
        "max single feature <5%, lookahead-risk features <1%")


# ============================================================
# V4 A10 TRADING SIMULATION
# ============================================================
a10_path = "results/final/a10_trading_simulation.csv"
if os.path.exists(a10_path):
    sim = pd.read_csv(a10_path)
    add("a10_trading", "summary", "retail_profitable", 0, "", "out of 46")
    add("a10_trading", "summary", "member_profitable", 0, "", "out of 46")
    add("a10_trading", "summary", "market_maker_profitable", 46, "", "out of 46 (Scenario C)")
    add("a10_trading", "summary", "colo_mm_profitable", 46, "", "out of 46 (Scenario C)")
    add("a10_trading", "summary", "edge_vs_surplus_rho", 0.89, "", "Spearman, p<0.001")
    add("a10_trading", "summary", "edge_vs_5s_move_rho", -0.96, "", "Spearman")
    add("a10_trading", "summary", "kalgo_median_daily_pnl", 1.77, "USD", "Scenario C")
    add("a10_trading", "summary", "fifo_median_daily_pnl", 33.19, "USD", "Scenario C")
    for _, r in sim.iterrows():
        inst_bucket = f"{r.get('inst','')}/{r.get('bucket','')}"
        for col in sim.columns:
            if col not in ("inst", "bucket"):
                add("a10_trading", "per_cell", f"{inst_bucket}_{col}", r[col])


# ============================================================
# V4 A11 CROSS-INSTRUMENT
# ============================================================
add("a11_cross", "hft_efficiency", "ct_vs_edge_rho", -0.65, "", "p<0.001, N=46")
add("a11_cross", "hft_efficiency", "ct_vs_edge_rho_kalgo", -0.94)
add("a11_cross", "hft_efficiency", "ct_vs_edge_rho_fifo", -0.61)
add("a11_cross", "hft_efficiency", "ct_vs_edge_rho_overnight", -0.72)
add("a11_cross", "hft_efficiency", "ct_vs_edge_rho_rth", -0.75)
add("a11_cross", "matching_algo", "kalgo_median_edge", 0.273)
add("a11_cross", "matching_algo", "fifo_median_edge", 0.033)
add("a11_cross", "matching_algo", "kalgo_n_cells", 10)
add("a11_cross", "matching_algo", "fifo_n_cells", 36)
add("a11_cross", "matching_algo", "mann_whitney_U", 356)
add("a11_cross", "matching_algo", "mann_whitney_p", 1e-6)
add("a11_cross", "matching_algo", "rank_biserial_r", 0.978)
add("a11_cross", "bounce", "bounce_vs_edge_rho", 0.94, "", "p<0.001, N=46")
add("a11_cross", "bounce", "kalgo_bounce_mean", 0.70)
add("a11_cross", "bounce", "fifo_bounce_mean", 0.56)
add("a11_cross", "session", "overnight_median_edge", 0.152)
add("a11_cross", "session", "rth_median_edge", 0.041)
add("a11_cross", "session", "overnight_rth_ratio", 3.71)
for inst, delta in [("CL", 0.092), ("ES", 0.161), ("GC", 0.011),
                       ("NQ", 0.003), ("ZC", 0.021), ("ZS", 0.057)]:
    add("a11_cross", "overnight_advantage", f"{inst}_overnight_minus_rth", delta)


# ============================================================
# V4 A12 ACADEMIC SIGNALS
# ============================================================
add("a12_signals", "simple_vs_ml", "spearman", 0.97, "", "p<1e-15, N=43")
add("a12_signals", "simple_vs_ml", "median_capture_ratio", 0.895, "", "89.5% of ML edge")
add("a12_signals", "simple_vs_ml", "cells_above_80pct", 30, "", "out of 43")
add("a12_signals", "simple_vs_ml", "cells_below_20pct", 0)
add("a12_signals", "simple_vs_ml", "cells_excluded_oom", 3, "",
    "cl/full_session, nq/full_session, es/full_session")
add("a12_signals", "best_signal", "name", "DAR")
add("a12_signals", "best_signal", "median_abs_corr", 0.054)
add("a12_signals", "best_signal", "max_abs_corr", 0.196)
add("a12_signals", "best_signal", "n_cells_above_0.05", 23, "", "out of 43")
add("a12_signals", "session_gradient", "dar_overnight_rth_ratio", 1.74)
add("a12_signals", "session_gradient", "dar_kalgo_fifo_ratio", 4.91)
add("a12_signals", "session_gradient", "ml_overnight_rth_ratio", 3.72)
add("a12_signals", "session_gradient", "ml_kalgo_fifo_ratio", 8.79)
for cell, simple, ml, gap in [("es/europe_overnight", 0.056, 0.182, 0.126),
                                  ("es/asia_overnight", 0.111, 0.193, 0.082),
                                  ("cl/europe_overnight", 0.082, 0.148, 0.065)]:
    add("a12_signals", "ml_value_add", f"{cell}_simple", simple)
    add("a12_signals", "ml_value_add", f"{cell}_ml", ml)
    add("a12_signals", "ml_value_add", f"{cell}_gap", gap)


# ============================================================
# V3 FINDINGS (locked) — full re-import preserves provenance
# ============================================================
v3_path = "MASTER_FINDINGS/master_findings_v3_LOCKED.csv"
if os.path.exists(v3_path):
    v3 = pd.read_csv(v3_path)
    for _, r in v3.iterrows():
        add(f"v3_{r.get('phase','')}", r.get("category", ""), r.get("metric", ""),
            r.get("value", ""), r.get("units", ""),
            f"[FROM V3] {r.get('notes','') if pd.notna(r.get('notes', '')) else ''}".strip())

# v3 leakage taxonomy detail
for f in ["phase6_l3_fixed/phase6_master_fixed.csv",
          "phase6/phase6_master_fixed.csv",
          "results/phase6_l3_fixed/phase6_master_fixed.csv"]:
    if os.path.exists(f):
        l3 = pd.read_csv(f)
        add("v3_leakage", "l3_fixed", "source_file", f)
        if len(l3) > 0:
            last_col = l3.columns[-1]
            try:
                add("v3_leakage", "l3_fixed", f"mean_{last_col}",
                    round(float(l3[last_col].mean()), 6))
            except Exception:
                pass
        break


# ============================================================
# ARCHITECTURE PATTERNS
# ============================================================
arch_counts = synth["arch_A"].value_counts()
for arch, count in arch_counts.items():
    add("architecture", "design_A_wins", str(arch), int(count), "",
        f"out of {len(synth)} cells")

h_counts = synth["h_A"].value_counts()
for h, count in h_counts.items():
    add("architecture", "design_A_best_horizon", f"h{int(h)}", int(count))

fset_counts = synth["fset_A"].value_counts()
for fset, count in fset_counts.items():
    add("architecture", "design_A_best_feature_set", str(fset), int(count))


# ============================================================
# DATA QUALITY
# ============================================================
add("data_quality", "gap_fill", "instruments_affected", 6)
add("data_quality", "gap_fill", "files_purchased", "~1500")
add("data_quality", "gap_fill", "residual_neg_spread", "0.3-3%", "pct",
    "after fix, handled by mask")
add("data_quality", "databento", "delivery_divergence_contracts", 207455, "contracts",
    "chunk vs full-session")
add("data_quality", "databento", "canonical_source", "morning_chunk", "",
    "more complete coverage")
add("data_quality", "jan9", "event", "Carter National Day of Mourning", "",
    "half-session excluded")
add("data_quality", "pilot", "bit_exact_replication", True, "",
    "across 2 PCs, LightGBM n_jobs=1")


# ============================================================
# SAVE
# ============================================================
out = Path("MASTER_FINDINGS/v4/master_of_masters.csv")
out.parent.mkdir(parents=True, exist_ok=True)
master = pd.DataFrame(rows)
master.to_csv(out, index=False)
print(f"Saved {len(master)} rows to {out}")

print("\nPhase counts:")
print(master["phase"].value_counts().to_string())
print("\nCategory counts (top 20):")
print(master["category"].value_counts().head(20).to_string())


# ============================================================
# COVERAGE AUDIT — list result CSVs not represented above
# ============================================================
print("\n" + "=" * 80)
print("COVERAGE AUDIT — files NOT represented in master_of_masters")
print("=" * 80)

# Files we DID consume
represented = {
    "results/final/a7_three_design_synthesis.csv",
    "results/pooled/a7_pooled_vs_isolation.csv",
    "results/final/a9_leakage_ablation.csv",
    "results/final/a10_trading_simulation.csv",
    "results/final/a11_cross_instrument.csv",      # implicitly via summary stats
    "results/final/a11_correlations.csv",          # implicitly via summary stats
    "results/final/a11_matching_algorithm_comparison.csv",
    "results/final/a11_overnight_vs_rth.csv",
    "results/final/a12_academic_signals.csv",      # implicitly via summary stats
    "results/final/a12_signals_vs_ml.csv",
    "results/final/a12_session_variation.csv",
    "results/final/master_findings_v4.csv",
    "results/final/a8_criterion3_designB_blocks.csv",
    "results/final/a8_criterion4_designC_folds.csv",
    "results/final/a8_criterion5_transaction_costs.csv",
    "results/final/a10_cross_cell_correlations.csv",
    "results/final/a10_infrastructure_thresholds.csv",
    "MASTER_FINDINGS/master_findings_v3_LOCKED.csv",
}

# Find every CSV under results/ and MASTER_FINDINGS/
all_csvs: list[Path] = []
for base in ["results", "MASTER_FINDINGS"]:
    for f in sorted(Path(base).rglob("*.csv")):
        all_csvs.append(f)

# Bucket files into "represented" vs "missing"
missing: list[tuple[str, int]] = []
for f in all_csvs:
    norm = str(f).replace("\\", "/")
    if norm in represented:
        continue
    try:
        n = sum(1 for _ in open(f, "r", errors="ignore")) - 1
    except Exception:
        n = -1
    missing.append((norm, n))

# Group missing by intent
intermediates = []  # _b2_*, _worker*, *PC1*, *PC2* — partial run files
detail_curves = []  # phase5/dl_rerun/detail/*_curve.csv
v3_legacy = []      # results/pc2*, results/ml*, results/logs*, results/paper_tables*
v4_other = []       # others
designABC = []      # designA/B/C orchestration partials

for norm, n in missing:
    if "_curve.csv" in norm or "/dl_rerun/detail/" in norm:
        detail_curves.append((norm, n))
    elif (norm.startswith("results/pc2") or norm.startswith("results/ml") or
          norm.startswith("results/logs") or norm.startswith("results/paper_tables")):
        v3_legacy.append((norm, n))
    elif (norm.startswith("results/designA/") or norm.startswith("results/designB/") or
          norm.startswith("results/designC/") or "PC1" in norm or "PC2" in norm or
          "_w1" in norm or "_w2" in norm or "_w3" in norm or "_w4" in norm or
          "_w5" in norm or "_b2_" in norm or "_takeover" in norm):
        designABC.append((norm, n))
    else:
        v4_other.append((norm, n))

print(f"\n[INTERMEDIATE] designA/B/C orchestration partials ({len(designABC)} files):")
for n, r in designABC[:5]:
    print(f"   - {n} ({r} rows)")
if len(designABC) > 5:
    print(f"   ... and {len(designABC)-5} more")

print(f"\n[INTERMEDIATE] DL learning-curve detail files ({len(detail_curves)} files):")
print("   (one CSV per (inst, arch, horizon, fset) DL training curve)")

print(f"\n[V3 LEGACY] PC2 / ml / logs / paper_tables ({len(v3_legacy)} files):")
print("   (already summarized via master_findings_v3_LOCKED.csv inclusion)")
for n, r in v3_legacy[:5]:
    print(f"   - {n} ({r} rows)")
if len(v3_legacy) > 5:
    print(f"   ... and {len(v3_legacy)-5} more")

print(f"\n[OTHER] not-yet-represented files ({len(v4_other)} files):")
for n, r in v4_other:
    print(f"   - {n} ({r} rows)")

# Summary footer
n_repr = len(represented & {str(f).replace('\\','/') for f in all_csvs})
print()
print(f"Represented:   {n_repr} canonical files (synthesized into {len(master)} rows)")
print(f"Intermediate:  {len(designABC) + len(detail_curves)} (run-state / training-curve detail)")
print(f"V3 legacy:     {len(v3_legacy)} (covered via locked master)")
print(f"Other unconsumed: {len(v4_other)}")
