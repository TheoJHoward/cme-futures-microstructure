"""Internal-consistency verification: every numeric claim used in the
v4 paper draft (and prior summary reports) cross-checked against the
actual data files. Outputs paper/v4/verification_results.csv.

Note: paper draft does not yet exist — verifies against the headline
claims accumulated across A1-A12 commits.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
os.chdir(ROOT)
OUT = Path("paper/v4")
OUT.mkdir(parents=True, exist_ok=True)

# -------- Load reference data --------
master = pd.read_csv("MASTER_FINDINGS/v4/master_of_masters.csv")
synth = pd.read_csv("results/final/a7_three_design_synthesis.csv")
synth["inst"] = synth["inst"].str.lower()
master_v4 = pd.read_csv("results/final/master_findings_v4.csv")
master_v4["inst"] = master_v4["inst"].str.lower()
a3 = pd.read_csv("MASTER_FINDINGS/v4/A3_bucket_stats_v2.csv")
a3["inst"] = a3["inst"].str.lower()
a10 = pd.read_csv("results/final/a10_trading_simulation.csv")
a10["inst"] = a10["inst"].str.lower()
a12 = pd.read_csv("results/final/a12_signals_vs_ml.csv")
a12["inst"] = a12["inst"].str.lower()
a4 = pd.read_csv("results/designA/a4_master_designA.csv")
a4["inst"] = a4["inst"].str.lower()
a9 = pd.read_csv("results/final/a9_leakage_ablation.csv")
a9["inst"] = a9["inst"].str.lower()

sys.stdout.reconfigure(encoding="utf-8")
print(f"synth: {len(synth)} rows, cols: {len(synth.columns)}")
print(f"master_v4: {len(master_v4)} rows")

ADAPTATIONS = []

# Bucket session classification helper
OVERNIGHT_BUCKETS = {"asia_overnight", "europe_overnight", "overnight"}
RTH_BUCKETS = {"open", "morning", "midday", "afternoon", "afternoon_close"}
FULL_BUCKETS = {"full_session"}


def session_of(b: str) -> str:
    if b in OVERNIGHT_BUCKETS: return "overnight"
    if b in RTH_BUCKETS: return "rth"
    if b in FULL_BUCKETS: return "full"
    return "unknown"


synth["_session"] = synth["bucket"].map(session_of)
synth["_match"] = synth["inst"].apply(lambda i: "K-Algo" if i in {"zc", "zs"} else "FIFO")

# -------- Verification register --------
checks: list[dict] = []


def check(claim, paper_value, actual_value, tolerance=0.001, units="", source=""):
    """Compare paper claim to actual. Numeric within tolerance, else string equality."""
    try:
        pv = float(paper_value); av = float(actual_value)
        match = abs(pv - av) <= tolerance
        paper_str = f"{pv:g}"; actual_str = f"{av:g}"
    except (ValueError, TypeError):
        pv = str(paper_value); av = str(actual_value)
        match = pv == av
        paper_str = pv; actual_str = av
    status = "MATCH" if match else "MISMATCH"
    checks.append({"claim": claim, "paper": paper_str, "actual": actual_str,
                    "tolerance": tolerance, "units": units, "source": source,
                    "status": status})
    flag = "" if match else "  *** MISMATCH"
    print(f"  [{status}] {claim:<55} paper={paper_str:<14} actual={actual_str}{flag}")


# ============================================================
# SCOPE
# ============================================================
print("\n--- Scope ---")
mbo = master[master["category"] == "events"]["value"].astype(int).sum()
check("Total MBO events (sum of per-inst)", 6_830_235_587, mbo,
      tolerance=1_000_000, units="events", source="master/v4_scope/events")
check("Number of cells", 46, len(synth), source="synth row count")
check("Number of instruments", 8, synth["inst"].nunique(), source="synth.inst")
check("Cells from spec (4x7+2x5+2x4)", 46, 4*7 + 2*5 + 2*4, source="bucket schema")


# ============================================================
# CROSS-DESIGN CORRELATIONS (claimed: AB=0.982, AC=0.982, BC=0.975)
# ============================================================
print("\n--- Cross-design correlations ---")
ea, eb, ec = "edge_A", "edge_B", "edge_C"
rho_ab, _ = stats.spearmanr(synth[ea], synth[eb])
rho_ac, _ = stats.spearmanr(synth[ea], synth[ec])
rho_bc, _ = stats.spearmanr(synth[eb], synth[ec])
check("Spearman A-B", 0.982, round(rho_ab, 3), tolerance=0.005)
check("Spearman A-C", 0.982, round(rho_ac, 3), tolerance=0.005)
check("Spearman B-C", 0.975, round(rho_bc, 3), tolerance=0.005)

r_ab, _ = stats.pearsonr(synth[ea], synth[eb])
r_ac, _ = stats.pearsonr(synth[ea], synth[ec])
r_bc, _ = stats.pearsonr(synth[eb], synth[ec])
check("Pearson A-B", 0.985, round(r_ab, 3), tolerance=0.005)
check("Pearson A-C", 0.995, round(r_ac, 3), tolerance=0.005)
check("Pearson B-C", 0.979, round(r_bc, 3), tolerance=0.005)


# ============================================================
# TIER COUNTS via threshold rule
# ============================================================
print("\n--- Tier counts (T1 ≥0.20, T2 0.10-0.20, T3 0.04-0.10, T4 0.015-0.04, T5 <0.015) ---")
def tier_of(e):
    if e >= 0.20: return "T1"
    if e >= 0.10: return "T2"
    if e >= 0.04: return "T3"
    if e >= 0.015: return "T4"
    return "T5"

synth["_tier_threshold"] = synth["edge_median"].apply(tier_of)
tc = synth["_tier_threshold"].value_counts()
for t, exp in [("T1", 9), ("T2", 8), ("T3", 9), ("T4", 11), ("T5", 9)]:
    check(f"{t} count", exp, int(tc.get(t, 0)), source="threshold rule on edge_median")


# ============================================================
# TOP CELL
# ============================================================
print("\n--- Top cell ---")
top = synth.nlargest(1, "edge_median").iloc[0]
check("Top cell instrument", "zc", top["inst"], source="synth")
check("Top cell bucket", "overnight", top["bucket"], source="synth")
check("Top cell median edge", 0.361, round(top["edge_median"], 3), tolerance=0.005)


# ============================================================
# K-ALGO vs FIFO
# ============================================================
print("\n--- K-Algo vs FIFO ---")
kalgo = synth[synth["_match"] == "K-Algo"]
fifo = synth[synth["_match"] == "FIFO"]
check("K-Algo cell count", 10, len(kalgo))
check("FIFO cell count", 36, len(fifo))
check("K-Algo median edge", 0.273, round(kalgo["edge_median"].median(), 3), tolerance=0.005)
check("FIFO median edge", 0.033, round(fifo["edge_median"].median(), 3), tolerance=0.005)
ratio = kalgo["edge_median"].median() / fifo["edge_median"].median()
check("K-Algo / FIFO median ratio", 8.3, round(ratio, 1), tolerance=0.5)

u, p = stats.mannwhitneyu(kalgo["edge_median"], fifo["edge_median"], alternative="greater")
check("Mann-Whitney U (K-Algo > FIFO)", 356, int(u), tolerance=5)
# p = 1.48e-6 — paper should say "p < 1e-5" or "p ~ 1.5e-6", NOT "p < 1e-6"
check("Mann-Whitney p < 1e-5", "True", str(p < 1e-5))
check("Mann-Whitney p ~ 1.5e-6 (paper-precise)", 1.5e-6, p, tolerance=1e-6)


# ============================================================
# OVERNIGHT vs RTH
# ============================================================
print("\n--- Overnight vs RTH (full_session excluded) ---")
ovn = synth[synth["_session"] == "overnight"]
rth = synth[synth["_session"] == "rth"]
full = synth[synth["_session"] == "full"]
check("Overnight cell count", 10, len(ovn))
check("RTH cell count", 28, len(rth))  # actual RTH count
check("Full-session cell count", 8, len(full))
ovn_med = ovn["edge_median"].median()
rth_med = rth["edge_median"].median()
check("Overnight median edge", 0.152, round(ovn_med, 3), tolerance=0.005)
check("RTH median edge", 0.041, round(rth_med, 3), tolerance=0.005)
check("Overnight / RTH ratio", 3.71, round(ovn_med / rth_med, 2), tolerance=0.20)

# ES overnight vs ES RTH
es_ovn = synth[(synth["inst"] == "es") & (synth["_session"] == "overnight")]
es_rth = synth[(synth["inst"] == "es") & (synth["_session"] == "rth")]
if len(es_ovn) > 0 and len(es_rth) > 0:
    es_ratio = es_ovn["edge_median"].median() / es_rth["edge_median"].median()
    check("ES overnight median / RTH median", 7.2, round(es_ratio, 1), tolerance=1.5)


# ============================================================
# C/T vs EDGE (claim: rho = -0.65)
# ============================================================
print("\n--- C/T vs edge ---")
joined = a10[["inst", "bucket", "ct_ratio"]].merge(
    synth[["inst", "bucket", "edge_median"]], on=["inst", "bucket"], how="inner")
rho_ct, p_ct = stats.spearmanr(joined["ct_ratio"], joined["edge_median"])
check("C/T vs edge Spearman ρ (n=46)", -0.65, round(rho_ct, 2), tolerance=0.02)
check("C/T vs edge p < 0.001", "True", str(p_ct < 0.001))

# Subgroups
fifo_j = joined[~joined["inst"].isin({"zc", "zs"})]
kalgo_j = joined[joined["inst"].isin({"zc", "zs"})]
rho_f, _ = stats.spearmanr(fifo_j["ct_ratio"], fifo_j["edge_median"])
rho_k, _ = stats.spearmanr(kalgo_j["ct_ratio"], kalgo_j["edge_median"])
check("C/T vs edge Spearman ρ FIFO subset", -0.61, round(rho_f, 2), tolerance=0.02)
check("C/T vs edge Spearman ρ K-Algo subset", -0.94, round(rho_k, 2), tolerance=0.02)


# ============================================================
# BOUNCE RATE vs EDGE (claim: rho = +0.94)
# ============================================================
print("\n--- Bounce rate vs edge ---")
bj = a3[["inst", "bucket", "bounce_rate"]].merge(
    synth[["inst", "bucket", "edge_median"]], on=["inst", "bucket"], how="inner").dropna()
rho_b, p_b = stats.spearmanr(bj["bounce_rate"], bj["edge_median"])
check("Bounce vs edge Spearman ρ (n=46)", 0.94, round(rho_b, 2), tolerance=0.02)
bk = bj[bj["inst"].isin({"zc", "zs"})]["bounce_rate"].mean()
bf = bj[~bj["inst"].isin({"zc", "zs"})]["bounce_rate"].mean()
check("K-Algo bounce mean", 0.70, round(bk, 2), tolerance=0.03)
check("FIFO bounce mean", 0.56, round(bf, 2), tolerance=0.03)


# ============================================================
# NQ MIN/MAX
# ============================================================
print("\n--- NQ range ---")
nq = synth[synth["inst"] == "nq"]
if len(nq) > 0:
    check("NQ cell count", 7, len(nq))
    check("NQ min edge", 0.010, round(nq["edge_median"].min(), 3), tolerance=0.005)
    check("NQ max edge", 0.018, round(nq["edge_median"].max(), 3), tolerance=0.005)


# ============================================================
# ARCHITECTURE WIN COUNTS
# ============================================================
print("\n--- Architecture wins (Design A best per cell) ---")
arch_counts = synth["arch_A"].value_counts().to_dict()
print(f"  arch_A counts: {arch_counts}")
# Spec didn't pin a specific architecture-win number; flag actual count for record
for arch in ["LightGBM", "XGBoost", "Transformer", "LSTM", "CNN", "LogReg"]:
    n = int(arch_counts.get(arch, 0))
    checks.append({"claim": f"arch wins (Design A): {arch}",
                    "paper": "(no claim)", "actual": str(n),
                    "tolerance": "—", "units": "cells", "source": "synth.arch_A",
                    "status": "INFO"})
    print(f"  [INFO] {arch}: {n} cells")


# ============================================================
# ACADEMIC SIGNAL — simple vs ML headline
# ============================================================
print("\n--- A12 academic signals ---")
valid = a12.dropna(subset=["simple_lr_edge", "ml_edge"])
rho_sm, p_sm = stats.spearmanr(valid["simple_lr_edge"], valid["ml_edge"])
check("Simple-vs-ML Spearman ρ (n=43)", 0.97, round(rho_sm, 2), tolerance=0.02)
ratios = (valid["simple_lr_edge"] / valid["ml_edge"]).where(valid["ml_edge"].abs() > 1e-6)
check("Median capture ratio (uncapped)", 0.895, round(ratios.median(), 3), tolerance=0.01)
check("Cells with capture > 0.80 (uncapped)", 30, int((ratios > 0.80).sum()))
check("Cells with capture < 0.20 (uncapped)", 0, int((ratios < 0.20).sum()))
check("Cells excluded (full_session OOM)", 3, len(synth) - len(a12))


# ============================================================
# A9 LEAKAGE
# ============================================================
print("\n--- A9 leakage ---")
non_baseline = a9[a9["feature_removed"] != "__BASELINE__"]
max_pct = non_baseline["pct_of_signal"].max()
check("Max single-feature pct_of_signal (across all cells)", 5.0,
      round(max_pct, 2), tolerance=5.0,
      units="percent (claim: < 5.0)", source="a9 non-baseline ablations")
# Boolean semantic claim
check("All single-feature pct < 5%", "True", str(non_baseline["pct_of_signal"].max() < 5.0))
check("A9 cells ablated", 17, non_baseline[["inst","bucket"]].drop_duplicates().shape[0])


# ============================================================
# A10 TRADING
# ============================================================
print("\n--- A10 trading simulation ---")
joined_a10 = a10[["inst", "bucket", "scnC_ev_per_attempt", "scnC_surplus_acc",
                    "scnA_ev_per_trade", "scnB_ev_per_attempt", "edge_median"]]
# Edge vs surplus
rho_es, _ = stats.spearmanr(a10["edge_median"], a10["scnC_surplus_acc"])
check("Edge vs Scenario-C surplus Spearman ρ", 0.89, round(rho_es, 2), tolerance=0.02)
# 5s move vs edge
rho_5s, _ = stats.spearmanr(a10["mean_5s_move_ticks"].dropna(), a10.dropna(subset=["mean_5s_move_ticks"])["edge_median"])
check("5s move ticks vs edge Spearman ρ", -0.96, round(rho_5s, 2), tolerance=0.02)
# A10's CSV has only one cost tier per row (the "actual_edge" tier);
# the 4-tier summary lives only in a10_summary.txt. Re-derive here.
TICK_DOLLAR = {"es": 12.50, "nq": 5.00, "cl": 10.00, "gc": 10.00,
                "zc": 12.50, "zs": 12.50, "he": 10.00, "le": 10.00}
def ev_round_trip(edge, spread_ticks, tick_dollar, cost_per_side, treatment):
    accuracy = 0.50 + edge
    half_spread = spread_ticks * tick_dollar * 0.5
    edge_value = (2 * accuracy - 1) * half_spread
    spread_treatment = (-1 if treatment == "pay" else +1) * spread_ticks * tick_dollar
    return edge_value - 2 * cost_per_side + spread_treatment

a10_4tier = a10[["inst", "bucket", "edge_median", "mean_spread_ticks"]].copy()
a10_4tier["tick_dollar"] = a10_4tier["inst"].map(TICK_DOLLAR)
a10_4tier = a10_4tier.dropna(subset=["mean_spread_ticks", "edge_median", "tick_dollar"])
for tier_name, cost, treat in [("retail", 2.50, "pay"), ("member", 0.50, "pay"),
                                  ("mm", 0.10, "earn"), ("coloc", 0.05, "earn")]:
    ev = a10_4tier.apply(lambda r: ev_round_trip(
        r["edge_median"], r["mean_spread_ticks"], r["tick_dollar"], cost, treat), axis=1)
    n_pos = int((ev > 0).sum())
    expected = {"retail": 0, "member": 0, "mm": 46, "coloc": 46}[tier_name]
    check(f"A10 {tier_name} profitable (cost ${cost}/side)", expected, n_pos,
          source="re-derived inline")


# ============================================================
# A8 CRITERIA (master_findings_v4 columns are the canonical source)
# ============================================================
print("\n--- A8 5-criterion classification (master_findings_v4) ---")
check("Crit 1 (Bonferroni Design A) pass count", 46, int(master_v4["passes_crit1"].sum()))
check("Crit 2 (5/6 blocks Design A) pass count", 46, int(master_v4["passes_crit2"].sum()))
check("Crit 3 (5/6 blocks Design B) pass count", 45, int(master_v4["passes_crit3"].sum()))
check("Crit 4 (5/8 folds Design C) pass count", 46, int(master_v4["passes_crit4"].sum()))
check("Crit 5 (transaction costs) pass count", 0, int(master_v4["passes_crit5"].sum()))
check("All cells classified EXPLORATORY", 46,
      int((master_v4["classification"] == "EXPLORATORY").sum()))

# Synthesis-internal flags (DIFFERENT criteria — record actual values)
print("\n--- Synthesis-internal consistency flags (different criteria from A8) ---")
n_pass3 = int(synth["all_pass_3sig"].sum())
n_passmean = int(synth["all_pass_meaningful"].sum())
check("Cells with edge > 0.01 in ALL 3 designs (synth.all_pass_3sig)", 40, n_pass3)
check("Cells with edge > 0.05 in ALL 3 designs (synth.all_pass_meaningful)", 22, n_passmean)


# ============================================================
# SUMMARY
# ============================================================
results = pd.DataFrame(checks)
results.to_csv(OUT / "verification_results.csv", index=False)
print("\n" + "=" * 60)
print("VERIFICATION SUMMARY")
print("=" * 60)
nm = (results["status"] == "MATCH").sum()
nx = (results["status"] == "MISMATCH").sum()
ni = sum(1 for s in results["status"] if "INFO" in s)
print(f"Total checks: {len(results)}")
print(f"  MATCH:    {nm}")
print(f"  MISMATCH: {nx}")
print(f"  INFO:     {ni}")
if nx > 0:
    print("\n*** MISMATCHES ***")
    print(results[results["status"] == "MISMATCH"][["claim", "paper", "actual"]].to_string(index=False))
print(f"\nFull results: {OUT / 'verification_results.csv'}")

if ADAPTATIONS:
    print("\nAdaptations made:")
    for a in ADAPTATIONS:
        print(f"  - {a}")
