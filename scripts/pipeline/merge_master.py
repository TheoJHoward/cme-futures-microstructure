# Merge shuffle fix results into corrected master table — last confirmed working 2026-04-04
"""Merge shuffle fix results into corrected master table."""
from __future__ import annotations

import sys, os
_sp = os.path.join(sys.prefix, "Lib", "site-packages")
if _sp not in sys.path:
    sys.path.insert(0, _sp)

import json
import numpy as np
import pandas as pd
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")

RESULTS = Path(r"C:\Users\ttbea\OneDrive\Desktop\MBO_2025\results")

# Load shuffle fix results
all_results = []
for batch in ["batch1", "batch2"]:
    with open(RESULTS / f"shuffle_fix_{batch}.json") as f:
        all_results.extend(json.load(f))

# Load original results for ablation data
with open(RESULTS / "ml_cross_instrument.json") as f:
    orig_results = json.load(f)
orig_by_inst = {r["instrument"]: r for r in orig_results}

# Build master table
rows = []
for r in sorted(all_results, key=lambda x: x["ct_ratio"]):
    inst = r["instrument"]
    orig = orig_by_inst.get(inst, {})
    ablation = orig.get("ablation", {})

    row = {
        "Instrument": inst,
        "C/T Ratio": r["ct_ratio"],
        "Matching": r["matching"],
        "Val AUC": r["val_auc"],
        "Test AUC": r["test_auc"],
        "Old Shuffle AUC": r["old_shuffle_auc"],
        "Fixed Shuffle Mean": r["fixed_shuffle_mean"],
        "Fixed Shuffle Std": r["fixed_shuffle_std"],
        "True Edge": r["true_edge"],
        "Edge Flag": "YES" if r["edge"] else "NO",
        "AUC L1_only": ablation.get("L1_only", {}).get("auc_test"),
        "AUC L1_L2": ablation.get("L1_L2", {}).get("auc_test"),
        "AUC +Trade": ablation.get("L1_L2_Trade", {}).get("auc_test"),
        "AUC +MBO": ablation.get("L1_L2_Trade_MBO", {}).get("auc_test"),
    }
    rows.append(row)

df = pd.DataFrame(rows)
csv_path = RESULTS / "phase4_corrected_master.csv"
df.to_csv(csv_path, index=False)
print(f"Saved: {csv_path}")

# Also save as JSON
json_path = RESULTS / "phase4_corrected_master.json"
with open(json_path, "w") as f:
    json.dump(all_results, f, indent=2)
print(f"Saved: {json_path}")

# Print the table
print(f"\n{'='*90}")
print("PHASE 4 CORRECTED MASTER TABLE (sorted by C/T ratio)")
print(f"{'='*90}")
print(f"{'Inst':>6} {'C/T':>5} {'Match':>7} {'ValAUC':>7} {'TestAUC':>8} "
      f"{'OldShuf':>8} {'FixShuf':>8} {'ShufStd':>8} {'TrueEdge':>9} {'Edge':>5}")
print("-" * 90)
for _, row in df.iterrows():
    print(f"{row['Instrument']:>6} {row['C/T Ratio']:>5.2f} {row['Matching']:>7} "
          f"{row['Val AUC']:>7.4f} {row['Test AUC']:>8.4f} "
          f"{row['Old Shuffle AUC']:>8.4f} {row['Fixed Shuffle Mean']:>8.4f} "
          f"{row['Fixed Shuffle Std']:>8.4f} {row['True Edge']:>+9.4f} {row['Edge Flag']:>5}")

from scipy import stats as scipy_stats
ct = df["C/T Ratio"].values
auc = df["Test AUC"].values
rho, pval = scipy_stats.spearmanr(ct, auc)
print(f"\nC/T vs Test AUC: Spearman rho={rho:.3f} (p={pval:.4f})")

ct2 = df["C/T Ratio"].values
edge = df["True Edge"].values
rho2, pval2 = scipy_stats.spearmanr(ct2, edge)
print(f"C/T vs True Edge: Spearman rho={rho2:.3f} (p={pval2:.4f})")

print(f"\nDone.")
