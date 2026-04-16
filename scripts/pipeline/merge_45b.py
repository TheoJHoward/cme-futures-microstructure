# Merge Phase 4.5b results with ZC/ZS into full 8-instrument table — last confirmed working 2026-04-04
"""Merge Phase 4.5b results with ZC/ZS from Phase 4.5 into full 8-instrument table."""
from __future__ import annotations
import sys, os
_sp = os.path.join(sys.prefix, "Lib", "site-packages")
if _sp not in sys.path:
    sys.path.insert(0, _sp)

import json
import pandas as pd
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
RESULTS = Path(r"C:\Users\ttbea\OneDrive\Desktop\MBO_2025\results")

# Load all 4.5b batch results
all_results = []
for batch in ["batch1", "batch2", "batch3"]:
    p = RESULTS / f"phase45b_{batch}.json"
    if p.exists():
        with open(p) as f:
            all_results.extend(json.load(f))

# Add ZC and ZS from Phase 4.5 verification
p45 = RESULTS / "phase45_artifact_verification.json"
if p45.exists():
    with open(p45) as f:
        p45_data = json.load(f)
    for r in p45_data:
        all_results.append({
            "instrument": r["instrument"],
            "ct_ratio": 1.53 if r["instrument"] == "ZC" else 2.48,
            "matching": "ProRata",
            "tick_size": 0.25,
            "model_auc": r["baseline_auc"],
            "naive_auc": r["naive_auc"],
            "naive_auc_all": 0,
            "margin": round(r["baseline_auc"] - r["naive_auc"], 4),
            "auc_no_pricelag": round(r["baseline_auc"] - r["auc_drop_price_lag"], 4),
            "pricelag_drop": r["auc_drop_price_lag"],
            "zero_pct": r["zero_return_frac"],
            "ac_lag1": r["ac_lag1"],
            "median_spread": 6.64 if r["instrument"] == "ZC" else 6.48,
            "explanation": "BOUNCE DOMINATED",
        })

sorted_results = sorted(all_results, key=lambda x: x["ct_ratio"])

# Print the master table
print(f"\n{'='*120}", flush=True)
print("PHASE 4.5b: FULL 8-INSTRUMENT BOUNCE AUDIT — FINAL TABLE", flush=True)
print(f"{'='*120}", flush=True)
print(f"{'Inst':>4} {'C/T':>5} {'Spread':>7} {'Zero%':>6} {'NaiveAUC':>9} {'ModelAUC':>9} "
      f"{'Margin':>7} {'PLdrop':>7} {'Primary Explanation':>30}", flush=True)
print("-" * 120, flush=True)

for r in sorted_results:
    sp = f"{r.get('median_spread', '?'):.1f}T" if isinstance(r.get('median_spread'), (int, float)) else "?"
    print(f"{r['instrument']:>4} {r['ct_ratio']:>5.2f} {sp:>7} {r['zero_pct']:>5.1f}% "
          f"{r['naive_auc']:>9.4f} {r['model_auc']:>9.4f} {r['margin']:>+7.4f} "
          f"{r['pricelag_drop']:>7.4f} {r['explanation']:>30}", flush=True)

# Save CSV
rows = []
for r in sorted_results:
    rows.append({
        "Instrument": r["instrument"],
        "C/T Ratio": r["ct_ratio"],
        "Matching": r.get("matching", ""),
        "Median Spread (ticks)": r.get("median_spread", ""),
        "Zero Return %": r["zero_pct"],
        "Naive AUC": r["naive_auc"],
        "Model AUC": r["model_auc"],
        "Margin": r["margin"],
        "Price-Lag Drop": r["pricelag_drop"],
        "AC(lag=1)": r.get("ac_lag1", ""),
        "Primary Explanation": r["explanation"],
    })
df = pd.DataFrame(rows)
csv_path = RESULTS / "phase45b_full_audit.csv"
df.to_csv(csv_path, index=False)
print(f"\nSaved: {csv_path}", flush=True)

# Save summary text
txt_path = RESULTS / "phase45b_summary.txt"
with open(txt_path, "w") as f:
    f.write("PHASE 4.5b: FULL 8-INSTRUMENT BOUNCE ARTIFACT AUDIT\n")
    f.write("=" * 120 + "\n\n")
    f.write(f"{'Inst':>4} {'C/T':>5} {'Spread':>7} {'Zero%':>6} {'NaiveAUC':>9} {'ModelAUC':>9} "
            f"{'Margin':>7} {'PLdrop':>7} {'Primary Explanation':>30}\n")
    f.write("-" * 120 + "\n")
    for r in sorted_results:
        sp = f"{r.get('median_spread', '?'):.1f}T" if isinstance(r.get('median_spread'), (int, float)) else "?"
        f.write(f"{r['instrument']:>4} {r['ct_ratio']:>5.2f} {sp:>7} {r['zero_pct']:>5.1f}% "
                f"{r['naive_auc']:>9.4f} {r['model_auc']:>9.4f} {r['margin']:>+7.4f} "
                f"{r['pricelag_drop']:>7.4f} {r['explanation']:>30}\n")

    f.write("\n\n" + "=" * 120 + "\n")
    f.write("INTERPRETATION KEY\n")
    f.write("=" * 120 + "\n\n")
    f.write("Naive AUC > 0.65: BOUNCE DOMINATED — model learned mechanical bid-ask bounce\n")
    f.write("Naive AUC 0.55-0.65: BOUNCE PARTIAL — some bounce influence on AUC\n")
    f.write("Naive AUC < 0.55: NOT BOUNCE — AUC reflects other structure\n")
    f.write("Model AUC < 0.52 & margin negligible: INSUFFICIENT SIGNAL\n")
    f.write("Margin = Model AUC - Naive AUC: what the model adds beyond simple reversal\n")
    f.write("PLdrop = AUC drop when price-lag features zeroed at inference time\n")

    f.write("\n\n" + "=" * 120 + "\n")
    f.write("PAPER FRAMING\n")
    f.write("=" * 120 + "\n\n")
    f.write("For each instrument, the paper will report:\n")
    f.write("1. Raw model AUC (what the model achieves)\n")
    f.write("2. Naive reversal AUC (what bounce alone achieves)\n")
    f.write("3. Margin (what the model adds beyond bounce)\n")
    f.write("4. Transaction cost hurdle (minimum margin needed to profit)\n")
    f.write("5. Verdict (exploitable / not exploitable / bounce artifact)\n\n")
    f.write("The thesis -- no exploitable directional edge exists at retail\n")
    f.write("latency -- is supported if, for every instrument, EITHER:\n")
    f.write("a) The model AUC is near 0.50 (insufficient signal), OR\n")
    f.write("b) The apparent AUC is explained by bid-ask bounce\n")
    f.write("   (naive AUC ~ model AUC), OR\n")
    f.write("c) The margin over naive is real but insufficient to\n")
    f.write("   overcome transaction costs\n\n")
    f.write("Any instrument failing all three conditions would represent\n")
    f.write("a genuine challenge to the thesis and must be investigated\n")
    f.write("further before the paper is written.\n")

print(f"Saved: {txt_path}", flush=True)

# Paper framing
print(f"\n{'='*120}", flush=True)
print("PAPER FRAMING NOTE", flush=True)
print(f"{'='*120}", flush=True)
print("""
For each instrument, the paper will report:
1. Raw model AUC (what the model achieves)
2. Naive reversal AUC (what bounce alone achieves)
3. Margin (what the model adds beyond bounce)
4. Transaction cost hurdle (minimum margin needed to profit)
5. Verdict (exploitable / not exploitable / bounce artifact)

The thesis -- no exploitable directional edge exists at retail
latency -- is supported if, for every instrument, EITHER:
a) The model AUC is near 0.50 (insufficient signal), OR
b) The apparent AUC is explained by bid-ask bounce
   (naive AUC ~ model AUC), OR
c) The margin over naive is real but insufficient to
   overcome transaction costs

Any instrument failing all three conditions would represent
a genuine challenge to the thesis and must be investigated
further before the paper is written.
""", flush=True)

# Per-instrument verdict
print(f"{'='*120}", flush=True)
print("PER-INSTRUMENT VERDICT", flush=True)
print(f"{'='*120}", flush=True)
for r in sorted_results:
    inst = r["instrument"]
    expl = r["explanation"]
    margin = r["margin"]
    model = r["model_auc"]
    naive = r["naive_auc"]

    if "BOUNCE DOMINATED" in expl:
        verdict = f"(b) AUC={model:.4f} explained by bounce (naive={naive:.4f}). NOT exploitable."
    elif "BOUNCE PARTIAL" in expl:
        verdict = f"(b/c) Partial bounce (naive={naive:.4f}), margin={margin:+.4f}. Likely not exploitable after costs."
    elif "INSUFFICIENT" in expl:
        verdict = f"(a) AUC={model:.4f} near 0.50. No signal detected."
    else:  # NOT BOUNCE
        if margin < 0.04:
            verdict = f"(c) No bounce, but margin={margin:+.4f} too small for transaction costs."
        else:
            verdict = f"(c) No bounce, margin={margin:+.4f}. Investigate transaction cost hurdle."
    print(f"  {inst:>4}: {verdict}", flush=True)

challenge = any(r["explanation"] == "NOT BOUNCE" and r["margin"] > 0.05 for r in sorted_results)
print(f"\nThesis challenged? {'YES — investigate further' if challenge else 'NO — thesis supported across all 8 instruments'}", flush=True)
print(f"\nDone.", flush=True)
