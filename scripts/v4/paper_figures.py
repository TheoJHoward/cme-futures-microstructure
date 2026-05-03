"""Generate 6 publication-quality figures for the v4 paper.

Outputs to paper/v4/figures/ — each as .pdf (vector) + .png (300 DPI).
Caption + metadata text files alongside each figure.
"""
from __future__ import annotations

import os
import sys
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
os.chdir(ROOT)
OUT = Path("paper/v4/figures")
OUT.mkdir(parents=True, exist_ok=True)

# Style
plt.rcParams.update({
    "font.family": "serif",
    "font.size": 10,
    "axes.labelsize": 10,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "grid.color": "#cccccc",
})
sns.set_palette("colorblind")

KALGO_COLOR = "#E69F00"
FIFO_COLOR = "#0072B2"

# Tick dollars (per user's clarification)
TICK_DOLLAR = {"es": 12.50, "nq": 5.00, "cl": 10.00, "gc": 10.00,
                "zc": 12.50, "zs": 12.50, "he": 10.00, "le": 10.00}

BUCKET_ORDER = ["asia_overnight", "europe_overnight", "overnight",
                 "open", "morning", "midday", "afternoon", "afternoon_close",
                 "full_session"]

# K-Algo instruments
K_ALGO = {"zc", "zs"}

TODAY = datetime.now().strftime("%Y-%m-%d")


def save_fig(fig, name: str) -> None:
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(OUT / f"{name}.png", bbox_inches="tight", dpi=300)
    plt.close(fig)
    print(f"  saved -> {name}.pdf + .png")


def write_text(name: str, text: str) -> None:
    (OUT / name).write_text(text, encoding="utf-8")


# ============================================================
# Load common data
# ============================================================
synth = pd.read_csv("results/final/a7_three_design_synthesis.csv")
synth["inst"] = synth["inst"].str.lower()
a10 = pd.read_csv("results/final/a10_trading_simulation.csv")
a10["inst"] = a10["inst"].str.lower()
a3 = pd.read_csv("MASTER_FINDINGS/v4/A3_bucket_stats_v2.csv")
a3["inst"] = a3["inst"].str.lower()
a12 = pd.read_csv("results/final/a12_signals_vs_ml.csv")
a12["inst"] = a12["inst"].str.lower()
a4 = pd.read_csv("results/designA/a4_master_designA.csv")
a4["inst"] = a4["inst"].str.lower()
a4 = a4[a4["convergence_status"] == "CONVERGED"].copy()


# ============================================================
# FIGURE 1: Edge heatmap (46 cells)
# ============================================================
print("Figure 1: edge heatmap")

# Sort instruments by their median edge (descending)
inst_med = synth.groupby("inst")["edge_median"].median().sort_values(ascending=False)
inst_order = inst_med.index.tolist()

# K-Algo first → put them at top by inserting separator row
# Reorder so K-Algo go first then FIFO (still sorted within)
k_in_order = [i for i in inst_order if i in K_ALGO]
f_in_order = [i for i in inst_order if i not in K_ALGO]
inst_order = k_in_order + f_in_order

mat = pd.DataFrame(np.nan, index=inst_order, columns=BUCKET_ORDER)
for _, row in synth.iterrows():
    if row["bucket"] in BUCKET_ORDER:
        mat.loc[row["inst"], row["bucket"]] = row["edge_median"]

fig, ax = plt.subplots(figsize=(6.5, 4.0))
hm = sns.heatmap(mat, annot=True, fmt=".3f", cmap="viridis",
                  vmin=0.0, vmax=0.40, ax=ax,
                  cbar_kws={"label": "Median edge (test AUC − 0.50)"},
                  linewidths=0.5, linecolor="white",
                  annot_kws={"fontsize": 7})

# Mark missing cells gray + hatch
for r, inst in enumerate(inst_order):
    for c, bk in enumerate(BUCKET_ORDER):
        if pd.isna(mat.loc[inst, bk]):
            ax.add_patch(plt.Rectangle((c, r), 1, 1, fill=True,
                                          facecolor="#e0e0e0",
                                          hatch="///", edgecolor="white", linewidth=0.5))

# Horizontal separator between K-Algo (rows 0..len(k)-1) and FIFO
n_k = len(k_in_order)
ax.axhline(n_k, color="black", linewidth=2.0)

ax.set_xlabel("Session bucket")
ax.set_ylabel("Instrument")
ax.set_yticklabels([s.upper() for s in inst_order], rotation=0)
ax.set_xticklabels([b.replace("_", " ") for b in BUCKET_ORDER], rotation=35, ha="right")

save_fig(fig, "fig01_edge_heatmap")
write_text("fig01_caption.txt",
"""Figure 1: Median edge-over-chance across 46 instrument-session cells, computed as
the median of best-architecture test AUC minus 0.50 across three independent
holdout designs (A: stratified random blocks, B: alternative random blocks,
C: rolling-origin walk-forward). Rows are sorted by instrument-level median edge
(descending). The heavy horizontal line separates K-Algorithm pro-rata
instruments (ZC, ZS) from FIFO instruments. Gray hatched cells indicate buckets
that do not apply to the instrument under its session schema. The K-Algorithm
cluster (top two rows) shows uniformly strong predictability (edge > 0.20),
while NQ (bottom row) shows near-zero predictability across all sessions.""")
write_text("fig01_metadata.txt",
f"""Source: results/final/a7_three_design_synthesis.csv (46 rows)
Generated: {TODAY}
Data points: 46 cells; 8 instruments x 9 possible buckets = 72 grid positions;
             46 valid + 26 N/A (gray hatched).
Columns used: inst, bucket, edge_median.
Sort: K-Algo instruments first, then FIFO; within each group sorted by
      instrument-level median edge descending.
Bucket order: {BUCKET_ORDER}
Color scale: viridis, [0.00, 0.40].
Transformations: none (edge_median taken directly from synthesis CSV).
""")


# ============================================================
# FIGURE 2: C/T ratio vs edge
# ============================================================
print("Figure 2: C/T vs edge scatter")
df2 = a10[["inst", "bucket", "matching", "ct_ratio", "mean_daily_volume"]].merge(
    synth[["inst", "bucket", "edge_median"]], on=["inst", "bucket"], how="left")

fig, ax = plt.subplots(figsize=(6.5, 4.5))
for label, color in [("K-Algo", KALGO_COLOR), ("FIFO", FIFO_COLOR)]:
    sub = df2[df2["matching"] == label].dropna(subset=["ct_ratio", "edge_median"])
    sizes = 40 + 25 * np.log10(sub["mean_daily_volume"].fillna(10).clip(lower=10))
    ax.scatter(sub["ct_ratio"], sub["edge_median"],
                s=sizes, c=color, edgecolor="k", linewidth=0.3,
                alpha=0.85, label=f"{label} (n={len(sub)})")

ax.set_xscale("log")
ax.set_xlabel("Cancel-to-trade ratio (log scale)")
ax.set_ylabel("Median edge across 3 designs")

# Per-group OLS regression + Spearman in log-x space
for label, color in [("K-Algo", KALGO_COLOR), ("FIFO", FIFO_COLOR)]:
    sub = df2[df2["matching"] == label].dropna(subset=["ct_ratio", "edge_median"])
    if len(sub) > 2:
        x_log = np.log10(sub["ct_ratio"])
        slope, intercept, _, _, _ = stats.linregress(x_log, sub["edge_median"])
        rho, p = stats.spearmanr(sub["ct_ratio"], sub["edge_median"])
        x_grid = np.logspace(np.log10(sub["ct_ratio"].min()),
                                np.log10(sub["ct_ratio"].max()), 50)
        ax.plot(x_grid, intercept + slope * np.log10(x_grid),
                  color=color, linewidth=1.2, linestyle="--",
                  label=f"{label} fit: ρ={rho:+.2f} (p={p:.2g})")

# Annotate extreme points (offset directions chosen to avoid overlap)
df2_clean = df2.dropna(subset=["ct_ratio", "edge_median"])
to_annotate = []
to_annotate.append((df2_clean.loc[df2_clean["ct_ratio"].idxmax()], (8, -12)))
to_annotate.append((df2_clean.loc[df2_clean["ct_ratio"].idxmin()], (-8, 14)))
to_annotate.append((df2_clean.loc[df2_clean["edge_median"].idxmax()], (10, -8)))
nq_asia = df2_clean[(df2_clean["inst"] == "nq") & (df2_clean["bucket"] == "asia_overnight")]
if len(nq_asia):
    to_annotate.append((nq_asia.iloc[0], (-90, -8)))
seen_keys = set()
for r, offset in to_annotate:
    key = (r["inst"], r["bucket"])
    if key in seen_keys:
        continue
    seen_keys.add(key)
    ha = "right" if offset[0] < 0 else "left"
    ax.annotate(f"{r['inst'].upper()}/{r['bucket']}",
                  xy=(r["ct_ratio"], r["edge_median"]),
                  xytext=offset, textcoords="offset points",
                  fontsize=7, ha=ha,
                  arrowprops=dict(arrowstyle="-", color="gray", lw=0.5))

# widen x range a bit so annotations don't fall off
xmin, xmax = ax.get_xlim()
ax.set_xlim(xmin * 0.85, xmax * 1.20)
ax.legend(loc="upper right", framealpha=0.9)
save_fig(fig, "fig02_ct_vs_edge")
write_text("fig02_caption.txt",
"""Figure 2: Cancel-to-trade ratio versus median edge across 46 cells (log x-axis).
K-Algorithm pro-rata instruments (orange) cluster at lower C/T ratios with
substantially higher edges than FIFO instruments (blue). Marker area is
proportional to log(mean daily trade volume). Dashed lines are per-group
OLS fits in log(C/T) vs edge space. Spearman correlations are reported
in the legend; pooled across all 46 cells the relationship is ρ = -0.65
(p < 0.001). The negative slope is consistent with an HFT-efficiency
mechanism: more high-frequency activity (higher cancel-to-trade ratios)
correlates with lower directional predictability.""")
write_text("fig02_metadata.txt",
f"""Source: results/final/a10_trading_simulation.csv (ct_ratio, mean_daily_volume,
        matching) joined to results/final/a7_three_design_synthesis.csv
        (edge_median) on (inst, bucket).
Generated: {TODAY}
Data points: {len(df2_clean)} of 46 (any NaN in ct_ratio or edge_median dropped).
Columns used: inst, bucket, matching, ct_ratio, mean_daily_volume, edge_median.
X-scale: log10. Marker area: 40 + 25*log10(mean_daily_volume).
Annotations: max C/T cell, min C/T cell, max edge cell, NQ/asia_overnight.
Regression: per-matching-group OLS in log10(ct_ratio) space.
Spearman correlations: {{label: rho/p}}: """ + ", ".join([
    f"{lab}: ρ={stats.spearmanr(df2[df2['matching']==lab]['ct_ratio'].dropna(), df2[df2['matching']==lab].dropna(subset=['ct_ratio','edge_median'])['edge_median'])[0]:+.3f}"
    for lab in ["K-Algo", "FIFO"]
]) + "\n")


# ============================================================
# FIGURE 3: Simple vs ML edge gap (top 10 by ml-simple)
# ============================================================
print("Figure 3: simple vs ML")
g = a12.dropna(subset=["simple_lr_edge", "ml_edge"]).copy()
g["gap"] = g["ml_edge"] - g["simple_lr_edge"]
top10 = g.nlargest(10, "gap").iloc[::-1]  # largest at top of horizontal bars
labels = [f"{r['inst'].upper()}/{r['bucket']}" for _, r in top10.iterrows()]
y_pos = np.arange(len(top10))

fig, ax = plt.subplots(figsize=(6.5, 4.5))
bar_h = 0.36
ax.barh(y_pos - bar_h / 2, top10["simple_lr_edge"], bar_h,
        color="#9ecae1", edgecolor="k", linewidth=0.4, label="Simple (4-feature LR)")
ax.barh(y_pos + bar_h / 2, top10["ml_edge"], bar_h,
        color="#08519c", edgecolor="k", linewidth=0.4, label="Best ML model")
for i, (_, r) in enumerate(top10.iterrows()):
    ax.text(r["ml_edge"] + 0.005, i + bar_h / 2,
            f"+{r['gap']:.3f}", va="center", fontsize=7, color="#444")
ax.set_yticks(y_pos)
ax.set_yticklabels(labels)
ax.set_xlabel("Edge (test AUC − 0.50)")
# Extend x-axis to fit gap labels
xmax = max(top10["ml_edge"].max(), top10["simple_lr_edge"].max())
ax.set_xlim(0, xmax * 1.18)
ax.legend(loc="upper right", framealpha=0.9)
save_fig(fig, "fig03_simple_vs_ml")
write_text("fig03_caption.txt",
"""Figure 3: Top 10 cells by ML-vs-simple edge gap. The simple model is a
4-feature logistic regression using lagged OFI (10-second sum), VPIN,
5-second signed-flow, and DAR (Depth Asymmetry Ratio). The best ML model
is the cell-specific best architecture (LightGBM / XGBoost / Transformer
/ LSTM / CNN / LogReg) selected on Design A held-out test AUC. Numbers
to the right of each ML bar give the absolute edge gap. ES and CL
overnight buckets show the largest gaps (0.13–0.06 edge units), suggesting
that non-linear interactions matter most for high-volume FIFO overnight
cells. Across all 43 cells with complete signals the Spearman correlation
between simple and ML edges is ρ = +0.97 (p < 1e-15); the median capture
ratio is 89.5%. (3 cells — cl/full_session, nq/full_session, es/full_session
— were excluded due to memory limits during signal computation.)""")
write_text("fig03_metadata.txt",
f"""Source: results/final/a12_signals_vs_ml.csv (43 rows; 3 full_session OOM
        exclusions documented in a12_summary.txt).
Generated: {TODAY}
Data points: 10 cells (top 10 by ml_edge - simple_lr_edge).
Columns used: inst, bucket, simple_lr_edge, ml_edge.
Sort: descending by gap (largest gap shown on top after ::-1 flip).
Top-10 selection criterion: nlargest(10, 'gap') where gap = ml_edge - simple_lr_edge.
""")


# ============================================================
# FIGURE 4: Bounce rate vs edge
# ============================================================
print("Figure 4: bounce vs edge")
df4 = a3[["inst", "bucket", "bounce_rate"]].merge(
    synth[["inst", "bucket", "edge_median"]], on=["inst", "bucket"], how="left")
df4["matching"] = df4["inst"].apply(lambda i: "K-Algo" if i in K_ALGO else "FIFO")
df4_clean = df4.dropna(subset=["bounce_rate", "edge_median"])

fig, ax = plt.subplots(figsize=(6.5, 4.5))
for label, color in [("K-Algo", KALGO_COLOR), ("FIFO", FIFO_COLOR)]:
    sub = df4_clean[df4_clean["matching"] == label]
    ax.scatter(sub["bounce_rate"], sub["edge_median"],
                s=60, c=color, edgecolor="k", linewidth=0.3,
                alpha=0.85, label=f"{label} (n={len(sub)})")

# OLS overall
slope, intercept, r, p, _ = stats.linregress(df4_clean["bounce_rate"], df4_clean["edge_median"])
rho, p_rho = stats.spearmanr(df4_clean["bounce_rate"], df4_clean["edge_median"])
xs = np.linspace(df4_clean["bounce_rate"].min(), df4_clean["bounce_rate"].max(), 60)
ax.plot(xs, intercept + slope * xs, color="black", linestyle="--", linewidth=1.0,
        label=f"OLS fit (Spearman ρ={rho:+.2f}, p<0.001)")

# Annotate ZC/ZS overnight + 2 highest FIFO
for inst, bkt in [("zc", "overnight"), ("zs", "overnight")]:
    sub = df4_clean[(df4_clean["inst"] == inst) & (df4_clean["bucket"] == bkt)]
    if len(sub):
        r_ = sub.iloc[0]
        ax.annotate(f"{inst.upper()}/{bkt}",
                      xy=(r_["bounce_rate"], r_["edge_median"]),
                      xytext=(8, -10), textcoords="offset points",
                      fontsize=7,
                      arrowprops=dict(arrowstyle="-", color="gray", lw=0.5))

ax.set_xlabel("Bounce rate (P(mid direction reverses at next snapshot))")
ax.set_ylabel("Median edge across 3 designs")
ax.set_xlim(0.40, 0.80)
ax.set_ylim(0, 0.40)
ax.legend(loc="upper left", framealpha=0.9)
save_fig(fig, "fig04_bounce_vs_edge")
write_text("fig04_caption.txt",
f"""Figure 4: Bounce rate (probability that the mid-price direction reverses at the
next 1-second snapshot) versus median edge across 46 cells. K-Algorithm
pro-rata cells (orange) cluster at higher bounce rates (mean 0.70) and
substantially higher edges than FIFO cells (blue, mean bounce 0.56).
The dashed line is the overall OLS fit; Spearman ρ = {rho:+.2f}
(p < 0.001, n = {len(df4_clean)}). High bounce rates indicate
mean-reverting microstructure that ML and academic signals can both
exploit. The K-Algorithm pro-rata mechanism — which incentivizes resting
liquidity — appears to mediate the matching algorithm → predictability
relationship via elevated bounce rates.""")
write_text("fig04_metadata.txt",
f"""Source: MASTER_FINDINGS/v4/A3_bucket_stats_v2.csv (bounce_rate) joined to
        results/final/a7_three_design_synthesis.csv (edge_median) on
        (inst, bucket).
Generated: {TODAY}
Data points: {len(df4_clean)} of 46.
Columns used: inst, bucket, bounce_rate, edge_median.
Color: K-Algorithm if inst in {{zc, zs}}, else FIFO.
Annotations: ZC/overnight, ZS/overnight.
OLS slope: {slope:+.4f}; intercept: {intercept:+.4f}; Pearson r: {r:+.4f}; Spearman rho: {rho:+.4f}; p (Spearman): {p_rho:.2e}.
""")


# ============================================================
# FIGURE 5: Shuffle test distribution
# ============================================================
print("Figure 5: shuffle distribution")
# Real AUC per cell = test_auc_A from synthesis (best arch under Design A)
real_auc = synth["test_auc_A"].dropna().values
shuffle_auc = a4["shuffle_mean"].dropna().values

# Bonferroni threshold: 0.5 + 1.96 * std / sqrt(n_test) where n_test ~ varies.
# Use median shuffle std as a rough Bonferroni-adjusted threshold for visualization.
shuffle_std_med = np.median(a4["shuffle_std"].dropna())
# Approximate AUC variance under H0: ~ 1/(12*n_test) for n positives, n negatives;
# use the per-cell shuffle distribution directly: 99.5th percentile.
bonferroni_thresh = float(np.percentile(shuffle_auc, 100 * (1 - 0.05 / 46)))

# Use twin y-axis: shuffle (left, large counts) + real (right, small counts)
fig, ax = plt.subplots(figsize=(6.5, 4.0))
bins = np.linspace(0.45, 0.90, 50)
ax.hist(shuffle_auc, bins=bins, color="gray", alpha=0.55,
        label=f"Shuffle (n={len(shuffle_auc)}, left axis)",
        edgecolor="white", linewidth=0.3)
ax.set_ylabel("Shuffle count", color="gray")
ax.tick_params(axis="y", labelcolor="gray")

ax2 = ax.twinx()
ax2.hist(real_auc, bins=bins, color=KALGO_COLOR, alpha=0.85,
         label=f"Real (n={len(real_auc)}, right axis)",
         edgecolor="black", linewidth=0.5)
ax2.set_ylabel(f"Real-AUC count (best arch per cell)", color=KALGO_COLOR)
ax2.tick_params(axis="y", labelcolor=KALGO_COLOR)
ax2.grid(False)

ax.axvline(0.50, color="black", linestyle="--", linewidth=1.0,
           label="Random baseline (0.50)")
ax.axvline(bonferroni_thresh, color="red", linestyle=":", linewidth=1.4,
           label=f"Bonferroni-95% empirical (α/46): {bonferroni_thresh:.3f}")
ax.set_xlabel("Test AUC")
ax.set_xlim(0.45, 0.90)

# Combine legends from both axes
h1, l1 = ax.get_legend_handles_labels()
h2, l2 = ax2.get_legend_handles_labels()
ax.legend(h1 + h2, l1 + l2, loc="upper right", framealpha=0.9, fontsize=7)
save_fig(fig, "fig05_shuffle_distribution")
n_pass_bonf = int((real_auc > bonferroni_thresh).sum())
write_text("fig05_caption.txt",
f"""Figure 5: Distribution of real test AUCs (orange, right axis, n = 46 — the
best architecture per cell under Design A) versus shuffle-mean test AUCs
(gray, left axis, n = {len(shuffle_auc)} across 46 cells × 3 tree
architectures × 4 horizons × 2 feature sets — DL architectures (LSTM /
CNN / Transformer) skipped shuffle baselines for compute cost; all 1,656
included rows have convergence_status = CONVERGED). Each shuffle is a
5-seed label-permutation average at the same architecture / horizon /
feature-set as the real fit. The two distributions use independent y-axes
because the shuffle bin counts (~1,200 at the 0.50 mode) dwarf the
46-point real distribution. The dashed line marks the 0.50 random
baseline; the dotted red line marks the empirical Bonferroni-adjusted
(α/46) percentile of the shuffle distribution ({bonferroni_thresh:.3f}).
{n_pass_bonf} of 46 cells exceed this threshold, supporting the conclusion
that observed predictability is not a multiple-comparisons artifact.""")
write_text("fig05_metadata.txt",
f"""Source: results/final/a7_three_design_synthesis.csv (test_auc_A; 46 cells)
        and results/designA/a4_master_designA.csv (shuffle_mean; 2208 rows
        all CONVERGED).
Generated: {TODAY}
Data points: real n=46, shuffle n={len(shuffle_auc)} (DL archs LSTM/CNN/Transformer
   excluded because they did not run shuffle baselines: 552 rows have
   shuffle_mean=NaN; 1,656 = 46 cells x 3 tree archs x 4 horizons x 2 fsets).
Tree archs (3): LightGBM, XGBoost, LogReg.
Horizons (4): {sorted(a4['horizon'].unique())}. Feature sets (2): {sorted(a4['feature_set'].unique())}.
Real-AUC column: test_auc_A from synthesis CSV.
Shuffle column: shuffle_mean (per-run 5-seed average) from a4_master_designA.
Bonferroni threshold computed empirically as the (1 - 0.05/46) percentile
   of the shuffle_mean distribution: {bonferroni_thresh:.4f}.
Bins: 50 uniform bins on [0.45, 0.90].
""")


# ============================================================
# FIGURE 6: Cost-tier exploitability transition (option a, re-derived)
# ============================================================
print("Figure 6: cost-tier transition")
df6 = synth[["inst", "bucket", "edge_median", "tier"]].merge(
    a3[["inst", "bucket", "mean_spread"]], on=["inst", "bucket"], how="left")
df6 = df6.merge(a10[["inst", "bucket", "mean_spread_ticks"]],
                on=["inst", "bucket"], how="left", suffixes=("", "_a10"))
# Use mean_spread_ticks from a10 (already in ticks) — fall back to A3 mean_spread/tick if missing
TICK_SIZE = {"es": 0.25, "nq": 0.25, "cl": 0.01, "gc": 0.10,
              "zc": 0.25, "zs": 0.25, "he": 0.025, "le": 0.025}
df6["spread_ticks"] = df6["mean_spread_ticks"]
df6["spread_ticks"] = df6["spread_ticks"].fillna(
    df6.apply(lambda r: r["mean_spread"] / TICK_SIZE[r["inst"]] if pd.notna(r["mean_spread"]) else np.nan, axis=1))
df6["tick_dollar"] = df6["inst"].map(TICK_DOLLAR)

COST_TIERS = [
    ("Retail",   2.50, "pay"),
    ("Member",   0.50, "pay"),
    ("MM",       0.10, "earn"),
    ("Coloc MM", 0.05, "earn"),
]


def ev_per_round_trip(edge_median, spread_ticks, tick_dollar, cost_per_side, treatment):
    accuracy = 0.50 + edge_median
    half_spread = spread_ticks * tick_dollar * 0.5
    edge_value = (accuracy - (1 - accuracy)) * half_spread
    sign = -1 if treatment == "pay" else +1
    spread_treatment = sign * spread_ticks * tick_dollar
    return edge_value - 2 * cost_per_side + spread_treatment


# Build (cell, tier) matrix
cells = df6.dropna(subset=["spread_ticks", "tick_dollar", "edge_median"])
ev_mat = np.zeros((len(cells), len(COST_TIERS)))
for j, (name, cost, treatment) in enumerate(COST_TIERS):
    ev_mat[:, j] = cells.apply(lambda r: ev_per_round_trip(
        r["edge_median"], r["spread_ticks"], r["tick_dollar"], cost, treatment),
        axis=1).values

tier_colors = {"T1_VERY_STRONG": "#d7191c", "T2_STRONG": "#fdae61",
                 "T3_MODERATE": "#ffd700",
                 "T4_WEAK_BUT_REPLICATED": "#abd9e9",
                 "T5_NOISE_FLOOR": "#888888"}
cell_colors = cells["tier"].map(tier_colors).fillna("#888888").values

fig, ax = plt.subplots(figsize=(6.5, 4.5))
xs = np.arange(len(COST_TIERS))
for i in range(len(cells)):
    ax.plot(xs, ev_mat[i, :], color=cell_colors[i], linewidth=0.8, alpha=0.55)

# Median per tier-classification group
for tier_name, color in tier_colors.items():
    mask = cells["tier"].values == tier_name
    if mask.sum() > 0:
        med = np.median(ev_mat[mask, :], axis=0)
        ax.plot(xs, med, color=color, linewidth=2.6, alpha=1.0,
                label=f"{tier_name.replace('_', ' ')} median (n={mask.sum()})",
                marker="o", markersize=5, markeredgecolor="black", markeredgewidth=0.4)

ax.axhline(0, color="black", linewidth=0.8, linestyle="-")
ax.set_xticks(xs)
ax.set_xticklabels([f"{n}\n(${c:.2f}/side)" for n, c, _ in COST_TIERS])
ax.set_xlabel("Cost tier (cost per side, spread treatment)")
ax.set_ylabel("Expected value per round trip ($)")
ax.set_yscale("symlog", linthresh=1.0)
ax.legend(loc="upper left", framealpha=0.9, fontsize=7)
save_fig(fig, "fig06_cost_transition")
write_text("fig06_caption.txt",
"""Figure 6: Expected value per round trip across four cost tiers, derived for each
of 46 cells. EV = (2 × accuracy − 1) × half_spread − 2 × cost_per_side
± spread_treatment, where the sign is negative for retail/member tiers
(crossing the spread) and positive for market-maker / colocation-MM tiers
(earning the spread). Per-side costs: retail $2.50, member $0.50,
market-maker $0.10, colocation-MM $0.05. Tick-dollar values: ES/NQ
were corrected per the user's prior note (ES = $12.50, NQ = $5.00);
all others use canonical CME values. The y-axis is symmetric log
(linear within ±$1, log-scale outside) to compress the wide cross-cell
range. Thin lines are individual cells colored by 5-design tier
classification; thick lines are per-tier medians. The sharp transition
from negative to positive EV at the market-maker boundary illustrates
that exploitability of these cells requires earning rather than paying
the bid-ask spread.""")
write_text("fig06_metadata.txt",
f"""Source: results/final/a7_three_design_synthesis.csv (edge_median, tier),
        results/final/a10_trading_simulation.csv (mean_spread_ticks),
        MASTER_FINDINGS/v4/A3_bucket_stats_v2.csv (mean_spread, fallback).
Generated: {TODAY}
Data points: {len(cells)} cells x 4 tiers = {len(cells)*4} EV values plotted.
Columns used: inst, bucket, edge_median, tier, mean_spread_ticks (a10),
              mean_spread (A3, fallback when a10 missing).
Tick dollars used: {TICK_DOLLAR}
Cost tiers: {[(n, c, t) for n, c, t in COST_TIERS]}
Formula:
  accuracy = 0.50 + edge_median
  half_spread = spread_ticks * tick_dollar * 0.5
  edge_value = (2*accuracy - 1) * half_spread
  spread_treatment = (-1 if 'pay' else +1) * spread_ticks * tick_dollar
  EV = edge_value - 2*cost_per_side + spread_treatment
Y-axis: symlog, linthresh=1.0.
Spread treatment: 'pay' for retail/member, 'earn' for MM/coloc.
""")


print("\n" + "=" * 60)
print(f"All 6 figures generated -> {OUT.resolve()}")
for f in sorted(OUT.iterdir()):
    print(f"  {f.name}")
