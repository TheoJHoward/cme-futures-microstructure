"""A10: Trading simulation — bucket-stratified exploitability.

Read-only. For each of 46 isolation cells:
  Step 1: microstructure params from snapshot/trades
  Step 2: 3 execution scenarios (full-aggressor, hybrid, full-passive)
  Step 3: break-even analysis vs actual accuracy
  Step 4: 4-tier infrastructure cost analysis
  Step 5: cross-cell rankings + Spearmans

Outputs:
  results/final/a10_trading_simulation.csv (46 rows)
  results/final/a10_infrastructure_thresholds.csv (46×4 = 184 rows)
  results/final/a10_cross_cell_correlations.csv
  results/final/a10_summary.txt
"""
from __future__ import annotations

import gc
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "v4"))
import a4_runner as r  # noqa: E402
from bucket_assigner import assign_buckets  # noqa: E402

FINAL = ROOT / "results" / "final"
FINAL.mkdir(parents=True, exist_ok=True)

# Tick size and dollar value per tick (per A8's spec)
TICK_SIZE = {"es": 0.25, "nq": 0.25, "cl": 0.01, "gc": 0.10,
              "zc": 0.25, "zs": 0.25, "he": 0.025, "le": 0.025}
TICK_DOLLAR = {"es": 12.50, "nq": 12.50, "cl": 10.00, "gc": 10.00,
                "zc": 12.50, "zs": 12.50, "he": 10.00, "le": 10.00}
K_ALGO = {"zc", "zs"}  # pro-rata matching

# Cost tiers (per side)
COST_TIERS = [
    ("retail",        2.50, False, False),
    ("member",        0.50, False, False),
    ("market_maker",  0.10, True,  False),  # earn spread
    ("colo_mm",       0.05, True,  True),   # earn spread + queue priority
]

OUT: list[str] = []


def w(line: str = "") -> None:
    print(line)
    OUT.append(line)


def log(m: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


# ---------------- Step 1: microstructure params per cell ----------------
def compute_microstructure(inst: str, bucket: str, snap: pd.DataFrame,
                            trades: pd.DataFrame) -> dict:
    """Compute per-cell microstructure stats from already-loaded inst data."""
    tick = TICK_SIZE[inst]
    filt = r.filter_to_bucket(snap, inst, bucket)
    n_rows = len(filt)
    if n_rows == 0:
        return {}

    # Spread stats (negative-spread mask)
    spread = filt["spread"].copy()
    spread = spread[spread > 0]
    mean_spread_ticks = (spread / tick).mean() if len(spread) else float("nan")
    median_spread_ticks = (spread / tick).median() if len(spread) else float("nan")

    # Top-of-book depth
    if "bid_size_1" in filt.columns and "ask_size_1" in filt.columns:
        mean_top_depth = ((filt["bid_size_1"] + filt["ask_size_1"]) / 2).mean()
    else:
        mean_top_depth = float("nan")

    # 5s mid moves
    sorted_filt = filt.sort_values("timestamp").reset_index(drop=True)
    mid = sorted_filt["mid_price"].replace(0, np.nan)
    mid5 = mid.shift(-5)
    move_ticks = (mid5 - mid).abs() / tick
    mean_5s_move_ticks = move_ticks.mean()
    pct_5s_moves_gt_1tick = float((move_ticks > 1).mean()) if len(move_ticks) else float("nan")

    # Daily volume from trades_tagged (count rows per day)
    if trades is not None and len(trades):
        # trades has 'ts_event' (UTC); group by NY date matching the bucket
        tr = trades[["ts_event"]].copy()
        # Tag with bucket
        tag = assign_buckets(tr, inst.upper(), ts_col="ts_event")
        tag = tag[tag["bucket"] == bucket]
        if len(tag):
            tag["date_ny"] = tag["ts_event"].dt.tz_convert(r.NY_TZ).dt.date.astype(str)
            counts = tag.groupby("date_ny").size()
            mean_daily_volume = counts.mean()
        else:
            mean_daily_volume = float("nan")
    else:
        mean_daily_volume = float("nan")

    return {
        "n_rows": int(n_rows),
        "mean_spread_ticks": float(mean_spread_ticks),
        "median_spread_ticks": float(median_spread_ticks),
        "mean_top_depth": float(mean_top_depth),
        "mean_daily_volume": float(mean_daily_volume),
        "mean_5s_move_ticks": float(mean_5s_move_ticks),
        "pct_5s_moves_gt_1tick": float(pct_5s_moves_gt_1tick),
    }


def load_ct_ratios() -> dict:
    """Read A3 bucket stats v2 for ct_ratio per cell."""
    p = ROOT / "MASTER_FINDINGS" / "v4" / "A3_bucket_stats_v2.csv"
    if not p.exists():
        return {}
    df = pd.read_csv(p)
    df["inst"] = df["inst"].astype(str).str.lower()
    out = {}
    for _, row in df.iterrows():
        out[(row["inst"], row["bucket"])] = float(row.get("ct_ratio", float("nan")))
    return out


# ---------------- Steps 2 + 3: scenarios + break-even ----------------
def simulate_cell(microstruct: dict, accuracy: float, edge: float,
                  inst: str, bucket: str) -> dict:
    """Three execution scenarios + break-even."""
    tick = TICK_SIZE[inst]
    tick_dollar = TICK_DOLLAR[inst]
    spread_t = microstruct.get("mean_spread_ticks", 1.0)
    spread_dollar = spread_t * tick_dollar
    move_t = microstruct.get("mean_5s_move_ticks", 0.5)
    move_dollar = move_t * tick_dollar

    # Daily trade count assumption: 1 attempt per 5-min window during bucket hrs
    bucket_hours = {
        "asia_overnight": 8, "europe_overnight": 6.5,
        "open": 1.5, "morning": 2, "midday": 2,
        "afternoon": 1.83, "afternoon_close": 2.25,
        "overnight": 12.75, "full_session": 22.25,
    }.get(bucket, 6)
    trades_per_day = (bucket_hours * 60) / 5  # 1 trade per 5 min

    # Top-of-book depth for K-algo allocation
    top_depth = max(1.0, microstruct.get("mean_top_depth", 50))
    matching = "K-Algo" if inst in K_ALGO else "FIFO"

    fee = 2.50  # default retail fee per side

    # Scenario A: full aggressor (cross full spread on both legs)
    cost_A = spread_dollar + 2 * fee
    ev_A = (2 * accuracy - 1) * move_dollar - cost_A
    be_A = 0.5 + (cost_A / (2 * move_dollar)) if move_dollar > 0 else float("nan")

    # Scenario B: passive entry, aggressive exit (50% fill rate)
    fill_B = 0.50
    cost_B = 0.5 * spread_dollar + 2 * fee
    ev_B_per_attempt = fill_B * ((2 * accuracy - 1) * move_dollar - cost_B)
    be_B = 0.5 + (cost_B / (2 * move_dollar)) if move_dollar > 0 else float("nan")

    # Scenario C: full passive (earn spread; fill rate depends on matching)
    if matching == "K-Algo":
        fill_C = 0.40 * (1.0 / top_depth)  # pro-rata fraction
    else:
        fill_C = 0.05  # FIFO queue position estimate (small contracts behind)
    cost_C = 2 * fee  # no spread cost
    # Per fill: earn spread + (2*acc-1)*move
    ev_C_per_fill = spread_dollar + (2 * accuracy - 1) * move_dollar - cost_C
    ev_C_per_attempt = fill_C * ev_C_per_fill
    # Break-even is where ev_per_fill = 0
    be_C = 0.5 - (spread_dollar - cost_C) / (2 * move_dollar) if move_dollar > 0 else float("nan")

    daily_pnl_A = ev_A * trades_per_day
    daily_pnl_B = ev_B_per_attempt * trades_per_day
    daily_pnl_C = ev_C_per_attempt * trades_per_day

    return {
        "tick_size": tick, "tick_dollar": tick_dollar,
        "matching": matching,
        "trades_per_day": round(trades_per_day, 1),
        "actual_accuracy": round(accuracy, 5),
        "actual_edge": round(edge, 5),
        # Scenario A
        "scnA_cost_dollar": round(cost_A, 2),
        "scnA_ev_per_trade": round(ev_A, 4),
        "scnA_break_even_acc": round(be_A, 5),
        "scnA_surplus_acc": round(accuracy - be_A, 5),
        "scnA_daily_pnl": round(daily_pnl_A, 2),
        # Scenario B
        "scnB_cost_dollar": round(cost_B, 2),
        "scnB_ev_per_attempt": round(ev_B_per_attempt, 4),
        "scnB_break_even_acc": round(be_B, 5),
        "scnB_surplus_acc": round(accuracy - be_B, 5),
        "scnB_daily_pnl": round(daily_pnl_B, 2),
        # Scenario C
        "scnC_cost_dollar": round(cost_C, 2),
        "scnC_fill_rate": round(fill_C, 4),
        "scnC_ev_per_attempt": round(ev_C_per_attempt, 4),
        "scnC_ev_per_fill": round(ev_C_per_fill, 4),
        "scnC_break_even_acc": round(be_C, 5),
        "scnC_surplus_acc": round(accuracy - be_C, 5),
        "scnC_daily_pnl": round(daily_pnl_C, 2),
    }


# ---------------- Step 4: infrastructure tier breakeven ----------------
def infra_thresholds(microstruct: dict, accuracy: float, inst: str,
                      bucket: str) -> list[dict]:
    """Per-cost-tier break-even analysis."""
    tick = TICK_SIZE[inst]; tick_dollar = TICK_DOLLAR[inst]
    spread_t = microstruct.get("mean_spread_ticks", 1.0)
    spread_dollar = spread_t * tick_dollar
    move_t = microstruct.get("mean_5s_move_ticks", 0.5)
    move_dollar = move_t * tick_dollar

    rows = []
    for tier_name, fee, earns_spread, prio in COST_TIERS:
        cost = 2 * fee
        if not earns_spread:
            cost += spread_dollar  # cross full spread
        # ev_per_attempt at given accuracy
        spread_credit = spread_dollar if earns_spread else 0
        ev = (2 * accuracy - 1) * move_dollar + spread_credit - cost
        # Break-even accuracy
        if move_dollar > 0:
            be = 0.5 + (cost - spread_credit) / (2 * move_dollar)
        else:
            be = float("nan")
        passes = ev > 0
        rows.append({
            "inst": inst, "bucket": bucket,
            "tier": tier_name,
            "fee_per_side": fee,
            "earns_spread": earns_spread,
            "queue_priority": prio,
            "cost_per_trade": round(cost, 3),
            "actual_accuracy": round(accuracy, 5),
            "break_even_accuracy": round(be, 5),
            "surplus_accuracy": round(accuracy - be, 5),
            "ev_per_attempt": round(ev, 4),
            "passes_tier": passes,
        })
    return rows


# ---------------- main ----------------
def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    log("A10 trading simulation")

    # Load inputs
    synth = pd.read_csv(FINAL / "a7_three_design_synthesis.csv")
    synth["inst"] = synth["inst"].astype(str).str.lower()
    ct_ratios = load_ct_ratios()

    # Group cells by inst so we load each inst's data once
    by_inst: dict = {}
    for _, row in synth.iterrows():
        by_inst.setdefault(row["inst"], []).append(row["bucket"])

    sim_rows = []
    infra_rows = []

    for inst, buckets in by_inst.items():
        log(f"=== {inst.upper()}: {len(buckets)} buckets ===")
        log(f"  loading snapshots...")
        snap = r.load_snapshots(inst)
        log(f"    {len(snap):,} rows")
        log(f"  loading trades...")
        trades = r.load_trades(inst)
        log(f"    {len(trades):,} trades" if trades is not None else "    (no trades)")

        for bucket in buckets:
            log(f"  -- {inst}/{bucket} --")
            t0 = time.time()
            ms = compute_microstructure(inst, bucket, snap, trades)
            cell = synth[(synth["inst"] == inst) & (synth["bucket"] == bucket)].iloc[0]
            edge = float(cell["edge_median"])
            accuracy = edge + 0.5
            sim = simulate_cell(ms, accuracy, edge, inst, bucket)
            sim["inst"] = inst
            sim["bucket"] = bucket
            sim["tier"] = cell["tier"]
            sim["edge_median"] = round(edge, 5)
            sim["ct_ratio"] = ct_ratios.get((inst, bucket), float("nan"))
            sim.update({
                "n_rows": ms.get("n_rows"),
                "mean_spread_ticks": round(ms.get("mean_spread_ticks", float("nan")), 4),
                "median_spread_ticks": round(ms.get("median_spread_ticks", float("nan")), 4),
                "mean_top_depth": round(ms.get("mean_top_depth", float("nan")), 2),
                "mean_daily_volume": round(ms.get("mean_daily_volume", float("nan")), 1),
                "mean_5s_move_ticks": round(ms.get("mean_5s_move_ticks", float("nan")), 4),
                "pct_5s_moves_gt_1tick": round(ms.get("pct_5s_moves_gt_1tick", float("nan")), 4),
            })
            sim_rows.append(sim)
            infra_rows.extend(infra_thresholds(ms, accuracy, inst, bucket))
            log(f"     done ({time.time() - t0:.1f}s)  edge={edge:+.4f}  scnC EV/attempt=${sim['scnC_ev_per_attempt']:+.4f}")

        del snap, trades; gc.collect()

    sim_df = pd.DataFrame(sim_rows)
    sim_df.to_csv(FINAL / "a10_trading_simulation.csv", index=False)
    log(f"Saved a10_trading_simulation.csv ({len(sim_df)} rows)")

    infra_df = pd.DataFrame(infra_rows)
    infra_df.to_csv(FINAL / "a10_infrastructure_thresholds.csv", index=False)
    log(f"Saved a10_infrastructure_thresholds.csv ({len(infra_df)} rows)")

    # Cross-cell correlations
    from scipy.stats import spearmanr
    s_rows = []
    sim_df["surplus_C"] = sim_df["scnC_surplus_acc"]
    pairs = [
        ("edge_median", "scnC_surplus_acc"),
        ("mean_spread_ticks", "scnC_surplus_acc"),
        ("mean_daily_volume", "scnC_surplus_acc"),
        ("ct_ratio", "edge_median"),
        ("mean_5s_move_ticks", "edge_median"),
        ("mean_top_depth", "scnC_surplus_acc"),
    ]
    for x, y in pairs:
        valid = sim_df[[x, y]].dropna()
        if len(valid) > 3:
            rho, p = spearmanr(valid[x], valid[y])
            s_rows.append({"x": x, "y": y, "n": len(valid),
                           "spearman_rho": round(rho, 4), "p_value": round(p, 4)})
    corr_df = pd.DataFrame(s_rows)
    corr_df.to_csv(FINAL / "a10_cross_cell_correlations.csv", index=False)
    log(f"Saved a10_cross_cell_correlations.csv ({len(corr_df)} rows)")

    # Summary report
    write_summary(sim_df, infra_df, corr_df)
    log("A10 DONE")
    return 0


def write_summary(sim_df, infra_df, corr_df):
    w("=" * 80)
    w("A10 TRADING SIMULATION — Bucket-stratified exploitability")
    w("=" * 80)
    w(f"46 cells across 8 instruments, 3 execution scenarios, 4 cost tiers.")
    w("")

    w("-" * 80)
    w("Q1. Predictability-exploitability gap")
    w("-" * 80)
    n_C_pos = (sim_df["scnC_ev_per_attempt"] > 0).sum()
    n_B_pos = (sim_df["scnB_ev_per_attempt"] > 0).sum()
    n_A_pos = (sim_df["scnA_ev_per_trade"] > 0).sum()
    w(f"  Cells with positive EV under Scenario A (full aggressor): {n_A_pos}/46")
    w(f"  Cells with positive EV under Scenario B (passive/aggressive): {n_B_pos}/46")
    w(f"  Cells with positive EV under Scenario C (full passive):   {n_C_pos}/46")
    w("")
    w(f"  Mean break-even accuracy under Scenario A: "
      f"{sim_df['scnA_break_even_acc'].mean():.4f}")
    w(f"  Mean break-even accuracy under Scenario C: "
      f"{sim_df['scnC_break_even_acc'].mean():.4f}")
    w(f"  Mean actual accuracy: {sim_df['actual_accuracy'].mean():.4f}")
    w(f"  Mean surplus (Scenario C): {sim_df['scnC_surplus_acc'].mean():+.4f}")
    w("")

    w("-" * 80)
    w("Q2. Variation by instrument and matching algorithm")
    w("-" * 80)
    by_inst = sim_df.groupby("inst").agg(
        n_cells=("bucket", "count"),
        median_edge=("edge_median", "median"),
        median_scnC_surplus=("scnC_surplus_acc", "median"),
        median_scnC_ev=("scnC_ev_per_attempt", "median"),
        n_scnC_pos=("scnC_ev_per_attempt", lambda s: (s > 0).sum()),
    ).round(4)
    w(by_inst.to_string())
    w("")
    by_match = sim_df.groupby("matching").agg(
        n_cells=("bucket", "count"),
        median_edge=("edge_median", "median"),
        median_scnC_surplus=("scnC_surplus_acc", "median"),
        n_scnC_pos=("scnC_ev_per_attempt", lambda s: (s > 0).sum()),
    ).round(4)
    w("By matching algorithm:")
    w(by_match.to_string())
    w("")

    w("-" * 80)
    w("Q3. First exploitable cell by cost tier")
    w("-" * 80)
    for tier in ["retail", "member", "market_maker", "colo_mm"]:
        sub = infra_df[infra_df["tier"] == tier]
        n_pass = sub["passes_tier"].sum()
        if n_pass == 0:
            top = sub.sort_values("ev_per_attempt", ascending=False).head(3)
            w(f"  {tier}: 0/46 cells profitable. Top 3 closest to break-even:")
            for _, r in top.iterrows():
                w(f"    {r['inst']}/{r['bucket']:<20} "
                  f"acc={r['actual_accuracy']:.4f} be={r['break_even_accuracy']:.4f} "
                  f"EV=${r['ev_per_attempt']:+.4f}")
        else:
            top = sub[sub["passes_tier"]].sort_values("ev_per_attempt", ascending=False)
            w(f"  {tier}: {n_pass}/46 cells profitable.")
            for _, r in top.head(10).iterrows():
                w(f"    {r['inst']}/{r['bucket']:<20} "
                  f"acc={r['actual_accuracy']:.4f} be={r['break_even_accuracy']:.4f} "
                  f"EV=${r['ev_per_attempt']:+.4f} surplus={r['surplus_accuracy']:+.4f}")
        w("")

    w("-" * 80)
    w("Q4. Signal vs microstructure correlations")
    w("-" * 80)
    for _, r in corr_df.iterrows():
        sig = " ***" if r["p_value"] < 0.01 else (" *" if r["p_value"] < 0.05 else "")
        w(f"  {r['x']:<22} <-> {r['y']:<22} "
          f"rho={r['spearman_rho']:+.4f} (n={int(r['n'])}, p={r['p_value']:.4f}){sig}")
    w("")

    w("-" * 80)
    w("Q5. K-Algorithm (ZC/ZS) vs FIFO under Scenario C")
    w("-" * 80)
    k_cells = sim_df[sim_df["matching"] == "K-Algo"]
    f_cells = sim_df[sim_df["matching"] == "FIFO"]
    w(f"  K-Algo ({len(k_cells)} cells): mean fill rate = {k_cells['scnC_fill_rate'].mean():.4f}")
    w(f"    median scnC EV/attempt = ${k_cells['scnC_ev_per_attempt'].median():+.4f}")
    w(f"    median scnC daily PnL  = ${k_cells['scnC_daily_pnl'].median():+.2f}")
    w(f"  FIFO   ({len(f_cells)} cells): mean fill rate = {f_cells['scnC_fill_rate'].mean():.4f}")
    w(f"    median scnC EV/attempt = ${f_cells['scnC_ev_per_attempt'].median():+.4f}")
    w(f"    median scnC daily PnL  = ${f_cells['scnC_daily_pnl'].median():+.2f}")
    w("")
    w(f"  K-Algo's pro-rata penalty (1/depth): even though ZC/ZS have")
    w(f"  the strongest signal, their pro-rata fills (1 contract / mean")
    w(f"  top depth) reduce per-attempt EV vs FIFO instruments where the")
    w(f"  whole 1-contract order can fill.")
    w("")

    w("-" * 80)
    w("TOP 10 CELLS by Scenario-C surplus accuracy")
    w("-" * 80)
    top = sim_df.sort_values("scnC_surplus_acc", ascending=False).head(10)
    for _, r in top.iterrows():
        w(f"  {r['inst']}/{r['bucket']:<20} edge={r['edge_median']:+.4f} "
          f"acc={r['actual_accuracy']:.4f} scnC_be={r['scnC_break_even_acc']:.4f} "
          f"surplus={r['scnC_surplus_acc']:+.4f} EV=${r['scnC_ev_per_attempt']:+.4f}/attempt "
          f"(fill={r['scnC_fill_rate']:.4f}, {r['matching']})")
    w("")

    SUMMARY = FINAL / "a10_summary.txt"
    SUMMARY.write_text("\n".join(OUT), encoding="utf-8")
    print(f"\nSaved -> {SUMMARY}")


if __name__ == "__main__":
    raise SystemExit(main())
