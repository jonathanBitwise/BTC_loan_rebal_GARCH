#!/usr/bin/env python3
"""Head-to-head comparison: Baseline vs GARCH at ~65% mean LTV."""

import os
import sys
from copy import copy

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from config import StrategyConfig
from src.data import load_btc_data
from src.garch import fit_garch
from src.backtest import run_backtest
from src.analysis import compute_metrics, run_stress_tests

import numpy as np
import pandas as pd

HOURS_PER_YEAR = 365 * 24
LIQUIDATION_LTV = 0.86
INITIAL_BTC = 10.0
REBALANCE_COST_BPS = 5.0

# ═══════════════════════════════════════════════════════════════
#  BASELINE ENGINE (static LTV, no vol model)
# ═══════════════════════════════════════════════════════════════

def run_baseline(df, start_idx, target, band_pp):
    upper_band = target + band_pp
    lower_band = target - band_pp
    btc_qty = INITIAL_BTC
    btc_price = df["close"].iloc[start_idx]
    collateral = btc_qty * btc_price
    debt_usdc = target * collateral

    cum_costs = 0.0
    records = []

    for i in range(start_idx, len(df)):
        btc_price = df["close"].iloc[i]
        low_price = df["low"].iloc[i]
        collateral = btc_qty * btc_price
        current_ltv = debt_usdc / collateral if collateral > 0 else 0
        max_ltv_intra = debt_usdc / (btc_qty * low_price) if low_price > 0 else 0

        rebalanced = False
        rebalance_amount = 0.0
        direction = None

        if current_ltv > upper_band:
            new_debt = target * collateral
            rebalance_amount = debt_usdc - new_debt
            debt_usdc = new_debt
            rebalanced = True
            direction = "delever"
        elif current_ltv < lower_band:
            new_debt = target * collateral
            rebalance_amount = new_debt - debt_usdc
            debt_usdc = new_debt
            rebalanced = True
            direction = "relever"

        if rebalanced:
            cum_costs += abs(rebalance_amount) * REBALANCE_COST_BPS / 10_000

        post_ltv = debt_usdc / collateral if collateral > 0 else 0

        records.append({
            "datetime": df["datetime"].iloc[i],
            "btc_price": btc_price,
            "btc_low": low_price,
            "collateral_usd": collateral,
            "debt_usdc": debt_usdc,
            "ltv": post_ltv,
            "max_ltv_intra_hour": max_ltv_intra,
            "rebalanced": rebalanced,
            "rebalance_direction": direction,
            "rebalance_amount_usd": rebalance_amount,
            "cumulative_costs_usd": cum_costs,
            "distance_to_liquidation": LIQUIDATION_LTV - post_ltv,
            "intra_hour_dist_to_liq": LIQUIDATION_LTV - max_ltv_intra,
        })

    return pd.DataFrame(records)


def baseline_metrics(res, target, band_pp):
    hours = len(res)
    days = hours / 24
    total_reb = int(res["rebalanced"].sum())
    delever_n = int((res["rebalance_direction"] == "delever").sum())
    relever_n = int((res["rebalance_direction"] == "relever").sum())
    volume = res["rebalance_amount_usd"].abs().sum()

    return {
        "mean_ltv": res["ltv"].mean() * 100,
        "max_ltv_intra": res["max_ltv_intra_hour"].max() * 100,
        "min_buffer": res["intra_hour_dist_to_liq"].min() * 100,
        "hours_5pp": int((res["intra_hour_dist_to_liq"] < 0.05).sum()),
        "hours_10pp": int((res["intra_hour_dist_to_liq"] < 0.10).sum()),
        "total_reb": total_reb,
        "reb_mo": total_reb / max(days / 30, 1),
        "delever": delever_n,
        "relever": relever_n,
        "volume": volume,
        "avg_reb_pct_aum": (volume / total_reb) / res["collateral_usd"].mean() * 100 if total_reb > 0 else 0,
        "liquidated": res["intra_hour_dist_to_liq"].min() <= 0,
    }


# ═══════════════════════════════════════════════════════════════
#  STRESS TEST (works for both baseline and GARCH results)
# ═══════════════════════════════════════════════════════════════

STRESS = [
    ("May 2021 Crash", "2021-05-01", "2021-06-30"),
    ("Luna / UST Collapse", "2022-05-01", "2022-06-30"),
    ("FTX Collapse", "2022-11-01", "2022-12-31"),
    ("2022 Bear Market", "2022-01-01", "2022-12-31"),
    ("Oct 2025 Flash Crash", "2025-10-01", "2025-10-31"),
]


def stress_test(res):
    reports = []
    for name, start, end in STRESS:
        mask = (res["datetime"] >= start) & (res["datetime"] <= end)
        chunk = res.loc[mask]
        if chunk.empty:
            continue
        btc_start = chunk["btc_price"].iloc[0]
        btc_low = chunk["btc_price"].min()
        dd = (btc_low - btc_start) / btc_start * 100
        min_buf = chunk["intra_hour_dist_to_liq"].min() * 100
        reb = int(chunk["rebalanced"].sum())
        reports.append({
            "period": name,
            "drawdown": dd,
            "max_ltv_intra": chunk["max_ltv_intra_hour"].max() * 100,
            "min_buffer": min_buf,
            "rebalances": reb,
            "survived": min_buf > 0,
        })
    return reports


# ═══════════════════════════════════════════════════════════════
#  MAIN
# ═══════════════════════════════════════════════════════════════

def main():
    data_path = os.path.join(ROOT, "data", "BTCUSDT_1h.csv")
    print("Loading data …")
    df = load_btc_data(data_path)

    start_idx = 3 * HOURS_PER_YEAR  # same start for both

    # ── 1) BASELINE: 65% target with multiple band widths ──
    print("\n" + "=" * 78)
    print(" BASELINE APPROACH (Fixed 65% LTV, No Vol Model)")
    print("=" * 78)

    baseline_scenarios = [
        {"target": 0.65, "band_pp": 0.05, "label": "65% / ±5pp"},
        {"target": 0.65, "band_pp": 0.04, "label": "65% / ±4pp"},
        {"target": 0.65, "band_pp": 0.03, "label": "65% / ±3pp"},
    ]

    baseline_results = []
    for s in baseline_scenarios:
        print(f"  Running: {s['label']} …")
        res = run_baseline(df, start_idx, s["target"], s["band_pp"])
        m = baseline_metrics(res, s["target"], s["band_pp"])
        m["label"] = s["label"]
        m["stress"] = stress_test(res)
        baseline_results.append(m)

        tag = "LIQUIDATED" if m["liquidated"] else "SAFE"
        print(f"    [{tag}] Mean LTV={m['mean_ltv']:.1f}%  Buffer={m['min_buffer']:.1f}pp  Reb/mo={m['reb_mo']:.1f}")

    # ── 2) GARCH: find configs near 65% mean LTV ──
    print("\n" + "=" * 78)
    print(" GARCH APPROACH — Searching for ~65% mean LTV configs")
    print("=" * 78)

    base_config = StrategyConfig()
    train_n = base_config.garch_lookback_years * HOURS_PER_YEAR
    print("  Fitting GARCH(1,1)-t …")
    garch_params, _ = fit_garch(df["log_return"].values[:train_n])
    print(f"  α+β = {garch_params.persistence:.6f}   ν = {garch_params.nu:.2f}\n")

    garch_scenarios = [
        {"safety": 1.15, "util": 0.90, "floor": 0.05, "label": "1.15× / 90% / 5pp"},
        {"safety": 1.10, "util": 0.90, "floor": 0.05, "label": "1.10× / 90% / 5pp"},
        {"safety": 1.10, "util": 0.85, "floor": 0.05, "label": "1.10× / 85% / 5pp"},
        {"safety": 1.05, "util": 0.90, "floor": 0.05, "label": "1.05× / 90% / 5pp"},
        {"safety": 1.00, "util": 0.90, "floor": 0.05, "label": "1.00× / 90% / 5pp"},
        {"safety": 1.15, "util": 0.95, "floor": 0.05, "label": "1.15× / 95% / 5pp"},
        {"safety": 1.10, "util": 0.95, "floor": 0.05, "label": "1.10× / 95% / 5pp"},
    ]

    garch_results = []
    for s in garch_scenarios:
        cfg = copy(base_config)
        cfg.safety_multiplier = s["safety"]
        cfg.target_utilization = s["util"]
        cfg.min_band_half_width = s["floor"]

        print(f"  Running: {s['label']} …")
        res = run_backtest(df, garch_params, cfg)
        m_raw = compute_metrics(res, cfg)

        hours = len(res)
        days = hours / 24
        total_reb = m_raw["total_rebalances"]
        volume = m_raw["total_rebalance_volume_usd"]

        m = {
            "label": s["label"],
            "mean_ltv": m_raw["mean_ltv_pct"],
            "max_ltv_intra": m_raw["max_ltv_intra_pct"],
            "min_buffer": m_raw["min_intra_dist_to_liq_pct"],
            "hours_5pp": m_raw["hours_within_5pct_of_liq"],
            "total_reb": total_reb,
            "reb_mo": m_raw["rebalances_per_month"],
            "delever": m_raw["deleveraging_events"],
            "relever": m_raw["releveraging_events"],
            "volume": volume,
            "avg_reb_pct_aum": (volume / total_reb) / (res["collateral_usd"].mean()) * 100 if total_reb > 0 else 0,
            "liquidated": m_raw["min_intra_dist_to_liq_pct"] <= 0,
            "stress": stress_test(res),
        }
        garch_results.append(m)

        tag = "LIQUIDATED" if m["liquidated"] else "SAFE"
        print(f"    [{tag}] Mean LTV={m['mean_ltv']:.1f}%  Buffer={m['min_buffer']:.1f}pp  Reb/mo={m['reb_mo']:.1f}")

    # ── 3) GARCH SEARCH TABLE ──
    W = 90
    print(f"\n{'=' * W}")
    print(" GARCH CONFIG SEARCH — Finding ~65% Mean LTV")
    print(f"{'=' * W}")
    print(f"  {'Config':<28} {'Mean LTV':>10} {'Max LTV':>10} {'Min Buf':>10} {'Reb/mo':>10} {'Status':<15}")
    print(f"  {'─' * 83}")
    for r in garch_results:
        status = "LIQUIDATED!!" if r["liquidated"] else "safe"
        near = " ◄" if 64.0 <= r["mean_ltv"] <= 66.0 else ""
        print(
            f"  {r['label']:<28} {r['mean_ltv']:>9.1f}% "
            f"{r['max_ltv_intra']:>9.1f}% {r['min_buffer']:>8.1f}pp "
            f"{r['reb_mo']:>9.1f}  {status}{near}"
        )
    print(f"  {'─' * 83}")

    # ── 4) Pick best GARCH config closest to 65% (non-liquidated) ──
    safe_garch = [r for r in garch_results if not r["liquidated"]]
    if safe_garch:
        best_garch = min(safe_garch, key=lambda r: abs(r["mean_ltv"] - 65.0))
    else:
        best_garch = min(garch_results, key=lambda r: abs(r["mean_ltv"] - 65.0))
        print("\n  ⚠ WARNING: All GARCH configs at ~65% mean LTV caused liquidation!")

    # Pick best baseline (65% ±5pp is the natural one, but show all)
    best_baseline = baseline_results[0]  # 65% / ±5pp
    for b in baseline_results:
        if not b["liquidated"] and abs(b["mean_ltv"] - 65.0) < abs(best_baseline["mean_ltv"] - 65.0):
            best_baseline = b

    # ── 5) HEAD-TO-HEAD COMPARISON ──
    print(f"\n{'=' * W}")
    print(" HEAD-TO-HEAD COMPARISON — ~65% Mean LTV")
    print(f"{'=' * W}")
    print(f"\n  {'Metric':<30} {'Baseline':<25} {'GARCH':<25}")
    print(f"  {'─' * 78}")

    bl = best_baseline
    gc = best_garch

    bl_tag = f"Fixed {bl['label']}" if not bl["liquidated"] else f"Fixed {bl['label']} ⚠"
    gc_tag = gc["label"] if not gc["liquidated"] else f"{gc['label']} ⚠"

    print(f"  {'Config':<30} {bl_tag:<25} {gc_tag:<25}")
    print(f"  {'Mean LTV':<30} {bl['mean_ltv']:>9.1f} %{'':<14} {gc['mean_ltv']:>9.1f} %")
    print(f"  {'Max LTV (intra-hour)':<30} {bl['max_ltv_intra']:>9.1f} %{'':<14} {gc['max_ltv_intra']:>9.1f} %")

    buf_winner = " ◄" if bl["min_buffer"] > gc["min_buffer"] else ""
    buf_winner_g = " ◄" if gc["min_buffer"] > bl["min_buffer"] else ""
    print(f"  {'Min buffer to 86%':<30} {bl['min_buffer']:>7.1f} pp{buf_winner:<14} {gc['min_buffer']:>7.1f} pp{buf_winner_g}")

    print(f"  {'Hours < 5pp from liq':<30} {bl['hours_5pp']:>9d}{'':<15} {gc['hours_5pp']:>9d}")

    reb_winner = " ◄" if bl["reb_mo"] < gc["reb_mo"] else ""
    reb_winner_g = " ◄" if gc["reb_mo"] < bl["reb_mo"] else ""
    print(f"  {'Rebalances / month':<30} {bl['reb_mo']:>9.1f}{reb_winner:<15} {gc['reb_mo']:>9.1f}{reb_winner_g}")

    print(f"  {'  De-leverage':<30} {bl['delever']:>9d}{'':<15} {gc['delever']:>9d}")
    print(f"  {'  Re-leverage':<30} {bl['relever']:>9d}{'':<15} {gc['relever']:>9d}")
    print(f"  {'Rebalance volume (USD)':<30} ${bl['volume']:>14,.0f}   ${gc['volume']:>14,.0f}")
    print(f"  {'Avg rebal (% of AUM)':<30} {bl['avg_reb_pct_aum']:>8.2f} %{'':<14} {gc['avg_reb_pct_aum']:>8.2f} %")

    bl_status = "NO LIQUIDATION" if not bl["liquidated"] else "*** LIQUIDATED ***"
    gc_status = "NO LIQUIDATION" if not gc["liquidated"] else "*** LIQUIDATED ***"
    print(f"  {'─' * 78}")
    print(f"  {'Result':<30} {bl_status:<25} {gc_status:<25}")
    print(f"  {'─' * 78}")

    # ── 6) STRESS TEST COMPARISON ──
    print(f"\n{'=' * W}")
    print(" STRESS TEST COMPARISON — ~65% Mean LTV")
    print(f"{'=' * W}")
    print(f"\n  {'Event':<25} {'Baseline Buffer':>16} {'GARCH Buffer':>16} {'Baseline Reb':>14} {'GARCH Reb':>12}")
    print(f"  {'─' * 83}")

    bl_stress = {s["period"]: s for s in bl.get("stress", [])}
    gc_stress = {s["period"]: s for s in gc.get("stress", [])}

    for name, _, _ in STRESS:
        bs = bl_stress.get(name)
        gs = gc_stress.get(name)
        if not bs and not gs:
            continue

        bl_buf = f"{bs['min_buffer']:>7.1f} pp" if bs else "n/a"
        gc_buf = f"{gs['min_buffer']:>7.1f} pp" if gs else "n/a"
        bl_reb = f"{bs['rebalances']:>6d}" if bs else "n/a"
        gc_reb = f"{gs['rebalances']:>6d}" if gs else "n/a"

        bl_tag = ""
        gc_tag = ""
        if bs and not bs["survived"]:
            bl_tag = " !!"
        if gs and not gs["survived"]:
            gc_tag = " !!"

        print(f"  {name:<25} {bl_buf:>16}{bl_tag}   {gc_buf:>16}{gc_tag}   {bl_reb:>8}   {gc_reb:>8}")

    print(f"  {'─' * 83}")
    print(f"  Liquidation threshold: 86.00%")

    # ── 7) ALL BASELINE CONFIGS TABLE ──
    print(f"\n{'=' * W}")
    print(" ALL BASELINE SCENARIOS AT 65% TARGET")
    print(f"{'=' * W}")
    print(f"  {'Config':<20} {'Mean LTV':>10} {'Max LTV':>10} {'Min Buf':>10} {'Reb/mo':>10} {'Status':<15}")
    print(f"  {'─' * 75}")
    for r in baseline_results:
        status = "LIQUIDATED!!" if r["liquidated"] else "safe"
        print(
            f"  {r['label']:<20} {r['mean_ltv']:>9.1f}% "
            f"{r['max_ltv_intra']:>9.1f}% {r['min_buffer']:>8.1f}pp "
            f"{r['reb_mo']:>9.1f}  {status}"
        )
    print(f"  {'─' * 75}")
    print()


if __name__ == "__main__":
    main()
