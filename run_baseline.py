#!/usr/bin/env python3
"""Baseline: Fixed LTV with static bands — no GARCH, no volatility model.

Target LTV = 60%, rebalance when LTV drifts ±10 pp (i.e., hits 50% or 70%).
Rebalance back to 60% target. Compare against GARCH-based approach.
"""

import os
import sys
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from src.data import load_btc_data

HOURS_PER_YEAR = 365 * 24

# ── Baseline parameters ──
LIQUIDATION_LTV = 0.86
INITIAL_BTC = 10.0
REBALANCE_COST_BPS = 5.0

SCENARIOS = [
    {"target": 0.60, "band_pp": 0.10, "label": "60% target / ±10pp"},
    {"target": 0.60, "band_pp": 0.075, "label": "60% target / ±7.5pp"},
    {"target": 0.60, "band_pp": 0.05, "label": "60% target / ±5pp"},
]


def run_baseline(df: pd.DataFrame, start_idx: int, target: float, band_pp: float) -> pd.DataFrame:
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


def print_results(results, label, target, band_pp):
    hours = len(results)
    days = hours / 24
    upper = target + band_pp
    lower = target - band_pp

    total_reb = int(results["rebalanced"].sum())
    delever_n = int((results["rebalance_direction"] == "delever").sum())
    relever_n = int((results["rebalance_direction"] == "relever").sum())

    W = 70
    print(f"\n{'=' * W}")
    print(f" BASELINE — {label}")
    print(f"{'=' * W}")

    print(f"\n--- Overview ---")
    print(f"  Period            {results['datetime'].iloc[0].date()} → {results['datetime'].iloc[-1].date()}")
    print(f"  Duration          {days:.0f} days  ({days/365:.2f} yr)")
    print(f"  BTC               ${results['btc_price'].iloc[0]:>10,.0f}  →  ${results['btc_price'].iloc[-1]:>10,.0f}")

    print(f"\n--- LTV Performance ---")
    print(f"  Target LTV            {target * 100:>8.1f} %")
    print(f"  Bands                 {lower * 100:.1f}% – {upper * 100:.1f}%")
    print(f"  Mean LTV              {results['ltv'].mean() * 100:>8.2f} %")
    print(f"  Median LTV            {results['ltv'].median() * 100:>8.2f} %")
    print(f"  Max LTV (close)       {results['ltv'].max() * 100:>8.2f} %")
    print(f"  Max LTV (intra-hr)    {results['max_ltv_intra_hour'].max() * 100:>8.2f} %")
    print(f"  Liquidation           {LIQUIDATION_LTV * 100:>8.1f} %")
    print(f"  Min buffer (intra)    {results['intra_hour_dist_to_liq'].min() * 100:>8.2f} pp")
    print(f"  Hours < 5pp from liq  {int((results['intra_hour_dist_to_liq'] < 0.05).sum()):>8d}")
    print(f"  Hours < 10pp from liq {int((results['intra_hour_dist_to_liq'] < 0.10).sum()):>8d}")

    liquidated = results['intra_hour_dist_to_liq'].min() <= 0
    if liquidated:
        first_liq = results.loc[results['intra_hour_dist_to_liq'] <= 0].iloc[0]
        print(f"\n  ** LIQUIDATION at {first_liq['datetime']} **")
        print(f"     BTC price: ${first_liq['btc_price']:,.0f}  LTV: {first_liq['max_ltv_intra_hour']*100:.2f}%")

    print(f"\n--- Rebalancing ---")
    print(f"  Total                 {total_reb:>8d}")
    print(f"  De-leverage           {delever_n:>8d}")
    print(f"  Re-leverage           {relever_n:>8d}")
    print(f"  Per month             {total_reb / max(days/30, 1):>8.1f}")
    print(f"  Volume (USD)          ${results['rebalance_amount_usd'].abs().sum():>14,.0f}")

    STRESS = [
        ("May 2021 Crash", "2021-05-01", "2021-06-30"),
        ("Luna / UST Collapse", "2022-05-01", "2022-06-30"),
        ("FTX Collapse", "2022-11-01", "2022-12-31"),
        ("2022 Bear Market", "2022-01-01", "2022-12-31"),
        ("Oct 2025 Flash Crash", "2025-10-01", "2025-10-31"),
    ]

    print(f"\n--- Stress Tests ---")
    for name, start, end in STRESS:
        mask = (results["datetime"] >= start) & (results["datetime"] <= end)
        chunk = results.loc[mask]
        if chunk.empty:
            continue
        btc_start = chunk["btc_price"].iloc[0]
        btc_low = chunk["btc_price"].min()
        dd = (btc_low - btc_start) / btc_start * 100
        min_buf = chunk["intra_hour_dist_to_liq"].min() * 100
        tag = "SURVIVED" if min_buf > 0 else "** LIQUIDATED **"
        reb = int(chunk["rebalanced"].sum())
        print(f"\n  [{tag}]  {name}")
        print(f"    BTC drawdown        {dd:>+8.1f} %")
        print(f"    Max LTV (intra)     {chunk['max_ltv_intra_hour'].max()*100:>8.2f} %")
        print(f"    Min buffer          {min_buf:>8.2f} pp")
        print(f"    Rebalances          {reb:>8d}")

    print(f"\n{'=' * W}")
    if not liquidated:
        print(f"  RESULT: NO LIQUIDATION  —  worst-case buffer {results['intra_hour_dist_to_liq'].min()*100:.2f} pp")
    else:
        print(f"  RESULT: *** LIQUIDATION DETECTED ***")
    print(f"{'=' * W}")

    return {
        "label": label,
        "mean_ltv": results['ltv'].mean() * 100,
        "max_ltv_intra": results['max_ltv_intra_hour'].max() * 100,
        "min_buffer": results['intra_hour_dist_to_liq'].min() * 100,
        "reb_mo": total_reb / max(days / 30, 1),
        "liquidated": liquidated,
    }


def main():
    data_path = os.path.join(ROOT, "data", "BTCUSDT_1h.csv")
    print("Loading data …")
    df = load_btc_data(data_path)

    start_idx = 3 * HOURS_PER_YEAR
    print(f"Backtest start: {df['datetime'].iloc[start_idx].date()}\n")

    summaries = []
    for s in SCENARIOS:
        print(f"Running: {s['label']} …")
        res = run_baseline(df, start_idx, s["target"], s["band_pp"])
        summary = print_results(res, s["label"], s["target"], s["band_pp"])
        summaries.append(summary)

    # ── Quick comparison ──
    W = 78
    print(f"\n{'=' * W}")
    print(" QUICK COMPARISON — Static Baselines (No Vol Model)")
    print(f"{'=' * W}")
    print(f"  {'Config':<30} {'Mean LTV':>10} {'Max LTV':>10} {'Min Buffer':>12} {'Rebal/mo':>10}")
    print(f"  {'─' * 72}")
    for s in summaries:
        flag = " !!" if s["liquidated"] else ""
        print(
            f"  {s['label']:<30} {s['mean_ltv']:>9.1f}% "
            f"{s['max_ltv_intra']:>9.1f}% {s['min_buffer']:>10.1f} pp "
            f"{s['reb_mo']:>9.1f}{flag}"
        )
    print(f"  {'─' * 72}")
    print(f"  Liquidation threshold: 86.00%\n")


if __name__ == "__main__":
    main()
