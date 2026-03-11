#!/usr/bin/env python3
"""2×2 Sensitivity Analysis: safety_multiplier × target_utilization."""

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

HOURS_PER_YEAR = 365 * 24

# ── Fine-grain grid ──
SAFETY_MULTS = [1.15, 1.2, 1.25, 1.3]
TARGET_UTILS = [0.70, 0.75, 0.80, 0.85]


def main():
    base_config = StrategyConfig()

    # Load data once
    data_path = os.path.join(ROOT, "data", "BTCUSDT_1h.csv")
    print("Loading data …")
    df = load_btc_data(data_path)

    # Fit GARCH once (same model for all runs)
    train_n = base_config.garch_lookback_years * HOURS_PER_YEAR
    train_returns = df["log_return"].values[:train_n]
    print("Fitting GARCH(1,1)-t …")
    garch_params, _ = fit_garch(train_returns)
    print(f"  α+β = {garch_params.persistence:.6f}   ν = {garch_params.nu:.2f}\n")

    # ── Run all 4 combos ──
    results_grid = []

    for sm in SAFETY_MULTS:
        for tu in TARGET_UTILS:
            label = f"safety={sm:.2f}× | util={tu:.0%}"
            print(f"Running: {label} …")

            cfg = copy(base_config)
            cfg.safety_multiplier = sm
            cfg.target_utilization = tu

            res = run_backtest(df, garch_params, cfg)
            m = compute_metrics(res, cfg)
            stress = run_stress_tests(res)

            # Find worst stress period
            worst_stress_buffer = min(
                (s["min_dist_to_liq_pct"] for s in stress), default=999
            )
            worst_stress_name = ""
            for s in stress:
                if s["min_dist_to_liq_pct"] == worst_stress_buffer:
                    worst_stress_name = s["period"]

            results_grid.append(
                {
                    "safety_mult": sm,
                    "target_util": tu,
                    "label": label,
                    "mean_ltv": m["mean_ltv_pct"],
                    "max_ltv_intra": m["max_ltv_intra_pct"],
                    "min_buffer_pp": m["min_intra_dist_to_liq_pct"],
                    "hours_within_5pp": m["hours_within_5pct_of_liq"],
                    "total_rebalances": m["total_rebalances"],
                    "rebal_per_month": m["rebalances_per_month"],
                    "delever_events": m["deleveraging_events"],
                    "relever_events": m["releveraging_events"],
                    "rebal_volume": m["total_rebalance_volume_usd"],
                    "worst_stress_name": worst_stress_name,
                    "worst_stress_buffer": worst_stress_buffer,
                    "liquidated": m["min_intra_dist_to_liq_pct"] <= 0,
                }
            )

    # ── Print comparison table ──
    W = 78
    print("\n" + "=" * W)
    print(" SENSITIVITY ANALYSIS: safety_multiplier × target_utilization")
    print("=" * W)

    for r in results_grid:
        tag = "** LIQUIDATED **" if r["liquidated"] else "SAFE"
        print(f"\n  [{tag}]  {r['label']}")
        print(f"  {'─' * 50}")
        print(f"    Mean LTV               {r['mean_ltv']:>8.2f} %")
        print(f"    Max LTV (intra-hour)    {r['max_ltv_intra']:>8.2f} %")
        print(f"    Min buffer to 86%       {r['min_buffer_pp']:>8.2f} pp")
        print(f"    Hours < 5 pp from liq   {r['hours_within_5pp']:>8d}")
        print(f"    Rebalances / month      {r['rebal_per_month']:>8.1f}")
        print(f"    Total rebalances        {r['total_rebalances']:>8d}")
        print(f"      De-leverage           {r['delever_events']:>8d}")
        print(f"      Re-leverage           {r['relever_events']:>8d}")
        print(f"    Rebalance volume        ${r['rebal_volume']:>14,.0f}")
        print(f"    Worst stress period     {r['worst_stress_name']}")
        print(f"    Worst stress buffer     {r['worst_stress_buffer']:>8.2f} pp")

    # ── Side-by-side summary ──
    print(f"\n{'=' * W}")
    print(" QUICK COMPARISON")
    print(f"{'=' * W}")
    header = f"  {'Config':<30} {'Mean LTV':>10} {'Max LTV':>10} {'Min Buffer':>12} {'Rebal/mo':>10}"
    print(header)
    print(f"  {'─' * 72}")
    for r in results_grid:
        flag = " !!" if r["liquidated"] else ""
        print(
            f"  {r['label']:<30} {r['mean_ltv']:>9.1f}% {r['max_ltv_intra']:>9.1f}% "
            f"{r['min_buffer_pp']:>10.1f} pp {r['rebal_per_month']:>9.1f}{flag}"
        )
    print(f"  {'─' * 72}")
    print(f"  Liquidation threshold: 86.00%\n")


if __name__ == "__main__":
    main()
