#!/usr/bin/env python3
"""Sensitivity: band half-width floor across two base configs."""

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

CONFIGS = [
    {"safety_multiplier": 1.15, "target_utilization": 0.85, "label": "1.15× / 85%"},
    {"safety_multiplier": 1.20, "target_utilization": 0.85, "label": "1.20× / 85%"},
]

FLOORS_PP = [0, 5]  # in percentage points


def main():
    base = StrategyConfig()

    data_path = os.path.join(ROOT, "data", "BTCUSDT_1h.csv")
    print("Loading data …")
    df = load_btc_data(data_path)

    train_n = base.garch_lookback_years * HOURS_PER_YEAR
    print("Fitting GARCH(1,1)-t …")
    garch_params, _ = fit_garch(df["log_return"].values[:train_n])
    print(f"  α+β = {garch_params.persistence:.6f}   ν = {garch_params.nu:.2f}\n")

    all_results = []

    for base_cfg in CONFIGS:
        for floor_pp in FLOORS_PP:
            cfg = copy(base)
            cfg.safety_multiplier = base_cfg["safety_multiplier"]
            cfg.target_utilization = base_cfg["target_utilization"]
            cfg.min_band_half_width = floor_pp / 100.0

            label = f"{base_cfg['label']} | floor={floor_pp}pp"
            print(f"Running: {label} …")

            res = run_backtest(df, garch_params, cfg)
            m = compute_metrics(res, cfg)
            stress = run_stress_tests(res)

            worst_buf = min((s["min_dist_to_liq_pct"] for s in stress), default=999)
            worst_name = ""
            for s in stress:
                if s["min_dist_to_liq_pct"] == worst_buf:
                    worst_name = s["period"]

            all_results.append({
                "base": base_cfg["label"],
                "floor_pp": floor_pp,
                "label": label,
                "mean_ltv": m["mean_ltv_pct"],
                "max_ltv_intra": m["max_ltv_intra_pct"],
                "min_buffer": m["min_intra_dist_to_liq_pct"],
                "hours_5pp": m["hours_within_5pct_of_liq"],
                "total_reb": m["total_rebalances"],
                "reb_mo": m["rebalances_per_month"],
                "delever": m["deleveraging_events"],
                "relever": m["releveraging_events"],
                "volume": m["total_rebalance_volume_usd"],
                "worst_name": worst_name,
                "worst_buf": worst_buf,
                "liquidated": m["min_intra_dist_to_liq_pct"] <= 0,
            })

    # ── Print ──
    W = 78
    print("\n" + "=" * W)
    print(" BAND FLOOR SENSITIVITY")
    print("=" * W)

    for base_cfg in CONFIGS:
        subset = [r for r in all_results if r["base"] == base_cfg["label"]]
        print(f"\n  Base config: {base_cfg['label']}")
        print(f"  {'─' * 70}")
        print(
            f"  {'Floor':>7}  {'Mean LTV':>10}  {'Max LTV':>10}  "
            f"{'Min Buf':>10}  {'Reb/mo':>8}  {'Total':>7}  {'Volume':>16}"
        )
        print(f"  {'─' * 70}")
        for r in subset:
            tag = " !!" if r["liquidated"] else ""
            print(
                f"  {r['floor_pp']:>5}pp  {r['mean_ltv']:>9.1f}%  "
                f"{r['max_ltv_intra']:>9.1f}%  {r['min_buffer']:>8.1f}pp  "
                f"{r['reb_mo']:>7.1f}  {r['total_reb']:>7d}  "
                f"${r['volume']:>14,.0f}{tag}"
            )
        print(f"  {'─' * 70}")

    # ── Detail for each ──
    print(f"\n{'=' * W}")
    print(" DETAILED BREAKDOWN")
    print("=" * W)

    for r in all_results:
        tag = "** LIQUIDATED **" if r["liquidated"] else "SAFE"
        print(f"\n  [{tag}]  {r['label']}")
        print(f"    Mean LTV               {r['mean_ltv']:>8.2f} %")
        print(f"    Max LTV (intra-hour)    {r['max_ltv_intra']:>8.2f} %")
        print(f"    Min buffer to 86%       {r['min_buffer']:>8.2f} pp")
        print(f"    Hours < 5pp from liq    {r['hours_5pp']:>8d}")
        print(f"    Rebalances / month      {r['reb_mo']:>8.1f}")
        print(f"    Total rebalances        {r['total_reb']:>8d}")
        print(f"      De-leverage           {r['delever']:>8d}")
        print(f"      Re-leverage           {r['relever']:>8d}")
        print(f"    Rebalance volume        ${r['volume']:>14,.0f}")
        print(f"    Worst stress period     {r['worst_name']}")
        print(f"    Worst stress buffer     {r['worst_buf']:>8.2f} pp")

    print()


if __name__ == "__main__":
    main()
