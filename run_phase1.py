#!/usr/bin/env python3
"""Phase 1 Backtest — Fixed-GARCH Volatility-Adjusted Debt Management.

Fits GARCH(1,1) with Student-t on a 3-year training window, then
walks forward through the remaining history applying volatility-scaled
LTV bands with a hard 86 % liquidation ceiling.
"""

import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from config import StrategyConfig
from src.data import load_btc_data
from src.garch import fit_garch
from src.backtest import run_backtest
from src.analysis import (
    compute_metrics,
    run_stress_tests,
    print_report,
    save_plots,
)

HOURS_PER_YEAR = 365 * 24


def main():
    config = StrategyConfig()

    # ── Load data ──
    data_path = os.path.join(ROOT, "data", "BTCUSDT_1h.csv")
    print("Loading BTC hourly data …")
    df = load_btc_data(data_path)
    print(
        f"  {len(df):,} candles  "
        f"{df['datetime'].iloc[0].date()} → {df['datetime'].iloc[-1].date()}"
    )

    # ── Fit GARCH on training window ──
    train_n = config.garch_lookback_years * HOURS_PER_YEAR
    train_returns = df["log_return"].values[:train_n]

    print(
        f"\nFitting GARCH(1,1)-t on {config.garch_lookback_years}-yr "
        f"window ({len(train_returns):,} hrs) …"
    )
    garch_params, _ = fit_garch(train_returns)
    print(f"  α + β = {garch_params.persistence:.6f}   ν = {garch_params.nu:.2f}")

    # ── Run backtest ──
    bt_start = df["datetime"].iloc[train_n].date()
    print(f"\nRunning walk-forward backtest from {bt_start} …")
    results = run_backtest(df, garch_params, config)
    print(f"  {len(results):,} hours simulated")

    # ── Analysis ──
    metrics = compute_metrics(results, config)
    stress = run_stress_tests(results)
    print_report(metrics, stress, garch_params)

    # ── Save artefacts ──
    results.to_csv(os.path.join(ROOT, "output", "phase1_results.csv"), index=False)
    print("Results saved → output/phase1_results.csv")

    plots = save_plots(results, os.path.join(ROOT, "plots"))
    for p in plots:
        print(f"Plot saved  → {os.path.basename(p)}")


if __name__ == "__main__":
    main()
