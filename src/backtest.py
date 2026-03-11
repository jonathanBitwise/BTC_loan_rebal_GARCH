import numpy as np
import pandas as pd
from .garch import compute_conditional_vol, GARCHParams
from .ltv_engine import compute_bands

HOURS_PER_YEAR = 365 * 24


def run_backtest(
    df: pd.DataFrame,
    garch_params: GARCHParams,
    config,
) -> pd.DataFrame:
    """Walk-forward backtest with fixed GARCH parameters.

    Uses close prices for LTV tracking and LOW prices for intra-hour
    liquidation checks (worst-case within each candle).
    """
    train_end = config.garch_lookback_years * HOURS_PER_YEAR
    if train_end >= len(df):
        raise ValueError(
            f"Need ≥ {train_end} hours for {config.garch_lookback_years}-yr "
            f"training window, got {len(df)}"
        )

    # --- conditional vol for full series (fixed params) ---
    sigma_series = compute_conditional_vol(df["log_return"].values, garch_params)

    # --- initial state ---
    btc_qty = config.initial_btc_qty
    btc_price = df["close"].iloc[train_end]
    collateral = btc_qty * btc_price

    bands_init = compute_bands(
        max(sigma_series[train_end], 1e-8), config, garch_params.nu
    )
    debt_usdc = bands_init["target"] * collateral

    cum_yield = 0.0
    cum_costs = 0.0

    records = []

    for i in range(train_end, len(df)):
        btc_price = df["close"].iloc[i]
        low_price = df["low"].iloc[i]
        collateral = btc_qty * btc_price
        current_ltv = debt_usdc / collateral if collateral > 0 else 0.0

        # Intra-hour worst case (wick to candle low)
        max_ltv_intra = debt_usdc / (btc_qty * low_price) if low_price > 0 else 0.0

        # --- dynamic bands ---
        sigma_t = max(sigma_series[i], 1e-8)
        bands = compute_bands(sigma_t, config, garch_params.nu)

        # --- rebalance logic ---
        rebalanced = False
        rebalance_amount = 0.0
        direction = None

        if current_ltv > bands["upper"]:
            new_debt = bands["target"] * collateral
            amt = debt_usdc - new_debt
            if abs(amt) >= config.min_rebalance_usd:
                debt_usdc = new_debt
                rebalance_amount = amt
                rebalanced = True
                direction = "delever"

        elif current_ltv < bands["lower"]:
            new_debt = bands["target"] * collateral
            amt = new_debt - debt_usdc
            if abs(amt) >= config.min_rebalance_usd:
                debt_usdc = new_debt
                rebalance_amount = amt
                rebalanced = True
                direction = "relever"

        # --- accrue yield ---
        hourly_yield = debt_usdc * (config.net_yield_apr / HOURS_PER_YEAR)
        cum_yield += hourly_yield

        # --- rebalance cost ---
        if rebalanced:
            cum_costs += abs(rebalance_amount) * config.rebalance_cost_bps / 10_000

        # --- post-rebalance LTV ---
        post_ltv = debt_usdc / collateral if collateral > 0 else 0.0

        records.append(
            {
                "datetime": df["datetime"].iloc[i],
                "btc_price": btc_price,
                "btc_low": low_price,
                "collateral_usd": collateral,
                "debt_usdc": debt_usdc,
                "ltv": post_ltv,
                "max_ltv_intra_hour": max_ltv_intra,
                "target_ltv": bands["target"],
                "upper_band": bands["upper"],
                "lower_band": bands["lower"],
                "max_safe_ltv": bands["max_safe"],
                "sigma_t": sigma_t,
                "var_h": bands["var_h"],
                "rebalanced": rebalanced,
                "rebalance_direction": direction,
                "rebalance_amount_usd": rebalance_amount,
                "hourly_yield_usd": hourly_yield,
                "cumulative_yield_usd": cum_yield,
                "cumulative_costs_usd": cum_costs,
                "distance_to_liquidation": config.liquidation_ltv - post_ltv,
                "intra_hour_dist_to_liq": config.liquidation_ltv - max_ltv_intra,
            }
        )

    return pd.DataFrame(records)
