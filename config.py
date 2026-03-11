from dataclasses import dataclass


@dataclass
class StrategyConfig:
    """Phase 1: Fixed-GARCH Volatility-Adjusted Debt Management."""

    # Protocol hard constraints
    liquidation_ltv: float = 0.86       # absolute ceiling — CANNOT be breached

    # GARCH calibration
    garch_lookback_years: int = 3       # training window for fixed-parameter fit

    # Risk management
    confidence_level: float = 0.999     # 99.9% VaR (one-tail)
    reaction_hours: int = 24            # worst-case time to execute a rebalance
    safety_multiplier: float = 1.5      # extra buffer on top of VaR

    # LTV targeting
    target_utilization: float = 0.70    # fraction of max-safe LTV to target
    min_ltv: float = 0.10               # floor for lower band
    min_target_ltv: float = 0.15        # floor for target LTV

    # Rebalance bands
    band_width_scale: float = 1.5       # band half-width = scale * σ * √(horizon)
    band_horizon_hours: int = 12        # horizon for band width sizing
    min_band_half_width: float = 0.0    # floor on band half-width (e.g. 0.05 = 5 pp)
    min_rebalance_usd: float = 100.0    # ignore dust rebalances

    # Economics
    net_yield_apr: float = 0.04         # deploy APR minus borrow APR
    rebalance_cost_bps: float = 5.0     # gas + spread per rebalance

    # Initial position
    initial_btc_qty: float = 10.0       # starting collateral (BTC)
