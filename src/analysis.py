import pandas as pd
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates


# ────────────────────────────────────────────────────────────
#  Metrics
# ────────────────────────────────────────────────────────────
def compute_metrics(results: pd.DataFrame, config) -> dict:
    hours = len(results)
    days = hours / 24

    total_reb = int(results["rebalanced"].sum())
    delever_n = int((results["rebalance_direction"] == "delever").sum())
    relever_n = int((results["rebalance_direction"] == "relever").sum())

    net_pnl = (
        results["cumulative_yield_usd"].iloc[-1]
        - results["cumulative_costs_usd"].iloc[-1]
    )
    init_coll = results["collateral_usd"].iloc[0]

    return {
        "backtest_period": (
            f"{results['datetime'].iloc[0].date()} → "
            f"{results['datetime'].iloc[-1].date()}"
        ),
        "duration_days": round(days, 1),
        "duration_years": round(days / 365, 2),
        "initial_btc_price": round(results["btc_price"].iloc[0], 2),
        "final_btc_price": round(results["btc_price"].iloc[-1], 2),
        "btc_return_pct": round(
            (results["btc_price"].iloc[-1] / results["btc_price"].iloc[0] - 1) * 100,
            2,
        ),
        "initial_collateral_usd": round(init_coll, 2),
        "total_rebalances": total_reb,
        "deleveraging_events": delever_n,
        "releveraging_events": relever_n,
        "rebalances_per_month": round(total_reb / max(days / 30, 1), 2),
        "mean_ltv_pct": round(results["ltv"].mean() * 100, 2),
        "median_ltv_pct": round(results["ltv"].median() * 100, 2),
        "max_ltv_pct": round(results["ltv"].max() * 100, 2),
        "max_ltv_intra_pct": round(results["max_ltv_intra_hour"].max() * 100, 2),
        "min_dist_to_liq_pct": round(
            results["distance_to_liquidation"].min() * 100, 2
        ),
        "min_intra_dist_to_liq_pct": round(
            results["intra_hour_dist_to_liq"].min() * 100, 2
        ),
        "hours_within_5pct_of_liq": int(
            (results["intra_hour_dist_to_liq"] < 0.05).sum()
        ),
        "mean_target_ltv_pct": round(results["target_ltv"].mean() * 100, 2),
        "total_yield_usd": round(results["cumulative_yield_usd"].iloc[-1], 2),
        "total_costs_usd": round(results["cumulative_costs_usd"].iloc[-1], 2),
        "net_pnl_usd": round(net_pnl, 2),
        "yield_on_initial_collateral_pct": round(net_pnl / init_coll * 100, 2),
        "annualized_yield_pct": round(
            net_pnl / init_coll / max(days / 365, 0.01) * 100, 2
        ),
        "total_rebalance_volume_usd": round(
            results["rebalance_amount_usd"].abs().sum(), 2
        ),
        "max_single_rebalance_usd": round(
            results["rebalance_amount_usd"].abs().max(), 2
        ),
    }


# ────────────────────────────────────────────────────────────
#  Stress Tests
# ────────────────────────────────────────────────────────────
STRESS_WINDOWS = [
    ("COVID Crash", "2020-03-01", "2020-04-15"),
    ("May 2021 Crash", "2021-05-01", "2021-06-30"),
    ("Luna / UST Collapse", "2022-05-01", "2022-06-30"),
    ("FTX Collapse", "2022-11-01", "2022-12-31"),
    ("2022 Bear Market (full year)", "2022-01-01", "2022-12-31"),
    ("Oct 2025 Flash Crash", "2025-10-01", "2025-10-31"),
]


def run_stress_tests(results: pd.DataFrame) -> list[dict]:
    reports = []
    for name, start, end in STRESS_WINDOWS:
        mask = (results["datetime"] >= start) & (results["datetime"] <= end)
        chunk = results.loc[mask]
        if chunk.empty:
            continue

        btc_start = chunk["btc_price"].iloc[0]
        btc_low = chunk["btc_price"].min()

        reports.append(
            {
                "period": name,
                "start": start,
                "end": end,
                "hours": len(chunk),
                "btc_start": round(btc_start, 2),
                "btc_low": round(btc_low, 2),
                "btc_max_drawdown_pct": round(
                    (btc_low - btc_start) / btc_start * 100, 2
                ),
                "max_ltv_pct": round(chunk["ltv"].max() * 100, 2),
                "max_ltv_intra_pct": round(
                    chunk["max_ltv_intra_hour"].max() * 100, 2
                ),
                "min_dist_to_liq_pct": round(
                    chunk["intra_hour_dist_to_liq"].min() * 100, 2
                ),
                "rebalances": int(chunk["rebalanced"].sum()),
                "deleveraging": int(
                    (chunk["rebalance_direction"] == "delever").sum()
                ),
                "mean_sigma_pct": round(chunk["sigma_t"].mean() * 100, 4),
                "max_sigma_pct": round(chunk["sigma_t"].max() * 100, 4),
            }
        )
    return reports


# ────────────────────────────────────────────────────────────
#  Console Report
# ────────────────────────────────────────────────────────────
def print_report(metrics: dict, stress: list[dict], garch_params) -> None:
    W = 70
    print("\n" + "=" * W)
    print(" PHASE 1 BACKTEST — Volatility-Adjusted Debt Management")
    print("=" * W)

    print("\n--- GARCH(1,1) Parameters (Student-t) ---")
    print(f"  mu (mean)      {garch_params.mu:>12.6f}  %/hr")
    print(f"  omega          {garch_params.omega:>12.8f}")
    print(f"  alpha (ARCH)   {garch_params.alpha:>12.6f}")
    print(f"  beta  (GARCH)  {garch_params.beta:>12.6f}")
    print(f"  persistence    {garch_params.persistence:>12.6f}")
    print(f"  nu (DoF)       {garch_params.nu:>12.2f}")

    print(f"\n--- Backtest Overview ---")
    print(f"  Period          {metrics['backtest_period']}")
    print(f"  Duration        {metrics['duration_days']} days  ({metrics['duration_years']} yr)")
    print(
        f"  BTC             ${metrics['initial_btc_price']:>10,.0f}"
        f"  ->  ${metrics['final_btc_price']:>10,.0f}"
        f"  ({metrics['btc_return_pct']:+.1f}%)"
    )

    print(f"\n--- LTV Performance ---")
    print(f"  Mean LTV            {metrics['mean_ltv_pct']:>8.2f} %")
    print(f"  Median LTV          {metrics['median_ltv_pct']:>8.2f} %")
    print(f"  Max LTV (close)     {metrics['max_ltv_pct']:>8.2f} %")
    print(f"  Max LTV (intra-hr)  {metrics['max_ltv_intra_pct']:>8.2f} %")
    print(f"  Liquidation         {86.00:>8.2f} %")
    print(
        f"  Min buffer (intra)  {metrics['min_intra_dist_to_liq_pct']:>8.2f} pp"
    )
    print(f"  Hours < 5 pp gap    {metrics['hours_within_5pct_of_liq']:>8d}")

    print(f"\n--- Rebalancing ---")
    print(f"  Total               {metrics['total_rebalances']:>8d}")
    print(f"  De-leverage         {metrics['deleveraging_events']:>8d}")
    print(f"  Re-leverage         {metrics['releveraging_events']:>8d}")
    print(f"  Per month           {metrics['rebalances_per_month']:>8.1f}")
    print(f"  Volume (USD)        ${metrics['total_rebalance_volume_usd']:>14,.0f}")

    print(f"\n--- Economics (at {metrics['annualized_yield_pct']:.2f}% annualised) ---")
    print(f"  Total yield         ${metrics['total_yield_usd']:>14,.2f}")
    print(f"  Rebalance costs     ${metrics['total_costs_usd']:>14,.2f}")
    print(f"  Net P&L             ${metrics['net_pnl_usd']:>14,.2f}")

    if stress:
        print(f"\n--- Stress Tests ---")
        for s in stress:
            tag = (
                "SURVIVED"
                if s["min_dist_to_liq_pct"] > 0
                else "** LIQUIDATED **"
            )
            print(f"\n  [{tag}]  {s['period']}")
            print(f"    BTC drawdown      {s['btc_max_drawdown_pct']:>+8.1f} %")
            print(f"    Max LTV (intra)   {s['max_ltv_intra_pct']:>8.2f} %")
            print(f"    Min buffer        {s['min_dist_to_liq_pct']:>8.2f} pp")
            print(
                f"    Rebalances        {s['rebalances']:>5d}  "
                f"({s['deleveraging']} de-lever)"
            )
            print(f"    Peak hourly vol   {s['max_sigma_pct']:>8.4f} %")

    print("\n" + "=" * W)
    if metrics["min_intra_dist_to_liq_pct"] > 0:
        print(
            f"  RESULT: NO LIQUIDATION  —  "
            f"worst-case buffer {metrics['min_intra_dist_to_liq_pct']:.2f} pp"
        )
    else:
        print(
            "  RESULT: *** LIQUIDATION DETECTED ***  —  "
            "parameters must be tightened"
        )
    print("=" * W + "\n")


# ────────────────────────────────────────────────────────────
#  Plots
# ────────────────────────────────────────────────────────────
def save_plots(results: pd.DataFrame, out_dir: str) -> list[str]:
    """Generate and save key diagnostic plots. Returns list of file paths."""
    saved = []
    dt = results["datetime"]

    # ── 1. BTC Price + LTV ──
    fig, ax1 = plt.subplots(figsize=(16, 6))
    ax1.plot(dt, results["btc_price"], color="tab:orange", linewidth=0.5, alpha=0.8)
    ax1.set_ylabel("BTC Price (USD)", color="tab:orange")
    ax1.tick_params(axis="y", labelcolor="tab:orange")
    ax1.set_xlabel("")

    ax2 = ax1.twinx()
    ax2.plot(dt, results["ltv"] * 100, color="tab:blue", linewidth=0.4, alpha=0.7, label="LTV")
    ax2.axhline(86, color="red", linestyle="--", linewidth=1, label="Liquidation (86%)")
    ax2.fill_between(
        dt,
        results["lower_band"] * 100,
        results["upper_band"] * 100,
        alpha=0.12,
        color="tab:blue",
        label="Rebalance corridor",
    )
    ax2.set_ylabel("LTV (%)", color="tab:blue")
    ax2.tick_params(axis="y", labelcolor="tab:blue")
    ax2.legend(loc="upper left", fontsize=8)
    ax1.xaxis.set_major_locator(mdates.YearLocator())
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    fig.suptitle("Phase 1 — BTC Price & LTV Trajectory", fontsize=13)
    fig.tight_layout()
    path = f"{out_dir}/phase1_price_ltv.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    saved.append(path)

    # ── 2. Distance to Liquidation ──
    fig, ax = plt.subplots(figsize=(16, 4))
    ax.fill_between(
        dt,
        results["intra_hour_dist_to_liq"] * 100,
        alpha=0.5,
        color="tab:green",
    )
    ax.axhline(5, color="orange", linestyle="--", linewidth=0.8, label="5 pp warning")
    ax.axhline(0, color="red", linewidth=1, label="Liquidation")
    ax.set_ylabel("Buffer to Liquidation (pp)")
    ax.legend(fontsize=8)
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    fig.suptitle("Distance to Liquidation (intra-hour worst case)", fontsize=13)
    fig.tight_layout()
    path = f"{out_dir}/phase1_liquidation_buffer.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    saved.append(path)

    # ── 3. Conditional Volatility ──
    fig, ax = plt.subplots(figsize=(16, 4))
    ax.plot(dt, results["sigma_t"] * 100, linewidth=0.4, color="purple")
    ax.set_ylabel("Conditional Vol σ_t (%/hr)")
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    fig.suptitle("GARCH(1,1) Conditional Volatility", fontsize=13)
    fig.tight_layout()
    path = f"{out_dir}/phase1_cond_vol.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    saved.append(path)

    # ── 4. Cumulative Yield vs Costs ──
    fig, ax = plt.subplots(figsize=(16, 4))
    ax.plot(dt, results["cumulative_yield_usd"], label="Cumulative Yield", color="green")
    ax.plot(dt, results["cumulative_costs_usd"], label="Cumulative Costs", color="red")
    net = results["cumulative_yield_usd"] - results["cumulative_costs_usd"]
    ax.plot(dt, net, label="Net P&L", color="tab:blue", linewidth=1.5)
    ax.set_ylabel("USD")
    ax.legend(fontsize=8)
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    fig.suptitle("Cumulative Economics", fontsize=13)
    fig.tight_layout()
    path = f"{out_dir}/phase1_economics.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    saved.append(path)

    return saved
