#!/usr/bin/env python3
"""GARCH Volatility Forecast Accuracy Analysis.

Compares GARCH conditional vol (σ_t) against forward-looking realized vol
across the entire out-of-sample window (Aug 2020 – Mar 2026).
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from scipy import stats

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from config import StrategyConfig
from src.data import load_btc_data
from src.garch import fit_garch, compute_conditional_vol

HOURS_PER_YEAR = 365 * 24


def realized_vol(log_returns, start, window):
    """Realized vol over [start, start+window) in decimal hourly units."""
    end = min(start + window, len(log_returns))
    chunk = log_returns[start:end]
    if len(chunk) < window // 2:
        return np.nan
    return np.std(chunk, ddof=1)


def main():
    data_path = os.path.join(ROOT, "data", "BTCUSDT_1h.csv")
    print("Loading data …")
    df = load_btc_data(data_path)

    config = StrategyConfig()
    train_n = config.garch_lookback_years * HOURS_PER_YEAR

    print("Fitting GARCH(1,1)-t on training window …")
    garch_params, _ = fit_garch(df["log_return"].values[:train_n])
    print(f"  α={garch_params.alpha:.4f}  β={garch_params.beta:.4f}  "
          f"persistence={garch_params.persistence:.6f}  ν={garch_params.nu:.2f}\n")

    # Compute conditional vol for full series
    sigma_series = compute_conditional_vol(df["log_return"].values, garch_params)
    log_rets = df["log_return"].values

    # Out-of-sample window
    oos_start = train_n
    oos_end = len(df)
    print(f"Out-of-sample: {df['datetime'].iloc[oos_start].date()} → "
          f"{df['datetime'].iloc[oos_end-1].date()} ({oos_end - oos_start} hours)\n")

    # ═══════════════════════════════════════════════════════════
    #  Compute forecast vs realized at multiple horizons
    # ═══════════════════════════════════════════════════════════
    HORIZONS = [24, 72, 168]  # 1 day, 3 days, 1 week
    HORIZON_LABELS = ["24h (1 day)", "72h (3 days)", "168h (1 week)"]

    # Sample every 24 hours to avoid massive overlap
    sample_indices = list(range(oos_start, oos_end - max(HORIZONS), 24))

    results = {}
    for h, hlabel in zip(HORIZONS, HORIZON_LABELS):
        forecasts = []
        realized = []
        dates = []

        for idx in sample_indices:
            if idx + h > oos_end:
                break
            # GARCH forecast: σ_t scaled to h-hour vol
            # The model gives hourly σ_t, so h-hour vol forecast = σ_t × √h
            forecast_vol = sigma_series[idx] * np.sqrt(h)

            # Realized vol: std of log returns over next h hours, scaled
            rv = realized_vol(log_rets, idx, h) * np.sqrt(h)

            if not np.isnan(rv):
                forecasts.append(forecast_vol)
                realized.append(rv)
                dates.append(df["datetime"].iloc[idx])

        results[hlabel] = {
            "forecasts": np.array(forecasts),
            "realized": np.array(realized),
            "dates": dates,
            "horizon": h,
        }

    # ═══════════════════════════════════════════════════════════
    #  Statistical Analysis
    # ═══════════════════════════════════════════════════════════
    W = 85
    print("=" * W)
    print(" GARCH FORECAST ACCURACY — OUT-OF-SAMPLE")
    print("=" * W)

    for hlabel, r in results.items():
        f = r["forecasts"]
        rv = r["realized"]
        errors = f - rv
        abs_errors = np.abs(errors)
        pct_errors = errors / rv * 100

        # Mincer-Zarnowitz regression: realized = α + β × forecast + ε
        # Perfect forecast: α=0, β=1
        slope, intercept, r_value, p_value, std_err = stats.linregress(f, rv)
        r_squared = r_value ** 2

        # Rank correlation (Spearman) — does the model rank vol regimes correctly?
        spearman_r, spearman_p = stats.spearmanr(f, rv)

        # Directional accuracy — when forecast says "above median vol", is realized also above median?
        median_f = np.median(f)
        median_rv = np.median(rv)
        directional = np.mean(
            ((f > median_f) & (rv > median_rv)) | ((f <= median_f) & (rv <= median_rv))
        ) * 100

        # Bias
        mean_bias = np.mean(errors)
        mean_bias_pct = mean_bias / np.mean(rv) * 100

        # Percentile coverage — how often is realized vol within reasonable bounds of forecast?
        within_50pct = np.mean(np.abs(pct_errors) < 50) * 100
        within_30pct = np.mean(np.abs(pct_errors) < 30) * 100

        # Tail accuracy — when forecast is in top 10%, how does realized compare?
        top10_threshold = np.percentile(f, 90)
        top10_mask = f >= top10_threshold
        if top10_mask.sum() > 0:
            top10_realized_mean = np.mean(rv[top10_mask])
            top10_forecast_mean = np.mean(f[top10_mask])
            bottom90_realized_mean = np.mean(rv[~top10_mask])
        else:
            top10_realized_mean = top10_forecast_mean = bottom90_realized_mean = np.nan

        print(f"\n  ── {hlabel} ──")
        print(f"  {'Observations':<35} {len(f):>10d}")
        print(f"  {'Mean forecast vol':<35} {np.mean(f)*100:>10.3f} %")
        print(f"  {'Mean realized vol':<35} {np.mean(rv)*100:>10.3f} %")
        print(f"  {'Mean bias (forecast - realized)':<35} {mean_bias*100:>+10.4f} %")
        print(f"  {'Mean bias (% of realized)':<35} {mean_bias_pct:>+10.2f} %")
        print(f"  {'MAE':<35} {np.mean(abs_errors)*100:>10.4f} %")
        print(f"  {'RMSE':<35} {np.sqrt(np.mean(errors**2))*100:>10.4f} %")
        print(f"  {'─' * 55}")
        print(f"  {'Mincer-Zarnowitz slope (β)':<35} {slope:>10.4f}   (ideal=1.0)")
        print(f"  {'Mincer-Zarnowitz intercept (α)':<35} {intercept*100:>10.4f} % (ideal=0)")
        print(f"  {'R²':<35} {r_squared:>10.4f}")
        print(f"  {'─' * 55}")
        print(f"  {'Spearman rank correlation':<35} {spearman_r:>10.4f}")
        print(f"  {'Directional accuracy':<35} {directional:>9.1f} %")
        print(f"  {'Within ±30% of realized':<35} {within_30pct:>9.1f} %")
        print(f"  {'Within ±50% of realized':<35} {within_50pct:>9.1f} %")
        print(f"  {'─' * 55}")
        print(f"  {'Top-10% forecast: mean forecast':<35} {top10_forecast_mean*100:>10.3f} %")
        print(f"  {'Top-10% forecast: mean realized':<35} {top10_realized_mean*100:>10.3f} %")
        print(f"  {'Bottom-90%: mean realized':<35} {bottom90_realized_mean*100:>10.3f} %")
        print(f"  {'Separation ratio (top10/bottom90)':<35} {top10_realized_mean/bottom90_realized_mean:>10.2f}×")

    # ═══════════════════════════════════════════════════════════
    #  Regime-based accuracy
    # ═══════════════════════════════════════════════════════════
    print(f"\n{'=' * W}")
    print(" REGIME-BASED ACCURACY (24h horizon)")
    print(f"{'=' * W}")

    r24 = results["24h (1 day)"]
    f24 = r24["forecasts"]
    rv24 = r24["realized"]

    # Define regimes by forecast vol percentile
    regimes = [
        ("Calm (bottom 25%)", 0, 25),
        ("Normal (25-75%)", 25, 75),
        ("Elevated (75-90%)", 75, 90),
        ("Crisis (top 10%)", 90, 100),
    ]

    print(f"\n  {'Regime':<30} {'Obs':>6} {'Avg Forecast':>14} {'Avg Realized':>14} {'Bias':>10} {'Rank ρ':>10}")
    print(f"  {'─' * 84}")

    for name, lo, hi in regimes:
        lo_thresh = np.percentile(f24, lo)
        hi_thresh = np.percentile(f24, hi)
        if lo == 0:
            mask = f24 <= hi_thresh
        elif hi == 100:
            mask = f24 > lo_thresh
        else:
            mask = (f24 > lo_thresh) & (f24 <= hi_thresh)

        n = mask.sum()
        if n < 5:
            continue
        avg_f = np.mean(f24[mask]) * 100
        avg_rv = np.mean(rv24[mask]) * 100
        bias = (avg_f - avg_rv) / avg_rv * 100
        if n > 3:
            sp, _ = stats.spearmanr(f24[mask], rv24[mask])
        else:
            sp = np.nan
        print(f"  {name:<30} {n:>6d} {avg_f:>13.3f}% {avg_rv:>13.3f}% {bias:>+9.1f}% {sp:>10.3f}")

    print(f"  {'─' * 84}")

    # ═══════════════════════════════════════════════════════════
    #  Time series of forecast vs realized (annualized)
    # ═══════════════════════════════════════════════════════════
    print(f"\n{'=' * W}")
    print(" ANNUALIZED VOL: FORECAST vs REALIZED (24h)")
    print(f"{'=' * W}")

    # Convert to annualized for intuitive reading
    ann_factor = np.sqrt(HOURS_PER_YEAR)
    f24_ann = f24 / np.sqrt(24) * ann_factor * 100  # back to hourly then to annual
    rv24_ann = rv24 / np.sqrt(24) * ann_factor * 100

    # Quarterly averages
    dates24 = pd.Series(r24["dates"])
    quarter_df = pd.DataFrame({
        "date": dates24,
        "forecast_ann": f24_ann,
        "realized_ann": rv24_ann,
    })
    quarter_df["quarter"] = quarter_df["date"].dt.to_period("Q")
    quarterly = quarter_df.groupby("quarter").agg(
        forecast=("forecast_ann", "mean"),
        realized=("realized_ann", "mean"),
        obs=("forecast_ann", "count"),
    )

    print(f"\n  {'Quarter':<12} {'Forecast':>12} {'Realized':>12} {'Bias':>10} {'Obs':>6}")
    print(f"  {'─' * 52}")
    for q, row in quarterly.iterrows():
        bias = (row["forecast"] - row["realized"]) / row["realized"] * 100
        print(f"  {str(q):<12} {row['forecast']:>10.1f}% {row['realized']:>10.1f}% {bias:>+9.1f}% {int(row['obs']):>6d}")
    print(f"  {'─' * 52}")

    # ═══════════════════════════════════════════════════════════
    #  Plots
    # ═══════════════════════════════════════════════════════════
    out_dir = os.path.join(ROOT, "plots")

    # Plot 1: Scatter — forecast vs realized (24h)
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    for ax, (hlabel, r) in zip(axes, results.items()):
        f = r["forecasts"] * 100
        rv = r["realized"] * 100
        ax.scatter(f, rv, alpha=0.15, s=5, color="tab:blue")
        lims = [0, max(f.max(), rv.max()) * 1.05]
        ax.plot(lims, lims, "r--", linewidth=1, label="Perfect forecast")
        # Regression line
        slope, intercept, _, _, _ = stats.linregress(f, rv)
        x_fit = np.linspace(lims[0], lims[1], 100)
        ax.plot(x_fit, intercept + slope * x_fit, "g-", linewidth=1,
                label=f"OLS: β={slope:.2f}, R²={stats.linregress(f, rv).rvalue**2:.3f}")
        ax.set_xlabel("GARCH Forecast Vol (%)")
        ax.set_ylabel("Realized Vol (%)")
        ax.set_title(hlabel)
        ax.legend(fontsize=8)
        ax.set_xlim(lims)
        ax.set_ylim(lims)
        ax.set_aspect("equal")
    fig.suptitle("GARCH Forecast vs Realized Volatility (Out-of-Sample)", fontsize=13)
    fig.tight_layout()
    path = os.path.join(out_dir, "vol_forecast_scatter.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"\nSaved: {path}")

    # Plot 2: Time series — annualized forecast vs realized (24h)
    fig, ax = plt.subplots(figsize=(16, 5))
    dates_plot = r24["dates"]
    ax.plot(dates_plot, f24_ann, color="tab:red", linewidth=0.5, alpha=0.6, label="GARCH Forecast")
    ax.plot(dates_plot, rv24_ann, color="tab:blue", linewidth=0.5, alpha=0.6, label="Realized (24h)")
    # Rolling 7-day averages for clarity
    window = 7
    f_smooth = pd.Series(f24_ann).rolling(window).mean()
    rv_smooth = pd.Series(rv24_ann).rolling(window).mean()
    ax.plot(dates_plot, f_smooth, color="tab:red", linewidth=1.5, label="Forecast (7d avg)")
    ax.plot(dates_plot, rv_smooth, color="tab:blue", linewidth=1.5, label="Realized (7d avg)")
    ax.set_ylabel("Annualized Volatility (%)")
    ax.legend(fontsize=8)
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=6))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    plt.xticks(rotation=45)
    fig.suptitle("GARCH Forecast vs Realized Vol — Annualized (Out-of-Sample)", fontsize=13)
    fig.tight_layout()
    path = os.path.join(out_dir, "vol_forecast_timeseries.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Saved: {path}")

    # Plot 3: Forecast error over time
    fig, ax = plt.subplots(figsize=(16, 4))
    error_pct = (f24_ann - rv24_ann) / rv24_ann * 100
    error_smooth = pd.Series(error_pct).rolling(30).mean()
    ax.fill_between(dates_plot, error_pct, alpha=0.2, color="tab:orange")
    ax.plot(dates_plot, error_smooth, color="tab:orange", linewidth=1.5, label="30d rolling avg error")
    ax.axhline(0, color="black", linewidth=0.5)
    ax.set_ylabel("Forecast Error (% of realized)")
    ax.legend(fontsize=8)
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=6))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    plt.xticks(rotation=45)
    fig.suptitle("GARCH Forecast Bias Over Time (positive = over-predicts vol)", fontsize=13)
    fig.tight_layout()
    path = os.path.join(out_dir, "vol_forecast_error.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Saved: {path}")

    print("\nDone.\n")


if __name__ == "__main__":
    main()
