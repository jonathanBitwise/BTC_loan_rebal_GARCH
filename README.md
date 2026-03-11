# Lombard BTC Vault — Phase 1: Volatility-Adjusted Debt Management

GARCH(1,1)-based LTV management system for BTC-collateralised USDC borrowing. The model dynamically adjusts target LTV using conditional volatility estimates to prevent liquidation (86% threshold) under all historical market conditions.

## Quick Start

```bash
pip install -r requirements.txt
python run_phase1.py          # Main backtest (GARCH model)
python run_sensitivity.py     # Parameter grid sweep
python run_band_floor.py      # Band floor sensitivity
python run_baseline.py        # Static LTV baseline (no model)
python run_65_comparison.py   # Head-to-head: baseline vs GARCH at 65% LTV
python run_vol_accuracy.py    # GARCH forecast accuracy analysis
```

## Project Structure

```
.
├── config.py                  # Strategy parameters (dataclass)
├── src/
│   ├── data.py                # Data loading, log returns
│   ├── garch.py               # GARCH(1,1)-t fitting & conditional vol
│   ├── ltv_engine.py          # VaR → max safe LTV → target & bands
│   ├── backtest.py            # Walk-forward backtester
│   └── analysis.py            # Metrics, stress tests, plots
├── run_phase1.py              # Main backtest entry point
├── run_sensitivity.py         # Safety multiplier × utilisation grid
├── run_band_floor.py          # Min band half-width sensitivity
├── run_baseline.py            # Static LTV baseline comparison
├── run_65_comparison.py       # Baseline vs GARCH at ~65% mean LTV
├── run_vol_accuracy.py        # Forecast accuracy validation
├── data/
│   └── BTCUSDT_1h.csv         # Binance hourly candles (2017–2026)
├── docs/
│   ├── Strategy_Blueprint.md  # Original strategy design document
│   └── Phase1_Findings.md     # Full analysis writeup with tables
├── plots/                     # Generated diagnostic charts
└── output/                    # Backtest result CSVs
```

## Key Findings

See [docs/Phase1_Findings.md](docs/Phase1_Findings.md) for the full writeup. Highlights:

- **Zero liquidations** across all tested configurations over 5.5 years of out-of-sample data
- **GARCH value scales with leverage**: at 65% mean LTV, GARCH provides 8.4pp buffer vs baseline's 3.9–5.5pp
- **5pp band floor** cuts rebalancing ~60% with negligible safety impact
- **Model is a conservative regime detector**: +22% vol over-prediction during crises = wider safety margins when they matter most

## Data

Binance BTCUSDT hourly candles. Training: Aug 2017 – Aug 2020. Backtest: Aug 2020 – Mar 2026. Covers COVID, 2021 bull, Luna/UST, FTX collapse, 2022 bear, and Oct 2025 flash crash.
