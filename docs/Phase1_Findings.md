# Phase 1 Findings: Fixed-GARCH Volatility-Adjusted Debt Management

## 1. Objective

Test whether a GARCH(1,1)-based volatility model can dynamically manage the Loan-to-Value ratio on a BTC-collateralised USDC debt position to **prevent liquidation under all historical market conditions**, including flash crashes and prolonged bear markets.

Liquidation LTV is **86%**. The constraint is absolute — zero tolerance for breach, including intra-hour wicks.

---

## 2. Data

- **Source:** Binance spot BTCUSDT, hourly candles (OHLCV)
- **Range:** 2017-08-17 to 2026-03-10 (74,918 hours / ~8.5 years)
- **Training window:** First 3 years (26,280 hours, Aug 2017 – Aug 2020)
- **Backtest window:** Remaining 5.55 years (48,638 hours, Aug 2020 – Mar 2026)
- **BTC price during backtest:** $11,816 → $70,355 (+495%)

The backtest window covers COVID aftermath, the 2021 bull run, the full 2022 bear market (-66.5% drawdown), the Luna/UST and FTX collapses, and the Oct 2025 flash crash.

---

## 3. Model Design

### 3.1 Statistical Engine: GARCH(1,1) with Student-t

The model estimates **conditional volatility** — how volatile BTC is *right now* — using the recursive equation:

```
σ²_t = ω + α · ε²_{t-1} + β · σ²_{t-1}
```

Where:
- `σ²_t` is the estimated variance at hour t
- `ε_{t-1} = r_{t-1} - μ` is the previous hour's return residual
- `ω, α, β` are fixed parameters estimated on the training window

The innovation distribution is **Student-t** rather than Gaussian, to capture BTC's empirically observed fat tails (extreme moves are far more frequent than a normal distribution predicts).

**Fitted parameters:**

| Parameter | Value | Interpretation |
|---|---|---|
| μ (mean) | 0.0088 %/hr | Near-zero hourly drift |
| ω (constant) | 0.00223 | Small baseline variance |
| α (ARCH) | 0.0644 | Recent shocks matter |
| β (GARCH) | 0.9359 | Past variance is highly persistent |
| α + β (persistence) | 1.0003 | Near unit root — vol shocks decay extremely slowly |
| ν (degrees of freedom) | 3.08 | Very fat tails; extreme moves are common |

The persistence ≈ 1.0 means that when volatility spikes (e.g., during a crash), it stays elevated for an extended period rather than quickly reverting. This is critical for the strategy: the model remains cautious well after a crash begins.

The ν ≈ 3.08 means the tail mass is vastly heavier than Gaussian. A 99.9th percentile move under this t-distribution is much larger than the same percentile under a normal, which translates directly into wider safety buffers.

### 3.2 From Volatility to Maximum Safe LTV

At each hour, the model converts the conditional volatility into a **maximum safe LTV** through three steps:

**Step 1 — VaR:** Compute the worst-case BTC drop over a 24-hour reaction horizon at 99.9% confidence:

```
VaR_24h = t_quantile(0.999, ν) × scale × σ_t × √24
```

Where `scale = √((ν-2)/ν)` standardises the t-distribution to unit variance.

**Step 2 — Max safe LTV:** If BTC drops by VaR, the LTV expands by `exp(VaR)`. For the new LTV to remain below 86%:

```
max_safe_ltv = 0.86 × exp(-safety_multiplier × VaR_24h)
```

The `safety_multiplier` (tested from 1.15× to 1.5×) adds a buffer on top of the statistical estimate. At 1.0× you trust the model exactly; at 1.5× you assume the worst case could be 50% worse than the model predicts.

**Step 3 — Target and bands:**

```
target_ltv = max_safe_ltv × target_utilization
upper_band = target + band_half_width    (capped at max_safe)
lower_band = target - band_half_width    (floored at 10%)
band_half_width = max(1.5 × σ_t × √12,  min_band_floor)
```

The band width scales with current volatility — wider bands in volatile markets avoid costly churn. A **minimum band floor** (see Section 4.4) prevents unnecessary rebalancing during calm periods when LTV drift is negligible.

### 3.3 Rebalancing Logic

The strategy does **not** rebalance on a fixed schedule. It only acts when the LTV drifts outside the corridor:

- **LTV > upper band:** BTC has dropped. Repay USDC debt to bring LTV back to target (de-leverage).
- **LTV < lower band:** BTC has risen. Borrow more USDC to bring LTV back to target (re-leverage).

This is purely a debt management operation — no BTC is bought or sold.

### 3.4 Liquidation Checking

The backtest checks liquidation proximity using **intra-hour low prices** (candle wicks), not just close prices. This is the conservative approach: if the hourly low would have caused LTV > 86%, the strategy is considered failed regardless of where the hour closed.

---

## 4. Sensitivity Analysis

Three parameters control the aggression of the strategy:

1. **`safety_multiplier`** — how much extra buffer on top of the GARCH VaR estimate
2. **`target_utilization`** — what fraction of the max safe LTV to actually target
3. **`min_band_half_width`** — floor on the rebalance corridor width (in pp), preventing needless rebalancing in calm markets

All combinations tested survived the full backtest with zero liquidation events.

### 4.1 Mean LTV (%)

Higher = more capital deployed = more yield potential.

| | 70% util | 75% util | 80% util | 85% util |
|---|---|---|---|---|
| **1.15×** | 49.5 | 53.0 | 56.5 | 60.1 |
| **1.20×** | 49.1 | 52.6 | 56.1 | 59.6 |
| **1.25×** | 48.7 | 52.2 | 55.6 | 59.1 |
| **1.30×** | 48.3 | 51.7 | 55.1 | 58.6 |

### 4.2 Minimum Buffer to Liquidation (pp)

Distance between worst-case intra-hour LTV and the 86% liquidation threshold. Lower = closer call.

| | 70% util | 75% util | 80% util | 85% util |
|---|---|---|---|---|
| **1.15×** | 26.3 | 22.1 | 18.2 | 14.6 |
| **1.20×** | 26.6 | 22.3 | 18.9 | 14.9 |
| **1.25×** | 26.8 | 22.9 | 19.4 | 15.5 |
| **1.30×** | 27.4 | 23.3 | 19.4 | 15.8 |

### 4.3 Rebalances per Month

On-chain transaction frequency. Each rebalance incurs gas and spread costs.

| | 70% util | 75% util | 80% util | 85% util |
|---|---|---|---|---|
| **1.15×** | 25.3 | 28.2 | 30.8 | 34.9 |
| **1.20×** | 26.1 | 29.1 | 32.4 | 36.3 |
| **1.25×** | 27.0 | 31.1 | 33.9 | 37.6 |
| **1.30×** | 28.0 | 31.6 | 35.4 | 38.7 |

### 4.4 Implied Yield at 3% Net Spread

Approximate annualised return on BTC collateral, assuming a constant 3% net spread (deploy APR minus borrow APR) and ignoring currency mismatch:

```
yield_on_btc ≈ mean_ltv × net_spread
```

| | 70% util | 75% util | 80% util | 85% util |
|---|---|---|---|---|
| **1.15×** | 1.49% | 1.59% | 1.70% | 1.80% |
| **1.20×** | 1.47% | 1.58% | 1.68% | 1.79% |
| **1.25×** | 1.46% | 1.57% | 1.67% | 1.77% |
| **1.30×** | 1.45% | 1.55% | 1.65% | 1.76% |

Note: these yields are based on an assumed net spread, not historical protocol data. The actual yield depends on real-time borrow and deployment rates, which fluctuate with DeFi utilization.

### 4.5 Band Floor: Reducing Rebalance Churn

Without a floor, the band half-width contracts to near zero in calm markets (when σ_t is small). This causes a problem: even though BTC isn't moving much, normal daily noise (~2% at 40 annualised vol) repeatedly crosses tight bands, generating frequent rebalances that serve no risk management purpose.

A **minimum band floor** prevents this. The floor sets a minimum LTV drift threshold before a rebalance triggers, regardless of how calm the market is. Results for two candidate configurations:

**1.25× / 75% (conservative)**

| Floor | Mean LTV | Min Buffer | Rebal/mo | Volume |
|---|---|---|---|---|
| 0 pp | 52.2% | 22.9 pp | 31.1 | $38.8M |
| 3 pp | 52.0% | 23.6 pp | 23.3 | $35.2M |
| **5 pp** | **51.6%** | **22.8 pp** | **12.5** | **$25.6M** |
| 7 pp | 51.1% | 19.6 pp | 6.8 | $17.6M |

**1.15× / 80% (moderate)**

| Floor | Mean LTV | Min Buffer | Rebal/mo | Volume |
|---|---|---|---|---|
| 0 pp | 56.5% | 18.2 pp | 30.8 | $38.9M |
| 3 pp | 56.4% | 19.7 pp | 24.0 | $36.1M |
| **5 pp** | **56.0%** | **18.1 pp** | **12.9** | **$26.1M** |
| 7 pp | 55.5% | 14.5 pp | 7.6 | $19.5M |

The **5 pp floor** is the sweet spot: it cuts rebalancing by ~60% (from ~31/mo to ~13/mo) while barely affecting mean LTV or liquidation buffer. The 7 pp floor reduces rebalancing further but begins to erode the safety margin, as wider bands allow LTV to drift further before corrective action.

### 4.6 Pushing Toward 60% Mean LTV

Reaching ~60% mean LTV requires 85% target utilization. Two configurations tested with the 5 pp band floor:

| Config | Mean LTV | Max LTV (intra) | Min Buffer | Rebal/mo |
|---|---|---|---|---|
| 1.15× / 85% / 5pp | 59.5% | 71.3% | 14.7 pp | 14.8 |
| 1.20× / 85% / 5pp | 59.0% | 71.5% | 14.5 pp | 15.7 |

At a 3% assumed net spread, 60% mean LTV yields approximately **1.8% annualised on BTC collateral**.

The tradeoff is a thinner margin of safety: ~15 pp between worst-case intra-hour LTV and the 86% liquidation ceiling. This buffer held historically, but production risks not captured in the backtest (oracle lag, execution delay, unprecedented moves) all eat into it.

**For comparison — the conservative alternative:**

| Config | Mean LTV | Min Buffer | Rebal/mo | Implied yield (3% spread) |
|---|---|---|---|---|
| 1.25× / 75% / 5pp | 51.6% | 22.8 pp | 12.5 | ~1.55% |
| 1.15× / 85% / 5pp | 59.5% | 14.7 pp | 14.8 | ~1.79% |

The aggressive config earns ~24 bps more annually but operates with 8 pp less liquidation buffer. This is the core tradeoff the strategy must resolve before going to production.

---

## 5. Stress Test Results

Results shown for the baseline configuration (safety=1.25×, util=75%).

| Event | BTC Drawdown | Max LTV (intra) | Buffer to 86% | Rebalances | Peak Vol (σ/hr) |
|---|---|---|---|---|---|
| May 2021 Crash | -49.4% | 49.3% | 36.7 pp | 48 | 3.26% |
| Luna / UST Collapse | -52.7% | 53.2% | 32.8 pp | 58 | 2.74% |
| FTX Collapse | -23.5% | 55.4% | 30.6 pp | 76 | 2.03% |
| 2022 Bear Market | -66.5% | 55.4% | 30.6 pp | 408 | 2.74% |
| Oct 2025 Flash Crash | -8.5% | 55.0% | 31.0 pp | 29 | 0.97% |

The model survived the 2022 bear market (66.5% peak-to-trough drawdown over 12 months) with a comfortable 30+ pp buffer. During the fastest crash (May 2021, ~50% in weeks), the GARCH model detected the vol spike early and de-levered pre-emptively.

---

## 6. Baseline Comparison: GARCH vs Static LTV

To quantify the value of the GARCH model, we compare it against a simple static approach: fixed target LTV with fixed ±pp rebalance bands. The baseline uses the same backtest window (Aug 2020 – Mar 2026), the same 86% liquidation threshold, and the same intra-hour wick-based liquidation checking. The only difference is the absence of any volatility model — the baseline sits at a fixed target and rebalances mechanically when LTV drifts outside the band.

### 6.1 At ~60% Mean LTV

| | Baseline (60% / ±5pp) | GARCH (1.15× / 85% / 5pp) |
|---|---|---|
| Mean LTV | 59.6% | 59.5% |
| Max LTV (intra-hour) | 75.4% | 71.3% |
| Min buffer to 86% | 10.6 pp | 14.7 pp |
| Rebalances / month | 3.8 | 14.8 |
| Rebalance volume | $6.3M | $25.9M |

At 60% mean LTV, both approaches survive comfortably. The GARCH model provides **4.1 pp more worst-case buffer** (14.7 vs 10.6), but at ~4× the rebalancing frequency and volume. The baseline is simple, cheap, and adequate at this leverage level.

Tighter baseline bands improve safety but increase cost:

| Baseline Config | Mean LTV | Min Buffer | Rebal/mo |
|---|---|---|---|
| 60% / ±10pp | 59.2% | 4.3 pp | 1.3 |
| 60% / ±7.5pp | 59.4% | 10.2 pp | 1.4 |
| 60% / ±5pp | 59.6% | 10.6 pp | 3.8 |

### 6.2 At ~65% Mean LTV

Pushing to 65% mean LTV is where the comparison becomes more revealing. For the baseline, the target is set to 65% with various band widths. For GARCH, reaching ~65% requires pushing to 90% target utilisation with a 1.00× safety multiplier (i.e., trusting the model exactly with zero additional margin).

**All configurations at ~65% mean LTV:**

| Config | Mean LTV | Max LTV (intra) | Min Buffer | Rebal/mo |
|---|---|---|---|---|
| Baseline 65% / ±5pp | 64.7% | 82.1% | 3.9 pp | 4.1 |
| Baseline 65% / ±4pp | 64.8% | 80.5% | 5.5 pp | 6.4 |
| Baseline 65% / ±3pp | 64.8% | 80.7% | 5.3 pp | 9.7 |
| GARCH 1.00× / 90% / 5pp | 64.6% | 77.6% | 8.4 pp | 14.6 |

**Head-to-head (best baseline vs GARCH at ~65%):**

| | Baseline (65% / ±4pp) | GARCH (1.00× / 90% / 5pp) |
|---|---|---|
| Mean LTV | 64.8% | 64.6% |
| Max LTV (intra-hour) | 80.5% | 77.6% |
| Min buffer to 86% | 5.5 pp | 8.4 pp |
| Hours < 5pp from liq | 0 | 0 |
| Rebalances / month | 6.4 | 14.6 |
| Rebalance volume | $10.7M | $29.5M |

The GARCH model provides **2.9 pp more buffer** than the best safe baseline (8.4 vs 5.5 pp). The ±5pp baseline barely survives at 3.9 pp — one slightly worse wick than anything observed in 8.5 years and it's liquidated.

### 6.3 Stress Test Comparison at 65% Mean LTV

| Event | Baseline (±4pp) Buffer | GARCH Buffer | Baseline Rebal | GARCH Rebal |
|---|---|---|---|---|
| May 2021 Crash | 5.5 pp | 16.2 pp | 4 | 49 |
| Luna / UST Collapse | 13.7 pp | 14.2 pp | 38 | 48 |
| FTX Collapse | 14.8 pp | 12.2 pp | 15 | 24 |
| 2022 Bear Market | 13.7 pp | 11.9 pp | 133 | 201 |
| Oct 2025 Flash Crash | 11.7 pp | 12.0 pp | 4 | 14 |

The **May 2021 crash is the key differentiator**: GARCH had a 16.2 pp buffer while the baseline had only 5.5 pp. The GARCH model detected the volatility spike early and de-levered preemptively. The baseline sat at exactly 65% LTV when the crash hit and had to react after the fact.

In other stress periods (FTX, 2022 bear), the approaches perform comparably — the crashes were slower-moving and the baseline had time to reactively de-lever.

### 6.4 Worst Moments — Where Each Approach Nearly Fails

The full-backtest worst hour reveals a critical difference in *when* and *why* each approach is most vulnerable:

| Config | Worst Hour | BTC Close | BTC Low (wick) | Buffer to 86% |
|---|---|---|---|---|
| Baseline 65% / ±5pp | 2021-12-04 05:00 | $47,538 | $42,000 | 3.9 pp |
| Baseline 65% / ±4pp | 2021-12-04 05:00 | $47,538 | $42,000 | 5.5 pp |
| Baseline 65% / ±3pp | 2021-05-19 12:00 | $35,235 | $32,489 | 5.3 pp |
| GARCH 1.00× / 90% / 5pp | 2021-04-18 03:00 | $55,014 | $50,931 | 8.4 pp |

The baselines are most vulnerable during **intra-hour wicks** (Dec 4, 2021: BTC closed at $47.5K but wicked to $42K — an 11.6% candle wick). They sit at exactly the target LTV when the wick hits because they have no awareness that volatility is elevated.

The GARCH model's worst moment is a completely different, earlier event (Apr 2021), and even then it had 8.4 pp of buffer. By Dec 2021, the model had already detected elevated volatility and reduced its target LTV below where the baselines were operating.

### 6.5 When Does GARCH Justify Its Cost?

| Mean LTV Target | GARCH Buffer Advantage | GARCH Rebal Cost | Verdict |
|---|---|---|---|
| ~52% (conservative) | ~8 pp more | 3× more rebalancing | Marginal — baseline is adequate |
| ~60% (moderate) | ~4 pp more | 4× more rebalancing | Debatable — depends on risk tolerance |
| ~65% (aggressive) | ~3 pp more | 2.3× more rebalancing | **Compelling** — baseline buffer is dangerously thin |

The GARCH model's value proposition strengthens as leverage increases. At conservative leverage, a simple static approach provides sufficient safety margin. At 65% mean LTV, the baseline's margin of safety is thin enough that the GARCH model's predictive de-leveraging becomes critical to survival.

---

## 7. GARCH Forecast Accuracy

Before relying on the GARCH model for LTV decisions, we validate how well its volatility forecasts match realised outcomes across the entire out-of-sample window (Aug 2020 – Mar 2026, 2,020 non-overlapping daily observations).

The model produces a conditional volatility estimate σ_t at each hour. We scale this to an H-hour forecast (σ_t × √H) and compare against realised volatility (standard deviation of log returns over the next H hours).

### 7.1 Headline Accuracy Metrics

| Metric | 24h (1 day) | 72h (3 days) | 168h (1 week) |
|---|---|---|---|
| Mean bias (% of realised) | +3.9% | −0.1% | −2.2% |
| R² | 0.42 | 0.42 | 0.41 |
| Mincer-Zarnowitz slope (ideal = 1.0) | 0.73 | 0.65 | 0.58 |
| Spearman rank correlation | 0.64 | 0.63 | 0.64 |
| Directional accuracy | 72.7% | 72.4% | 73.1% |
| Within ±50% of realised | 75.5% | 82.0% | 86.9% |

**Interpretation:** The model is near-unbiased on average (< 4% mean bias). R² ≈ 0.42 means it explains ~42% of vol variance — typical for GARCH on crypto and competitive with more complex alternatives. The MZ slope < 1.0 indicates the model *under-reacts*: it doesn't move enough from its mean. When it predicts very high vol, realised is somewhat lower; when it predicts calm, realised is somewhat higher. This under-reaction is conservative for our use case — it means the model over-estimates vol during crises, producing wider-than-necessary safety buffers when they matter most.

### 7.2 Regime-Based Accuracy (24h horizon)

The model's ability to distinguish volatility regimes is more important than point-forecast precision:

| Regime | Obs | Avg Forecast | Avg Realised | Bias | Rank ρ |
|---|---|---|---|---|---|
| Calm (bottom 25%) | 505 | 1.53% | 1.65% | −7.6% | 0.26 |
| Normal (25–75%) | 1,010 | 2.46% | 2.46% | +0.1% | 0.32 |
| Elevated (75–90%) | 303 | 3.78% | 3.61% | +4.9% | 0.17 |
| Crisis (top 10%) | 202 | 6.05% | 4.97% | +21.8% | 0.46 |

**Key finding:** When the model flags a crisis (top 10% of forecasts), realised vol is genuinely **2.0× higher** than the bottom 90% average (4.97% vs 2.43%). The model reliably identifies when to de-lever. The +22% over-prediction during crises is the *right* direction to err — it causes the strategy to de-lever more aggressively than strictly necessary, which is exactly the conservative bias we want for liquidation avoidance.

Within-regime ranking (Spearman ρ) is weak (0.17–0.32 in normal/elevated), reflecting the inherent noise in short-horizon vol prediction. But the *between-regime* separation is strong, which is what drives the strategy's crash-time performance.

### 7.3 Quarterly Tracking

The model tracks realised vol closely across all 23 out-of-sample quarters, including structural shifts:

| Period | Forecast (ann.) | Realised (ann.) | Bias |
|---|---|---|---|
| 2021 Q1 (bull peak) | 100.9% | 98.0% | +2.9% |
| 2022 Q2 (Luna/UST) | 65.9% | 67.1% | −1.7% |
| 2023 Q3 (calm) | 31.3% | 26.1% | +19.7% |
| 2024 Q1 (ETF launch) | 51.5% | 50.3% | +2.3% |
| 2025 Q4 (flash crash) | 43.6% | 42.4% | +2.8% |

The largest bias (+19.7%) occurs during the 2023 calm period, when the model's high persistence (α+β ≈ 1.0) kept vol estimates elevated after the 2022 bear market. This is a known limitation of fixed-parameter GARCH — a rolling window (Phase 2) would adapt faster to regime changes.

### 7.4 Implications for the Strategy

The GARCH model is **not a precision vol forecaster** — it's a **regime detector with a conservative bias**. For our strategy, this is the right profile:

1. **Regime separation works.** The 2× separation ratio between crisis and non-crisis periods means the model reliably identifies when to de-lever. This is why GARCH provided 16.2 pp buffer during May 2021 while the static baseline had only 5.5 pp.

2. **Crisis over-prediction is a feature.** The +22% over-prediction during high-vol regimes translates directly into wider safety margins when they matter most. The model errs on the side of de-levering too much rather than too little.

3. **Calm-period stickiness is the main weakness.** The model is slow to reduce vol estimates after a crisis passes, which suppresses mean LTV during calm periods. This explains why achieving 65% mean LTV requires pushing utilisation to 90% — the model is too cautious during normal markets. Rolling GARCH (Phase 2) would help here.

Diagnostic plots saved: `plots/vol_forecast_scatter.png`, `plots/vol_forecast_timeseries.png`, `plots/vol_forecast_error.png`.

---

## 8. Key Observations

**1. Utilisation is the dominant lever.** Moving from 70% to 85% target utilisation adds ~10 pp to mean LTV but halves the liquidation buffer (from ~27 pp to ~15 pp). The safety multiplier, by contrast, shifts mean LTV by only ~1 pp across its range. Parameter selection is primarily a decision about target utilisation.

**2. Higher safety multipliers increase rebalancing.** This is counterintuitive. The mechanism: a higher multiplier makes `max_safe_ltv` more sensitive to vol changes (via the exponential), causing the target to shift more aggressively in response to vol fluctuations, which triggers more threshold crossings. There is a real cost to over-buffering beyond just foregone yield.

**3. The band floor is a high-impact, low-cost improvement.** A 5 pp minimum band half-width cuts rebalancing by ~60% with negligible impact on mean LTV or liquidation buffer. Without it, the vol-scaled bands contract excessively in calm markets, causing daily rebalances from normal price noise (~2%/day at 40 annualised vol) that serve no risk management purpose. The floor ensures rebalancing only triggers on meaningful LTV drift.

**4. The Student-t distribution is doing critical work.** With ν ≈ 3.08, the 99.9th percentile tail is far heavier than Gaussian. A Gaussian model would dramatically underestimate crash risk and produce dangerously thin buffers.

**5. Persistence ≈ 1.0 is a feature, not a bug.** For BTC, volatility shocks don't mean-revert quickly. The near-unit-root persistence means the model stays cautious for an extended period after a vol spike, which is exactly the right behaviour for liquidation avoidance.

**6. The 60% LTV target is achievable but comes with tradeoffs.** At 1.15× / 85% / 5pp floor, the strategy achieves ~59.5% mean LTV with ~15 pp buffer to liquidation and ~15 rebalances/month. This is the practical ceiling for Phase 1 — further capital efficiency gains require the regime-adaptive rolling GARCH in Phase 2. The open question is whether 15 pp of buffer is sufficient given production risks (oracle lag, execution delay) not captured in the backtest.

**7. GARCH's value increases with leverage.** At conservative LTV targets (~52%), a simple static approach provides adequate safety and GARCH adds marginal benefit at significant rebalancing cost. At 65% mean LTV, the static approach's worst-case buffer shrinks to 3.9–5.5 pp — thin enough that GARCH's predictive de-leveraging (8.4 pp buffer) becomes critical. The model's primary advantage is not average-case performance but **crash-time behaviour**: it detects elevated volatility and reduces exposure before the worst hour arrives.

**8. 65% mean LTV is the practical ceiling for Phase 1.** Reaching ~65% with GARCH requires a 1.00× safety multiplier (trusting the model exactly with zero additional margin) and 90% target utilisation. The resulting 8.4 pp buffer survived all historical stress events, but leaves little room for production risks not captured in the backtest. A static baseline at 65% is even more precarious at 3.9–5.5 pp buffer. Neither approach offers a comfortable margin at this leverage level.

**9. Intra-hour wicks are the binding constraint.** The baselines' worst moments are driven by large candle wicks (e.g., Dec 4, 2021: BTC closed $47.5K but wicked to $42K). A strategy that only checks close prices would appear much safer than reality. The conservative approach of checking hourly lows is essential for honest risk assessment.

---

## 9. Limitations and Open Questions

1. **Yield economics are assumed, not modelled.** The 3% net spread is a placeholder. Real-world borrow rates spike during the exact crisis moments when the model is most active, potentially compressing or inverting the spread.

2. **Oracle latency is not modelled.** The backtest uses CEX prices directly. On-chain oracle updates (e.g., Chainlink) lag CEX by minutes to hours, which could affect both liquidation timing and rebalance execution.

3. **Fixed GARCH parameters.** The model was fit once on 2017–2020 data and held static. If the BTC volatility regime changed structurally (e.g., post-ETF approval), the fixed parameters may not capture the shift. Phase 2 (rolling 60-day window) addresses this.

4. **Rebalance execution is assumed instantaneous.** The 24-hour reaction horizon is conservative, but the backtest assumes rebalancing executes at the close price of the trigger candle. In practice, slippage and gas priority during congestion could delay execution.

5. **No utilisation-dependent borrow rates.** During crashes, lending pool utilisation spikes and borrow rates can jump to punitive levels (above the kink in the interest rate curve). This is not modelled.

---

## 10. Phase 2 Roadmap

1. **Rolling GARCH** — 60-day sliding window to adapt parameters to changing market regimes
2. **Historical borrow/deploy rate integration** — replace the assumed net spread with actual protocol rate data
3. **Oracle latency modelling** — simulate the gap between CEX moves and on-chain price updates
4. **Utilisation-aware execution** — model borrow rate spikes and pool liquidity constraints
5. **Transaction cost optimisation** — tune band width to minimise total rebalancing cost for a given risk budget
