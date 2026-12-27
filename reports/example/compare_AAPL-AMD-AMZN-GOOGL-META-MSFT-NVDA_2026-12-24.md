# Risk comparison, 2026-12-24

7 stocks against the benchmark QQQ, riskiest first by: 99% Expected Shortfall.
Every number is computed by code from daily prices.

| measure | AMD | NVDA | GOOGL | META | MSFT | AAPL | AMZN | riskiest |
|---|---|---|---|---|---|---|---|---|
| 99% Expected Shortfall | 15.94% | 10.36% | 8.25% | 8.15% | 6.37% | 6.16% | 4.96% | AMD |
| 99% VaR, historical | 12.09% | 7.02% | 4.72% | 7.48% | 4.08% | 4.33% | 4.57% | AMD |
| 99% VaR, EWMA | 14.20% | 14.25% | 6.00% | 6.35% | 5.23% | 3.23% | 4.83% | tie: AMD, NVDA |
| Volatility, annualised | 96.88% | 97.23% | 40.96% | 43.32% | 35.66% | 22.01% | 32.98% | tie: AMD, NVDA |
| Beta to benchmark | 2.48 | 2.13 | 0.78 | 0.77 | 0.52 | 0.25 | 0.70 | AMD |
| Drawdown from 1y high | -25.92% | -40.62% | -27.10% | -5.16% | -15.88% | -3.59% | -3.45% | NVDA |
| VaR breaches / expected | 14 / 9.99 | 18 / 9.99 | 14 / 9.99 | 11 / 9.99 | 13 / 9.99 | 13 / 9.99 | 13 / 9.99 | - |
| Basel zone, last 250 days | yellow | yellow | yellow | green | yellow | green | green | - |

![VaR and Expected Shortfall per stock](compare_AAPL-AMD-AMZN-GOOGL-META-MSFT-NVDA_2026-12-24.png)

## How to read it

- **VaR**: a loss this size or worse is expected on about 1 trading day in 100.
- **Expected Shortfall**: the average loss on the days worse than the VaR.
- **Volatility**: how much the price swings, scaled to a year.
- **Beta**: how much the stock tends to move when the benchmark moves 1%.
- **Drawdown**: how far the price is below its highest close of the past year.
- **VaR breaches and Basel zone** judge the historical VaR model, not the stock.
- **riskiest** says "tie" when values are within 5% of the highest.

This describes past risk. It is not a forecast or investment advice.
