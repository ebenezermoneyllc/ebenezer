## Key Takeaways

* **Stocks averaged +5.30%/yr over 5-Year Treasuries**: Across 1,187 monthly observations (`1927-12` to `2026-10`), the 10-year median [Compound Annual Growth Rate (CAGR)](/guides/average-return-its-not-what-you-think/#portfolio-balances-multiply-geometrically) spread (`Stock CAGR - Bond CAGR`) anchors at +5.30%/yr over 5-Year Treasuries. That spread widens to +7.41%/yr over 3-Month T-Bills and narrows to +2.23%/yr over Moody's BAA investment-grade corporate bonds.
* **Ten-year horizons cut spread noise by 92.1%**: Over 3-month windows, the annualized stock-minus-bond spread swings wildly (73.69% standard deviation, 62.8% stock win rate). At 10 years, standard deviation falls to 5.83% and stocks win 83.6% of windows.
* **Risk-adjusted returns sit near 50/50 parity**: Stocks beat 5-Year Treasuries in 83.6% of 10-year return windows, yet win just 53.6% on Sortino (+0.12) and 54.6% on Sharpe (+0.10). Over decades, higher equity returns roughly match their extra volatility.
* **Deep multi-year equity lags tend to rebound**: After bottom-quintile 3-year lags (`Q1`, median -8.29%/yr spread), stocks beat 5-Year Treasuries by +9.13%/yr over the next 3 years (75.8% win rate). Meanwhile, 20-Year Treasuries trailed stocks in 59.7% of 10-year Sharpe windows.

## How I Measured Stock-vs.-Bond Mean Reversion

Comparing price-only stock charts against bond yields distorts market history because dividends and interest coupons drive most long-term compounding. To measure true investor returns, I built a 100% reinvested total-return dataset spanning 1,187 completed monthly observations from December 1927 through October 2026.

Equities use S&P 500 price history paired with Robert Shiller's dividend yields. Fixed-income benchmarks use rolling constant-maturity total returns for 3-Month T-Bills, 5-Year Treasuries, 20-Year Treasuries, Moody's AAA (top-tier) corporate bonds, and Moody's BAA (lower investment-grade) corporate bonds.

I measured six lookback horizons `L` (`3M`, `6M`, `1Y`, `3Y`, `5Y`, and `10Y`). For each window, I computed the annualized return spread (`Offset = Stock CAGR - Bond CAGR`) and geometric ratio (`Ratio = (1 + Stock CAGR) ÷ (1 + Bond CAGR)`).

## Historical Timeline: Oscillations Around +5.30%/yr

The chart below tracks trailing annualized stock-minus-bond return spreads (vertical axis, % CAGR) from December 1930 through October 2026 (horizontal axis). It plots 3-year, 5-year, and 10-year spreads against 5-Year Treasuries, the 5-year spread against 20-Year Treasuries, and a flat dashed line marking the +5.30%/yr 10-year median equilibrium.

{{chart:trailing_return_spread_timeline}}

The teal **10Y Spread vs. 5Y Treasuries** curve oscillates steadily around **+5.30%/yr** across nearly a century of booms, wars, and recessions. Shorter 3-year and 5-year lines swing sharply negative during deflationary crashes (`1929–1932`, `2008`) and stagflation (`1973–1974`), dipping as low as -44.78%/yr on a 3-year basis.

Those shorter spreads also surge past +20%/yr during late-1990s tech rallies and the `2022–2024` bond selloff. Heavy 20-Year Treasury losses pushed the **5Y Spread vs. 20Y Treasuries** well above the 5-Year curve.

| Fixed-Income Benchmark | 3-Month | 6-Month | 1-Year | 3-Year | 5-Year | 10-Year Median Spread | 10-Year Ratio |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Cash (3-Month T-Bills)** | +11.32% | +10.04% | +9.32% | +8.25% | +8.05% | **+7.41%** | 1.071 |
| **5-Year Intermediate Treasuries** | +11.51% | +9.70% | +8.22% | +7.10% | +6.59% | **+5.30%** | 1.049 |
| **20-Year Long Treasuries** | +10.20% | +8.52% | +7.51% | +6.41% | +6.52% | **+4.96%** | 1.047 |
| **Moody's AAA Corporate Bonds** | +8.74% | +7.79% | +7.13% | +5.55% | +5.59% | **+4.15%** | 1.039 |
| **Moody's BAA Corporate Bonds** | +7.42% | +5.88% | +5.48% | +4.14% | +4.46% | **+2.23%** | 1.020 |

Higher bond yields shrink the long-term equity gap steadily. Moving from 3-Month T-Bills (+7.41%/yr) to 5-Year Treasuries (+5.30%/yr) and down to Moody's BAA Corporates (+2.23%/yr) closes over two-thirds of the 10-year return difference through coupon carry. As the previous guide showed, however, corporate credit also adds equity-correlated drawdown risk during recessions.

## Horizon Dispersion Collapse & Rising Win Rates

Short-term stock-vs.-bond returns reflect market mood far more than earnings or bond coupons. The chart below plots six rolling horizons (`3M` to `10Y`, horizontal axis) against two vertical axes. Bars show annualized standard deviation of the `S&P 500 - 5Y Treasury` spread (left axis), while the line tracks the equity win rate (right axis).

{{chart:horizon_dispersion_and_win_rate}}

The bars step downward sharply from left to right. Spread standard deviation drops from **73.69%** at `3M` to **29.75%** (`6M`), **21.09%** (`1Y`), **11.59%** (`3Y`), **8.57%** (`5Y`), and **5.83%** (`10Y`)—a **92.1%** collapse in spread noise.

As noise fades, the stock win-rate line climbs across every step: **62.8%** over `3M`, **66.2%** over `6M`, **67.9%** over `1Y`, **73.8%** over `3Y`, **77.4%** over `5Y`, and **83.6%** over `10Y`.

Time horizon decides whether stocks look like a coin flip or an edge. Judging an equity allocation on a single quarter or year invites reacting to noise that largely washes out over a decade.

## Forward 3-Year Reversals After Trailing Extremes

When stocks trail bonds badly for several years, many investors feel tempted to abandon equities for safety. To test whether deep lags usually persist or snap back, I sorted every rolling 3-year trailing spread (`S&P 500 - 5Y Treasuries`) into five equal quintiles (`Q1` through `Q5`).

The chart below places those five trailing quintiles on the horizontal axis. Bars show the subsequent non-overlapping forward 3-year median excess return (left axis, %/yr), and the line shows the forward 3-year stock win rate (right axis, %).

{{chart:forward_mean_reversion_quintiles}}

The tallest rebound sits right on the far left (`Q1: Deep Equity Lag`) alongside strong momentum in `Q4`. After trailing 5-Year Treasuries by a median **-8.29%/yr** over three years (`Q1`), stocks snapped back by a median **+9.13%/yr** over the next three years, beating Treasuries **75.8%** of the time. Meanwhile, extreme 3-year equity leads (`Q5`, +20.04%/yr trailing median) cooled to +7.40%/yr forward with the lowest win rate across all five buckets (**71.3%**).

| Trailing 3-Year Quintile | Trailing Spread Range | Trailing Median | Forward 3Y Median Spread | Forward 3Y Mean Spread | Forward 3Y Stock Win Rate |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Q1: Deep Equity Lag** | -44.8% to -2.3% | -8.29%/yr | **+9.13%/yr** | +9.01%/yr | **75.8%** |
| **Q2: Mild Lag** | -2.3% to +4.2% | +1.03%/yr | +5.74%/yr | +6.03%/yr | 73.5% |
| **Q3: Near Equilibrium** | +4.3% to +9.0% | +6.70%/yr | +5.54%/yr | +6.39%/yr | 80.7% |
| **Q4: Strong Equity Lead** | +9.0% to +14.8% | +11.61%/yr | +9.62%/yr | +7.63%/yr | 78.9% |
| **Q5: Extreme Lead** | +14.8% to +40.0% | +20.04%/yr | +7.40%/yr | +5.68%/yr | 71.3% |

Selling equities after a painful three-year stretch (`Q1`) historically meant giving up a +9.13%/yr forward rebound—nearly 3.8 percentage points per year above the +5.30%/yr long-term equilibrium.

## Risk-Adjusted Parity: Rolling Sharpe & Sortino Spreads

Raw return comparisons ignore how bumpy the ride was. Dividing two Sharpe ratios (`Stock Sharpe ÷ Bond Sharpe`) breaks down whenever bond excess return nears zero. I subtracted them directly (`Stock Sharpe - Bond Sharpe` and `Stock Sortino - Bond Sortino`, over 3-Month T-Bills).

The chart below plots four evaluation windows (`1Y`, `3Y`, `5Y`, `10Y`, horizontal axis). The vertical axis shows the share of periods where S&P 500 equities beat bonds on Sharpe or Sortino ratio, with a dashed line at 50/50 parity.

{{chart:risk_adjusted_sharpe_sortino_parity}}

Against **5-Year Treasuries**, both curves converge near 50% at the 10-year mark. Stocks win **54.6%** of 10-year Sharpe windows (+0.10 spread) and **53.6%** of Sortino windows (+0.12 spread).

Against **20-Year Treasuries**, stocks pull away to **59.7%** on Sharpe (+0.23) and **58.6%** on Sortino (+0.27) because long duration adds volatility without matching yield. **Moody's BAA Corporates** sit below 50% across every horizon (stocks win 43.5% of 10-year Sharpe windows, -0.17 spread) thanks to steady corporate coupon carry.

| Bond Comparison | 1Y Median Spread (Win %) | 3Y Median Spread (Win %) | 5Y Median Spread (Win %) | 10Y Median Spread (Win %) |
| :--- | :---: | :---: | :---: | :---: |
| **Sharpe vs. 5Y Treasuries** | +0.08 (51.1%) | +0.03 (51.1%) | +0.04 (51.8%) | **+0.10 (54.6%)** |
| **Sortino vs. 5Y Treasuries** | +0.92 (61.3%) | +0.42 (59.6%) | +0.21 (55.5%) | **+0.12 (53.6%)** |
| **Sharpe vs. 20Y Treasuries** | +0.20 (53.3%) | +0.26 (57.4%) | +0.26 (59.6%) | **+0.23 (59.7%)** |
| **Sortino vs. 20Y Treasuries** | +1.09 (64.3%) | +0.55 (63.6%) | +0.47 (62.8%) | **+0.27 (58.6%)** |
| **Sharpe vs. BAA Corporates** | -0.18 (46.6%) | -0.16 (44.5%) | -0.22 (42.1%) | **-0.17 (43.5%)** |
| **Sortino vs. BAA Corporates** | -0.14 (48.7%) | -0.26 (44.6%) | -0.37 (42.6%) | **-0.32 (42.6%)** |

Over full decades, equities did not earn a "free" extra +5.30%/yr over 5-Year Treasuries—they earned it almost unit-for-unit as compensation for larger volatility and deeper drawdowns. Long 20-Year Treasuries delivered the weaker side of that trade-off.

## Putting Mean Reversion to Work on the Portfolios Tab

Across nearly a century of U.S. data, periodic rebalancing between equities and intermediate bonds directly captures `Q1` mean-reversion rebounds after painful equity lags. At the same time, long-duration bonds suffer sharp multi-year losses whenever rates climb.

On Ebenezer Money's **Portfolios** tab, testing **[Single Moving Average (SMA)](/guides/defending-savings-against-severe-downturns/#2-how-ebenezer-moneys-three-trend-rules-work)** and **[Multi-Moving Average (MMA)](/guides/defending-savings-against-severe-downturns/#2-how-ebenezer-moneys-three-trend-rules-work)** trend rules—which rotate into short-term Treasury bills during sustained downtrends—alongside static rebalancing shows how trend exits compare during rising-rate bond selloffs. This guide illustrates historical data and is not financial advice.
