## Key Takeaways

* **Deep drawdowns shatter buy-and-hold retirements**: Starting January 3, 2000 with $1,000,000 in stocks and $40,000/year real spending, Buy & Hold sank to **$287,411** (-55.3% max drawdown) and ended at **$311,462**. [Multi-Moving Average (MMA)](/guides/defending-savings-against-severe-downturns/#2-how-ebenezer-moneys-three-trend-rules-work)—a trend-following rule that shifts into short-term Treasury bills during sustained downtrends—held a **$759,407** trough (-19.4%) and reached **$3,223,865**.
* **Withdrawals steepen break-even recovery math**: A -50% crash needs a +100.0% gain with 0% spending. Across a 3-year bear market at 4.0% withdrawals, -50% demands **+158.0%** and -55% demands **+192.3%**.
* **Trend rules cushioned Classic 60/40 across 2008 and 2022**: Starting October 9, 2007 in 60% S&P 500 ETF (`SPY`) / 40% U.S. Aggregate Bond ETF (`AGG`), MMA cut peak drawdown from **-34.7%** ($610,240 trough) to **-12.5%** ($857,110 trough)—a **63.9%** reduction.
* **Drawdown cuts held across seven multi-asset mixes**: Across seven reference ETF allocations over identical common windows, MMA cut peak drawdowns by **48.3% to 69.5%**. Both risk-adjusted return ratios (Sortino and Sharpe) improved in every case.

## Why Average Return Stops Driving Results Once Withdrawals Begin

During your working years, [Compound Annual Growth Rate (CAGR)](/guides/average-return-its-not-what-you-think/#portfolio-balances-multiply-geometrically) does most of the heavy lifting. Deep drops feel uncomfortable, yet a worker who stays employed and keeps contributing faces clean break-even math. A -50% drop needs a +100.0% gain to recover:

* `$1,000,000 × (1 - 0.50) = $500,000`
* `$500,000 × (1 + 1.00) = $1,000,000`

The day retirement withdrawals begin, that symmetry breaks. Start with $1,000,000, lose 50% in Year 1, and withdraw $40,000 for living expenses, leaving **$460,000** instead of $500,000. Getting back to $1,000,000 while also funding Year 2's $40,000 check requires a **+126.1%** rebound (`($1,040,000 - $460,000) ÷ $460,000`).

Every withdrawal during a crash liquidates extra shares at rock-bottom prices, and those sold shares can never recover. That asymmetry explains why William Bengen paired stocks with 50% intermediate U.S. Treasuries in 1994. Bonds capped early drawdowns enough to keep retirement checks alive.

## Empirical Stress Test 1: Retiring in January 2000 (100% S&P 500)

To test drawdown control against real history, I modeled retiring on **January 3, 2000** near the Dot-Com peak with $1,000,000 in S&P 500 stocks and $40,000/year initial spending. Annual withdrawals step up each January by U.S. Consumer Price Index (CPI-U) inflation. CPI-U rose from 168.80 in January 2000 to 337.51 in October 2026 (+99.9%), nearly doubling nominal spending to about $80,000/year.

Stepping up withdrawals once a year mirrors real household budgets and avoids drag from noisy monthly commodity swings. The chart tracks nominal value (vertical axis) from January 2000 through October 2026 (horizontal axis). It compares **S&P 500 Buy & Hold** against **S&P 500 with Multi-Moving Average (MMA)** beside the **$1,000,000 Initial Principal** line.

{{chart:sp500_dotcom_withdrawal_stress_test}}

Watch how quickly the two lines pull apart after the 2000–2002 Dot-Com decline (-50%) and the 2008 Global Financial Crisis (-55%):

* **S&P 500 Buy & Hold**: Selling depressed shares through 2000–2002 left too little principal intact when 2008 struck. The balance dropped to **$436,725** by mid-2013 and hit a **$287,411** trough (-55.3% underlying max drawdown). It finished October 2026 at **$311,462**, a steep loss in real purchasing power.
* **S&P 500 with Multi-Moving Average (MMA)**: Rotating into Treasury bills when excess-return trends turned negative funded bills from sheltered cash in 2000–2002 and 2008. The lowest balance held at **$759,407** in March 2003 (-19.4% max drawdown), and the account compounded to **$3,223,865** by October 2026—**+$2,912,403** ahead of Buy & Hold.

Keeping cash active during prolonged bear markets isn't wasted time. It preserves principal, earns short-term Treasury yield, and stops forced selling before a crash turns into permanent capital loss.

## Empirical Stress Test 2: Retiring in October 2007 (Classic 60/40)

Traditional 60% stock and 40% bond portfolios count on bonds to absorb stock crashes. What happens when a retiree faces a deep credit crisis in 2008 followed by an inflation shock in 2022 where stocks and bonds drop together?

The chart below tracks a $1,000,000 retiree starting on **October 9, 2007** with CPI-adjusted $40,000/year withdrawals across daily total-return data for `SPY` (60%) and `AGG` (40%) through October 30, 2026.

{{chart:classic_60_40_2007_stress_test}}

**Classic 60/40 Buy & Hold** fell to a **$610,240** trough in March 2009 (-34.7% max drawdown). It recovered during the 2010s, absorbed a joint stock-and-bond slump in 2022, and ended October 2026 at **$1,983,644**.

**Classic 60/40 with Multi-Moving Average (MMA)** exited stocks in 2008 and stepped away from falling bonds in 2022. Its lowest balance stayed at **$857,110** (-12.5% max drawdown, a **63.9%** cut), finishing at **$1,753,551**.

That second test shows the trade-off plainly. Buy & Hold finished $230,093 higher after the long post-2009 bull market, while Multi-Moving Average (MMA) cut both severe drawdowns by nearly two-thirds.

## The Withdrawal Break-Even Trap

Why does keeping peak losses inside -10% to -20% matter more than chasing an extra percentage point of bull-market return? Because required break-even gains curve sharply upward once living withdrawals stack onto a deep loss.

The chart below plots drawdown depth `D` from -5% to -58% (horizontal axis) against the percentage rebound required to restore principal (vertical axis) across three environments:

1. **Saving Phase (0% Annual Withdrawal)**: `R_save = D ÷ (1 - D)`.
2. **1-Year Crash (4.0% Annual Withdrawal)**: Year-1 balance drops to `B₁ = (1 - D) - 0.04 = 0.96 - D`. Restoring $1.00 plus Year 2's $0.04 check requires `R_1yr = (1.04 - B₁) ÷ B₁`.
3. **3-Year Bear Market (4.0% Annual Withdrawal)**: Spreading drawdown `D` across three consecutive down years (`r_ann = (1 - D)^(1/3) - 1`) while pulling $0.04 each year compounds share depletion rapidly.

{{chart:withdrawal_breakeven_trap}}

Trace the vertical separation across the three curves as losses deepen:

* At a **-20% drawdown** (`D = 0.20`), required rebounds stay manageable: **+25.0%** while saving, **+36.8%** after a 1-year crash, and **+51.1%** after a 3-year bear market.
* At a **-50% drawdown** (`D = 0.50`), required gains diverge sharply: **+100.0%** while saving, **+126.1%** after a 1-year crash, and **+158.0%** after a 3-year bear market.
* At a **-55% drawdown** (`D = 0.55`, matching 2000 and 2008 S&P 500 lows), the 1-year hurdle reaches **+153.7%** and the 3-year bear-market hurdle climbs to **+192.3%**.

For an equity portfolio earning 7% to 10% a year, recovering from a +35% to +50% deficit takes a few normal bull years. Recovering from a +158% to +192% deficit while still pulling 4% living expenses every year leaves very little margin for error.

## Drawdown Defense Across Seven Core ETF Allocations

To verify that downside protection holds across diverse allocations rather than just 100% U.S. stocks, I tested seven reference index-ETF mixes over each portfolio's exact post-warmup common trading window. Every test compares passive **Buy & Hold** against **Multi-Moving Average (MMA)** using Next-Day Open (`t + 1`) execution.

The bar chart below compares historical maximum drawdown percentage (vertical axis) across all seven allocations (horizontal axis).

{{chart:preset_drawdown_shield_comparison}}

Every single blue **Buy & Hold** bar shrinks by half to two-thirds under **Multi-Moving Average (MMA)**, pulling all seven mixes inside the **-7.02% to -19.18%** band:

| Allocation (Reference Index ETFs) | Common Window | Buy & Hold CAGR | Buy & Hold Max Drawdown | Buy & Hold Sortino | MMA CAGR | MMA Max Drawdown | MMA Sortino | Drawdown Cut |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| S&P 500 (100% `SPY`) | 2001–2026 (24.9y) | 9.62% | -55.19% | 0.69 | **9.77%** | **-19.18%** | **0.96** | +36.01% (65.2%) |
| Classic 60/40 (`SPY` / `AGG`) | 2005–2026 (21.2y) | 8.09% | -34.70% | 0.82 | 7.28% | **-12.53%** | **1.03** | +22.17% (63.9%) |
| Treasury 60/40 (`SPY` / `IEF` 7–10Y Treasury) | 2004–2026 (22.3y) | 8.31% | -31.39% | 0.90 | 7.59% | **-9.57%** | **1.14** | +21.82% (69.5%) |
| All-Weather (`SPY` / `TLT` 20+Y Treasury / `IEF` / `GLD` Gold / `DBC` Commodities) | 2008–2026 (18.7y) | 6.24% | -23.37% | 0.84 | 5.37% | **-8.63%** | **1.05** | +14.74% (63.1%) |
| Permanent Portfolio (`SPY` / `TLT` / `GLD` / `SHY` 1–3Y Treasury) | 2006–2026 (19.9y) | 6.89% | -18.55% | 1.01 | 5.50% | **-7.02%** | **1.09** | +11.53% (62.2%) |
| Golden Butterfly (`SPY` / `SLYV` Small-Cap Value / `TLT` / `SHY` / `GLD`) | 2006–2026 (19.9y) | 7.60% | -21.33% | 0.95 | 5.71% | **-7.27%** | **1.02** | +14.06% (65.9%) |
| Global 3-Fund (`VTI` Total U.S. / `VXUS` Int'l / `BND` Total Bond) | 2013–2026 (13.8y) | 8.28% | -22.48% | 0.90 | 7.18% | **-11.63%** | **1.01** | +10.85% (48.3%) |

Three practical findings emerge from that table:

1. **Universal peak-loss compression**: Peak drawdowns fell by **48.3% to 69.5%** across all seven portfolios, keeping every allocation below the steep break-even curve.
2. **Higher downside-adjusted efficiency**: While the **Sharpe ratio** penalizes both upside surges and downside drops equally, the **Sortino ratio** isolates *harmful downside volatility* alone. Higher Sortino scores in all seven rows—such as 0.69 to 0.96 on `SPY` and 0.90 to 1.14 on `SPY / IEF`—show cleaner return per unit of downside risk. Sharpe ratios also rose across every allocation.
3. **Explicit bull-market cost**: During long expansions with shallow pullbacks, briefly rotating to Treasury bills trimmed raw CAGR by roughly **0.7% to 1.9%** across the six diversified mixes. Retirement plans rarely fail because they earned 7.3% instead of 8.1%; they fail when ongoing living withdrawals collide with an unhedged -35% to -55% crash.
