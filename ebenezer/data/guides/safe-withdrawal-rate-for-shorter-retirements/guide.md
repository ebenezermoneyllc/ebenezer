## Key Takeaways

* **Shorter horizons unlock higher withdrawal rates**: Across overlapping 100% S&P 500 retirements starting each month since 1928, a 4.5% [Safe Withdrawal Rate (SWR)](/guides/understanding-safe-withdrawal-rate/#what-safe-withdrawal-rate-swr-means-in-practice) survived **99.8%** over 15 years (1,005 of 1,007 monthly start dates). Over 10 years, 7.0% survived **99.3%** (1,060 of 1,067) and 8.0% survived **96.2%** (1,026 of 1,067).
* **The horizon curve is steeply non-linear**: Cutting a horizon from 20 years to 10 lifts safe withdrawals from roughly 4.5% to 7.0%+. Extending from 20 to 30 years requires a much smaller step down to 4.0%.
* **Shorter bridges absorb stock swings better**: Over 10-to-15-year windows before Social Security or a pension starts, fewer years limit how deeply a slump can snowball into depletion.
* **Match portfolio risk to your income target**: All-stock bridges survived 99.3% of 10-year cohorts at 7.0% SWR. Comparing equities against a Treasury or [Treasury Inflation-Protected Securities (TIPS)](/guides/how-tips-ladders-change-safe-withdrawal-math/#5-how-tips-work-how-buyers-capture-market-yields) ladder shows how much crash risk you can remove.

## Why Not Every Retirement Needs a 30-Year Horizon

Standard retirement rules default to a 30-year horizon, sized for retiring around age 65 and funding spending past age 95. According to Social Security Administration actuarial tables, roughly 1 in 7 65-year-olds (14%) live past 95, so 30 years is a sensible default for full-retirement lifespans.

Many real household budgets, however, rely on shorter spending windows:

* **Social Security or pension bridges (10–15 years)**: Retiring at 55 to 60 and drawing heavier portfolio checks until age-70 Social Security or a pension covers core bills.
* **Later workforce exits (15–20 years)**: Stepping back from work at age 70 to 75 with fewer remaining years to fund.
* **Health-adjusted horizons**: Planning around known longevity constraints where near-term spending power carries higher priority than 30-year capital preservation.

## The Non-Linear Horizon × SWR Survival Matrix

How fast does safe spending expand as the horizon shrinks from 30 years down to 10? The heatmap runs 1,000 Monte Carlo paths per cell on a Mixed 60/40 mix (5.3% real return, 9.3% volatility). Starting withdrawal rates (4.0% to 8.0%) sit on the horizontal axis, and durations (10 to 30 years) sit on the vertical axis.

{{chart:duration_vs_swr_survival_heatmap}}

Read down the **6.0% SWR** column to see the non-linear drop-off. Survival holds at **100.0%** over 10 years and **98.8%** over 15 years, then drops to **90.9%** at 20 years, **80.0%** at 25 years, and **64.6%** at 30 years. Across the top **10 Yrs** row, survival stays at **100.0%** through 7.0% SWR and **99.6%** at 8.0% SWR—versus just **21.4%** at 30 years.

Cutting a plan from 30 years to 20 years raises safe spending modestly. Cutting from 20 years down to 10 years opens several full percentage points of extra cash flow.

## Parametric Return vs. Volatility Maps Across Short Spans

Next, I tested the 2D return-versus-volatility grid across shorter spans. Annual real return (1.0% to 9.0%) sits on the horizontal axis, and annual volatility `σ` (1.0% to 20.0%) sits on the vertical axis. Each map overlays historical 5-Year Treasuries (1.6%, 4.7% `σ`), Mixed 60/40 (5.3%, 9.3% `σ`), and S&P 500 (7.5%, 14.7% `σ`).

### 4.5% SWR Over a 15-Year Horizon

First, the map below tests a 4.5% initial withdrawal rate ($45,000/year real per $1,000,000) across a 15-year bridge.

{{chart:heatmap_45pct_15yr}}

Almost the entire map turns green (95%+ survival). A 3.0% real return at 14.0% volatility survives **97.4%** of the time, while 5.0% return at 15.0% volatility hits **98.8%** and 7.5% reaches **100.0%**. All three historical asset markers sit cleanly inside the safe zone.

Over 15 years, a 4.5% withdrawal rate absorbs substantial market volatility with very little depletion risk.

### 4.5% SWR Over a 25-Year Horizon

Stretch that exact same 4.5% withdrawal rate out to 25 years, and sequence risk returns along the upper-left side of the grid.

{{chart:heatmap_45pct_25yr}}

Compare the same coordinates against the 15-year map: at 5.0% real return and 15.0% volatility, survival drops from **98.8%** down to **84.2%**. At 3.0% real return and 14.0% volatility, survival falls from **97.4%** to **70.4%**. Holding 95% survival with stock-like volatility (σ ≥ 14%) now requires 7.0% to 7.5% real returns (7.5% at 14.0% σ lands at **96.6%**).

Those extra 10 years give early bear markets much more time to compound into late-retirement shortfalls.

### 7.0% SWR Over a 10-Year Bridge

Because 4.5% proved nearly bulletproof over 15 years, I pushed spending up to **7.0% SWR** ($70,000/year real per $1,000,000) across a 10-year bridge horizon in the map below.

{{chart:heatmap_70pct_10yr}}

The green 95%+ survival zone still dominates the center and right half of the chart. At 5.0% real return and 9.0% volatility (near Mixed 60/40), survival reaches **100.0%**. At 7.5% real return and 15.0% volatility (near S&P 500), survival sits at **99.2%**, and even 3.0% real return with 15.0% volatility clears the bar at **95.6%**.

For a dedicated 10-year bridge until Social Security or a pension begins, a portfolio can support roughly 7.0% real annual spending across typical diversified allocations.

## Historical 100% S&P 500 Backtests (1928–2026 Data)

Parametric grids assume smooth annual draws, so I next stress-tested actual U.S. market crashes from `1928-01` through `2026-10`. To test the harsh end of volatility, every historical run below uses an unbuffered **100% S&P 500 stock portfolio (0% bonds)** with annual Consumer Price Index (CPI) spending step-ups.

The bar chart below compares historical survival rates (vertical axis) across five horizon-and-SWR pairings (horizontal axis).

{{chart:hist_short_horizon_survival_bars}}

All four 10-to-20-year pairings cleared 96% historical survival even with zero bond cushioning, while stretching 4.5% SWR out to 25 years dropped survival to **92.4%**:

| Horizon & Initial SWR (100% S&P 500) | Completed Monthly Cohorts | Survival Rate | Failing Start Months | Median Ending Real Balance |
| :--- | :---: | :---: | :---: | :---: |
| **10 Years @ 7.0% SWR** | 1,067 (`1928-01` to `2016-11`) | 99.3% | 7 (`1929–1930`) | $1,069,451 |
| **10 Years @ 8.0% SWR** | 1,067 (`1928-01` to `2016-11`) | 96.2% | 41 (`1928–30`, `1937`, `1968`, `1972–73`, `2000`) | $921,671 |
| **15 Years @ 4.5% SWR** | 1,007 (`1928-01` to `2011-11`) | 99.8% | 2 (`1929-09`, `1929-10`) | $1,502,076 |
| **20 Years @ 4.5% SWR** | 947 (`1928-01` to `2006-11`) | 98.5% | 14 (`1929–1930`, `1968-12`) | $1,849,205 |
| **25 Years @ 4.5% SWR** | 887 (`1928-01` to `2001-11`) | 92.4% | 67 | $2,685,534 |

Duration—not asset mix alone—governs how much equity volatility a withdrawal schedule can absorb.

### 20-Year Horizon at 4.5% SWR (947 Monthly Cohorts)

The logarithmic cone below plots all **947 completed 20-year monthly cohorts** on 100% S&P 500 at 4.5% SWR. It highlights both typical percentile bands and the **Sep 1929 Market Peak** and **Dec 1968 Inflation Peak** failing paths.

{{chart:hist_20yr_45pct_wealth_cone}}

Out of 947 cohorts, **933 survived** (**98.5% survival**) with a Year-20 **Median Balance** of **$1,849,205** (75th **$3,694,958**; 90th **$5,627,961**; 10th **$238,145**). Only **14 monthly cohorts** depleted: 10 months in `1929` (`1929-02`–`1929-11`), 3 months in `1930` (`1930-04`–`1930-06`), and `1968-12`.

**Sep 1929 Market Peak** plunges to **$150,913** by Year 10 and depletes at **Year 14**. **Dec 1968 Inflation Peak** sinks to **$291,746** at Year 10 and hits $0 at **Year 20**. **Zero January 1st starting cohorts failed** because early-year gains cushioned those tops, proving why monthly sampling catches mid-year peaks.

### 10-Year Bridge Stress Test at 8.0% SWR (1,067 Monthly Cohorts)

At 7.0% SWR, 99.3% of 10-year cohorts survived (only 7 failures in 1929–1930), so I pushed spending to **8.0% SWR** ($80,000/year real per $1,000,000) to locate the breaking point. The logarithmic cone plots all **1,067 completed 10-year cohorts** alongside **Sep 1929 Crash Peak**, **Jan 1973 Stagflation Bear**, and **Aug 2000 Dot-Com Peak**.

{{chart:hist_10yr_80pct_wealth_cone}}

Even at 8.0% real spending on 100% stocks, **1,026 of 1,067 cohorts survived** (**96.2% survival**). Year-10 balances reached **$921,671** at the median (75th **$1,466,896**; 90th **$2,044,568**; 10th **$95,230**).

All **41 failing cohorts** began right before multi-year crashes. **Sep 1929** dropped to **$68,695** by Year 5 and depleted at **Year 6**. **Jan 1973** (**$305,407** at Year 5) and **Aug 2000** (**$388,250** at Year 5) both ran dry at **Year 10**.

Sequence risk remains front-loaded even inside a 10-year window: surviving the first 5 years without a major crash leaves nearly all portfolios intact through Year 10.

## Structuring a Short-Horizon or Bridge Model

* **Model exact cash-flow step-downs in Projections**: Enter Social Security claiming ages and pension start dates in **Settings** instead of applying one flat SWR for life. **Projections** then models heavier early bridge draws followed by lower portfolio withdrawals once benefits start.
* **Take only the risk your bridge requires**: Just because 100% stocks historically survived 99.3% of 10-year bridges at 7.0% SWR does not mean a bridge needs 100% equity risk. Comparing an equity bridge against a short-term Treasury or TIPS ladder shows how much 1929 or 2000 crash exposure you can remove while still funding the exact same spending target.
