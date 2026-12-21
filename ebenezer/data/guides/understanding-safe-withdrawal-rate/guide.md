## Key Takeaways

* **Safe Withdrawal Rate (SWR) turns savings into real income**: Pick your Year-1 withdrawal percentage and adjust that dollar check for inflation each year. At 4.0% SWR, $1,000,000 funds $40,000/year in constant purchasing power.
* **Volatility pulls SWR below average stock returns**: S&P 500 stocks averaged 7.5% real returns (1953–2026), yet 14.7% volatility (`σ`) caused 23 depletions in 500 runs (95.4% survival) at 4.0% SWR.
* **Lower volatility beats chasing raw returns**: A 60/40 stock-and-Treasury mix (5.3% real return, 9.3% `σ`) cut depletions to 17 in 500 runs (96.6% survival). Its median Year-30 real balance reached $1,794,932.

## What Safe Withdrawal Rate (SWR) Means in Practice

When I model retirement readiness, everything comes back to one question: how much can you spend each year without running out of money? A **Safe Withdrawal Rate (SWR)** answers that question by setting your Year-1 withdrawal as a percentage of starting savings. Every year after, you adjust that dollar amount for inflation so your lifestyle keeps the same purchasing power across 30 years or more.

Financial planner William Bengen popularized the 4.0% benchmark in 1994. He tested a 50% S&P 500 and 50% Intermediate U.S. Treasury portfolio across rolling 30-year periods from 1926 through 1992 and found zero failures at 4.0%. On a $1,000,000 portfolio, 4.0% pays $40,000 in Year 1, then steps up with consumer prices each year after.

Bengen later showed that adding smaller-company stocks could lift that historical floor toward 4.5%. Even so, 4.0% remains the standard baseline for testing whether a retirement nest egg can support a household budget.

## Why Sustainable SWR Sits Below S&P 500 Average Returns

People often ask why safe spending sits near 4.0% to 4.5% when U.S. stocks have averaged roughly 7.5% above inflation since 1953. That gap looks puzzling if you assume markets grow in a straight line.

Suppose a portfolio earned a guaranteed 7.5% real return every year with zero volatility (`σ = 0%`). Standard annuity math (`w = r ÷ [1 - (1 + r)⁻³⁰]`, where `r` is real return and `w` is withdrawal rate) supports an **8.47%** withdrawal rate. That pays **$84,671/year** per $1,000,000 for 30 straight years before hitting $0.

Real markets never move in a straight line, and those swings cut safe spending in two ways:

1. **Compound volatility drag**: Large drops take bigger gains to recover, pulling compound growth (`g`) below arithmetic return (`μ`). The drag equals roughly half the variance (`g ≈ μ - σ² / 2`, where `σ` is volatility).
2. **Forced selling during downturns**: Taking living expenses out during an early bear market locks in losses, leaving fewer shares invested when prices rebound.

## Real vs. Nominal Returns and Return Volatility (σ)

Every dollar figure and return percentage in this guide is stated in **real (inflation-adjusted)** terms. Nominal return is the raw percentage printed on an account statement before inflation. Real return strips out inflation (`(1 + Nominal Return) ÷ (1 + Inflation) - 1`) so $40,000 in Year 25 buys the same basket of groceries as $40,000 today.

Annual volatility (`σ`, or standard deviation) measures how widely yearly real returns scatter around their average. Under a bell-curve distribution, roughly 68.2% of years fall within ±1σ of the mean, 95.4% fall within ±2σ, and 99.7% fall within ±3σ. Higher volatility widens the swings and raises the odds of a painful early crash.

## 30-Year SWR Survival Maps: 4.0% vs. 6.0% Withdrawals

To map how return and volatility jointly govern survival, I built a 2D Monte Carlo grid covering 1.0% to 9.0% annual real return and 1.0% to 20.0% annual volatility (`σ`). At every coordinate on the grid, I ran 500 independent 30-year retirement paths taking fixed inflation-adjusted withdrawals. A run counts as surviving if the ending balance stays above $0 at Year 30.

### 4.0% SWR Survival Envelope

The heatmap below tests a 4.0% initial withdrawal rate ($40,000/year real spending per $1,000,000). Annual real return sits on the horizontal axis, annual volatility (`σ`) rises along the vertical axis, and cell colors show the percentage of 500 runs that survived all 30 years.

{{chart:swr_4pct_heatmap}}

Green cells mark combinations clearing 95% survival, while amber and red cells show rising depletion risk. Look vertically along the 5.0% real return column: at 9.0% volatility, survival sits at **97.2%**. Raise volatility to 15.0% at that exact same 5.0% return, and survival drops to **86.6%**; at 20.0% volatility, it falls to **79.2%**.

Crossing into the green zone requires pairing solid real growth with contained volatility. A 5.0% real return works at 4.0% SWR if volatility stays in the single digits. High-volatility portfolios need 7.5%+ real returns just to hold that same 95% survival line.

### 6.0% SWR Survival Envelope

What happens if a retiree stretches starting spending from 4.0% to 6.0% ($60,000/year per $1,000,000)? The next heatmap runs the exact same 500-path grid at that higher spending rate.

{{chart:swr_6pct_heatmap}}

The safe green territory shrinks to a sliver in the bottom-right corner. At 5.0% real return and 9.0% volatility, 30-year survival plunges from **97.2%** down to **64.4%**. At stock-like parameters of 7.5% real return and 15.0% volatility, survival drops from **96.8%** to **78.0%**—meaning more than 1 in 5 simulated retirements run dry.

Even pushing real returns to 9.0% with 15.0% volatility only reaches **89.6%** survival. Holding 95%+ survival at 6.0% SWR requires 7.5% to 8.0%+ real returns paired with 8.0% to 9.0% volatility. Traditional buy-and-hold markets rarely offer both at once.

## Mapping Real Asset Classes Onto the 4.0% SWR Grid

Abstract grids become practical once you place real market history on top of them. The chart below overlays five post-1953 (1953–2026) U.S. asset allocations onto the 4.0% SWR survival map. Historical real return sits on the horizontal axis, and annual volatility sits on the vertical axis.

{{chart:swr_4pct_asset_benchmarks}}

All three standalone bond sleeves cluster in the lower-left amber and orange zones because their low real returns struggle to keep pace with a 4.0% inflation-adjusted draw. Only the two equity-bearing allocations—**Mixed 60/40** and **100% S&P 500**—reach the green 95%+ survival band.

| Asset Allocation (1953–2026 Real Series) | Annual Real Return | Annual Volatility (σ) | 30-Year Role at 4.0% SWR |
| :--- | :---: | :---: | :--- |
| **5-Year U.S. Treasuries** | 1.6% | 4.7% | Low volatility, but real yield falls far short of 4.0% spending |
| **High-Quality Corporate Bonds (Moody's AAA 20Y)** | 2.4% | 7.6% | Modest stability, still well below a 4.0% real draw |
| **Investment-Grade Corporate Bonds (Moody's BAA 20Y)** | 3.4% | 7.1% | Credit spread helps, yet survival remains tight over 30 years |
| **Mixed Portfolio (60% S&P 500 / 40% 5-Yr Treasuries)** | 5.3% | 9.3% | Balanced real growth with dampened drawdown swings |
| **S&P 500 (100% Equities)** | 7.5% | 14.7% | Highest median ending wealth, wider downside spread |

Pure bond portfolios protect you from steep crashes, yet low real yields let inflation and withdrawals slowly drain principal. Equities supply the real growth needed to outrun 4.0% spending, while bond diversification pulls volatility down into safer territory.

## 30-Year Projection Cones: Mixed 60/40 vs. 100% Stocks

To see how those two green-zone coordinates behave in real dollars, I simulated 500 30-year retirement paths starting with $1,000,000 and withdrawing $40,000/year in real terms. Both charts below use a logarithmic vertical axis so doubling and halving steps carry equal visual height from Year 0 to Year 30.

### Mixed 60/40 Portfolio at 4.0% SWR

First, this projection cone models the Mixed 60/40 allocation (5.3% real return, 9.3% volatility). The dark center line tracks the 50th-percentile median balance, shaded bands mark the 25th–75th and 10th–90th percentile ranges, a dashed amber line tracks the 5th-percentile stress path, and red lines trace individual depleted runs.

{{chart:mixed_6040_wealth_cone}}

Out of 500 simulated retirements, **483 survived** and **17 depleted**, producing a **96.6% survival rate**. The median balance grows steadily to **$1,794,932** in real Year-30 dollars, with the 90th percentile reaching **$4,749,252** and the 10th percentile still holding **$335,343**. Even the 5th-percentile stress path finishes Year 30 at **$129,571**.

Dampening volatility to 9.3% keeps the cone tight. Most households maintain or grow their purchasing power while sharply trimming the odds of an early depletion spiral.

### 100% S&P 500 Stock Portfolio at 4.0% SWR

Next, this cone runs the identical $1,000,000 starting balance and $40,000/year real withdrawal through a 100% S&P 500 portfolio (7.5% real return, 14.7% volatility).

{{chart:stock_100_wealth_cone}}

The upside ceiling climbs sharply: the median Year-30 balance jumps to **$4,194,478**, and the 90th percentile reaches **$15,493,515**. Depletions also climb from 17 to **23 out of 500 runs** (**95.4% survival**). The 5th-percentile stress path sinks to **$61,813**—less than half the 60/40 portfolio's floor.

Even with a 2.2 percentage-point real return advantage (7.5% vs. 5.3%), the all-stock portfolio suffered **35% more depletion runs** (23 vs. 17). Once withdrawals begin, cutting volatility protects your floor more reliably than stretching for higher average returns.

## Model Limits and Testing Your Own Schedule

Parametric Monte Carlo models draw annual returns from smooth bell-shaped distributions. Real markets experience fat-tailed crashes, multi-year slumps, and sticky inflation stretches. Comparing Monte Carlo cones alongside rolling historical cohorts gives a clearer read on downside risk.

* **Explore volatility controls**: Pairing stocks with intermediate Treasuries, [Treasury Inflation-Protected Securities (TIPS)](/guides/how-tips-ladders-change-safe-withdrawal-math/#5-how-tips-work-how-buyers-capture-market-yields), or mechanical trend rules ([Single Moving Average (SMA)](/guides/defending-savings-against-severe-downturns/#2-how-ebenezer-moneys-three-trend-rules-work) or [Multi-Moving Average (MMA)](/guides/defending-savings-against-severe-downturns/#2-how-ebenezer-moneys-three-trend-rules-work), which rotate into short-term Treasury bills during sustained downtrends) narrows early-retirement dispersion without abandoning growth.
* **Test your exact household cash flows**: On the **Projections** tab, model your real balances, Social Security ages, healthcare bills, and spending guardrails on a logarithmic balance projection.
