## Key Takeaways

* **Worst-case sizing builds surplus wealth**: A 4.0% [Safe Withdrawal Rate (SWR)](/guides/understanding-safe-withdrawal-rate/#what-safe-withdrawal-rate-swr-means-in-practice) is sized for rare 1929 and 1965 shocks. Typical markets grow faster than $40,000/year real withdrawals drain the account.
* **73.8% of simulated 60/40 retirees finish above principal**: Across 500 Monte Carlo runs (5.3% real return, 9.3% `σ`), 4.0% SWR hit **96.6% survival** (483 of 500). Median Year-30 wealth reached **$1,794,932**, with **44.8%** finishing at $2,000,000+.
* **Historical start dates confirm large ending balances**: Across 827 overlapping 30-year retirements starting each month (1928-01 to 1996-11) on a 50/50 portfolio, 4.0% SWR survived **99.8%** (825 of 827). Median ending wealth was **$1,207,461**, with **57.8%** ending at $1,000,000+.
* **Rigid safety margins create an underspending trade-off**: Checking your effective withdrawal rate every 5 to 10 years—or testing flexible guardrails—turns surplus gains into living income safely.

## Why "Safe" Does Not Mean Spending Down to $0

Many households picture a 4.0% withdrawal rate like a 30-year mortgage running in reverse, smoothly draining $1,000,000 down to $0 on the final day. Both Monte Carlo simulations and nearly a century of U.S. market history show the exact opposite outcome.

The word "safe" in Safe Withdrawal Rate explains the whole paradox. A 4.0% rate is set low enough to survive the worst multi-decade inflation or bear-market sequence on record. When retirement starts in an average or strong 30-year cycle instead, portfolio growth easily outpaces fixed inflation-adjusted checks and pushes real wealth upward.

## 30-Year Monte Carlo Projection Cone (60/40 Benchmark at 4.0% SWR)

First, I wanted to see where ending balances land across randomized return paths. The logarithmic cone below tracks 500 simulated 30-year retirements (horizontal axis) starting at $1,000,000 and spending $40,000/year in real dollars. It models a 60% S&P 500 and 40% 5-Year Treasury mix (5.3% real return, 9.3% volatility).

{{chart:mc_4pct_6040_wealth_cone}}

Follow the dark **Median Balance (50th)** line against the flat **$1.0M Starting Principal** reference line. By Year 15, the median portfolio has already grown to **$1,224,245**, and by Year 30 it finishes at **$1,794,932** in real purchasing power. Out of 500 runs, **483 survived** (**96.6% survival**; 17 depleted), **73.8%** (369 runs) finished at or above their original $1,000,000, and **44.8%** (224 runs) doubled principal to $2,000,000 or more.

Even the 25th-percentile path sits near **$951,122** at Year 30, while the 90th percentile climbs to **$4,749,252**. In most simulated worlds, a 4.0% fixed rule grows a nest egg rather than shrinking it.

## 30-Year Historical Backtest (827 Monthly Cohorts, 1928–1996)

Random simulations can miss how real recessions and inflation waves cluster together. Next, I tested $1,000,000 and a 4.0% annual Consumer Price Index (CPI)-adjusted rule across all **827 completed 30-year monthly cohorts** (`1928-01` through `1996-11`). Each run uses Bengen's 50% S&P 500 and 50% 5-Year Intermediate U.S. Treasury portfolio.

The logarithmic cone below plots those 827 historical paths from Year 0 to Year 30 (horizontal axis) in real inflation-adjusted dollars (vertical axis).

{{chart:hist_4pct_5050_wealth_cone}}

Historical survival came in even higher than the Monte Carlo model: **825 of 827 cohorts survived** (**99.8% survival**), leaving just 2 depletions across nearly a century of start dates. The **Median Balance (50th)** rises to **$1,150,195** by Year 15 and ends Year 30 at **$1,207,461** (**$1,208,025** among the 825 surviving cohorts). Across the cone, the 75th percentile finishes at **$2,082,980**, the 90th percentile reaches **$3,003,173**, and even the 10th percentile still holds **$339,779** after 30 full years of withdrawals.

Real U.S. market history confirms the Monte Carlo pattern: dying near zero at 4.0% SWR has been the rare exception, not the norm.

## How Often Retirees Finish Above $1.0M or $2.0M

To compare both models directly, the grouped bar chart sorts Year-30 ending real balances into six dollar brackets (horizontal axis). The vertical axis shows the share of outcomes in each bracket for **Historical 50/50 (827 Cohorts)** versus **Monte Carlo 60/40 (500 Runs)**.

{{chart:terminal_wealth_distribution_4pct}}

Look at the far-left **Depleted ($0)** bars versus the three right-hand bars above **$1.0M**:

* In the historical 50/50 record, only **0.2%** depleted and **14.4%** ended between $1 and $500,000. Meanwhile, **30.7%** finished between $1.0M and $2.0M, **24.1%** finished between $2.0M and $4.0M, and **3.0%** topped $4.0M (**57.8%** total at or above $1.0M; **27.1%** at or above $2.0M).
* In the 60/40 Monte Carlo runs, **3.4%** depleted and **11.4%** ended between $1 and $500,000. Above $1.0M, **29.0%** finished in $1.0M–$2.0M, **29.8%** in $2.0M–$4.0M, and **15.0%** above $4.0M (**73.8%** ≥ $1.0M; **44.8%** ≥ $2.0M).

| Metric ($1,000,000 Start, 4.0% SWR, 30 Years) | Historical 50/50 (827 Cohorts) | Monte Carlo 60/40 (500 Runs) |
| :--- | :---: | :---: |
| **30-Year Survival Rate** | 99.8% (825 / 827) | 96.6% (483 / 500) |
| **Median Year-30 Real Balance (All Runs)** | $1,207,461 | $1,794,932 |
| **Share Ending ≥ $1,000,000 Real** | 57.8% | 73.8% |
| **Share Ending ≥ $2,000,000 Real** | 27.1% | 44.8% |

Most retirees using a rigid 4.0% rule finish three decades of spending with a larger inflation-adjusted balance than they started with on Day 1.

## Pinpointing the Only Two 4.0% SWR Failures Since 1928

Where did those two historical failures happen? The final chart plots the inflation-adjusted 50/50 index from `1928-01` through `2026-10` on a log vertical axis. Completed 30-year start months appear green for survival (**825**) or red for failure (**2**), with incomplete post-`1996-12` cohorts in gray.

{{chart:hist_4pct_failure_index_overlay}}

Across 98 years of market history—including the 1929 Great Depression, World War II, and the 1973–1974 oil shock—the line stays almost solid green. The only two red blips occur in **`1965-05`** and **`1965-11`**, right at the peak just before 16 years of flat real returns and surging inflation.

Every single retiree who started on any other month from 1928 through 1996 survived all 30 years at 4.0% SWR. That narrow two-month failure window shows just how extreme a historical shock had to be to exhaust a 4.0% plan.

## The Underspending Trade-Off

Finishing a 30-year retirement with $1.2M to $1.8M in median unspent real capital creates a genuine planning dilemma. The safety margin that keeps your account alive in a 1965 stagflation shock forces you to spend far less than your portfolio could support in average markets.

* **Plan for legacy or giving early**: A fixed 4.0% rule often leaves a large estate. Bequest goals, charity, and heir tax rates belong in your plan early.
* **Run multi-year withdrawal check-ins**: Every 5 to 10 years, divide annual spending by current liquid wealth. If strong markets push that rate well below 3.0%, you have room to step up spending; avoid raising budgets after a single strong year.
* **Compare fixed vs. flexible guardrails**: Switch **Retirement spending rule** to **Flexible spending guardrails** in **Settings**. On **Projections**, compare **Fixed Real** against **Flexible** paths to see how modest trims and raises reshape lifetime income.
