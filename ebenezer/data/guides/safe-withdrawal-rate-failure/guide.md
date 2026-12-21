## Key Takeaways

* **5.0% [Safe Withdrawal Rate (SWR)](/guides/understanding-safe-withdrawal-rate/#what-safe-withdrawal-rate-swr-means-in-practice) failures cluster in two eras**: Across 827 overlapping 30-year retirements starting each month (1928-01 to 1996-11) on a 50/50 portfolio, 5.0% SWR survived **74.5%** (616 of 827). All 211 failures began in 1928–1940 (48) or 1955–1973 (163).
* **Sticky inflation drove over three-quarters of failures**: Out of 211 depletions at 5.0% SWR, **163** began during the 1955–1973 inflation cycle. Nominal balances drifted higher while real purchasing power shrank.
* **Depletion hits late, yet Year 15 warns early**: Every 5.0% SWR failure hit between Years 19.4 and 29.9 (82.5% in Years 21–30). By Year 15, the median failing balance had already dropped to **35.4%** ($353,582 per $1,000,000).
* **Cutting withdrawals to 4.0% restores survival**: Lowering spending from $50,000 to $40,000 per $1,000,000 lifted historical 30-year survival from **74.5%** to **99.8%** (825 of 827 cohorts).

## Historical 30-Year Survival Across 3.0%, 4.0%, 5.0%, and 6.0% SWR

Monte Carlo grids show how return and volatility interact in theory, yet real retirements live through wars, recessions, and inflation shocks. To see what failure looks like in actual U.S. market history, I tested all **827 completed 30-year monthly cohorts** from `1928-01` through `1996-11` (evaluated through `2026-10`).

Each simulation uses William Bengen's classic **50% S&P 500 and 50% 5-Year Intermediate U.S. Treasury** portfolio with annual rebalancing. Retirees draw a fixed monthly check in Year 1, then step it up each year by trailing 12-month Consumer Price Index (CPI) inflation. The bar chart compares 30-year survival rates (vertical axis) across four starting withdrawal rates (horizontal axis).

{{chart:swr_30yr_survival_bars}}

Survival stays flat near 100% through 4.0% SWR before dropping sharply:

* **3.0% SWR ($30,000/yr per $1.0M)**: **100.0%** survival (827 of 827 cohorts; 0 failures).
* **4.0% SWR ($40,000/yr per $1.0M)**: **99.8%** survival (825 of 827 cohorts; 2 failures in `1965-05` and `1965-11`).
* **5.0% SWR ($50,000/yr per $1.0M)**: **74.5%** survival (616 of 827 cohorts; 211 failures).
* **6.0% SWR ($60,000/yr per $1.0M)**: **52.7%** survival (436 of 827 cohorts; 391 failures).

Adding just one percentage point of starting spending—from 4.0% to 5.0%—turns a 0.2% historical failure rate into a 25.5% failure rate. Pushing to 6.0% turns retirement longevity into a coin flip.

## Nominal Statement Growth vs. Real Purchasing Power

One surprise in the historical record is that 1960s retirees ran out of money far more often than 1930s retirees, even without a 1929-scale market crash. The chart below plots $100 invested in the 50/50 portfolio from January 1928 through October 2026 on a logarithmic vertical axis. It compares **Nominal Composite Value** directly against **Real Purchasing Power (1928 Dollars)**.

{{chart:nominal_vs_real_5050_index}}

Over the full 99-year span, the nominal curve climbs from $100 to **$153,246**, while inflation-adjusted real wealth climbs to **$7,855**. Look closely at the stretch between `1966-01` and `1982-07`. On monthly account statements, the nominal index more than doubled from **$1,155** to **$2,853** (+147%).

During that exact same 16.5-year stretch, however, the real purchasing-power line sank from **$629** down to **$506** (-19.5%). Inflation quietly forced annual withdrawal checks higher every year while the real engine underneath moved sideways to down. Looking only at nominal account balances during high inflation creates a dangerous illusion of safety.

## Failures Cluster in Two Historical Cycles

Did those 211 failures at 5.0% SWR strike randomly across the 20th century, or did they bunch together? The chart below plots the real 50/50 index across time and colors completed 30-year start months green (**Surviving**) or red (**Failing**). Incomplete cohorts since `1996-12` appear in gray.

{{chart:failure_clusters_5pct_overlay}}

The red segments never appear in isolation. Every single one of the **211 failing cohorts** sits inside just two historical eras, followed by zero failures across all 280 consecutive start months from `1973-08` through `1996-11`.

| Historical Era (5.0% SWR, 50/50 Portfolio) | Failing Monthly Cohorts | Primary Economic Driver |
| :--- | :---: | :--- |
| **Great Crash & 1937 Echo (`1928-12` to `1940-04`)** | 48 | 1929 equity crash (`1928-12`–`1930-09`) and 1937–1938 double-dip recession (`1935-11`–`1940-04`) with low bond yields |
| **Stagflation Build-Up (`1955-12` to `1973-07`)** | 163 | Persistent 1960s–1970s inflation (`1955-12`–`1956-08` and `1959-01`–`1973-07`) with bond losses and flat real stock returns |
| **Modern Disinflation & Recovery (`1973-08` to `1996-11`)** | 0 | Falling inflation and strong real stock and bond gains sustained 100% of 280 consecutive cohorts |

Notice the imbalance: **163 of the 211 failures** (77.3%) began during the mid-1950s through early-1970s inflation build-up, compared with **48** around the Great Depression. Multi-year stretches of stagnant real returns erode a 5.0% withdrawal plan even more consistently than a sudden crash that recovers quickly.

## Case Study: How Depletion Unfolds Slowly, Then Quickly

In *The Sun Also Rises*, Ernest Hemingway wrote that bankruptcy happens two ways: *"Gradually, then suddenly."* That describes 5.0% SWR failure almost to the letter.

The chart below traces four failing cohorts from a $1,000,000 real starting balance (vertical axis) across Years 0 to 30 (horizontal axis). It plots **Sep 1929 Market Peak**, **Mar 1937 Crash Echo**, **Jan 1966 Stagflation Start**, and **Dec 1968 Inflation Peak**. A dashed horizontal line marks the **$500,000 Year-15 Warning Floor**.

{{chart:stagflation_1960s_case_study}}

All four curves look deceptively calm during the first five years before sliding below the $500,000 line and accelerating toward $0:

* **Sep 1929 Market Peak**: held $656,227 at Year 5 and $604,302 at Year 10, fell to **$355,385** by Year 15, and depleted at **Year 22.4**.
* **Mar 1937 Crash Echo**: held $562,907 at Year 5 and $432,740 at Year 10, fell to **$241,969** by Year 15, and depleted at **Year 21.3**.
* **Jan 1966 Stagflation Start**: still held $740,872 at Year 5, slipped to $452,642 by Year 10, dropped to **$216,441** at Year 15, and depleted at **Year 20.1**.
* **Dec 1968 Inflation Peak**: held $678,053 at Year 5, fell to $372,083 at Year 10, sank to **$179,192** at Year 15, and depleted at **Year 19.6**.

Even in the brutal `1966-01` cohort, a retiree still had nearly three-quarters of starting purchasing power five years in. By Year 15, however, all four trajectories sat well below half their starting real value—leaving little room to absorb another decade of inflation-adjusted checks.

## The Year-15 Diagnostic Checkpoint

Does that midpoint warning hold across all 211 failing cohorts, not just four cherry-picked dates? The logarithmic chart below compares the full 827-cohort 5.0% SWR cone against the red **Median Failing Cohort (211 Runs)** line across Years 0 to 30.

{{chart:swr_5pct_cohort_cones_and_failing}}

Across all 827 cohorts, **Median All Cohorts (50th)** sits at **$930,180** at Year 15 and ends Year 30 at **$636,962**. The 75th percentile finishes at **$1,369,563**, and the 90th percentile reaches **$2,234,698**. Meanwhile, the red **Median Failing Cohort** line drops to **$353,582** (**35.4%** of starting real principal) at Year 15 before plunging off the chart floor around Year 25.

Every single 5.0% SWR depletion arrived between **Year 19.4 and Year 29.9**, with **82.5%** landing in Years 21 through 30. By Year 15 (Month 180), **83.4%** of all failing cohorts had already fallen below $500,000 (50% of starting real value). A mid-retirement purchasing-power check flags most failing plans years before cash runs dry.

## Pushing to 6.0% SWR vs. Top-Quartile Upside

Stretching starting withdrawals to 6.0% ($60,000/year per $1.0M) compresses that safety buffer further, while lucky cohorts at 5.0% experience the exact opposite outcome. The logarithmic chart below contrasts **6.0% SWR Median** and **10th Percentile** lines against **Top-Quartile 5.0% SWR** curves across Years 0 to 30.

{{chart:swr_6pct_vs_top25_upside}}

At 6.0% SWR, survival drops to **52.7%** (436 of 827 cohorts). The median balance erodes down to **$86,681** by Year 30, and the 10th percentile runs dry at **Year 18**. The earliest single failure hits as soon as **Year 15.0**.

Look at the green upper curves for contrast. The top 25% of surviving 5.0% SWR cohorts (154 cohorts) finished between **$1,614,356 and $4,411,421** ($1.61M to $4.41M) by Year 30. Their median hit **$2,354,756** and their 90th percentile reached **$3,481,212**.

## Practical Lessons for Monitoring a Plan

* **Track inflation-adjusted principal alongside nominal balances**: Measuring today's balance in Day-1 purchasing power exposes real erosion that rising nominal statements hide during inflationary stretches.
* **Use Year 15 as a midpoint guardrail check**: Dropping below 50% of starting real value by Year 15 flagged 83.4% of 5.0% SWR failures years early. That leaves time to trim spending or add income.
* **Test monthly start dates, not just January 1st**: Evaluating all 827 monthly cohorts catches mid-year peaks (`1929-09`, `1965-05`, `1968-12`) that January-only studies miss. Annual CPI step-ups mirror real household budgets and match monthly CPI survival rates closely.
