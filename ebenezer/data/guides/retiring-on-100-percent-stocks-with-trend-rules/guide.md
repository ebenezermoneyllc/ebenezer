## Key Takeaways

* **100% stock trend rules nearly match Passive 50/50 at 4.00% [Safe Withdrawal Rate (SWR)](/guides/understanding-safe-withdrawal-rate/#what-safe-withdrawal-rate-swr-means-in-practice)**: Across `802` overlapping 30-year retirements starting each month (`1930-01` to `1996-10`), `100% S&P 500` with [Multi-Moving Average (MMA)](/guides/defending-savings-against-severe-downturns/#2-how-ebenezer-moneys-three-trend-rules-work)—a trend-following rule that rotates into 3-month Treasury bills during sustained downtrends—survived `99.38%` (`5` fails) at `4.00%` SWR. Bengen's Passive 50/50 (`5Y` Treasuries) survived `99.75%` (`2` fails).
* **Crash avoidance pulls ahead at 4.25% SWR and above**: `100% S&P 500 MMA` beat Passive 50/50 at `4.25%` (`96.88%` vs. `94.26%`) and `5.00%` (`82.42%` vs. `74.56%`). In the September 1929 crash cohort at `4.00%` SWR, it ended with `$2,195,927` real wealth versus `$178,961` for Passive 50/50.
* **Diluted equity bases hurt Dynamic 50/50 in U.S. recoveries**: Applying `MMA` to both halves of a 50/50 S&P 500 and top-tier Moody's AAA corporate bond mix lowered U.S. `4.00%` survival to `96.63%` (`27` fails). Re-entry lag on a halved stock base left less recovery growth.
* **Hybrid 50/50 trend rules win 30-year declines**: At Japan's December 1989 Nikkei peak (`3.00%` SWR), `Buy & Hold` (`0.85%` Max SWR), `100% MMA` (`2.00%`), and `Passive 50/50` (`2.65%`) all depleted. Only Dynamic 50/50 (`Nikkei MMA + 5Y Treasuries`) lasted 30 years with `$212,782` (`3.60%` Max SWR).

---

## 1. Replicating William Bengen's 4% Rule Without Shortcuts

William Bengen's 1994 study established a classic benchmark: a `4.0%` initial withdrawal, adjusted once a year for Consumer Price Index (CPI) inflation, survived every rolling 30-year U.S. cohort (the highest starting rate with zero historical failures). Replicating his work cleanly depends on two details that simplified backtests routinely miss:

1. **Intermediate 5-Year U.S. Treasuries**: Bengen paired stocks with 5-year Treasuries rather than 20- or 30-year bonds, limiting bond price losses during 1970s inflation spikes.
2. **Annual Rebalancing and Annual CPI Step-Ups**: Stepping withdrawals once a year on the retirement anniversary—rather than compounding monthly CPI changes mid-year—matches how households actually budget.

Many modern retirees hesitate to park `40%–50%` of their nest egg permanently in bonds during growth decades. In this guide, I test one focused question: **can Multi-Moving Average (MMA) trend rules let a 100% stock portfolio match a passive 50/50 bond cushion for retirement safety?** This analysis compares historical trade-offs and is not an endorsement of any single allocation.

Testing rolling 30-year retirements honestly requires nearly a century of data. Post-1990s ETFs leave only one completed 30-year window and omit both 1929 and 1966.

I simulated `802` completed 30-year monthly cohorts starting January 1930 through October 1996 (running through October 2026). The test uses continuous S&P 500, Treasury, and corporate series back to 1927, with `5` basis points (`bps`) (`0.05%`) Next-Day Open (`t + 1`) slippage on active trades:

* **Passive 50/50 (`5Y Treasuries`)**: Static `50%` S&P 500 total return and `50%` 5-Year U.S. Treasuries, rebalanced annually.
* **100% S&P 500 Multi-Moving Average (`MMA`)**: `100%` S&P 500 managed across three excess-return trend bands (`63d`, `120d`, `250d` vs. 3-month T-bills), sweeping risk-off bands into 3-month Treasury bills.
* **Dynamic 50/50 (`MMA Stocks + AAA Corporates`)**: `50%` S&P 500 `MMA` and `50%` Moody's AAA Corporate bond `MMA`, rotating either sleeve to 3-month T-bills during downtrends.
* **100% S&P 500 Buy & Hold**: Unhedged `100%` equity baseline.

---

## 2. Rolling 30-Year Survival Across 802 Historical Cohorts

The chart below sweeps initial Safe Withdrawal Rates from `3.0%` to `5.0%` (horizontal axis). The vertical axis shows the share of `802` rolling 30-year cohorts surviving without hitting `$0` across all four strategies.

{{chart:swr_survival_rates_30y}}

Up to `3.50%`, all four curves sit flat on `100.00%` (`0` fails). At `4.00%` SWR, **`Passive 50/50`** confirms Bengen's benchmark at **99.75%** (`2` fails), and **`100% S&P 500 MMA`** sits right beside it at **99.38%** (`5` fails). Both stay ahead of `100% Buy & Hold` (**98.75%**, `10` fails) and `Dynamic 50/50` (**96.63%**, `27` fails).

Above `4.00%`, the curves separate cleanly. At `4.25%` SWR, **`100% S&P 500 MMA`** leads all strategies at **96.88%** (`25` fails) versus **94.26%** (`46` fails) for `Passive 50/50`. By `5.00%` SWR, `100% S&P 500 MMA` still clears **82.42%** versus **74.56%** for `Passive 50/50`—nearly 8 percentage points higher—while `Dynamic 50/50` drops all the way to **61.47%** (`309` fails).

| Initial SWR | Passive 50/50 (`5Y Treas.`) | 100% S&P 500 `MMA` | Dynamic 50/50 (`MMA + AAA`) | 100% S&P 500 Buy & Hold |
| :---: | :---: | :---: | :---: | :---: |
| **3.50%** | **100.00%** (`0` fails) | **100.00%** (`0` fails) | **100.00%** (`0` fails) | **100.00%** (`0` fails) |
| **3.75%** | **100.00%** (`0` fails) | **100.00%** (`0` fails) | **100.00%** (`0` fails) | `99.88%` (`1` fail) |
| **4.00%** | **99.75%** (`2` fails) | `99.38%` (`5` fails) | `96.63%` (`27` fails) | `98.75%` (`10` fails) |
| **4.25%** | `94.26%` (`46` fails) | **96.88%** (`25` fails) | `91.52%` (`68` fails) | `94.39%` (`45` fails) |
| **4.50%** | `89.40%` (`85` fails) | `89.78%` (`82` fails) | `77.56%` (`180` fails) | **91.40%** (`69` fails) |
| **5.00%** | `74.56%` (`204` fails) | `82.42%` (`141` fails) | `61.47%` (`309` fails) | **84.04%** (`128` fails) |

### Why Dynamic 50/50 Lagged in U.S. History: Diluted Base Drag

Why did applying `MMA` to a 50/50 portfolio perform worse in U.S. cohorts than either `Passive 50/50` or `100% S&P 500 MMA`? Two forces collide:

1. **Reactive switching cost**: Every trend rule pays a modest insurance cost through occasional false exits and delayed re-entries at market bottoms.
2. **A halved equity recovery engine**: In `100% S&P 500 MMA`, the full portfolio compounds out of recoveries and easily outruns re-entry lag. In `Passive 50/50`, there is zero re-entry lag from day one. In `Dynamic 50/50`, the portfolio pays switching friction on both sleeves while compounding stock rebounds on only half the portfolio.

In a growing U.S. economy with V- or U-shaped recoveries, diluting the equity base while paying trend re-entry lag gave up recovery growth right when 1970s inflation demanded it.

---

## 3. U.S. Sequence-Risk Stress Tests: 1929, 1966 & 2000

Historical averages smooth over the few starting dates that actually break retirements. To see how each model handles valuation peaks and stagflation, I tracked `$1,000,000` starting balances across America's three toughest retirement start dates (`1929-09`, `1966-01`, and `2000-01`).

The chart below focuses on **January 1966**—Bengen's classic worst-case stagflation start—plotting 30-year inflation-adjusted wealth (vertical axis, logarithmic scale) from `1966` through `1995` (horizontal axis). It tracks `100% S&P 500 MMA` and `Passive 50/50` at both `4.0%` and `4.5%` SWR, plus `Dynamic 50/50` at `4.0%` SWR (depleted lines drop off the chart at ruin).

{{chart:wealth_paths_1966_stagflation}}

At `4.5%` SWR, tripling CPI prices and stagnant 1970s stocks exhausted both `Passive 50/50` (depleting in April 1990) and `100% S&P 500 MMA` (depleting in July 1991). At `4.0%` SWR, `Dynamic 50/50` also ran dry in January 1994 (`3.85%` Max SWR) because inflation eroded its defensive cash spells.

Only two lines finish all 30 years. **`100% S&P 500 MMA`** ends December 1995 at **`$101,209`** (`4.10%` Max SWR), ahead of **`Passive 50/50`** at **`$62,557`** (`4.05%` Max SWR). Rising 1979–1981 interest rates hit Passive 50/50's 5-Year Treasury sleeve hard.

| Cohort & Horizon | Portfolio Model | Max Sustainable SWR | Real Wealth at `4.0%` SWR | Real Wealth at `4.5%` SWR |
| :--- | :--- | :---: | :---: | :---: |
| **Sept 1929 Depression** (`30y`) | Passive 50/50 (`5Y Treasuries`) | `4.25%` | `$178,961` | `$0` (Failed) |
| **Sept 1929 Depression** (`30y`) | **100% S&P 500 `MMA`** | `5.85%` | **$2,195,927** | **$1,611,648** |
| **Sept 1929 Depression** (`30y`) | Dynamic 50/50 (`MMA + AAA Corp`) | **6.30%** | `$1,395,395` | `$1,095,191` |
| **Jan 1966 Stagflation** (`30y`) | Passive 50/50 (`5Y Treasuries`) | `4.05%` | `$62,557` | `$0` (Failed) |
| **Jan 1966 Stagflation** (`30y`) | **100% S&P 500 `MMA`** | **4.10%** | **$101,209** | `$0` (Failed) |
| **Jan 1966 Stagflation** (`30y`) | Dynamic 50/50 (`MMA + AAA Corp`) | `3.85%` | `$0` (Failed) | `$0` (Failed) |
| **Jan 2000 Dot-Com & Global Financial Crisis** (`26y`) | Passive 50/50 (`5Y Treasuries`) | `5.00%` | `$495,426` | `$249,743` |
| **Jan 2000 Dot-Com & Global Financial Crisis** (`26y`) | **100% S&P 500 `MMA`** | `5.75%` | `$1,523,936` | `$1,099,572` |
| **Jan 2000 Dot-Com & Global Financial Crisis** (`26y`) | Dynamic 50/50 (`MMA + AAA Corp`) | **6.85%** | **$1,688,099** | **$1,395,505** |

Look across the other two crisis peaks in that table:

* **September 1929 (`−89%` S&P 500 crash)**: Rotating into T-bills in late 1929 preserved `100% S&P 500 MMA`'s base for the 1933–1935 rebounds. It finished at **`$2,195,927`** real wealth at `4.0%` SWR—over **12×** `Passive 50/50` (`$178,961`), which failed at `4.5%` SWR.
* **January 2000 (back-to-back `−47%` and `−55%` crashes)**: Sidestepping both downturns left `100% S&P 500 MMA` at **`$1,523,936`** after 26 years (`5.75%` Max SWR). That finished over **3×** `Passive 50/50` (`$495,426`, `5.00%` Max SWR).

Crash preservation at valuation peaks—not beating bull markets—is what drives trend following's retirement edge across U.S. history.

---

## 4. Beyond U.S. Survivorship Bias: Japan's December 1989 Bubble Peak

Testing only U.S. cohorts embeds a comforting assumption: every bear market recovers to new highs within a decade. Other developed markets did not get that rescue.

To stress-test a 30-year stock collapse, I modeled a `$1,000,000` retiree starting in December 1989 at Japan's Nikkei 225 peak. The retiree takes `3.0%` annual U.S. CPI-adjusted withdrawals and uses U.S. 3-month T-bills and 5-Year Treasuries as defensive sleeves.

The chart below tracks inflation-adjusted wealth (vertical axis, logarithmic scale) from December 1989 through November 2019 (horizontal axis) across four Nikkei portfolios at `3.0%` SWR.

{{chart:wealth_paths_1989_nikkei}}

Three of the four lines drop straight off the bottom of the chart. `100% Nikkei Buy & Hold` exhausted its capital by September 2002 (`0.85%` Max SWR), and `100% Nikkei MMA` depleted in December 2011 (`2.00%` Max SWR).

`Passive 50/50` ran out in September 2015 (`2.65%` Max SWR) as annual rebalancing kept feeding Treasury money into a falling stock market. Only **`Dynamic 50/50 (Nikkei MMA + 5Y Treasuries)`** survived all 30 years, ending November 2019 with **`$212,782`** intact (`3.60%` Max SWR).

| December 1989 Cohort (`30` Years, `$1,000,000` Start) | Max Sustainable SWR | Real Wealth at `3.0%` SWR | `3.0%` Survival Status |
| :--- | :---: | :---: | :---: |
| **100% Nikkei 225 Buy & Hold** | `0.85%` | `$0` | Failed |
| **100% Nikkei 225 `MMA`** | `2.00%` | `$0` | Failed |
| **Passive 50/50 (`Nikkei + 5Y Treasuries`)** | `2.65%` | `$0` | Failed |
| **Dynamic 50/50 (`Nikkei MMA + 5Y Treasuries`)** | **3.60%** | **$212,782** | **Survived** |

In a 30-year equity collapse, the U.S. trade-off flips completely because there is no lasting rebound upside to dilute. `100% Nikkei MMA` bled capital on false bear-market rallies without a bond half. Meanwhile, `Dynamic 50/50` cut false-entry exposure in half, kept the stock sleeve mostly in T-bills, and funded withdrawals from 5-Year Treasury coupons.

---

## 5. Does Trend Following Just Take Hidden Market Risk?

Classical finance theory—the Capital Asset Pricing Model (`CAPM`)—raises a fair objection: if a strategy delivers stronger withdrawal survival, it must be hiding extra market risk that shows up in crashes.

To test that across 96 years (`1930–2026`), I split months into **Bear Months** (`S&P 500 < −2%`, `258` months) and **Bull Months** (`> +2%`, `484` months). The grouped bar chart below places all four strategies on the horizontal axis against average monthly total return (vertical axis, %) in Bear vs. Bull months.

{{chart:bear_vs_bull_monthly_returns}}

The bear-month bars point the opposite way from hidden market risk. In Bear Months, `100% S&P 500 Buy & Hold` averaged **−5.80%**, while **`100% S&P 500 MMA`** cut losses nearly in half to **−3.07%** (`Passive 50/50` **−2.79%**, `Dynamic 50/50` **−1.43%**). In Bull Months, `100% S&P 500 MMA` gave back part of the upside—averaging **+3.49%** versus **+5.22%** for Buy & Hold (`+2.87%` for Passive 50/50, `+2.15%` for Dynamic 50/50). The table below summarizes each portfolio's full-sample [Compound Annual Growth Rate (CAGR)](/guides/average-return-its-not-what-you-think/#portfolio-balances-multiply-geometrically), volatility, drawdown, and monthly skew:

| Portfolio (`1930–2026` Monthly Total Returns) | CAGR | Annualized Volatility | Sharpe Ratio | Monthly Max Drawdown | Avg Bear Month (`258` mos) | Avg Bull Month (`484` mos) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **100% S&P 500 Buy & Hold** | `10.10%` | `18.35%` | `0.44` | `−79.26%` | `−5.80%` | `+5.22%` |
| **Passive 50/50 (`5Y Treasuries`)** | `7.67%` | `9.54%` | `0.47` | `−50.79%` | `−2.79%` | `+2.87%` |
| **100% S&P 500 `MMA`** | `9.47%` | `11.39%` | `0.56` | `−39.40%` | `−3.07%` | `+3.49%` |
| **Dynamic 50/50 (`MMA + AAA Corp`)** | `8.05%` | `6.79%` | `0.68` | `−16.26%` | `−1.43%` | `+2.15%` |

Rather than adding risk, `100% S&P 500 MMA` cut volatility from `18.35%` to `11.39%` and halved monthly max drawdown (`−39.40%` vs. `−79.26%`). It also lifted the Sharpe ratio from `0.44` to `0.56`.

Research on time-series momentum (Moskowitz, Ooi, and Pedersen, 2012) links this pattern to investor behavior rather than hidden risk. Investors react slowly to news, herd into trends, and avoid rules that lag rising markets. That tracking error and choppy-market switching friction are the real price of the defense.

---

## 6. Choosing Which Risk Matters Most & Data Disclosures

No single portfolio wins every environment. Choosing among `100% Equity MMA`, `Passive 50/50`, and a `Dynamic Balanced` mix depends on which tail risk concerns a household most:

* **U.S.-style recessions with recoveries**: `100% S&P 500 MMA` matched `Passive 50/50` near `4.00%` SWR and pulled clear at `4.25%+` while leaving far higher wealth after `1929`, `1966`, and `2000`.
* **Simplicity without trading signals**: `Passive 50/50` (`5Y` Treasuries) avoids switching lag and behavioral second-guessing entirely.
* **Multi-decade equity stagnation (Japan 1989)**: Pairing trend-filtered equities with a dedicated Treasury or [Treasury Inflation-Protected Securities (TIPS)](/guides/how-tips-ladders-change-safe-withdrawal-math/#5-how-tips-work-how-buyers-capture-market-yields) income sleeve was the only structure that survived three decades without a stock recovery.

### Data Splicing Disclosures

* **Pre-1953 5-Year Treasuries**: Continuous Federal Reserve Economic Data (FRED) 5-year Treasury yields (`GS5`) start in April 1953; earlier months use Robert Shiller's 10-year yield minus a fixed `0.60%` term spread.
* **Corporate yields, dividends & execution**: Moody's `AAA` FRED yields reflect seasoned long corporate bonds modeled on a flat curve. S&P 500 dividends accrue smoothly daily (`Yield ÷ 252`), and trend switches execute at Next-Day Open (`t + 1`) with `0.05%` slippage.

You can test these allocation and trend-rule trade-offs on your own holdings on Ebenezer Money's **Portfolios** tab. This guide illustrates historical simulations and is not financial advice.
