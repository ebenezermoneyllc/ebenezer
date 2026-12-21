## Key Takeaways

* **$0 solvency hides early-retirement capitulation**: Define a **60% Behavioral Capital Floor** via `Floor(t) = Initial Principal × max(0.05, 0.60 × (Years Remaining ÷ Total Horizon))`. Under that rule, 25.0% of 1970s passive 50/50 (`5Y` Treasury) cohorts breached the floor despite zero $0 bankruptcies.
* **Passive 20-year bond duration collapsed in stagflation**: Swapping Bill Bengen's 5-Year Treasuries for 20-Year Treasuries cut 1960s 40-year pass rates from 35.8% (15.46-year median) to 1.7% (10.21-year median). In the 1970s, 40.8% of 20-Year Treasury cohorts breached the floor in an average of 7.10 years.
* **Credit yield cushions inflation while trend rules defend principal**: Passive 5-Year Moody's `BAA` investment-grade corporates lifted 1960s survival to 61.7% (40.0-year median). Pairing **[Multi-Moving Average (MMA)](/guides/defending-savings-against-severe-downturns/#2-how-ebenezer-moneys-three-trend-rules-work)** equities—a trend-following rule that shifts into 3-month Treasury bills during sustained downtrends—with a 10-month bond trend filter lifted 1960s and 1970s survival to 100.0% on `AAA` and `BAA` corporates (84.2% and 94.2% on 5-Year Treasuries).
* **Active trend defense raises the 100%-pass floor by +50 basis points (`bps`)**: Across 682 overlapping 40-year retirements starting each month (`1930-01` to `1986-10`), `MMA` plus trend-filtered `5Y BAA` lifted 30-year `$0` Max [Safe Withdrawal Rate (SWR)](/guides/understanding-safe-withdrawal-rate/#what-safe-withdrawal-rate-swr-means-in-practice) from 3.95% to 4.10%. It lifted the 40-year Capital Floor Max SWR from 3.05% to 3.55%.

## Bengen Specified 5-Year Treasuries for a Reason

When Bill Bengen published the original 4% rule over a 30-year retirement window, he chose a very specific bond sleeve: intermediate-term U.S. Treasuries near a 5-year maturity. In practice, many retirees substitute long-term bond funds, broad aggregate bond indices, target-date funds, or corporate ETFs without checking how duration and credit risk change survival.

Safe Withdrawal Rate (`SWR`) outcomes are surprisingly sensitive to that bond choice. Swapping 5-Year Treasuries for 20-Year Treasuries—or for corporate bonds—is not a rounding error. Historically, it has been the gap between funding a 40-year retirement and failing inside 15 years.

To avoid truncation bias, I simulated all 682 completed 40-year monthly cohorts starting January 1930 through October 1986 at a **4.0% initial SWR**. Withdrawals adjust each year for Consumer Price Index (`CPI`) inflation, and portfolios rebalance annually. I extended Bengen's 30-year horizon to **40 years** to stress-test longer early-retirement timelines.

## Why $0 Balance Solvency Understates Retirement Risk

Standard SWR studies call a 40-year retirement a "success" even if real wealth drops 45% in year five and limps to year 40 with $1 left. Real households rarely sit calmly through losing nearly half their purchasing power early in retirement. Most people cut spending sharply, go back to work, or abandon their portfolio long before the balance hits zero.

In short, a `$0` cutoff measures mathematical solvency, not behavioral staying power. To capture real-world staying power, I tested every cohort against a time-decaying **Behavioral Capital Floor**:

* **Formula**: `Floor(t) = Initial Principal × max(0.05, 0.60 × (Years Remaining ÷ Total Horizon))`. Here `Initial Principal` is $1,000,000, `Years Remaining` is remaining years, and `Total Horizon` is 40 years.
* **How it works**: On day one, real wealth cannot fall below **60%** of starting principal. The floor then relaxes linearly down to **5%** by year 40, since a small balance late in retirement is far less alarming than the same balance in year two.

The chart below compares 40-year survival pass rates (vertical axis, %) across start decades `1930s` through `1980s` (horizontal axis). It tests three passive 50/50 baselines at 4.0% SWR: `5Y Treasury ($0 Rule)`, `5Y Treasury (60% Floor)`, and `20Y Treasury (60% Floor)`.

{{chart:ruin_definition_bengen_vs_floor}}

The `1960s` and `1970s` bars expose the hidden risk that `$0` solvency hides. Even on 5-Year Treasuries, extending the horizon to 40 years drops `1960s` `$0` survival to **53.3%**, and adding the 60% Capital Floor cuts it to **35.8%** (a 15.46-year median). In the `1970s`, 5-Year Treasuries scored **100.0%** on `$0` solvency—not a single cohort hit zero—yet **25.0%** breached the 60% Capital Floor.

Swapping to passive 20-Year Treasuries turned both decades severe. `1960s` Capital Floor survival collapsed to **1.7%** (10.21-year median), while `1970s` cohorts suffered **10.0%** zero-balance bankruptcies and **40.8%** Capital Floor breaches (averaging just **7.10 years** to breach). In the `1930s`, the handful of 5-Year Treasury failures happened late around years 38–39, well beyond Bengen's 30-year cutoff.

| Start Decade | 5Y Treasury ($0 Rule Pass %) | 5Y Treasury (60% Floor Pass % · Median) | 20Y Treasury ($0 Rule Pass %) | 20Y Treasury (60% Floor Pass % · Median) |
| :--- | :---: | :---: | :---: | :---: |
| **1930s** | 91.7% | 89.2% (40.0 yrs) | 92.5% | 88.3% (40.0 yrs) |
| **1940s** | 100.0% | 100.0% (40.0 yrs) | 99.2% | 97.5% (40.0 yrs) |
| **1950s** | 100.0% | 100.0% (40.0 yrs) | 79.2% | 74.2% (40.0 yrs) |
| **1960s** | 53.3% | **35.8% (15.46 yrs)** | 10.0% | **1.7% (10.21 yrs)** |
| **1970s** | **100.0%** | **75.0% (40.0 yrs)** | 90.0% | **59.2% (40.0 yrs)** |
| **1980s** | 100.0% | 100.0% (40.0 yrs) | 100.0% | 100.0% (40.0 yrs) |
| **All Cohorts** | 90.3% | 82.4% (40.0 yrs) | 77.3% | 68.5% (40.0 yrs) |

Every test below uses this stricter 40-year horizon and 60% Behavioral Capital Floor so early real-wealth shocks cannot hide behind late mathematical recoveries.

## Duration, Credit Quality & Trend Rules (50/50 Portfolio)

Next, I held the stock/bond mix fixed at 50/50 and varied three bond choices. I tested maturity (`5Y` vs. `20Y`), credit tier (Treasuries, Moody's `AAA`, and `BAA`), and style (Passive vs. Dynamic trend rules).

In dynamic sleeves, equities use Ebenezer Money's 3-band **Multi-Moving Average (MMA)** rule (`63d`, `120d`, and `250d` excess returns over 3-Month T-Bills). Exposure scales across 0%, 33.3%, 66.7%, and 100% at Next-Day Open (`t + 1`) with 0.05% slippage. Bonds rotate into 3-Month T-Bills whenever their trailing 10-month average excess return over T-Bills turns negative.

The boxplots below show cohort survival years before breaching the 60% floor (vertical axis, capped at 40 years) across each start decade (horizontal axis). Five key 50/50 variants appear side by side; each box spans the middle 50% of cohorts with the center line marking the median.

{{chart:duration_and_credit_survival_boxplots}}

Three sharp contrasts stand out across the boxes:

* **Passive 1960s stagflation damage**: Passive `20Y Treasury` boxes drop near the bottom in the `1960s` (**10.21-year median**, 1.7% pass), while Passive `5Y Treasury` sits at a **15.46-year median** (35.8% pass). Switching passively to `5Y BAA Corp` lifts the `1960s` median back to **40.0 years** (**61.7% pass**) through higher coupon carry, yet 38.3% of cohorts still breached the floor.
* **Dynamic trend rules eliminated 1960s–1970s collapses**: Rotating out of losing bonds into T-Bills lifted `5Y Treasury + MMA Trend` to **84.2%** pass in the `1960s` and **94.2%** in the `1970s`. Pairing `MMA` with trend-filtered `5Y BAA Corp` hit **100.0% pass** across the `1950s`, `1960s`, `1970s`, and `1980s` (97.2% across all 682 cohorts).
* **The 1930s choppy-market cost**: During the mean-reverting swings of the 1930s, frequent switching pulled `5Y Treasury + MMA Trend` down to a **31.16-year median** (**25.8% pass**). Adding `BAA` corporate yield offset those switching costs, lifting `1930s` survival to **85.0% pass** (40.0-year median) on `5Y BAA` and **93.3%** on `20Y BAA`.

| 50/50 Portfolio Sleeve Choice (4.0% SWR, 60% Floor) | 1930s Pass % (Med) | 1960s Pass % (Med) | 1970s Pass % (Med) | All Cohorts Pass % |
| :--- | :---: | :---: | :---: | :---: |
| **5Y Treasury — Passive** | 89.2% (40.0Y) | 35.8% (15.46Y) | 75.0% (40.0Y) | 82.4% |
| **5Y AAA Corporate — Passive** | 96.7% (40.0Y) | 48.3% (17.50Y) | 84.2% (40.0Y) | 87.5% |
| **5Y BAA Corporate — Passive** | 96.7% (40.0Y) | 61.7% (40.0Y) | 92.5% (40.0Y) | 91.3% |
| **20Y Treasury — Passive** | 88.3% (40.0Y) | **1.7% (10.21Y)** | **59.2% (40.0Y)** | 68.5% |
| **20Y AAA Corporate — Passive** | 95.0% (40.0Y) | 7.5% (10.62Y) | 65.0% (40.0Y) | 73.6% |
| **20Y BAA Corporate — Passive** | 84.2% (40.0Y) | 15.8% (11.79Y) | 70.8% (40.0Y) | 77.0% |
| **5Y Treasury — Dynamic MMA + Trend** | 25.8% (31.16Y) | **84.2% (40.0Y)** | **94.2% (40.0Y)** | 79.0% |
| **5Y AAA Corporate — Dynamic MMA + Trend** | 54.2% (40.0Y) | **100.0% (40.0Y)** | **100.0% (40.0Y)** | 89.0% |
| **5Y BAA Corporate — Dynamic MMA + Trend** | **85.0% (40.0Y)** | **100.0% (40.0Y)** | **100.0% (40.0Y)** | **97.2%** |
| **20Y Treasury — Dynamic MMA + Trend** | 45.8% (38.38Y) | 72.5% (40.0Y) | 80.0% (40.0Y) | 76.7% |
| **20Y BAA Corporate — Dynamic MMA + Trend** | **93.3% (40.0Y)** | **100.0% (40.0Y)** | **100.0% (40.0Y)** | **97.9%** |

Long passive duration (`20Y`) proved fragile in every inflation cycle. Higher credit yield cushioned inflation passively, yet combining trend protection on both sleeves with corporate yield produced the broadest survival across all six decades.

## Stock/Bond Allocation Sweep (`70/30` Down to `30/70`)

Can changing the static stock/bond split rescue a passive portfolio during stagflation? I swept five splits from `70/30` down to `30/70` to test that fairly. The comparison pits Bengen's baseline (**Passive 5Y Treasury**) against the strongest dynamic sleeve (**Dynamic `MMA` + `5Y BAA` Trend**).

The chart below places the five allocation splits on the horizontal axis against 40-year Capital Floor pass rates (vertical axis, %). Grouped bars show all 682 cohorts (`1930–1986`), while overlaid lines isolate the `1960s` stagflation cohorts.

{{chart:allocation_sweep_pass_rates}}

* **Static splits sank together in the 1960s**: Because stocks and fixed-rate bonds both lost real purchasing power between 1966 and 1981, shifting static weights barely helped. `1960s` pass rates stayed stuck at **42.5%** (`70/30` and `60/40`), **35.8%** (`50/50`), **20.8%** (`40/60`), and **7.5%** (`30/70`, 15.04-year median). Across all 682 cohorts, passive survival peaked at **83.3%** (`60/40`) and dropped to **50.7%** at `30/70`. Low Treasury yields also hurt `30/70` in the `1930s` (30.8% pass, 32.50-year median) and `1940s` (35.0% pass, 36.09-year median).
* **Dynamic `50/50` to `70/30` held firm across stress eras**: The dynamic `1960s` line runs flat at **100.0%** across every split. Overall survival peaked at **97.8%** for `60/40` (90.0% in `1930s`, 97.5% in `1940s`, 100.0% from `1950s`–`1980s`), with **97.2%** at `50/50` and **96.6%** at `70/30`. Cutting stocks below 50% gave up recovery growth in the `1930s` and `1940s`. Overall survival eased to **90.3%** at `40/60` (61.7% in `1930s`, 83.3% in `1940s`) and **85.3%** at `30/70` (57.5% in `1930s`, 59.2% in `1940s`).

Simply dialing down stock exposure inside a passive bond portfolio does not fix stagflation—and going too bond-heavy (`30/70`) creates a second failure mode during low-yield decades.

## Benchmark: 100% Historical Pass Maximum SWR

Rather than testing only 4.0%, I solved (to 0.05% precision) for the highest initial withdrawal rate achieving **100% survival**. That test spans every completed monthly cohort from January 1930 onward.

The chart below compares four portfolio architectures (horizontal axis) across three survival hurdles (vertical axis, % Max SWR). The three bar groups show 30-year `$0` solvency, 40-year `$0` solvency, and the 40-year 60% Capital Floor.

{{chart:max_swr_100_percent_pass_comparison}}

On Bengen's classic 30-year `$0` hurdle, **Dynamic 50/50 (`MMA` + `5Y BAA` Trend)** lifts the 100%-pass floor from **3.95%** to **4.10%** (+15 bps). On the stricter 40-year 60% Capital Floor, the gap widens to **+50 bps**, rising from **3.05%** (Passive 50/50) to **3.55%** (Dynamic 50/50) and **3.40%** (Dynamic 60/40).

| Portfolio Architecture | 30-Year Horizon ($0 Solvency) | 40-Year Horizon ($0 Solvency) | 40-Year Horizon (60% Capital Floor) |
| :--- | :---: | :---: | :---: |
| **Passive 50/50 (`5Y` Treasuries)** | 3.95% | 3.65% | 3.05% |
| **Dynamic 50/50 (`MMA` + `5Y BAA` Trend)** | **4.10%** | 3.60% | **3.55%** |
| **Dynamic 60/40 (`MMA` + `5Y BAA` Trend)** | 4.05% | **3.65%** | 3.40% |
| **Dynamic 70/30 (`MMA` + `5Y BAA` Trend)** | 4.05% | **3.65%** | 2.40% |

Why does **Dynamic `70/30`** drop to **2.40%** on the 40-year Capital Floor column? A single post-WWII inflation cohort—`1946-02`—explains it.

With only a 30% bond and cash cushion, `70/30` dipped briefly below the 60% real floor at month 32 before recovering later. Keeping a 40% to 50% defensive sleeve cushioned that early inflation hit and held the 100%-pass floor at 3.40%–3.55%.

## Data Provenance & Modeling Disclosures

* **Pre-1953 Treasury yield splicing**: Continuous Federal Reserve Economic Data (FRED) 5-year and 20-year Treasury yield series (`GS5` and `GS20`) start in April 1953. Earlier months splice Robert Shiller's 10-year rate (minus 0.60% for 5-year maturity, unadjusted for 20-year maturity). 3-Month T-Bills splice National Bureau of Economic Research (NBER) short-term bill yields (`M1329AUSM193NNBR`) before January 1934 with FRED 3-month Treasury bill rates (`TB3MS`) afterward.
* **Seasoned corporate yield series & dividends**: Moody's `AAA` and `BAA` FRED series (`1919–present`) reflect seasoned long-maturity corporate yields. Modeling a 5-year corporate sleeve therefore assumes a flat corporate credit curve whose bias shifts between upward-sloping and inverted yield curves. S&P 500 dividends accrue smoothly each trading day (`Yield ÷ 252`) rather than on quarterly ex-dates, and trend trades execute at Next-Day Open (`t + 1`) with 0.05% slippage.
* **Testing household assumptions on Projections**: Open the **Projections** tab to test how your own account balances, spending plan, tax brackets, and portfolio trend rules behave across retirement horizons. This guide illustrates historical simulations and is not financial advice.
