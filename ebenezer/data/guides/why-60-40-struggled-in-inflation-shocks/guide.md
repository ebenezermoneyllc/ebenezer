## Key Takeaways

* **Negative stock-bond correlation depends on inflation**: Across 73 years (`1953–2026`), rolling 12-month S&P 500 correlation averaged +0.12 for `3Y`–`20Y` Treasuries and +0.16 for Moody's top-tier `Aaa` and lower investment-grade `Baa` corporate bonds. Treasuries cushioned 2008 (-0.42 for `3Y`), yet turned positive in 1970s stagflation (+0.40 to +0.44) and 2022 (+0.43 to +0.51).
* **Modified duration amplifies gains and losses**: Price shifts follow `ΔP ÷ P ≈ -D_mod × Δy` (`ΔP ÷ P` = price change, `D_mod` = duration, `Δy` = yield shift). Long Treasury ETF `TLT` (`17.5Y`) surged +33.95% in 2008, then fell -31.23% alongside S&P 500 ETF `SPY` (-18.18%) in 2022.
* **Credit spreads weaken bond protection in panics**: In 2008, Moody's `Baa` corporates decoupled from Treasuries and turned positively correlated (+0.23) as default spreads widened. Aggregate bond ETFs (`BND` Total Bond and `AGG` U.S. Aggregate) also stayed positively correlated in 2020 (+0.10 and +0.04) and 2022 (+0.11 and +0.12), losing -13.11% and -13.02% in 2022.
* **Short T-Bills, short [Treasury Inflation-Protected Securities (TIPS)](/guides/how-tips-ladders-change-safe-withdrawal-math/#5-how-tips-work-how-buyers-capture-market-yields), and trend rules defend purchasing power**: 3-Month T-Bills stayed negatively correlated in the 1970s (-0.21) and 2022 (-0.19). In 2022, 1–3 Month Treasury Bill ETF `BIL` gained +1.40%, short TIPS ETF `VTIP` fell -2.94%, and **[Multi-Moving Average (MMA)](/guides/defending-savings-against-severe-downturns/#2-how-ebenezer-moneys-three-trend-rules-work)**—a trend-following rule that rotates into short-term Treasury bills during sustained downtrends—trimmed 60/40 real drawdowns from -28.37% (`20Y`) and -23.10% (`5Y`) to -16.46%.

## Why 2022 Surprised Two Generations of Investors

Intermediate and long-term Treasuries rallied during the 2000–2002 tech bust, the 2008 financial crisis, and the March 2020 panic. Three straight crises taught two generations of investors to treat negative stock-bond correlation like a law of physics.

The 60/40 rule sounded simple: hold 60% stocks for growth and 40% bonds to absorb [sequence-of-returns](/guides/understanding-sequence-of-returns-risk/#what-sequence-of-returns-risk-means) shocks. Then 2022 arrived.

Stocks and bonds dropped together. `SPY` lost **-18.18%**, total-market bond ETFs (`BND` and `AGG`) fell **-13.11%** and **-13.02%**, `7–10Y` Treasuries (`IEF`) dropped **-15.16%**, and `20Y+` Treasuries (`TLT`) plunged **-31.23%**. Retirees counting on bonds for stability watched their defensive sleeve deepen the loss instead of softening it.

## Macro Shocks Flip the Sign; Duration Sets the Damage

The core mistake in the static 60/40 mindset is treating "bonds" as one uniform asset that always moves opposite stocks. In practice, two separate forces govern what happens to your bond sleeve.

First, the type of macroeconomic shock sets the **sign** of stock-bond correlation—negative or positive:

| Macroeconomic Force | Growth / Demand Shock (2001, 2008, 2020) | Inflation & Rate Shock (1973–1981, 2022) |
| :--- | :--- | :--- |
| **Trigger** | Spending slows, earnings fall, inflation cools | Consumer prices surge, central bank hikes rates |
| **Stock Reaction** | Earnings drop drags equities lower | Higher discount rates compress stock valuations |
| **Bond Reaction** | Fed cuts rates; falling yields lift bond prices | Rising yields inflict immediate capital losses |
| **Result** | **Negative correlation**: Treasuries cushion stocks | **Positive correlation**: stocks and bonds fall together |

Second, **modified duration (`D_mod`)** sets the **size** of the price shift: `ΔP ÷ P ≈ -D_mod × Δy` (`ΔP ÷ P` = price change, `Δy` = yield shift). Every +1.0% (`100` basis points (`bps`)) yield jump knocks principal down by roughly `D_mod` percent before coupons:

* **Ultra-short T-Bills (`BIL`, `0.15Y` duration)**: A +1.0% rate hike barely nudges price (≈ -0.15%), and yields reset upward within weeks.
* **Short Treasuries (`SHY`, `1.9Y`) & short TIPS (`VTIP`, `2.4Y`)**: Price sensitivity stays near 2% per 100 bps, and `VTIP` adds direct Consumer Price Index (CPI) principal adjustments.
* **Intermediate bonds (`BND` `6.1Y`, `IEF` `7.5Y`)**: A +2.0% rate surge erases roughly 12%–15% of principal.
* **Long Treasuries (`TLT`, `17.5Y` duration)**: A +2.0% rate surge inflicts roughly -35% in capital losses.

Duration is an amplifier, not a built-in hedge. When yields fall in a disinflationary slump, long duration delivers windfalls (`TLT` surged **+33.95%** in 2008). When yields spike during an inflation shock, that same duration multiplies losses (`TLT` fell **-31.23%** in 2022).

## Seven Decades of Treasury & Corporate Evidence (1953–2026)

To track correlation across inflation and disinflation cycles, I converted U.S. Treasury yields (`3M`–`20Y`) and Moody's `Aaa`/`Baa` corporate yields into monthly total returns via a rolling par-bond model. That model pairs discounted cash-flow price shifts with monthly coupon accrual. I then computed rolling 12-month correlations against the dividend-reinvested S&P 500 from April 1953 through October 2026, leaving the `1987–1993` 20-year Treasury gap unbridged.

The heatmap below maps time along the horizontal axis and fixed-income sleeves ordered by duration along the vertical axis. Blue cells indicate negative correlation (bonds cushioned stock drops), while red cells indicate positive correlation (stocks and bonds moved down together).

{{chart:macro_stock_bond_correlation_heatmap}}

Across 73 years, the full-sample average correlation is slightly positive for every bond maturity (+0.12 for `3Y`–`20Y` Treasuries, +0.16 for `Aaa` and `Baa` corporates). Three clear vertical bands stand out on the chart:

* **1970s Great Inflation red belt**: From 1970 through 1979, every Treasury row from `1Y` to `20Y` turns solid red (+0.40 to +0.44), alongside Moody's `Aaa` (+0.39) and `Baa` (+0.21). Only the bottom row—**3-Month T-Bills (-0.21)**—stays blue as cash yields floated upward with inflation.
* **2008 financial crisis split**: Sovereign Treasuries turned deeply blue (`3Y` **-0.42**, `5Y` **-0.34**, `1Y` -0.33, `10Y` -0.22, `20Y` -0.12) as rate cuts drove yields toward zero. Corporate credit broke the other way: Moody's `Baa` flipped to **+0.23** (`Aaa` +0.02) as default spreads widened. 3-Month T-Bills printed +0.19 as emergency cuts pulled short yields down alongside equities.
* **2022 rate-shock flash**: A bright red vertical stripe cuts across `1Y–20Y` Treasuries (**+0.43 to +0.51**) and corporates (`Aaa` +0.35, `Baa` +0.30). Once again, 3-Month T-Bills (**-0.19**) stayed negatively correlated.

| Fixed-Income Sleeve (Approx. Duration) | 1953–2026 Mean | 1970s Inflation (1970–1979) | 2008 Financial Crisis | 2022 Rate Shock |
| :--- | :---: | :---: | :---: | :---: |
| **3-Month T-Bills (`0.25Y`)** | **-0.10** | **-0.21** | +0.19 | **-0.19** |
| **1-Year Treasury (`1.0Y`)** | +0.14 | +0.42 | -0.33 | +0.51 |
| **3-Year Treasury (`2.7Y`)** | +0.12 | +0.40 | **-0.42** | +0.46 |
| **5-Year Treasury (`4.5Y`)** | +0.12 | +0.40 | -0.34 | +0.49 |
| **10-Year Treasury (`8.5Y`)** | +0.12 | +0.42 | -0.22 | +0.50 |
| **20-Year Treasury (`16Y`)** | +0.12 | +0.44 | -0.12 | +0.43 |
| **Moody's Aaa Corporate (`14Y`)** | +0.16 | +0.39 | +0.02 | +0.35 |
| **Moody's Baa Corporate (`13Y`)** | +0.16 | +0.21 | **+0.23** | +0.30 |

Negative stock-bond correlation was never a permanent guarantee. It was a feature of the 1998–2020 low-inflation window, and relying on it passively leaves a retiree exposed whenever inflation returns.

## Modern Bond & TIPS ETFs (2003–2026)

Most households hold traded bond ETFs rather than constant-maturity Treasury indices. The next heatmap plots rolling 252-day correlations against `SPY` from 2003 through 2026 (horizontal axis; gray marks pre-inception dates). Eight widely held bond and TIPS ETFs sit along the vertical axis, ordered by duration.

{{chart:modern_etf_correlation_heatmap}}

Two practical patterns jump out from the ETF rows. First, aggregate bond funds (`BND`, `AGG`) mix Treasuries with corporate debt and mortgage-backed securities.

That credit exposure pushed `BND` (+0.10) and `AGG` (+0.04) positive during March 2020's panic, right when pure Treasuries cushioned stocks (`IEF` **-0.51**, `TLT` -0.48, `SHY` -0.39). In 2022, `BND` and `AGG` still absorbed **-13.11%** and **-13.02%** duration losses, and both stayed positively correlated in 2025–2026 (+0.17 and +0.19).

Second, short duration and inflation indexing behaved very differently in 2022. Short TIPS (`VTIP`, `2.4Y` duration) paired low rate sensitivity with direct CPI principal adjustments, limiting its 2022 drop to **-2.94%** versus -15.16% for `IEF` and **-31.23%** for `TLT`. Ultra-short T-Bills (`BIL`, `0.15Y` duration) posted **+1.40%** in 2022 while staying near zero correlation across the full sample (-0.04 inception mean, -0.08 in 2025–2026).

| Bond / TIPS ETF | Inception Mean Corr | 2020 COVID Panic | 2022 Rate Shock | 2025–2026 Mean | 2022 Total Return (%) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`BIL` (1–3M T-Bills, `0.15Y`)** | -0.04 | +0.02 | +0.07 | -0.08 | **+1.40%** |
| **`SHY` (1–3Y Treasury, `1.9Y`)** | -0.20 | -0.39 | +0.10 | +0.01 | -3.88% |
| **`VTIP` (0–5Y Short TIPS, `2.4Y`)** | +0.07 | +0.31 | +0.17 | -0.03 | **-2.94%** |
| **`AGG` (U.S. Aggregate, `6.0Y`)** | -0.08 | +0.04 | +0.12 | +0.19 | -13.02% |
| **`BND` (Total Bond Mkt, `6.1Y`)** | -0.11 | +0.10 | +0.11 | +0.17 | -13.11% |
| **`BNDX` (Intl Hedged Bond, `7.0Y`)** | +0.02 | +0.15 | +0.08 | +0.15 | — |
| **`IEF` (7–10Y Treasury, `7.5Y`)** | -0.26 | **-0.51** | -0.03 | +0.05 | -15.16% |
| **`TLT` (20Y+ Treasury, `17.5Y`)** | -0.26 | -0.48 | -0.09 | +0.12 | **-31.23%** |

Aggregate bond funds carry the downside of both worlds during macro shifts: credit-spread drag during equity panics and duration losses when rates jump. Separating pure cash stability (`BIL`) or short inflation protection (`VTIP`) from long-duration bets keeps each sleeve's job clear.

## Real Purchasing-Power Drawdowns of 60/40 Variants (1953–2026)

Nominal account balances hide half the pain of an inflation shock because rising consumer prices erode what every dollar can buy. To measure true spending power, I deflated four monthly 60/40 portfolios by Consumer Price Index (`CPI`) inflation from April 1953 through October 2026.

The chart below plots real peak-to-trough drawdown (vertical axis, % below inflation-adjusted peak) across 73 years (horizontal axis). It compares three passive 60/40 mixes (`20Y` Treasury, `5Y` Treasury, and `3M` T-Bills) against dynamic `60/40 + Multi-Moving Average (MMA)`. The dynamic rule rotates weakening stock or bond sleeves into 3-Month T-Bills.

{{chart:sixty_forty_real_drawdown_shocks}}

Every passive 60/40 variant suffered its deepest real loss during 1970s stagflation, and duration strictly ordered the damage. The **`20Y` Long Treasury 60/40** sank **-43.02%** in real terms during the 1970s and **-28.37%** in 2022. Classic **`5Y` Treasury 60/40** lost **-38.68%** in the 1970s and **-23.10%** in 2022, while swapping the bond sleeve to **`3M` T-Bills** trimmed losses to **-36.24%** and **-19.56%**.

Applying **`Multi-Moving Average (MMA)`** trend rules to both sleeves produced the shallowest trough in both inflation episodes: **-32.61%** in the 1970s and **-16.46%** in 2022. Real [Compound Annual Growth Rate (CAGR)](/guides/average-return-its-not-what-you-think/#portfolio-balances-multiply-geometrically) still averaged **4.94%/yr** across 73 years, within half a percentage point of passive `5Y` (5.35%) and `20Y` (5.45%) 60/40 portfolios.

| 60/40 Portfolio Variant (`1953–2026`) | Real CAGR (%) | 1970s Stagflation Real Drawdown (%) | 2022 Shock Real Drawdown (%) | Worst 73-Year Real Drawdown (%) |
| :--- | :---: | :---: | :---: | :---: |
| **60/40 (`20Y` Long Treasury)** | 5.45% | -43.02% | -28.37% | -43.02% |
| **Classic 60/40 (`5Y` Treasury)** | 5.35% | -38.68% | -23.10% | -38.68% |
| **60/40 (`3M` T-Bill Cash Ballast)** | 4.99% | -36.24% | -19.56% | -36.24% |
| **60/40 + Multi-Moving Average (MMA)** | 4.94% | **-32.61%** | **-16.46%** | **-32.61%** |

Static intermediate and long bond allocations remain fully exposed throughout multi-year rate-hiking cycles. Rotating a weakening bond sleeve into short Treasury bills cuts real drawdowns without guessing when inflation will peak.

## Escaping the Static Allocation Trap

Holding 40% of a portfolio in static long or intermediate bonds is not generic safety. It is an implicit bet that future bear markets will be deflationary demand slumps rather than inflation shocks.

Different fixed-income tools do distinct jobs under stress. Ultra-short T-Bills (`BIL`) and short TIPS (`VTIP`) historically contained principal losses when rates surged, while aggregate bond funds carried hybrid credit and duration exposure that tracked equities during liquidity panics.

On Ebenezer Money's **Portfolios** tab, you can test **[Single Moving Average (SMA)](/guides/defending-savings-against-severe-downturns/#2-how-ebenezer-moneys-three-trend-rules-work)** or **Multi-Moving Average (MMA)** rules on bond sleeves (`BND`, `IEF`, `TLT`). Those comparisons show how shifting into 3-month Treasury yields during rate hikes altered historical drawdowns and real compounding. This guide illustrates historical data and is not financial advice.
