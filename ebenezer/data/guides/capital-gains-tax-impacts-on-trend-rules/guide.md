## Key Takeaways

* **Downside protection survives heavy capital gains taxes**: Across 127 stock ETFs under a 35% short-term / 20% long-term tax test, [Multi-Moving Average (MMA)](/guides/defending-savings-against-severe-downturns/#2-how-ebenezer-moneys-three-trend-rules-work)—a trend-following rule that shifts into Treasury bills during sustained downtrends—holds median drawdown to -26.5%. Buy & Hold drops -53.4%.
* **Turnover tax drag trims taxable stock growth by 1.6% to 2.1% per year**: Tax on exits lowers median MMA growth from 8.93% (retirement) to 6.84% (taxable). Buy & Hold moves from 10.60% to 9.45%.
* **Account location adds $1.14M on a $100,000 S&P 500 ETF (`SPY`) sleeve**: Over `1995-01-20` to `2026-12-09`, MMA on `SPY` reached $2,435,086 inside a 0%-tax IRA. In a high-bracket taxable account, it ended at $1,297,950.
* **Bond trend rules lose far less return to taxes**: Across 72 bond ETFs, MMA cuts median taxable drawdown to -9.4% versus -17.6% for Buy & Hold. Median post-tax growth stays close at 1.92% versus 2.04%.

## Modeling Trend Turnover in Retirement vs. Taxable Accounts

Active trend rules work like drawdown insurance for your portfolio. When an ETF slips below its trend or hits a trailing stop-loss, the rule moves into Treasury bills on the Next-Day Open (`t + 1`). That step sidesteps deep bear markets.

Where you hold that sleeve decides whether stepping out to cash triggers a tax bill:

* **Retirement accounts (Traditional IRA, Roth IRA, 401(k), HSA)**: Every exit, defensive Treasury-bill sweep, and re-entry incurs **0.0%** capital gains tax. All sheltered principal stays invested for the next uptrend.
* **Taxable brokerage accounts (high-bracket stress test)**: Profitable exits held 365 days or fewer—along with defensive Treasury-bill interest—pay **35%** short-term capital gains tax. Gains held over 365 days pay **20%** long-term tax, losing exits carry forward capital losses, and Buy & Hold pays a 20% liquidation tax at the end of the sample.

A 35% short-term rate is an intentionally demanding upper-bracket stress test. In 2026, the 35% federal bracket starts above $256,225 taxable for Single filers and $512,450 for Married Filing Jointly. Households in the 12%, 22%, or 24% brackets face proportionally smaller tax drag.

## Stock ETFs Across Both Account Types (127 ETFs)

I tested four rules across the exact common history of 127 stock ETFs through `2026-12-09`: Buy & Hold, 50/200-Day Moving Average (MA), [Single Moving Average (SMA)](/guides/defending-savings-against-severe-downturns/#2-how-ebenezer-moneys-three-trend-rules-work), and Multi-Moving Average (MMA). SMA tracks 250-day excess return over Treasury bills, while MMA blends three excess-return bands (~3-month, ~6-month, and ~1-year).

### Annualized Growth (Compound Annual Growth Rate) Impact on Stock ETFs

The grouped box-and-whisker chart below compares net [Compound Annual Growth Rate (CAGR)](/guides/average-return-its-not-what-you-think/#portfolio-balances-multiply-geometrically) (vertical axis) across all four strategies (horizontal axis) for 127 stock ETFs. Each pair places **Retirement Account (0% Tax)** on the left beside **Taxable Account (35% short-term / 20% long-term tax)** on the right. Inside each box, the center line marks the median ETF, the shaded box spans the middle half, and dots mark outliers.

{{chart:stock_etfs_cagr_comparison}}

Every right-hand taxable box shifts noticeably lower than its left-hand retirement twin. Because trend rules realize gains along the way instead of deferring all taxes until final sale, their median tax drag runs wider than Buy & Hold:

| Stock ETF Strategy (127 ETFs) | Retirement Median CAGR (0% Tax) | Taxable Median CAGR (35%/20%) | Median Tax Drag |
| :--- | :---: | :---: | :---: |
| **Buy & Hold** | 10.60% | 9.45% | -1.15% |
| **Single Moving Average (SMA)** | 8.79% | 6.99% | -1.80% |
| **Multi-Moving Average (MMA)** | 8.93% | 6.84% | -2.09% |
| **50/200-Day Moving Average (MA)** | 7.46% | 5.90% | -1.56% |

In a taxable account, paying 20%–35% on completed rallies trims the capital base carried into later bull markets. Holding active stock trend rules inside a high-bracket taxable account costs roughly 1.6% to 2.1% per year in compound growth.

### Maximum Drawdown Protection on Stock ETFs

Does that tax bill weaken bear-market protection? The next grouped boxplot plots worst peak-to-trough maximum drawdown (vertical axis) across the same 127 stock ETFs and four strategies (horizontal axis) under both account types.

{{chart:stock_etfs_drawdown_comparison}}

Unlike growth rates, the retirement and taxable drawdown boxes sit closely aligned for every trend rule. **Multi-Moving Average (MMA)** holds median drawdown to **-24.0%** (retirement) and **-26.5%** (taxable), while **50/200-Day MA** holds at **-26.3%** and **-28.9%**. **Single Moving Average (SMA)** holds at **-32.0%** and **-35.0%**, cutting losses sharply compared to **Buy & Hold** at **-53.4%**.

Capital gains taxes only trigger when a trade closes at a profit above carried-forward losses. During major equity bear markets (2000–2002, 2008–2009, and 2022), protective exits still move into cash on schedule in both account types.

## S&P 500 (`SPY`) Account Location Case Study ($100,000 Start)

To see how a 2% annual tax gap compounds over three decades, I plotted a $100,000 investment in `SPY` over its full common window from `1995-01-20` through `2026-12-09` (horizontal axis). The chart below tracks portfolio value on a log scale (vertical axis) for **Buy & Hold** and **Multi-Moving Average (MMA)** across both 0%-tax retirement and 35%/20% taxable accounts.

{{chart:spy_growth_retirement_vs_taxable}}

The top two lines track each other closely over 32 years, while the taxable MMA curve peels away downward:

* **Inside a retirement account (0% tax)**: **Multi-Moving Average (MMA) — Retirement (0% Tax)** turned $100,000 into **$2,435,086** (**10.53%** CAGR, **-23.8%** max drawdown). That finished within 0.39%/year of **Buy & Hold — Retirement (0% Tax)** (**$2,721,194**, **10.92%** CAGR, **-55.2%** max drawdown) while cutting peak-to-trough losses by more than half.
* **Inside a high-bracket taxable account (35% short-term / 20% long-term)**: Realized taxes pulled **Multi-Moving Average (MMA) — Taxable** down to **$1,297,950** (**8.37%** CAGR, **-30.6%** max drawdown). That is **$1,137,136** less than running the exact same rule inside an IRA. **Buy & Hold — Taxable** compounded untouched until final 20% liquidation and finished at **$2,196,790** (**10.17%** CAGR, **-55.2%** max drawdown).

For households holding both taxable brokerage accounts and tax-sheltered IRAs or 401(k)s, account location makes a seven-figure difference. Placing active equity trend sleeves inside retirement accounts and keeping static Buy & Hold index funds in taxable accounts captures drawdown protection without annual turnover tax drag.

## Bond ETFs Across Both Account Types (72 Fixed-Income Funds)

Fixed-income bear markets—such as the 2021–2023 interest-rate shock that dropped intermediate and long Treasuries by 18% to 48%—unfold gradually enough for excess-return trend rules to rotate into Treasury bills early.

### Annualized Growth (CAGR) Impact on Bond ETFs

The grouped boxplot below compares net annualized growth (vertical axis) across all four strategies (horizontal axis) for 72 bond ETFs. Each pair compares **Retirement Account (0% Tax)** against **Taxable Account (35% short-term / 20% long-term tax)**.

{{chart:bond_etfs_cagr_comparison}}

Unlike stock ETFs, bond trend rules sit almost level with Buy & Hold on annualized growth in both account types. In 0%-tax retirement accounts, **Multi-Moving Average (MMA)** matches **Buy & Hold** at **2.49%** versus **2.50%** median CAGR. **Single Moving Average (SMA)** sits right alongside at **2.47%**, with **50/200-Day MA** at **2.34%**.

In taxable accounts, median growth drops across all four strategies by roughly half a percentage point. **Buy & Hold** moves to **2.04%**, **Single Moving Average (SMA)** to **1.99%**, **Multi-Moving Average (MMA)** to **1.92%**, and **50/200-Day MA** to **1.86%**. Because bond interest is already taxed every year as ordinary income inside taxable accounts, switching to defensive Treasury bills creates a much smaller tax gap than selling appreciated stocks.

### Maximum Drawdown Protection on Bond ETFs

The final grouped boxplot compares worst peak-to-trough maximum drawdown (vertical axis) across the same 72 bond ETFs and four strategies (horizontal axis) for both account types.

{{chart:bond_etfs_drawdown_comparison}}

Every trend rule compresses the entire distribution of bond losses sharply upward toward 0%. **Multi-Moving Average (MMA)** cuts median bond drawdown roughly in half—from **-17.6%** under **Buy & Hold** down to **-8.8%** in retirement accounts and **-9.4%** in taxable accounts. **50/200-Day MA** (-10.9% retirement / -11.6% taxable) and **Single Moving Average (SMA)** (-11.8% retirement / -12.2% taxable) show similar downside compression.

Major benchmark bond funds illustrate this trade-off directly from the same dataset through `2026-12-09`:

| Bond ETF | Retirement Buy & Hold CAGR | Retirement MMA CAGR | Buy & Hold Max Drawdown | Retirement MMA Max Drawdown | Taxable Buy & Hold CAGR | Taxable MMA CAGR |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **BND** (Total Bond) | 2.58% | **2.74%** | -18.6% | **-8.7%** | 2.15% | 2.13% |
| **IEF** (7–10Y Treasury) | 3.16% | **3.53%** | -23.9% | **-8.9%** | 2.68% | **2.69%** |
| **AGG** (Core U.S. Aggregate) | 2.93% | 2.51% | -18.4% | **-11.3%** | 2.46% | 1.91% |
| **TLT** (20+ Year Treasury) | 3.15% | 2.64% | -48.4% | **-23.7%** | 2.67% | 1.64% |

On intermediate core bond funds like `BND` and `IEF`, **Multi-Moving Average (MMA)** matched or edged past Buy & Hold even post-tax (`BND`: 2.13% vs. 2.15%; `IEF`: 2.69% vs. 2.68%). At the same time, it cut worst-case drawdowns by more than half.

You can configure and compare per-sleeve trend rules across your own holdings on the **Portfolios** tab. These historical backtests use fixed tax assumptions to illustrate account-location trade-offs and are not investment or tax advice. Consult a qualified CPA, tax attorney, or fiduciary advisor before making portfolio or tax changes.
