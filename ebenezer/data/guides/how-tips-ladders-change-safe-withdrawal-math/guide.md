## Key Takeaways

* **Zero volatility lowers the 30-year bar to a 1.22% real yield**: Use `c÷W₀ = r÷[1−(1+r)⁻ᵀ]` (`W₀` balance, `c` spend, `r` real yield, `T` years). A Treasury Inflation-Protected Securities (TIPS) ladder needs just a `1.22%` real yield to fund `4.00%` (`$40,000/yr` per `$1,000,000`) for 30 years.
* **TIPS real yields jumped to the 99.5th percentile**: Across `5,986` Federal Reserve Economic Data (FRED) sessions (`2003-01-02` to `2026-12-07`), 10-Year TIPS spent Aug 2010–Apr 2022 at a `0.32%` median (`32.6%` of days negative). By December 2026, yields reached `2.89%`, with only `30` higher closes in modern history.
* **Held-to-maturity ladders expand guaranteed spending**: Across `2.73%` (`5Y`) to `3.24%` (`30Y`) real yields, an individual TIPS ladder funds `8.31%` over 15 years and `6.69%` over 20 years. Over a full 30-year horizon, it funds `5.14%` (`+114` basis points (`bps`) above the `4.00%` rule).
* **Individual bonds and tax-sheltered accounts protect the math**: Constant-duration TIPS ETFs never mature and lose principal when real rates rise. In taxable accounts, TIPS owe annual federal Original Issue Discount tax (`Form 1099-OID`) on unpaid inflation adjustments; Traditional and Roth accounts avoid both traps.

---

## 1. The 1.22% Anchor: Why Sequence Risk Disappears on a Ladder

When I examine retirement withdrawal math, one number stands out above the rest: **1.22%**.

If you fund retirement from a volatile stock portfolio, [sequence-of-returns risk](/guides/understanding-sequence-of-returns-risk/#what-sequence-of-returns-risk-means) forces initial spending down. Selling shares during an early bear market shrinks the balance left to rebound, so a volatile portfolio needs high average returns just to survive bad starting decades.

A held-to-maturity ladder of individual Treasury Inflation-Protected Securities (TIPS) changes that equation. Because the U.S. Treasury adjusts principal daily for Consumer Price Index (`CPI-U`) inflation and redeems every maturing bond at par, holding each rung to maturity removes sequence-of-returns risk.

With zero return volatility (`σ = 0`), sustainable inflation-adjusted spending follows the exact real annuity formula:

`c ÷ W₀ = r ÷ [1 − (1 + r)⁻ᵀ]`

* `W₀` = Starting portfolio balance (`$1,000,000`)
* `c` = Annual inflation-adjusted withdrawal
* `r` = Locked-in real compound annual yield
* `T` = Horizon in years (`10` to `30`)

Plug in `T = 30` years and `c ÷ W₀ = 4.00%` (`$40,000/yr` on `$1,000,000`), and the required real yield solves to **1.22%**. Whenever TIPS yield less than `1.22%`, a 30-year bond ladder cannot match the `4.00%` rule alone. When TIPS rise well above `1.22%`, a held-to-maturity ladder can fund more than `4.00%` per year with U.S. Treasury backing.

For more than a decade after 2010, that `1.22%` math stayed purely academic because shorter and intermediate TIPS traded near or below zero. Today, that backdrop has completely reversed.

---

## 2. Two Decades of TIPS Real Yields: From Negative Rates to the 99.5th Percentile

To measure how unusual current TIPS yields are, I analyzed `5,986` daily constant-maturity U.S. Treasury observations from FRED spanning January 2, 2003 through December 7, 2026.

The chart below tracks daily real yields above CPI inflation (vertical axis, %) from 2003 through December 2026 (horizontal axis) for 10-Year TIPS (`DFII10`) and 5-Year TIPS (`DFII5`). A flat line marks `0.0%`, a shaded band highlights the August 2010–April 2022 negative-yield era, and a dashed horizontal line marks the December 7, 2026 10-year close at `2.89%`.

{{chart:tips_historical_real_yields}}

Start with the shaded region from August 10, 2010 through April 29, 2022 (`2,933` trading days). During those twelve years of low policy rates and central bank bond buying, savers were effectively charged for inflation safety:

* **5-Year TIPS (`DFII5`)**: Median real yield sat at **−0.18%**, trading below `0.00%` on **58.9%** of sessions (`1,729` days) and bottoming at **−1.91%**.
* **10-Year TIPS (`DFII10`)**: Median real yield sat at **0.32%**, trading below `0.00%` on **32.6%** of sessions (`955` days) and bottoming at **−1.19%**.

Now follow both curves up to the December 7, 2026 dashed line at **2.89%** (`99.5th` percentile across `5,986` trading days). In more than 23 years, 10-Year TIPS closed higher on only **30** days. Seventeen of those days came during the autumn 2008 Lehman liquidity panic (peaking at `3.15%`, while 5-year TIPS spiked to `4.24%`), and `13` occurred in 2026.

The same percentile jump appears across the full maturity curve. On December 7, 2026, 5-Year TIPS closed at **2.73%** (`99.4th` percentile) and 20-Year TIPS (`DFII20`) closed at **3.12%** (`99.6th` percentile across `5,595` sessions). Meanwhile, 30-Year TIPS (`DFII30`) stood at **3.24%** (`99.5th` percentile across `4,201` sessions since February 2010).

For over a decade, retirees heard that "there is no alternative" to stocks because safe government bonds paid negative real returns. With real yields near 3% across the curve, fixed inflation-adjusted cash flows are once again a real option.

---

## 3. Guaranteed Spending Rates: Early-Retirement Bridges vs. 30-Year Horizons

In a held-to-maturity TIPS ladder, you buy individual bonds maturing in each year `t = 1..T` so maturing principal plus real coupons pay each year's expenses. Discounting those cash flows across the real yield curve (`2.73%` at 5Y to `3.24%` at 30Y) sets the guaranteed [Safe Withdrawal Rate (SWR)](/guides/understanding-safe-withdrawal-rate/#what-safe-withdrawal-rate-swr-means-in-practice): `1 ÷ Σ (1 + rₜ)⁻ᵗ`.

This closed-form math applies **only** to individual bonds held to maturity. Selling early or using a constant-duration TIPS ETF reintroduces interest-rate price risk whenever real yields move.

The chart below plots retirement or spending-bridge horizons from 10 to 30 years (horizontal axis) against guaranteed real withdrawal rates (vertical axis, %). It compares the full-curve **Held-to-Maturity TIPS Ladder** against constant-yield lines (`3.24%`, `2.89%`, `2.73%`, and the `1.22%` zero-volatility survival floor) and a flat `4.0%` benchmark.

{{chart:tips_guaranteed_swr_by_horizon}}

Every curve slopes downward as the same `$1,000,000` must stretch across more years, yet the full-curve **Held-to-Maturity TIPS Ladder** stays well above the `4.0%` line across the entire chart. It supports **11.61%** over 10 years, **8.31%** over 15 years, **6.69%** over 20 years, **5.75%** over 25 years, and **5.14%** over a full 30-year horizon.

| TIPS Maturity / Strategy | Sample-End Real Yield | Historical Percentile | Aug 2010–Apr 2022 Median | 15Y Bridge SWR | 20Y Bridge SWR | 30Y Full SWR | Year 30 Real Wealth at 4.0% Spend |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Held-to-Maturity Curve Ladder** | **2.73%–3.24%** | Term Structure | — | **8.31%** | **6.69%** | **5.14%** | `$0` (amortized at `5.14%`) |
| **30-Year TIPS (`DFII30`)** | `3.24%` | `99.5%` (`19 / 4,201` higher) | `0.88%` | `8.52%` | `6.87%` | `5.26%` | `$624,036` |
| **20-Year TIPS (`DFII20`)** | `3.12%` | `99.6%` (`25 / 5,595` higher) | `0.68%` | `8.45%` | `6.80%` | `5.18%` | `$573,102` |
| **10-Year TIPS (`DFII10`)** | `2.89%` | `99.5%` (`30 / 5,986` higher) | `0.32%` | `8.31%` | `6.65%` | `5.03%` | `$481,224` |
| **5-Year TIPS (`DFII5`)** | `2.73%` | `99.4%` (`35 / 5,986` higher) | `−0.18%` | `8.21%` | `6.55%` | `4.93%` | `$421,540` |
| **Zero-Vol 30Y Survival Floor** | `1.22%` | — | — | `7.34%` | `5.67%` | `4.00%` | `$0` |

Two planning insights come straight out of that curve:

1. **Full 30-year floor (`5.14%` vs. `4.00%`)**: Bengen's `4.00%` rule held initial spending low so a volatile portfolio survived 1966 stagflation, leaving large unspent balances in median paths. A held-to-maturity TIPS ladder needs no volatility cushion because it deliberately spends down to `$0` at Year 30, funding `$51,400/yr` per `$1,000,000` (`5.14%`, `+114` bps above `4.00%`). Spending `$40,000/yr` (`4.00%`) instead on a `3.24%` real yield preserves **`$624,036`** in real principal at Year 30 with zero equity drawdowns.
2. **15- and 20-year early-retirement bridges (`8.31%` and `6.69%`)**: Early retirees rarely need one bond ladder to fund their entire lifespan. Consider someone retiring at age 50 who plans to delay Social Security until age 70. A dedicated 20-year TIPS ladder funds **`$66,900/yr`** per `$1,000,000` (`6.69%`) right up to age 70. That bridge hits `$0` the exact year delayed Social Security begins, leaving remaining assets invested for later decades.

Keep two U.S. Treasury issuance limits in mind. First, the Treasury does not issue TIPS past 30 years, so 35-to-45-year retirements still pair any bond floor with growth assets.

Second, past issuance pauses left zero existing TIPS maturing in **2037, 2038, or 2039**. Ladder builders typically bracket those missing rungs with extra `2036` and `2040` bonds or fill them as new 10-year auctions arrive.

---

## 4. Breakeven Inflation: Real Yield Expansion vs. Inflation Fear

Nominal 10-year Treasury yields near `5.0%` often lead savers to assume the bond market expects runaway inflation. Splitting nominal yields with `Nominal Yield ≈ TIPS Real Yield + Breakeven Inflation` tests that assumption directly.

The **Breakeven Inflation Rate** is the bond market's implied average `CPI-U` inflation rate over that maturity. If actual inflation runs higher than the breakeven rate, TIPS beat nominal Treasuries; if inflation runs lower, nominal Treasuries win.

The chart below splits implied 10-year nominal yields from 2003 through December 2026 (horizontal axis) into two pieces (vertical axis, %). It plots **10-Year TIPS Real Yield (`DFII10`)** and **10-Year Breakeven Inflation (`T10YIE`)** alongside a dashed `2.23%` median breakeven line.

{{chart:tips_breakeven_decomposition}}

Across more than 23 years, the breakeven inflation curve stays tightly anchored around its **2.23%** median. It spent **59.2%** of trading days inside `2.0%–2.5%` and **31.4%** below `2.0%`. On December 7, 2026, 10-year breakeven inflation sat at **2.12%**, while 5-year breakeven inflation (`T5YIE`) stood at **2.11%** (against a `2.02%` median).

Compare August 2021 with December 2026 on the chart. When 10-year real yields hit their record low of **−1.19%** in August 2021, breakeven inflation stood at **2.38%** and implied nominal yields were **1.19%**.

By December 7, 2026, implied nominal yields reached **5.01%** as real yields surged **+408 bps** (`−1.19%` to `+2.89%`). Meanwhile, breakeven inflation actually moved **26 bps** lower.

High nominal Treasury yields today do not reflect an inflation panic. They reflect a historically large real spread paid on top of anchored inflation expectations.

---

## 5. How TIPS Work & How Buyers Capture Market Yields

Individual TIPS operate on four simple cash-flow rules:

1. **Fixed auction coupon**: The Treasury locks a fixed real coupon rate at auction for the life of the bond.
2. **Daily CPI principal adjustment**: Principal adjusts daily to non-seasonally adjusted `CPI-U` (with a standard 3-month lag). If inflation runs `3.0%` over a year, a `$1,000` par bond adjusts upward to `$1,030`.
3. **Inflation-scaling semiannual coupons**: Every six months, you receive `(Fixed Coupon Rate ÷ 2) × Adjusted Principal`. Because the fixed rate multiplies a growing principal base, coupon cash flows keep pace with inflation.
4. **Maturity deflation floor**: At redemption, the Treasury pays `max($1,000 original par, CPI-adjusted principal)`. Original par is protected at maturity, though secondary buyers who pay above `$1,000` for already-accrued inflation can still lose part of that accrued premium if sustained deflation occurs before maturity.

Individual investors can buy TIPS fee-free at scheduled Treasury auctions or continuously through major retail brokerage bond desks. New auctions and reopenings run regularly for `5-Year` (Apr/Jun/Oct/Dec), `10-Year` (Jan/Mar/May/Jul/Sep/Nov), and `30-Year` (Feb/Aug) maturities.

At Treasury auctions, non-competitive retail bids automatically receive the single Dutch-auction clearing yield, typically within `1–5 bps` (`0.01%–0.05%`) of prevailing FRED constant-maturity quotes. Buying specific maturities on secondary brokerage desks carries tight spreads near `1–2 bps` in yield. That makes assembling exact ladder rungs straightforward without waiting for auction dates.

---

## 6. Individual Bonds vs. TIPS Funds & "Phantom Income" Taxes

How and where you hold TIPS decides whether the ladder math actually works in real life.

First, **constant-duration TIPS ETFs never mature**. A TIPS fund continuously sells aging bonds and buys newer issues to hold its target duration (`~2.5` years on short-term TIPS ETF `VTIP`; `~6.5–7.0` years on broad funds).

Whenever real yields rise `1.0%`, a 7-year duration fund drops roughly `7%` in market price—right when you may need cash for living expenses. Individual bonds held to maturity ignore interim price swings because the Treasury redeems full CPI-adjusted par on schedule.

Second, **TIPS create "phantom income" inside taxable brokerage accounts**. Both semiannual cash coupons and upward annual CPI principal adjustments are exempt from state and local taxes, yet the IRS taxes both as ordinary federal income each year (`Form 1099-OID`).

Suppose you hold `$100,000` of TIPS in a taxable account during a year with `3.5%` inflation. Your principal adjusts up to `$103,500`, paying `$0` extra cash today because that `$3,500` stays locked inside the bond until maturity. Come April, you still owe federal ordinary income tax on that `$3,500` out of pocket.

| Design Choice | How It Works | Planning Consequence |
| :--- | :--- | :--- |
| **Individual TIPS Held to Maturity** | Fixed coupon on CPI-adjusted principal with a maturity deflation floor (`max($1,000, adjusted par)`). Bought fee-free at auction (`~1–5 bps` of quotes) or on brokerage desks (`~1–2 bps` spread). | Locks in contractual real cash flows to maturity regardless of interim rate swings. |
| **Constant-Duration TIPS Funds** | Continuously sells aging bonds to hold target duration (`~2.5 yrs` on `VTIP`, `~6.5–7.0 yrs` on broad funds). | Never matures; rising real yields reduce share prices when selling for cash. |
| **Traditional IRA / 401(k) or Roth IRA** | Shelters coupons and annual CPI principal adjustments from current-year federal tax. | Eliminates annual phantom-income cash drag; Traditional defers tax to withdrawal, while Roth grows and distributes tax-free. |
| **Taxable Brokerage Account** | IRS taxes cash coupons and CPI principal adjustments as ordinary federal income (`Form 1099-OID`), exempt from state/local tax. | Triggers out-of-pocket federal tax bills in higher-inflation years before principal matures. |

You can test how fixed-income floors, withdrawal rates, and household tax brackets interact across your retirement timeline on the **Projections** tab. Review specific account-placement and bond-tax rules with a qualified CPA or fiduciary advisor before acting. This guide illustrates historical data and mathematical trade-offs and is not financial or tax advice.
