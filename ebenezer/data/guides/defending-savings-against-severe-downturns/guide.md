## Key Takeaways

* **Maximum drawdowns drop by more than half across 127 stock ETFs**: Multi-Moving Average (MMA) cut median peak-to-trough loss from `−53.40%` (Buy & Hold) to `−23.97%`. It also beat 50/200-Day Moving Average (`MA`) (`−26.28%`) and Single Moving Average (`SMA`) (`−31.95%`).
* **Risk-adjusted efficiency rises despite lower median [Compound Annual Growth Rate (CAGR)](/guides/average-return-its-not-what-you-think/#portfolio-balances-multiply-geometrically)**: Trend defense cost `1.67` percentage points of median annual return (`8.93%` MMA vs. `10.60%` Buy & Hold). Avoiding `−50%+` crashes still lifted the median Sharpe ratio from `0.49` to `0.62`.
* **Three-band ensembles smooth binary switches**: Rather than flipping `100%` in or out on one moving average, `MMA` splits each sleeve into three speed bands (`~3m`, `~6m`, `~1y`). Exposure steps cleanly across `100%`, `67%`, `33%`, and `0%`.
* **Longer investing windows avoid unnecessary turnover**: Switching from Investing style to Fast Trading tripled median turnover (`2.60` to `8.40` trades/yr) and cut CAGR from `8.93%` to `7.24%`. It delivered the same `0.62` Sharpe ratio for only a small drawdown edge (`−22.39%` vs. `−23.97%`).

---

## 1. Why Buy-and-Hold Alone Leaves Retirees Exposed

For younger savers adding paycheck money every month, riding out a `50%` stock market drop is painful yet recoverable. Once you retire and pull fixed living expenses out of your portfolio, the math turns unforgiving.

Selling shares during a `50%+` crash—like the `2000–2002` Dot-Com bust, the `2007–2009` credit crisis, or Japan's 30-year post-1989 decline—permanently empties share counts before markets recover. Trend following addresses that sequence risk with one narrow goal:

* **Trend following does not try to forecast market tops or beat stock indexes in bull markets; its job is to cap severe losses when sustained downtrends develop.**

People often confuse trend following with market timing. Market timing tries to guess economic turns in advance; trend rules react mechanically to prices already on the screen.

A sleeve stays invested while its trend beats 3-month U.S. Treasury bills and rotates into Treasury bills when that trend breaks. Academic studies across a century of markets (such as Hurst, Ooi, and Pedersen, 2015) document this same downside-buffering pattern.

---

## 2. How Ebenezer Money's Three Trend Rules Work

Every backtest in Ebenezer Money executes at **Next-Day Open (`t + 1`)** prices with `5` basis points (`bps`) (`0.05%`) slippage. Signals are read at day `t − 1`'s close and traded at day `t`'s open so zero look-ahead bias enters:

1. **50/200-Day Moving Average (`MA`)**: Compares the 50-day moving average against the 200-day moving average (`Golden Cross` / `Death Cross`). It adds a `15%` trailing stop-loss and holds `100%` invested or `0%` cash.
2. **Single Moving Average (`SMA`)**: Compares the fund's smoothed 250-trading-day annualized return against the 250-day 3-month Treasury bill yield plus a trailing stop-loss. When the fund trails T-bills on trend, the sleeve sweeps `100%` into Treasury interest.
3. **Multi-Moving Average (`MMA`)**: Runs a 3-band ensemble across fast (`63d–69d`), medium (`118d–128d`), and slow (`242d–278d`) excess returns over 3-month Treasury yields with per-band stops. Exposure steps cleanly across `0%`, `33%`, `67%`, or `100%`.

### Quick-Buy & Trailing Stops Fix Moving-Average Lag

Standard moving averages react slowly to sudden crashes and sharp V-shaped rebounds. Each excess-return band pairs its trend line with two automatic guardrails:

* **Trailing Stop-Loss**: Exits immediately if price drops past its asset-class threshold before the slower moving average crosses down.
* **Quick-Buy Recovery**: Re-enters after `7` consecutive higher daily closes, protected by a tight `5%` stop until the main trend line confirms.

In plain English, the full rulebook has just three parts: follow the trend, step back in during steady rebounds, and exit fast vertical drops.

Ebenezer Money also tests two lookback speeds: a longer-horizon **Investing Style** (built to limit turnover) and a shorter **Fast Trading Style** (built to react quicker at higher trade counts). All backtests below exclude capital gains taxes to isolate pure downside mechanics; see the Capital Gains Tax guide for taxable brokerage impacts.

---

## 3. A Concrete Example: `$10,000` in `QQQ` Across Multiple Crashes

Before looking across 127 funds, start with one vivid case study: the Nasdaq 100 ETF (`QQQ`). The chart below plots `$10,000` growing (vertical axis, log scale) from March 1, 2001 through December 9, 2026 (horizontal axis). It compares `Buy & Hold` against `50/200-Day MA`, `SMA`, and `MMA`.

{{chart:qqq_cumulative_growth}}

`Buy & Hold (QQQ)` dropped all the way to **`$4,250`** during the Dot-Com wreck (a **−60.71%** peak-to-trough decline) before recovering to **`$164,529`** (`11.48%` CAGR, `0.45` Sharpe). Stepping into 3-month T-bills during 2001–2002, 2008, and 2022 let **`MMA`** cap its worst loss at **−23.28%** and reach **`$241,034`** (`13.14%` CAGR, `0.80` Sharpe, `77.5%` exposure).

**`Single Moving Average (SMA)`** finished at **`$230,859`** (`−29.33%` max drawdown), and **`50/200-Day MA`** reached **`$204,816`** (`−23.08%` max drawdown).

Treat higher ending wealth on a volatile growth fund like `QQQ` as an exception rather than the rule. Across a broad set of stock funds, trend defense usually trades a modest slice of bull-market CAGR in exchange for far shallower crashes.

---

## 4. Empirical Results Across 127 Stock ETFs

To test downside defense beyond one index, I backtested all **`127`** stock ETFs in Ebenezer Money's universe through December 9, 2026. The set spans U.S. broad-market, value, growth, small-cap, dividend, sector, and international funds over each fund's full post-warmup history.

I evaluated every strategy on three core yardsticks: **Maximum Drawdown** (worst peak-to-trough loss), **CAGR** (annualized compound return), and **Sharpe Ratio** (excess return per unit of volatility).

### 4.1 Maximum Drawdown: Cutting Bear-Market Losses in Half

The boxplot below places all five rules on the horizontal axis (`Buy & Hold`, `SMA`, `50/200-Day MA`, Investing `MMA`, and Fast Trading `MMA`). The vertical axis plots each ETF's worst peak-to-trough drawdown (higher, less-negative values mean better protection).

{{chart:stock_etf_max_drawdown_boxplot}}

`Buy & Hold` sits near the bottom with a **−53.40%** median drawdown and a **−61.18%** worst quartile (`25th` percentile; one fund fell **−90.46%**). Every trend rule pulls the entire distribution sharply upward. `SMA` lifts the median to **−31.95%** (`−38.56%` worst quartile), `50/200-Day MA` reaches **−26.28%** (`−33.47%`), Investing `MMA` reaches **−23.97%** (`−29.31%`), and Fast Trading `MMA` reaches **−22.39%** (`−28.98%`).

Scaling exposure in thirds through Investing `MMA` cuts typical bear-market losses by more than half and removes over 31 percentage points from worst-quartile tail crashes.

### 4.2 Annualized Return (CAGR): The Cost of Insurance

Cutting crashes in half only helps if a portfolio still compounds fast enough to support retirement. The next boxplot compares annualized compound growth rates (vertical axis, % CAGR) across those exact same `127` stock ETFs for all five strategies (horizontal axis).

{{chart:stock_etf_cagr_boxplot}}

`Buy & Hold` leads on raw compounding at a **10.60%** median CAGR (middle 50% spanning `8.83%` to `13.14%`). Investing `MMA` retains **8.93%** (`6.47%` to `10.61%`), edging out `SMA` (**8.79%**) and sitting well above slower `50/200-Day MA` (**7.46%**). Fast Trading `MMA` sits lowest at **7.24%** because short moving averages trigger frequent false exits on routine pullbacks.

Trend rules behave like insurance: Investing `MMA` gives up roughly **1.67 percentage points** of median annual growth to avoid `−50%+` declines. Fast Trading `MMA` triples turnover (**8.40** vs. **2.60** trades/yr) and sacrifices **1.69** extra points of CAGR (`7.24%` vs. `8.93%`). That extra churn buys only a `1.58`-point drawdown edge (`−22.39%` vs. `−23.97%`).

### 4.3 Sharpe Ratio: Risk-Adjusted Efficiency Across the Universe

Next, weigh that `1.67%` return cost directly against the `29.43`-point drawdown reduction. The third boxplot compares annualized Sharpe ratios (vertical axis) across all `127` ETFs for all five rules (horizontal axis).

{{chart:stock_etf_sharpe_boxplot}}

`Buy & Hold` anchors at a **0.49** median Sharpe ratio (middle 50% spanning `0.39` to `0.60`). Binary rules nudge upward—`50/200-Day MA` at **0.50** and `SMA` at **0.52**—while three-band Investing **`MMA`** lifts the entire box cleanly to a **0.62** median (`0.44` to `0.76` middle 50%). Fast Trading `MMA` matches that **0.62** median, yet requires more than triple the annual trading volume to get there.

| Strategy (`127` Stock ETFs) | Median Max Drawdown | Worst-Quartile (`25th %ile`) Drawdown | Median CAGR | Median Sharpe Ratio | Median Time in Market | Median Trades / Yr |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Buy & Hold** | `−53.40%` | `−61.18%` | `10.60%` | `0.49` | `100.0%` | `0.00` |
| **Single Moving Average (`SMA`)** | `−31.95%` | `−38.56%` | `8.79%` | `0.52` | `83.2%` | `0.70` |
| **50/200-Day Moving Average (`MA`)** | `−26.28%` | `−33.47%` | `7.46%` | `0.50` | `76.5%` | `0.70` |
| **Multi-Moving Average (`MMA`, Investing)** | **−23.97%** | **−29.31%** | `8.93%` | **0.62** | `77.2%` | `2.60` |
| **Multi-Moving Average (`MMA`, Fast Trading)** | `−22.39%` | `−28.98%` | `7.24%` | `0.62` | `66.3%` | `8.40` |

Three-band `MMA` removes far more downside volatility than it gives up in compounding—and the longer-horizon Investing parameters deliver that gain without Fast Trading's churn. That is why Ebenezer Money uses the Investing parameter set on the **Portfolios** tab.

---

## 5. Visualizing Defensive Cash Windows in Action

Boxplots summarize results across 127 funds, while a price chart shows what living through rules-based exits looks like day to day. The chart below plots `QQQ`'s log adjusted price (vertical axis) from March 2001 through December 2026 (horizontal axis). Twenty red-shaded bands mark every interval when **Single Moving Average (`SMA`)** swept into 3-month Treasury bills.

{{chart:qqq_sma_defensive_cash_windows}}

The widest red cash blocks cover the exact slides that devastate retirees: the 2001–2002 Dot-Com plunge (down toward `$16.89`), the 2008–2009 credit crash, and the 2022 rate-hike bear market. Between those major downturns, narrow red bands mark brief defensive exits during mid-cycle pullbacks before `SMA` re-entered sustained bull trends climbing toward `$653.69` (peaking at `$759.66`).

Seeing both wide and narrow bands makes the behavioral deal clear. You avoid sitting through multi-quarter collapses, in exchange for stepping aside briefly during occasional false alarms.

---

## 6. Asset-Class Fit & Account Placement

Trend rules do not behave uniformly across every type of security:

| Asset Category | Typical Trend Behavior | Suitability Summary |
| :--- | :--- | :--- |
| **Bond ETFs** | Interest-rate cycles persist across multi-year stretches with lower daily noise than stocks. | **Strong fit**: Trend filters help protect fixed-income sleeves during prolonged rate-hike selloffs like `2022`. |
| **Diversified Stock ETFs** (`127` tested) | Index breadth smooths single-company earnings shocks while preserving broad bull and bear cycles (`−53.40%` → `−23.97%` median max drawdown; `0.49` → `0.62` Sharpe). | **Strong fit**: Well suited to rules-based downside defense across broad U.S., factor, and international funds. |
| **Individual Stocks** | Single-company earnings surprises and overnight price gaps trigger frequent stop-outs and late re-entries. | **Weak fit**: Overnight gap risk often creates choppy exits that undercut moving-average signals. |
| **Commodities, Gold & Currencies** | Precious-metal and currency cycles can sustain long directional runs, while cyclical commodities often chop sideways. | **Mixed**: Works better in sustained directional cycles than inside range-bound commodity swings. |

`SMA` and `MMA` generate periodic switches (roughly `0.70` to `2.60` median trades/yr per stock ETF sleeve). Running active trend rules inside Traditional IRAs, 401(k)s, or Roth accounts avoids realizing taxable capital gains in brokerage accounts.

On the **Portfolios** tab, you can assign `Buy & Hold`, `50/200-Day MA`, `SMA`, or `MMA` independently to each sleeve in your portfolio. This guide illustrates historical backtests and is not financial advice.
