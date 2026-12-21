## Key Takeaways

* **Arithmetic return averages overstate real portfolio growth**: An asset that drops 50% in Year 1 and gains 100% in Year 2 posts a **+25.0%/year** simple average. Yet a $100 stake ends right back at **$100** (0.0% growth).
* **Compound Annual Growth Rate (CAGR) measures what your balance actually earns**: Calculated as `(End ÷ Start)^(1 / Years) - 1`, CAGR gives the exact constant annual rate linking starting and ending capital.
* **Volatility drag follows `g ≈ μ - σ² / 2`**: Here `g` is expected geometric CAGR, `μ` is arithmetic mean return, and `σ` is annual volatility. For 100% stocks (`μ = 7.0%`, `σ = 17.0%`), variance deducts roughly **1.45%/year**, pulling 10,000 simulated 30-year paths to a **5.65%** mean CAGR (**5.71%** median).
* **Ignoring volatility inflates 30-year forecasts by $695,500**: Compounding $300,000 at a flat zero-volatility 7.0% reaches **$2,283,677**, whereas the volatile `σ = 17.0%` median ends at **$1,588,176**.

## Why Simple Return Averages Mislead Investors

When I review portfolio projections, one of the most common mistakes I catch is relying on simple arithmetic return averages. Adding up annual percentage returns and dividing by the number of years feels natural, yet it systematically overstates how fast real money grows.

The **arithmetic average return** (written as `μ`) treats every year's percentage change as if your starting dollar balance stayed identical each January:

> **Arithmetic Mean (`μ`) = (r₁ + r₂ + … + rₙ) ÷ n**

Watch what happens in a simple two-year test starting with **$100**:

1. **Year 1**: Your investment drops from $100 to $50. Your return is `($50 - $100) ÷ $100 = -50%`.
2. **Year 2**: The investment rebounds from $50 back to $100. Your return is `($100 - $50) ÷ $50 = +100%`.

Plug those two years into the arithmetic average and you get `(-50% + 100%) ÷ 2 = +25.0%` per year. Yet you started with $100 and ended with $100. **Your actual profit is $0.**

Why does a +25% average return produce zero gain? Because losses shrink the dollar base on which future gains compound. Losing 50% cuts your stake in half, so you need a full 100% rebound on the smaller $50 balance just to climb back to even.

## Portfolio Balances Multiply Geometrically

Real money does not add percentage returns from year to year—it multiplies **period wealth factors**. For any period return `r` (written as a decimal), the wealth factor is `1 + r`:

* A **-50% loss** (`r = -0.50`) gives a wealth factor of `1 - 0.50 = 0.50`.
* A **+100% gain** (`r = +1.00`) gives a wealth factor of `1 + 1.00 = 2.00`.

Multiplying both factors together gives the true two-year outcome: `0.50 × 2.00 = 1.00`, meaning your $100 finishes at `$100 × 1.00 = $100`. Over `n` years, cumulative growth equals `(1 + r₁) × (1 + r₂) × … × (1 + rₙ)`.

To express multi-year geometric compounding as a single annual rate, use **Compound Annual Growth Rate (CAGR)**:

> **CAGR = (End Value ÷ Start Value)^(1 / Years) - 1**

Suppose I buy a stock index fund for **$100** and sell it 10 years later for **$280**. My realized CAGR is `(280 ÷ 100)^(1 / 10) - 1 = 0.10845`, or **10.84%** per year. Reversing the math confirms the exact ending multiple: `(1 + 0.10845)¹⁰ = 2.80`, turning $100 into $280.

## The Volatility Drag Formula: `g ≈ μ - σ² / 2`

A classic mathematical approximation connects expected geometric growth (`g`) to arithmetic mean return (`μ`) and annual return volatility (`σ`, standard deviation):

> **g ≈ μ - σ² / 2**

The subtracted term `σ² / 2` is **volatility drag**—the annualized compounding rate lost purely because returns bounce up and down. Because `σ` is squared, doubling volatility quadruples the compounding drag.

Working through two familiar portfolio proxies shows the math directly:

1. **100% Stocks (S&P 500 Proxy)**: With `μ = 7.00%` (`0.07`) and `σ = 17.00%` (`0.17`), volatility drag is `0.17² ÷ 2 = 0.0289 ÷ 2 = 0.01445`, or **1.45%/year**. Subtracting that from 7.00% yields an expected geometric CAGR of **5.55%**.
2. **60/40 Stocks & Bonds**: With `μ = 5.50%` (`0.055`) and `σ = 12.00%` (`0.12`), volatility drag is `0.12² ÷ 2 = 0.0144 ÷ 2 = 0.0072`, or **0.72%/year**. Subtracting that from 5.50% yields an expected geometric CAGR of **4.78%**.

| Portfolio Allocation Proxy | Arithmetic Mean (`μ`) | Annual Volatility (`σ`) | Volatility Drag (`σ² / 2`) | Expected Geometric `g` |
| :--- | :--- | :--- | :--- | :--- |
| **100% Stocks (S&P 500 Proxy)** | 7.00% | 17.00% | 1.45% (`0.17² ÷ 2`) | **5.55%** |
| **60/40 Stocks & Bonds** | 5.50% | 12.00% | 0.72% (`0.12² ÷ 2`) | **4.78%** |
| **Zero-Volatility Spreadsheet** | 7.00% | 0.00% | 0.00% | **7.00%** |

That table carries a practical implication. Because variance deducts directly from compounding, a smoother portfolio with lower volatility narrows the gap between its average annual return and its true geometric growth rate. You can test how bond diversification or [Single Moving Average (SMA)](/guides/defending-savings-against-severe-downturns/#2-how-ebenezer-moneys-three-trend-rules-work) and [Multi-Moving Average (MMA)](/guides/defending-savings-against-severe-downturns/#2-how-ebenezer-moneys-three-trend-rules-work) trend rules—which rotate into short-term Treasury bills during sustained downtrends—affect both volatility and realized CAGR on the **Portfolios** tab.

## Testing `g ≈ μ - σ² / 2` Across 10,000 Simulated 30-Year Paths

To verify the formula numerically rather than taking it on faith, I simulated **10,000 independent 30-year market sequences**. Each year draws a return from a normal distribution with arithmetic mean `μ = 7.0%` and volatility `σ = 17.0%` (near the 18.5% historical real volatility of the S&P 500).

The histogram below plots each path's realized 30-year geometric CAGR (horizontal axis) against the number of simulated paths landing in each bin (vertical axis). Two vertical reference lines mark the **Arithmetic Mean Return (7.00%)** and the **Median Geometric CAGR (5.71%)**.

{{chart:cagr_distribution_histogram}}

The entire bell-shaped distribution sits visibly shifted to the left of the 7.00% arithmetic mean line:

* **Realized Arithmetic Mean (`μ`)**: **7.00%** across all 300,000 simulated return-years
* **Realized Mean 30-Year CAGR**: **5.65%** (a **1.35%/year** realized volatility drag, matching the `σ² / 2` approximation closely)
* **Realized Median 30-Year CAGR**: **5.71%**
* **5th to 95th Percentile CAGR Span**: **0.35%** to **10.93%**
* **Full 10,000-Path Extremes**: **-6.00%** minimum to **18.77%** maximum

Even when every single path draws from a 7.00% expected annual return, half of all 30-year investors earn **5.71% or less** in actual compounded growth. Roughly one in twenty paths earns **0.35% or less** over three full decades.

## Why Volatile Monte Carlo Medians Trail Flat Spreadsheets

Investors often run a Monte Carlo simulator at 7.0% expected return and 17.0% volatility, then compare the median balance against a flat spreadsheet formula. Seeing a much lower median can look like a bug or a hidden fee.

To show exactly what happens, I applied those same 10,000 simulated return paths to a **$300,000** starting portfolio held for 30 years. The chart below plots years invested (horizontal axis) against real portfolio balance on a logarithmic vertical axis. It compares the dashed **Naive Zero-Volatility 7.0% Curve** against the **Volatile Median (`σ = 17%`)** and its percentile bands.

{{chart:volatility_drag_compounding_gap}}

The gap opens steadily from Year 1 and reaches **$695,500** by Year 30:

* **Naive Zero-Volatility 7.0% Curve (`σ = 0%`)**: **$2,283,677** (`$300,000 × 1.07³⁰`)
* **Volatile Median (`σ = 17%`, 50th Percentile)**: **$1,588,176** (close to the `$300,000 × 1.0555³⁰ = $1,516,591` formula estimate)
* **25th to 75th Percentile Band**: **$837,453** to **$2,817,089**
* **10th to 90th Percentile Band**: **$467,350** to **$4,876,654**

You can verify the math directly in any simulator: set annual volatility (`σ`) to **0.0%**. Removing year-to-year variance collapses the median path straight onto the exact spreadsheet formula (`$300,000 × 1.07³⁰ = $2,283,677`) down to the penny.

That proves the $695,500 gap is neither a fee nor a calculation bug—it is pure `σ² / 2` volatility drag compounding across 30 years. Building retirement savings and withdrawal projections around geometric CAGR (`g`) rather than simple arithmetic averages keeps your plan grounded in what volatile portfolios actually deliver.
