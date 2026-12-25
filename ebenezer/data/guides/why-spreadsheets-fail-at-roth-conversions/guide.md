## Key Takeaways

* **Row-by-row spreadsheets and fixed-bracket sweeps leave $794,000 to $1,011,000 on the table**: Across a 35-year retirement starting at age 60, working backward from age 95 finishes at **$4,722,655** in after-tax estate value versus **$3,711,752** with $0 early conversions and **$3,784,948** under a single-bracket gross-estate sweep.
* **Testing one fixed tax bracket for every year misses real retirement phases**: A planner that picks one constant ceiling to maximize raw gross balances chooses the tiny 10% bracket ($57,000), leaves $1,949,614 in a pre-tax IRA, and triggers $46,102 in Medicare Income-Related Monthly Adjustment Amount (IRMAA) surcharges.
* **Paying fewer total tax dollars can still leave you poorer**: Filling the 22% bracket every year cuts cumulative tax and healthcare bills to $792,678, yet forfeits $109,901 in pre-65 Affordable Care Act (ACA) credits and finishes **$794,492** behind the backward model.
* **Use conversion models to pick your annual bracket target, then finalize dollars each December**: Grid spacing shifts exact dollar estimates near sharp tax cliffs, so treat model output as a target bracket ceiling verified against actual year-to-date income.

## Why Retirement Withdrawals Break Spreadsheet Logic

When I first built a retirement withdrawal simulator, I expected a clean set of tax formulas. You have taxable brokerage money, pre-tax Traditional IRAs, and tax-free Roth IRAs. You want to cover living expenses while keeping lifetime taxes low.

Two weeks of coding proved otherwise. Saving during your working years is simple: spend less than you earn, invest the difference, and let compound growth run forward.

Retirement withdrawals are path-dependent. One Roth conversion at age 60 ripples forward for decades. It changes your federal and state brackets today, your Affordable Care Act (ACA) health credits tomorrow, your Medicare premiums two years later, and your Required Minimum Distributions (RMDs) at age 75.

Custom spreadsheets and single-bracket sweep planners run into four walls when modeling multi-decade Roth conversions.

### 1. Spreadsheets Only Calculate Forward (Top to Bottom)

In Excel or Google Sheets, Row 2 depends on Row 1, and Row 3 depends on Row 2. Most spreadsheet builders model Roth conversions with a single-year rule:

```text
Conversion = MIN(IRA_Balance, Bracket_Ceiling - Other_Income)
```

That formula is greedy. It solves the current row in isolation with zero visibility into age 75. It cannot look backward from future RMD brackets or Medicare surcharges to decide what makes sense at age 60.

### 2. The 5-Step ACA Circular Reference Loop

Before age 65, health insurance is often an early retiree's largest fixed expense. Under the ACA, Premium Tax Credits tie your net health bill directly to Modified Adjusted Gross Income (MAGI), creating a five-step feedback loop:

1. Your annual spending sets how much cash you must pull from your accounts.
2. Which account you pull from sets your Modified Adjusted Gross Income (MAGI).
3. Your MAGI sets your ACA Premium Tax Credit.
4. Your tax credit sets your out-of-pocket health insurance premium.
5. Your insurance premium changes your total spending for the year.

Wire those five cells together in a spreadsheet and you get a `#REF!` circular dependency error. Macros or iterative solver flags can patch a single year, yet they break easily when tax brackets and subsidies jump at sharp cliffs.

### 3. Single-Bracket Sweeps and the Gross-Estate Blind Spot

Many automated retirement planners improve on spreadsheets by testing each federal tax bracket (`0%`, `10%`, `12%`, `22%`, `24%`) one at a time. Each test applies **one fixed bracket ceiling** across every pre-RMD year, then picks the winner with the highest gross ending balance (`Traditional + Roth + Taxable`).

That scoring rule has a quiet flaw. It treats a pre-tax Traditional IRA dollar as equal to a tax-free Roth dollar, assigning $0 to the taxes your heirs will owe under the 10-year inherited IRA rules. Because paying conversion tax today lowers raw gross dollars, a gross-estate sweep rejects productive post-65 conversions and locks into a tiny 10% ceiling.

### 4. Exhaustive Forward Search Explodes

Why not test every possible conversion amount across every year? Even checking just 20 candidate conversion sizes per year across a 35-year retirement branches into `20³⁵` combinations—more than `10⁴⁵` paths. No computer can brute-force that tree forward from age 60.

| Modeling Approach | Planning Horizon | Compute Time | Main Strength and Limitation |
| :--- | :--- | :--- | :--- |
| **1. Taxable-First Spreadsheet** | 1 Year ($0 Conversions) | `< 5 ms` | Captures early ACA subsidies while cash lasts, then hits steep age-75 RMD and IRMAA bills. |
| **2. Uniform Bracket-Sweep Planner** | One Fixed Ceiling (Gross Balance Goal) | `< 50 ms` | Tests one constant federal bracket across all pre-RMD years; ignores heir taxes and locks into 10%. |
| **3. Greedy 1-Year Bracket Fill** | 1 Year (Fixed 22% Ceiling) | `< 5 ms` | Wipes out future RMDs, yet blows past pre-65 ACA and Medicare IRMAA cliffs every year. |
| **4. Two-Stage Bellman Dynamic Programming (DP) Model** | Full Lifetime (Backward + Forward) | `~5–6 s` | Works backward from age 95 across life phases, then refines cliff edges down to the dollar. |

## Head-to-Head Simulation Across ACA, IRMAA, and RMD Ages

To compare all four methods on identical math, I modeled a fictional Colorado married couple retiring at age 60 and planning through age 95. I chose age 60 specifically because it spans every major U.S. tax cliff in sequence: five years of pre-Medicare ACA subsidies (ages 60–64), Medicare's 2-year IRMAA income lookback starting at age 63, Social Security at age 67, and forced RMDs at age 75.

The couple starts with **$2,150,000** in investable assets: **$1,800,000** in a Traditional IRA, **$350,000** in a taxable brokerage account (75% cost basis), and **$0** in Roth. They spend **$105,000/year** in real terms and earn a constant **5.0% real return** with **3.0% inflation** on unindexed federal thresholds. Combined Social Security pays **$72,000/year** starting at age 67, pre-65 benchmark ACA premiums run **$28,000/year** ($14,000 per spouse), Colorado taxes income at **4.4%**, and heirs face a **24%** tax rate on inherited pre-tax balances.

The chart below plots annual MAGI (vertical axis) from age 60 to age 95 (horizontal axis) across all four strategies. Two dotted reference lines mark the **$86,560** ACA 400% Federal Poverty Level (FPL) cliff and the **$218,000** Medicare IRMAA Tier 1 cliff.

{{chart:magi_across_aca_irmaa_rmd_cliffs}}

Each strategy reacts differently to those three retirement milestones:

* **Taxable-First Spreadsheet ($0 early conversions)**: Spends down the $350,000 taxable cushion first, keeping income low enough to collect **$98,841** in pre-65 ACA credits. Once untouched Traditional dollars compound at a 5% real return until age 75, forced RMDs peak at **$213,761/year** and push MAGI to **$355,281**. That surge crosses both IRMAA Tier 1 ($218,000) and Tier 2 ($274,000), adding **$46,102** in lifetime Medicare surcharges.
* **Uniform Bracket-Sweep Planner (Gross Estate Goal)**: Tests every federal bracket ceiling from 0% upward across ages 60–74 and selects the **10% bracket ($57,000 gross ceiling)** to maximize raw ending dollars. It captures **$112,380** in ACA credits and converts just **$91,067** total. That choice leaves **$1,949,614** in the Traditional IRA at age 95, pushes peak RMDs to **$217,227** (peak MAGI **$360,571**), triggers **$46,102** in IRMAA, and finishes with **$0** in Roth.
* **Greedy 1-Year Spreadsheet (fill 22% bracket)**: Locks MAGI at **$243,600** (the top of the 22% married bracket) every pre-RMD year. That line runs straight above both the $86,560 ACA cliff and the $218,000 IRMAA cliff, collecting **$0** in ACA subsidies and paying **$18,374** in Medicare surcharges.
* **Two-Stage Bellman DP Model**: Works backward from age 95 so target income shifts cleanly across every phase:
    1. **Ages 60–62 (400% FPL boundary)**: Converts $43,811 to $47,695 per year while parking MAGI at **$86,558** ($2 below the $86,560 cliff), capturing **$19,379/year** in ACA credits.
    2. **Ages 63–64 (Silver Cost-Sharing Reduction (CSR) band and Medicare lookback)**: Drops MAGI to **$42,318** at age 63 and **$33,930** at age 64. That captures **$25,298** and **$26,467** in low-deductible ACA credits (**$109,901** total pre-65) while keeping age-63 and age-64 tax returns clean for Medicare's 2-year lookback at ages 65 and 66.
    3. **Ages 65–74 (Medicare pre-RMD window)**: Once ACA coverage ends at age 65, conversions ramp up to **$217,998** of MAGI ($2 below IRMAA Tier 1), converting $76,098 to $156,798 per year with **$0** in lifetime IRMAA surcharges.
    4. **Age 75+ (RMD window)**: After shifting **$2,887,707** into tax-free Roth accounts, peak forced RMDs fall **71.2%**, from $213,761 down to **$61,591**.

Adapting your target bracket to each phase—instead of using one rule for 15 straight years—captures six-figure healthcare subsidies early and still clears out the future RMD tax spike.

## Two Counter-Intuitive Lessons From the Numbers

### 1. Paying Less Cumulative Tax Can Leave You Poorer

Most retirees assume the best conversion plan is the one with the smallest lifetime tax bill. To test that intuition, the next chart adds up cumulative federal taxes, Colorado state taxes, and net out-of-pocket healthcare costs (vertical axis) from age 60 through age 95 (horizontal axis).

{{chart:cumulative_tax_and_healthcare_outlays}}

The curve at the very bottom belongs to the **Greedy 22%-Fill** spreadsheet, which pays **$792,678** in cumulative tax and healthcare bills. The **Two-Stage Bellman DP Model** finishes higher in raw outlays at **$991,831**, while **Uniform Bracket-Sweep** reaches **$1,253,238** and **Taxable-First** reaches **$1,261,698**.

At first glance, paying **$199,153** more in cumulative bills than the Greedy 22% rule looks like a loss. In reality, the backward model finishes **$794,492 richer** in after-tax wealth.

Why? Holding MAGI below 400% FPL from ages 60 to 64 kept **$109,901** of ACA subsidies inside the portfolio instead of sending that cash to an insurer. Those preserved dollars compounded at a 5% real return for decades, allowing the backward model to convert **$2,887,707** of grown Traditional balances instead of **$2,389,878**. Minimizing raw, undiscounted tax bills is the wrong target; maximizing after-tax wealth is what funds retirement.

### 2. +$1,010,903 (+27.2%) Over $0 Conversions and +$937,707 (+24.8%) Over Gross-Estate Sweeps

To measure true spendable and inheritable wealth, the final chart tracks net after-tax estate value (vertical axis, log scale) from age 60 through age 95 (horizontal axis). Remaining Traditional IRA dollars are taxed across progressive 10-year SECURE 2.0 federal brackets starting at the couple's 24% base heir rate (climbing into the 32% and 35% brackets on large un-converted balances), appreciated Taxable shares receive an IRC §1014 basis step-up at death, and Roth dollars receive 10 years of tax-free post-death compounding.

{{chart:after_tax_wealth_trajectories}}

All four curves sit tightly clustered through the early 60s before pulling apart in the couple's 70s and 80s. The **Two-Stage Bellman DP Model** climbs steadily to **$4,722,655** at age 95. That finishes **$1,010,903 (+27.2%)** ahead of Taxable-First (**$3,711,752**), **$937,707 (+24.8%)** ahead of Uniform Bracket-Sweep (**$3,784,948**), and **$794,492 (+20.2%)** ahead of Greedy 22% Fill (**$3,928,163**).

| Strategy | Pre-65 ACA Subsidies | Lifetime IRMAA Surcharges | Peak Forced RMD | Age-95 Roth Balance | Age-95 Net After-Tax Value |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Taxable-First ($0 Conversions)** | $98,841 | $46,102 | $213,761 | $0 | $3,711,752 |
| **Uniform Bracket-Sweep (Gross Estate Goal)** | $112,380 | $46,102 | $217,227 | $0 | $3,784,948 |
| **Greedy 1-Year (22% Bracket Fill)** | $0 | $18,374 | $0 | $3,501,628 | $3,928,163 |
| **Two-Stage Bellman DP Model** | **$109,901** | **$0** | **$61,591** | **$4,209,852** | **$4,722,655** |

Both passive approaches—skipping conversions entirely or locking into a single 10% bracket ceiling—leave roughly $938,000 to $1,011,000 behind once 10-year inherited IRA distributions push heirs into higher brackets. Even an aggressive 22% fill sacrifices nearly $794,500 by ignoring pre-65 ACA healthcare cliffs and Medicare's 2-year lookback.

## Choosing Your Modeling Objective: You vs. Heirs vs. 100% Roth

Working backward from age 95 requires one value judgment: what is an unspent dollar worth on the final day of your plan? On the **Projections** tab (and in **Settings → Tax & Estate Planning**), you can switch **Modeling objective** across three options.

I ran this exact Colorado couple across all three objectives—and also tested a lower 12% base heir tax rate—to show how your goal changes conversion volume:

* **1. Your Lifetime Portfolio (ignore heir taxes)**: Solves for **Ending Spendable Value (During Your Lifetime)** (`Taxable + Roth + Traditional × (1 − your retirement effective tax rate)`), discounting unspent pre-tax balances by the couple's own **16.1%** baseline retirement effective tax rate with `1.0×` Roth (no 10-year post-death Roth bonus, death basis step-up, or estate tax). Working backward from age 95 converts **$1,968,279** across low-bracket post-ACA years to shrink RMDs and IRMAA, finishing at **$4,272,544** in Ending Spendable Value (**$320,868** ahead of $0 conversions' $3,951,676 and **$241,804** ahead of the Uniform Bracket-Sweep Planner's $4,030,740), or $4,403,484 gross split across $811,564 Traditional, $3,219,106 Roth, and $372,814 Taxable.
* **2. After-Tax Wealth to Heirs (default)**: Weighs your conversion tax rate today against progressive 10-year SECURE 2.0 federal heir brackets starting at your configured **Heir tax rate**, 10 years of tax-free Roth growth after death, and IRC §1014 basis step-up on appreciated Taxable shares. At a 24% base heir rate, converting **$2,887,707** produces **$4,722,655** in after-tax heir value. Drop the base heir rate to 12% and the model eases back to **$2,439,321** converted (**$4,496,512** after-tax), leaving $411,140 Traditional and $3,907,364 Roth rather than paying 22%–24% today on the final slice heirs can clear in lower brackets.
* **3. Tax-Free Roth Bequest**: Prioritizes leaving zero pre-tax IRA tax liability regardless of how low your heirs' bracket is. Even at a 12% heir rate, selecting this goal converts **$2,810,198** so Traditional ends at **$0** and heirs inherit **$4,103,603** in 100% tax-free Roth accounts (**$4,345,636** including 10-year tax-free Roth compounding).

Even if you ignore heir taxes completely, shifting target brackets between ACA years and Medicare years still adds **$241,804** in Ending Spendable Value over a single-bracket gross-estate sweep.

## Why Calculators Differ: The Digital-Photo Grid Analogy

Put the same household into two backward-looking retirement calculators and you will still see small dollar differences in individual years. That gap usually comes down to **grid resolution**—the spacing between the account-balance checkpoints each engine evaluates.

Think of a digital photograph. With few pixels (low resolution), curved lines look blocky and jagged. With many pixels (high resolution), curves look smooth and exact.

A computer cannot test every penny across every combination of Traditional, Roth, and Taxable balances for 35 years. Instead, it evaluates a grid of balance checkpoints—say every $50,000 or $100,000—working backward from age 95:

```text
Coarse Grid (Low Resolution):  [$0] ---------------- [$50,000] ---------------- [$100,000]
Dense Grid (High Resolution):  [$0] - [$10k] - [$20k] - [$30k] - [$40k] - [$50k]...
```

If tax rates rose along a smooth ramp, coarse spacing would barely change the answer. Real tax rules have razor-sharp cliffs:

* **138% FPL**: One dollar below places a household on Medicaid; one dollar above opens private ACA plans.
* **200% FPL**: Crossing this line raises ACA Silver plan deductibles sharply.
* **400% FPL ($86,560)**: Crossing this ceiling wipes out pre-65 ACA Premium Tax Credits completely.
* **Medicare IRMAA ($218,000)**: Exceeding this mark at age 63 adds Part B and Part D surcharges two years later at age 65.

On a coarse grid, one checkpoint can land just below an IRMAA cliff while the next lands above it, nudging a calculator to stop converting early. Ebenezer Money solves this in two passes. First, it maps the full lifetime plan backward from age 95; next, it zooms in around each year's chosen path at **$1,000** (Standard) or **$250** (High-Precision) increments plus exact cliff edges.

## How to Use Conversion Schedules Each December

No multi-decade model is a rigid script down to the last dollar. Market returns, year-end fund distributions, capital-gain payouts, and federal tax brackets will all shift from any long-range assumption.

Use the schedule on the **Projections** tab to identify your big-picture guardrails: which years have an active conversion window, whether to hold MAGI below an ACA cliff before age 65, and which federal or Medicare ceiling to target afterward. Each December, review your actual year-to-date income and finalize exact conversion amounts with a qualified CPA, tax attorney, or fiduciary advisor. This guide illustrates mathematical trade-offs and is not financial or tax advice.
