## Key Takeaways

* **Multi-year Roth conversions couple three shifting tax phases that row-by-row sheets isolate**: Converting $1 at age 60 alters pre-65 Affordable Care Act (ACA) health subsidies, 2-year Medicare Income-Related Monthly Adjustment Amount (IRMAA) lookbacks, age-75 Required Minimum Distributions (RMDs), and 10-year inherited IRA brackets together, breaking spreadsheets that solve one row at a time or rank plans on raw pre-tax balances.
* **Solving backward from age 95 outperforms both single-ceiling rules and manual 2-phase guesses**: For a 60-year-old Colorado couple retiring on **$2.15M** ($1.80M Traditional IRA + $350,000 taxable brokerage, spending $105,000/year at a 5% real return through age 95), backward planning reaches **$4,722,655** after tax — **$798,158 to $1,010,903** (+20.3% to +27.2%) ahead of single-ceiling and $0-conversion playbooks, and **$100,032 to $177,007** ahead of a skilled user manually splitting pre-65 and post-65 ceilings after discovering which thresholds matter.
* **Raw 35-year tax-bill sums ignore the time value of money**: At a 5% real return, $1 paid at age 60 costs $5.25 of age-95 wealth while $1 paid at age 94 costs $1.00; filling the 22% bracket every year posts a lower undiscounted bill sum ($792,747 versus $991,831) yet imposes **$711,491 more** in compounded age-95 wealth drag (**$3.08M versus $2.37M**).
* **Use multi-year models for phase guardrails, then verify December dollars**: Check that any retirement tool documents its modeling trade-offs and tests sharp tax cliffs automatically, then confirm exact year-end conversion dollars against actual year-to-date income with a tax advisor.

## Why Multi-Year Roth Conversions Break Row-by-Row Spreadsheets

Saving during your working years fits cleanly into a spreadsheet: earn income, invest the surplus, and compound forward from Row 1 to Row 35. Retirement withdrawals and Roth conversions refuse to behave that way because every annual choice reshapes the tax and healthcare rules governing later decades.

Converting Traditional IRA dollars at age 60 raises today's taxable income while shrinking forced RMDs fifteen years later. Between those endpoints sit razor-sharp cliffs — pre-65 ACA health credits, Medicare's 2-year premium lookback, Social Security taxation, and progressive 10-year inherited IRA brackets — turning retirement planning into one coupled lifetime problem that hits three walls in standard spreadsheets.

First, spreadsheets calculate strictly top to bottom. Within a single pre-65 row, annual spending dictates account withdrawals, withdrawals set Modified Adjusted Gross Income (MAGI), MAGI sets the ACA Premium Tax Credit, and that credit changes the net insurance bill you needed to withdraw for in the first place — triggering an immediate `#REF!` circular reference before Row 1 even has a way to look ahead toward age-75 RMDs.

Second, pre-tax ending balance scoreboards invert conversion incentives. Any summary cell adding `Traditional + Roth + Taxable` together values a pre-tax IRA dollar carrying an embedded IRS lien identically to a tax-free Roth dollar, penalizing productive post-65 conversions because paying conversion tax today lowers raw gross balances.

Third, manual bucket-filling requires knowing the multi-phase answer before asking the question. While a spreadsheet lets you type different conversion amounts into different years, testing even 20 candidate ceilings across 35 years branches into `20³⁵` (over `10⁴⁵`) paths. Community workbooks such as the **Bogleheads Retiree Portfolio Model (`RPM v26.2`, January 2026)** deserve genuine credit for giving DIY index investors a free offline cash-flow scratchpad, yet `RPM`'s manual conversion workflow (`Readme!C12`, `Setup!K341`) illustrates how missing links hide the right multi-phase path: the workbook prices pre-65 ACA subsidies at **$0** (`Tax Tables!F91:F92`), tracks **zero taxable brokerage cost basis** when selling appreciated shares, blocks spouse `IRA 2` conversions (`Setup!N66`), and ranks outcomes on raw pre-tax balances (`Results!D174`). Across 16 tabs and 40 columns with zero automated unit tests, annual tax-law updates also introduce quiet cell regressions — in `RPM v26.2`, `Tax Tables!F14` omits `MAX(0, ...)` on the $6,000 senior deduction (turning it negative above $175,000 Single or $250,000 joint MAGI), `Tax Tables!F65` zeroes Medicare IRMAA whenever one person is on Medicare, `Tax Tables!F106` lets smaller itemized entries override the Standard Deduction, and `Details!G226:AS226` drops state capital gains after Year 1.

## How Backward Planning Solves the Multi-Decade Coupling

Solving backward from age 95 sounds paradoxical at first: how can software start at age 95 before knowing where your balances land after ages 60 through 94?

Dynamic programming (DP) resolves that dependency in two passes. First, instead of guessing one age-95 outcome, the solver lays out a grid of plausible Traditional, Roth, and taxable balance combinations at age 95, scores each combination's after-tax value under your chosen objective, and steps backward year by year from age 94 down to 60. By the time it reaches age 60, every age holds a complete lookup map weighing today's conversion tax against decades of downstream RMD, Medicare, and heir-tax savings.

Second, the solver starts at your exact age-60 dollar balances and walks forward year by year along that backward value map. At each age, it evaluates fine dollar increments alongside exact Federal Poverty Level (FPL), federal/state bracket, and Medicare IRMAA cliff edges so your schedule adapts across phases automatically.

## Testing Spreadsheet Playbooks on One Accurate Tax Scoreboard

Comparing raw ending cells from an incomplete workbook against a full tax engine would mix decision quality with omitted capital-gains and healthcare bills. To isolate what 1-year-at-a-time and manual rules actually cost, I ran every playbook through identical federal, state, ACA, and Medicare math.

Consider a Married Filing Jointly (MFJ) Colorado couple retiring from age 60 through 95 with **$2,150,000** ($1,800,000 Traditional IRA, $350,000 taxable brokerage at 75% cost basis split 50/50 between zero-dividend equities and cash/bonds earning nominal interest, and $0 Roth), spending $105,000/year in real dollars at a 5.0% real return and **2.5% inflation** (a 7.5% nominal cash/bond yield generating $13,125 of Year-1 taxable interest). Combined Social Security of $72,000/year begins at age 67, pre-65 benchmark ACA premiums total $28,000/year, Colorado applies its 4.4% tax rate with age-65+ Social Security exemptions, and ending estates apply a 24% base heir rate across progressive 10-year inherited IRA brackets plus 10-year tax-free post-death Roth compounding (`1.1218×`). Below, annual MAGI navigates the **$86,560** pre-65 ACA 400% FPL cliff and the **$218,000** Medicare IRMAA Tier 1 cliff.

{{chart:magi_across_aca_irmaa_rmd_cliffs}}

Each playbook handles those cliffs differently:

* **Taxable-First Spreadsheet ($0 Early Conversions)** spends taxable cash first and collects **$98,841** in ACA credits across ages 60 to 63, until brokerage cash runs dry at age 64 and forces a $154,787 IRA draw that wipes out age-64 subsidies, followed by **$213,761** peak RMDs ($355,281 peak MAGI) and **$46,102** in IRMAA.
* **Single-Bracket Planner (Pre-Tax Balance Goal)** sweeps uniform pre-RMD brackets to maximize raw pre-tax ending wealth (`Traditional + Roth + Taxable`). It selects the 10% bracket ($57,000 pre-65; $60,300 at 65+), converts just $91,067 total, and wins the raw pre-tax scoreboard at **$4,345,295** (beating Backward DP's $4,209,852 gross balance) while leaving $1,949,614 in pre-tax IRAs and paying **$46,102** in IRMAA.
* **1-Year-at-a-Time Spreadsheet (Fill 22% Bracket)** fills the federal 22% ceiling ($243,600 pre-65; $246,900 at 65+) every year until emptying the pre-tax IRA at age 71, eliminating RMDs at the cost of **$0** in ACA credits and **$18,374** in IRMAA.
* **Full-Lifetime Backward Plan** coordinates four distinct phases. At ages 60 to 62, it spends taxable shares while holding MAGI at **$86,558** ($2 below 400% FPL) to pre-fund a **$143,864** Roth bridge. Anticipating taxable depletion at age 64, it spends that tax-free Roth bridge at ages 63 and 64 ($71,150 and $105,000), dropping MAGI to **$42,318** (196% FPL) and **$33,930** (157% FPL) to harvest **$109,901** in total ACA credits while paying just $1 and $173 in federal tax. From ages 65 to 92, it caps conversion peaks at **$217,998** ($2 below IRMAA Tier 1, **$0** IRMAA), pacing conversions between $136,298 and $217,998 even during RMD years to cut peak RMDs **71.2%** to **$61,591**. Finally, at ages 93 and 94, it steps MAGI up to **$240,793** and **$261,075** to finish clearing the IRA because Medicare's 2-year lookback lands past age 95.

Next, examine cumulative federal taxes, state taxes, and net healthcare outlays across all 35 years.

{{chart:cumulative_tax_and_healthcare_outlays}}

Among the four charted lines, **1-Year 22% Fill** posts the smallest undiscounted total (**$792,747**, versus **$991,831** for Backward DP, **$1,253,238** for Single-Bracket 10%, and **$1,261,698** for Taxable-First) — and testing a flat $200,000 uniform ceiling lowers that raw sum further to **$768,974**. Yet ranking retirement plans by raw 35-year tax sums is a time-value-of-money illusion: deferring a tax at the *exact same* percentage rate for 20 years while an IRA compounds `2.65×` at 5% real produces `2.65×` more raw tax dollars while leaving identical after-tax wealth.

Once every tax and healthcare outflow is compounded at 5% real to age 95, **1-Year 22% Fill** carries the heaviest lifetime drag at **$3,082,426** versus **$2,370,935** for Backward DP. That **$711,491** reduction in age-95 Roth wealth (**$798,158** after the `1.1218×` 10-year Roth heir factor) comes from three compounded sources: **73.1%** ($583,667) from keeping $109,901 of pre-65 ACA subsidies invested, **17.9%** ($142,518) from spreading conversions across 23 additional years of Standard Deduction and 10%/12% brackets after age 71, and **9.0%** ($71,973) from avoiding Medicare IRMAA.

Finally, compare net after-tax wealth trajectories through age 95 (log scale), alongside a fifth benchmark testing what a skilled spreadsheet user can achieve manually by entering **two separate phase ceilings** — capping pre-65 MAGI at the 10% bracket ($57,000) to preserve ACA subsidies, then stepping up to **$217,998** ($2 below IRMAA Tier 1) from ages 65 through 94.

{{chart:after_tax_wealth_trajectories}}

| Playbook | Pre-65 ACA Credits | Lifetime IRMAA | Peak Forced RMD | Age-95 Roth Balance | Age-95 Net After-Tax Wealth |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Taxable-First Spreadsheet ($0 Early Conversions)** | $98,841 | $46,102 | $213,761 | $0 | $3,711,752 |
| **Single-Bracket Planner (Pre-Tax Balance Goal)** | $112,380 | $46,102 | $217,227 | $0 | $3,784,948 |
| **1-Year-at-a-Time Spreadsheet (Fill 22% Bracket)** | $0 | $18,374 | $0 | $3,498,361 | $3,924,498 |
| **2-Phase Manual Spreadsheet (10% Pre-65, IRMAA Cap 65+)** | $112,380 | $0 | $52,758 | $4,120,681 | $4,622,623 |
| **Full-Lifetime Backward Plan** | **$109,901** | **$0** | **$61,591** | **$4,209,852** | **$4,722,655** |

That fifth row highlights both the utility and the ceiling of manual spreadsheet tuning. Once an investor already knows to shelter pre-65 ACA credits and cap post-65 conversions below IRMAA Tier 1 (and continues converting past age 75 rather than stopping at RMDs, which drops the 2-phase result to $4,463,099), a manual 2-phase rule captures **90.1%** of the backward solver's gain over $0 conversions. Discovering those phase targets requires an accurate after-tax, ACA-aware scoreboard in the first place, and backward planning still finds an extra **$100,032 to $177,007** automatically via the age-60–62 Roth bridge and terminal age-93–94 pacing — advantages that widen further when unequal spouse ages, survivor single-filer compression, 10-year inherited IRAs, or state moves multiply the number of interacting windows.

Two terminal-valuation assumptions are worth separating explicitly. First, half of Backward DP's +$1,010,903 headline lead over Taxable-First ($512,804) reflects 10 years of tax-free post-death Roth growth (`1.1218×`); valued strictly at age 95 with zero post-death Roth compounding (`1.0×`), Backward DP still finishes **$498,100** ahead of Taxable-First ($4,209,852 versus $3,711,752) and **$711,491** ahead of 1-Year 22% Fill ($3,498,361). Second, if you ignore heir taxes completely and solve strictly for **own-lifetime spendable value** (discounting unspent age-95 Traditional balances by the couple's own **16.1%** baseline retirement effective tax rate with `1.0×` Roth), solving backward converts $1,968,279 and reaches **$4,272,544** — **$241,804 to $320,868** (+6.0% to +8.1%) ahead of Single-Bracket ($4,030,740) and Taxable-First ($3,951,676).

## Conclusion: Use Spreadsheets to Check Arithmetic, Not to Discover Multi-Decade Paths

Spreadsheets remain handy scratchpads for verifying a single year's cash flow once you have already chosen a target tax bracket, yet top-down cell formulas, pre-tax balance scoreboards, and unmodeled ACA or cost-basis rules break down when searching for multi-decade conversion paths. Before trusting any retirement planner — whether a community workbook or dedicated software — verify that it discloses its modeling simplifications candidly and backs sharp tax-cliff math with automated function and browser GUI tests (in Ebenezer Money's public Fair Source repository, over 2,400 automated tests maintain 95%+ code test coverage across the tax and dynamic-programming engine).

Even with tested software, treat a 35-year conversion projection as a map of annual phase guardrails rather than an autopilot script. Use the multi-year schedule to identify which ACA, Medicare, or federal bracket ceiling governs your current window, then review your actual year-to-date income, fund distributions, and realized capital gains each December with a qualified CPA, tax attorney, or fiduciary advisor before executing a final conversion.

*This guide illustrates mathematical trade-offs and is not financial or tax advice. Third-party names are trademarks of their respective owners, with no affiliation or endorsement.*
