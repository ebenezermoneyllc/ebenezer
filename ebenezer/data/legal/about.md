# About Ebenezer Money

## Mission

Navigating personal finance and Financial Independence (FI) is often cluttered with conflicting rules of thumb that ignore taxes, sequence-of-returns risk, and multi-decade inflation.

**Ebenezer Money exists for one purpose: concise, data-driven personal finance and retirement planning without guesswork.**

Self-directed households deserve transparent math that links actual account balances and spending registers directly to portfolio survival, Roth conversion planning, healthcare rules, and long-term purchasing power.

## Methodology

Ebenezer Money combines local household accounting with empirical portfolio backtesting and multi-decade simulation:

* **Unified Local Register:** Tracks checking, savings, credit cards, loans, taxable brokerage, Traditional IRA/401(k), Roth, and HSA accounts in a single local SQLite register on your computer, separating one-off big purchases and replacements from recurring living expenses.
* **Target Portfolio Strategy & Trend Rules:** Evaluates Buy & Hold index allocations alongside optional end-of-day trend rules — **50/200-Day Moving Average (MA)**, **Single Moving Average (SMA)**, and **Multi-Moving Average (MMA)** — executed cleanly at the next trading session's open (t + 1).
* **Monte Carlo Simulations:** Simulates hundreds of randomized return paths to visualize 10th–90th percentile projection cones, sequence-of-returns stress shocks, and flexible spending guardrails rather than relying on flat average returns.
* **Historical Backtesting:** Tests target portfolio sleeves against decades of daily dividend- and split-adjusted price history across each portfolio's shared empirical inception window.
* **Real vs. Nominal Purchasing Power:** Models plans in either today's real purchasing power or future inflation-adjusted nominal dollars so inflation across a 30+ year horizon is never underestimated.

## About the Founder

**[Paul Dunn](https://www.linkedin.com/in/paulfdunn/)** founded Ebenezer Money to bridge the gap between institutional software engineering and household financial planning. Ebenezer Money builds on personal investment and portfolio software Paul has been writing and refining for his own household since the mid-1990s. With a career spanning roles as a Principal Software Engineer (including Hewlett Packard Enterprise) and Senior Manager of Foundation Data Analytics leading global engineering teams at Zendesk, Paul applies the same verification, concurrency, and testing discipline used in large-scale mission-critical systems to portfolio longevity and retirement tax planning.

---

## Verification & Testing Standards

Every calculation in Ebenezer Money follows strict engineering and verification standards:

* **Empirical Market & Yield Data:** Historical stock and ETF series come from public end-of-day market archives paired with 3-month U.S. Treasury Bill yields (`1934–1999` historical Treasury Bill yields and `2000+` Yahoo Finance `^IRX` series), sliced strictly to common empirical date overlaps with zero synthetic pre-inception prices.
* **Built-In 64-Bit Python & 2,400+ Automated Tests:** Paul designs the architecture and domain rules directly (using frontier AI coding tools to accelerate implementation and review), governing every 64-bit Python ledger balance, trend-rule backtest, Monte Carlo projection cone, and Bellman dynamic programming Roth conversion calculation with **2,400+ automated tests** — more lines of test code than application code, **90%+** overall code test coverage, and **95%+** coverage on the tax and dynamic-programming engine — enforcing cent-exact split and paired-transfer conservation, IRS and 50-state bracket oracles, fuzz testing, and headless Chrome GUI suites.
* **Benchmark Cross-Checks:** While Ebenezer Money does not provide personalized financial or tax advice, all tax brackets, standard deductions, Social Security taxation formulas, and IRS life-expectancy tables are cross-checked directly against published IRS, Social Security Administration, and Medicare schedules.

---

## Contact & Support

Questions, bug reports, or support inquiries are always welcome:

* **GitHub:** [https://github.com/ebenezermoneyllc/ebenezer](https://github.com/ebenezermoneyllc/ebenezer)
* **Email:** [support@ebenezermoney.com](mailto:support@ebenezermoney.com)
* **Website:** [https://ebenezermoney.com](https://ebenezermoney.com)

*Ebenezer Money LLC is a software publisher of personal financial organization and educational modeling tools, not a registered investment adviser, broker-dealer, or tax firm. Illustrations of specific securities or scenarios are strictly for educational and informational purposes. Always consult a qualified CPA, tax attorney, or fiduciary advisor before making financial or tax decisions.*
