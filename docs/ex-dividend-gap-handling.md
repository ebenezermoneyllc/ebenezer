# Ex-Dividend & Corporate-Action Adjustment Lag Guard

Functional Source License, Version 1.1, ALv2 Future License (`FSL-1.1-ALv2`) — Copyright © 2026 Ebenezer Money LLC.

**Status:** Implemented in [`corporate_action_guard.py`](../ebenezer/finance/corporate_action_guard.py). This document records the investigation, the plumbing that already existed, and the implemented design: **warn + pre-open `t + 1` re-poll only**.

---

## 1. Problem

Trend rules (`MA` = 50/200-Day Moving Average, `SMA` = Single Moving Average, `MMA` = Multi-Moving Average) run on total-return `adj_close` and `adj_open`, so dividends and splits do not look like price drops. On the ex-dividend date `t` of a large fund distribution, Yahoo's daily bar shows the ex-dividend price at the `09:30 ET` open right away, while the back-adjustment of earlier `adj_close` values (dates `≤ t − 1`) and the `events.dividends` entry arrive later in a separate corporate-action batch.

Until that batch lands, the stored series shows a one-day drop equal to the distribution. That drop can breach trailing stops, flip a sleeve to `"Signal Sell"`, and inflate `max_drawdown` and `volatility_sigma` in backtests and projections.

---

## 2. Case Study: `PDBC`, `2026-12-03`

I checked the live feeds on the evening of `t` and again mid-morning on `t + 1`.

| Item | Value | Source |
| :--- | :--- | :--- |
| Prior close (`2026-12-02`) | `close = $17.95`, `adj_close = $17.95` | Yahoo `v8/finance/chart` |
| Distribution | `$4.48708` per share, ex/record `2026-12-03`, paid `2026-12-04` (`25.0%` of prior close) | Nasdaq dividend calendar on `t + 1`; Invesco notice for dates |
| Ex-dividend session (`2026-12-03`) | `open = $13.372`, `close = $13.38` | Yahoo |
| Raw move vs. total return | overnight gap `−25.5%`, open-to-close `+0.06%`; total return `($13.38 + $4.48708) ÷ $17.95 − 1 ≈ −0.5%` | computed |
| Yahoo state at `20:00 ET` on `t` | `2026-12-02` `adj_close` still `$17.95`; `events.dividends` ends at `2025-12-22` | Yahoo |
| Nasdaq state at `20:00 ET` on `t` | latest row `2025-12-22` (`$0.50862`) | `api.nasdaq.com/api/quote/PDBC/dividends?assetclass=etf` |
| Yahoo state at `10:33 ET` on `t + 1` | **still unadjusted**: `2026-12-02` `adj_close = $17.95`, no `2026-12-03` dividend event | Yahoo |
| Nasdaq state at `10:33 ET` on `t + 1` | lists `2026-12-03`, `$4.48708` | Nasdaq |

`PDBC` holds commodity futures and pays most of each year's gains in December. Yahoo's history shows the same signature on earlier ex-dates (gap at the open, calm trading afterward):

| Ex-date | Distribution | % of prior close | Overnight gap | Open-to-close |
| :--- | ---: | ---: | ---: | ---: |
| `2021-12-03` | `$5.39` | `26.6%` | `−25.2%` | `−1.8%` |
| `2021-12-20` | `$1.757` | `11.5%` | `−12.6%` | `+0.4%` |
| `2022-12-19` | `$1.928` | `11.8%` | `−11.7%` | `−0.3%` |
| `2023-12-18` | `$0.56` | `4.0%` | `−2.7%` | `−0.8%` |
| `2024-12-23` | `$0.575` | `4.3%` | `−4.3%` | `+0.3%` |
| `2025-12-22` | `$0.509` | `3.7%` | `−2.7%` | `+0.2%` |

> [!WARNING]
> The `t + 1` check shows Yahoo's back-adjustment can lag **more than one session**. A pre-open re-poll on `t + 1` would not have cleared the `PDBC` signal on `2026-12-04`. The design below therefore keeps the warning visible until the adjustment is observed (or the cap in Section 5 expires) and repeats the targeted pre-open re-poll each session while the warning is active.

---

## 3. How Ebenezer Money Handles This Today

1. **Settled-session gate**: `download_yahoo_eod_bars` ([`market_data.py`](../ebenezer/market_data.py)) admits a daily bar into `market_prices` (`source = 'eod'`) only after `16:20 ET` (`13:20 ET` on early-close days), via `get_latest_settled_trading_date` ([`date_utils.py`](../ebenezer/finance/date_utils.py)).
2. **Adjusted open**: `download_ticker_data` stores `adj_open = open × adj_close ÷ close`, so `t + 1` Next-Day Open fills in [`trade_engine.py`](../ebenezer/finance/trade_engine.py) use the same adjusted scale. `market_prices.open_price` holds this adjusted open; the raw open is recoverable as `open_price × close_price ÷ adj_close`.
3. **Overlap check and full-history replacement**: `refresh_all_market_data` downloads a `14`-day delta and compares up to `10` stored `adj_close` values against it (tolerance `max(0.0005, 1e-4 × |old_adj|)`). When Yahoo later rescales `adj_close` for dates `≤ t − 1`, the comparison fails and the ticker's full history is replaced (`period1=0`). This already fixes the stored series once Yahoo catches up, with zero new code.
4. **Daily poll timing**: `evaluate_and_run_due_polls` ([`scheduler.py`](../ebenezer/scheduler.py)) marks the market poll due only when `latest_eod_date < expected_eod_date`. After the `t` bar is stored, nothing polls again until session `t + 1` settles (`≥ 16:20 ET` on `t + 1`), so the false signal stays on screen through the `t + 1` open unless the user presses `Refresh`.
5. **Fund vs. single stock**: `derive_asset_class` and `EXPLICIT_TICKER_MAP` ([`ticker_metadata.py`](../ebenezer/ticker_metadata.py)) separate funds (`"Equity"`, `"Bond"`, `"Commodity"`, etc.; `PDBC` → `"Commodity"`) from `"Stock"`, `"Leveraged ETF"`, and `"Crypto"`.
6. **Stops and highlights**: [`strategies.json`](../ebenezer/data/strategies.json) puts `PDBC` in `alternative-assets` (MMA stops `0.89` / `0.94` / `0.94`, SMA and MA stops `0.85`). `build_allocation_drift_table` and `build_trade_highlights` ([`allocation_drift.py`](../ebenezer/finance/allocation_drift.py)) produce the `signal_changed_today` chips on `/#portfolios`.

---

## 4. Approved Design: Warn + Pre-Open `t + 1` Re-Poll

Ebenezer Money will not invent dividend amounts, compute its own adjusted close, or hold back a settled bar. It adds a factual warning and an earlier targeted re-check.

### 4.1 Suspect detector (stateless, zero schema change)

Computed from `market_prices` on every dashboard build, so nothing new is persisted and the warning clears itself once the series changes.

A settled session `t` for ticker `X` is a **suspected unadjusted corporate action** when all of these hold:

1. **Fund only**: `X`'s asset class is not `"Stock"`, `"Leveraged ETF"`, or `"Crypto"`. A single stock that gaps `−20%` on earnings and trades flat is a real move and must never be flagged.
2. **Large overnight gap**: with `raw_open_t = open_price_t × close_t ÷ adj_close_t`, the gap `raw_open_t ÷ close_{t−1} − 1` is `≤ −4%`, or its size is `≥ 50%` of the tightest active stop distance for `X`'s sleeve (`1 − stop_loss`). An upward gap `≥ +40%` covers an unadjusted reverse split.
3. **Calm session after the open**: `|close_t ÷ raw_open_t − 1| ≤ 2.5%` and `≤ 25%` of the gap's size.
4. **Prior bar not yet adjusted**: `|adj_close_{t−1} − close_{t−1}| < 0.001`. After Yahoo's batch lands and the overlap check replaces history, this becomes false and the suspect clears.

**Seasonality context (no new data source)**: scan stored history for earlier distribution steps, where `(adj_close_d ÷ close_d) ÷ (adj_close_{d−1} ÷ close_{d−1}) − 1 ≥ 3%`. If `t` falls in a calendar month with earlier steps, the warning names the largest one (for `PDBC`: December, up to `26.6%`). This works offline and in tests.

### 4.2 Warning on `/#portfolios`

* Attach a `corporate_action_warning` object (ticker, session date, gap %, open-to-close %, seasonality note, next re-check time) to matching rows from `build_allocation_drift_table` and `build_trade_highlights`.
* Render an amber badge plus `.info-popover-btn` popover on the trade-highlight chip and the drift row, using `viz_config.py` tokens. Example copy: *"PDBC opened 25.5% below the prior close and moved +0.1% after the open. Earlier December distributions reached 26.6% of price. Yahoo's adjusted closes may not include this distribution yet; Ebenezer Money re-checks before the next open."*
* The copy states facts only (Decision 16): no buy/sell/hold wording.

### 4.3 Targeted pre-open re-poll

* When `market_poll_interval == "Daily"` and at least one suspect is active, `evaluate_and_run_due_polls` runs one targeted refresh of only the suspect tickers between `08:45` and `09:15 ET` on each NYSE session after `t`. If the app was not running in that window, it runs once at the next scheduler tick that session.
* The refresh reuses `refresh_all_market_data` with a new ticker filter, so the existing overlap check performs the full-history replacement once Yahoo has adjusted.
* Network calls go through the Yahoo live-request gate: `yahoo_live_requests_allowed()` (landed in Workstream 2a). Each suspect ticker gets one Yahoo request per session; offline mode makes zero requests.
* When the replacement lands, the signal is recomputed and `state_revision` is bumped, so open browsers refresh.

---

## 5. Limits and Intentional Simplifications

* **Lag longer than the re-poll**: as `PDBC` showed on `2026-12-04`, Yahoo may not have adjusted by the `t + 1` open. The warning stays visible in that case and the re-poll repeats each session.
* **Cap**: a suspect stops showing after `5` NYSE sessions past `t` even if the series is still unadjusted. A genuine fund crash with a calm session afterward matches the signature but never gets an adjustment, and a warning should not stay forever.
* **False positives**: a real `≥ 4%` fund gap with a calm session afterward gets a warning and one extra Yahoo request per session for up to `5` sessions. No price or signal is changed, so the cost is one amber badge.
* **Small distributions**: gaps under `4%` and under half the stop distance are ignored, because they cannot breach the configured stops.

---

## 6. Considered and Deferred

* **Computing adjusted closes locally from a declared dividend** (from `events.dividends` or a second source such as the Nasdaq dividend calendar, which had the `PDBC` amount on `t + 1`): declined for now. The guard stays warning-only. Revisit if Yahoo's lag past `t + 1` keeps recurring.
* **Holding back the suspect bar until the re-poll confirms it**: declined. It would delay real fund moves and break the settled-session rule that every settled bar is stored.
* **User-entered pending distribution**: declined. It adds manual work for a short-lived condition.

---

## 7. Verification Plan

1. **`PDBC`-shaped fund fixture** (`close_{t−1} = $17.95`, `adj_close_{t−1} = $17.95`, `open_t = $13.372`, `close_t = $13.38`, with earlier December distribution steps): the warning appears with gap `−25.5%`, open-to-close `+0.06%`, and the December note; the scheduler marks a targeted re-poll due at `08:45 ET` on `t + 1`.
2. **Single-stock earnings gap** (`"Stock"`, `−18%` gap, `+0.2%` after the open): zero warnings and zero extra polls.
3. **Adjustment arrives**: a mocked Yahoo delta with `adj_close_{t−1}` rescaled by `($17.95 − $4.48708) ÷ $17.95` causes overlap failure and full-history replacement, clears the warning, and restores `latest_signal == 1.0`.
4. **Adjustment still pending on `t + 1`** (the real `2026-12-04` case): the warning stays and the re-poll is due again on `t + 2`; after `5` sessions the warning stops showing.
5. **Gate and offline**: zero Yahoo requests in offline mode or while the rate-limit or unreachable breaker is active.
6. **Headless Chrome**: the badge and popover render on `/#portfolios` at `375×812`, `768×1024`, and `1440×960` with zero horizontal overflow.
7. **Golden fixtures**: register snapshots from Workstream 1 stay identical (this item reads `market_prices` only).
