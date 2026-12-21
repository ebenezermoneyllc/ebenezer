# Bellman DP Optimizer: Tight Reachable Envelopes, Stage-1 Tensor Caching & High-Precision Mode

Functional Source License, Version 1.1, ALv2 Future License (`FSL-1.1-ALv2`) — Copyright © 2026 Ebenezer Money LLC.

**Status:** Implemented across [`dp_common.py`](../ebenezer/finance/dp_common.py), [`dp_backward_optimizer.py`](../ebenezer/finance/dp_backward_optimizer.py), [`dp_stage1_tensor.py`](../ebenezer/finance/dp_stage1_tensor.py), [`dp_beneficiary_window.py`](../ebenezer/finance/dp_beneficiary_window.py), [`working_beneficiary_opt.py`](../ebenezer/finance/working_beneficiary_opt.py), [`decumulation_cache.py`](../ebenezer/finance/decumulation_cache.py), [`stochastic_tax_engine.py`](../ebenezer/finance/stochastic_tax_engine.py), [`state_tax_tables.py`](../ebenezer/finance/state_tax_tables.py), [`asset_location.py`](../ebenezer/finance/asset_location.py), [`progress_tracker.py`](../ebenezer/progress_tracker.py), [`snapshot_sync.py`](../ebenezer/snapshot_sync.py), [`main.py`](../ebenezer/main.py), and [`tab_projections.js`](../ebenezer/static/js/tab_projections.js).

---

## 1. Problem & Live Empirical Benchmark

Ebenezer Money runs locally on user hardware ranging from low-power dual/quad-core laptops and mini-PCs to high-core workstations under single-worker Uvicorn (`--workers 1`). Three defects currently interact across [`dp_backward_optimizer.py`](../ebenezer/finance/dp_backward_optimizer.py), [`decumulation_cache.py`](../ebenezer/finance/decumulation_cache.py), and [`eb_dialogs_and_sync.js`](../ebenezer/static/js/eb_dialogs_and_sync.js):

1. **Bloated `1.6×` Outer Grid Ceilings Waste `85%+` of 3D Nodes on Unreachable States**:
   - In `run_tube_solve_withdrawal` ([`dp_backward_optimizer.py`](../ebenezer/finance/dp_backward_optimizer.py)), `wealth_bound = peak_w × 1.6` is currently assigned simultaneously to `cur_max_trad`, `cur_max_roth`, and `cur_max_cash` (`cash_bound = max(wealth_bound, sim_cash_excess × 1.6, 1_000_000.0)`).
   - On a `$3.4M` household (`$2.4M` Traditional, `$400k` Roth, `$600k` Taxable, ages `58 → 95`, `real_return = 4.8%`), `wealth_bound` inflates all three axes to `$13.93M` (`$41.8M` corner sum), even though `Taxable` never exceeds `$900k` and un-converted `Traditional` never exceeds `$7.5M`.
   - Dividing `$13.93M` by `25` produces `$557,200` Traditional/Roth grid steps and `$928,667` Taxable steps, smearing out `$9,600/yr` ACA `§36B` `400%` FPL subsidy cliffs during Stage-1 trilinear interpolation.
2. **Minor Checking, Savings & Credit-Card Edits Invalidate the Full 37-Year Bellman DP Cache**:
   - Mutations on `Accounts` return fast via `build_accounts_register_state_payload` ([`snapshot_sync.py`](../ebenezer/snapshot_sync.py)), yet `3,000 ms` later `runIdleDashboardPrewarmNow` ([`eb_dialogs_and_sync.js`](../ebenezer/static/js/eb_dialogs_and_sync.js)) triggers `GET /api/dashboard?prewarm=1`.
   - Because `cached_retirement_solve` ([`decumulation_cache.py`](../ebenezer/finance/decumulation_cache.py)) keys on cent-exact `cash_bal`, `taxable_basis_pct` (`(raw_taxable_basis + cash_bal) ÷ (raw_taxable_bal + cash_bal)`), and `base_spend`, logging a `$45.12` grocery or credit-card entry busts the entire 3D Stage-1 tensor cache (`8.5 s` on Apple Silicon; `35–65 s` on low-power x86 CPUs).
   - `check_superseded` in [`snapshot_sync.py`](../ebenezer/snapshot_sync.py) is only evaluated *between* top-level engine calls, never inside the per-age backward induction loops of [`dp_stage1_tensor.py`](../ebenezer/finance/dp_stage1_tensor.py) or [`dp_beneficiary_window.py`](../ebenezer/finance/dp_beneficiary_window.py).
3. **No On-Demand High-Precision Refinement With Cooperative Cancellation**:
   - Users and advisors evaluating sensitive multi-cliff plans (mixed-age ACA `§36B` + 2-year Medicare IRMAA lookback + expiring 10-year Beneficiary Traditional IRAs) cannot trigger an on-demand higher-resolution pass that stays sticky across routine register bookkeeping, nor can slow-CPU users cancel an in-flight refinement cleanly.

### Reference Benchmark (`$2.4M` Trad / `$400k` Roth / `$600k` Taxable, MFJ CO Ages `58 → 95`, Zero-Conv Baseline `$5,521,063`)

| Grid Configuration (`Trad × Roth × Cash`) | 3D Cells / Year | Stage-2 Step | Apple Silicon Time | Terminal After-Tax Wealth | Gain Over Zero-Conv (`Δ`) | Age-60 Conversion | Age-63 Conversion |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Very Coarse (`9 × 9 × 6`, bloated)** | `486` | `$5,000` | `2.38 s` | `$6,321,125` | `+$800,061` | `$640,032` | `$84,088` |
| **Coarse (`13 × 13 × 9`, bloated)** | `1,521` | `$2,500` | `2.69 s` | `$6,588,852` | `+$1,067,789` | `$422,307` | `$86,558` |
| **Current `DEFAULT` (`~26 × 40 × 16`, `1.6×` bloated)** | `~16,640` | `$1,000` | `8.50 s` | `$6,693,886` | `+$1,172,823` | `$325,225` | `$39,360` |
| **Bloated Fine (`41 × 41 × 26`)** | `43,706` | `$500` | `11.30 s` | `$6,705,530` | `+$1,184,467` | `$16,058` | `$86,558` |
| **Bloated Ultra (`111 × 111 × 66`)** | `813,186` | `$100` | `104.06 s` | `$6,707,806` | `+$1,186,743` | `$16,049` | `$86,558` |
| **Tight Envelope `Standard` (`26 × 26 × 16`)** | `10,816` | `$1,000` | `5.73 s` | `$6,701,954` | `+$1,180,891` | `$15,954` | `$86,558` |
| **Tight Envelope (`33 × 33 × 19`)** | `20,691` | `$500` | `7.87 s` | `$6,707,677` | `+$1,186,614` | `$15,651` | `$86,558` |
| **Tight Envelope `High Precision` (`46 × 46 × 26`)** | `55,016` | `$250` | `15.11 s` | `$6,707,760` | `+$1,186,697` | `$15,642` | `$86,558` |

Stage-1 vs. Stage-2 split timing confirms `solve_backward_induction` accounts for `82%–90%` of total solve time (`4.29 s` of `5.19 s` at `26 × 26 × 16`; `9.91 s` of `11.96 s` at `41 × 41 × 26`), while Stage-2 exact forward corridor playback runs in `< 1.0 s`.

---

## 2. Rejected Design Alternatives

1. **Wall-Clock Target Sliders (`1–10 s` Fast / `30 s–5 min` Slow) & CPU Benchmark Auto-Tuning — Rejected**:
   - **Asymptotic Plateau & Cubic RAM Growth**: Tight-envelope `46 × 46 × 26` (`15.1 s`) matches `111 × 111 × 66` (`104.1 s`) within `$46` (`0.0007%`). Scaling a fast desktop CPU out to `5 minutes` (`~2.4M` cells) allocates `1.5–2.2 GB` of `float64` tensors per solve (`O(N³ × H)`) for `$0` of material signal and risks OOM swapping on `8 GB` machines.
   - **Non-Determinism Across Power/Thermal States**: Auto-tuning grid step sizes from a timing probe causes identical `ebenezer_backup_v1` datafiles to produce different Roth conversion dollar recommendations depending on laptop battery mode or background CPU load.
   - **Python Dispatch Floor & `10×–15×` Plan Variance**: Even an unusable `486`-cell grid takes `2.4 s` on Apple Silicon (`12–20 s` on low-power CPUs) due to per-age Python dispatch and Stage-2 bisection, and plan complexity varies `10×–15×` between a 15-year Stage 5 single retiree and a 48-year Stage 3 MFJ couple with Medicaid-floor fixed-point loops and a 4D Beneficiary IRA window.
2. **Coarse (`< 25 × 25 × 15`) Fast Default With Non-Sticky High-Res Button — Rejected**:
   - Dropping below `26 × 26 × 16` loses `$118,954` (`13 × 13 × 9`) to `$386,017` (`9 × 9 × 6`, `-32.5%` alpha loss and `-5.8%` terminal-wealth error, violating the `1%` materiality gate) and causes `> $300,000` current-year conversion policy flips. Reverting to a coarser solve on the next `$12` register entry creates conflicting recommendations in the UI.

---

## 3. Approved Architecture

### A. Tight Per-Account Reachable Grid Envelopes & Clean Ceiling Quantization

In `run_tube_solve_withdrawal` ([`dp_backward_optimizer.py`](../ebenezer/finance/dp_backward_optimizer.py)) and `optimize_working_beneficiary_window` ([`working_beneficiary_opt.py`](../ebenezer/finance/working_beneficiary_opt.py)), replace the shared `cash_bound = max(wealth_bound, ...)` ceiling with physical per-bucket trajectory upper bounds when caller-supplied `grid_max_*` are at their sentinel defaults:

1. **Traditional Ceiling (`cur_max_trad`)**:
   - Simulate un-converted, zero-voluntary-spend Traditional balances (`sim_t_prim_unconv`, `sim_t_yng_unconv`) compounding at `max(0.0, yr_r)` and reduced strictly by mandatory SECURE 2.0 RMDs (`get_rmd_factor`, respecting survivor/owner birth years and workplace RMD exemptions) across `[retirement_age, final_age)`.
   - Set raw bound `max(peak_trad_unconv × 1.20, trad_bal × 1.25, 250_000.0)` and quantize upward to clean `$250,000` steps (`ceil(bound / 250_000.0) × 250_000.0`).
2. **Roth Ceiling (`cur_max_roth`)**:
   - Use the existing full-conversion envelope `peak_r` (`min(sim_w, sim_r_conv_max if do_conversions else sim_r_unconv)`) unconditionally across all retirement horizons (not just `is_short_pre65_bridge`).
   - Set raw bound `min(wealth_bound, max(peak_r × 1.25, roth_bal × 1.35, 250_000.0))` quantized upward to `$250,000` steps.
3. **Taxable / Cash Ceiling (`cur_max_cash`)**:
   - Track `peak_cash_reachable` across `[retirement_age, final_age)` starting from `cash_bal + init_ben_total`, compounding at `max(0.0, yr_r)`, and adding each year's non-taxable inflows, mandatory Beneficiary payouts, maximum possible mandatory personal RMD/SEPP inflows (`sim_t_unconv` RMD + active SEPP), and pre-60 bridge headroom (`max(0.0, 4.0 × FPL - yr_inflow)` when `do_conversions` and any owner is `< 60`) net of minimum spending (`yr_spend`).
   - Set raw bound `min(wealth_bound, max(peak_cash_reachable × 1.30, (cash_bal + init_ben_total) × 1.40, 250_000.0))` quantized upward to `$250,000` steps.
4. **Safety Net Preservation**:
   - Keep the existing `GridCeilingExceededException` retry loop (`max_retries = 3` in [`dp_backward_optimizer.py`](../ebenezer/finance/dp_backward_optimizer.py)), expanding only the exceeded axis (`× 1.5`, quantized to `$250,000`) if a forward path ever crosses `cur_max_* + MARGIN`.

### B. Deterministic Two-Tier Precision Contract (`"standard"` vs. `"high"`)

Define a single canonical precision-tier resolver in [`dp_common.py`](../ebenezer/finance/dp_common.py) (`DP_PRECISION_STANDARD = "standard"`, `DP_PRECISION_HIGH = "high"`, `VALID_DP_PRECISION_TIERS = ("standard", "high")`) with zero wall-clock auto-tuning and zero `dp_precision` SQLite schema columns:

| Parameter | `"standard"` (Default & Hard Minimum Floor) | `"high"` (On-Demand High Precision) |
| :--- | :--- | :--- |
| **3D `Trad` / `Roth` Axis Divisions** | `25` intervals (`26` nodes; `min_step` `$25k` conv / `$10k` no-conv; `65` on short pre-65 ACA bridge) | `42` intervals (`43` nodes; `min_step` `$10k` conv / `$5k` no-conv; `80` on short pre-65 ACA bridge) |
| **3D `Taxable` Axis Divisions** | `15` intervals (`16` nodes; `min_step` `$25k` / `$10k`) | `25` intervals (`26` nodes; `min_step` `$10k` / `$5k`) |
| **Fine Low-Roth ACA Knee (`≤ $150k`)** | `$10,000` step when `roth_bal ≥ $10k` | `$5,000` step across `[0, min(cur_max_roth, $200k)]` |
| **Stage-2 Corridor Half-Width & Step** | `±$35,000` at `$1,000` steps + exact statutory cliffs | `±$50,000` at `$250` steps + exact statutory cliffs |
| **4D Beneficiary Window `(n_t, n_r, n_c, n_b)`** | `(11, 9, 12, 21)` (`24,948` 4D cells/yr) | `(17, 15, 18, 31)` (`142,290` 4D cells/yr) |

Hard minimum floor invariant: no automated path may ever run fewer than `26 × 26 × 16` 3D grid nodes (when `cur_max_*` exceeds `25 × min_step`) or `(11, 9, 12, 21)` 4D Beneficiary nodes.

### C. Decoupled Stage-1 Tensor Cache With Sticky High-Precision Promotion

In [`decumulation_cache.py`](../ebenezer/finance/decumulation_cache.py), separate **Stage-1 value-surface caching** from **Stage-2 cent-exact trajectory replay**:

1. **Stage-1 Input Quantization (Strictly for the 3D/4D Continuation Surface Key)**:
   - Stage 1 builds an interpolated continuation surface `V(age, T, R, C)`; Stage 2 (`run_tube_solve_withdrawal`) and `simulate_naive_bridge_withdrawal` evaluate `execute_annual_decumulation_step` and `verify_trajectory_invariants` on **100% unquantized, cent-exact** register balances and profile parameters.
   - To prevent `$45` checking, savings, or credit-card entries from busting the Stage-1 surface via 6th-decimal drift in blended `x_bal = taxable_bal + cash_bal`, build the Stage-1 cache key from:
     * Quantized `$250,000` grid ceilings `(cur_max_trad, cur_max_roth, cur_max_cash)` and grid step parameters;
     * `taxable_basis_pct` rounded to `0.5` percentage-point increments (`round(pct × 2.0) / 2.0`);
     * `cash_percent_cash` rounded to `0.01` (`1%`) and `taxable_interest_yield_rate` rounded to `0.0005` (`5 bps`);
     * `younger_spouse_trad_share` rounded to `0.005` (`0.5%`);
     * `target_spend` rounded to `$500` increments (with `age_spend_schedule` deltas shifted by `quantized_spend - raw_spend` or rounded to `$500` in Stage 1 only);
     * `initial_total_balance` rounded to `$10,000` (only when `spending_policy == "dynamic"` and `swr_adjustment > 0`) and `initial_trad_for_sepp` rounded to `$5,000` (only when `enable_sepp == True` and explicit `OwnerSeppSchedule` objects are absent);
     * Exact statutory/structural parameters (`retirement_age`, `final_age`, `birth_year`, `spouse_birth_year`, `filing_status`, `household_size`, `state`, `state_tax_rate`, `local_tax_rate`, `future_state`, `future_state_year`, `extend_salt_cap`, `asset_location_mode`, sleeve weights/yields `(w_stock, w_bond, w_cash, r_bond, r_cash, y_bond, y_cash, y_stock_div)`, quantized `schedule_a_by_year`, `init_roth_contrib_basis`, `market_premium`, `ss_benefit`, `ss_start_age`, `spouse_ss_benefit`, `spouse_ss_start_age`, `ss_pia_1`, `ss_pia_2`, `real_return` rounded to `1e-6`, `inflation_rate`, `optimization_goal`, `legacy_tax_rate`, `extend_senior_bonus`, `primary_end_age`, `spouse_end_age`, `prior_2yr_magi`/`prior_1yr_magi` rounded to `$500`, RMD bases/YTD tax actions rounded to `$100`, and `age_qcd_schedule`). In `v2.0.0`, the cached Stage-1 bundle (`Stage1PolicySurface`: `grid_trad`, `grid_roth`, `grid_cash`, `policy_tables`, and optional 4D `win_4d`) is also reused directly by `simulate_single_path_decumulation` ([`stochastic_tax_engine.py`](../ebenezer/finance/stochastic_tax_engine.py)) for closed-loop bear-market Monte Carlo conversion replay at zero additional Stage-1 solve cost.
2. **Bounded Memory Footprint (`≤ ~160 MB` Worst-Case)**:
   - Store two bounded single-flight LRU caches in [`decumulation_cache.py`](../ebenezer/finance/decumulation_cache.py):
     * `Standard` Stage-1 cache: `maxsize = 6` (`~10 MB` per 40-year 3D tensor → `≤ ~60 MB`).
     * `High Precision` Stage-1 cache: `maxsize = 3` (`~33 MB` per 40-year 3D tensor → `≤ ~100 MB`).
   - Apply the same sticky two-tier lookup to the bounded `≤ 10`-year 4D Beneficiary window (`maxsize = 4` standard, `maxsize = 2` high).
3. **Sticky High-Precision Lookup Rule**:
   - Whenever `dp_precision == "standard"` is requested (routine `GET /api/dashboard`, idle `prewarm=1`, `What-If`, or CSV schedule export), **first probe the `"high"` Stage-1 cache** for the quantized `Stage1Key` without computing.
   - If a matching `"high"` Stage-1 tensor is already cached, reuse it in `0 ms`, run Stage-2 forward playback with `"high"` corridor settings (`±$50,000` at `$250` steps) on cent-exact register balances, and stamp `"dp_precision": "high"` on the returned `decumulation` payload.
   - Only when no matching `"high"` Stage-1 tensor exists (initial load or after a structural/major plan change alters `Stage1Key`) does `"standard"` compute/reuse the `"standard"` tensor and stamp `"dp_precision": "standard"`.
   - When `dp_precision == "high"` is explicitly requested by the user, compute (or reuse) the `"high"` Stage-1 tensor (+ `"high"` 4D Beneficiary window if applicable), run `"high"` Stage-2 playback, and update the dashboard payload cache so subsequent reads serve the refined result immediately.

### D. Cooperative Cancellation, Per-Age Progress & `Projections` UI Controls

1. **Per-Age Cooperative Cancellation & Progress Telemetry**:
   - Add an `OperationCancelledError(RuntimeError)` exception and per-scope cancellation flag (`request_progress_cancel()`, `is_progress_cancelled()`, `check_progress_cancelled()`) in [`progress_tracker.py`](../ebenezer/progress_tracker.py), exposed in `get_progress_snapshot()` via `"cancellable": bool` and `"cancel_requested": bool`.
   - Add `POST /api/progress/cancel` (`async def` on the FastAPI event loop in [`main.py`](../ebenezer/main.py) so it responds immediately while a worker thread is solving).
   - Inside the backward age loop of `solve_backward_induction` ([`dp_stage1_tensor.py`](../ebenezer/finance/dp_stage1_tensor.py)), the year loop of `solve_beneficiary_window_4d` ([`dp_beneficiary_window.py`](../ebenezer/finance/dp_beneficiary_window.py)), and the forward age loop of `run_tube_solve_withdrawal` ([`dp_backward_optimizer.py`](../ebenezer/finance/dp_backward_optimizer.py)):
     * Invoke `cancel_check()` at the top of every age/year iteration;
     * Wire `check_superseded` from `GET /api/dashboard?prewarm=1` into `cancel_check` so stale background prewarms abort within `< 150 ms` (one age step) when a user enters back-to-back register transactions;
     * Emit determinate per-age `update_progress` percentages during explicit `"high"` solves (`"Refining multi-year tax & healthcare plan (Age 72 → 58)…"`).
   - If `OperationCancelledError` is raised during an explicit `"high"` request, guarantee zero partial/corrupted entries are stored in `decumulation_cache` or `_DASHBOARD_PAYLOAD_CACHE`, log at `logger.info` (never `logger.error`), and return `HTTP 499` (or `{"cancelled": True}`) so the client cleanly keeps its existing rendered `Projections` state.
2. **UI Placement (`Projections` Header / Conversion Controls + Global Busy `Cancel`)**:
   - Accept optional `dp_precision: Optional[str] = Query(default=None)` (`"standard" | "high"`) on `GET /api/dashboard` (and `GET /api/export/projections-schedule.csv`), normalized through `_normalize_dashboard_profile_overrides` (without mutating `user_profile` or SQLite).
   - Expose canonical metadata on `widgets.decumulation_tax_projection`:
     * `"dp_precision"`: `"standard"` or `"high"` (reflecting the actual active Stage-1 tier used, including sticky `"high"` hits, or `"not_applicable"` when `do_conversions == False` and no expiring Beneficiary Traditional IRA exists).
     * `"dp_can_refine"`: `bool` (`True` whenever Bellman DP optimization is active for the plan).
   - On the `Projections` tab ([`proj_decumulation_and_capex.js`](../ebenezer/static/js/projections/proj_decumulation_and_capex.js) + [`tab_projections.js`](../ebenezer/static/js/tab_projections.js)), when `dp_can_refine` is `True`:
     * Render a compact plain-English control + info popover explaining that `Standard` runs fast daily updates while `High Precision` evaluates a finer multi-year balance and `$250` conversion grid (staying active across routine checking/card entries until plan assumptions change).
     * When `dp_precision == "standard"`, show an actionable `"High-Precision Pass"` button; when `dp_precision == "high"`, display `"High Precision Active"` (disabled/checked state so users see the refined policy is still in effect).
   - In [`index.html`](../ebenezer/templates/index.html) (`#global-busy-banner`, which sits outside `inert` `.app-main`/`.app-tabs`) and [`eb_dialogs_and_sync.js`](../ebenezer/static/js/eb_dialogs_and_sync.js), add a `Cancel` button shown strictly when `withGlobalBusy` is invoked with `{ cancellable: true }` (or `snap.cancellable === true`), aborting the client `fetch` (`AbortController`) and posting `/api/progress/cancel`.

---

## 4. Verification & Adversarial Test Matrix

1. **Tight-Envelope Mathematical & Cliff-Accuracy Oracle (`tests/test_dp_precision_and_caching.py`)**:
   - Prove on a multi-cliff MFJ ACA `§36B` → IRMAA → RMD household that tight-envelope `"standard"` (`26 × 26 × 16`) resolves the Age-60 ACA cliff accurately (eliminating the legacy `$325k` bloated-ceiling smear), satisfies `verify_trajectory_invariants` and `optimization_alpha >= 0.0` under `optimization_goal == "heirs"`, and agrees with `"high"` within `< 0.25%` of `terminal_wealth_optimal`.
   - Prove extremum corners (`$0` balances, `$50M` high-net-worth balances triggering or avoiding `GridCeilingExceededException` cleanly, `taxable_basis_pct ∈ {0.0, 50.0, 100.0}`, `cash_percent_cash ∈ {0.0, 0.5, 1.0}`, `spending_policy ∈ {"fixed", "dynamic"}`, Rule 72(t) SEPP, `MFJ` + single-filer `MFS`/`Single`/`HOH`, survivor transitions, and 4D expiring Beneficiary Traditional IRAs).
2. **Stage-1 Cache Reuse & Sticky High-Precision Lifecycle Test**:
   - Run `"high"` precision on a household plan (`dp_precision == "high"`), then insert a `$45.12` checking expense and a `$128.40` credit-card charge, rebuild the dashboard payload with default `"standard"`, and assert:
     * Zero additional `solve_backward_induction` calls occurred (`Stage-1` cache hit count incremented by `1`, miss count `+0`);
     * Returned `ending` and Year-0 balances reflect the exact `-$173.52` cash delta to the cent (`$0.01`) and pass `verify_trajectory_invariants`;
     * Returned `widgets.decumulation_tax_projection.dp_precision == "high"` (sticky preservation).
   - Mutate a structural input (`filing_status`, `state`, or `+$600,000` balance jump crossing a `$250k` envelope quantum) and assert clean fallback to `"standard"` (`dp_precision == "standard"`).
3. **Cooperative Cancellation & Prewarm Supersession Test**:
   - Trigger `cancel_check` mid-solve inside `solve_backward_induction` and `solve_beneficiary_window_4d`, asserting `OperationCancelledError` aborts within 1 iteration, leaves zero poisoned entries in `SingleFlightState` / LRU caches, and leaves subsequent `"standard"` and `"high"` solves 100% deterministic.
4. **GUI, Antagonistic DP Fuzzers & Structural Gates**:
   - Register new controls in `REGISTERED_APP_CONTROLS` ([`tests/_gui_dom_harness.py`](../tests/_gui_dom_harness.py)), add GUI behavioral tests in [`tests/test_gui_projections.py`](../tests/test_gui_projections.py) (including plain-English jargon guard, zero raw `#hex` in JS, and `Cancel` recovery without leaving `.app-main` `inert`), pass `scripts/run_affected_tests.py --gui`, and explicitly run the deferred DP/tax convergence fuzzers ([`tests/test_antagonistic_decumulation.py`](../tests/test_antagonistic_decumulation.py) and [`tests/test_antagonistic_tax_engine_convergence.py`](../tests/test_antagonistic_tax_engine_convergence.py)) across `N − 2` cores.
