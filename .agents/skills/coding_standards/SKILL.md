---
name: coding_standards
description: Project-wide coding standards, financial calculation integrity, multi-user SQLite concurrency rules, error handling, and the Four-Phase Recursive Adversarial Audit Protocol for Ebenezer Money.
---

# Ebenezer Money Coding Standards & Adversarial Audit Protocol

I maintain this skill to define the mandatory coding standards, standalone `ebenezer/finance/*` architecture & extension rules, financial calculation integrity invariants, error-handling conventions, testing protocols, and the **Recursive Adversarial Audit Protocol (RAAP)** for Ebenezer Money.

---

## 1. Core Engineering Invariants

1. **Fail Fast & Clear**:
   - Prefer explicit exceptions (`ValueError`, `RuntimeError`, `ConflictError`) over silent recovery or partial data corruption. If required price series, tickers, or schema fields are missing or unaligned, fail immediately.
2. **Zero-Hardcoding & Zero-Fallback Rule (Data, APIs & Templates)**:
   - **Simulation & Dashboard Data**: Never hardcode numerical simulation results, survival probabilities, drawdown figures, tax amounts, or CapEx run-rates. All metrics must be computed live from authoritative engines (`ebenezer/finance/*`, `ebenezer/capex_engine.py`, `ebenezer/db/*`, `ebenezer/database.py`). Never use `dict.get(k, fallback_value)` with dummy numerical estimates to mask missing simulation outputs.
   - **Prohibition on Inline Presentation Fallbacks**: HTML and client-side presentation layers MUST NEVER contain defensive conditional patch expressions to paper over missing or drifted backend fields.
   - **Data Layer Authority**: Backend engines, SQLite repository functions, and Pydantic models (`ebenezer/models.py`) must guarantee clean, canonical, validated fields before returning payloads to templates or snapshot files.
   - **Zero Fictitious Horizon & Zero Extrapolation**: Never extrapolate asset maturities, yields, or historical price series beyond physical instruments or prior to empirical inception dates.
   - **Single Shared Trajectory Matrix Across Linked Views**: Whenever a card or tab displays a fan cone, a threshold-crossing distribution/histogram, and a headline summary KPI for the same quantity (such as `Time-to-FI` or retirement survival), all three outputs MUST derive from **one** shared simulation trajectory matrix so visual crossings and numeric readouts agree to the exact year and dollar.
3. **Self-Contained Architecture & Backup-Before-Edit**:
   - `Ebenezer Money` is 100% self-contained inside `ebenezer/*` with zero external repository imports.
   - Before modifying SQLite DDL, statement importers, or batch register mutations, back up or copy active household `.db` datafiles (or export an `ebenezer_backup_v1` JSON snapshot) and verify migrations in hermetic `tmp_path` fixtures first.
4. **Single Canonical Source of Truth Import & Constants Mandate**:
   - Import symbols directly from their authoritative defining module (`ebenezer.config` for application constants, `ebenezer.models` for `build_user_input_bounds_payload`, `ebenezer.text_keys` for NFC text keys, `ebenezer.tx_type_inference` for transaction-type inference, `ebenezer.canonical_import` for external import batches, `ebenezer/static/js/eb_dialogs_and_sync.js` for client-side dialog account `<select>` filtering, `ebenezer.finance.core` and `ebenezer.finance.decumulation_cone_engine` for return/risk/cone primitives, `ebenezer.finance.tax_engine` for statutory tax primitives, and `ebenezer.db.*` inside internal modules with `ebenezer.database` preserved as the public re-export facade).
5. **Canonical Metric Keys & Zero Dual-Alias Fallbacks**:
   - Expose portfolio comparison metrics under single canonical key names (`cagr`, `volatility_sigma`, `max_drawdown`, `sharpe_ratio`, `sortino_ratio`, `time_in_market`) and sample badge metrics under their canonical keys (`window_label`, `start_date`, `end_date`, `sample_years`, `limiting_ticker`, `historical_cagr_pct`, `historical_volatility_sigma_pct`, `applied_return_haircut_label`, `applied_return_haircut_pct`, `effective_projection_cagr_pct`, `trend_rule`). Never emit duplicate legacy alias keys in the same dictionary payload.
6. **Zero Data Truncation, Sampling, or Downsampling in Financial, Accounting, Export & Count Calculations**:
   - Performance optimizations (`LIMIT`, `per_account_limit`, client-side `.slice()`, lightweight state endpoints) MUST strictly bound rendered UI page slices and NEVER truncate, cap, or sample rows behind any account cash/share balance, running cash column, cost basis, `TWR`/`XIRR` or backtest return, `MA`/`SMA`/`MMA` full-resolution daily EOD evaluation ([`ebenezer/finance/portfolio_engine.py`](../../../ebenezer/finance/portfolio_engine.py)), 12-month/YTD/Sankey cash-flow sum, statutory tax/RMD/wash-sale calculation, reconciliation preview/commit, CSV/JSON export, or row-count total (`total_count`, `superseded_transaction_count`, `hidden_after_end_count`).
   - Achieve sub-second latency through indexed set-based SQL (precomputing split-mirror IDs once per query, per-ticker reverse Primary-Key `(ticker, price_date DESC)` index seeks across `market_prices` queries with zero `ROW_NUMBER() OVER (...)` temp B-tree scans, passing precomputed `ledger` dicts across sibling helpers, registering Unicode `EB_LOWER` via `ebenezer.text_keys.normalize_text_key` in `get_db_connection()`, and evaluating all register `bucket`, exact-category, and tokenized `search` filters in untruncated SQL `COUNT(*)` + paginated `SELECT`).
7. **Self-Documenting Unpacking, Scoping & Function Promotion Standard**:
   - Unpack structured tuples with descriptive variable names (`for rate, limit in brackets`) rather than raw index lookups (`b[0]`, `b[1]`).
   - Avoid arbitrary hardcoded string slice offsets; use structured parameters, regex, or helper functions.
   - Prefix module-internal helpers strictly with `_` and NEVER import `_`-prefixed symbols or access `mod._private` attributes across modules; promote any helper shared across modules to a clean public name. Public library functions in `ebenezer/finance/*` must include full type hints, docstrings, explicit `ValueError` validation on invalid inputs, and dedicated unit tests in `tests/`.
8. **Workspace Environment Execution (`.venv` Mandate)**:
   - All scripts, tests, linters, and tools must execute inside the workspace virtual environment (`.venv/bin/python`, `.venv/bin/pytest`, `.venv/bin/python -m autoflake`).
9. **Mandatory Test Authoring, `N − 2` Core Parallelism & 3-Tier Deterministic Test Runner (`dev` / `--gui` / `--release`)**:
   - Write or update corresponding unit/integration tests in `tests/` covering `$0` balances, negative values, cent-rounding/split conservation edge cases, and concurrent or duplicate write requests. Always run parallel test suites across **all but 2 CPU cores** (`max(1, os.cpu_count() - 2)`, e.g. `-n 6 --dist worksteal` on an 8-core machine, computed automatically by `scripts/run_affected_tests.py`).
   - **Tier 1 (`scripts/run_affected_tests.py`)**: Runs AST-affected `-n $((CORES - 2)) --dist worksteal` unit/API tests, deferring GUI suites, release E2E tiers (`tests/e2e/test_e2e_tier*`), fuzzing suites (`test_antagonistic_*`), and `test_guides_shard_*` (unless guide inputs changed).
   - **Tier 2 (`scripts/run_affected_tests.py --gui` — Additive Superset)**: Run **ONLY** when UI files (`index.html`, `styles.css`, or `ebenezer/static/js/**/*.js`) changed, and **strictly once at final batch completion**. Because `--gui` includes Tier 1 backend tests plus the 11 GUI suites, **never** run `run_affected_tests.py` and `run_affected_tests.py --gui` back-to-back: run `run_affected_tests.py --gui` once, or run `run_affected_tests.py --gui-only` if Tier 1 already passed.
   - **Tier 3 (`scripts/run_affected_tests.py --release`)**: Runs all unit, fuzzing, guide-shard, GUI, and Playwright/CDP E2E suites across all-but-2 CPU cores strictly before bumping a SemVer release or when explicitly requested. If UI files changed since the last green GUI run, run `--gui-only` before launching `--release`.
   - **Fast `--lf` Remediation After Spine Sweeps**: When shared spine edits expand `run_affected_tests.py` to `50+` files and fail on isolated tests, remediate using `.venv/bin/python -m pytest --lf -n $((CORES - 2)) --dist worksteal` plus only edited test files.
   - **Behavior-First Tests & Golden/Characterization Snapshot Immutability**: Never write tests that regex-search or assert literal source text in `styles.css` or `Dockerfile`—assert rendered layout/geometry or runtime behavior instead. Outputs in `tests/fixtures/golden/` (`22` snapshots) and `tests/fixtures/characterization/` (`5` matrices) must remain unchanged unless an intentional behavioral correction is approved before landing.
10. **Hermetic Test Isolation & Split `user_today()` vs. `eastern_today()` Clocks**:
    - Tests must never touch `~/.ebenezer/files/*.db`, live `dashboard_snapshot.json`, Google Drive sync directories, or external network APIs; use isolated `tmp_path` fixtures defined in [`tests/conftest.py`](../../../tests/conftest.py) with household calendar dates, `Upcoming` cutoffs, `YTD`/`1Y`/`MTD`/`QTD` ranges, CapEx accrual, wash-sale windows, and tax years computed via `user_today(user_timezone)`, while keeping `eastern_today()` / `NYSE_TZ` strictly for NYSE market sessions and `16:20` / `13:20 ET` EOD settlement (`ebenezer/finance/date_utils.py`, keeping `utc_now_iso()` strictly for persisted ISO-8601 audit timestamps; direct calls to `date.today()`, `datetime.today()`, `pd.Timestamp.now()`, no-arg `.astimezone()`, or `datetime.now(...).date()` / `.year` outside `date_utils.py` are forbidden by AST guard).
11. **HTTP 4xx Client Error Logging Severity Invariant**:
    - Expected client-side HTTP errors (`400 Bad Request`, `404 Not Found`, `409 Conflict`) MUST NEVER be logged via `logger.error(...)`; log expected 4xx conditions at `logger.warning(...)` or `logger.info(...)` and reserve `logger.error(...)` for unexpected 5xx exceptions.
12. **Zero Backward-Compatibility Shims, Dead Code Prohibition & DRY Single-Algorithm Mandate**:
    - Delete obsolete internal functions, pre-`0.10.0` migration functions, unused routes, or config constants rather than leaving dormant flags, unused aliases, or `pass` stubs.
    - **DRY Single-Algorithm Consolidation Over N-Way Alignment**: Never maintain `≥ 2` duplicate implementations of the same calculation, classification, normalization, or validation rule. Extract **1 canonical function** imported by all callers; maintain separate implementations strictly where physical execution substrates differ (SQL `query_transactions` vs. client JS `register_filter_sort.js`, Python `text_keys.py` vs. JS `eb_text_key.js`, or scalar Python vs. vectorized NumPy 3D/4D tensor kernels), enforced by `< 2s` differential parity and AST gates (`tests/test_module_cohesion_and_dag.py`).
    - **SQLite DDL Safety**: Never use `ALTER TABLE ... ADD COLUMN ... NOT NULL DEFAULT '<val>' REFERENCES ...` in SQLite, and never swallow migration failures inside bare `except sqlite3.Error: pass`.
13. **Server-Side 64-Bit Python Financial Logic & Zero Client-Side Math Mandate**:
    - All statutory tax modeling, CapEx run-rate amortization, cash-flow scheduling, `MA`/`SMA`/`MMA` trend simulation, Monte Carlo wealth cones, and 5-stage lifecycle calculations MUST execute strictly in canonical Python (`ebenezer/finance/*` + `ebenezer/capex_engine.py`). Client-side JavaScript (`ebenezer/static/js/**/*.js`) is restricted to DOM interaction, modal/busy state, API transport, and rendering.
14. **Mathematical Label Precision Rule**:
    - Every UI label, badge, and tooltip must match the underlying mathematical formula and units (`$`, `%`, `Yrs`), distinguishing decimal rates (`0.04`) from percentage values (`4.0%`).
15. **Safe Local Git & Remote Push Guardrail**:
    - Local branches, commits, and merges are permitted after verification passes; never execute `git push` or destructive resets without explicit user instruction. See [git_workflow](../git_workflow/SKILL.md).
16. **4-Digit Birth Years (`birth_year`, `spouse_birth_year`) Over Drifting Integer Ages**:
    - Persist 4-digit calendar birth years (`birth_year`, `spouse_birth_year`) rather than static integer ages or fabricated `YYYY-01-01` dates. Derive tax-year age dynamically as `current_year - birth_year` using `user_today(user_timezone).year` (matching IRS December-31 tax-year rules in the household's configured IANA time zone), and shift `birth_year` fixtures dynamically in `shift_sample_dates()`.
17. **Native Yahoo Finance TLS Impersonation (`curl_cffi`), Single Live-Request Gate, Settled `≤ 16:20 ET` Daily Closes & Zero Bundled `.gz` Prices**:
    - Production builds ship **zero** stock/ETF `.gz` files in `ebenezer/data/` (`tests/fixtures/real_eod_prices.json.gz` is test-only via `EBENEZER_OFFLINE_EOD_PATH` under `EBENEZER_OFFLINE_MARKET_DATA=1`). Every live Yahoo request and automatic scheduler poll in [`ebenezer/market_data.py`](../../../ebenezer/market_data.py), `ebenezer/db/backup_io.py`, and `ebenezer/scheduler.py` MUST check `yahoo_live_requests_allowed()`, filter `market_prices` (`source = 'eod'`) strictly to settled NYSE sessions (`<= 16:20 ET` or `13:20 ET` on early-close days) while isolating open-session quotes/5m bars in `intraday_quotes` and `intraday_session_bars`, refresh post-2000 3-month Treasury yields via settled Yahoo `^IRX` with zero runtime FRED API keys, and skip synthetic `MD_*` IDs, `'unavailable'` symbols, money-market cash sweep tickers, and 9-character CUSIPs prior to network requests.
18. **Post-Save Disk Re-Verification When Concurrent IDE Saves Occur**:
    - Whenever IDE file-overwrite warnings or concurrent buffer saves occur during a test run, inspect on-disk files (`git diff` / `read_file`) and re-run `.venv/bin/python scripts/run_affected_tests.py` *after* the latest file modification timestamp.
19. **Dual-Layer Financial Precision, Finite Pydantic v2 Schemas & SQLite Content Idempotency**:
    - **Cent-Exact Register Boundaries vs. 64-Bit Vectorized Simulation**: Enforce integer-cent / `decimal.Decimal` (`ROUND_HALF_EVEN` / cent-exact `round(..., 2)`) conservation at register accounting, `transaction_splits` (`Σ split.amount == tx.amount`), statement reconciliation, and `CanonicalStatementBatch` import boundaries. Keep 64-bit IEEE-754 `float64` / vectorized `numpy` arrays across `ebenezer/finance/*` engines (exact cents to `$90T` at C/SIMD speed).
    - **Single-Owner Finite Pydantic v2 Bounds**: Reject `NaN`, `Inf`, `bool`-as-numeric, and out-of-bounds inputs on all FastAPI models (`ebenezer/models.py`, `HTTP 422`), exposing all UI input bounds via `build_user_input_bounds_payload()` (`WC.bounds`) with zero static bound attributes in `index.html` or JS templates.
    - **Local SQLite WAL Concurrency & Content-Based Idempotency**: Serialize writes via `DB_WRITE_LOCK` (`with get_db_connection(..., write=True)`), enforce `expected_version` (`ConflictError` -> `HTTP 409`), and guarantee idempotency via deterministic SHA-256 `compute_transaction_fingerprint` `UNIQUE` indexes.
    - **Explicit SQL Column Constants for Shared `sqlite3.Row` Helpers**: Any helper reading `sqlite3.Row` mappings from `≥ 2` SQL call sites (`SPLIT_VALUATION_SQL_COLS`) MUST define a shared `SELECT` column-list constant and assert required keys upfront on non-empty inputs.
    - **`State × Operation` Pre-Assignment & Dual Split-Transfer Conservation**: Match multi-representation sync, merge, and reconcile routines in deterministic priority passes (`exact unmirrored cents → exact mirror cents → remaining unmirrored → remaining mirror → insert_new` in `_sync_split_rows_and_mirrors`), and strip `transfer_account_id` on selective backup/merge restores only when `raw_transfer_tx_id is not None and mapped_transfer_tx_id is None` (or `mapped_transfer_account_id is None`).
20. **Third-Party Package Import, Lockfile & Vendored Asset License Gate (`docs/THIRD_PARTY_LICENSES.md`)**:
    - Every third-party Python package imported across `ebenezer/`, `scripts/`, or `tests/`, declared in `pyproject.toml`, pinned in `requirements.lock`, or vendored into `ebenezer/static/vendor/` or `tests/fixtures/` MUST satisfy Ebenezer Money LLC's permissive SPDX allowlist (`MIT`, `MIT-0`, `MIT-CMU`, `BSD-2-Clause`, `BSD-3-Clause`, `Apache-2.0`, `ISC`, `PSF-2.0`, `0BSD`, `Zlib`, `CC0-1.0`, plus unmodified `certifi` under `MPL-2.0` §3.3), banning `GPL-*`, `AGPL-*`, `LGPL-*`, `SSPL-*`, `EUPL-*`, `CC-BY-SA-*`, `CC-BY-NC*`, `Commons Clause`, `BUSL-*`, and `PolyForm-*`, with [`docs/THIRD_PARTY_LICENSES.md`](../../../docs/THIRD_PARTY_LICENSES.md) updated in the same commit (`tests/test_license_compliance.py`).
21. **First-Principles Outcome Design, `1%` Materiality Gate & Pure-Register Parsimony**:
    - Derive user outcomes directly from empirical register history without copying clerical chores (`scheduled_transactions`, monthly envelope rollovers, manual row clearing, or `SpecID` lot ledgers) or adding shadow override columns for unlinked bookkeeping.
    - **Materiality Gate**: Always fix `$0.01` backward-looking register/split/reconcile defects, crashes, data loss, and broken UI controls regardless of `%` size. On forward projections and operational timing corners, fix `≥ 1%` precision errors directly, raise `< 1%` items during review with a `%`/`$` estimate rather than auto-fixing, and document declined `< 1%` items via `# Intentional simplification (<1% impact): ...` at the code site.
22. **Explicit Temporal/Lifecycle Scope, All-or-Nothing Bootstrap & Zero Phantom Defaults**:
    - Seed blank `user_profile` household dollar fields to `$0.0`, apply `Starting Estimates` strictly all-or-nothing while `register_history_months < bootstrap_threshold_months`, separate pre-retirement working cash flows from post-retirement `retirement_spend_mode` / `planned_retirement_spend`, and label exact statutory calendar years on lookbacks (`2024 Form 1040 MAGI for 2026 Medicare IRMAA`).
23. **Single-Source Semantic Versioning (`SemVer`) & Clean `0.10.0` Schema Baseline**:
    - `ebenezer/__init__.py` (`__version__`) is the sole version literal in the repository, read dynamically by `pyproject.toml`, `ebenezer/config.py` (`APP_VERSION`), `system_state.app_version`, and `export_backup_dict()`.
    - `0.10.0` is the clean SQLite baseline (`DB_SCHEMA_MIGRATIONS = ()`; `stored_sem < (0, 10, 0)` raises `DatabaseVersionError`; patch-only `0.10.x -> 0.10.0` rollbacks are permitted). Any SQLite schema change requires 4-mode `ebenezer_backup_v1` round-trip tests (`replace`, `new_file`, `merge`, `replace_accounts`), and post-launch schema upgrades must register `(target_semver, migration_fn)` in `DB_SCHEMA_MIGRATIONS` and write an atomic `<db>.bak.<stored>` snapshot via `sqlite3.Connection.backup()` under `DB_WRITE_LOCK`.
24. **Module Cohesion & File-Size Budget (`< 2,000` Target / `3,500` Ceiling)**:
    - Target `≤ 2,000` lines for production modules (`≤ 2,500` for test modules) and extract along clean acyclic domain seams before exceeding `3,500` lines (`tests/test_module_cohesion_and_dag.py`), never splitting a cohesive mathematical kernel into arbitrary `part1`/`part2` shards. Never raise a numeric line-count cap in `tests/test_module_cohesion_and_dag.py` (`explicit_caps` or global ceiling) without explicit user approval — extract a cohesive domain submodule instead.
25. **Producer-Default Oracles, Non-Degenerate Fixtures, Stateful Lifecycles & Twin-Path Parity**:
    - Drive oracle tests through real importer/UI producer defaults, non-degenerate prices (`close_price != adj_close`), percentage-unit rates (`state_tax_rate=4.4` with `100×` magnitude checks), interior phaseout bands across `1`-senior and `2`-senior `MFJ` plus `MFS`/`Single`/`HOH` (`has_partner=False` folding residual `person_2`/`joint` accounts) and survivor transitions, post-import user-mutation → re-import → reconcile → restore lifecycles, and extremal boundary corners `(taxable_basis_pct ∈ {0.0, 50.0, 100.0}) × (cash_percent_cash ∈ {0.0, 0.5, 1.0})`. Pair every structural rule fix with a `< 2s` AST or differential parity gate.

---

## 2. Quantitative, Voice & Formatting Standards

* **Anti-AI Developer Voice & Canonical Terminology**:
  - Maintain a direct 1st-person singular developer/quant voice (`"I"`) across documentation and narrative text; never drift into `"we"` or `"our"`.
  - Ban LLM clichés (*delve, testament, landmark, decisively, robust, tapestry, beacon, paramount, holistic, multifaceted, game-changer, whipsaw drag, demystify, furthermore, moreover, ultimately*), transition adverbs (*Crucially, Notably, Importantly, Conversely, Consequently, Intriguingly, Fundamentally, Undeniably*), `"not just X—it is Y"` frames, and presenter signposts.
  - **Avoid Structural AI Prose Tells**: Beyond single-word bans, rewrite any draft that falls into four recurring LLM cadence patterns:
    * Symmetrical `- Label: feature-soup` bullet walls (4+ consecutive bullets opening with `Title Case Noun Phrase:` followed by a dense comma list) → write short, natural 1–3 sentence paragraphs instead.
    * Generic brochure headers (*Core Capabilities*, *Where It Fits*, *Key Features*) → use plain sentence-case README headings or drop the header.
    * Repeated `"zero X, zero Y, zero Z"` rule-of-three triplets → state facts plainly (*no cloud accounts*, *read-only*, *plain SQLite*).
    * Mid-sentence em-dash parenthetical overuse → prefer periods or parentheses in prose.
  - **Banned Terms & Canonical Replacements** (across UI copy, tooltips, comments, and docs):
    * ❌ **"research-grade"** → *data-driven*, *interactive*, *statutory*, or *simulation*.
    * ❌ **"regime" / "market regime" / "regime shifts"** → *shifts*, *conditions*, *macro environment*, *trend shifts*, or *market state*.
    * ❌ **"deep-dive"** → *guide*, *analysis*, or *breakdown*.
    * ❌ **"real-time"** (for EOD/polled data) → *end-of-day*, *current*, *polled*, or *live register*.
    * ❌ **"tactical dispatches"** → *model updates* or *notes*.
    * ❌ **"systematic/trend/strategy overlay(s)" / "quantitative/mathematical framework"** → *trend following*, *trend rules*, *trend filter*, *model logic*, *math*, or *simulation*.
    * ❌ **"structural"** (for trend/returns) → *long-term trend*, *total return*, or *underlying*.
    * ❌ **"secular"** (for horizons `< 10` years) → reserve strictly for `10–30+` year horizons.
    * ❌ **"arbitrage" / "tax arbitrage" / "account arbitrage"** → *tax rate spread*, *tax rate differential*, *marginal-to-effective rate gap*, *asset location*, or *account structuring*.
    * ❌ **"Simple Moving Average"** (for `SMA`) → in Ebenezer Money, `SMA` is **Single Moving Average (SMA)** (250d excess-return band + stop), `MMA` is **Multi-Moving Average (MMA)** (3-band ~3m/~6m/~1y ensemble + stops in `strategies.json`), and `MA` is **50/200-Day Moving Average** crossover.
* **Universal Native Unicode Math (Zero-LaTeX)**:
  - Format all formulas using clean native Unicode symbols (`≈`, `×`, `÷`, `²`, `³`, `¹⁰`, `≤`, `≥`, `μ`, `σ`, `±`, `√`, `·`, `Δ`, `Σ`) and super/subscripts (`(1 + r)¹⁰`, `g ≈ μ - σ² / 2`).
  - Strictly forbid LaTeX syntax or delimiters (`\(`, `\)`, `\[`, `\]`, `$$`, `$...$`). Reserve single `$` strictly for financial currency values (`$100,000`, `$50,000/yr`).
* **Markdown Spacing & Indentation Hygiene**:
  - Surround headings (`#`, `##`, `###`) with blank lines, precede lists following prose with a blank line, indent sub-bullets by multiples of 4 spaces, and ensure all links resolve cleanly.

---

## 3. Four-Phase Mathematical, Statutory & End-to-End Architectural Audit Protocol (RAAP)

Every pre-completion check is **adversarial and recursive**—do not rely on green automated tests alone.

### A. 5-Dimension Working Tree Forensic Audit (`git diff HEAD`) & Convergence Loop

1. *Workspace Diff & Reach Analysis*: Inspect `git diff HEAD` line-by-line and trace every modified function, route, Pydantic schema, or constant across all callers (`ebenezer/main.py`, `snapshot_sync.py`, `ebenezer/static/js/**/*.js`, and `tests/*`), verifying doc sync strictly when architecture, schema, API/backup/CSV, packaging/security, module-layout, or math/statutory invariants changed ([self_documentation](../self_documentation/SKILL.md)).
2. *Logic, Financial Math & Edge-Case Failure Modes*: Trace `t + 1` Next-Day Open transition timing, common sample alignment, CapEx run-rate vs. per-age schedule boundaries, and two-person statutory tax cliffs against empty/zero/extreme inputs.
3. *Downstream Client, Composed Copy, Wall-Clock Truthfulness & Multi-Device UI Integrity*: Verify `index.html` and `ebenezer/static/js/**/*.js` render cleanly without producer+template string duplication, evaluate `"Today"`/`"Current"`/partial-horizon visuals across all 4 NYSE session states, lock async mutations with `withGlobalBusy` + `inert`, confirm destructive deletes via modal confirmation, and preserve `expected_version` optimistic concurrency and `state_revision` polling.
4. *Fact-Checking & Ground-Truth Parity*: Verify every displayed metric and test assertion against independent canonical calculations (`ebenezer.finance.core`, `ebenezer.finance.tax_engine`, `ebenezer.capex_engine`).
5. *Repository Coding Standards & Static Compliance*: Verify zero unused imports (`autoflake --check`), module cohesion and acyclic DAG compliance (`tests/test_module_cohesion_and_dag.py`), third-party license compliance when `tests/test_license_compliance.py` is present, Unicode math, and anti-AI voice compliance.

* **RC Churn Freeze & Triage**: During RC stabilization, restrict edits to surgical bug fixes (`10–50` lines) separated from repo-wide refactors, and separate `P0/P1` realistic workflow defects from `P2` synthetic corners.
* **Recursive Convergence Exit Condition**:
  - *Pass 1 Zero-Defect Fast Exit*: If Pass 1 finds **0 material defects**, report **CONVERGED — READY TO COMMIT** directly on **Pass 1** with 0 edits.
  - *Autonomous Remediation*: If material defects exist, fix them, add regression tests, run `scripts/run_affected_tests.py`, and repeat Pass `K + 1` until **EXACTLY ZERO new material defects, ZERO code edits, and 100% test passes**, then output the **Convergence Ledger**:

| Pass | Audit Scope | Defects Found | Remediations Applied | Test Suite Status | Snapshot/Viewer Sync | Pass Verdict |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Pass 1 | Full `git diff HEAD` audit | 0 material defects | None (0 edits) | All tests passed | 100% sync | **CONVERGED — READY TO COMMIT** |

### B. Phases 1–4 Domain Checkpoints

* **Phase 1 — End-to-End Plumbing & Concurrency**: Trace `HTML Form / <dialog>` -> `JS Controllers` -> `FastAPI Route` -> `Pydantic Schema` -> `SQLite WAL Repository` -> `Finance / CapEx Engines` -> `Snapshot Assembler`, confirming `with get_db_connection(..., write=True) as conn:`, `expected_version` (`HTTP 409`), `version + 1`, and `bump_state_revision`.
* **Phase 2 — Statutory Tax & CapEx Rigor**: Confirm `capex` / `qcd` exclusions from raw 12M core spend, active recurring amortization in `calculate_normalized_run_rate()`, exact per-age outlays/windfalls/QCDs in `build_lumpy_capex_schedule()`, and two-person OBBBA 2026 stacking (`$6,000` Senior Bonus, LTCG, `3.8%` NIIT, IRC §86 SS, ACA §36B vs. Medicare IRMAA 2-year lookback, non-aggregated `401(k)`/IRA RMDs, and Rule 72(t) SEPP).
* **Phase 3 — Cross-Engine Consistency & Domination**: Confirm IRC §1012 underwater cost-basis conservation (`0.0 ≤ taxable_basis ≤ pre_draw_basis + taxable_additions`), cash conservation across mixed-age ACA/Medicare transitions, and `optimization_alpha ≥ 0.0` under `optimization_goal == "heirs"`.
* **Phase 4 — Physical Boundaries & Static Gate**: Confirm non-negative liquid balances (`≥ 0.0`), zero-account empty plans, statutory age transitions (`50, 55, 59.5, 60, 62, 63, 65, 70, 72, 73, 75, 95`), `autoflake --check`, and `100%` green `scripts/run_affected_tests.py`.
