---
name: architecture_overview
description: High-level architectural topology, authoritative repository directory & key files map, unified Quicken-style single-register SQLite ledger, paired transfers, reconciliation, multi-user WAL concurrency, and dual-cadence polling lifecycle for Ebenezer Money. Mandatory reading before searching for existing code or creating new files.
---

# Ebenezer Money Architecture Overview

I built Ebenezer Money (`FSL-1.1-ALv2 — Copyright © 2026 Ebenezer Money LLC`) as a standalone local-first personal finance register wired directly into built-in 64-bit Python financial, trend-following, and statutory tax engines in `ebenezer/finance/*`.

Ebenezer Money runs on a single local execution stack (`FastAPI` + local `SQLite` in `WAL` mode + dual-cadence background scheduler) serving a 7-tab interface (`Overview`, `Accounts`, `Portfolios`, `Projections`, `Reports`, `Guides`, `Settings`, with `#portfolio` redirecting to `#portfolios` and `#retirement` redirecting to `#projections`) across `127.0.0.1` desktop and opt-in private LAN/Tailscale clients. For product decisions and architectural contracts, consult [`DESIGN.md`](../../../DESIGN.md).

---

## 1. Architectural Topology

```mermaid
graph TD
    classDef source fill:#1f2937,stroke:#3b82f6,stroke-width:2px,color:#fff;
    classDef db fill:#0f172a,stroke:#6366f1,stroke-width:2px,color:#fff;
    classDef engine fill:#065f46,stroke:#10b981,stroke-width:2px,color:#fff;
    classDef ui fill:#7c2d12,stroke:#ef4444,stroke-width:2px,color:#fff;

    ING_M["Manual Cash/Trade Entry & Reconcile"]:::source --> DB[("SQLite WAL Database (files/<slug>.db)")]:::db
    ING_MD["Backup & Archive Restore (moneydance_import.py + quicken_import.py + backup_io.py)"]:::source --> |CanonicalStatementBatch| DB
    ING_F["CSV/TSV & OFX/QFX Importers (ingestion.py + csv_profiles.py + ofx_parser.py)"]:::source --> |CanonicalStatementBatch + SHA-256 Dedupe| DB
    ING_S["SimpleFIN Bridge Read-Only Pull (simplefin_sync.py)"]:::source --> |CanonicalStatementBatch + SHA-256 Dedupe| DB
    MKT["Settled NYSE EOD & Intraday Poller (market_data.py + intraday_session.py)"]:::source --> DB

    FIN["Standalone Finance, Tax, DP & Trend Engines (ebenezer/finance/*)"]:::engine --> PORT["Portfolio Strategy & Drift Adapter (portfolio_engine.py + portfolio_comparison.py + allocation_drift.py)"]:::engine
    FIN --> DB
    FIN --> DECUM["Two-Person Withdrawal & Bellman DP Bridge (decumulation.py)"]:::engine
    FIN --> LIFE["Age-Free 5-Stage Life-Cycle Bridge (lifecycle.py)"]:::engine

    DB --> CAPEX["Big Purchases & Sinking-Fund Engine (capex_engine.py)"]:::engine
    DB --> PORT
    CAPEX --> DECUM
    DECUM --> LIFE

    CAPEX --> SNAP["9-Widget Payload & Snapshot Assembler (snapshot_sync.py)"]:::engine
    PORT --> SNAP
    DECUM --> SNAP
    LIFE --> SNAP

    DB --> REP["Declarative Built-In Reports Engine (ebenezer/reports/* + reports_repository.py)"]:::engine
    SNAP --> WEB["FastAPI 7-Tab App (main.py + api_profile_and_rules.py + api_exports_and_imports.py + api_reports.py)"]:::ui
    SNAP --> MCP["Read-Only Stdio MCP Server (ebenezer/mcp/* via --mcp / --mcp-redact-details)"]:::ui
    REP --> WEB
    REP --> MCP
    SNAP --> JSON["dashboard_snapshot.json (Local & Google Drive Sync)"]:::db
```

---

## 2. Core Architectural Invariants

1. **Standalone `ebenezer/finance/*` Engines & Self-Contained Package Boundary**:
   - `Ebenezer Money` is 100% standalone, housing all return/risk metrics (`core.py`), statutory tax (`tax_engine.py`, `state_tax_tables.py`), Constant-Risk Household Tax Location (`asset_location.py`), Bellman backward induction (`dp_backward_optimizer.py`, `dp_stage1_tensor.py`, `dp_beneficiary_window.py`), closed-loop stochastic guardrails cones (`stochastic_tax_engine.py`, `decumulation_cone_engine.py`), SORR (`sor_engine.py`), Time-to-FI (`time_to_fi_engine.py`), SWR sweeps (`swr_matrix_sweep.py`), and `t + 1` trend engines (`trade_engine.py`, `strategy_config.py`) natively in `ebenezer/finance/*` with zero external repository imports.
2. **Unified Single-Register Ledger, Split Transactions, Named Portfolios & Reconciliation (Decision 2)**:
   - All financial accounts live in `accounts` supporting 10 canonical types (`checking`, `savings`, `cash`, `taxable`, `traditional`, `roth`, `hsa`, `credit_card`, `loan`, `other_asset`), `owner` (`person_1`, `person_2`, `joint`), `portfolio_id` (foreign key to `portfolios`, defaulting to `"primary"` for investment types), `is_employer_plan`, `is_deductible_mortgage`, `apy_yield`, `is_closed` (`0` or `1`), Beneficiary IRA rules, and statement download/reconcile watermarks.
   - **Zero Separate `holdings` Table**: Every account's live Today-scoped (`posted_date <= today_iso`) cash balance, share count, **Average Cost** basis, and mark-to-market value derive chronologically from active (`reconcile_status != 'superseded'`) `transactions` and multi-leg `transaction_splits` (`round(Σ split.amount, 2) == round(tx.amount, 2)`) via `compute_account_ledgers()` in [`ebenezer/db/accounts_and_portfolios.py`](../../../ebenezer/db/accounts_and_portfolios.py) (re-exported by [`ebenezer/database.py`](../../../ebenezer/database.py)), while `running_cash_by_tx_id` steps across all active entries including future-dated upcoming rows.
   - **Day-0 Opening Setup & Statement-as-Truth Reconciliation** (`set_account_opening_setup`, `preview_account_reconcile`, `reconcile_account`, `restore_transaction`): Anchors Day-0 `opening_cash` and `shares_in` opening holdings at `min(earliest_non_opening_active_tx_date, as_of_date) - 1 day`, stamps `entry_source` (`'user_entered' | 'downloaded' | 'system_adjustment'`) and `reconcile_status` (`'active' | 'superseded'`), pairs manual vs. downloaded cash and minor-fee share trades across `[window_start, window_end]` while porting categories/memos/CapEx links/mirrors/splits, protects cutoff-window (`≤ 5d`) pending items, checks OFX `<INVPOS><UNITS>` holdings at unadjusted `close_price`, unwinds ported mirrors/splits cleanly on `restore_transaction`, and stamps `reconcile_bridge_window` on skipped-period cash/share bridges so late statement backfills self-heal automatically.
   - `compute_portfolio_buckets()` aggregates Today-scoped balances into `trad_bal` (plus `person_1_trad_bal`, `person_2_trad_bal`, and `1×` conserved prior-Dec-31 RMD bases across closed and in-kind rollover accounts), `roth_only_bal`, `hsa_bal`, pooled `roth_bal` (`roth_only_bal + hsa_bal` for Stage-1 DP while keeping `hsa_bal` separate for Stage-2 medical-first offsets), `roth_contribution_basis` and `< 5`-year `initial_unseasoned_conversions` (for pre-60 Form 8606 FIFO ordering), `taxable_bal`, `cash_bal`, `other_asset_bal`, `liability_bal`, `liquid_net_worth`, `total_net_worth`, `taxable_basis_pct`, per-bucket `stock_pct / bond_pct / cash_pct` weights, per-portfolio `ticker_dollars_by_bucket`, and deduplicated `upcoming_summary`.
3. **Canonical Read-Only Import Boundary & Single-Owner Inference (Decision 3)**:
   - All `6` external import adapters (`CSV`/`TSV` fingerprinted via [`ebenezer/csv_profiles.py`](../../../ebenezer/csv_profiles.py) across `fidelity_csv`, `schwab_csv`, `vanguard_csv`, `citi_csv`, `bofa_csv`, and `generic_csv` in [`ebenezer/ingestion.py`](../../../ebenezer/ingestion.py), `OFX`/`QFX` in [`ebenezer/ofx_parser.py`](../../../ebenezer/ofx_parser.py), [`ebenezer/moneydance_import.py`](../../../ebenezer/moneydance_import.py), [`ebenezer/quicken_import.py`](../../../ebenezer/quicken_import.py), [`ebenezer/simplefin_sync.py`](../../../ebenezer/simplefin_sync.py), and `ebenezer_backup_v1` in [`ebenezer/db/backup_validators.py`](../../../ebenezer/db/backup_validators.py) + [`ebenezer/db/backup_io.py`](../../../ebenezer/db/backup_io.py)) emit frozen `CanonicalStatementBatch` / `CanonicalRegisterDraft` / `CanonicalSplitDraft` records ([`ebenezer/canonical_import.py`](../../../ebenezer/canonical_import.py)) before writing to `ebenezer/db/*`, and all `7` entry paths (including manual CRUD) resolve `tx_type` and cash sign direction through [`ebenezer/tx_type_inference.py`](../../../ebenezer/tx_type_inference.py).
   - Every register entry computes a deterministic SHA-256 `fingerprint` (`UNIQUE` SQLite index) alongside immutable `raw_statement_fingerprint` and `raw_statement_amount` on downloaded rows. `.QIF` is intentionally excluded, and streaming upload readers cap `/api/transactions/*` at `64 MiB` and `/api/backup/*` at `256 MiB`.
4. **4-State Cash-Flow Telemetry, Unified SQLite `category_rules` Attribution, Sankey Conservation & `capex_items` Engine (Decisions 4, 5 & 5b)**:
   - **Single SQLite Attribution & Zero Duplicate Tagging (`category_rules`)**: Every transaction category—user-editable Spending (`flow_group` ∈ `{'essential', 'discretionary', 'non_recurring'}`), user-editable Income (`{'earned_income', 'social_security', 'pension_annuity', 'yield_income', 'other_inflow'}`), and protected `is_system = 1` Retirement Contributions (`contribution`, `nondeductible_ira_contribution`, `employer_match`), Retirement Distributions (`rmd`, `qcd`, `roth_conversion`, `sepp_distribution`, `taxable_withdrawal`), Yield (`dividend`, `interest`), and Ledger Mechanics (`transfer`, `split`, `opening`, `adjustment`, `reconcile_adjustment`, `investment`, `capex`)—lives in SQLite `category_rules` (`category_key`, `display_name`, `flow_group`, `tax_group` across 13 durable IRS schedule/form values including `'form_8606_nondeductible_ira'`, `'sched_c_business'`, and `'sched_e_rental'`, `annual_max_dollars`, `is_system`, `version`, `updated_at`), seeded idempotently from `CANONICAL_SEED_CATEGORIES` in `init_database()`. Core cash-flow telemetry, built-in reports, register SQL bucket filters, and frontend category pickers read `category_rules` directly with zero parallel hardcoded Python/JS category sets and zero duplicate synonym seed keys (normalizing `LEGACY_IMPORT_CATEGORY_ALIASES` strictly at external statement/archive/backup-restore boundaries).
   - Enforces an all-or-nothing 4-state cash-flow bootstrap (`starting_estimates`, `register_annualized`, `register_12m`, or `empty`), attributes paychecks and external 12-month retirement contributions per partner via `accounts.owner`, derives non-sheltered Schedule A baselines (`property_tax`, `charitable`, `medical`) directly from `category_rules.tax_group` in `$0.01` parity with `tax_deductions_and_contributions.py`, separates working spending from `retirement_spend_mode` (`match_current` vs. `planned_budget`), computes monthly **Checking Cushion** (`μ + 2 × σ`), and serves conserved Cash-Flow Sankey (`Σ sources == Σ destinations`) and time-series bars.
   - [`ebenezer/capex_engine.py`](../../../ebenezer/capex_engine.py) computes 64-bit pro-rata sinking-fund reserves (`balance_after_capex`), the **True Normalized Annual Run-Rate**, and per-age solver schedules (`age_spend_schedule`, `age_nontaxable_inflow_schedule`, and age-`70½+` IRA `age_qcd_schedule` under `funding_source == 'qcd'`).
5. **7-Tab Interface, 9-Widget Roster, Built-In Reports, Curated Guides & Age-Free 5-Stage Planning (Decisions 6, 8 & 9)**:
   - [`ebenezer/finance/lifecycle.py`](../../../ebenezer/finance/lifecycle.py) auto-detects the plan's age-free stage (**Accumulation**, **Pre-Retirement Transition**, **Early Retirement**, **Medicare & Conversion Window**, **Required Distribution Phase**) with optional `stage_override` (`0..5`).
   - `APP_TABS` exposes 7 tabs (`Overview | Accounts | Portfolios | Projections | Reports | Guides | Settings`): `CANONICAL_WIDGET_ROSTER` in [`ebenezer/config.py`](../../../ebenezer/config.py) maps 9 canonical widgets across `Overview`, `Accounts`, `Portfolios`, `Projections`, and `Settings`; `Reports` (`ebenezer/reports/`, `ebenezer/api_reports.py`, `tab_reports.js`) renders the 5 declarative built-in reports (`spending_by_category`, `cash_flow_by_period`, `payee_summary`, `tax_deductions_and_contributions` reading pure-SQLite view `v_cashflow_entries` via [`ebenezer/reports/builtin/cashflow_query.py`](../../../ebenezer/reports/builtin/cashflow_query.py), and [`ebenezer/reports/builtin/capital_gains.py`](../../../ebenezer/reports/builtin/capital_gains.py)) with `viz_config.py`-validated charts, CSV export, saved presets (`report_configs`), and 1-click hide/restore; and `Guides` (`GET /api/guides`, `GET /api/guides/{slug}`) serves curated financial guides from [`ebenezer/guides_loader.py`](../../../ebenezer/guides_loader.py).
6. **Multi-User SQLite WAL & Optimistic Concurrency (Decision 15)**:
   - [`ebenezer/db/connection.py`](../../../ebenezer/db/connection.py) defines the `0.10.0+` baseline DDL (including `accounts.is_deductible_mortgage`, `14` `user_profile` tax, relocation, Schedule A, and asset-location columns, `report_configs`, pure-SQLite view `v_cashflow_entries`, `0.13.0` forward migration `ss_claiming_sweeps`, and `0.14.0` forward migration `system_state.created_via_mcp` with automatic `.bak.<stored_version>` pre-migration snapshots) across `12` backup-exported user tables (`system_state`, `user_profile`, `portfolios`, `accounts`, `transactions`, `transaction_splits`, `capex_items`, `portfolio_sleeves`, `saved_strategies`, `category_rules`, `payee_rules`, `report_configs`), derived `ss_claiming_sweeps` (`complete` and resumable `partial` Social Security claiming sweep checkpoints, excluded from `ebenezer_backup_v1`), and `market_prices` (paired with `market_ticker_backfill_status` and isolated 7-day rolling `intraday_quotes` + `intraday_session_bars`).
   - Write transactions hold `DB_WRITE_LOCK`, execute atomic row-level SQL, enforce `expected_version` (`ConflictError` -> `HTTP 409 Conflict`), and bump `system_state.state_revision` for live cross-device sync (`GET /api/state/revision`, `GET /api/events/stream`), while `GET /api/dashboard` supports stateless in-memory query overrides (`optimization_goal`, `retirement_return_basis`, `return_haircut`).
7. **Acyclic Read-Only Stdio MCP Server (`ebenezer/mcp/*`, `docs/MCP_SERVER_SPEC.md`)**:
   - `python -m ebenezer --mcp` (with optional `--mcp-redact-details`) exposes `21` tools (`12` read, `7` simulate/sandbox, `2` import-assist), `31` resources, and `7` prompts over newline-delimited stdout JSON-RPC 2.0 (auto-accepting newline or `Content-Length:` stdin framing, `< 32 KB` response ceiling) using strictly Python stdlib dependencies (`0` new PyPI packages).
   - Enforces `PRAGMA query_only=ON` on `created_via_mcp = 0` SQLite files inside [`ebenezer/db/connection.py`](../../../ebenezer/db/connection.py) via `is_mcp_writable_db_file` read-only URI probing (permitting MCP writes strictly on `created_via_mcp = 1` sandboxes/clones/demos in `mcp_clone_write_scope`, `mcp_demo_write_scope`, and `mcp_first_boot_scope`, while `update_mcp_datafile` and `export_mcp_datafile_backup` refuse `created_via_mcp = 0` databases and Web UI CSV/OFX/SimpleFIN/backup/SQLite imports force `created_via_mcp = 0`), skips background warmup threads and `ebenezer.lock`, exposes zero delete tools or `secrets.json` access, sandboxes file diagnostics outside `<data_dir>` and dotfiles, and pairs with [`server.json`](../../../server.json) (`io.github.ebenezermoneyllc/ebenezer`) and loopback-only Settings 1-click config generation (`ebenezer/server_control.py`, `ebenezer/static/js/settings/settings_mcp_connect.js`).

---

## 3. Repository Directory & Key Files Mapping

Consult this authoritative module map before searching the filesystem or creating new files:

```text
Ebenezer Money/
├── DESIGN.md                       # Architecture & product design specification (Decisions 1–16)
├── CLAUDE.md / AGENTS.md           # Concise repo-root assistant pointers -> .agents/AGENTS.md & docs/MCP_SERVER_SPEC.md
├── server.json                     # Official MCP Registry metadata (2025-12-11/server.schema.json)
├── README.md / CHANGELOG.md / LICENSE / TRADEMARKS.md / SECURITY.md / CONTRIBUTING.md
├── pyproject.toml / requirements.lock / Dockerfile / .dockerignore / docker-compose.yml
├── .github/                        # GitHub Actions CI & GHCR multi-arch publish (workflows/ci.yml, docker-publish.yml) + templates
├── .agents/
│   ├── AGENTS.md                   # Universal repository rules (< 15 KB) & RAAP exit invariant
│   └── skills/*/SKILL.md           # Domain skills: architecture_overview, coding_standards, git_workflow,
│                                   # gui_testing, operational_manual, performance_tuning,
│                                   # portfolio_simulation, retirement_tax_engine, self_documentation, static_site_seo, visual_guidelines
├── docs/
│   ├── BACKUP_JSON_SPEC.md         # Open ebenezer_backup_v1 backup & archive account picker spec
│   ├── CSV_IMPORT_SPEC.md          # Bank/brokerage/multi-account CSV & TSV spec & Zero-PII prompt
│   ├── CUSTOM_REPORTS_SPEC.md      # Declarative built-in Python reports contract, presets & test spec
│   ├── DEPLOYMENT_OPERATIONS.md    # Local operations, Docker Compose, Tailscale/LAN & release runbook
│   ├── MCP_SERVER_SPEC.md          # Read-only stdio MCP server (21 tools, 31 resources, 7 prompts) & privacy contract
│   ├── THIRD_PARTY_LICENSES.md     # Permissive SPDX allowlist, lockfile closure & vendored-asset ledger
│   ├── dp-optimizer-precision-and-caching.md # Tight DP grid envelopes, sticky Stage-1 caching & high-precision pass
│   └── ex-dividend-gap-handling.md # Fund ex-dividend adjustment-lag detector & pre-open re-poll design
├── scripts/
│   ├── build_brand_assets.py       # Stdlib-only SVG/PNG/ICO/ICNS brand generator (--check) backed by scripts/brand/*
│   ├── guides/                     # Guide chart generators sharing scripts/guides/_chart_helpers.py (zero raw hex)
│   ├── build_sample_fixtures.py    # Rebuilds 6 ebenezer/data/samples/*.json scenarios & test fixtures
│   ├── build_static_demo.py        # Builds zero-backend dist/static_demo/ web showcase bundle (with scripts/static_site_pages.py)
│   ├── build_golden_register_snapshots.py # Rebuilds deterministic golden register & characterization snapshots
│   ├── install_launcher.py         # Stdlib cross-platform local desktop app/shortcut & start-at-login installer (--setup / --uninstall)
│   └── run_affected_tests.py       # Standalone AST + git-diff 3-tier parallel runner (dev / --gui / --gui-only / --release)
├── ebenezer/
│   ├── __init__.py                 # Sole canonical SemVer string (__version__), read by pyproject.toml & config.py
│   ├── __main__.py                 # Package CLI entrypoint (`python -m ebenezer`) delegating to desktop.main()
│   ├── config.py                   # Declarative constants, MODEL_PORTFOLIOS, DecumulationKeys, ColumnNames & 9-widget roster
│   ├── viz_config.py               # Single-source visual tokens (:root CSS vars, window.EBENEZER_VIZ_CONFIG, hex_to_rgba)
│   ├── text_keys.py                # Single-owner Python NFC + whitespace-collapse + lowercase text-key normalizer
│   ├── tx_type_inference.py        # Single-owner transaction-type inference & cash-direction sign resolver across all 7 paths
│   ├── canonical_import.py         # Frozen CanonicalStatementBatch / CanonicalRegisterDraft / CanonicalSplitDraft contract
│   ├── csv_profiles.py             # Header-fingerprinted CSV profiles (Fidelity, Schwab, Vanguard, Citi, BofA & generic_csv)
│   ├── reports/                    # Declarative Python reports framework (`contract.py`, `registry.py`, `builtin/{cashflow_query,spending_by_category,cash_flow_by_period,payee_summary,tax_deductions_and_contributions,capital_gains}.py`)
│   ├── database.py                 # Thin backward-compatible public re-export facade (<= 200 lines) for ebenezer/db/*
│   ├── db/                         # Acyclic 16-submodule SQLite WAL repository package (EB_LOWER via text_keys.normalize_text_key)
│   │   ├── __init__.py             # Docstring-only package marker
│   │   ├── connection.py           # 0.10.0+ DDL (DB_SCHEMA_MIGRATIONS 0.13.0, 0.14.0), DB_WRITE_LOCK, EB_LOWER, active user_timezone & system_state
│   │   ├── categories_and_payees.py # Category normalization, SQL register bucket clauses, category_rules & payee_rules
│   │   ├── profile_and_quotes.py   # Profile validators, user_profile CRUD, market strip & EOD quote lookups
│   │   ├── accounts_and_portfolios.py # Accounts, Average Cost ledgers, portfolios, portfolio_sleeves & saved_strategies
│   │   ├── statement_import_matching.py # Statement fingerprint matching, ±5d transfer pairing & occurrence deduplication
│   │   ├── transactions.py         # Register normalization, splits, mirrors & single-row CRUD
│   │   ├── transactions_bulk_and_onboarding.py # Bulk register update/delete & Day-0 Quick-Start batch onboarding
│   │   ├── buckets_and_history.py  # Portfolio buckets, non-aggregated 401(k)/IRA & beneficiary RMD bases & net worth history
│   │   ├── opening_and_restore.py  # Day-0 set_account_opening_setup & restore_transaction mirror/CapEx restoration
│   │   ├── reconcile_and_capex.py  # Statement-as-Truth reconcile (incl. Tier-2 ±5d share-trade pairing & dirty positions)
│   │   ├── capex_repository.py     # capex_items CRUD, funding-account guards & complete_capex_item
│   │   ├── backup_validators.py    # Row-level backup validators & build_backup_canonical_batch
│   │   ├── backup_io.py            # Lossless ebenezer_backup_v1 export/merge/import & archive spot-price helper
│   │   ├── cashflow_telemetry.py   # Overview Sankey, 4-state cash-flow bootstrap, checking cushion & debt telemetry
│   │   ├── reports_repository.py   # report_configs CRUD (saved presets & hidden visibility) & optimistic locking
│   │   └── ss_sweep_repository.py  # ss_claiming_sweeps CRUD (complete & resumable partial claiming-age sweep checkpoints)
│   ├── datafile_manager.py         # Multi-datafile SQLite registry (files/<slug>.db), validated .db import, atomic copy/reset & shifted demo loader
│   ├── progress_tracker.py         # Thread-safe in-memory operation progress tracker for GET /api/progress
│   ├── secrets_store.py            # Cross-platform SimpleFIN & local access passcode store (<data_dir>/secrets.json: 0o600 POSIX / Win32 DPAPI), credential scrubber & POSIX 0o700/0o600 permission helpers
│   ├── logging_setup.py            # Windowless-safe 0o600 rotating Zero-PII diagnostic log (<data_dir>/logs/ebenezer.log, 2 MiB x 3 backups) & Uvicorn log_config builder
│   ├── network_access.py           # 0o600 network_config.json, stdlib Tailscale/LAN IPv4 auto-detection, non-loopback HMAC-SHA256 passcode session middleware, sliding-window throttling & strict CSP
│   ├── server_control.py           # POST /api/server/restart (loopback + authenticated remote) & loopback-only /api/server/stop controller, detached respawn helper & windowless startup error logger
│   ├── desktop.py                  # Native desktop launcher: single-instance OS lock (<data_dir>/ebenezer.lock + 0o600 runtime_instance.json), network_config.json bind resolution, live handoff, --mcp dispatch & free-port fallback
│   ├── mcp/                        # Acyclic stdlib stdio MCP server (`protocol`, `schemas`, `tools_read`, `tools_simulate_and_clone`, `tools_import_assist`, `resources_and_prompts`, `server`)
│   ├── models.py                   # Finite Pydantic v2 schemas & single-owner build_user_input_bounds_payload()
│   ├── moneydance_import.py        # Moneydance JSON previewer, verbatim Parent: Subcategory mapper & selective converter
│   ├── quicken_import.py           # Multi-account Quicken Mac/Windows & Monarch/YNAB CSV/TSV previewer & transfer linker
│   ├── ofx_parser.py               # Standalone OFX/QFX SGML v1.02 & XML v2.x statement, INVTRANLIST & INVPOS parser
│   ├── ingestion.py                # Bank/brokerage CSV/TSV mapper & OFX/QFX statement importer
│   ├── simplefin_sync.py           # Read-only SimpleFIN Bridge HTTP client, SSRF guards & account sync
│   ├── import_diagnostics.py       # Zero-PII <= 30-line structural diagnostic builder for failed imports
│   ├── capex_engine.py             # Sinking-fund reserves, Normalized Annual Run-Rate & per-age CapEx/QCD schedules
│   ├── intraday_session.py         # Yahoo 5d/5m regular-session parser & intraday_quotes / intraday_session_bars persistence
│   ├── market_data.py              # Settled NYSE EOD loader, aligned matrix, quote freshness & Yahoo/^IRX pollers
│   ├── ticker_metadata.py          # Morningstar asset-class mapper & empirical vol/beta/drawdown metadata builder
│   ├── snapshot_sync.py            # 9-widget dashboard payload builder, coherent LRU cache & Google Drive snapshot sync
│   ├── scheduler.py                # Dual-cadence & scheduled daily background polling evaluator
│   ├── markdown_renderer.py        # Shared safe GFM Markdown-to-HTML renderer for guides & legal pages
│   ├── guides_loader.py            # Curated financial guides catalog, search & Plotly JSON chart loader/validator
│   ├── legal_pages.py              # Standalone About, Privacy Policy, Terms & License, and Disclaimer loader
│   ├── api_profile_and_rules.py    # Profile, categories, payee-rules, datafiles, snapshots & What-If FastAPI routes
│   ├── api_exports_and_imports.py  # CSV export, sample scenario, backup/archive & statement/SimpleFIN import routes
│   ├── api_reports.py              # Reports catalog, run, CSV export, presets & hide/unhide routes
│   ├── api_ss_sweep.py             # Social Security claiming-age sweep GET, SSE stream, cancel & delete routes
│   ├── main.py                     # FastAPI app, security headers, viz-config, portfolios, backtest, sankey, guides & CRUD routes
│   ├── data/                       # pre2000_tb3ms_yields.json, sp500_historical_top10_constituents.json, strategies.json,
│   │                               # ticker_metadata.json, guides/*, legal/*.md, and samples/*.json (6 Stage 1–5 scenarios)
│   ├── finance/
│   │   ├── core.py / plan_assumptions.py / date_utils.py / strategy_config.py / trade_engine.py
│   │   ├── state_tax_tables.py / asset_location.py / tax_engine.py / decumulation_models.py / beneficiary_sepp_engine.py / liability_engine.py
│   │   ├── decumulation_step.py / naive_decumulation.py / working_accumulation_step.py / working_beneficiary_opt.py
│   │   ├── dp_common.py / dp_stage1_tensor.py / dp_beneficiary_window.py / dp_backward_optimizer.py
│   │   ├── stochastic_tax_engine.py / decumulation_cone_engine.py / time_to_fi_engine.py / sor_engine.py / swr_matrix_sweep.py
│   │   ├── historical_data.py / historical_swr.py / decumulation_sweeps.py / decumulation_cache.py / decumulation_verifier.py
│   │   ├── lifecycle_orchestrator.py / decumulation.py / lifecycle.py / ss_claiming_sweep.py
│   │   └── actual_returns_engine.py / wash_sale_engine.py / corporate_action_guard.py / allocation_drift.py / portfolio_comparison.py / portfolio_engine.py
│   ├── templates/index.html        # 7-tab UI shell & native <dialog> modals
│   └── static/
│       ├── brand/ & vendor/plotly.min.js
│       ├── css/styles.css          # Light token theme (:where(:root)), donuts, popovers, accordions, container queries & dialogs
│       └── js/                     # Ordered vanilla JS modules loaded after vendor/plotly.min.js:
│           ├── eb_text_key.js, eb_core.js, eb_input_bounds.js, eb_dialogs_and_sync.js, eb_static_demo.js,
│           │   eb_categories.js, eb_charts_shared.js, eb_guides_legal.js, eb_welcome_wizard.js, eb_settings_network.js, eb_auth_unlock.js
│           ├── accounts/*.js + tab_accounts.js
│           ├── portfolios/*.js + tab_portfolios.js
│           ├── projections/*.js + tab_projections.js
│           ├── settings/settings_tax_and_deductions.js + settings/settings_mcp_connect.js + tab_settings.js
│           └── tab_overview.js & tab_reports.js
└── tests/                          # Complete financial, statutory tax, DP, SQLite WAL, GUI & E2E verification suite
    ├── conftest.py                 # Hermetic tmp_path SQLite sandbox, offline market mode & live_gui_server fixture
    ├── eod_test_fixture.py / sample_fixtures.py / _golden_harness.py / _gui_dom_harness.py
    ├── fixtures/                   # real_eod_prices.json.gz, samples/*.json, ofx/*, institutions/*, burndown/*, golden/*, characterization/*
    ├── e2e/                        # Headless Chrome / CDP end-to-end suites (Tiers 1–5 + test_e2e_scenario_gui_oracle.py)
    └── test_*.py                   # Architecture/DAG/license gates, single-owner parity suites, importer/reconcile/golden suites,
                                    # statutory tax/Bellman DP/MC suites, antagonistic fuzzers, and fast GUI/viewport suites
```
