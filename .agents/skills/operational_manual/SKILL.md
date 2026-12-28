---
name: operational_manual
description: Step-by-step runbook for starting the local-first Ebenezer Money server, running Docker containers, executing read-only bank/brokerage register imports (CSV, OFX/QFX, SimpleFIN Bridge), reconciling accounts, and managing dual-cadence polling.
---

# Ebenezer Money Standard Operating Procedures (Runbook)

I maintain this runbook to document the operational commands, environment variables, unified register workflows, and verification steps for running Ebenezer Money locally.

---

## 1. Local Execution & Verification Commands

Execute all Python and test commands using the workspace virtual environment (`.venv`):

```bash
# 1. Start the local single-instance Ebenezer Money application (or print log path / access passcode / start MCP)
.venv/bin/python -m ebenezer
.venv/bin/python -m ebenezer --no-browser
.venv/bin/python -m ebenezer --log-path
.venv/bin/python -m ebenezer --print-passcode
.venv/bin/python -m ebenezer --mcp --mcp-redact-details

# 1b. Run or upgrade the pre-built multi-arch GHCR Docker Compose container (named volume `ebenezer_data:/data`;
#     uncomment `build: .` in docker-compose.yml and pass `--build` only when testing uncommitted local edits)
docker compose up -d
docker exec ebenezer python -m ebenezer --print-passcode
docker exec -i ebenezer python -m ebenezer --mcp --mcp-redact-details
docker run -i --rm -v ebenezer_data:/data -e EBENEZER_DATA_DIR=/data ghcr.io/ebenezermoneyllc/ebenezer:0.12.0 python -m ebenezer --mcp --mcp-redact-details
docker compose pull && docker compose up -d
docker compose down

# 2. Rebuild sample JSON fixtures (ebenezer/data/samples/*.json + tests/fixtures/samples/*.json)
.venv/bin/python scripts/build_sample_fixtures.py

# 3. Execute AST + git-diff affected tests in parallel across all-but-2 CPU cores (max(1, cores - 2), --dist worksteal)
#    Note: --gui already includes Tier 1 + the 11 GUI suites; use --gui-only if Tier 1 already passed
.venv/bin/python scripts/run_affected_tests.py
.venv/bin/python scripts/run_affected_tests.py --gui
.venv/bin/python scripts/run_affected_tests.py --gui-only
.venv/bin/python scripts/run_affected_tests.py --release

# 4. Run static unused-import check across modules
.venv/bin/python -m autoflake --check --recursive --remove-all-unused-imports --ignore-init-module-imports ebenezer scripts tests
```

---

## 2. Environment Variables & Storage Paths

Ebenezer Money stores relational data and snapshot files at the following configurable paths:

| Environment Variable | Default Value | Purpose |
| :--- | :--- | :--- |
| `EBENEZER_DATA_DIR` | OS user-data dir (`~/Library/Application Support/Ebenezer Money` on macOS, `%LOCALAPPDATA%\Ebenezer Money` on Windows, `~/.ebenezer` on Linux) | Root directory for local SQLite database files (`files/*.db`), `secrets.json`, `network_config.json`, `ticker_metadata.json`, and snapshots. |
| `EBENEZER_DB_PATH` | unset (`<data_dir>/files/<active_slug>.db` via `active_datafile.json`) | Optional explicit SQLite database override (`WAL` mode; `0.10.0` clean public schema baseline with `DB_SCHEMA_MIGRATIONS = ()` tracked in `system_state.app_version` and `.bak.<version>` pre-migration backups preserved for post-launch releases; neither `python -m ebenezer` nor `Dockerfile` pins `EBENEZER_DB_PATH` by default). |
| `EBENEZER_SNAPSHOT_PATH` | `<data_dir>/dashboard_snapshot.json` | Self-contained 9-widget JSON snapshot for local/Google Drive backup. |
| `EBENEZER_OFFLINE_MARKET_DATA` | `0` (`1` in `pytest`) | When `1`, blocks all outbound market/yield network calls (reading `EBENEZER_OFFLINE_EOD_PATH` in tests when set, or operating in `0`-EOD cold-boot mode when unset). |
| `PORT` | `8080` | Preferred HTTP listen port for `python -m ebenezer` (automatically falls back to a free ephemeral port if `8080` is occupied). |
| `HOST` | unset (`<data_dir>/network_config.json`, defaulting to `127.0.0.1`) | Optional HTTP bind host override for `python -m ebenezer` (`127.0.0.1` loopback by default; configurable in Settings for Tailscale `100.x.y.z` or LAN `0.0.0.0`). |

---

## 3. Unified Single-Register Ingestion, Backup/Archive Restore & Reconciliation Workflows

Ebenezer Money is strictly read-only with respect to financial institutions and routes all external imports through frozen `CanonicalStatementBatch` validation (`ebenezer/canonical_import.py`) and deterministic SHA-256 fingerprint deduplication (`.QIF` is intentionally excluded):

1. **Backup & Archive Restore (`POST /api/backup/preview-import` & `POST /api/backup/import`)**:
   - Accepts open `ebenezer_backup_v1` backups, Moneydance `.json` (`all_items`) archives, and Quicken Mac/Windows, Monarch, or YNAB CSV/TSV files. Archive previews surface all real accounts (`is_inactive`, `hide_on_hp`, and `hide == "yes"` badged explicitly) for selective restore (`selected_account_ids`, `account_overrides`, and `import_mode` ∈ `{"new_file", "merge", "replace_accounts"}`).
2. **Manual Cash, Split & Security Register Entry (`POST /api/transactions`, `PATCH /api/transactions/{transaction_id}`)**:
   - Record payments (`cash_out`), deposits (`cash_in`), multi-category splits (`splits`), paired transfers (`transfer` with `transfer_account_id`), opening cash (`opening_cash`), statement adjustments (`balance_adjustment`), security trades (`buy`, `sell` with Average Cost basis relief, `reinvest_div`, `shares_in`, `shares_out`, `stock_split`), retirement distributions (`rmd`, `roth_conversion`, `sepp_distribution`), or linked big purchases (`capex_link`).
3. **Day-0 Opening Setup (`POST /api/accounts/{account_id}/opening-setup`) & 1-Click Account Reconciliation (`POST /api/accounts/{account_id}/reconcile/preview`, `POST /api/accounts/{account_id}/reconcile`)**:
   - Anchor Day-0 `opening_cash` and investment `Opening Shares — <TICKER>` (`shares_in`, `$0.00` cash impact, stripping `cost_basis_total` on tax-sheltered accounts) at `min(earliest_active_tx_date, as_of_date) - 1 day` without marking unreviewed downloaded entries reconciled.
   - Align any bank, card, loan, asset, or brokerage account with a statement via `POST /api/accounts/{account_id}/reconcile/preview` (`planned_adjustments`, `statement_positions_check` against OFX `<INVPOS><UNITS>`, `unreconciled_to_mark_count`, `prior_reconcile_drift*`) and `POST /api/accounts/{account_id}/reconcile` (auto-healing skipped-period `reconcile_bridge_window` cash/share adjustments upon backfill).
4. **Bank/Brokerage CSV & TSV Profiles & OFX / QFX Import (`POST /api/transactions/preview-csv` & `POST /api/transactions/import-file`)**:
   - Consult [`docs/CSV_IMPORT_SPEC.md`](../../../docs/CSV_IMPORT_SPEC.md) and [`docs/BACKUP_JSON_SPEC.md`](../../../docs/BACKUP_JSON_SPEC.md).
   - Auto-detects institution CSV profiles (`ebenezer/csv_profiles.py`; adding a new institution CSV format requires only a new profile in `ebenezer/csv_profiles.py` plus a golden fixture—never ad-hoc heuristics in `ingestion.py`), validates every row pre-commit inside one SQLite write transaction, parses `<STMTTRN>` and `<INVTRANLIST>` `OFX`/`QFX` blocks (`ebenezer/ofx_parser.py`), and runs `±5`-day cross-account transfer matching.
5. **SimpleFIN Bridge Read-Only Pull (`POST /api/transactions/import-simplefin`)**:
   - Exchanges a base64 SimpleFIN Setup Token (persisting the read-only Access URL outside SQLite in `<data_dir>/secrets.json`) over HTTPS via `sync_simplefin_transactions()` in [`ebenezer/simplefin_sync.py`](../../../ebenezer/simplefin_sync.py) with intra-batch occurrence-indexed SHA-256 deduplication.

---

## 4. Target Strategy, Category Rules, Sample Data, Backup & Polling Endpoints

* `GET /api/reports`, `POST/GET /api/reports/{report_id}/run`, `POST/GET /api/reports/{report_id}/export.csv`, `PATCH /api/reports/{report_id}/config`, `POST /api/reports/{report_id}/hide`, and `POST /api/reports/{report_id}/unhide`: Serve the 5 built-in accounting and Capital Gains reports (`ebenezer/reports/builtin/`), execute 64-bit Python queries, persist `report_configs` (saved filter/view presets and hidden visibility) under `DB_WRITE_LOCK` (`expected_version` -> `HTTP 409`), and hide/restore any built-in report in one click (see [`docs/CUSTOM_REPORTS_SPEC.md`](../../../docs/CUSTOM_REPORTS_SPEC.md)).
* `GET/POST /api/portfolios`, `PATCH/DELETE /api/portfolios/{portfolio_id}`, `PUT /api/portfolios/{portfolio_id}/strategy`, `GET/PUT /api/portfolio/strategy`, `GET /api/portfolio/backtest`, and `GET /api/portfolio/trades`: Manage named portfolios (`"primary"` protected), replace `portfolio_sleeves`, and evaluate zoomed 64-bit backtests and `t + 1` trade/sweep logs.
* `GET /api/accounts/register-state`, `PATCH /api/transactions/{transaction_id}?inline=1`, `POST /api/transactions/bulk-update`, and `POST /api/transactions/bulk-delete`: Serve `< 25 ms` register-only state, `< 15 ms` inline single-row updates, and atomic multi-select bulk updates/deletes.
* `GET/POST /api/categories`, `PUT/PATCH/DELETE /api/categories/{category_key}`, `POST /api/categories/consolidate`, `GET/POST /api/payee-rules`, `PATCH/DELETE /api/payee-rules/{rule_id}`, `POST /api/payee-rules/apply`, and `GET /api/payees/autocomplete`: Manage spending categories, hierarchical consolidation, and `Payee → Category + Clean Display Name` rules.
* `GET /api/runtime-config`, `GET /api/state/revision`, and `GET /api/progress`: Serve runtime/bounds/token configuration, lightweight cross-device revision checks, and lock-free operation progress snapshots (`ebenezer/progress_tracker.py`).
* `GET/POST /api/datafiles`, `POST /api/datafiles/switch`, `POST /api/datafiles/duplicate`, `PATCH/DELETE /api/datafiles/{slug}`, `POST /api/datafiles/load-demo`, and `GET /api/samples*`: Manage household SQLite files under `files/<slug>.db` and isolated `Demo: …` sample scenarios.
* `GET /api/market-feed/eod`, `POST /api/poll/trigger`, and `POST /api/market-data/refresh`: Serve SQLite `'eod'` closes (`Cache-Control: no-cache`) and run incremental `~14d` (`Daily` / `Manual`, evaluating `daily_update_time` in `user_profile.user_timezone` after `16:20 ET` / `13:20 ET` NYSE settlement) or full-history settled NYSE refreshes behind `yahoo_live_requests_allowed()`.
* `GET /api/backup/export`, `POST /api/backup/import`, and `POST /api/snapshot/export`: Export/restore `ebenezer_backup_v1` JSON archives and write `dashboard_snapshot.json` atomically.

---

## 4b. Local Read-Only Stdio MCP Server (`--mcp` & `--mcp-redact-details`)

* Launch `.venv/bin/python -m ebenezer --mcp [--mcp-redact-details]`, `docker exec -i ebenezer python -m ebenezer --mcp [--mcp-redact-details]`, or standalone `docker run -i --rm -v ebenezer_data:/data ...` (see [`docs/MCP_SERVER_SPEC.md`](../../../docs/MCP_SERVER_SPEC.md)).
* Runs concurrently with the FastAPI web server under SQLite WAL without acquiring `ebenezer.lock`, enforces `PRAGMA query_only=ON` on existing SQLite files (permitting writes strictly on newly minted clones in `create_scenario_datafile` or empty-dir boot), skips warmup threads, and never accesses `secrets.json`.
* On `127.0.0.1`, **Settings → Data Files, Backups & Portability → Connect AI Assistant (Local Read-Only MCP)** renders copyable client snippets for Claude Desktop, Claude Code CLI, Cursor/Windsurf, and Generic MCP JSON.

---

## 5. Version Control & Automatic GHCR Container Sync Protocol

Local commits, branches, and merges are permitted once verification passes; never execute `git push` unless explicitly requested. Whenever a user-requested `git push` lands on `main` (or pushes a `vX.Y.Z` release tag), [`.github/workflows/docker-publish.yml`](../../../.github/workflows/docker-publish.yml) automatically builds and publishes updated multi-architecture (`linux/amd64` + `linux/arm64`) `ghcr.io/ebenezermoneyllc/ebenezer:latest` (and SemVer release) images — never manually `docker push` a single-architecture local image to GHCR, and always verify `docker-publish.yml` finishes green via `gh run watch --exit-status`. Consult [git_workflow](../git_workflow/SKILL.md) for the pre-completion checklist.
