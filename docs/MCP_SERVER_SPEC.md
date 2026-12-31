# Ebenezer Money Local Read-Only MCP Server Specification (`v0.14.1`)

*Functional Source License, Version 1.1, ALv2 Future License (`FSL-1.1-ALv2`) — Copyright © 2026 Ebenezer Money LLC.*

I built Ebenezer Money's local Model Context Protocol (MCP) server (`ebenezer/mcp/*`) so you can connect **Claude Desktop**, **Claude Code**, **Gemini CLI**, **Google Antigravity**, **OpenAI Codex CLI**, **Cursor**, **Windsurf**, **Zed**, and **local offline Ollama clients (LM Studio, Continue, Cline)** directly to your local SQLite registers, portfolio backtester, and 2026 U.S. retirement tax simulator without sending data to a third-party cloud database or granting write access to your live household file.

---

## 1. How MCP Connects (Zero Ports, Zero Manual Daemon) & Launch Modes

Ebenezer Money's MCP server uses local `stdio` pipes rather than a network listener: **no TCP port is used and you do NOT start `--mcp` manually in a terminal**. Instead, you register the launch command once (via **Settings → Data Files, Backups & Portability → Connect AI Assistant (Local Read-Only MCP)** or a 1-line CLI command), and your AI client starts and stops `python -m ebenezer --mcp` itself in the background over private local `stdio` pipes. Local desktop, CLI, and IDE apps spawn `stdio` servers directly, whereas browser-only web tabs cannot launch local processes.

Register the command using your isolated Python `.venv` checkout, `docker exec -i` against a running Docker Compose container, or a standalone container sharing your `ebenezer_data:/data` volume:

```bash
# 1. Claude Code CLI (local Python .venv)
claude mcp add ebenezer-money -- /path/to/ebenezer/.venv/bin/python -m ebenezer --mcp --mcp-redact-details

# 2. Gemini CLI (local Python .venv)
gemini mcp add ebenezer-money /path/to/ebenezer/.venv/bin/python -m ebenezer --mcp --mcp-redact-details

# 3. Claude Code CLI attached to a running Docker Compose container (shares /data/files/*.db under SQLite WAL)
claude mcp add ebenezer-money -- docker exec -i ebenezer python -m ebenezer --mcp --mcp-redact-details

# 4. Standalone OCI container command for JSON configs (mounts ebenezer_data:/data without keeping a web server running)
docker run -i --rm -v ebenezer_data:/data -e EBENEZER_DATA_DIR=/data \
  ghcr.io/ebenezermoneyllc/ebenezer:0.14.1 python -m ebenezer --mcp --mcp-redact-details
```

* `--mcp`: Runs the stdio JSON-RPC 2.0 MCP server instead of the FastAPI web server, bypassing `ebenezer.lock` (`SingleInstanceLock`) and windowless GUI error capture so the desktop browser app and one or more stdio MCP clients run concurrently under SQLite WAL mode.
* `--mcp-redact-details`: Masks personal identifiers and free-text notes across all tool responses while preserving every dollar figure, share count, return metric, and tax number to `$0.01`.
* **1-Click Client Config in Settings**: When viewing Ebenezer Money from `127.0.0.1` (`loopback`), **Settings → Data Files, Backups & Portability → Connect AI Assistant (Local Read-Only MCP)** generates ready-to-paste snippets for **Claude Desktop**, **Claude Code CLI**, **Cursor / Windsurf**, and **Generic MCP JSON** (compatible with Antigravity, Gemini CLI, Zed, Codex, LM Studio, Continue, and Cline) across `.venv`, `docker exec -i`, and standalone `docker run -i` modes (hidden automatically on non-loopback sessions and the static web demo).

---

## 2. Transport, Framing, Protocol Versions & Payload Budget

* **Stdio-Only Transport**: Zero network listeners are opened by `--mcp`.
* **Input Framing (`stdin`)**: Automatically detects per-message framing on `stdin`, accepting both newline-delimited JSON lines (`{...}\n`) and LSP-style `Content-Length: <N>\r\n...\r\n<JSON>` frames (rejecting `NaN`/`Infinity` with JSON-RPC `-32700`).
* **Output Framing (`stdout`)**: Emits strictly newline-delimited UTF-8 JSON-RPC 2.0 (`allow_nan=False`, flushed per response). All diagnostics route exclusively to `sys.stderr` and `<data_dir>/logs/ebenezer.log`; zero non-JSON bytes appear on `stdout`.
* **Supported `initialize` Protocol Versions**: `"2025-11-25"`, `"2025-06-18"`, `"2025-03-26"`, and `"2024-11-05"` (`serverInfo.name = "Ebenezer Money"`).
* **Strict `< 32 KB` Response Budget**: Every serialized JSON-RPC response envelope (`{"jsonrpc":"2.0","id":...,"result":...}`) is bounded strictly below `32,768` bytes (`MAX_SERIALIZED_RESPONSE_BYTES = 32767`), trimming large detail arrays while keeping top-level totals, counts, `truncated: true`, and `response_budget_bytes: 32768` intact.

---

## 3. Read-Only Enforcement, Privacy Filter & Path Sandbox

### 3.1 SQLite Provenance Guard (`system_state.created_via_mcp` & `PRAGMA query_only=ON`)

1. When `--mcp` is active (`is_mcp_readonly_mode()`), `get_db_connection(..., write=False)` verifies the target `.db` file exists before calling `sqlite3.connect` (raising `FileNotFoundError` rather than creating empty files) and enforces `PRAGMA query_only=ON;` immediately after connection PRAGMAs unless the path is an active MCP-writable scope.
2. **Provenance Guard (`system_state.created_via_mcp`) & Read-Only URI Probe (`is_mcp_writable_db_file`)**: Forward SQLite migration `v0.14.0` (`migrate_to_0_14_0`) adds `system_state.created_via_mcp` (`0` default for user files, `1` strictly on MCP-created sandboxes/clones/demos). `is_mcp_writable_db_file(db_path)` opens non-symlink `<data_dir>/files/*.db` files via a read-only SQLite URI (`?mode=ro` + `PRAGMA query_only=ON`) and returns `True` only when `created_via_mcp == 1`. `get_db_connection(..., write=True)` raises `PermissionError` before acquiring `DB_WRITE_LOCK` unless one of four narrow, isolated conditions holds:
   * `is_mcp_writable_db_file(db_path)` is `True` (`created_via_mcp == 1` `<data_dir>/files/*.db` sandbox, clone, or demo),
   * the target path is a newly minted isolated clone registered inside `mcp_clone_write_scope(target_db_path)` (used by `create_scenario_datafile` and new `update_mcp_datafile` targets),
   * the target path is a non-symlink bundled demo database (`demo_household.db` or `demo_<sample>.db` directly inside `<data_dir>/files/`) registered inside `mcp_demo_write_scope(target_db_path)` (used to materialize/refresh bundled sample scenarios without touching `my_household.db` or user datafiles), or
   * `mcp_first_boot_scope()` is initializing the default household database (`created_via_mcp = 0`) inside `<data_dir>/files/` on an empty directory with zero existing `.db` files.
3. **Automatic Lock-Down & Backup Provenance Isolation**: `export_backup_dict` strips `created_via_mcp` and `import_backup_dict` preserves the target database's existing `created_via_mcp` flag so external JSON archives cannot grant AI-write permissions. Non-MCP `create_datafile`, non-MCP `duplicate_datafile`, `import_sqlite_datafile`, and any completed Web UI `CSV`/`TSV`, `OFX`/`QFX`, `SimpleFIN`, or backup import (`not is_mcp_readonly_mode()`) unconditionally force `created_via_mcp = 0` (`mcp_writable: false`), locking that datafile read-only against all subsequent `--mcp` writes.
4. Under `--mcp`, `snapshot_sync.py` skips background `schedule_intraday_session_warmup()` threads, and the MCP package exposes zero delete tools, zero raw SQL tools, zero write access to `my_household.db` or any `created_via_mcp = 0` file, and zero `secrets.json` access.

### 3.2 Privacy Redaction (`--mcp-redact-details`)

When `--mcp-redact-details` is enabled (and checked by default in Settings):

* Host filesystem paths (`db_path`, `resolved_path`, `data_dir`, stored `file_path` metadata) are stripped from all MCP outputs even without `--mcp-redact-details`.
* `person_1_name` normalizes to `"Person 1"` and `person_2_name` normalizes to `"Person 2"`.
* `gdrive_sync_path`, `simplefin_access_url`, and `simplefin_org_name` are omitted/blanked.
* `capex_items.notes` is stripped, and `payee_rules` are redacted (`payee_rules: []`, `payee_rules_redacted: true`).
* Register, split, reconciliation, and report detail rows blank `payee`, `memo`, `external_id`, and `raw_statement_fingerprint`.
* Every `4+`-digit run in account names, counterpart names, and CapEx item names is uniformly masked to `"••••"` (zero trailing-digit leaks).
* **$0.01 Numeric Parity & Restore-Safe Backup Normalization**: Every cash balance, share balance, `running_cash`, transaction amount, `total_count`, tax figure, and reconciliation diff matches unredacted output to `$0.01`. When `export_mcp_datafile_backup` runs under `--mcp-redact-details`, it substitutes `"Redacted Payee"`, masks `4+`-digit runs in account/institution/CapEx names to `"••••"`, clears memos, notes, and `payee_rules`, and recomputes deterministic SHA-256 `compute_transaction_fingerprint` digests (`redacted-<seq>` `external_id` disambiguation when needed) so `import_backup_dict` restores with zero `UNIQUE` collisions and `$0.01` numeric parity.

### 3.3 Statement Diagnostics Path Sandbox

`diagnose_statement_file` and `validate_import_file` resolve `file_path` and block access to:

* any path inside `<data_dir>` (`get_default_data_dir()`), protecting SQLite files, `secrets.json`, logs, and snapshots;
* any path containing a dot-prefixed component (such as `.ssh`, `.aws`, `.gnupg`, `.config`, `.kube`, `.git`, `.env`, `.ebenezer`); and
* sensitive extensions (`.db`, `.sqlite`, `.sqlite3`, `.wal`, `.shm`, `.bak`, `.key`, `.pem`, `.p12`) or files exceeding `64 MiB`.

Both tools inspect leading magic bytes independently of extension, returning Zero-PII conversion guidance for OLE2 legacy `.xls` (`\xd0\xcf\x11\xe0`), `.pdf` (`%PDF-`), and `.xlsx` (`PK\x03\x04`) files while rejecting spoofed SQLite headers.

### 3.4 Non-Prescriptive Boundary

All MCP outputs report backward-looking register facts and conditional forward scenario outputs only. Neither tools nor prompts emit buy/sell trade orders, specific security picks, or tax-filing directives.

---

## 4. Tools Reference (**21 Tools**: `12` Read + `7` Simulate/Sandbox + `2` Import Assist)

All household-scoped read and simulation tools (`get_household_summary`, `list_accounts`, `query_transactions`, `get_capex_items`, `preview_account_reconcile`, `analyze_portfolios_and_wash_sales`, `run_what_if_scenario`, `create_scenario_datafile`, `run_built_in_report`, `validate_import_file`, `get_retirement_and_lifecycle_detail`, `get_categories_and_cashflow_breakdown`, `analyze_social_security_claiming`, `update_mcp_datafile`, and `export_mcp_datafile_backup`) accept an optional `datafile_slug` string. Passing any of the `6` bundled demo slugs (`"demo_household"` or `"demo_<sample_name>"`) lazily materializes and seeds that isolated `demo_*.db` file (`created_via_mcp = 1`) on first read without altering `active_slug` (`my_household`). Only `create_scenario_datafile` (`readOnlyHint: false`, `idempotentHint: false`), `load_demo_datafile` (`readOnlyHint: false`, `idempotentHint: true`), and `update_mcp_datafile` (`readOnlyHint: false`, `idempotentHint: false`) write isolated `created_via_mcp = 1` SQLite files; all `18` other tools (including `export_mcp_datafile_backup`) carry `readOnlyHint: true`.

| # | Tool Name | Purpose | Parameters (`*` = required) |
|---:|---|---|---|
| 1 | `list_datafiles` | Lists available household SQLite slugs, display names, active flag, `mcp_writable` (`created_via_mcp == 1`), and byte sizes (zero host paths) plus `bundled_demos` for all `6` Stage 1–5 bundled demo households. | `{}` |
| 2 | `get_household_summary` | Returns net worth, liquid allocation, life stage, profile summary, market freshness, CapEx summary, `empty_datafile_hint` / `available_demo_datafiles` on blank starter files, and optional projections summary (when `include_projections=true`, `retirement_summary.saved_ss_sweep` attaches any saved Social Security `62–70` claiming sweep summary alongside its `"Data as of YYYY-MM-DD"` `staleness_diff` inside the `< 32 KB` envelope). | `datafile_slug?: string`, `include_projections?: boolean = false` |
| 3 | `list_accounts` | Returns all accounts with cash balances, invested values, `balance_after_capex`, and reconciliation watermarks. | `datafile_slug?: string`, `include_closed?: boolean = true` |
| 4 | `query_transactions` | Queries filtered register rows with untruncated SQL `total_count`, `hidden_after_end_count`, `running_cash`, and optional split legs. | `datafile_slug?: string`, `account_id?: int`, `start_date?: string`, `end_date?: string`, `category?: string`, `bucket?: string`, `search?: string`, `include_superseded?: boolean = false`, `include_closed?: boolean = true`, `sort_by?: "date" \| "payee" \| "category" \| "amount" = "date"`, `sort_dir?: "asc" \| "desc" = "desc"`, `offset?: int >= 0 = 0`, `limit?: int [1..250] = 100`, `include_splits?: boolean = false` |
| 5 | `get_capex_items` | Lists Big Purchases & Replacements alongside sinking-fund reserves, monthly saving pace, and normalized annual run-rate telemetry. | `datafile_slug?: string`, `include_completed?: boolean = true` |
| 6 | `preview_account_reconcile` | Read-only Statement-as-Truth reconciliation preview (`matched`, `downloaded_only`, `user_entered_only`, `planned_adjustments`, `prior_reconcile_drift`). | `datafile_slug?: string`, `account_id*: int >= 1`, `window_start?: string`, `window_end?: string`, `as_of_date?: string`, `statement_opening_balance?: number`, `target_cash_balance?: number` |
| 7 | `analyze_portfolios_and_wash_sales` | Returns tracked portfolios, actual Time-Weighted Return (`TWR`) and Personal Return (`XIRR`) vs. benchmarks, `MA`/`SMA`/`MMA` trend signals, 30-day IRC §1091 wash-sale overlaps, optional `recent_trades`, and stateless `hypothetical_sleeves` backtesting (seeding missing EOD tickers via `seed_mcp_writable_eod_if_needed` on `created_via_mcp == 1` datafiles when permitted). | `datafile_slug?: string`, `portfolio_id?: string`, `include_recent_trades?: boolean = false`, `hypothetical_sleeves?: array[{ticker*, target_weight_pct*, trend_rule?, defensive_ticker?}]` |
| 8 | `run_what_if_scenario` | Evaluates arbitrary validated `user_profile` overrides, `portfolio_sleeves`, and multiple ephemeral `capex_updates` (windfalls, purchases, QCDs) statelessly in memory via `evaluate_extended_what_if_scenario` (seeding missing EOD tickers via `seed_mcp_writable_eod_if_needed` on `created_via_mcp == 1` datafiles when permitted). | `datafile_slug?: string`, `profile_updates?: object`, `portfolio_sleeves?: array`, `portfolio_id?: string = "primary"`, `capex_updates?: object`, `run_monte_carlo?: boolean = false`, `mc_runs?: int`, `include_yearly_table?: boolean = false` |
| 9 | `create_scenario_datafile` | Clones an existing household datafile into a new isolated SQLite scenario (`mcp_clone_write_scope`, stamped `created_via_mcp = 1`), applying validated overrides without altering the source database or `gdrive_sync_path`. | `datafile_slug?: string`, `source_slug?: string`, `new_name*: string (1..64)`, `profile_updates?: object`, `portfolio_sleeves?: array`, `portfolio_id?: string = "primary"`, `switch_active?: boolean = false` |
| 10 | `run_built_in_report` | Executes one of the 5 built-in reports (`spending_by_category`, `cash_flow_by_period`, `payee_summary`, `tax_deductions_and_contributions`, `capital_gains`) and lists valid IDs on unknown `report_id`. | `datafile_slug?: string`, `report_id*: string`, `filters?: object`, `limit?: int [1..250] = 100` |
| 11 | `get_user_input_bounds_and_tax_rules` | Returns single-source Pydantic validation bounds, `MODEL_PORTFOLIOS`, and 2026 OBBBA federal/state statutory thresholds. | `include_50_state_summary?: boolean = false` |
| 12 | `diagnose_statement_file` | Inspects a local statement file inside the path sandbox (including `.xls`/`.pdf`/`.xlsx` magic-byte checks) and returns a Zero-PII structural summary. | `file_path*: string` |
| 13 | `validate_import_file` | Runs strictly dry-run (`write=False`) validation across `CSV`/`TSV`, `OFX`/`QFX`, Quicken, Moneydance, and `ebenezer_backup_v1` (including `ebenezer_backup_v1_gzip_b64`) JSON files (`.qif` excluded per [`DESIGN.md`](../DESIGN.md) Decision 3), returning row counts and exact line errors. | `file_path*: string`, `format_hint?: "auto" \| "csv" \| "tsv" \| "ofx" \| "qfx" \| "quicken" \| "json" \| "moneydance" \| "ebenezer_backup" = "auto"`, `account_id?: int`, `column_mapping?: object`, `datafile_slug?: string` |
| 14 | `search_financial_guides` | Searches or retrieves Ebenezer Money's 27 plain-English financial guides (`ebenezer/data/guides/*`). | `query?: string`, `track?: string`, `slug?: string` |
| 15 | `get_methodology_and_specs` | Reads canonical specification topics directly from the package (`csv_import`, `backup_json`, `custom_reports`, `tax_methodology`, `portfolio_trend_rules`). | `topic*: "csv_import" \| "backup_json" \| "custom_reports" \| "tax_methodology" \| "portfolio_trend_rules"` |
| 16 | `get_retirement_and_lifecycle_detail` | Returns `active_stage_telemetry` (Time-to-FI, Coast-FI, 2026 contribution room), `ytd_tax_action_tracker`, `25–45` year `swr_readiness_matrix`, full or age-filtered `trajectory` (plus optional `naive_trajectory`), `retirement_wealth_cone`, `sorr_scenarios`, and 10-year Inherited IRA `beneficiary_account_schedules` in `"real"` or `"nominal"` USD. | `datafile_slug?: string`, `section?: "all" \| "stage_and_tax_tracker" \| "time_to_fi_and_swr" \| "trajectory" \| "cones_and_sorr" \| "beneficiary_schedules" = "all"`, `dollars_mode?: "real" \| "nominal" = "real"`, `include_naive_baseline?: boolean = false`, `start_age?: int [18..120]`, `end_age?: int [18..120]` |
| 17 | `get_categories_and_cashflow_breakdown` | Returns `category_rules` (`flow_group`, `annual_max_dollars`, and `13` IRS `tax_group` mappings), conserved Cash-Flow `sankey`, `category_summary`, `schedule_a_deductions`, `checking_cushion`, `liability_summary` debt payoff schedules, `net_worth_history`, and `saved_strategies`. | `datafile_slug?: string`, `sankey_period?: "last_12m" \| "ytd" \| "last_calendar_year" \| "last_quarter" \| "last_month" \| "none" = "last_12m"`, `include_net_worth_history?: boolean = true`, `include_saved_strategies?: boolean = true` |
| 18 | `analyze_social_security_claiming` | Runs a stateless (`persist=False`, `0` SQLite writes, worker `stdout → stderr` redirection) single-filer (`1 × 9`) or joint couple (`9 × 9`) Social Security `62–70` claiming-age sweep coupled with Bellman DP Roth conversions, or inspects saved sweeps (`saved_only`). | `datafile_slug?: string`, `mode?: "saved_only" \| "key_ages" \| "full_grid" = "key_ages"`, `optimization_goal?: "heirs" \| "self" \| "roth_bequest"`, `anchor_ss_claim_age?: int [62..70]`, `anchor_spouse_ss_claim_age?: int [62..70]` |
| 19 | `load_demo_datafile` | Materializes or refreshes one of the `6` bundled Stage 1–5 sample households into an isolated `demo_*` SQLite datafile (`mcp_demo_write_scope`, stamped `created_via_mcp = 1`) without mutating user household files. | `sample_name?: "demo_data" \| "starter_debt_paydown" \| "pre_retirement_catchup" \| "early_retiree_aca_bridge" \| "medicare_conversion_window" \| "rmd_and_inherited_ira" = "demo_data"`, `switch_active?: boolean = false` |
| 20 | `update_mcp_datafile` | Creates or iteratively populates an MCP-created (`created_via_mcp = 1`) sandbox or clone across turns (`new_name`, explicit `datafile_slug`, or active `created_via_mcp == 1` / isolated `"mcp_sandbox"` without touching `my_household.db`; raises `PermissionError` on any `created_via_mcp == 0` target), supporting optional `reset`, `profile_updates`, Day-0 `accounts` upserts (`shares` or settled EOD-derived `market_value`), `transactions`, `capex_items`, `portfolio_sleeves` (`classic_60_40` fallback), and `switch_active`. | `datafile_slug?: string`, `new_name?: string (1..64)`, `switch_active?: boolean = false`, `reset?: boolean = false`, `profile_updates?: object`, `accounts?: array[object]`, `transactions?: array[object]`, `capex_items?: array[object]`, `portfolio_sleeves?: array[object]`, `portfolio_id?: string = "primary"` |
| 21 | `export_mcp_datafile_backup` | Exports a lossless `ebenezer_backup_v1` archive strictly from a `created_via_mcp == 1` datafile (`PermissionError` on `my_household.db` and any `created_via_mcp == 0` DB) across 3 `< 32 KB` tiers with zero row truncation (Tier 1 plain JSON `<= 22,000` bytes; Tier 2 single-frame `ebenezer_backup_v1_gzip_b64` with `sha256`; Tier 3 deterministic `22,000`-char `part_index` chunks) and restore-safe `--mcp-redact-details` `$0.01` parity. | `datafile_slug?: string`, `part_index?: int >= 0 = 0`, `include_default_category_rules?: boolean = false` |

---

## 5. Resources (**31 Listed Resources**) & Resource Templates

`resources/list` returns exactly `31` concrete resources, and `resources/templates/list` exposes `ebenezer://guides/{slug}`:

1. `ebenezer://tax-rules/2026` — 2026 OBBBA brackets, `$6,000` Senior Bonus, `$40,000` SALT cap, LTCG/NIIT, IRC §86 SS, ACA §36B, Medicare IRMAA lookbacks, SECURE 2.0 RMDs, Rule 72(t) SEPP, and 50-state summary.
2. `ebenezer://schema/profile-and-bounds` — Canonical `user_profile` schema keys, valid enums, and single-source Pydantic bounds.
3. `ebenezer://specs/csv-import` — Contents of [`docs/CSV_IMPORT_SPEC.md`](CSV_IMPORT_SPEC.md) (with structured Python fallback).
4. `ebenezer://specs/backup-json` — Contents of [`docs/BACKUP_JSON_SPEC.md`](BACKUP_JSON_SPEC.md) (with structured Python fallback).
5. `ebenezer://guides/<slug>` (**27 guides**) — Every guide cataloged by `ebenezer/guides_loader.py`, plus `ebenezer://guides/catalog` on `resources/read`.

---

## 6. Prompts (**7 Prompts**)

`prompts/list` and `prompts/get` expose `7` structured, non-prescriptive workflows:

1. `retirement_readiness_audit` — Walks register balances, 5-stage status, cash-flow bootstrap, CapEx reserves, and Monte Carlo survival results, routing personal test numbers on empty starter setups to `update_mcp_datafile` (`datafile_slug?`).
2. `tax_and_roth_conversion_explore` — Explores Two-Stage Bellman DP vs. no-conversion baselines across ACA, IRMAA, and RMD phases (`datafile_slug?`, `optimization_goal?`).
3. `portfolio_and_trend_review` — Reviews `TWR`/`XIRR` performance, wash-sale pairs, and `MA`/`SMA`/`MMA` backtest trade histories (`datafile_slug?`, `portfolio_id?`).
4. `statement_import_troubleshooting` — Runs `diagnose_statement_file` and `validate_import_file` to resolve CSV/OFX formatting issues without exposing PII (`file_path*`, `account_id?`).
5. `reconciliation_diff_review` — Calls `preview_account_reconcile` to explain opening diffs, unmatched rows, and skipped-period bridges (`account_id*`, `datafile_slug?`).
6. `what_if_scenario_lab` — Runs stateless `run_what_if_scenario` comparisons and optionally builds or clones persistent sandboxes via `update_mcp_datafile` / `create_scenario_datafile` (`datafile_slug?`, `scenario_goal?`).
7. `learn_from_financial_guides` — Searches and summarizes relevant entries from the 27 financial guides (`topic*`, `track?`).

---

## 7. Client Configuration Examples

### Claude Desktop, Cursor, Windsurf, Zed, Antigravity & Local Ollama Clients (`mcpServers` JSON)

Compatible with **Claude Desktop**, **Cursor**, **Windsurf**, **Zed**, **Google Antigravity**, and **local offline Ollama clients (LM Studio, Continue, Cline)** using `claude_desktop_config.json` or the client's `mcp.json`:

```json
{
  "mcpServers": {
    "ebenezer-money": {
      "command": "/path/to/ebenezer/.venv/bin/python",
      "args": ["-m", "ebenezer", "--mcp", "--mcp-redact-details"]
    }
  }
}
```

### Claude Code, Gemini CLI & OpenAI Codex CLI

```bash
# Claude Code CLI
claude mcp add ebenezer-money -- /path/to/ebenezer/.venv/bin/python -m ebenezer --mcp --mcp-redact-details

# Gemini CLI
gemini mcp add ebenezer-money /path/to/ebenezer/.venv/bin/python -m ebenezer --mcp --mcp-redact-details

# OpenAI Codex CLI
codex mcp add ebenezer-money -- /path/to/ebenezer/.venv/bin/python -m ebenezer --mcp --mcp-redact-details
```

### Docker Compose (`docker exec -i`)

```json
{
  "mcpServers": {
    "ebenezer-money": {
      "command": "docker",
      "args": ["exec", "-i", "ebenezer", "python", "-m", "ebenezer", "--mcp", "--mcp-redact-details"]
    }
  }
}
```

See [`docs/DEPLOYMENT_OPERATIONS.md`](DEPLOYMENT_OPERATIONS.md) for standalone OCI container invocation (`docker run -i --rm -v ebenezer_data:/data ...`) and [`server.json`](../server.json) for MCP Registry metadata (`io.github.ebenezermoneyllc/ebenezer`).
