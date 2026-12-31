# Ebenezer Money Full Backup & Multi-Account Archive JSON Specification (`ebenezer_backup_v1`)

I designed `ebenezer_backup_v1` as the open, lossless JSON format behind **Export backup (.json)** (`GET /api/backup/export`) and **Restore backup or archive (.json)** (`POST /api/backup/preview-import` and `POST /api/backup/import`) in [`ebenezer/database.py`](../ebenezer/database.py). You can also target this JSON schema when migrating nested multi-account archives that do not fit into a flat CSV or TSV table.

📌 **Summary & Key Takeaways**

* **Start Simple Before Writing JSON**: Most users finish setup in 3 minutes by adding accounts, clicking **Set opening balances…** to enter today's starting cash, ticker share counts, and cost basis, entering Starting Cash-Flow Estimates or a planned retirement budget in **Settings → Profile & Tax Details**, and importing `.qfx`/`.ofx` or `.csv`/`.tsv` statements going forward.
* **Generic Archive & Program Migration Preview (`#program-migration-dialog` -> `#archive-preview-dialog`)**: Uploading a supported multi-account Moneydance `.json` export or a multi-account Quicken / Monarch / YNAB CSV or TSV export (`{"raw_text": "..."}`) calls `POST /api/backup/preview-import` and opens **Preview Archive Import** (`#archive-preview-dialog`), surfacing 100% of real accounts (`is_inactive`, `hide_on_hp`, and `hide == "yes"` badged explicitly) with per-row account type, owner (`person_1`, `person_2`, `joint`), closed flags, and destination `import_mode` (`new_file` recommended default, `merge` via SHA-256 fingerprint deduplication, or `replace_accounts` keeping profile & strategies while clearing stale `category_rules`/`payee_rules` unless `preserve_category_rules: true` is selected) while preserving `Parent: Subcategory` expense categories verbatim.
* **Lossless Single-Register, Multi-Portfolio, Split Transactions, Report Presets & Strategy State**: A `ebenezer_backup_v1` file serializes `system_state`, `user_profile`, `portfolios`, `accounts`, `transactions`, `transaction_splits`, `capex_items`, `portfolio_sleeves`, `saved_strategies`, `category_rules`, `payee_rules`, `report_configs`, and optional `spot_prices`, deriving every account's total value as `cash_balance + Σ(net_shares × live_price)` where `cash_balance` sums signed `amount` rows, `net_shares` sums signed `shares_delta` rows per ticker, and `live_price` is the latest adjusted market price.

---

## 1. Choosing the Fastest Onboarding Path

1. **3-Minute Statement Balance Start**: Add your accounts on **Accounts**, click **Set opening balances…** to record today's starting cash, share counts, and cost basis from your statements, enter Starting Cash-Flow Estimates or a planned retirement budget in **Settings → Profile & Tax Details**, and import `.qfx`/`.ofx` or `.csv`/`.tsv` statements going forward.
2. **Supported Formats (`CSV`, `TSV`, `OFX`, `QFX`, `SimpleFIN`, `ebenezer_backup_v1`, and Moneydance `.json`)**:
   - **CSV / TSV**: Single-account bank/brokerage statements or multi-account bulk tables (`Account` + optional `Account_Type`) via **Match CSV / TSV Columns & Preview Import** (see [`docs/CSV_IMPORT_SPEC.md`](CSV_IMPORT_SPEC.md)).
   - **OFX / QFX & SimpleFIN Bridge**: Structured bank and brokerage `<STMTTRN>` / `<INVTRANLIST>` files and optional read-only SimpleFIN pull tokens with SHA-256 deduplication.
   - **JSON Backups & Archives (`Restore backup or archive (.json)`)**: Restores full `ebenezer_backup_v1` exports directly or opens **Preview Archive Import** (`#archive-preview-dialog`) on Moneydance `.json` exports (`POST /api/backup/preview-import` -> `POST /api/backup/import` with `selected_account_ids` and `account_overrides`). Transfers to unselected accounts convert into account-named categories (seeding credit cards as `discretionary`, loans as `essential`, and bank/investment accounts as `non_recurring`) so imported account cash balances stay penny-exact while unchecked accounts stay out of Net Worth.
   - **Intentional `.QIF` Exclusion**: Legacy `.QIF` files are intentionally excluded because Quicken Classic for Mac dropped `.QIF` support years ago, `.QIF` omits unique `FITID` deduplication IDs, uses locale-ambiguous dates, and corrupts investment actions and paired transfer splits; use `CSV`/`TSV`, `OFX`/`QFX`, or 1-click **Reconcile** instead.
3. **Custom Nested Archive Conversion (`ebenezer_backup_v1`)**: Target the JSON structure below when converting hierarchical XML or JSON exports from other desktop finance tools.

---

## 2. Top-Level JSON Envelope

```json
{
  "schema": "ebenezer_backup_v1",
  "backup_schema_revision": 1,
  "app_version": "0.10.0",
  "exported_at": "2026-11-01T12:00:00Z",
  "spot_prices": [
    ["CUSTOM_FUND", "2026-10-31", 104.25]
  ],
  "tables": {
    "system_state": [],
    "user_profile": [],
    "portfolios": [],
    "accounts": [],
    "transactions": [],
    "transaction_splits": [],
    "capex_items": [],
    "portfolio_sleeves": [],
    "saved_strategies": [],
    "category_rules": [],
    "payee_rules": [],
    "report_configs": []
  }
}
```

* **`schema`** (required): Exact string identifier `"ebenezer_backup_v1"`. `migrate_backup_dict()`, `import_backup_dict()`, and `preview_backup_import_dict()` validate this schema string strictly.
* **`backup_schema_revision`**: Optional positive integer (`1` on the `v0.10.0+` baseline, stamped automatically by `export_backup_dict()` via `CURRENT_BACKUP_SCHEMA_REVISION`). When omitted on custom archives or `v0.10.0` exports, `migrate_backup_dict()` defaults cleanly to `1` and applies any sequential `(rev, rev + 1, fn)` forward migrators in `BACKUP_SCHEMA_MIGRATORS` (`rev 1 -> rev 2+`, with zero `rev 0` pre-`0.10.0` legacy shims) without mutating the caller's input dictionary. Booleans, non-integers, values `< 1`, and unrecognized future revisions (`> CURRENT_BACKUP_SCHEMA_REVISION`) fail fast with `ValueError` (`HTTP 400` on both `POST /api/backup/preview-import` and `POST /api/backup/import`) naming the unsupported revision and required Ebenezer Money upgrade.
* **`app_version`**: Optional SemVer string (`"0.10.0"` on Public Beta exports) stamped automatically by `export_backup_dict()` (`0.10.0` is the clean baseline including `accounts.is_deductible_mortgage`, `user_profile` tax, relocation, Schedule A, and asset-location columns, `category_rules`, `report_configs`, and SQLite view `v_cashflow_entries`; custom archives may omit optional columns, defaulting omitted `user_profile.user_timezone` to `"America/New_York"`, `retirement_planning_mode` to `"fixed_both"`, `defensive_sweep_ticker` to `"BIL"`, `market_poll_interval` to `"Daily"`, `intraday_poll_interval` to `"1h"`, `local_tax_rate` to `0.0`, `future_state` to `""`, `future_state_year` to `null`, `extend_salt_cap` to `0`, `asset_location_mode` to `"tax_efficient"`, `itemized_deduction_mode` to `"from_register"`, starting/override Schedule A fields to `0.0`, `accounts.is_deductible_mortgage` to `0`, `accounts.last_download_positions_json` to `"[]"`, and `capex_items` `target_date` / `created_date` / `funding_account_id` cleanly; rolling market-cache tables `market_prices`, `intraday_quotes`, and `intraday_session_bars` are excluded from the `12` exported user ledger tables).
* **`exported_at`**: Optional UTC ISO-8601 timestamp (`YYYY-MM-DDTHH:MM:SSZ`).
* **`spot_prices`**: Optional list of `[ticker, "YYYY-MM-DD", adj_close_price]` triples inserted with `source = 'archive_spot'` (`INSERT OR IGNORE`) to seed prices for custom or pre-history tickers without overwriting authoritative `'eod'` market bars.
* **`tables`**: Object mapping the `12` exported table names to lists of row objects. `system_state`, `user_profile`, `portfolios`, `transaction_splits`, `capex_items`, `portfolio_sleeves`, `saved_strategies`, `category_rules`, `payee_rules`, and `report_configs` may be omitted on custom imports (defaulting cleanly to `[]`); `import_backup_dict()` initializes default `system_state`, `user_profile`, and `"Primary Portfolio"` (`id="primary"`) rows automatically when absent.
* **MCP Provenance Isolation (`system_state.created_via_mcp`)**: `export_backup_dict()` strips `created_via_mcp` from `system_state` so JSON archives never carry or grant AI-write permissions. `import_backup_dict()` preserves the target database's existing `created_via_mcp` flag (`0` on `my_household.db` and user files) regardless of any smuggled `"created_via_mcp": 1` in external payloads, and Web UI imports via `POST /api/backup/import` force `created_via_mcp = 0` (`mcp_writable: false`) upon completion.
* **Compressed Envelope (`ebenezer_backup_v1_gzip_b64`)**: Large `ebenezer_backup_v1` backups (including Tier-2 payloads emitted by MCP `export_mcp_datafile_backup` to fit inside the `< 32 KB` stdio MCP budget without truncating rows) may be wrapped in an `ebenezer_backup_v1_gzip_b64` envelope:

```json
{
  "format": "ebenezer_backup_v1_gzip_b64",
  "sha256": "<64-char-hex-sha256-of-gzip-bytes>",
  "gzip_b64": "<base64-encoded-gzip-compact-ebenezer_backup_v1-json>"
}
```

  `unwrap_compressed_backup_envelope()` validates the `64`-character lowercase/uppercase hex `sha256` digest against the decoded `gzip` bytes and streams decompression (`65,536`-byte chunks) up to the `<= 256 MiB` (`BACKUP_DEFAULT_MAX_UPLOAD_MB`) safety cap across `migrate_backup_dict`, `preview_backup_import_dict`, `POST /api/backup/preview-import`, `POST /api/backup/import`, and MCP `validate_import_file`. Multi-part Tier-3 chunks (`"format": "ebenezer_backup_v1_gzip_b64_part"`) are rejected with an explicit instruction to concatenate all `gzip_b64_chunk` parts (`0 .. total_parts - 1`) into a single `ebenezer_backup_v1_gzip_b64` JSON file before uploading.

---

## 3. Table Schemas

### A. `accounts`

Every account uses a unique integer `id` (`≥ 1`) referenced by `transactions.account_id`.

* **`id`** (`int`, required): Primary key (`1, 2, 3, ...`).
* **`name`** (`str`, required): Display name (for example `"Primary Checking"` or `"Taxable Brokerage"`).
* **`account_type`** (`str`, required): Must be one of the 10 canonical account types:
    * Cash bucket: `"checking"`, `"savings"`, `"cash"`
    * Investment & retirement buckets: `"taxable"`, `"traditional"`, `"roth"`, `"hsa"`
    * Illiquid assets: `"other_asset"`
    * Liabilities (negative cash balances reduce net worth): `"credit_card"`, `"loan"`
* **`owner`** (`str`, optional, default `"person_1"`): `"person_1"`, `"person_2"`, or `"joint"`. Controls two-person Traditional IRA/401(k) RMD and age-59.5 penalty split in [`ebenezer/finance/decumulation.py`](../ebenezer/finance/decumulation.py).
* **`is_closed`** (`int | bool`, optional, default `0`): `1` / `true` for hidden or archived accounts (hidden by default behind **Show hidden accounts** on **Accounts** while preserving historical transfer pairing).
* **`portfolio_id`** (`str | null`, optional): Foreign key to `portfolios.id` (defaults to `"primary"` for investment types `"taxable"`, `"traditional"`, `"roth"`, `"hsa"`, and `null` for non-investment accounts).
* **`institution`** (`str`, optional, default `""`): Bank or custodian name.
* **`apy_yield`** (`float`, optional, default `0.0`): Decimal annual yield or APR in `[0.0, 1.0]` (`0.045` for `4.5%`; values `< 0.0` or `> 1.0` raise `ValueError`).
* **`is_deductible_mortgage`** (`int | bool`, optional, default `0`): `1` / `true` on `"loan"` accounts representing a qualifying primary/secondary home mortgage so `liability_engine.py` emits IRC §163(h)(3) prorated deductible mortgage interest (`$750,000` / `$375,000` MFS principal cap) into Schedule A (`v0.10.0+`).
* **`notes`** (`str`, optional, default `""`): Free-form account note.
* **`is_inherited`** (`int | bool`, optional, default `0`): `1` / `true` when the account is an Inherited / Beneficiary IRA (allowed only on `"traditional"` or `"roth"` accounts).
* **`inherited_rule`** (`str`, optional, default `"none"`): One of `"none"`, `"ten_year_no_annual"` (10-Year Rule without annual minimum, including Inherited Roth), `"ten_year_annual_rmd"` (10-Year Rule with annual IRS Table I minimum; `"traditional"` only), or `"lifetime_stretch"` (annual IRS Table I life-expectancy stretch).
* **`inherited_final_year`** (`int | null`, optional, default `null`): Calendar year (`2020–2100`) by Dec 31 of which the account must reach `$0` under either 10-Year Rule; `null` for `"lifetime_stretch"` or non-inherited accounts.
* **`inherited_death_year`** (`int | null`, optional, default `null`): Calendar year (`1980–2100`) of the original owner's death (required for `"ten_year_annual_rmd"` and `"lifetime_stretch"` to anchor the IRS Pub 590-B Table I single-life divisor).
* **`inherited_recalc_spouse`** (`int | bool`, optional, default `0`): `1` / `true` when an eligible surviving spouse recalculates the Table I factor each year under `"lifetime_stretch"`; `0` for non-recalculating subtract-1 schedules.
* **`inherited_initial_divisor`** (`float | null`, optional, default `null`): Optional manual override (`1.0–100.0`) for the Year-1 IRS Table I life-expectancy divisor; when `null`, computed automatically from the beneficiary owner's birth year.
* **`csv_column_mapping_json`** (`str`, optional, default `"{}"`): JSON-encoded saved column mapping.
* **`last_reconciled_date`** (`str`, optional, default `""`), **`last_statement_balance`** (`float | null`, optional, default `null`), **`last_download_start`** (`str`, optional, default `""`), **`last_download_end`** (`str`, optional, default `""`), **`last_download_ledger_bal`** (`float | null`, optional, default `null`), **`last_download_as_of`** (`str`, optional, default `""`), and **`last_download_positions_json`** (`str`, optional, default `"[]"`, compact JSON list of `{"ticker": "VTI", "shares": 100.0}` statement `<INVPOS><UNITS>` holdings): Statement reconciliation watermark and latest `OFX`/`QFX`/`CSV`/`SimpleFIN` download metadata.
* **`version`** (`int`, optional, default `1`) and **`updated_at`** (`str`, optional UTC ISO timestamp, populated automatically when omitted).

### B. `transactions` & `transaction_splits`

Ebenezer Money uses a single unified register per account—there is no separate `holdings` table. Cash balances, share counts, and average-cost basis are computed chronologically from `transactions`, keeping `1 row == 1 statement entry`.

* **`id`** (`int`, optional on custom imports; required when linking paired transfers via `transfer_tx_id` or split rows via `transaction_splits.transaction_id`).
* **`account_id`** (`int`, required): Foreign key to `accounts.id`.
* **`posted_date`** (`str`, required): ISO date `"YYYY-MM-DD"`.
* **`tx_type`** (`str`, required): One of the 11 canonical transaction types:
    * Cash entries: `"cash_in"`, `"cash_out"`, `"transfer"`, `"opening_cash"`, `"balance_adjustment"`
    * Security entries: `"buy"`, `"sell"`, `"reinvest_div"`, `"shares_in"`, `"shares_out"`, `"stock_split"`
* **`payee`** (`str`, required): Non-empty merchant, employer, transfer label, or trade description.
* **`amount`** (`float`, required): Signed dollar cash impact on the account (`-250.00` for outflows or cash-funded stock purchases, `3500.00` for deposits or stock sale proceeds, `0.0` for `shares_in` or `reinvest_div`).
* **`is_split`** (`int`, optional, default `0`): `1` when itemized across two or more `transaction_splits` rows (`category = "split"` on the parent row), else `0`.
* **`category`** (`str`, optional, default `"essential"` on manual API entries; unmapped imported statement outflows default to `"uncategorized"`): Canonical `category_rules.category_key` tag (`"salary"`, `"bonus"`, `"uncategorized"`, `"essential"`, `"groceries"`, `"utilities"`, `"housing"`, `"healthcare"`, `"property_tax"`, `"taxes"`, `"discretionary"`, `"dining"`, `"travel"`, `"shopping"`, `"charity"`, `"investment"`, `"dividend"`, `"interest"`, `"social_security"`, `"pension"`, `"annuity"`, `"other_inflow"`, `"transfer"`, `"contribution"`, `"nondeductible_ira_contribution"`, `"employer_match"`, `"rmd"`, `"qcd"`, `"roth_conversion"`, `"sepp_distribution"`, `"taxable_withdrawal"`, `"opening"`, `"adjustment"`, `"reconcile_adjustment"`, `"capex"`, `"split"`, or any user-defined `Parent: Subcategory` key; legacy duplicate aliases such as `"401k_contribution"`, `"ira_contribution"`, `"roth_contribution"`, `"hsa_contribution"`, `"medical"`, `"opening_balance"`, `"wages"`, `"paycheck"`, and `"income"` normalize automatically to their canonical keys at the backup/import boundary).
* **`ticker`** (`str`, optional, default `""`), **`asset_class`** (`"stock"`, `"bond"`, or `"cash"`), **`shares_delta`** (`float`), **`price_per_share`** (`float`), **`fee`** (`float`), **`cost_basis_delta`** (`float`): Security position fields.
* **`transfer_account_id`** (`int | null`, optional) and **`transfer_tx_id`** (`int | null`, optional): Counterparty account and paired mirror transaction ID for internal transfers.
* **`reconciled`** (`int`, default `0`), **`memo`** (`str`, default `""`), **`external_id`** (`str | null`), and **`fingerprint`** (`str`, optional SHA-256 digest computed automatically when omitted).
* **`entry_source`** (`str`, optional, default `"user_entered"`): Provenance tag (`"user_entered"`, `"downloaded"`, or `"system_adjustment"`).
* **`reconcile_status`** (`str`, optional, default `"active"`): `"active"` or `"superseded"` (`"superseded"` manual or healed-bridge rows have `$0.00` impact on account balances, positions, and Cash-Flow Sankey totals while remaining restorable via 1-click undo).
* **`superseded_by_tx_id`** (`int | null`, optional, default `null`) and **`reconcile_bridge_window`** (`str`, optional, default `""`, e.g. `"2026-02-01..2026-02-28"` on skipped-period bridge adjustments so backfilling the missing statement later supersedes the bridge row automatically).
* **`transaction_splits`** (optional child table): Each split item records `transaction_id` (`int`), `split_order` (`int`), signed `amount` (`float`, summing cent-exact to parent `transactions.amount`), `category` (`str`), `memo` (`str`), `transfer_account_id` (`int | null`), and `transfer_tx_id` (`int | null`).

### C. `portfolios`, `capex_items`, `portfolio_sleeves`, `saved_strategies`, `category_rules` & `payee_rules`

* **`portfolios`**: `id` (`str` primary key, `"primary"` for the default portfolio or UUID), `name` (`str`, unique), `strategy_source` (`str`, optional, default `""` for custom sleeves, `"preset:<preset_id>"` for a built-in `MODEL_PORTFOLIOS` template, or `"saved:<id>"` referencing `saved_strategies.id`; remapped by strategy name on `merge` and reset to `""` when the referenced saved strategy is absent), `is_primary` (`0` or `1`), `sort_order` (`int`), `version` (`int`), `created_at` (`str`), `updated_at` (`str`).
* **`capex_items`**: `id`, `name`, `origin_type` (`"planned_future"`, `"pre_existing_asset"`, or `"register_linked"`), `funding_source` (`"standard"` default or `"qcd"` for age-`70½+` IRA Qualified Charitable Distributions), `owner` (`"person_1"` default or `"person_2"`), `funding_account_id` (`int | null`, optional open non-inherited `"checking"`, `"savings"`, `"cash"`, or `"taxable"` account ID holding deferred cash reserves), signed `cost`, `start_year`, `target_date` (`"YYYY-MM-DD"`, synchronized with `start_year = int(target_date[:4])`), `created_date` (`"YYYY-MM-DD"` saving start anchor), `recurrence_years`, `ongoing_annual_spend_delta`, `end_year`, `max_cycles`, `linked_transaction_id`, `is_retired`. Omitted `funding_source`, `owner`, `funding_account_id`, `target_date`, and `created_date` fields on custom archives default automatically on import.
* **`portfolio_sleeves`**: `id`, `portfolio_id` (`str`, default `"primary"`), `ticker`, `target_weight_pct` (summing to `100.0` per portfolio), `trend_rule` (`"none"` Buy & Hold default, `"MA"` 50/200-Day Moving Average, `"SMA"` Single Moving Average (SMA), or `"MMA"` Multi-Moving Average (MMA)), `sort_order`.
* **`saved_strategies`**: `id` (`str` UUID), `name` (`str`), `sleeves_json` (JSON list of sleeve objects), `created_at` (`str`).
* **`category_rules`**: `category_key` (`str` normalized primary key), `display_name` (`str`, optional human-readable label), `flow_group` (`"essential"`, `"discretionary"`, `"non_recurring"`, `"earned_income"`, `"social_security"`, `"pension_annuity"`, `"yield_income"`, `"other_inflow"`, `"retirement_contribution"`, `"retirement_distribution"`, or `"ledger_system"`), `tax_group` (`"none"` default, `"charitable"`, `"medical"`, `"property_tax"`, `"state_local_tax"`, `"mortgage_interest"`, `"federal_income_tax"`, `"form_8606_nondeductible_ira"`, `"sched_c_business"`, `"sched_e_rental"`, `"childcare_2441"`, `"education_8863_529"`, or `"adjustments_and_credits"`), `annual_max_dollars` (`float | null`, allowed on spending `flow_group` rows and `null` on income/system rows), `is_system` (`0` or `1`, `1` on protected double-entry, yield, and retirement rows), `version`, `updated_at`. Legacy `ebenezer_backup_v1` rows supplying `spend_tier` (`"essential"`, `"discretionary"`, or `"ignore"`) or duplicate starter aliases upgrade automatically at the validator boundary.
* **`payee_rules`**: `id` (`int`), `match_pattern` (`str`, unique normalized lowercase pattern), `normalized_payee` (`str`, optional clean merchant display name), `category` (`str`), `match_mode` (`"exact"` or `"contains"`), `source` (`"learned"` or `"manual"`), `version` (`int`), `updated_at` (`str`).

### D. `user_profile` (Optional Singleton `id: 1`)

* **Person 1**: `person_1_name`, `birth_year` (4-digit calendar year; `age = current_year - birth_year` is hydrated read-only), `retirement_age`, `plan_end_age`, `is_retired` (`0` or `1`), `ss_annual_fra`, `ss_claim_age`, `pension_annual`, `pension_start_age`, `pension_end_age`, `pension_has_cola` (`0` or `1`).
* **Person 2 (Spouse / Partner)**: `has_partner` (`0` or `1`), `person_2_name`, `spouse_birth_year` (4-digit calendar year; `spouse_age` hydrated read-only), `spouse_retirement_age`, `spouse_plan_end_age`, `spouse_is_retired` (`0` or `1`), `spouse_ss_annual_fra`, `spouse_ss_claim_age`, `spouse_pension_annual`, `spouse_pension_start_age`, `spouse_pension_end_age`, `spouse_pension_has_cola` (`0` or `1`), `joint_paycheck_p1_share_pct` (`50.0` default, `0.0–100.0`).
* **In-Retirement Spending, Pre-History Starting Estimates, Tax, Healthcare & Simulation Settings**: `retirement_planning_mode` (`"fixed_both"` default, `"solve_age"`, or `"solve_spend"`), `retirement_spend_mode` (`"match_current"` default or `"planned_budget"`), `planned_retirement_spend` (`0.0` default), `bootstrap_threshold_months` (`12` default, `0 | 3 | 6 | 12`), `starting_net_pay_annual`, `starting_trad_contrib_annual`, `starting_roth_hsa_contrib_annual`, `starting_spending_annual`, `starting_property_tax_annual` (`0.0` default), `starting_mortgage_interest_annual` (`0.0` default), `starting_charitable_annual` (`0.0` default), `starting_medical_annual` (`0.0` default), `filing_status` (`"married_filing_jointly"`, `"single"`, `"head_of_household"`, or `"married_filing_separately"`), `household_size` (statutory ACA §36B tax household size), `state` (2-letter code), `state_tax_rate`, `local_tax_rate` (`0.0` default, percentage add-on `0.0–15.0`), `future_state` (`""` default or 2-letter planned relocation state/DC), `future_state_year` (`null` default or calendar move year `2025–2100`), `extend_salt_cap` (`0` default, `1` to extend the OBBBA `$40,000` SALT cap past 2029), `asset_location_mode` (`"tax_efficient"` default for Constant-Risk Household Tax Location, or `"uniform"`), `itemized_deduction_mode` (`"from_register"` default or `"custom_override"`), `override_property_tax_annual` (`0.0` default), `override_mortgage_interest_annual` (`0.0` default), `override_charitable_annual` (`0.0` default), `override_medical_annual` (`0.0` default), `user_timezone` (`"America/New_York"` default; canonical IANA geographic identifier such as `"America/Denver"`, `"Pacific/Honolulu"`, `"Europe/London"`, `"Asia/Tokyo"`, or `"UTC"`, normalizing `"Etc/UTC"` -> `"UTC"` and legacy `US/*` links while rejecting raw offsets, `Etc/GMT*`, and single-token abbreviations), `daily_update_time` (`"16:30"` default, evaluated in `user_timezone` once NYSE `16:20` / `13:20 ET` settlement has passed), `swr_target_pct` (`0.5–15.0`), `spending_policy` (`"fixed"` or `"dynamic"`), `swr_adjustment` (`50.0` default, `0.0–200.0`), `change_cap_upper` (`5.0` default, `0.0–50.0`), `change_cap_lower` (`2.5` default, `0.0–50.0`), `withdrawal_floor` (`90.0` default, `0.0–100.0`), `aca_benchmark_premium`, `prior_2yr_magi`, `prior_1yr_magi`, `legacy_tax_rate`, `optimization_goal` (`"heirs"` default, `"self"`, or `"roth_bequest"`), `do_conversions` (`1` default, `0` to disable automatic Roth conversions), `extend_senior_bonus` (`0` default, `1` to extend the `$6,000` Senior Bonus past 2028), `enable_sepp` (`0` or `1`), `inflation_rate`, `projection_dollars_mode` (`"real"` default for today's real dollars, or `"nominal"` for future nominal dollars), `mc_runs` (`250` default, `50–2000`), `slippage_rate_pct` (`0.05` default, `0.0–5.0`), `defensive_sweep_ticker` (`"BIL"` default; `"CASH"` for 3-month T-bill yields via `^IRX`, built-in `"BIL"`, `"SHV"`, `"TFLO"`, `"SHY"`, or any uppercase ticker backed by `≥ 30` `'eod'` daily bars in `market_prices`), `trend_strategy_overrides` (JSON object of per-asset-category `MA`/`SMA`/`MMA` window, stop-retention, and band-weight overrides), `return_haircut` (`"0%"`, `"-1%"`, `"-2%"`, `"-10% rel"`, `"-20% rel"`, or `"-30% rel"`), `retirement_return_basis` (`"auto"` default resolving to `"classic_60_40"` when unretired and `"target_strategy"` when retired, or `"classic_60_40"`, `"boglehead_3_fund"`, `"permanent_portfolio"`, `"sp500_buy_hold"`, `"target_strategy"`, or `"saved:<id>"`), `trend_rule` (`"none"`, `"MA"`, `"SMA"`, or `"MMA"`), `tracked_market_tickers` (`"DIA, SPY, QQQ, ^IRX, ^TNX"` default), `market_poll_interval` (`"Daily"` default or `"Manual"`; retired intervals raise `ValueError`), `intraday_poll_interval` (`"1h"` default, `"15m"`, or `"Manual"`), `enable_simplefin` (`0` default or `1`; SimpleFIN Access URLs live strictly in `<data_dir>/secrets.json`, never in `ebenezer_backup_v1`), `stage_override` (`0` for auto-detect, or `1..5`). Unrecognized non-schema keys in `user_profile` are ignored on `import_backup_dict()`.

---

### E. `report_configs` (Report Presets & 4-Mode Import Rules)

Defined in the `v0.10.0` baseline for the **Reports** tab ([`docs/CUSTOM_REPORTS_SPEC.md`](CUSTOM_REPORTS_SPEC.md)):

* **`report_configs`**: `report_id` (`str` matching `^[a-z][a-z0-9_]{1,63}$`, primary key), `is_hidden` (`0` or `1`, default `0`), `default_display_mode` (`"table"`, `"chart"`, or `"both"`, default `"table"`), `default_chart_type` (`"bar"`, `"grouped_bar"`, `"stacked_bar"`, `"line"`, or `"pie"`, default `"grouped_bar"`), `saved_filters_json` (strict finite JSON object string, default `"{}"`), `sort_order` (`int` in `0..10000`, default `100`), `version` (`int >= 1`), `updated_at` (`str` UTC ISO timestamp).
* **4-Mode `import_backup_dict()` Semantics**:
    1. **`replace`**: Wipes and restores all `12` tables cleanly, including `report_configs` (defaulting to `[]` when omitted on custom archives).
    2. **`new_file`**: Creates a fresh `<slug>.db` and executes `replace` into it.
    3. **`replace_accounts`**: Preserves existing destination `report_configs` rows (`preserve_existing_reports`), while upserting any incoming rows by `report_id` (`version = version + 1`) when non-empty in the archive.
    4. **`merge`**: Non-destructively inserts missing `report_configs` rows by `report_id` (skipping existing keys), returning inserted counts in `row_counts` and bumping `state_revision` once.

## 4. Minimal Multi-Account Example

```json
{
  "schema": "ebenezer_backup_v1",
  "backup_schema_revision": 1,
  "exported_at": "2026-11-01T12:00:00Z",
  "tables": {
    "accounts": [
      {
        "id": 1,
        "name": "Primary Checking",
        "account_type": "checking",
        "owner": "joint",
        "institution": "Example Credit Union",
        "apy_yield": 0.01
      },
      {
        "id": 2,
        "name": "Taxable Brokerage",
        "account_type": "taxable",
        "owner": "joint",
        "institution": "Example Brokerage",
        "apy_yield": 0.045
      },
      {
        "id": 3,
        "name": "Rewards Card",
        "account_type": "credit_card",
        "owner": "person_1",
        "institution": "Example Card",
        "apy_yield": 0.0
      }
    ],
    "transactions": [
      {
        "id": 1,
        "account_id": 1,
        "posted_date": "2026-10-01",
        "tx_type": "opening_cash",
        "payee": "Opening Statement Balance",
        "amount": 18500.0,
        "category": "opening",
        "reconciled": 1
      },
      {
        "id": 2,
        "account_id": 2,
        "posted_date": "2026-10-01",
        "tx_type": "shares_in",
        "payee": "Opening VTI Position",
        "amount": 0.0,
        "category": "opening",
        "ticker": "VTI",
        "asset_class": "stock",
        "shares_delta": 120.0,
        "price_per_share": 250.0,
        "cost_basis_delta": 24000.0,
        "reconciled": 1
      },
      {
        "id": 3,
        "account_id": 3,
        "posted_date": "2026-10-05",
        "tx_type": "cash_out",
        "payee": "Neighborhood Grocery",
        "amount": -185.40,
        "category": "groceries",
        "reconciled": 1
      },
      {
        "id": 4,
        "account_id": 1,
        "posted_date": "2026-10-12",
        "tx_type": "transfer",
        "payee": "Card Autopay",
        "amount": -185.40,
        "category": "transfer",
        "transfer_account_id": 3,
        "transfer_tx_id": 5,
        "reconciled": 1
      },
      {
        "id": 5,
        "account_id": 3,
        "posted_date": "2026-10-12",
        "tx_type": "transfer",
        "payee": "Card Autopay",
        "amount": 185.40,
        "category": "transfer",
        "transfer_account_id": 1,
        "transfer_tx_id": 4,
        "reconciled": 1
      }
    ],
    "portfolio_sleeves": [
      {
        "id": 1,
        "ticker": "VTI",
        "target_weight_pct": 70.0,
        "trend_rule": "MMA",
        "sort_order": 0
      },
      {
        "id": 2,
        "ticker": "BND",
        "target_weight_pct": 30.0,
        "trend_rule": "none",
        "sort_order": 1
      }
    ],
    "capex_items": [
      {
        "id": 1,
        "name": "Exterior Paint & Roof Maintenance",
        "origin_type": "planned_future",
        "cost": -18000.0,
        "start_year": 2030,
        "recurrence_years": 15
      }
    ]
  }
}
```

---

## 5. Privacy-Safe Prompt for Custom Nested Archives

Never upload real balances, names, or account numbers to external chatbots. Because this prompt produces a standalone local Python 3 data-conversion script (not an Ebenezer Money codebase extension), paste **only** a sanitized structural skeleton into an AI assistant with the prompt below, run the returned script locally (`python3 convert_export.py input_file output.json`), verify the generated JSON locally against a synthetic sample and via **Settings → Restore backup or archive (.json)** preview before importing into a live household datafile:

```text
Write a Python 3 script (`convert_export.py input_file output.json`) using only the Python standard library (`json`, `csv`, `xml.etree.ElementTree`, `sys`, `datetime`) that converts my sanitized export structure into a UTF-8 JSON file matching Ebenezer Money's `ebenezer_backup_v1` schema:
- Top-level keys: `"schema": "ebenezer_backup_v1"`, `"backup_schema_revision": 1`, and `"tables": {"accounts": [...], "transactions": [...]}`
- `accounts`: integer `id` (1..N), `name`, `account_type` in `{"checking","savings","cash","taxable","traditional","roth","hsa","credit_card","loan","other_asset"}`, `owner` in `{"person_1","person_2","joint"}`, `is_closed` (0 or 1)
- `transactions`: `id`, `account_id`, `posted_date` ("YYYY-MM-DD"), `tx_type` in `{"cash_in","cash_out","transfer","opening_cash","balance_adjustment","buy","sell","reinvest_div","shares_in","shares_out","stock_split"}`, `payee`, signed `amount`, `category`, plus `ticker`, `asset_class` ("stock"|"bond"|"cash"), `shares_delta`, `price_per_share`, `cost_basis_delta` for security rows, and `transfer_account_id` + `transfer_tx_id` for paired transfers.
- Include a `--verify` self-check (or local verification instructions) testing the script on a synthetic input fixture to assert valid UTF-8 JSON, `schema == "ebenezer_backup_v1"`, unique account IDs, valid ISO dates, finite numbers (`allow_nan=False`), and balanced paired transfers before converting real data locally.

Sanitized structure sample (NO real names, account numbers, or balances):
<PASTE SANITIZED STRUCTURE SKELETON HERE>
```
