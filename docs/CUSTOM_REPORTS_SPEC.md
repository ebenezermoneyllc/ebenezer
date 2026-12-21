# Ebenezer Money Declarative Reports Architecture Specification

*Functional Source License, Version 1.1, Apache 2.0 Future License (`FSL-1.1-ALv2`) — Copyright © 2026 Ebenezer Money LLC.*

I built the declarative Reports framework (`ebenezer/reports/`) and the 7th **Reports** tab so contributors can author new built-in financial reports in pure 64-bit Python (`ebenezer/reports/builtin/`) without duplicating HTML templates, database schemas, or JavaScript renderers.

---

## 1. Architecture & Built-In Module Registration

* **Built-In Reports (`ebenezer/reports/builtin/*.py`)**: Five built-in reports ship in `ebenezer/reports/builtin/` and are imported explicitly via `BUILTIN_REPORT_MODULES` in [`ebenezer/reports/builtin/__init__.py`](../ebenezer/reports/builtin/__init__.py) using `importlib.import_module`:
    1. `spending_by_category` — [`spending_by_category.py`](../ebenezer/reports/builtin/spending_by_category.py)
    2. `cash_flow_by_period` — [`cash_flow_by_period.py`](../ebenezer/reports/builtin/cash_flow_by_period.py)
    3. `payee_summary` — [`payee_summary.py`](../ebenezer/reports/builtin/payee_summary.py)
    4. `tax_deductions_and_contributions` — [`tax_deductions_and_contributions.py`](../ebenezer/reports/builtin/tax_deductions_and_contributions.py) (querying baseline SQLite view `v_cashflow_entries` via [`cashflow_query.py`](../ebenezer/reports/builtin/cashflow_query.py) and classifying cash-flow `flow_group` plus all `13` IRS schedule/form `tax_group` buckets through SQLite `category_rules`)
    5. `capital_gains` — [`capital_gains.py`](../ebenezer/reports/builtin/capital_gains.py) (reference implementation for lot-level accounting reports)
* **Exported Symbols**: A report module exports `REPORT: ReportDefinition` (or `REPORTS: Sequence[ReportDefinition]` / `get_reports() -> Sequence[ReportDefinition]`), discovered by [`ebenezer/reports/registry.py`](../ebenezer/reports/registry.py).
* **Contributor Workflow**: Open a GitHub Issue and get maintainer sign-off before opening a feature pull request ([`CONTRIBUTING.md`](../CONTRIBUTING.md)). Model new reports on [`capital_gains.py`](../ebenezer/reports/builtin/capital_gains.py) or [`spending_by_category.py`](../ebenezer/reports/builtin/spending_by_category.py) and register the module path in `BUILTIN_REPORT_MODULES`.

### Non-Negotiable Framework Rules

1. **100% 64-Bit Python Math**: Run all SQL queries, lot tracking, aggregations, totals, and CSV formatting in Python (`get_db_connection(db_path=db_path, write=False)`). Keep JavaScript strictly for generic DOM rendering.
2. **Zero Silent Fallbacks & Zero Truncation**: Never `LIMIT` or sample transactions behind totals or CSV exports, and never use silent `$0` cost-basis fallbacks when opening lots or `shares_in` rows lack basis (flag missing basis explicitly with `None` numeric cells and a warning entry).
3. **Non-Prescriptive Wording**: Present backward-looking register facts and accounting estimates only; never emit buy/sell directives or tax-filing advice.
4. **Token-Only Chart Colors**: Reference color tokens strictly via `(viz_group, viz_token)` from [`ebenezer/viz_config.py`](../ebenezer/viz_config.py); never embed raw hex or `rgba(...)` literals in JS.

---

## 2. Declarative Python Report Contract (`ebenezer/reports/contract.py`)

Every report declares a frozen [`ReportDefinition`](../ebenezer/reports/contract.py) dataclass validated at import time.

### A. `ReportDefinition`

| Field | Type & Constraint | Purpose |
| :--- | :--- | :--- |
| `report_id` | `str` (`^[a-z][a-z0-9_]{1,63}$`) | Unique identifier used in URLs, DB presets, and CSV filenames |
| `title` | `str` (non-empty) | Display title in the report picker and header |
| `subtitle` | `str` | Concise 1-line subtitle under the report heading |
| `runner` | `Callable[[Dict[str, Any], Optional[Path]], Any]` | Pure Python runner receiving `(validated_filters, db_path)` |
| `category` | `str` (default `"Tax & Ledger"`) | Logical report grouping label |
| `description` | `str` (default `""`) | Fallback description when `subtitle` is empty |
| `notice` | `str` (default `""`) | Factual, non-prescriptive methodology banner rendered above results |
| `filters` | `Tuple[ReportFilterSpec, ...]` | Ordered declarative filter controls (unique keys) |
| `columns` | `Tuple[ReportColumnSpec, ...]` | Ordered table & CSV columns (unique keys) |
| `default_display_mode` | `"table" \| "chart" \| "both"` (default `"table"`) | Initial view mode (overridable per user preset) |
| `default_chart_type` | `VALID_CHART_TYPES` (default `"grouped_bar"`) | Initial chart type when viewing charts |
| `allowed_chart_types` | `Tuple[str, ...]` | Subset of `("bar", "grouped_bar", "stacked_bar", "line", "pie")` |
| `supports_csv` | `bool` (default `True`) | Enables CSV export endpoint and button |

### B. `ReportFilterSpec`

`VALID_FILTER_TYPES` supports seven declarative input types:

| `filter_type` | Normalized Python Value | Notes & Validation |
| :--- | :--- | :--- |
| `"calendar_year"` | `"last_12m"`, `"ytd"`, `"all"`, `"custom"`, or `"YYYY"` string (or `default`) | Bounded by `min_value`/`max_value` (defaults `1900..2200`); `/api/reports` hydrates available register years |
| `"date"` | `"YYYY-MM-DD"` string or `None` | Validated via `date.fromisoformat`; if both `start_date` and `end_date` exist, `start_date > end_date` raises `ValueError` |
| `"account_multi"` | `List[int]` of positive IDs, or `None` | Supports `include_closed_accounts` (`bool`, default `True`), `allowed_account_types`, and `default_account_types`; closed/hidden accounts stay behind an unchecked `Show hidden accounts (N)` toggle by default |
| `"select"` | `str` or `None` | Validated against `options` (`Tuple[Dict[str, str], ...]` of `{"value": ..., "label": ...}`) |
| `"boolean"` | `bool` | Accepts `bool`, `0`/`1`, or `"true"`/`"false"` |
| `"number"` | `float` or `None` | Rejects `bool`, `NaN`, and `Inf`; enforces `min_value` / `max_value` |
| `"text"` | `str` | Stripped text capped at `max_value` (default `DEFAULT_REPORT_TEXT_MAX_LEN = 200`) |

`validate_and_normalize_report_filters(report_def, raw_filters)` rejects unknown filter keys, non-finite numbers, invalid ISO dates, and `start_date > end_date` before invoking `runner`.

### C. `ReportColumnSpec`

Each column in `ReportDefinition.columns` specifies:

* `key: str` — row dictionary key (also checked against `totals` for footer cells)
* `label: str` — human-readable table & CSV column header
* `col_type: str` — one of `"text"`, `"date"`, `"currency"`, `"number"`, `"percent"`, `"badge"`, `"flag"`
* `align: str` — `"left"` (default) or `"right"`
* `include_in_csv: bool` — default `True`
* `sortable: bool` — default `True`

### D. `ReportChartSpec`, `ReportChartSeriesSpec` & `viz_config.py` Tokens

Build charts with [`ReportChartSpec`](../ebenezer/reports/contract.py) and [`ReportChartSeriesSpec`](../ebenezer/reports/contract.py). `resolve_viz_color(viz_group, viz_token)` validates every series against [`ebenezer/viz_config.py`](../ebenezer/viz_config.py) (`"cones"` maps canonically to `"wealth_cone"` via `canonical_viz_group_key()`), rejects unknown groups or tokens with `ValueError`, and attaches the resolved hex value alongside `(viz_group, viz_token)` so `tab_reports.js` resolves `WC.viz()` directly with zero raw hex in JavaScript.

| `viz_group` | Source Dict in `ebenezer/viz_config.py` | Valid `viz_token` Examples |
| :--- | :--- | :--- |
| `"semantic"` | `SEMANTIC_TOKENS` | `"accent"`, `"green"`, `"red"`, `"amber"`, `"text_main"`, `"text_muted"`, `"text_subtle"` |
| `"tax_buckets"` | `TAX_BUCKET_TOKENS` | `"taxable"`, `"traditional"`, `"roth_hsa"`, `"hsa"`, `"cash"`, `"home_other"`, `"liabilities"`, `"beneficiary_ira"` |
| `"asset_classes"` | `ASSET_CLASS_TOKENS` | `"stock"`, `"bond"`, `"cash"`, `"other"` |
| `"cash_flow"` | `CASH_FLOW_TOKENS` | `"earned_salary"`, `"social_security"`, `"pension"`, `"taxable_yield"`, `"essential"`, `"discretionary"`, `"taxes_paid"`, `"net_savings"` |
| `"strategy_slots"` | `STRATEGY_SLOT_TOKENS` | `"slot_1"`, `"slot_2"`, `"slot_3"`, `"slot_4"`, `"slot_5"` |
| `"wealth_cone"` *(or `"cones"`)* | `CONE_TOKENS` | `"p10_line"`, `"p50_median"`, `"p90_line"`, `"optimal_plan"`, `"after_tax_wealth"`, `"naive_plan"`, `"what_if_line"` |

Valid `chart_type` values are `"bar"`, `"grouped_bar"`, `"stacked_bar"`, `"line"`, and `"pie"`. Valid `y_format` values are `"currency"`, `"number"`, and `"percent"`. All numeric fields in `data_rows` must be finite (`math.isfinite`).

### E. Runner Output (`ReportExecutionResult`) & CSV Export (`export_report_csv`)

A runner returns either a `ReportExecutionResult` instance or a matching dictionary:

* `report_id`, `columns`, `rows`, `subtotals`, `totals`, `summary_cards`, `warnings`, `charts`, `applied_filters`, `notice`.
* Missing numeric/currency values (such as unverified `price_paid` or `gain_loss`) MUST be `None` rather than `0.0`.
* `export_report_csv(report_def, result)` serializes every column with `include_in_csv=True` to UTF-8 CSV using `\n` line terminators, neutralizes spreadsheet formula prefixes (`=`, `+`, `-`, `@`, `\t`, `\r`) via canonical `sanitize_csv_text_cell()` in [`ebenezer/text_keys.py`](../ebenezer/text_keys.py), formats `None` cells strictly as `""` (never `"0.00"` or `"None"`), and appends labeled `Subtotal — <label>` and `Grand Total` rows matching UI totals 1-to-1.

---

## 3. Preset Storage (`report_configs`), Concurrency & Backups

### A. Baseline SQLite Table (`report_configs`)

Defined in the `v0.10.0` baseline DDL in [`ebenezer/db/connection.py`](../ebenezer/db/connection.py):

```sql
CREATE TABLE IF NOT EXISTS report_configs (
    report_id TEXT PRIMARY KEY,
    is_hidden INTEGER NOT NULL DEFAULT 0 CHECK (is_hidden IN (0, 1)),
    default_display_mode TEXT NOT NULL DEFAULT 'table'
        CHECK (default_display_mode IN ('table', 'chart', 'both')),
    default_chart_type TEXT NOT NULL DEFAULT 'grouped_bar',
    saved_filters_json TEXT NOT NULL DEFAULT '{}',
    sort_order INTEGER NOT NULL DEFAULT 100,
    version INTEGER NOT NULL DEFAULT 1,
    updated_at TEXT NOT NULL DEFAULT (datetime('now'))
);
```

### B. Repository Functions, Optimistic Concurrency & Endpoints

[`ebenezer/db/reports_repository.py`](../ebenezer/db/reports_repository.py) (re-exported by [`ebenezer/database.py`](../ebenezer/database.py)) owns all preset reads and writes:

* **Reads (`write=False`)**: `list_report_configs`, `get_report_config` (parsing `saved_filters_json` via `parse_strict_json_str`).
* **Writes (`write=True`)**: `upsert_report_config`, `delete_report_config` (acquiring `DB_WRITE_LOCK`, enforcing `allow_nan=False` finite JSON, checking `expected_version` -> `ConflictError` / `HTTP 409`, incrementing `version = version + 1`, and bumping `state_revision`).
* **HTTP Endpoints ([`ebenezer/api_reports.py`](../ebenezer/api_reports.py))**:
    * `GET /api/reports` — catalog (`reports`, `hidden_reports`, `accounts`).
    * `POST /api/reports/{report_id}/run` and `GET /api/reports/{report_id}/run` — validate filters and execute in a worker thread.
    * `POST /api/reports/{report_id}/export.csv` and `GET /api/reports/{report_id}/export.csv` — stream UTF-8 CSV attachment.
    * `PATCH /api/reports/{report_id}/config` — save `default_display_mode`, `default_chart_type`, `saved_filters`, `is_hidden`, or `sort_order`.
    * `POST /api/reports/{report_id}/hide` and `POST /api/reports/{report_id}/unhide` — 1-click reversible visibility toggle.

### C. `ebenezer_backup_v1` 4-Mode Backup/Restore Support

`report_configs` is part of `BACKUP_EXPORT_TABLES` (`12` mutable user-state tables in [`ebenezer/db/backup_io.py`](../ebenezer/db/backup_io.py)):

* `replace` & `new_file`: wipe and restore all `12` tables cleanly.
* `replace_accounts`: preserves existing destination `report_configs` rows while upserting incoming rows by `report_id`.
* `merge`: non-destructively inserts missing `report_configs` rows by `report_id`, skipping existing keys.

---

## 4. Mandatory Automated Testing for Every Built-In Report

Every built-in report added to `ebenezer/reports/builtin/` MUST ship with dedicated hermetic `tmp_path` `pytest` tests in `tests/`:

1. **Discovery & Contract Validation**: `discover_reports()` discovers the module cleanly and all chart series resolve via `resolve_viz_color(...)`.
2. **Core Math & Edge Cases**: Verify `$0`, empty register, negative values, rounding conservation (`$0.01`), missing cost basis (never silently defaulting to `$0`), closed accounts (`is_closed = 1`), and superseded rows (`reconcile_status = 'superseded'` excluded).
3. **Filter Validation & Date Boundaries**: Verify valid filter runs, calendar-year vs. custom `start_date`/`end_date` boundaries, and `ValueError` on `start_date > end_date` or unknown filter keys.
4. **CSV Export & Preset Persistence**: Verify `export_report_csv()` escapes leading `=`, `+`, `-`, `@` text cells, leaves `None` currency cells blank (`""`), matches UI subtotal/total figures, and round-trips presets through `report_configs`.

Verify static imports and run the parallel test gate before opening a pull request:

```bash
.venv/bin/python -m autoflake --check --recursive --remove-all-unused-imports --ignore-init-module-imports ebenezer scripts tests
.venv/bin/python scripts/run_affected_tests.py
```
