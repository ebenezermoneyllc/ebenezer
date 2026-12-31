"""
MCP Read-Only & Reference Tool Schemas and Handlers (12 Tools).
"""

from __future__ import annotations

from datetime import date, timedelta
from typing import Any, Callable, Dict, List, Mapping, Optional

from ebenezer.capex_engine import compute_capex_sinking_fund_telemetry
from ebenezer.config import (
    DEFAULT_STATE_RATES_BY_CODE,
    MODEL_PORTFOLIOS,
    RETIREMENT_EXEMPT_INCOME_TAX_STATES,
)
from ebenezer.datafile_manager import get_datafiles_status_readonly, list_bundled_samples
from ebenezer.db.accounts_and_portfolios import (
    compute_account_ledgers,
    list_accounts as db_list_accounts,
)
from ebenezer.db.cashflow_telemetry import compute_overview_sankey
from ebenezer.db.categories_and_payees import (
    VALID_REGISTER_BUCKETS,
    list_category_rules as db_list_category_rules,
)
from ebenezer.db.connection import list_capex_items as db_list_capex_items
from ebenezer.db.reconcile_and_capex import preview_account_reconcile as db_preview_account_reconcile
from ebenezer.db.transactions import (
    VALID_TX_SORT_COLUMNS,
    query_transactions as db_query_transactions,
)
from ebenezer.finance.date_utils import user_today
from ebenezer.finance.tax_engine import DEFAULT_TAX_YEAR, get_tax_assumptions_reference
from ebenezer.guides_loader import get_guide, list_guides
from ebenezer.mcp.resources_and_prompts import read_bundled_doc_markdown
from ebenezer.mcp.schemas import (
    McpContext,
    redact_payload,
    reject_unknown_arg_keys,
    require_optional_bool,
    require_optional_float,
    require_optional_int,
    require_optional_str,
    require_required_str,
    resolve_datafile_db_path,
    summarize_ss_sweep_slot_for_mcp,
    validate_finite_args,
)
from ebenezer.models import build_user_input_bounds_payload
from ebenezer.reports.registry import discover_reports, run_report_by_id
from ebenezer.snapshot_sync import build_complete_dashboard_payload

_VALID_METHODOLOGY_TOPICS = (
    "csv_import",
    "backup_json",
    "custom_reports",
    "tax_methodology",
    "portfolio_trend_rules",
)

_VALID_LIFECYCLE_SECTIONS = (
    "all",
    "stage_and_tax_tracker",
    "time_to_fi_and_swr",
    "trajectory",
    "cones_and_sorr",
    "beneficiary_schedules",
)

_VALID_DOLLARS_MODES = ("real", "nominal")

_VALID_SANKEY_PERIODS = (
    "last_12m",
    "ytd",
    "last_calendar_year",
    "last_quarter",
    "last_month",
    "none",
)

_VALID_REGISTER_BUCKET_ENUM = ["all", *sorted(VALID_REGISTER_BUCKETS)]

READ_TOOL_SCHEMAS: List[Dict[str, Any]] = [
    {
        "name": "list_datafiles",
        "title": "List Local Household & Bundled Demo SQLite Datafiles",
        "annotations": {
            "title": "List Local Household & Bundled Demo SQLite Datafiles",
            "readOnlyHint": True,
            "destructiveHint": False,
            "idempotentHint": True,
            "openWorldHint": False,
        },
        "description": (
            "Enumerate on-disk household SQLite datafiles (active_slug, count, slug, display_name, is_active, "
            "mcp_writable, size_bytes) plus the 6 bundled_demos sample catalog entries. Use this to discover "
            "valid datafile_slug identifiers; do not use this to inspect balances or profile settings (use "
            "get_household_summary or list_accounts instead) or to materialize a demo file on disk (use "
            "load_demo_datafile). Strips host filesystem paths and performs zero SQLite writes."
        ),
        "inputSchema": {
            "type": "object",
            "additionalProperties": False,
            "properties": {},
        },
    },
    {
        "name": "get_household_summary",
        "title": "Get Household Net Worth, Cash Flow & Retirement Summary",
        "annotations": {
            "title": "Get Household Net Worth, Cash Flow & Retirement Summary",
            "readOnlyHint": True,
            "destructiveHint": False,
            "idempotentHint": True,
            "openWorldHint": False,
        },
        "description": (
            "Retrieve a household snapshot of net worth tax buckets, 12-month cash-flow run rates, 5-stage "
            "lifecycle status, user_profile, reserves, and market_price_freshness. Use this for top-level status; "
            "do not use this for per-account balances (use list_accounts instead), yearly trajectories/cones (use "
            "get_retirement_and_lifecycle_detail), or overrides (use run_what_if_scenario). include_projections=false "
            "skips Bellman DP (< 32 KB); --mcp-redact-details masks names ($0.01 exact), and unknown slugs raise FileNotFoundError."
        ),
        "inputSchema": {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "datafile_slug": {
                    "type": "string",
                    "description": "Datafile or demo_* slug from list_datafiles (omit for active datafile).",
                },
                "include_projections": {
                    "type": "boolean",
                    "default": False,
                    "description": "Set true to attach headline retirement_summary, 3-year trajectory_preview, and portfolios_comparison.",
                },
            },
        },
    },
    {
        "name": "list_accounts",
        "title": "List Household Accounts, Balances & Reconciliation Dates",
        "annotations": {
            "title": "List Household Accounts, Balances & Reconciliation Dates",
            "readOnlyHint": True,
            "destructiveHint": False,
            "idempotentHint": True,
            "openWorldHint": False,
        },
        "description": (
            "List all accounts unpaginated in display order, returning count and accounts[] (id, type, owner, tax "
            "bucket, cash/invested/CapEx balances, positions, reconcile date). Use this to resolve account_id or "
            "inspect account balances; do not use this for household net worth/profile (use get_household_summary "
            "instead) or register rows (use query_transactions). include_closed=false filters accounts[] and count "
            "without altering rollover history; --mcp-redact-details masks 4+-digit numbers to '••••' (< 32 KB)."
        ),
        "inputSchema": {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "datafile_slug": {
                    "type": "string",
                    "description": "Datafile or demo_* slug from list_datafiles (omit for active datafile).",
                },
                "include_closed": {
                    "type": "boolean",
                    "default": True,
                    "description": "Include closed accounts in results (set false for open accounts only).",
                },
            },
        },
    },
    {
        "name": "query_transactions",
        "title": "Query, Filter & Paginate Household Register Transactions",
        "annotations": {
            "title": "Query, Filter & Paginate Household Register Transactions",
            "readOnlyHint": True,
            "destructiveHint": False,
            "idempotentHint": True,
            "openWorldHint": False,
        },
        "description": (
            "Filter, sort, and paginate register rows returning transactions (with running_cash and optional "
            "splits) plus untruncated SQL counts (total_count, superseded_transaction_count, "
            "hidden_after_end_count). Use this for row-level search and pagination; do not use this for "
            "category, payee, cash-flow, or capital-gains rollups (use run_built_in_report or "
            "get_categories_and_cashflow_breakdown instead) or account balances (use list_accounts). Caps pages "
            "at 250 rows (< 32 KB) and omits payee/memo/external_id under --mcp-redact-details."
        ),
        "inputSchema": {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "datafile_slug": {
                    "type": "string",
                    "description": "Datafile or demo_* slug from list_datafiles (omit for active datafile).",
                },
                "account_id": {
                    "type": "integer",
                    "minimum": 1,
                    "description": "Filter by numeric account_id from list_accounts.",
                },
                "start_date": {
                    "type": "string",
                    "description": "Inclusive ISO YYYY-MM-DD start date filter.",
                },
                "end_date": {
                    "type": "string",
                    "description": "Inclusive ISO YYYY-MM-DD end date filter.",
                },
                "category": {
                    "type": "string",
                    "description": "Exact case-insensitive category slug filter.",
                },
                "bucket": {
                    "type": "string",
                    "enum": _VALID_REGISTER_BUCKET_ENUM,
                    "description": "Cash-flow or activity bucket filter across rows and split legs.",
                },
                "search": {
                    "type": "string",
                    "description": "Tokenized search across payee, category, memo, ticker, or USD amount.",
                },
                "include_superseded": {
                    "type": "boolean",
                    "default": False,
                    "description": "Include entries superseded by statement reconciliation.",
                },
                "include_closed": {
                    "type": "boolean",
                    "default": True,
                    "description": "Include rows from closed accounts when account_id is omitted.",
                },
                "sort_by": {
                    "type": "string",
                    "enum": ["date", "payee", "category", "amount"],
                    "default": "date",
                    "description": "Column used to sort returned rows.",
                },
                "sort_dir": {
                    "type": "string",
                    "enum": ["asc", "desc"],
                    "default": "desc",
                    "description": "Sort direction ('desc' newest-first or 'asc' oldest-first).",
                },
                "offset": {
                    "type": "integer",
                    "minimum": 0,
                    "default": 0,
                    "description": "Zero-based pagination row offset.",
                },
                "limit": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 250,
                    "default": 100,
                    "description": "Max rows per page (1 to 250; total_count stays untruncated).",
                },
                "include_splits": {
                    "type": "boolean",
                    "default": False,
                    "description": "Attach transaction_splits leg arrays to split parent rows.",
                },
            },
        },
    },
    {
        "name": "get_capex_items",
        "title": "List Planned Big Purchases & Sinking-Fund Reserves",
        "annotations": {
            "title": "List Planned Big Purchases & Sinking-Fund Reserves",
            "readOnlyHint": True,
            "destructiveHint": False,
            "idempotentHint": True,
            "openWorldHint": False,
        },
        "description": (
            "List big purchases, replacements, and windfalls unpaginated in date order, returning count, "
            "total_count, items[], and sinking-fund telemetry. Use this for item schedules and reserve coverage; "
            "do not use this for household net worth (use get_household_summary instead) or ephemeral purchase "
            "tests (use run_what_if_scenario). include_completed=false filters items[] and count while keeping "
            "total_count intact (< 32 KB); --mcp-redact-details strips notes and masks 4+-digit numbers to '••••'."
        ),
        "inputSchema": {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "datafile_slug": {
                    "type": "string",
                    "description": "Datafile or demo_* slug from list_datafiles (omit for active datafile).",
                },
                "include_completed": {
                    "type": "boolean",
                    "default": True,
                    "description": "Include completed historical purchase items (false for active/upcoming only).",
                },
            },
        },
    },
    {
        "name": "preview_account_reconcile",
        "title": "Preview Account Statement Reconciliation Balance & Diffs",
        "annotations": {
            "title": "Preview Account Statement Reconciliation Balance & Diffs",
            "readOnlyHint": True,
            "destructiveHint": False,
            "idempotentHint": True,
            "openWorldHint": False,
        },
        "description": (
            "Compute a Statement-as-Truth reconciliation preview returning opening/ending diffs, "
            "matched/downloaded_only/user_entered_only rows, and planned_adjustments (commits are Web-UI-only). "
            "Use this to audit statement diffs on an account; do not use this to validate unimported CSV/OFX "
            "files (use validate_import_file instead) or browse rows (use query_transactions). Omitted "
            "window_start/end or target_cash_balance fall back to stored watermarks (< 32 KB; LookupError if missing)."
        ),
        "inputSchema": {
            "type": "object",
            "additionalProperties": False,
            "required": ["account_id"],
            "properties": {
                "datafile_slug": {
                    "type": "string",
                    "description": "Datafile or demo_* slug from list_datafiles (omit for active datafile).",
                },
                "account_id": {
                    "type": "integer",
                    "minimum": 1,
                    "description": "Target account_id from list_accounts to reconcile.",
                },
                "window_start": {
                    "type": "string",
                    "description": "Optional ISO YYYY-MM-DD statement period start date.",
                },
                "window_end": {
                    "type": "string",
                    "description": "Optional ISO YYYY-MM-DD statement closing date.",
                },
                "as_of_date": {
                    "type": "string",
                    "description": "Optional ISO YYYY-MM-DD valuation cutoff date.",
                },
                "statement_opening_balance": {
                    "type": "number",
                    "description": "Optional statement opening cash balance in USD.",
                },
                "target_cash_balance": {
                    "type": "number",
                    "description": "Optional statement ending cash balance in USD.",
                },
            },
        },
    },
    {
        "name": "run_built_in_report",
        "title": "Run Deterministic Household Accounting or Tax Report",
        "annotations": {
            "title": "Run Deterministic Household Accounting or Tax Report",
            "readOnlyHint": True,
            "destructiveHint": False,
            "idempotentHint": True,
            "openWorldHint": False,
        },
        "description": (
            "Execute a deterministic built-in or plugin report returning summary, subtotals, total_row_count, and "
            "up to limit rows[] (charts omitted, < 32 KB). Use this for tabular category, cash-flow, payee, "
            "deduction, or capital-gains rollups; do not use this for raw rows (use query_transactions instead) "
            "or Sankey/debt views (use get_categories_and_cashflow_breakdown). Valid filters keys depend on "
            "report_id while limit caps rows[] only; raises ValueError listing valid IDs if unknown."
        ),
        "inputSchema": {
            "type": "object",
            "additionalProperties": False,
            "required": ["report_id"],
            "properties": {
                "datafile_slug": {
                    "type": "string",
                    "description": "Datafile or demo_* slug from list_datafiles (omit for active datafile).",
                },
                "report_id": {
                    "type": "string",
                    "description": "Report ID: spending_by_category, cash_flow_by_period, payee_summary, tax_deductions_and_contributions, or capital_gains.",
                },
                "filters": {
                    "type": "object",
                    "description": "Optional report filters ({start_date, end_date, account_id, cost_basis_method, granularity}).",
                },
                "limit": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 250,
                    "default": 100,
                    "description": "Max detail rows returned (1 to 250; summary totals stay exact).",
                },
            },
        },
    },
    {
        "name": "get_user_input_bounds_and_tax_rules",
        "title": "Get Profile Input Bounds, Model Portfolios & Statutory Tax Rules",
        "annotations": {
            "title": "Get Profile Input Bounds, Model Portfolios & Statutory Tax Rules",
            "readOnlyHint": True,
            "destructiveHint": False,
            "idempotentHint": True,
            "openWorldHint": False,
        },
        "description": (
            "Return in-memory user_input_bounds, tax_assumptions_reference (OBBBA brackets, deductions, ACA, "
            "IRMAA, RMDs), and model_portfolios from static config with zero DB or network I/O. Use this to "
            "check bounds and tax thresholds before building profile_updates; do not use this for file/formula "
            "specs (use get_methodology_and_specs instead) or tax runs (use run_what_if_scenario). "
            "include_50_state_summary=false omits the 51-jurisdiction state map (< 12 KB vs. < 32 KB when true)."
        ),
        "inputSchema": {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "include_50_state_summary": {
                    "type": "boolean",
                    "default": False,
                    "description": "Set true to attach state_tax_defaults_by_code (50 states + DC) and retirement-exempt states.",
                },
            },
        },
    },
    {
        "name": "search_financial_guides",
        "title": "Search Bundled Plain-English Financial Education Guides",
        "annotations": {
            "title": "Search Bundled Plain-English Financial Education Guides",
            "readOnlyHint": True,
            "destructiveHint": False,
            "idempotentHint": True,
            "openWorldHint": False,
        },
        "description": (
            "Search the 27 plain-English financial guides in curriculum order, returning count and guides[] "
            "(slug, title, track_id, reading_minutes, summary, ebenezer://guides/<slug> URI) in < 12 KB with zero "
            "DB I/O. Use this for SWR, sequence risk, Roth, ACA, TIPS, and trend concepts; do not use this for "
            "software specs (use get_methodology_and_specs instead) or household figures (use "
            "get_household_summary). slug short-circuits query/track; otherwise query and track combine via AND."
        ),
        "inputSchema": {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Case-insensitive keyword or phrase matched against guide titles, summaries, and tags.",
                },
                "track": {
                    "type": "string",
                    "description": "Optional track_id filter (e.g. 'saving_and_compounding' or 'taxes_roth_and_healthcare').",
                },
                "slug": {
                    "type": "string",
                    "description": "Exact guide slug (e.g. 'why-spreadsheets-fail-at-roth-conversions') for single-guide lookup.",
                },
            },
        },
    },
    {
        "name": "get_methodology_and_specs",
        "title": "Get Import, Backup, Report, Tax & Trend Specification Docs",
        "annotations": {
            "title": "Get Import, Backup, Report, Tax & Trend Specification Docs",
            "readOnlyHint": True,
            "destructiveHint": False,
            "idempotentHint": True,
            "openWorldHint": False,
        },
        "description": (
            "Retrieve a single-call spec ({topic, summary, excerpt}) from bundled docs for CSV imports, "
            "ebenezer_backup_v1 JSON, custom reports, Bellman DP taxes, or Next-Day Open (t+1) trend rules. Use "
            "this for file schemas and engine formulas; do not use this for financial articles (use "
            "search_financial_guides instead) or user_profile bounds (use get_user_input_bounds_and_tax_rules). "
            "Returns a self-contained <= 18 KB Markdown excerpt with zero DB I/O; unknown topic raises ValueError."
        ),
        "inputSchema": {
            "type": "object",
            "additionalProperties": False,
            "required": ["topic"],
            "properties": {
                "topic": {
                    "type": "string",
                    "enum": list(_VALID_METHODOLOGY_TOPICS),
                    "description": "Specification topic ('csv_import', 'backup_json', 'custom_reports', 'tax_methodology', or 'portfolio_trend_rules').",
                },
            },
        },
    },
    {
        "name": "get_retirement_and_lifecycle_detail",
        "title": "Get Full Lifecycle, Time-to-FI, SWR, Trajectory & Inherited IRA Detail",
        "annotations": {
            "title": "Get Full Lifecycle, Time-to-FI, SWR, Trajectory & Inherited IRA Detail",
            "readOnlyHint": True,
            "destructiveHint": False,
            "idempotentHint": True,
            "openWorldHint": False,
        },
        "description": (
            "Retrieve solved_retirement_plan and 5-stage lifecycle detail (active_stage_telemetry, "
            "ytd_tax_action_tracker, swr_readiness_matrix, trajectory, retirement_wealth_cone, sorr_scenarios, "
            "beneficiary_account_schedules). Use this for baseline retirement detail; do not use this for "
            "top-level status (use get_household_summary instead), overrides (use run_what_if_scenario), or "
            "Social Security sweeps (use analyze_social_security_claiming). Omitted ages span to 95 (ValueError "
            "if start_age > end_age; slice via section + ages for < 32 KB)."
        ),
        "inputSchema": {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "datafile_slug": {
                    "type": "string",
                    "description": "Datafile or demo_* slug from list_datafiles (omit for active datafile).",
                },
                "section": {
                    "type": "string",
                    "enum": list(_VALID_LIFECYCLE_SECTIONS),
                    "default": "all",
                    "description": "Output slice ('all', 'stage_and_tax_tracker', 'time_to_fi_and_swr', 'trajectory', 'cones_and_sorr', or 'beneficiary_schedules').",
                },
                "dollars_mode": {
                    "type": "string",
                    "enum": list(_VALID_DOLLARS_MODES),
                    "default": "real",
                    "description": "USD purchasing-power basis ('real' today's dollars or 'nominal' future dollars).",
                },
                "include_naive_baseline": {
                    "type": "boolean",
                    "default": False,
                    "description": "Attach no-conversion baseline naive_trajectory and naive_retirement_wealth_cone.",
                },
                "start_age": {
                    "type": "integer",
                    "minimum": 18,
                    "maximum": 120,
                    "description": "Optional inclusive Person 1 start age filter (must be <= end_age).",
                },
                "end_age": {
                    "type": "integer",
                    "minimum": 18,
                    "maximum": 120,
                    "description": "Optional inclusive Person 1 end age filter (must be >= start_age).",
                },
            },
        },
    },
    {
        "name": "get_categories_and_cashflow_breakdown",
        "title": "Get Category Tax Rules, Cash-Flow Sankey, Net Worth History & Debt Payoff",
        "annotations": {
            "title": "Get Category Tax Rules, Cash-Flow Sankey, Net Worth History & Debt Payoff",
            "readOnlyHint": True,
            "destructiveHint": False,
            "idempotentHint": True,
            "openWorldHint": False,
        },
        "description": (
            "Retrieve category_rules (flow_group, caps, 13 IRS tax_group mappings), conserved Sankey flows, "
            "12-month category_summary, Schedule A deductions, checking_cushion, liability_summary, "
            "net_worth_history, and saved_strategies. Use this for IRS mappings, Sankey flows, debt payoff, and "
            "net worth history; do not use this for custom date/capital-gains reports (use run_built_in_report "
            "instead) or raw rows (use query_transactions). sankey_period='none' + include_*=false isolates "
            "category_rules (< 32 KB, zero row sampling)."
        ),
        "inputSchema": {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "datafile_slug": {
                    "type": "string",
                    "description": "Datafile or demo_* slug from list_datafiles (omit for active datafile).",
                },
                "sankey_period": {
                    "type": "string",
                    "enum": list(_VALID_SANKEY_PERIODS),
                    "default": "last_12m",
                    "description": "Cash-flow Sankey window ('last_12m', 'ytd', 'last_calendar_year', 'last_quarter', 'last_month', or 'none').",
                },
                "include_net_worth_history": {
                    "type": "boolean",
                    "default": True,
                    "description": "Include chronological net_worth_history time-series snapshots.",
                },
                "include_saved_strategies": {
                    "type": "boolean",
                    "default": True,
                    "description": "Include user-defined saved_strategies portfolio presets.",
                },
            },
        },
    },
]


_TRAJECTORY_CORE_KEYS = (
    "year",
    "age",
    "spouse_age",
    "total_bal",
    "after_tax_bal",
    "trad_bal",
    "roth_bal",
    "taxable_bal",
    "target_spend",
    "actual_spend",
    "magi",
    "total_tax",
)

_TRAJECTORY_CONDITIONAL_KEYS = (
    "ss_income",
    "pension_income",
    "forced_rmd",
    "actual_conversion",
    "fed_tax",
    "state_tax",
    "aca_subsidy",
    "irmaa_cost",
    "hsa_bal",
    "ben_trad_bal",
    "ben_roth_bal",
    "ben_total_draw",
    "qcd_distribution",
    "liability_bal",
    "debt_payments",
    "capex_net_flow",
    "capex_events",
    "depleted",
    "shortfall",
    "penalty",
)


def _round_cents_recursive(val: Any) -> Any:
    if isinstance(val, bool) or val is None:
        return val
    if isinstance(val, float):
        return round(val, 2)
    if isinstance(val, list):
        return [_round_cents_recursive(x) for x in val]
    if isinstance(val, Mapping):
        return {str(k): _round_cents_recursive(v) for k, v in val.items()}
    return val


def _compact_trajectory_row_for_mcp(row: Mapping[str, Any]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for k in _TRAJECTORY_CORE_KEYS:
        if k in row and row[k] is not None:
            v = row[k]
            out[k] = round(v, 2) if isinstance(v, float) and not isinstance(v, bool) else v
    for ck in _TRAJECTORY_CONDITIONAL_KEYS:
        if ck not in row:
            continue
        val = row[ck]
        if isinstance(val, bool):
            if val:
                out[ck] = val
        elif isinstance(val, (int, float)):
            if abs(float(val)) > 0.005:
                out[ck] = round(val, 2) if isinstance(val, float) else val
        elif isinstance(val, list):
            if val:
                out[ck] = _round_cents_recursive(val)
        elif val:
            out[ck] = val
    return out


def _sample_long_trajectory_for_all_section(
    rows: List[Dict[str, Any]],
    solved_plan: Any,
) -> tuple[List[Dict[str, Any]], bool]:
    """Keep milestone rows when `section='all'` spans > 30 years so the full overview fits < 32 KB."""
    if len(rows) <= 30:
        return rows, False
    milestone_ages = {62, 65, 67, 70, 73, 75}
    if isinstance(solved_plan, Mapping):
        for rk in ("solved_retirement_age", "retirement_age", "target_retirement_age"):
            rv = solved_plan.get(rk)
            if isinstance(rv, (int, float)) and 18 <= int(rv) <= 120:
                milestone_ages.update({int(rv) - 1, int(rv), int(rv) + 1})
    last_idx = len(rows) - 1
    sampled: List[Dict[str, Any]] = []
    for idx, row in enumerate(rows):
        r_age = int(row.get("age") or 0)
        prev_retired = bool(rows[idx - 1].get("is_retired")) if idx > 0 else False
        curr_retired = bool(row.get("is_retired"))
        is_ret_flip = idx > 0 and curr_retired != prev_retired
        if idx in (0, 1, last_idx) or idx % 5 == 0 or r_age in milestone_ages or is_ret_flip:
            sampled.append(row)
    return sampled, len(sampled) < len(rows)


def _compact_sorr_for_mcp(sorr: Any, *, include_curves: bool) -> Any:
    if not isinstance(sorr, Mapping):
        return sorr
    if include_curves:
        return _round_cents_recursive(dict(sorr))
    raw_scens = sorr.get("scenarios")
    if not isinstance(raw_scens, list):
        return _round_cents_recursive(dict(sorr))
    compact_scens = [
        _round_cents_recursive(
            {
                k: v
                for k, v in sc.items()
                if k not in ("years", "p10", "p25", "p50", "p75", "p90")
            }
        )
        for sc in raw_scens
        if isinstance(sc, Mapping)
    ]
    return {
        **_round_cents_recursive({k: v for k, v in sorr.items() if k != "scenarios"}),
        "scenarios": compact_scens,
    }


_CONE_COMPACT_ALLOWED_KEYS = frozenset({
    "requires_initial_eod_sync",
    "years",
    "ages",
    "p10",
    "p25",
    "p50",
    "p75",
    "p90",
    "survival_rate_pct",
    "depletion_probability_pct",
    "initial_balance",
    "horizon_years",
})


def _compact_cone_for_all_section(cone: Any) -> Any:
    if not isinstance(cone, Mapping):
        return cone
    years = cone.get("years")
    filtered_cone = {
        k: v for k, v in cone.items() if k in _CONE_COMPACT_ALLOWED_KEYS or not isinstance(v, (list, dict))
    }
    if not isinstance(years, list) or len(years) <= 10:
        return _round_cents_recursive(filtered_cone)
    last_idx = len(years) - 1
    keep_indices = [idx for idx in range(len(years)) if idx == 0 or idx == last_idx or idx % 5 == 0]
    out: Dict[str, Any] = {}
    for k, v in filtered_cone.items():
        if isinstance(v, list) and len(v) == len(years):
            out[k] = [_round_cents_recursive(v[idx]) for idx in keep_indices]
        else:
            out[k] = _round_cents_recursive(v)
    out["sampled_every_n_years"] = 5
    out["full_horizon_points"] = len(years)
    return out


def _compact_active_stage_telemetry_for_mcp(
    stage_tel: Any,
    *,
    dollars_mode: str,
    compact_for_all: bool,
) -> Any:
    if not isinstance(stage_tel, Mapping):
        return stage_tel
    is_nom = dollars_mode == "nominal"
    out: Dict[str, Any] = {}
    for k, v in stage_tel.items():
        if is_nom and k == "rmd_schedule_scenarios":
            continue
        if not is_nom and k.startswith("nominal_"):
            continue
        if compact_for_all and k in ("rmd_schedule_scenarios", "nominal_rmd_schedule_scenarios"):
            # Year-by-year forced_rmd, qcd_distribution, and total_tax are already in trajectory[].
            continue
        if compact_for_all and isinstance(v, list) and len(v) > 12:
            out[k] = v[:10]
            out[f"{k}_total_count"] = len(v)
        elif compact_for_all and isinstance(v, Mapping):
            sub: Dict[str, Any] = {}
            for sk, sv in v.items():
                if sk in ("years", "p10", "p25", "p50", "p75", "p90") and isinstance(sv, list) and len(sv) > 15:
                    continue
                if isinstance(sv, list) and len(sv) > 12:
                    sub[sk] = sv[:10]
                    sub[f"{sk}_total_count"] = len(sv)
                else:
                    sub[sk] = sv
            out[k] = sub
        else:
            out[k] = v
    return out


def _strip_badge_options(badge: Any, *, compact_for_all: bool = False) -> Any:
    if not isinstance(badge, Mapping):
        return badge
    drop_keys = {"options"}
    if compact_for_all:
        drop_keys |= {
            "raw_historical_cagr_dec",
            "raw_volatility_dec",
            "raw_return_haircut_delta_dec",
            "raw_effective_nominal_cagr_dec",
            "raw_effective_real_return_dec",
            "sleeves",
        }
    return {k: v for k, v in badge.items() if k not in drop_keys}


def _summarize_saved_ss_sweep_for_mcp(raw_sweep: Any) -> Dict[str, Any] | None:
    if not isinstance(raw_sweep, Mapping):
        return None
    dom = raw_sweep.get("domain")
    compact_dom = (
        {
            "has_partner": dom.get("has_partner"),
            "c1_eligible_ages": dom.get("c1_eligible_ages"),
            "c2_eligible_ages": dom.get("c2_eligible_ages"),
            "eligible_count": dom.get("eligible_count"),
            "default_anchor_c1": dom.get("default_anchor_c1"),
            "default_anchor_c2": dom.get("default_anchor_c2"),
            "can_run_sweep": dom.get("can_run_sweep"),
            "disabled_reason": dom.get("disabled_reason"),
        }
        if isinstance(dom, Mapping)
        else None
    )
    return {
        "optimization_goal": raw_sweep.get("optimization_goal"),
        "objective_label": raw_sweep.get("objective_label"),
        "domain": compact_dom,
        "complete": summarize_ss_sweep_slot_for_mcp(raw_sweep.get("complete")),
        "partial": summarize_ss_sweep_slot_for_mcp(raw_sweep.get("partial")),
    }


def _validate_optional_iso_date(args: Mapping[str, Any], key: str) -> str | None:
    raw = require_optional_str(args, key, default=None, max_len=32, allow_empty=False)
    if raw is None:
        return None
    try:
        date.fromisoformat(raw)
    except ValueError as exc:
        raise ValueError(f"'{key}' must be an ISO YYYY-MM-DD date (got {raw!r}).") from exc
    return raw


def build_read_tool_handlers(ctx: McpContext) -> Dict[str, Callable[[Dict[str, Any]], Dict[str, Any]]]:
    """Builds the 12 read-only & reference MCP tool handlers."""

    def handle_list_datafiles(args: Dict[str, Any]) -> Dict[str, Any]:
        validate_finite_args(args)
        reject_unknown_arg_keys(args, ())
        status = get_datafiles_status_readonly()
        files = status.get("files") or []
        on_disk_slugs = {str(f.get("slug")) for f in files if f.get("slug")}
        bundled_demos = [
            {
                "datafile_slug": str(s["datafile_slug"]),
                "sample_name": str(s["name"]),
                "display_name": str(s["display_name"]),
                "title": str(s["title"]),
                "stage_badge": str(s["stage_badge"]),
                "household_summary": str(s["household_summary"]),
                "net_worth_summary": str(s["net_worth_summary"]),
                "is_loaded_on_disk": str(s["datafile_slug"]) in on_disk_slugs,
            }
            for s in list_bundled_samples()
        ]
        return redact_payload(
            {
                "active_slug": status.get("active_slug"),
                "count": len(files),
                "datafiles": files,
                "bundled_demos_count": len(bundled_demos),
                "bundled_demos": bundled_demos,
            },
            redact_details=ctx.redact_details,
        )

    def handle_get_household_summary(args: Dict[str, Any]) -> Dict[str, Any]:
        validate_finite_args(args)
        reject_unknown_arg_keys(args, ("datafile_slug", "include_projections"))
        slug_arg = require_optional_str(args, "datafile_slug", default=None, max_len=128)
        include_projections = require_optional_bool(args, "include_projections", default=False)
        slug, db_path = resolve_datafile_db_path(slug_arg)
        payload = build_complete_dashboard_payload(
            db_path=db_path,
            include_projections=include_projections,
        )
        widgets = payload.get("widgets") or {}
        acct_reg = widgets.get("account_registers") or {}
        accounts = acct_reg.get("accounts") or []
        buckets = {
            k: v
            for k, v in (widgets.get("net_worth_buckets") or {}).items()
            if k
            not in (
                "by_portfolio",
                "ticker_dollars",
                "ticker_dollars_by_bucket",
                "positions",
                "account_balances",
                "accounts_snapshot",
                "history",
            )
        }
        if isinstance(buckets.get("liability_summary"), Mapping):
            buckets["liability_summary"] = {
                lk: lv
                for lk, lv in buckets["liability_summary"].items()
                if lk not in ("amortization_schedule", "yearly_schedule", "items")
            }
        cash_flow = {
            k: v
            for k, v in (widgets.get("cash_flow_run_rate") or {}).items()
            if k
            not in (
                "sankey_by_period",
                "category_summary",
                "cash_flow_timeseries",
                "top_payees",
                "liability_summary",
            )
        }
        capex_reg = widgets.get("capex_register") or {}
        lifecycle = {
            k: v
            for k, v in (widgets.get("lifecycle_telemetry") or {}).items()
            if k
            not in (
                "all_stages",
                "active_stage_telemetry",
                "stage_catalog",
                "accumulation_calculators",
                "decumulation_calculators",
                "sample_basis_badge",
                "accumulation_basis_badge",
                "plan_assumptions",
                "solved_retirement_plan",
                "liability_summary",
            )
        }
        profile = payload.get("user_profile") or {}
        is_empty_starter = len(accounts) == 0 and abs(float(buckets.get("total_net_worth") or 0.0)) < 0.005
        out: Dict[str, Any] = {
            "datafile_slug": slug,
            "as_of_date": acct_reg.get("as_of_date"),
            "accounts_count": len(accounts),
            "is_empty_starter_datafile": is_empty_starter,
            "buckets": buckets,
            "cash_flow_run_rate": cash_flow,
            "lifecycle_telemetry": lifecycle,
            "user_profile": profile,
            "capex_summary": {
                "item_count": len(capex_reg.get("items") or []),
                "amortized_capex_annual": capex_reg.get("amortized_capex_annual"),
                "active_ongoing_spend_delta": capex_reg.get("active_ongoing_spend_delta"),
                "total_reserved_dollars": capex_reg.get("total_reserved_dollars"),
                "total_daily_pace_dollars": capex_reg.get("total_daily_pace_dollars"),
                "total_monthly_pace_dollars": capex_reg.get("total_monthly_pace_dollars"),
                "due_capex_items": capex_reg.get("due_capex_items"),
            },
            "market_price_freshness": payload.get("market_price_freshness"),
            "includes_projections": include_projections,
        }
        if is_empty_starter:
            out["available_demo_datafiles"] = [
                {
                    "datafile_slug": str(s["datafile_slug"]),
                    "sample_name": str(s["name"]),
                    "display_name": str(s["display_name"]),
                    "stage_badge": str(s["stage_badge"]),
                    "net_worth_summary": str(s["net_worth_summary"]),
                }
                for s in list_bundled_samples()
            ]
            out["empty_datafile_hint"] = (
                "This starter datafile has 0 accounts and $0.00 net worth. Pass "
                "datafile_slug='demo_household' (or any demo_<sample> slug in available_demo_datafiles) "
                "to inspect a populated bundled demo household without modifying 'my_household', "
                "or call load_demo_datafile."
            )
        if include_projections:
            decum = widgets.get("decumulation_tax_projection") or {}
            if isinstance(decum, dict):
                ret_summary = {
                    k: v
                    for k, v in decum.items()
                    if k not in (
                        "yearly_rows",
                        "trajectory",
                        "nominal_trajectory",
                        "naive_trajectory",
                        "nominal_naive_trajectory",
                        "sorr_scenarios",
                        "nominal_sorr_scenarios",
                        "nominal_retirement_wealth_cone",
                        "nominal_naive_retirement_wealth_cone",
                        "retirement_wealth_cone",
                        "naive_retirement_wealth_cone",
                        "beneficiary_account_schedules",
                        "nominal_beneficiary_account_schedules",
                        "solved_retirement_plan",
                        "liability_summary",
                        "nominal_summary",
                        "summary",
                        "charts",
                        "mc_cones",
                        "saved_ss_sweep",
                        "retirement_year_1",
                        "sample_basis_badge",
                        "accumulation_basis_badge",
                    )
                }
                if "saved_ss_sweep" in decum:
                    ret_summary["saved_ss_sweep"] = _summarize_saved_ss_sweep_for_mcp(
                        decum.get("saved_ss_sweep")
                    )
                decum_kpi = decum.get("summary")
                if isinstance(decum_kpi, dict):
                    for sk, sv in decum_kpi.items():
                        ret_summary.setdefault(sk, sv)
                out["retirement_summary"] = ret_summary
                traj = decum.get("trajectory") or []
                if isinstance(traj, list):
                    out["trajectory_preview"] = traj[:2]
                    out["trajectory_total_count"] = len(traj)
            out["portfolios_comparison"] = payload.get("portfolios_comparison")
        return redact_payload(out, redact_details=ctx.redact_details)

    def handle_list_accounts(args: Dict[str, Any]) -> Dict[str, Any]:
        validate_finite_args(args)
        reject_unknown_arg_keys(args, ("datafile_slug", "include_closed"))
        slug_arg = require_optional_str(args, "datafile_slug", default=None, max_len=128)
        include_closed = require_optional_bool(args, "include_closed", default=True)
        slug, db_path = resolve_datafile_db_path(slug_arg)
        ledger = compute_account_ledgers(db_path=db_path)
        accounts = db_list_accounts(db_path=db_path, ledger=ledger)
        if not include_closed:
            accounts = [a for a in accounts if not bool(a.get("is_closed"))]
        return redact_payload(
            {
                "datafile_slug": slug,
                "count": len(accounts),
                "include_closed": include_closed,
                "accounts": accounts,
            },
            redact_details=ctx.redact_details,
        )

    def handle_query_transactions(args: Dict[str, Any]) -> Dict[str, Any]:
        validate_finite_args(args)
        reject_unknown_arg_keys(
            args,
            (
                "datafile_slug",
                "account_id",
                "start_date",
                "end_date",
                "category",
                "bucket",
                "search",
                "include_superseded",
                "include_closed",
                "sort_by",
                "sort_dir",
                "offset",
                "limit",
                "include_splits",
            ),
        )
        slug_arg = require_optional_str(args, "datafile_slug", default=None, max_len=128)
        account_id = require_optional_int(args, "account_id", default=None, min_val=1)
        start_date = _validate_optional_iso_date(args, "start_date")
        end_date = _validate_optional_iso_date(args, "end_date")
        category = require_optional_str(args, "category", default=None, max_len=128)
        bucket = require_optional_str(args, "bucket", default=None, max_len=128)
        search = require_optional_str(args, "search", default=None, max_len=256)
        include_superseded = require_optional_bool(args, "include_superseded", default=False)
        include_closed = require_optional_bool(args, "include_closed", default=True)
        sort_by = require_optional_str(args, "sort_by", default="date", max_len=32) or "date"
        if sort_by not in VALID_TX_SORT_COLUMNS:
            raise ValueError(
                f"Invalid 'sort_by' {sort_by!r}. Expected one of {sorted(VALID_TX_SORT_COLUMNS)}."
            )
        sort_dir = (require_optional_str(args, "sort_dir", default="desc", max_len=8) or "desc").lower()
        if sort_dir not in ("asc", "desc"):
            raise ValueError(f"Invalid 'sort_dir' {sort_dir!r}. Expected 'asc' or 'desc'.")
        offset = require_optional_int(args, "offset", default=0, min_val=0) or 0
        limit = require_optional_int(args, "limit", default=100, min_val=1, max_val=250) or 100
        include_splits = require_optional_bool(args, "include_splits", default=False)

        slug, db_path = resolve_datafile_db_path(slug_arg)
        res = db_query_transactions(
            account_id=account_id,
            start_date=start_date,
            end_date=end_date,
            category=category,
            bucket=bucket,
            search=search,
            include_superseded=include_superseded,
            include_closed=include_closed,
            sort_by=sort_by,
            sort_dir=sort_dir,
            offset=offset,
            limit=limit,
            max_limit=250,
            db_path=db_path,
        )
        rows = res.get("transactions") or res.get("rows") or []
        if not include_splits and isinstance(rows, list):
            trimmed_rows = []
            for row in rows:
                if isinstance(row, dict):
                    copied = {k: v for k, v in row.items() if k != "splits"}
                    if "splits" in row and isinstance(row["splits"], list):
                        copied["split_count"] = len(row["splits"])
                    trimmed_rows.append(copied)
                else:
                    trimmed_rows.append(row)
            rows = trimmed_rows
        out = dict(res)
        out["datafile_slug"] = slug
        out["transactions"] = rows
        out["returned_count"] = len(rows) if isinstance(rows, list) else 0
        return redact_payload(out, redact_details=ctx.redact_details)

    def handle_get_capex_items(args: Dict[str, Any]) -> Dict[str, Any]:
        validate_finite_args(args)
        reject_unknown_arg_keys(args, ("datafile_slug", "include_completed"))
        slug_arg = require_optional_str(args, "datafile_slug", default=None, max_len=128)
        include_completed = require_optional_bool(args, "include_completed", default=True)
        slug, db_path = resolve_datafile_db_path(slug_arg)
        items = db_list_capex_items(db_path=db_path)
        ledger = compute_account_ledgers(db_path=db_path)
        accounts = db_list_accounts(db_path=db_path, ledger=ledger)
        telemetry = compute_capex_sinking_fund_telemetry(items, accounts)
        filtered_items = items
        if not include_completed:
            filtered_items = [it for it in items if not bool(it.get("is_completed"))]
        return redact_payload(
            {
                "datafile_slug": slug,
                "include_completed": include_completed,
                "count": len(filtered_items),
                "total_count": len(items),
                "items": filtered_items,
                "telemetry": telemetry,
            },
            redact_details=ctx.redact_details,
        )

    def handle_preview_account_reconcile(args: Dict[str, Any]) -> Dict[str, Any]:
        validate_finite_args(args)
        reject_unknown_arg_keys(
            args,
            (
                "datafile_slug",
                "account_id",
                "window_start",
                "window_end",
                "as_of_date",
                "statement_opening_balance",
                "target_cash_balance",
            ),
        )
        slug_arg = require_optional_str(args, "datafile_slug", default=None, max_len=128)
        account_id = require_optional_int(args, "account_id", required=True, min_val=1)
        window_start = _validate_optional_iso_date(args, "window_start")
        window_end = _validate_optional_iso_date(args, "window_end")
        as_of_date = _validate_optional_iso_date(args, "as_of_date")
        opening_bal = require_optional_float(args, "statement_opening_balance", default=None)
        target_bal = require_optional_float(args, "target_cash_balance", default=None)
        slug, db_path = resolve_datafile_db_path(slug_arg)
        preview = db_preview_account_reconcile(
            int(account_id),
            window_start=window_start,
            window_end=window_end,
            as_of_date=as_of_date,
            statement_opening_balance=opening_bal,
            target_cash_balance=target_bal,
            db_path=db_path,
        )
        out = dict(preview)
        out["datafile_slug"] = slug
        return redact_payload(out, redact_details=ctx.redact_details)

    def handle_run_built_in_report(args: Dict[str, Any]) -> Dict[str, Any]:
        validate_finite_args(args)
        reject_unknown_arg_keys(args, ("datafile_slug", "report_id", "filters", "limit"))
        slug_arg = require_optional_str(args, "datafile_slug", default=None, max_len=128)
        report_id = require_required_str(args, "report_id", min_len=1, max_len=128)
        raw_filters = args.get("filters")
        if raw_filters is not None and not isinstance(raw_filters, dict):
            raise ValueError("'filters' must be a JSON object if provided.")
        limit = require_optional_int(args, "limit", default=100, min_val=1, max_val=250) or 100

        snapshot = discover_reports()
        available = set(snapshot.ordered_ids)
        if report_id not in available:
            raise ValueError(f"Unknown report_id {report_id!r}. Available: {sorted(available)}.")

        slug, db_path = resolve_datafile_db_path(slug_arg)
        result = run_report_by_id(report_id, raw_filters or {}, db_path=db_path)
        out = dict(result)
        out.pop("charts", None)
        out["datafile_slug"] = slug
        if isinstance(out.get("rows"), list):
            total_rows = len(out["rows"])
            out["total_row_count"] = total_rows
            out["rows"] = out["rows"][:limit]
            out["returned_row_count"] = len(out["rows"])
        return redact_payload(out, redact_details=ctx.redact_details)

    def handle_get_user_input_bounds_and_tax_rules(args: Dict[str, Any]) -> Dict[str, Any]:
        validate_finite_args(args)
        reject_unknown_arg_keys(args, ("include_50_state_summary",))
        include_states = require_optional_bool(args, "include_50_state_summary", default=False)
        out: Dict[str, Any] = {
            "user_input_bounds": build_user_input_bounds_payload(),
            "tax_assumptions_reference": get_tax_assumptions_reference(tax_year=DEFAULT_TAX_YEAR),
            "model_portfolios": MODEL_PORTFOLIOS,
        }
        if include_states:
            out["state_tax_defaults_by_code"] = DEFAULT_STATE_RATES_BY_CODE
            out["retirement_exempt_income_tax_states"] = sorted(RETIREMENT_EXEMPT_INCOME_TAX_STATES)
        return out

    def handle_search_financial_guides(args: Dict[str, Any]) -> Dict[str, Any]:
        validate_finite_args(args)
        reject_unknown_arg_keys(args, ("query", "track", "slug"))
        query = require_optional_str(args, "query", default=None, max_len=200)
        track = require_optional_str(args, "track", default=None, max_len=120)
        slug = require_optional_str(args, "slug", default=None, max_len=128)

        if slug is not None:
            g = get_guide(slug)
            return {
                "count": 1,
                "guides": [
                    {
                        "slug": g["slug"],
                        "title": g["title"],
                        "track_id": g["track_id"],
                        "track_title": g["track_title"],
                        "reading_minutes": g["reading_minutes"],
                        "summary": g["summary"],
                        "uri": f"ebenezer://guides/{g['slug']}",
                    }
                ],
            }

        guides = list_guides()
        if track is not None:
            t_low = track.lower()
            guides = [
                g
                for g in guides
                if t_low in str(g.get("track_id") or "").lower()
                or t_low in str(g.get("track_title") or "").lower()
            ]
        if query is not None:
            q_low = query.lower()
            matched = []
            for g in guides:
                raw_terms = g.get("search_terms")
                terms_text = (
                    raw_terms
                    if isinstance(raw_terms, str)
                    else " ".join(str(tag) for tag in (raw_terms or []))
                )
                haystack = " ".join(
                    [
                        str(g.get("slug") or ""),
                        str(g.get("title") or ""),
                        str(g.get("summary") or ""),
                        str(g.get("track_id") or ""),
                        str(g.get("track_title") or ""),
                        str(g.get("headings_text") or ""),
                        terms_text,
                    ]
                ).lower()
                if q_low in haystack:
                    matched.append(g)
            guides = matched

        return {
            "count": len(guides),
            "guides": [
                {
                    "slug": g["slug"],
                    "title": g["title"],
                    "track_id": g["track_id"],
                    "track_title": g["track_title"],
                    "reading_minutes": g["reading_minutes"],
                    "summary": g["summary"],
                    "uri": f"ebenezer://guides/{g['slug']}",
                }
                for g in guides
            ],
        }

    def handle_get_methodology_and_specs(args: Dict[str, Any]) -> Dict[str, Any]:
        validate_finite_args(args)
        reject_unknown_arg_keys(args, ("topic",))
        topic = require_required_str(args, "topic", min_len=1, max_len=64)
        if topic not in _VALID_METHODOLOGY_TOPICS:
            raise ValueError(
                f"Invalid 'topic' {topic!r}. Expected one of {list(_VALID_METHODOLOGY_TOPICS)}."
            )

        if topic == "csv_import":
            md = read_bundled_doc_markdown("CSV_IMPORT_SPEC.md")
            return {
                "topic": topic,
                "resource_uri": "ebenezer://specs/csv-import",
                "summary": "Read-only CSV/TSV column parsing, SHA-256 deduplication, and zero-PII schema export rules.",
                "excerpt": (md or "")[:20000],
            }
        if topic == "backup_json":
            md = read_bundled_doc_markdown("BACKUP_JSON_SPEC.md")
            return {
                "topic": topic,
                "resource_uri": "ebenezer://specs/backup-json",
                "summary": "Canonical ebenezer_backup_v1 JSON export, validation, and restore specification.",
                "excerpt": (md or "")[:20000],
            }
        if topic == "custom_reports":
            md = read_bundled_doc_markdown("CUSTOM_REPORTS_SPEC.md")
            snapshot = discover_reports()
            return {
                "topic": topic,
                "available_reports": [
                    {
                        "id": snapshot.reports[rid].definition.report_id,
                        "title": snapshot.reports[rid].definition.title,
                        "description": snapshot.reports[rid].definition.description,
                    }
                    for rid in snapshot.ordered_ids
                ],
                "summary": "Deterministic Python-backed report plugin registry and built-in report schemas.",
                "excerpt": (md or "")[:18000],
            }
        if topic == "tax_methodology":
            md = read_bundled_doc_markdown("dp-optimizer-precision-and-caching.md")
            return {
                "topic": topic,
                "resource_uri": "ebenezer://tax-rules/2026",
                "summary": (
                    "Statutory 2026 OBBBA brackets, $6,000 Senior Bonus, NIIT 3.8%, LTCG stacking, "
                    "IRC §86 Social Security provisional income, ACA §36B cliffs, Medicare IRMAA 2-year lookback, "
                    "SECURE 2.0 RMDs, and dynamic programming lifetime Roth conversion optimization."
                ),
                "excerpt": (md or "")[:18000],
            }
        # portfolio_trend_rules
        md = read_bundled_doc_markdown("ex-dividend-gap-handling.md")
        return {
            "topic": topic,
            "summary": (
                "Evaluates user-defined asset sleeves on Next-Day Open (t+1) execution after settled EOD closes "
                "using Buy & Hold ('none'), 50/200-Day Moving Average ('ma'), Single Moving Average ('sma'), "
                "or Multi-Moving Average ('mma') across the shared empirical date overlap, with 30-day wash-sale tracking."
            ),
            "model_portfolios": MODEL_PORTFOLIOS,
            "excerpt": (md or "")[:16000],
        }

    def handle_get_retirement_and_lifecycle_detail(args: Dict[str, Any]) -> Dict[str, Any]:
        validate_finite_args(args)
        reject_unknown_arg_keys(
            args,
            (
                "datafile_slug",
                "section",
                "dollars_mode",
                "include_naive_baseline",
                "start_age",
                "end_age",
            ),
        )
        slug_arg = require_optional_str(args, "datafile_slug", default=None, max_len=128)
        section = (
            require_optional_str(args, "section", default="all", max_len=64) or "all"
        ).lower()
        if section not in _VALID_LIFECYCLE_SECTIONS:
            raise ValueError(
                f"Invalid 'section' {section!r}. Expected one of {list(_VALID_LIFECYCLE_SECTIONS)}."
            )
        dollars_mode = (
            require_optional_str(args, "dollars_mode", default="real", max_len=16) or "real"
        ).lower()
        if dollars_mode not in _VALID_DOLLARS_MODES:
            raise ValueError(
                f"Invalid 'dollars_mode' {dollars_mode!r}. Expected one of {list(_VALID_DOLLARS_MODES)}."
            )
        include_naive = require_optional_bool(args, "include_naive_baseline", default=False)
        start_age = require_optional_int(args, "start_age", default=None, min_val=18, max_val=120)
        end_age = require_optional_int(args, "end_age", default=None, min_val=18, max_val=120)
        if start_age is not None and end_age is not None and start_age > end_age:
            raise ValueError(f"'start_age' ({start_age}) cannot exceed 'end_age' ({end_age}).")

        slug, db_path = resolve_datafile_db_path(slug_arg)
        payload = build_complete_dashboard_payload(db_path=db_path, include_projections=True)
        widgets = payload.get("widgets") or {}
        lc = widgets.get("lifecycle_telemetry") or {}
        dec = widgets.get("decumulation_tax_projection") or {}
        is_nom = dollars_mode == "nominal"

        out: Dict[str, Any] = {
            "datafile_slug": slug,
            "section": section,
            "dollars_mode": dollars_mode,
            "requires_initial_eod_sync": bool(dec.get("requires_initial_eod_sync")),
            "market_price_freshness": payload.get("market_price_freshness"),
            "solved_retirement_plan": dec.get("solved_retirement_plan"),
        }

        if section in ("all", "stage_and_tax_tracker"):
            raw_stage_tel = lc.get("active_stage_telemetry")
            stage_det = lc.get("stage_detection")
            out["stage_detection"] = stage_det
            out["active_stage"] = (
                stage_det.get("active_stage")
                if isinstance(stage_det, Mapping) and stage_det.get("active_stage") is not None
                else lc.get("active_stage")
            )
            out["active_stage_telemetry"] = _compact_active_stage_telemetry_for_mcp(
                raw_stage_tel,
                dollars_mode=dollars_mode,
                compact_for_all=(section == "all"),
            )
            out["ytd_tax_action_tracker"] = lc.get("ytd_tax_action_tracker")
            out["beneficiary_rmd_summary"] = lc.get("beneficiary_rmd_summary")

        if section in ("all", "time_to_fi_and_swr"):
            raw_acc = lc.get("accumulation_calculators")
            if isinstance(raw_acc, Mapping):
                cone_key = "nominal_projected_wealth_cone" if is_nom else "projected_wealth_cone"
                acc_cone = raw_acc.get(cone_key)
                out["accumulation_calculators"] = {
                    "time_to_fi": raw_acc.get("time_to_fi"),
                    "swr_readiness_matrix": raw_acc.get("swr_readiness_matrix"),
                    "projected_wealth_cone": (
                        _compact_cone_for_all_section(acc_cone) if section == "all" else acc_cone
                    ),
                }
            else:
                out["accumulation_calculators"] = None
            out["accumulation_basis_badge"] = _strip_badge_options(
                lc.get("accumulation_basis_badge"), compact_for_all=(section == "all")
            )
            out["sample_basis_badge"] = _strip_badge_options(
                dec.get("sample_basis_badge"), compact_for_all=(section == "all")
            )

        if section in ("all", "trajectory"):
            summary_src = dec.get("nominal_summary" if is_nom else "summary")
            traj_src = list(dec.get("nominal_trajectory" if is_nom else "trajectory") or [])
            total_years = len(traj_src)

            def _filter_and_compact_traj(rows_in: List[Any]) -> List[Dict[str, Any]]:
                filtered: List[Dict[str, Any]] = []
                for r in rows_in:
                    if not isinstance(r, Mapping):
                        continue
                    r_age = int(r.get("age") or 0)
                    if start_age is not None and r_age < start_age:
                        continue
                    if end_age is not None and r_age > end_age:
                        continue
                    filtered.append(_compact_trajectory_row_for_mcp(r))
                return filtered

            compacted_traj = _filter_and_compact_traj(traj_src)
            was_sampled = False
            if section == "all" and start_age is None and end_age is None:
                compacted_traj, was_sampled = _sample_long_trajectory_for_all_section(
                    compacted_traj,
                    out.get("solved_retirement_plan"),
                )
            out["summary"] = summary_src
            out["trajectory_total_years"] = total_years
            out["trajectory_returned_years"] = len(compacted_traj)
            out["trajectory_sampled_for_all_section"] = was_sampled
            if was_sampled:
                out["trajectory_full_hint"] = (
                    "Pass section='trajectory' (with optional start_age and end_age) for every annual row."
                )
            out["trajectory"] = compacted_traj
            if include_naive:
                naive_src = list(
                    dec.get("nominal_naive_trajectory" if is_nom else "naive_trajectory") or []
                )
                compacted_naive = _filter_and_compact_traj(naive_src)
                if was_sampled:
                    compacted_naive, _ = _sample_long_trajectory_for_all_section(
                        compacted_naive,
                        out.get("solved_retirement_plan"),
                    )
                out["naive_trajectory"] = compacted_naive

        if section in ("all", "cones_and_sorr"):
            cone_src = dec.get(
                "nominal_retirement_wealth_cone" if is_nom else "retirement_wealth_cone"
            )
            sorr_src = dec.get("nominal_sorr_scenarios" if is_nom else "sorr_scenarios")
            out["retirement_wealth_cone"] = (
                _compact_cone_for_all_section(cone_src) if section == "all" else cone_src
            )
            if include_naive:
                naive_cone_src = dec.get(
                    "nominal_naive_retirement_wealth_cone"
                    if is_nom
                    else "naive_retirement_wealth_cone"
                )
                out["naive_retirement_wealth_cone"] = (
                    _compact_cone_for_all_section(naive_cone_src)
                    if section == "all"
                    else naive_cone_src
                )
            out["sorr_scenarios"] = _compact_sorr_for_mcp(
                sorr_src, include_curves=(section == "cones_and_sorr")
            )

        if section in ("all", "beneficiary_schedules"):
            ben_src = dec.get(
                "nominal_beneficiary_account_schedules"
                if is_nom
                else "beneficiary_account_schedules"
            )
            out["beneficiary_account_schedules"] = list(ben_src or [])
            if "beneficiary_rmd_summary" not in out:
                out["beneficiary_rmd_summary"] = lc.get("beneficiary_rmd_summary")

        return redact_payload(out, redact_details=ctx.redact_details)

    def handle_get_categories_and_cashflow_breakdown(args: Dict[str, Any]) -> Dict[str, Any]:
        validate_finite_args(args)
        reject_unknown_arg_keys(
            args,
            (
                "datafile_slug",
                "sankey_period",
                "include_net_worth_history",
                "include_saved_strategies",
            ),
        )
        slug_arg = require_optional_str(args, "datafile_slug", default=None, max_len=128)
        sankey_period = (
            require_optional_str(args, "sankey_period", default="last_12m", max_len=32)
            or "last_12m"
        ).lower()
        if sankey_period not in _VALID_SANKEY_PERIODS:
            raise ValueError(
                f"Invalid 'sankey_period' {sankey_period!r}. Expected one of {list(_VALID_SANKEY_PERIODS)}."
            )
        include_nw_hist = require_optional_bool(args, "include_net_worth_history", default=True)
        include_saved_strats = require_optional_bool(
            args, "include_saved_strategies", default=True
        )

        slug, db_path = resolve_datafile_db_path(slug_arg)
        category_rules = db_list_category_rules(db_path=db_path)
        payload = build_complete_dashboard_payload(db_path=db_path, include_projections=False)
        widgets = payload.get("widgets") or {}
        acct_reg = widgets.get("account_registers") or {}
        buckets = widgets.get("net_worth_buckets") or {}
        cash_flow = widgets.get("cash_flow_run_rate") or {}
        as_of_iso = str(acct_reg.get("as_of_date") or "")[:10]

        raw_sankey: Optional[Mapping[str, Any]] = None
        if sankey_period in ("last_12m", "ytd", "last_calendar_year"):
            by_per = cash_flow.get("sankey_by_period")
            if isinstance(by_per, Mapping):
                cand_s = by_per.get(sankey_period)
                if isinstance(cand_s, Mapping):
                    raw_sankey = cand_s
        elif sankey_period in ("last_quarter", "last_month"):
            user_tz = str((payload.get("user_profile") or {}).get("user_timezone") or "America/New_York")
            ref_dt = date.fromisoformat(as_of_iso) if as_of_iso else user_today(user_tz)
            lookback_days = 89 if sankey_period == "last_quarter" else 29
            win_start_iso = (ref_dt - timedelta(days=lookback_days)).isoformat()
            computed_sankey = dict(
                compute_overview_sankey(
                    start_date=win_start_iso,
                    end_date=ref_dt.isoformat(),
                    db_path=db_path,
                )
            )
            computed_sankey["period_key"] = sankey_period
            computed_sankey["period_label"] = (
                "Last 90 days (trailing quarter)"
                if sankey_period == "last_quarter"
                else "Last 30 days (trailing month)"
            )
            raw_sankey = computed_sankey

        sankey_out: Optional[Dict[str, Any]] = None
        if isinstance(raw_sankey, Mapping):
            views_map = raw_sankey.get("views")
            top15 = views_map.get("15") if isinstance(views_map, Mapping) else None
            destinations = (
                list(top15.get("destinations") or [])
                if isinstance(top15, Mapping)
                else []
            )
            sankey_out = {
                "period_key": raw_sankey.get("period_key"),
                "period_label": raw_sankey.get("period_label"),
                "start_date": raw_sankey.get("start_date"),
                "end_date": raw_sankey.get("end_date"),
                "total_inflows": raw_sankey.get("total_inflows"),
                "total_outflows": raw_sankey.get("total_outflows"),
                "principal_draw": raw_sankey.get("principal_draw"),
                "net_savings": raw_sankey.get("net_savings"),
                "hub_total": raw_sankey.get("hub_total"),
                "taxes_paid": raw_sankey.get("taxes_paid"),
                "loan_payments": raw_sankey.get("loan_payments"),
                "over_max_count": raw_sankey.get("over_max_count"),
                "sources": list(raw_sankey.get("sources") or []),
                "destinations": destinations,
                "categories": list(raw_sankey.get("categories") or []),
                "rollup_categories": list(raw_sankey.get("rollup_categories") or []),
            }

        raw_liab = buckets.get("liability_summary")
        liab_out = (
            {
                lk: lv
                for lk, lv in raw_liab.items()
                if lk not in ("amortization_schedule", "yearly_schedule", "items")
            }
            if isinstance(raw_liab, Mapping)
            else None
        )

        out: Dict[str, Any] = {
            "datafile_slug": slug,
            "as_of_date": as_of_iso or None,
            "cash_flow_source": cash_flow.get("cash_flow_source"),
            "category_rules_count": len(category_rules),
            "category_rules": category_rules,
            "category_summary": list(cash_flow.get("category_summary") or []),
            "schedule_a_deductions": cash_flow.get("schedule_a_deductions"),
            "checking_cushion": cash_flow.get("checking_cushion"),
            "debt_service_12m": cash_flow.get("debt_service_12m"),
            "liability_summary": liab_out,
            "sankey_period": sankey_period,
            "sankey": sankey_out,
        }
        if include_nw_hist:
            nw_hist = list(buckets.get("history") or [])
            out["net_worth_history_count"] = len(nw_hist)
            out["net_worth_history"] = nw_hist
        if include_saved_strats:
            saved_strats = list(payload.get("saved_strategies") or [])
            out["saved_strategies_count"] = len(saved_strats)
            out["saved_strategies"] = saved_strats

        return redact_payload(out, redact_details=ctx.redact_details)

    return {
        "list_datafiles": handle_list_datafiles,
        "get_household_summary": handle_get_household_summary,
        "list_accounts": handle_list_accounts,
        "query_transactions": handle_query_transactions,
        "get_capex_items": handle_get_capex_items,
        "preview_account_reconcile": handle_preview_account_reconcile,
        "run_built_in_report": handle_run_built_in_report,
        "get_user_input_bounds_and_tax_rules": handle_get_user_input_bounds_and_tax_rules,
        "search_financial_guides": handle_search_financial_guides,
        "get_methodology_and_specs": handle_get_methodology_and_specs,
        "get_retirement_and_lifecycle_detail": handle_get_retirement_and_lifecycle_detail,
        "get_categories_and_cashflow_breakdown": handle_get_categories_and_cashflow_breakdown,
    }
