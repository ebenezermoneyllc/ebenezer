"""
MCP Read-Only & Reference Tool Schemas and Handlers (10 Tools).
"""

from __future__ import annotations

from datetime import date
from typing import Any, Callable, Dict, List, Mapping

from ebenezer.capex_engine import compute_capex_sinking_fund_telemetry
from ebenezer.config import (
    DEFAULT_STATE_RATES_BY_CODE,
    MODEL_PORTFOLIOS,
    RETIREMENT_EXEMPT_INCOME_TAX_STATES,
)
from ebenezer.datafile_manager import get_datafiles_status_readonly
from ebenezer.db.accounts_and_portfolios import (
    compute_account_ledgers,
    list_accounts as db_list_accounts,
)
from ebenezer.db.categories_and_payees import VALID_REGISTER_BUCKETS
from ebenezer.db.connection import list_capex_items as db_list_capex_items
from ebenezer.db.reconcile_and_capex import preview_account_reconcile as db_preview_account_reconcile
from ebenezer.db.transactions import (
    VALID_TX_SORT_COLUMNS,
    query_transactions as db_query_transactions,
)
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

_VALID_REGISTER_BUCKET_ENUM = ["all", *sorted(VALID_REGISTER_BUCKETS)]

READ_TOOL_SCHEMAS: List[Dict[str, Any]] = [
    {
        "name": "list_datafiles",
        "title": "List Local Household SQLite Datafiles",
        "annotations": {
            "title": "List Local Household SQLite Datafiles",
            "readOnlyHint": True,
            "destructiveHint": False,
            "idempotentHint": True,
            "openWorldHint": False,
        },
        "description": (
            "List all local household SQLite datafiles returning active_slug, count, and per-file slug, "
            "display_name, is_active, and size_bytes (host filesystem paths are always stripped). "
            "Use this to discover valid datafile_slug identifiers when targeting non-active household or "
            "scenario files; to inspect balances, accounts, or profile settings inside a datafile, use "
            "get_household_summary or list_accounts instead."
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
            "Retrieve a single-call household snapshot returning net worth tax buckets, 12-month cash-flow "
            "run rates, 5-stage lifecycle status, user_profile assumptions, planned big-purchase reserve totals, "
            "market_price_freshness, and optional retirement projections. Use this for household-wide status and "
            "assumptions; for per-account balances use list_accounts, for individual register rows use "
            "query_transactions, and for hypothetical parameter overrides use run_what_if_scenario. Under "
            "--mcp-redact-details, personal names normalize to 'Person 1'/'Person 2' while all dollar totals "
            "stay exact to $0.01; raises FileNotFoundError on an unknown datafile_slug."
        ),
        "inputSchema": {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "datafile_slug": {
                    "type": "string",
                    "description": "Household datafile slug from list_datafiles; omit to read the active datafile.",
                },
                "include_projections": {
                    "type": "boolean",
                    "default": False,
                    "description": (
                        "Set true to compute and attach retirement_summary, trajectory_preview (first 3 years), "
                        "and portfolios_comparison; keep false for fast balance and cash-flow lookups."
                    ),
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
            "List household accounts returning id, name, account_type, owner, tax bucket, cash_balance, "
            "invested_value, total_balance, ending_total_balance, balance_after_capex, holdings positions, and "
            "last reconciliation date. Use this to resolve account_id values or inspect per-account balances; "
            "for household-wide net worth and profile settings use get_household_summary, and for register "
            "entries use query_transactions. Closed accounts are included unless include_closed=false, and "
            "4+-digit account numbers mask to '••••' when --mcp-redact-details is active."
        ),
        "inputSchema": {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "datafile_slug": {
                    "type": "string",
                    "description": "Household datafile slug from list_datafiles; omit to inspect the active datafile.",
                },
                "include_closed": {
                    "type": "boolean",
                    "default": True,
                    "description": "Include closed accounts in the returned list (set false to return open accounts only).",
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
            "Filter, sort, and paginate household register rows, returning transactions (with running_cash and "
            "optional split legs) plus untruncated SQL counts (total_count, superseded_transaction_count, "
            "hidden_after_end_count). Use this for row-level register inspection and text/date/category search; "
            "for aggregated category, payee, period cash-flow, or capital-gains rollups use run_built_in_report, "
            "and for account-level totals use list_accounts. Each call returns at most 250 rows bounded by the "
            "32 KB MCP budget (paginate via offset and limit), and --mcp-redact-details omits payee, memo, and "
            "external_id strings while preserving exact dollar amounts."
        ),
        "inputSchema": {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "datafile_slug": {
                    "type": "string",
                    "description": "Household datafile slug from list_datafiles; omit to query the active datafile.",
                },
                "account_id": {
                    "type": "integer",
                    "minimum": 1,
                    "description": "Filter to a single account ID from list_accounts; omit to query across accounts.",
                },
                "start_date": {
                    "type": "string",
                    "description": "Inclusive ISO YYYY-MM-DD lower bound on posted_date.",
                },
                "end_date": {
                    "type": "string",
                    "description": "Inclusive ISO YYYY-MM-DD upper bound on posted_date (later rows increment hidden_after_end_count).",
                },
                "category": {
                    "type": "string",
                    "description": "Exact case-insensitive category slug filter (such as 'groceries' or 'dining').",
                },
                "bucket": {
                    "type": "string",
                    "enum": _VALID_REGISTER_BUCKET_ENUM,
                    "description": "Canonical cash-flow or activity bucket filter evaluated across both top-level rows and split legs.",
                },
                "search": {
                    "type": "string",
                    "description": "Case-insensitive tokenized search matching payee, category, memo, ticker, or formatted dollar amount.",
                },
                "include_superseded": {
                    "type": "boolean",
                    "default": False,
                    "description": "Include historical entries superseded during prior statement reconciliations.",
                },
                "include_closed": {
                    "type": "boolean",
                    "default": True,
                    "description": "Include transactions from closed accounts when account_id is omitted.",
                },
                "sort_by": {
                    "type": "string",
                    "enum": ["date", "payee", "category", "amount"],
                    "default": "date",
                    "description": "Register column used to order returned transaction rows.",
                },
                "sort_dir": {
                    "type": "string",
                    "enum": ["asc", "desc"],
                    "default": "desc",
                    "description": "Sort direction for sort_by ('desc' newest/largest first; 'asc' oldest/smallest first).",
                },
                "offset": {
                    "type": "integer",
                    "minimum": 0,
                    "default": 0,
                    "description": "Zero-based row offset for paginating through large result sets.",
                },
                "limit": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 250,
                    "default": 100,
                    "description": "Maximum rows returned in this page (1 to 250; total_count always reflects all matching SQL rows).",
                },
                "include_splits": {
                    "type": "boolean",
                    "default": False,
                    "description": "Attach multi-leg transaction_splits arrays to split parent transactions.",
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
            "List planned big purchases, recurring replacements, and one-time windfalls, returning each item's "
            "cost, start_year, recurrence_years, and funding_account_id alongside sinking-fund cash reserves, "
            "monthly saving pace, and amortized annual run-rate impact. Use this to inspect item-level purchase "
            "schedules and reserve coverage; for household-wide net worth and summary totals use "
            "get_household_summary, and to simulate adding or deferring purchases in memory use "
            "run_what_if_scenario with capex_updates. Under --mcp-redact-details, free-text item notes are "
            "stripped and 4+-digit numbers in item names mask to '••••'."
        ),
        "inputSchema": {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "datafile_slug": {
                    "type": "string",
                    "description": "Household datafile slug from list_datafiles; omit to read the active datafile.",
                },
                "include_completed": {
                    "type": "boolean",
                    "default": True,
                    "description": "Include already-completed historical purchase items alongside upcoming active items.",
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
            "Compute a read-only Statement-as-Truth reconciliation preview for one account, returning "
            "opening_balance_diff, projected_register_cash, ending_balance_diff, matched rows, downloaded_only "
            "rows, user_entered_only rows, and planned_adjustments without modifying SQLite. Use this to audit "
            "statement balance discrepancies or unlinked manual entries on an existing account; to validate an "
            "unimported CSV or OFX statement file on disk before import, use validate_import_file instead. "
            "Raises LookupError if account_id does not exist in the selected datafile."
        ),
        "inputSchema": {
            "type": "object",
            "additionalProperties": False,
            "required": ["account_id"],
            "properties": {
                "datafile_slug": {
                    "type": "string",
                    "description": "Household datafile slug from list_datafiles; omit to preview against the active datafile.",
                },
                "account_id": {
                    "type": "integer",
                    "minimum": 1,
                    "description": "Target account ID from list_accounts to preview reconciliation for.",
                },
                "window_start": {
                    "type": "string",
                    "description": "Optional inclusive ISO YYYY-MM-DD statement period start date (defaults to day after last reconcile date).",
                },
                "window_end": {
                    "type": "string",
                    "description": "Optional inclusive ISO YYYY-MM-DD statement closing date (defaults to as_of_date or user_today).",
                },
                "as_of_date": {
                    "type": "string",
                    "description": "Optional ISO YYYY-MM-DD valuation cutoff date used when window_end is omitted.",
                },
                "statement_opening_balance": {
                    "type": "number",
                    "description": "Optional statement beginning cash balance in USD used to check prior_reconcile_drift.",
                },
                "target_cash_balance": {
                    "type": "number",
                    "description": "Optional statement ending cash balance in USD used to compute ending_balance_diff and adjustments.",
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
            "Execute a built-in or user-installed deterministic report by report_id, returning summary totals, "
            "subtotals, total_row_count, and up to limit detail rows (chart series omitted). Use this for "
            "aggregated category spending, period cash flows, payee summaries, tax deductions/contributions, or "
            "FIFO/LIFO/Average-Cost capital gains; for unaggregated register rows use query_transactions, and "
            "for custom report plugin schemas use get_methodology_and_specs(topic='custom_reports'). Raises "
            "ValueError listing all discovered report IDs if report_id is unknown."
        ),
        "inputSchema": {
            "type": "object",
            "additionalProperties": False,
            "required": ["report_id"],
            "properties": {
                "datafile_slug": {
                    "type": "string",
                    "description": "Household datafile slug from list_datafiles; omit to run against the active datafile.",
                },
                "report_id": {
                    "type": "string",
                    "description": (
                        "Report ID to run: built-in options are 'spending_by_category', 'cash_flow_by_period', "
                        "'payee_summary', 'tax_deductions_and_contributions', and 'capital_gains' (plus custom plugins)."
                    ),
                },
                "filters": {
                    "type": "object",
                    "description": (
                        "Optional report filter object (such as start_date, end_date, account_id, "
                        "cost_basis_method 'fifo'|'lifo'|'avg_cost', or granularity 'monthly'|'quarterly'|'annual')."
                    ),
                },
                "limit": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 250,
                    "default": 100,
                    "description": "Maximum detail rows returned in rows[] (1 to 250; summary totals and total_row_count stay exact).",
                },
            },
        },
    },
    {
        "name": "get_user_input_bounds_and_tax_rules",
        "title": "Get Profile Input Bounds, Model Portfolios & 2026 Tax Rules",
        "annotations": {
            "title": "Get Profile Input Bounds, Model Portfolios & 2026 Tax Rules",
            "readOnlyHint": True,
            "destructiveHint": False,
            "idempotentHint": True,
            "openWorldHint": False,
        },
        "description": (
            "Return canonical user_input_bounds (min/max/enum constraints for every user_profile field), 2026 "
            "OBBBA federal tax brackets/deductions/ACA/IRMAA/RMD thresholds, model_portfolios allocations, and "
            "optional 50-state tax defaults. Use this to inspect valid field bounds and tax thresholds before "
            "passing profile_updates to run_what_if_scenario or create_scenario_datafile; for narrative "
            "specification docs on file formats or engine rules, use get_methodology_and_specs instead."
        ),
        "inputSchema": {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "include_50_state_summary": {
                    "type": "boolean",
                    "default": False,
                    "description": "Set true to attach state_tax_defaults_by_code (50 states plus DC) and retirement_exempt_income_tax_states.",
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
            "Search or retrieve metadata for Ebenezer Money's 27 bundled plain-English financial guides, "
            "returning count and matching guide entries (slug, title, track_id, track_title, reading_minutes, "
            "summary, and ebenezer://guides/<slug> URI for full Markdown retrieval via resources/read). Use "
            "this for household financial concepts such as Safe Withdrawal Rates, sequence-of-returns risk, "
            "Roth conversions, ACA healthcare cliffs, TIPS ladders, and trend rules; for technical file-format "
            "specs and software contracts, use get_methodology_and_specs instead."
        ),
        "inputSchema": {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Case-insensitive keyword or phrase matched against guide titles, summaries, headings, and search tags.",
                },
                "track": {
                    "type": "string",
                    "description": (
                        "Optional case-insensitive track filter matching track_id or track_title "
                        "('saving_and_compounding', 'safe_withdrawals_and_guardrails', "
                        "'diversification_bonds_and_trend_rules', or 'taxes_roth_and_healthcare')."
                    ),
                },
                "slug": {
                    "type": "string",
                    "description": "Exact guide slug (such as 'why-spreadsheets-fail-at-roth-conversions') for direct single-guide lookup.",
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
            "Retrieve canonical technical specification excerpts and methodology contracts for CSV/TSV imports, "
            "ebenezer_backup_v1 JSON backups, custom Python report plugins, 2026 dynamic-programming tax rules, "
            "or Next-Day Open (t+1) portfolio trend rules. Use this for software schemas, file-format contracts, "
            "and engine calculation details; for plain-English household financial education articles use "
            "search_financial_guides, and for numeric user_profile min/max bounds use get_user_input_bounds_and_tax_rules."
        ),
        "inputSchema": {
            "type": "object",
            "additionalProperties": False,
            "required": ["topic"],
            "properties": {
                "topic": {
                    "type": "string",
                    "enum": list(_VALID_METHODOLOGY_TOPICS),
                    "description": "Specification topic to retrieve ('csv_import', 'backup_json', 'custom_reports', 'tax_methodology', or 'portfolio_trend_rules').",
                },
            },
        },
    },
]


def _compact_ss_sweep_cell_for_mcp(cell: Any) -> Dict[str, Any] | None:
    if not isinstance(cell, Mapping):
        return None
    real_s = cell.get("real") if isinstance(cell.get("real"), Mapping) else {}
    nom_s = cell.get("nominal") if isinstance(cell.get("nominal"), Mapping) else {}
    return {
        "key": cell.get("key"),
        "c1": cell.get("c1"),
        "c2": cell.get("c2"),
        "crossover_age_vs_anchor": cell.get("crossover_age_vs_anchor"),
        "real": {
            "objective_value": real_s.get("objective_value"),
            "lifetime_spend_optimal": real_s.get("lifetime_spend_optimal"),
            "ending_objective_value": real_s.get("ending_objective_value"),
            "terminal_wealth_optimal": real_s.get("terminal_wealth_optimal"),
            "retiree_spendable_optimal": real_s.get("retiree_spendable_optimal"),
            "lifetime_tax_optimal": real_s.get("lifetime_tax_optimal"),
            "solvency_passed": real_s.get("solvency_passed"),
            "depleted_age": real_s.get("depleted_age"),
        },
        "nominal_objective_value": nom_s.get("objective_value"),
    }


def _summarize_ss_sweep_slot_for_mcp(rec: Any) -> Dict[str, Any] | None:
    if not isinstance(rec, Mapping):
        return None
    top_cells = [
        c_comp
        for c_raw in list(rec.get("top_cells") or [])[:5]
        if (c_comp := _compact_ss_sweep_cell_for_mcp(c_raw)) is not None
    ]
    return {
        "status": rec.get("status"),
        "anchor_c1": rec.get("anchor_c1"),
        "anchor_c2": rec.get("anchor_c2"),
        "anchor_key": rec.get("anchor_key"),
        "has_partner": rec.get("has_partner"),
        "dp_precision": rec.get("dp_precision"),
        "eligible_count": rec.get("eligible_count"),
        "completed_count": rec.get("completed_count"),
        "as_of_local_date": rec.get("as_of_local_date"),
        "computed_at": rec.get("computed_at"),
        "staleness_diff": rec.get("staleness_diff"),
        "anchor_cell": _compact_ss_sweep_cell_for_mcp(rec.get("anchor_cell")),
        "best_cell_real": _compact_ss_sweep_cell_for_mcp(rec.get("best_cell_real")),
        "delta_best_vs_anchor_real": rec.get("delta_best_vs_anchor_real"),
        "top_cells": top_cells,
    }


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
        "complete": _summarize_ss_sweep_slot_for_mcp(raw_sweep.get("complete")),
        "partial": _summarize_ss_sweep_slot_for_mcp(raw_sweep.get("partial")),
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
    """Builds the 10 read-only & reference MCP tool handlers."""

    def handle_list_datafiles(args: Dict[str, Any]) -> Dict[str, Any]:
        validate_finite_args(args)
        reject_unknown_arg_keys(args, ())
        status = get_datafiles_status_readonly()
        files = status.get("files") or []
        return redact_payload(
            {
                "active_slug": status.get("active_slug"),
                "count": len(files),
                "datafiles": files,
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
        out: Dict[str, Any] = {
            "datafile_slug": slug,
            "as_of_date": acct_reg.get("as_of_date"),
            "accounts_count": len(accounts),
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
    }
