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

READ_TOOL_SCHEMAS: List[Dict[str, Any]] = [
    {
        "name": "list_datafiles",
        "description": "List available local household datafiles and active slug (host paths omitted).",
        "inputSchema": {
            "type": "object",
            "additionalProperties": False,
            "properties": {},
        },
    },
    {
        "name": "get_household_summary",
        "description": "Get net worth, account totals, tax buckets, CapEx telemetry, profile assumptions, and optional retirement projections.",
        "inputSchema": {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "datafile_slug": {"type": "string", "description": "Optional datafile slug (defaults to active datafile)."},
                "include_projections": {"type": "boolean", "default": False, "description": "Include retirement projection summary and portfolio evaluation."},
            },
        },
    },
    {
        "name": "list_accounts",
        "description": "List accounts with ledger balances, cash/invested split, tax type, owner, and reconciliation dates.",
        "inputSchema": {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "datafile_slug": {"type": "string"},
                "include_closed": {"type": "boolean", "default": True},
            },
        },
    },
    {
        "name": "query_transactions",
        "description": "Filter, sort, and paginate register transactions read-only (capped at 250 rows per call; aggregate counts remain exact).",
        "inputSchema": {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "datafile_slug": {"type": "string"},
                "account_id": {"type": "integer", "minimum": 1},
                "start_date": {"type": "string", "description": "ISO YYYY-MM-DD inclusive start date."},
                "end_date": {"type": "string", "description": "ISO YYYY-MM-DD inclusive end date."},
                "category": {"type": "string"},
                "bucket": {"type": "string"},
                "search": {"type": "string"},
                "include_superseded": {"type": "boolean", "default": False},
                "include_closed": {"type": "boolean", "default": True},
                "sort_by": {"type": "string", "enum": ["date", "payee", "category", "amount"], "default": "date"},
                "sort_dir": {"type": "string", "enum": ["asc", "desc"], "default": "desc"},
                "offset": {"type": "integer", "minimum": 0, "default": 0},
                "limit": {"type": "integer", "minimum": 1, "maximum": 250, "default": 100},
                "include_splits": {"type": "boolean", "default": False},
            },
        },
    },
    {
        "name": "get_capex_items",
        "description": "Inspect planned capital expenditure items and sinking-fund cash-coverage telemetry.",
        "inputSchema": {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "datafile_slug": {"type": "string"},
                "include_completed": {"type": "boolean", "default": True},
            },
        },
    },
    {
        "name": "preview_account_reconcile",
        "description": "Read-only statement reconciliation preview showing opening/closing balances, matched count, and unmatched transactions.",
        "inputSchema": {
            "type": "object",
            "additionalProperties": False,
            "required": ["account_id"],
            "properties": {
                "datafile_slug": {"type": "string"},
                "account_id": {"type": "integer", "minimum": 1},
                "window_start": {"type": "string", "description": "ISO YYYY-MM-DD."},
                "window_end": {"type": "string", "description": "ISO YYYY-MM-DD."},
                "as_of_date": {"type": "string", "description": "ISO YYYY-MM-DD."},
                "statement_opening_balance": {"type": "number"},
                "target_cash_balance": {"type": "number"},
            },
        },
    },
    {
        "name": "run_built_in_report",
        "description": "Run one of Ebenezer Money's built-in deterministic reports read-only.",
        "inputSchema": {
            "type": "object",
            "additionalProperties": False,
            "required": ["report_id"],
            "properties": {
                "datafile_slug": {"type": "string"},
                "report_id": {"type": "string"},
                "filters": {"type": "object"},
                "limit": {"type": "integer", "minimum": 1, "maximum": 250, "default": 100},
            },
        },
    },
    {
        "name": "get_user_input_bounds_and_tax_rules",
        "description": "Inspect canonical profile input bounds, 2026 statutory tax rules, model portfolios, and optional 50-state tax defaults.",
        "inputSchema": {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "include_50_state_summary": {"type": "boolean", "default": False},
            },
        },
    },
    {
        "name": "search_financial_guides",
        "description": "Search the 27 bundled plain-English financial guides by keyword, track, or exact slug.",
        "inputSchema": {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "query": {"type": "string"},
                "track": {"type": "string"},
                "slug": {"type": "string"},
            },
        },
    },
    {
        "name": "get_methodology_and_specs",
        "description": "Read concise specification excerpts and methodology contracts for imports, backups, custom reports, taxes, or portfolio trend rules.",
        "inputSchema": {
            "type": "object",
            "additionalProperties": False,
            "required": ["topic"],
            "properties": {
                "topic": {"type": "string", "enum": list(_VALID_METHODOLOGY_TOPICS)},
            },
        },
    },
]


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
            if k not in ("by_portfolio", "ticker_dollars", "ticker_dollars_by_bucket", "positions", "account_balances")
        }
        cash_flow = {
            k: v
            for k, v in (widgets.get("cash_flow_run_rate") or {}).items()
            if k not in ("sankey_by_period", "category_summary", "cash_flow_timeseries", "top_payees")
        }
        capex_reg = widgets.get("capex_register") or {}
        lifecycle = {
            k: v
            for k, v in (widgets.get("lifecycle_telemetry") or {}).items()
            if k not in ("all_stages", "accumulation_calculators")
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
                    )
                }
                decum_kpi = decum.get("summary")
                if isinstance(decum_kpi, dict):
                    for sk, sv in decum_kpi.items():
                        ret_summary.setdefault(sk, sv)
                out["retirement_summary"] = ret_summary
                traj = decum.get("trajectory") or []
                if isinstance(traj, list):
                    out["trajectory_preview"] = traj[:3]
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
