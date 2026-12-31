"""
MCP Read-Only Resources (31 + Catalog) and Workflow Prompts (7) for Ebenezer Money.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from ebenezer.config import (
    ZERO_PII_AI_CONVERTER_PROMPT,
    get_bundle_package_dir,
)
from ebenezer.finance.tax_engine import DEFAULT_TAX_YEAR, get_tax_assumptions_reference
from ebenezer.guides_loader import get_guide, list_guides
from ebenezer.models import build_user_input_bounds_payload

_TAX_RULES_URI = "ebenezer://tax-rules/2026"
_PROFILE_SCHEMA_URI = "ebenezer://schema/profile-and-bounds"
_CSV_SPEC_URI = "ebenezer://specs/csv-import"
_BACKUP_SPEC_URI = "ebenezer://specs/backup-json"
_GUIDES_CATALOG_URI = "ebenezer://guides/catalog"
_GUIDE_URI_PREFIX = "ebenezer://guides/"


def read_bundled_doc_markdown(filename: str) -> Optional[str]:
    """
    Reads a bundled Markdown specification from `docs/<filename>` via `get_bundle_package_dir()`.
    Returns `None` only when `docs/` is omitted in minimal packaged bundles.
    """
    clean_name = Path(filename).name
    if clean_name != filename or not clean_name.endswith(".md"):
        raise ValueError(f"Unsupported documentation filename: {filename!r}.")
    docs_dir = get_bundle_package_dir().parent / "docs"
    target = docs_dir / clean_name
    if not target.is_file():
        return None
    return target.read_text(encoding="utf-8")


def _build_csv_spec_markdown() -> str:
    doc_text = read_bundled_doc_markdown("CSV_IMPORT_SPEC.md")
    if doc_text is not None:
        return doc_text
    return (
        "# Ebenezer Money CSV Import Specification\n\n"
        "Use UTF-8 CSV or TSV exports with `Date`, `Amount` (or `Debit`/`Credit`), "
        "`Payee`, and optional `Category`, `Memo`, `Account`, `Shares`, and `Ticker` columns.\n\n"
        "## Zero-PII Diagnostic Converter Prompt\n\n"
        f"{ZERO_PII_AI_CONVERTER_PROMPT}\n"
    )


def _build_backup_spec_markdown() -> str:
    doc_text = read_bundled_doc_markdown("BACKUP_JSON_SPEC.md")
    if doc_text is not None:
        return doc_text
    return (
        "# Ebenezer Money Backup JSON Specification\n\n"
        "Canonical schema `ebenezer_backup_v1` exports accounts, transactions, splits, "
        "category rules, CapEx sinking-fund items, household profile, and portfolio sleeves.\n"
    )


def list_mcp_resources() -> List[Dict[str, Any]]:
    """
    Returns the exact 31 concrete MCP resources:
      - 4 core specification/tax/schema resources
      - 27 bundled financial guide resources (`ebenezer://guides/<slug>`)
    """
    resources: List[Dict[str, Any]] = [
        {
            "uri": _TAX_RULES_URI,
            "name": "2026 Federal Statutory Tax Rules",
            "description": "2026 OBBBA ordinary brackets, LTCG thresholds, $6,000 Senior Bonus, NIIT 3.8%, IRMAA 2-year lookback, and SECURE 2.0 RMD tables.",
            "mimeType": "application/json",
        },
        {
            "uri": _PROFILE_SCHEMA_URI,
            "name": "Household Profile Bounds & Assumptions Schema",
            "description": "Canonical profile input bounds, age constraints, trend rules, and model portfolio defaults.",
            "mimeType": "application/json",
        },
        {
            "uri": _CSV_SPEC_URI,
            "name": "CSV Import Specification",
            "description": "Read-only CSV/TSV column mapping rules, brokerage/bank formats, and deduplication behavior.",
            "mimeType": "text/markdown",
        },
        {
            "uri": _BACKUP_SPEC_URI,
            "name": "ebenezer_backup_v1 JSON Specification",
            "description": "Canonical portable household backup JSON format specification.",
            "mimeType": "text/markdown",
        },
    ]
    for g in list_guides():
        slug = str(g["slug"])
        resources.append(
            {
                "uri": f"{_GUIDE_URI_PREFIX}{slug}",
                "name": str(g["title"]),
                "description": str(g["summary"]),
                "mimeType": "text/markdown",
            }
        )
    return resources


def list_mcp_resource_templates() -> List[Dict[str, Any]]:
    """Returns MCP URI templates for dynamic guide discovery."""
    return [
        {
            "uriTemplate": "ebenezer://guides/{slug}",
            "name": "Financial Guide by Slug",
            "description": "Read any built-in plain-English Ebenezer Money educational financial guide by slug (see ebenezer://guides/catalog).",
            "mimeType": "text/markdown",
        }
    ]


def _render_guide_markdown(guide: Dict[str, Any]) -> str:
    body = guide["body_markdown"]
    header = (
        f"# {guide['title']}\n\n"
        f"- **Slug:** `{guide['slug']}`\n"
        f"- **Track:** {guide['track_title']} (`{guide['track_id']}`)\n"
        f"- **Reading Time:** {guide['reading_minutes']} min\n"
        f"- **Summary:** {guide['summary']}\n\n---\n\n"
    )
    return header + str(body)


def read_mcp_resource(uri: str) -> Tuple[str, str]:
    """Resolves a concrete `ebenezer://...` resource URI to `(mime_type, text)`."""
    clean_uri = str(uri or "").strip()
    if clean_uri == _TAX_RULES_URI:
        payload = get_tax_assumptions_reference(tax_year=DEFAULT_TAX_YEAR)
        return "application/json", json.dumps(payload, indent=2, allow_nan=False)
    if clean_uri == _PROFILE_SCHEMA_URI:
        payload = build_user_input_bounds_payload()
        return "application/json", json.dumps(payload, indent=2, allow_nan=False)
    if clean_uri == _CSV_SPEC_URI:
        return "text/markdown", _build_csv_spec_markdown()
    if clean_uri == _BACKUP_SPEC_URI:
        return "text/markdown", _build_backup_spec_markdown()
    if clean_uri == _GUIDES_CATALOG_URI:
        catalog = [
            {
                "slug": g["slug"],
                "title": g["title"],
                "track_id": g["track_id"],
                "track_title": g["track_title"],
                "reading_minutes": g["reading_minutes"],
                "summary": g["summary"],
                "uri": f"{_GUIDE_URI_PREFIX}{g['slug']}",
            }
            for g in list_guides()
        ]
        return "application/json", json.dumps({"count": len(catalog), "guides": catalog}, indent=2, allow_nan=False)
    if clean_uri.startswith(_GUIDE_URI_PREFIX):
        slug = clean_uri[len(_GUIDE_URI_PREFIX) :].strip()
        if not slug:
            raise ValueError("Guide resource URI requires a non-empty slug.")
        guide = get_guide(slug)
        return "text/markdown", _render_guide_markdown(guide)
    raise LookupError(f"Unknown Ebenezer MCP resource URI: '{clean_uri}'.")


def list_mcp_prompts() -> List[Dict[str, Any]]:
    """Returns the 7 workflow prompts covering Ebenezer Money's local-first planning tools."""
    return [
        {
            "name": "retirement_readiness_audit",
            "description": "Assess household savings, retirement spending, tax efficiency, and failure/exhaustion risk using local register data.",
            "arguments": [
                {"name": "datafile_slug", "description": "Optional household datafile slug (defaults to active datafile).", "required": False},
            ],
        },
        {
            "name": "tax_and_roth_conversion_explore",
            "description": "Inspect statutory 2026 tax brackets, Social Security claiming ages, ACA/IRMAA cliffs, RMDs, and Roth conversion trade-offs.",
            "arguments": [
                {"name": "datafile_slug", "description": "Optional household datafile slug (defaults to active datafile).", "required": False},
                {"name": "optimization_goal", "description": "Optional goal override ('heirs', 'self', or 'roth_bequest').", "required": False},
            ],
        },
        {
            "name": "portfolio_and_trend_review",
            "description": "Review portfolio allocations, Buy & Hold vs. MA/SMA/MMA historical comparisons, and 30-day wash-sale flags.",
            "arguments": [
                {"name": "datafile_slug", "description": "Optional household datafile slug (defaults to active datafile).", "required": False},
                {"name": "portfolio_id", "description": "Optional portfolio ID (defaults to 'primary').", "required": False},
            ],
        },
        {
            "name": "statement_import_troubleshooting",
            "description": "Safely diagnose a local CSV, TSV, OFX/QFX, Quicken CSV, or JSON statement file without exposing sensitive account numbers.",
            "arguments": [
                {"name": "file_path", "description": "Absolute or local path to the bank/brokerage export file.", "required": True},
                {"name": "account_id", "description": "Optional target numeric account ID from list_accounts.", "required": False},
            ],
        },
        {
            "name": "reconciliation_diff_review",
            "description": "Investigate opening/closing statement discrepancies and unmatched transactions for one account.",
            "arguments": [
                {"name": "datafile_slug", "description": "Optional household datafile slug (defaults to active datafile).", "required": False},
                {"name": "account_id", "description": "Target numeric account ID from list_accounts.", "required": True},
            ],
        },
        {
            "name": "what_if_scenario_lab",
            "description": "Compare in-memory profile, sleeve, or CapEx updates and optionally save a separate scenario clone datafile.",
            "arguments": [
                {"name": "datafile_slug", "description": "Optional household datafile slug (defaults to active datafile).", "required": False},
                {"name": "scenario_goal", "description": "Plain-English planning question (for example: early retirement at 60 or $40,000 roof CapEx).", "required": False},
            ],
        },
        {
            "name": "learn_from_financial_guides",
            "description": "Search and explain plain-English financial concepts from the 27 bundled Ebenezer Money educational guides.",
            "arguments": [
                {"name": "topic", "description": "Search topic (for example: Roth ladder, sequence risk, or moving averages).", "required": True},
                {"name": "track", "description": "Optional guide track filter.", "required": False},
            ],
        },
    ]


def get_mcp_prompt(name: str, arguments: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Renders one of the 7 registered MCP prompts."""
    args = arguments or {}
    prompts_by_name = {p["name"]: p for p in list_mcp_prompts()}
    meta = prompts_by_name.get(name)
    if meta is None:
        raise LookupError(f"Unknown MCP prompt '{name}'.")
    slug = str(args.get("datafile_slug") or "").strip()
    slug_clause = f" using datafile_slug='{slug}'" if slug else " using the active datafile"

    if name == "retirement_readiness_audit":
        text = (
            f"Run a thorough retirement readiness review{slug_clause}.\n"
            "1. Call `get_household_summary` with `include_projections=true`. If `is_empty_starter_datafile=true` and the user supplied personal test numbers (ages, account balances, spending, or Social Security), call `update_mcp_datafile` to populate an isolated `mcp_sandbox` (or `new_name`) datafile without modifying `my_household`, or note `datafile_slug='demo_household'` and `available_demo_datafiles` for exploring a populated demo household; then call `get_retirement_and_lifecycle_detail` and `get_capex_items`.\n"
            "2. Check baseline survival rate, Time-to-FI and Safe Withdrawal Rate readiness, lifetime tax rate, cash sinking-fund coverage, and near-term deficits.\n"
            "3. Summarize register facts and modeled projections only; do not emit buy/sell orders or tax-filing directives."
        )
    elif name == "tax_and_roth_conversion_explore":
        opt_goal = str(args.get("optimization_goal") or "").strip()
        goal_note = f" focusing on optimization_goal='{opt_goal}'" if opt_goal else ""
        text = (
            f"Explore statutory tax, Social Security claiming, and Roth conversion headroom{slug_clause}{goal_note}.\n"
            "1. Read `ebenezer://tax-rules/2026` and call `get_household_summary` with `include_projections=true` (if `is_empty_starter_datafile=true`, note `datafile_slug='demo_household'` or `'demo_medicare_conversion_window'`) plus `get_retirement_and_lifecycle_detail`.\n"
            "2. Use `analyze_social_security_claiming` (`mode='key_ages'`) and `run_what_if_scenario` to test claiming-age pairs, `optimization_goal` ('heirs', 'self', 'roth_bequest'), `do_conversions`, or spending assumptions in memory.\n"
            "3. Report projected marginal brackets, IRMAA/ACA thresholds, and RMD impacts factually without filing directives."
        )
    elif name == "portfolio_and_trend_review":
        pid = str(args.get("portfolio_id") or "primary").strip()
        text = (
            f"Review portfolio `{pid}`{slug_clause}.\n"
            "1. Call `analyze_portfolios_and_wash_sales` with `portfolio_id` and `include_recent_trades=true`.\n"
            "2. Compare Buy & Hold against 50/200-Day Moving Average (MA), Single Moving Average (SMA), and Multi-Moving Average (MMA) over the common historical sample.\n"
            "3. Highlight 30-day wash-sale windows and sample-basis dates without recommending specific trades."
        )
    elif name == "statement_import_troubleshooting":
        fpath = str(args.get("file_path") or "").strip()
        if not fpath:
            raise ValueError("Prompt 'statement_import_troubleshooting' requires argument 'file_path'.")
        acct_opt = str(args.get("account_id") or "").strip()
        acct_clause = f" targeting `account_id={acct_opt}`" if acct_opt else ""
        text = (
            f"Diagnose statement import issues for `{fpath}`{acct_clause}.\n"
            "1. Call `diagnose_statement_file` first to inspect headers, delimiter, encoding, and format with zero PII.\n"
            "2. Call `validate_import_file` to dry-run row parsing, deduplication counts, and parser errors without writing to SQLite.\n"
            "3. Explain exact remediation steps for the user in plain English."
        )
    elif name == "reconciliation_diff_review":
        acct = str(args.get("account_id") or "").strip()
        if not acct:
            raise ValueError("Prompt 'reconciliation_diff_review' requires argument 'account_id'.")
        text = (
            f"Review statement reconciliation for `account_id={acct}`{slug_clause}.\n"
            "1. Call `preview_account_reconcile` for the account and `list_accounts` to confirm ledger balance and last statement balance.\n"
            "2. Call `query_transactions` filtered to that `account_id` to inspect unmatched, pending, or duplicate-dated rows.\n"
            "3. Summarize exact dollar differences to $0.01."
        )
    elif name == "what_if_scenario_lab":
        goal = str(args.get("scenario_goal") or args.get("goal") or "Evaluate an alternate retirement or spending scenario").strip()
        text = (
            f"Run an in-memory what-if exploration{slug_clause} for goal: {goal}.\n"
            "1. Call `get_user_input_bounds_and_tax_rules` and `get_household_summary` to inspect baseline inputs. If `is_empty_starter_datafile=true` and the user supplies personal test numbers, accounts, or transactions, call `update_mcp_datafile` first to populate an isolated MCP-created datafile (`mcp_sandbox` or `new_name`) without touching `my_household`.\n"
            "2. Test variations with `run_what_if_scenario` (and `run_monte_carlo=true` if wealth cones are needed).\n"
            "3. Only if the user explicitly asks to keep a scenario, call `create_scenario_datafile` with `switch_active=false` (or `export_mcp_datafile_backup` for an MCP-created datafile) so the live register stays untouched."
        )
    else:  # learn_from_financial_guides
        topic = str(args.get("topic") or "").strip()
        if not topic:
            raise ValueError("Prompt 'learn_from_financial_guides' requires argument 'topic'.")
        track = str(args.get("track") or "").strip()
        text = (
            "Search the bundled Ebenezer Money educational guides to answer the user's question in plain English.\n"
            f"1. Call `search_financial_guides` (query={topic!r}, track={track!r}).\n"
            "2. Read the most relevant `ebenezer://guides/<slug>` resource(s).\n"
            "3. Ground numerical examples in the user's own household metrics only when relevant."
        )

    return {
        "description": str(meta["description"]),
        "messages": [
            {
                "role": "user",
                "content": {"type": "text", "text": text},
            }
        ],
    }
