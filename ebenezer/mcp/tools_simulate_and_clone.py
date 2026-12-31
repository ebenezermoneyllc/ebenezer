"""
MCP Simulation, Portfolio Evaluation, Social Security Sweep, Demo Loader,
Scenario-Clone, Sandbox Builder & Lossless Backup Export Tools (7 Tools).
"""

from __future__ import annotations

import base64
from datetime import timedelta
import gzip
import hashlib
import json
import math
import numbers
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Set, Tuple

from ebenezer.config import (
    ACCOUNT_OWNER_PERSON_1,
    CALC_MAX_MC_RUNS,
    CALC_MIN_MC_RUNS,
    DEFAULT_PERSON_1_AGE,
    DEFAULT_PERSON_2_AGE,
    DEFAULT_RETIREMENT_AGE_USER,
    DEFAULT_STATE_RATES_BY_CODE,
    DEFAULT_USER_TIMEZONE,
    DecumulationKeys,
    INVESTMENT_ACCOUNT_TYPES,
    LIABILITY_ACCOUNT_TYPES,
    MODEL_PORTFOLIOS,
    PRIMARY_PORTFOLIO_ID,
    VALID_ACCOUNT_TYPES,
    get_default_data_dir,
)
from ebenezer.datafile_manager import (
    BUNDLED_SAMPLE_NAMES,
    DATAFILES_SUBDIR,
    create_datafile,
    delete_datafile,
    duplicate_datafile,
    get_datafiles_status_readonly,
    rename_datafile,
    resolve_active_db_path,
    set_datafile_created_via_mcp,
    slugify_datafile_name,
    switch_datafile,
    validate_datafile_display_name,
    validate_datafile_slug,
)
from ebenezer.db.accounts_and_portfolios import (
    compute_account_ledgers,
    create_account,
    list_portfolio_sleeves,
    list_portfolios,
    replace_portfolio_sleeves,
    update_account,
    validate_account_owner,
    validate_and_normalize_sleeve_rows,
)
from ebenezer.db.backup_io import export_backup_dict
from ebenezer.db.buckets_and_history import compute_portfolio_buckets
from ebenezer.db.capex_repository import create_capex_item
from ebenezer.db.categories_and_payees import is_untouched_seed_category_rule_row
from ebenezer.db.connection import (
    bump_state_revision,
    compute_transaction_fingerprint,
    get_db_connection,
    is_mcp_writable_db_file,
    mcp_clone_write_scope,
    mcp_first_boot_scope,
    seed_primary_portfolio,
    utc_now_iso,
)
from ebenezer.db.opening_and_restore import set_account_opening_setup
from ebenezer.db.profile_and_quotes import (
    get_user_profile,
    update_user_profile,
    validate_and_normalize_user_profile_fields,
    validate_merged_profile_horizons,
)
from ebenezer.db.ss_sweep_repository import VALID_SS_SWEEP_GOALS
from ebenezer.db.transactions import create_transaction
from ebenezer.finance.date_utils import user_today
from ebenezer.finance.decumulation_models import detect_life_stage
from ebenezer.finance.portfolio_engine import (
    evaluate_all_portfolios,
    evaluate_portfolio_trade_history,
)
from ebenezer.finance.ss_claiming_sweep import (
    get_ss_claiming_sweeps_overview,
    run_ss_claiming_sweep_sync,
)
from ebenezer.finance.strategy_config import validate_and_merge_trend_strategies
from ebenezer.mcp.protocol import MAX_SERIALIZED_RESPONSE_BYTES, build_budgeted_tool_result
from ebenezer.mcp.schemas import (
    McpContext,
    compact_ss_sweep_cell_for_mcp,
    mask_digits_4plus,
    materialize_or_refresh_mcp_demo_datafile,
    redact_payload,
    reject_unknown_arg_keys,
    require_optional_bool,
    require_optional_int,
    require_optional_str,
    require_required_str,
    resolve_datafile_db_path,
    seed_mcp_writable_eod_if_needed,
    summarize_ss_sweep_slot_for_mcp,
    validate_finite_args,
)
from ebenezer.snapshot_sync import (
    ALLOWED_EXTENDED_WHAT_IF_PROFILE_KEYS,
    evaluate_extended_what_if_scenario,
)
from ebenezer.text_keys import normalize_text_key

_VALID_SS_SWEEP_MODES = ("saved_only", "key_ages", "full_grid")

_HEAVY_PORTFOLIO_CURVE_KEYS = frozenset({
    "charts",
    "sampled_dates",
    "equity_curve",
    "growth_of_10000",
    "drawdown_curve",
    "exposure_curve",
})

SIMULATE_TOOL_SCHEMAS: List[Dict[str, Any]] = [
    {
        "name": "analyze_portfolios_and_wash_sales",
        "title": "Analyze Portfolio Returns, Trend Backtests & 30-Day Wash Sales",
        "annotations": {
            "title": "Analyze Portfolio Returns, Trend Backtests & 30-Day Wash Sales",
            "readOnlyHint": True,
            "destructiveHint": False,
            "idempotentHint": True,
            "openWorldHint": False,
        },
        "description": (
            "Evaluate portfolios returning portfolios_comparison, portfolios_data (TWR, XIRR, Buy & Hold vs. t+1 "
            "MA/SMA/MMA over shared EOD overlap, allocation_drift), wash_sales_by_portfolio, and optional "
            "recent_trades (curves stripped, < 32 KB). Use this for returns, hypothetical_sleeves backtests, and "
            "wash-sale checks; do not use this for retirement tax/cone impacts (use run_what_if_scenario instead) "
            "or raw trade rows (use query_transactions). hypothetical_sleeves overrides backtests while "
            "recent_trades caps saved trades at 60; unknown portfolio_id raises LookupError."
        ),
        "inputSchema": {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "datafile_slug": {
                    "type": "string",
                    "description": "Datafile or demo_* slug from list_datafiles (omit for active datafile).",
                },
                "portfolio_id": {
                    "type": "string",
                    "description": "Single portfolio_id (e.g. 'primary'); omit to evaluate all portfolios.",
                },
                "include_recent_trades": {
                    "type": "boolean",
                    "default": False,
                    "description": "Attach simulated trend-rule signals and recent trade history (up to 60 rows).",
                },
                "hypothetical_sleeves": {
                    "type": "array",
                    "description": "Stateless sleeves [{ticker, target_weight_pct, trend_rule:'none'|'ma'|'sma'|'mma', defensive_ticker}] summing to 100.0.",
                    "items": {"type": "object"},
                },
            },
        },
    },
    {
        "name": "run_what_if_scenario",
        "title": "Run Stateless In-Memory Retirement & Tax What-If Scenario",
        "annotations": {
            "title": "Run Stateless In-Memory Retirement & Tax What-If Scenario",
            "readOnlyHint": True,
            "destructiveHint": False,
            "idempotentHint": True,
            "openWorldHint": False,
        },
        "description": (
            "Evaluate an in-memory retirement, tax, and spending comparison returning baseline, scenario, deltas, "
            "optional Monte Carlo percentiles, and optional yearly_rows (< 32 KB). Use this for ephemeral "
            "retirement age, spending, relocation, Roth, sleeve, or capex_updates tests; do not use this for "
            "62-70 Social Security sweeps (use analyze_social_security_claiming instead), disk clones (use "
            "create_scenario_datafile), or sandbox edits (use update_mcp_datafile). Combines all overrides in one "
            "pass (mc_runs ignored unless run_monte_carlo=true); invalid bounds raise ValueError."
        ),
        "inputSchema": {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "datafile_slug": {
                    "type": "string",
                    "description": "Baseline datafile or demo_* slug from list_datafiles (omit for active).",
                },
                "profile_updates": {
                    "type": "object",
                    "description": "In-memory user_profile overrides (see get_user_input_bounds_and_tax_rules for valid keys/bounds).",
                },
                "portfolio_sleeves": {
                    "type": "array",
                    "description": "In-memory sleeves [{ticker, target_weight_pct, trend_rule, defensive_ticker}] summing to 100.0.",
                    "items": {"type": "object"},
                },
                "portfolio_id": {
                    "type": "string",
                    "default": PRIMARY_PORTFOLIO_ID,
                    "description": "Target portfolio_id when portfolio_sleeves is supplied ('primary' default).",
                },
                "capex_updates": {
                    "type": "object",
                    "description": "Ephemeral big-purchase/QCD overrides ({add_items, defer_items, exclude_item_ids, one_time_event}).",
                },
                "run_monte_carlo": {
                    "type": "boolean",
                    "default": False,
                    "description": "Set true to evaluate Monte Carlo survival cones alongside Bellman DP tax math.",
                },
                "mc_runs": {
                    "type": "integer",
                    "minimum": CALC_MIN_MC_RUNS,
                    "maximum": CALC_MAX_MC_RUNS,
                    "description": "Monte Carlo path count (50 to 2000; applies only when run_monte_carlo=true).",
                },
                "include_yearly_table": {
                    "type": "boolean",
                    "default": False,
                    "description": "Attach year-by-year real-USD trajectory rows comparing baseline and scenario.",
                },
            },
        },
    },
    {
        "name": "create_scenario_datafile",
        "title": "Clone Isolated Household Scenario SQLite Datafile",
        "annotations": {
            "title": "Clone Isolated Household Scenario SQLite Datafile",
            "readOnlyHint": False,
            "destructiveHint": False,
            "idempotentHint": False,
            "openWorldHint": False,
        },
        "description": (
            "Clone an existing household SQLite datafile into an isolated scenario file on disk "
            "(created_via_mcp=1), returning source_slug, unique new_slug, new_name, and applied override counts. "
            "Use this to save a persistent clone; do not use this for in-memory comparisons (use "
            "run_what_if_scenario instead), bundled samples (use load_demo_datafile), or adding sandbox "
            "accounts/transactions (use update_mcp_datafile). Rejects conflicting datafile_slug/source_slug with "
            "ValueError, clears gdrive_sync_path, and rolls back atomically on error."
        ),
        "inputSchema": {
            "type": "object",
            "additionalProperties": False,
            "required": ["new_name"],
            "properties": {
                "datafile_slug": {
                    "type": "string",
                    "description": "Source datafile slug to clone (omit to clone the active datafile).",
                },
                "source_slug": {
                    "type": "string",
                    "description": "Optional alias for datafile_slug (raises ValueError if conflicting).",
                },
                "new_name": {
                    "type": "string",
                    "minLength": 1,
                    "maxLength": 64,
                    "description": "Display name (1 to 64 characters) for the newly created scenario clone.",
                },
                "profile_updates": {
                    "type": "object",
                    "description": "Validated user_profile overrides persisted strictly to the new clone.",
                },
                "portfolio_sleeves": {
                    "type": "array",
                    "description": "Target sleeves [{ticker, target_weight_pct, trend_rule, defensive_ticker}] summing to 100.0.",
                    "items": {"type": "object"},
                },
                "portfolio_id": {
                    "type": "string",
                    "default": PRIMARY_PORTFOLIO_ID,
                    "description": "Target portfolio_id inside the clone ('primary' default).",
                },
                "switch_active": {
                    "type": "boolean",
                    "default": False,
                    "description": "Switch active_datafile.json to the new clone on success (false default).",
                },
            },
        },
    },
    {
        "name": "analyze_social_security_claiming",
        "title": "Analyze Social Security 62-70 Claiming Age Optimization Sweep",
        "annotations": {
            "title": "Analyze Social Security 62-70 Claiming Age Optimization Sweep",
            "readOnlyHint": True,
            "destructiveHint": False,
            "idempotentHint": True,
            "openWorldHint": False,
        },
        "description": (
            "Evaluate single (1x9) or couple (9x9) Social Security claiming ages (62-70) with Bellman DP Roth "
            "conversions and ACA/IRMAA/survivor cliffs, returning anchor_cell, best_cell_real, deltas, "
            "crossover_age_vs_anchor, top_cells, and evaluated_cells (< 32 KB). Use this to compare claiming "
            "ages; do not use this for fixed-age overrides (use run_what_if_scenario instead) or baseline "
            "trajectories (use get_retirement_and_lifecycle_detail). mode='saved_only' reads saved sweeps "
            "instantly while 'key_ages'/'full_grid' solve against anchor_* (spouse anchor ignored on single plans; "
            "missing EOD raises ValueError)."
        ),
        "inputSchema": {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "datafile_slug": {
                    "type": "string",
                    "description": "Datafile or demo_* slug from list_datafiles (omit for active datafile).",
                },
                "mode": {
                    "type": "string",
                    "enum": list(_VALID_SS_SWEEP_MODES),
                    "default": "key_ages",
                    "description": "Sweep scope ('saved_only' persisted results, 'key_ages' up to 13 pairs, or 'full_grid' all 9/81 cells).",
                },
                "optimization_goal": {
                    "type": "string",
                    "enum": list(VALID_SS_SWEEP_GOALS),
                    "description": "Objective override ('heirs' ending estate, 'self' retiree spendable, or 'roth_bequest').",
                },
                "anchor_ss_claim_age": {
                    "type": "integer",
                    "minimum": 62,
                    "maximum": 70,
                    "description": "Optional Person 1 baseline claiming age (62 to 70) for crossover comparison.",
                },
                "anchor_spouse_ss_claim_age": {
                    "type": "integer",
                    "minimum": 62,
                    "maximum": 70,
                    "description": "Optional Person 2 baseline claiming age (62 to 70; applies on MFJ plans only).",
                },
            },
        },
    },
    {
        "name": "load_demo_datafile",
        "title": "Materialize or Refresh Isolated Bundled Demo Household Datafile",
        "annotations": {
            "title": "Materialize or Refresh Isolated Bundled Demo Household Datafile",
            "readOnlyHint": False,
            "destructiveHint": False,
            "idempotentHint": True,
            "openWorldHint": False,
        },
        "description": (
            "Materialize or refresh one of 6 bundled Stage 1-5 sample households into an isolated demo_* SQLite "
            "file (created_via_mcp=1, date-shifted, EOD-seeded), returning datafile_slug, datafile metadata, "
            "row_counts, and market_price_freshness. Use this to initialize or reset a sample household; do not "
            "use this to list slugs (use list_datafiles instead) or enter custom balances (use "
            "update_mcp_datafile). Maps 'demo_data' to 'demo_household' ('demo_<sample_name>' otherwise) without "
            "touching 'my_household' or switching active unless switch_active=true."
        ),
        "inputSchema": {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "sample_name": {
                    "type": "string",
                    "enum": list(BUNDLED_SAMPLE_NAMES),
                    "default": "demo_data",
                    "description": "Bundled Stage 1-5 scenario name ('demo_data' materializes slug 'demo_household').",
                },
                "switch_active": {
                    "type": "boolean",
                    "default": False,
                    "description": "Switch active_datafile.json to this demo datafile (false default).",
                },
            },
        },
    },
    {
        "name": "update_mcp_datafile",
        "title": "Create or Iteratively Populate MCP-Created Household SQLite Datafile",
        "annotations": {
            "title": "Create or Iteratively Populate MCP-Created Household SQLite Datafile",
            "readOnlyHint": False,
            "destructiveHint": False,
            "idempotentHint": False,
            "openWorldHint": False,
        },
        "description": (
            "Create or update an isolated MCP-owned SQLite sandbox (created_via_mcp=1) with profile_updates, "
            "Day-0 accounts/holdings, transactions, capex_items, and portfolio_sleeves, returning datafile_slug, "
            "counts, total_net_worth, and liquid_net_worth. Use this across turns to build a custom test "
            "household; do not use this for stateless comparisons (use run_what_if_scenario instead), disk "
            "clones (use create_scenario_datafile), or bundled samples (use load_demo_datafile). Non-destructive "
            "(refuses my_household/created_via_mcp=0 with PermissionError; reset=true clears only the sandbox in place)."
        ),
        "inputSchema": {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "datafile_slug": {
                    "type": "string",
                    "description": "Existing created_via_mcp=1 or demo_* slug (mutually exclusive with new_name; omit for active MCP file or 'mcp_sandbox').",
                },
                "new_name": {
                    "type": "string",
                    "minLength": 1,
                    "maxLength": 64,
                    "description": "Display name (1-64 chars) to create a new MCP sandbox (mutually exclusive with datafile_slug).",
                },
                "switch_active": {
                    "type": "boolean",
                    "default": False,
                    "description": "Switch active_datafile.json to the target MCP datafile on success.",
                },
                "reset": {
                    "type": "boolean",
                    "default": False,
                    "description": "Reinitialize the target created_via_mcp=1 sandbox to an empty baseline before applying updates.",
                },
                "profile_updates": {
                    "type": "object",
                    "description": "Validated user_profile fields (birth_year, filing_status, state, spending, Social Security, tax).",
                },
                "accounts": {
                    "type": "array",
                    "description": "Upsert accounts by name [{name, account_type, owner, cash_balance, is_inherited, positions:[{ticker, shares|market_value, cost_basis}]}].",
                    "items": {"type": "object"},
                },
                "transactions": {
                    "type": "array",
                    "description": "Append register rows [{account_name|account_id, posted_date:'YYYY-MM-DD', tx_type, payee, amount, category, ticker, shares_delta, splits}].",
                    "items": {"type": "object"},
                },
                "capex_items": {
                    "type": "array",
                    "description": "Append big-purchase or QCD items [{name, cost, start_year, target_date, recurrence_years, funding_source, funding_account_name}].",
                    "items": {"type": "object"},
                },
                "portfolio_sleeves": {
                    "type": "array",
                    "description": "Target sleeves [{ticker, target_weight_pct, trend_rule, defensive_ticker}] summing to 100.0 (defaults empty plans to Classic 60/40).",
                    "items": {"type": "object"},
                },
                "portfolio_id": {
                    "type": "string",
                    "default": PRIMARY_PORTFOLIO_ID,
                    "description": "Target portfolio_id for portfolio_sleeves ('primary' default).",
                },
            },
        },
    },
    {
        "name": "export_mcp_datafile_backup",
        "title": "Export Lossless Backup JSON for MCP-Created Datafile",
        "annotations": {
            "title": "Export Lossless Backup JSON for MCP-Created Datafile",
            "readOnlyHint": True,
            "destructiveHint": False,
            "idempotentHint": True,
            "openWorldHint": False,
        },
        "description": (
            "Export a lossless, SHA-256-verified ebenezer_backup_v1 JSON archive from an MCP-created datafile "
            "(created_via_mcp=1) using 3-tier < 32 KB framing (Tier 1 plain JSON <= 22 KB, Tier 2 "
            "ebenezer_backup_v1_gzip_b64 for Web UI Import Backup, Tier 3 22,000-char chunks via part_index). "
            "Use this to export an MCP or Glama sandbox locally; do not use this on my_household or "
            "created_via_mcp=0 user files (raises PermissionError) or to validate external files on disk (use "
            "validate_import_file instead; list slugs via list_datafiles). Preserves $0.01 parity when redacted."
        ),
        "inputSchema": {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "datafile_slug": {
                    "type": "string",
                    "description": "Target created_via_mcp=1 datafile slug from list_datafiles (omit for active MCP file).",
                },
                "part_index": {
                    "type": "integer",
                    "minimum": 0,
                    "default": 0,
                    "description": "Zero-based chunk index for Tier-3 multi-part exports (must be 0 for Tier 1 and Tier 2).",
                },
                "include_default_category_rules": {
                    "type": "boolean",
                    "default": False,
                    "description": "Include unmodified starter category_rules rows (false omits untouched defaults for compact size).",
                },
            },
        },
    },
]


_BACKUP_CHUNK_CHARS: int = 22_000
_TIER1_RAW_MAX_BYTES: int = 22_000
_TIER1_RPC_MAX_BYTES: int = 30_000

_UPDATE_ACCOUNT_KEYS = frozenset({
    "name",
    "account_type",
    "owner",
    "institution",
    "apy_yield",
    "notes",
    "is_closed",
    "is_employer_plan",
    "is_deductible_mortgage",
    "is_inherited",
    "inherited_rule",
    "inherited_final_year",
    "inherited_death_year",
    "inherited_recalc_spouse",
    "inherited_initial_divisor",
    "portfolio_id",
    "cash_balance",
    "positions",
})

_UPDATE_POSITION_KEYS = frozenset({
    "ticker",
    "shares",
    "market_value",
    "cost_basis",
    "asset_class",
    "price_per_share",
})

_UPDATE_TX_KEYS = frozenset({
    "account_id",
    "account_name",
    "posted_date",
    "tx_type",
    "payee",
    "amount",
    "category",
    "memo",
    "external_id",
    "ticker",
    "asset_class",
    "shares_delta",
    "price_per_share",
    "fee",
    "cost_basis_delta",
    "transfer_account_id",
    "transfer_account_name",
    "splits",
    "reconciled",
    "capex_link",
    "recurrence_years",
    "ongoing_annual_spend_delta",
})

_UPDATE_CAPEX_KEYS = frozenset({
    "name",
    "origin_type",
    "cost",
    "start_year",
    "recurrence_years",
    "ongoing_annual_spend_delta",
    "end_year",
    "max_cycles",
    "is_retired",
    "notes",
    "funding_source",
    "owner",
    "target_date",
    "created_date",
    "funding_account_id",
    "funding_account_name",
})


def _extract_raw_sleeve_tickers(raw_sleeves: Optional[Sequence[Any]]) -> List[str]:
    syms: List[str] = []
    for item in raw_sleeves or ():
        if not isinstance(item, Mapping):
            continue
        for key in ("ticker", "defensive_ticker"):
            raw_sym = item.get(key)
            if isinstance(raw_sym, str):
                clean = raw_sym.strip().upper()
                if clean and clean != "CASH" and clean not in syms:
                    syms.append(clean)
    return syms


def _trim_portfolio_entry(entry: Mapping[str, Any]) -> Dict[str, Any]:
    trimmed: Dict[str, Any] = {}
    for k, v in entry.items():
        if k in _HEAVY_PORTFOLIO_CURVE_KEYS:
            continue
        if isinstance(v, dict) and k in ("alternatives", "strategies", "metrics"):
            trimmed[k] = _trim_portfolio_entry(v)
        else:
            trimmed[k] = v
    return trimmed


def _validate_scenario_profile_updates(
    raw_updates: Mapping[str, Any],
    base_profile: Mapping[str, Any],
) -> Dict[str, Any]:
    if not isinstance(raw_updates, Mapping):
        raise ValueError("'profile_updates' must be a JSON object.")
    unknown = sorted(set(raw_updates.keys()) - ALLOWED_EXTENDED_WHAT_IF_PROFILE_KEYS)
    if unknown:
        raise ValueError(f"Unsupported profile_updates key(s): {unknown}.")
    cleaned_in: Dict[str, Any] = {}
    for k, v in raw_updates.items():
        if v is None and k not in ("stage_override", "future_state_year"):
            raise ValueError(f"profile_updates['{k}'] cannot be null.")
        if k == "state":
            st_code = str(v).strip().upper()
            if st_code not in DEFAULT_STATE_RATES_BY_CODE:
                raise ValueError(f"Invalid US state code '{v}'.")
            cleaned_in[k] = st_code
        else:
            cleaned_in[k] = v
    tz_name = str(cleaned_in.get("user_timezone") or base_profile.get("user_timezone") or "America/New_York")
    ref_yr = user_today(tz_name).year
    normalized = validate_and_normalize_user_profile_fields(cleaned_in, ref_year=ref_yr)
    validate_merged_profile_horizons({**dict(base_profile), **normalized}, ref_yr)
    return normalized


def _strict_finite_real(val: Any, label: str) -> float:
    if isinstance(val, bool) or not isinstance(val, numbers.Real):
        raise ValueError(f"{label} must be a finite number.")
    fval = float(val)
    if not math.isfinite(fval):
        raise ValueError(f"{label} must be finite.")
    return fval


def _strict_optional_bool(mapping: Mapping[str, Any], key: str, label: str) -> Optional[bool]:
    if key not in mapping or mapping[key] is None:
        return None
    val = mapping[key]
    if not isinstance(val, bool):
        raise ValueError(f"{label}.{key} must be a boolean.")
    return val


def _collect_mcp_update_tickers(
    raw_profile_updates: Optional[Mapping[str, Any]],
    raw_accounts: Optional[Sequence[Any]],
    raw_transactions: Optional[Sequence[Any]],
    raw_sleeves: Optional[Sequence[Any]],
    *,
    include_classic_60_40_fallback: bool,
) -> List[str]:
    syms: List[str] = []

    def _add_sym(raw_val: Any) -> None:
        if isinstance(raw_val, str):
            clean = raw_val.strip().upper()
            if clean and clean != "CASH" and clean not in syms:
                syms.append(clean)

    if isinstance(raw_profile_updates, Mapping):
        _add_sym(raw_profile_updates.get("defensive_sweep_ticker"))
    for acct in raw_accounts or ():
        if isinstance(acct, Mapping):
            raw_pos = acct.get("positions")
            if isinstance(raw_pos, Sequence) and not isinstance(raw_pos, (str, bytes)):
                for pos in raw_pos:
                    if isinstance(pos, Mapping):
                        _add_sym(pos.get("ticker"))
    for tx in raw_transactions or ():
        if isinstance(tx, Mapping):
            _add_sym(tx.get("ticker"))
    for sym in _extract_raw_sleeve_tickers(raw_sleeves):
        _add_sym(sym)
    if include_classic_60_40_fallback:
        for slv in MODEL_PORTFOLIOS["classic_60_40"]["sleeves"]:
            _add_sym(slv.get("ticker"))
    return syms


def _reset_mcp_datafile_in_place(db_path: Path) -> None:
    with get_db_connection(db_path=db_path, write=True) as conn:
        conn.execute("UPDATE transactions SET transfer_tx_id = NULL, transfer_account_id = NULL")
        conn.execute("DELETE FROM transaction_splits")
        conn.execute("DELETE FROM capex_items")
        conn.execute("DELETE FROM transactions")
        conn.execute("DELETE FROM accounts")
        conn.execute("DELETE FROM portfolio_sleeves")
        conn.execute("DELETE FROM portfolios WHERE id != ?", (PRIMARY_PORTFOLIO_ID,))
        conn.execute("DELETE FROM ss_claiming_sweeps")
        conn.execute("DELETE FROM user_profile")
        seed_primary_portfolio(conn)
        now = utc_now_iso()
        curr_yr = user_today(DEFAULT_USER_TIMEZONE).year
        default_by1 = curr_yr - DEFAULT_PERSON_1_AGE
        default_by2 = curr_yr - DEFAULT_PERSON_2_AGE
        try:
            det = detect_life_stage(
                age=DEFAULT_PERSON_1_AGE,
                retirement_age=DEFAULT_RETIREMENT_AGE_USER,
                is_retired=False,
                has_partner=True,
                spouse_age=DEFAULT_PERSON_2_AGE,
                spouse_retirement_age=DEFAULT_RETIREMENT_AGE_USER,
                spouse_is_retired=False,
                birth_year=default_by1,
                spouse_birth_year=default_by2,
            )
            init_stage = det["auto_detected_stage"]
        except Exception:
            init_stage = 1
        conn.execute(
            """
            INSERT INTO user_profile (
                id, birth_year, spouse_birth_year, updated_at, last_seen_auto_stage
            ) VALUES (1, ?, ?, ?, ?)
            """,
            (default_by1, default_by2, now, init_stage),
        )
        conn.execute("UPDATE system_state SET created_via_mcp = 1 WHERE id = 1")
        bump_state_revision("mcp_reset_datafile", conn=conn)


def _resolve_latest_eod_close_price(db_path: Path, ticker: str) -> float:
    with get_db_connection(db_path=db_path, write=False) as conn:
        row = conn.execute(
            """
            SELECT close_price, adj_close
            FROM market_prices
            WHERE ticker = ? AND COALESCE(source, 'eod') = 'eod'
            ORDER BY price_date DESC
            LIMIT 1
            """,
            (ticker,),
        ).fetchone()
    if row is None:
        raise ValueError(
            f"No settled EOD price available for '{ticker}' to convert market_value into shares; "
            "provide 'shares' directly or ensure market EOD data is seeded."
        )
    raw_px = row["close_price"] if row["close_price"] is not None else row["adj_close"]
    px = float(raw_px or 0.0)
    if not math.isfinite(px) or px <= 0.0:
        raise ValueError(f"Invalid EOD close price ({px!r}) for '{ticker}'.")
    return px


def _resolve_target_account_id(
    raw_id: Any,
    raw_name: Any,
    acct_by_id: Mapping[int, Mapping[str, Any]],
    acct_id_by_norm_name: Mapping[str, int],
    *,
    label: str,
    id_field: str,
    name_field: str,
    required: bool,
) -> Optional[int]:
    resolved_from_id: Optional[int] = None
    if raw_id is not None:
        if isinstance(raw_id, bool) or not isinstance(raw_id, numbers.Integral):
            raise ValueError(f"{label}.{id_field} must be a positive integer.")
        aid = int(raw_id)
        if aid not in acct_by_id:
            raise ValueError(f"{label}.{id_field}={aid} does not exist in target datafile.")
        resolved_from_id = aid

    resolved_from_name: Optional[int] = None
    if raw_name is not None:
        if not isinstance(raw_name, str) or not raw_name.strip():
            raise ValueError(f"{label}.{name_field} must be a non-empty string.")
        norm_key = normalize_text_key(raw_name)
        if norm_key not in acct_id_by_norm_name:
            raise ValueError(f"{label}.{name_field} '{raw_name}' does not match any account in target datafile.")
        resolved_from_name = int(acct_id_by_norm_name[norm_key])

    if resolved_from_id is not None and resolved_from_name is not None:
        if resolved_from_id != resolved_from_name:
            raise ValueError(
                f"{label} specified conflicting {id_field}={resolved_from_id} and {name_field}={raw_name!r}."
            )
        return resolved_from_id
    if resolved_from_id is not None:
        return resolved_from_id
    if resolved_from_name is not None:
        return resolved_from_name
    if required:
        raise ValueError(f"{label} requires '{id_field}' or '{name_field}'.")
    return None


def _apply_restore_safe_redaction(backup_dict: Dict[str, Any]) -> None:
    """
    Normalizes sensitive fields on an exported `ebenezer_backup_v1` dictionary in place while
    preserving valid `ebenezer_backup_v1` schema invariants, unique transaction fingerprints,
    and exact `$0.01` restore parity.
    """
    tables = backup_dict.get("tables")
    if not isinstance(tables, dict):
        return

    for prof in tables.get("user_profile") or []:
        if isinstance(prof, dict):
            prof["person_1_name"] = "Person 1"
            prof["person_2_name"] = "Person 2"
            prof["gdrive_sync_path"] = ""

    for acct in tables.get("accounts") or []:
        if isinstance(acct, dict):
            if isinstance(acct.get("name"), str):
                acct["name"] = mask_digits_4plus(acct["name"])
            if isinstance(acct.get("institution"), str):
                acct["institution"] = mask_digits_4plus(acct["institution"])
            acct["notes"] = ""
            acct["simplefin_account_id"] = None

    for item in tables.get("capex_items") or []:
        if isinstance(item, dict):
            if isinstance(item.get("name"), str):
                item["name"] = mask_digits_4plus(item["name"])
            item["notes"] = ""

    tables["payee_rules"] = []

    for sp in tables.get("transaction_splits") or []:
        if isinstance(sp, dict):
            sp["memo"] = ""

    seen_redacted_fps: Set[str] = set()
    seq = 0
    for tx in tables.get("transactions") or []:
        if not isinstance(tx, dict):
            continue
        tx["payee"] = "Redacted Payee"
        tx["memo"] = ""
        tx["raw_statement_fingerprint"] = ""
        aid = int(tx["account_id"])
        p_dt = str(tx["posted_date"])[:10]
        amt = float(tx["amount"])
        tx_t = str(tx.get("tx_type") or "")
        sym = str(tx.get("ticker") or "")
        sh_d = float(tx.get("shares_delta") or 0.0)
        ext_cand: Optional[str] = None
        fp = compute_transaction_fingerprint(
            account_id=aid,
            posted_date=p_dt,
            amount=amt,
            payee="Redacted Payee",
            external_id=ext_cand,
            tx_type=tx_t,
            ticker=sym,
            shares_delta=sh_d,
        )
        while fp in seen_redacted_fps:
            seq += 1
            ext_cand = f"redacted-{seq}"
            fp = compute_transaction_fingerprint(
                account_id=aid,
                posted_date=p_dt,
                amount=amt,
                payee="Redacted Payee",
                external_id=ext_cand,
                tx_type=tx_t,
                ticker=sym,
                shares_delta=sh_d,
            )
        seen_redacted_fps.add(fp)
        tx["external_id"] = ext_cand
        tx["fingerprint"] = fp


def build_simulate_tool_handlers(ctx: McpContext) -> Dict[str, Callable[[Dict[str, Any]], Dict[str, Any]]]:
    """Builds the 7 simulation, What-If, Social Security sweep, demo-loader, scenario-clone, sandbox-builder, and backup-export MCP tool handlers."""

    def handle_analyze_portfolios_and_wash_sales(args: Dict[str, Any]) -> Dict[str, Any]:
        validate_finite_args(args)
        reject_unknown_arg_keys(
            args,
            ("datafile_slug", "portfolio_id", "include_recent_trades", "hypothetical_sleeves"),
        )
        slug_arg = require_optional_str(args, "datafile_slug", default=None, max_len=128)
        portfolio_id = require_optional_str(args, "portfolio_id", default=None, max_len=128)
        include_recent_trades = require_optional_bool(args, "include_recent_trades", default=False)
        raw_hypo = args.get("hypothetical_sleeves")
        if raw_hypo is not None and not isinstance(raw_hypo, list):
            raise ValueError("'hypothetical_sleeves' must be a list of sleeve objects.")

        slug, db_path = resolve_datafile_db_path(slug_arg)
        portfolios = list_portfolios(db_path=db_path)
        valid_pids = {str(p["id"]) for p in portfolios}
        if portfolio_id is not None and portfolio_id not in valid_pids:
            raise LookupError(
                f"Portfolio '{portfolio_id}' not found. Available IDs: {sorted(valid_pids)}."
            )

        target_pid = portfolio_id or PRIMARY_PORTFOLIO_ID
        in_memory_sleeves: Optional[Dict[str, List[Dict[str, Any]]]] = None
        if raw_hypo is not None:
            if target_pid not in valid_pids:
                raise LookupError(
                    f"Target portfolio '{target_pid}' not found for hypothetical_sleeves."
                )
            if is_mcp_writable_db_file(db_path):
                extra_syms = _extract_raw_sleeve_tickers(raw_hypo)
                if extra_syms:
                    seed_mcp_writable_eod_if_needed(slug, db_path, extra_tickers=extra_syms)
            validated_sleeves = validate_and_normalize_sleeve_rows(raw_hypo, db_path=db_path)
            in_memory_sleeves = {target_pid: validated_sleeves}

        ledger = compute_account_ledgers(db_path=db_path)
        profile = get_user_profile(db_path=db_path)
        buckets = compute_portfolio_buckets(db_path=db_path, ledger=ledger, profile=profile)
        selected_portfolios = (
            [p for p in portfolios if str(p["id"]) == portfolio_id]
            if portfolio_id is not None
            else portfolios
        )

        _, merged_strategies = validate_and_merge_trend_strategies(
            profile.get("trend_strategy_overrides")
        )
        eval_res = evaluate_all_portfolios(
            selected_portfolios,
            buckets,
            default_trend_rule=str(profile.get("trend_rule") or "none"),
            return_haircut_label=str(profile.get("return_haircut") or "0%"),
            investing_strategies=merged_strategies,
            defensive_sweep_ticker=profile.get("defensive_sweep_ticker"),
            db_path=db_path,
            in_memory_portfolio_sleeves=in_memory_sleeves,
        )

        raw_pdata = eval_res.get("portfolios_data") or {}
        trimmed_pdata = {
            pid: _trim_portfolio_entry(pdata)
            for pid, pdata in raw_pdata.items()
            if isinstance(pdata, dict)
        }
        wash_sales_by_portfolio = {
            pid: pdata.get("wash_sale_exposure")
            for pid, pdata in raw_pdata.items()
            if isinstance(pdata, dict) and pdata.get("wash_sale_exposure") is not None
        }

        recent_trades_by_portfolio: Optional[Dict[str, Any]] = None
        if include_recent_trades:
            recent_trades_by_portfolio = {}
            for p in selected_portfolios:
                pid = str(p["id"])
                th = evaluate_portfolio_trade_history(
                    portfolio_id=pid,
                    defensive_sweep_ticker=profile.get("defensive_sweep_ticker"),
                    db_path=db_path,
                )
                trades = list(th.get("trades") or [])
                recent_trades_by_portfolio[pid] = {
                    "portfolio_id": pid,
                    "start_date": th.get("start_date"),
                    "end_date": th.get("end_date"),
                    "summary": th.get("summary"),
                    "trade_history_basis": "saved_sleeves" if in_memory_sleeves else "live_sleeves",
                    "recent_trades": trades[:60],
                    "total_trade_rows": len(trades),
                }

        out: Dict[str, Any] = {
            "datafile_slug": slug,
            "portfolio_id_filter": portfolio_id,
            "requires_initial_eod_sync": eval_res.get("requires_initial_eod_sync"),
            "missing_eod_tickers": eval_res.get("missing_eod_tickers"),
            "defensive_sweep_ticker": eval_res.get("defensive_sweep_ticker"),
            "used_hypothetical_sleeves": in_memory_sleeves is not None,
            "portfolios_comparison": eval_res.get("portfolios_comparison"),
            "portfolios_data": trimmed_pdata,
            "actual_returns": eval_res.get("actual_returns"),
            "wash_sale_exposure": wash_sales_by_portfolio,
        }
        if recent_trades_by_portfolio is not None:
            out["recent_trades_by_portfolio"] = recent_trades_by_portfolio
        return redact_payload(out, redact_details=ctx.redact_details)

    def handle_run_what_if_scenario(args: Dict[str, Any]) -> Dict[str, Any]:
        validate_finite_args(args)
        reject_unknown_arg_keys(
            args,
            (
                "datafile_slug",
                "profile_updates",
                "portfolio_sleeves",
                "portfolio_id",
                "capex_updates",
                "run_monte_carlo",
                "mc_runs",
                "include_yearly_table",
            ),
        )
        slug_arg = require_optional_str(args, "datafile_slug", default=None, max_len=128)
        profile_updates = args.get("profile_updates")
        if profile_updates is not None and not isinstance(profile_updates, dict):
            raise ValueError("'profile_updates' must be a JSON object.")
        portfolio_sleeves = args.get("portfolio_sleeves")
        if portfolio_sleeves is not None and not isinstance(portfolio_sleeves, list):
            raise ValueError("'portfolio_sleeves' must be a list of sleeve objects.")
        portfolio_id = (
            require_optional_str(args, "portfolio_id", default=PRIMARY_PORTFOLIO_ID, max_len=128)
            or PRIMARY_PORTFOLIO_ID
        )
        capex_updates = args.get("capex_updates")
        if capex_updates is not None and not isinstance(capex_updates, dict):
            raise ValueError("'capex_updates' must be a JSON object.")
        run_mc = require_optional_bool(args, "run_monte_carlo", default=False)
        mc_runs = require_optional_int(
            args,
            "mc_runs",
            default=None,
            min_val=CALC_MIN_MC_RUNS,
            max_val=CALC_MAX_MC_RUNS,
        )
        include_yearly_table = require_optional_bool(args, "include_yearly_table", default=False)

        slug, db_path = resolve_datafile_db_path(slug_arg)
        if is_mcp_writable_db_file(db_path):
            extra_wi_syms = _extract_raw_sleeve_tickers(portfolio_sleeves)
            raw_def_sw = (profile_updates or {}).get("defensive_sweep_ticker")
            if isinstance(raw_def_sw, str):
                clean_sw = raw_def_sw.strip().upper()
                if clean_sw and clean_sw != "CASH" and clean_sw not in extra_wi_syms:
                    extra_wi_syms.append(clean_sw)
            if extra_wi_syms:
                seed_mcp_writable_eod_if_needed(slug, db_path, extra_tickers=extra_wi_syms)
        res = evaluate_extended_what_if_scenario(
            profile_updates=profile_updates,
            portfolio_sleeves=portfolio_sleeves,
            portfolio_id=portfolio_id,
            capex_updates=capex_updates,
            run_monte_carlo=run_mc,
            mc_runs=mc_runs,
            db_path=db_path,
        )
        out = dict(res)
        out["datafile_slug"] = slug
        if not include_yearly_table:
            traj = out.pop("scenario_trajectory_real", []) or []
            out["scenario_trajectory_years"] = len(traj)
        return redact_payload(out, redact_details=ctx.redact_details)

    def handle_create_scenario_datafile(args: Dict[str, Any]) -> Dict[str, Any]:
        validate_finite_args(args)
        reject_unknown_arg_keys(
            args,
            (
                "datafile_slug",
                "source_slug",
                "new_name",
                "profile_updates",
                "portfolio_sleeves",
                "portfolio_id",
                "switch_active",
            ),
        )
        slug_arg = require_optional_str(args, "datafile_slug", default=None, max_len=128)
        source_alias = require_optional_str(args, "source_slug", default=None, max_len=128)
        if slug_arg is not None and source_alias is not None and slug_arg != source_alias:
            raise ValueError(
                f"Conflicting 'datafile_slug' ({slug_arg!r}) and 'source_slug' ({source_alias!r})."
            )
        eff_source_arg = slug_arg or source_alias
        new_name = require_required_str(args, "new_name", min_len=1, max_len=64)
        clean_name = validate_datafile_display_name(new_name)

        raw_profile_updates = args.get("profile_updates")
        if raw_profile_updates is not None and not isinstance(raw_profile_updates, dict):
            raise ValueError("'profile_updates' must be a JSON object.")
        raw_sleeves = args.get("portfolio_sleeves")
        if raw_sleeves is not None and not isinstance(raw_sleeves, list):
            raise ValueError("'portfolio_sleeves' must be a list of sleeve objects.")
        portfolio_id = (
            require_optional_str(args, "portfolio_id", default=PRIMARY_PORTFOLIO_ID, max_len=128)
            or PRIMARY_PORTFOLIO_ID
        )
        switch_active = require_optional_bool(args, "switch_active", default=False)

        data_dir = get_default_data_dir()
        files_dir = (data_dir / DATAFILES_SUBDIR).resolve(strict=False)
        nonempty_dbs = (
            [p for p in files_dir.glob("*.db") if p.is_file() and p.stat().st_size > 0]
            if files_dir.is_dir()
            else []
        )
        if not nonempty_dbs:
            with mcp_first_boot_scope():
                resolve_active_db_path()

        eff_source_slug, source_db_path = resolve_datafile_db_path(eff_source_arg)
        status = get_datafiles_status_readonly()
        prev_active_slug = str(status.get("active_slug") or "").strip()
        existing_slugs = [str(f["slug"]) for f in (status.get("files") or []) if f.get("slug")]

        base_profile = get_user_profile(db_path=source_db_path)
        clean_profile_updates = (
            _validate_scenario_profile_updates(raw_profile_updates, base_profile)
            if raw_profile_updates
            else {}
        )
        validated_sleeves: Optional[List[Dict[str, Any]]] = None
        if raw_sleeves is not None:
            valid_pids = {str(p["id"]) for p in list_portfolios(db_path=source_db_path)}
            if portfolio_id not in valid_pids:
                raise LookupError(
                    f"Portfolio '{portfolio_id}' not found in '{eff_source_slug}'. Available: {sorted(valid_pids)}."
                )
            validated_sleeves = validate_and_normalize_sleeve_rows(raw_sleeves, db_path=source_db_path)

        target_slug = slugify_datafile_name(clean_name, existing_slugs, files_dir=files_dir)
        target_db_path = (files_dir / f"{target_slug}.db").resolve(strict=False)
        if target_db_path.exists():
            raise FileExistsError(f"Scenario target datafile '{target_slug}' already exists.")

        created_db_path = target_db_path
        with mcp_clone_write_scope(target_db_path):
            try:
                dup_res = duplicate_datafile(
                    eff_source_slug,
                    clean_name,
                    data_dir=data_dir,
                    switch_to=switch_active,
                )
                created_db_path = Path(str(dup_res.get("db_path") or target_db_path))
                set_datafile_created_via_mcp(created_db_path, True)
                clone_profile_payload = {**clean_profile_updates, "gdrive_sync_path": ""}
                update_user_profile(
                    clone_profile_payload,
                    db_path=created_db_path,
                    skip_market_seed=True,
                )
                if validated_sleeves is not None:
                    replace_portfolio_sleeves(
                        validated_sleeves,
                        db_path=created_db_path,
                        portfolio_id=portfolio_id,
                    )
            except Exception:
                if switch_active and prev_active_slug and (files_dir / f"{prev_active_slug}.db").is_file():
                    try:
                        switch_datafile(prev_active_slug, data_dir=data_dir)
                    except Exception:
                        pass
                for suffix in ("", "-wal", "-shm"):
                    rem = Path(f"{created_db_path}{suffix}")
                    if rem.is_file():
                        rem.unlink(missing_ok=True)
                raise

        out = {
            "source_slug": eff_source_slug,
            "new_slug": dup_res.get("slug") or target_slug,
            "new_name": dup_res.get("name") or clean_name,
            "switch_active": switch_active,
            "applied_profile_update_keys": sorted(clean_profile_updates.keys()),
            "applied_portfolio_sleeves_count": len(validated_sleeves) if validated_sleeves is not None else 0,
            "portfolio_id": portfolio_id if validated_sleeves is not None else None,
            "source_mutated": False,
        }
        return redact_payload(out, redact_details=ctx.redact_details)

    def handle_analyze_social_security_claiming(args: Dict[str, Any]) -> Dict[str, Any]:
        validate_finite_args(args)
        reject_unknown_arg_keys(
            args,
            (
                "datafile_slug",
                "mode",
                "optimization_goal",
                "anchor_ss_claim_age",
                "anchor_spouse_ss_claim_age",
            ),
        )
        slug_arg = require_optional_str(args, "datafile_slug", default=None, max_len=128)
        mode = (
            require_optional_str(args, "mode", default="key_ages", max_len=32) or "key_ages"
        ).lower()
        if mode not in _VALID_SS_SWEEP_MODES:
            raise ValueError(
                f"Invalid 'mode' {mode!r}. Expected one of {list(_VALID_SS_SWEEP_MODES)}."
            )
        opt_goal = require_optional_str(args, "optimization_goal", default=None, max_len=32)
        if opt_goal is not None:
            opt_goal = opt_goal.lower()
            if opt_goal not in VALID_SS_SWEEP_GOALS:
                raise ValueError(
                    f"Invalid 'optimization_goal' {opt_goal!r}. Expected one of {list(VALID_SS_SWEEP_GOALS)}."
                )
        anc_c1 = require_optional_int(
            args, "anchor_ss_claim_age", default=None, min_val=62, max_val=70
        )
        anc_c2 = require_optional_int(
            args, "anchor_spouse_ss_claim_age", default=None, min_val=62, max_val=70
        )

        slug, db_path = resolve_datafile_db_path(slug_arg)
        if mode == "saved_only":
            prof_ovr = {DecumulationKeys.OPTIMIZATION_GOAL: opt_goal} if opt_goal else None
            overview = get_ss_claiming_sweeps_overview(
                db_path=db_path, profile_overrides=prof_ovr
            )
            raw_by_goal = overview.get("by_goal") or {}
            compact_by_goal = {
                str(g): {
                    "complete": summarize_ss_sweep_slot_for_mcp((slots or {}).get("complete")),
                    "partial": summarize_ss_sweep_slot_for_mcp((slots or {}).get("partial")),
                }
                for g, slots in raw_by_goal.items()
                if isinstance(slots, Mapping)
            }
            return redact_payload(
                {
                    "datafile_slug": slug,
                    "mode": mode,
                    "writes_performed": 0,
                    "active_optimization_goal": overview.get("active_optimization_goal"),
                    "objective_label": overview.get("objective_label"),
                    "domain": overview.get("domain"),
                    "by_goal": compact_by_goal,
                },
                redact_details=ctx.redact_details,
            )

        max_cells = 13 if mode == "key_ages" else None
        sweep_res = run_ss_claiming_sweep_sync(
            db_path=db_path,
            optimization_goal=opt_goal,
            anchor_ss_claim_age=anc_c1,
            anchor_spouse_ss_claim_age=anc_c2,
            include_corner_scouts=True,
            persist=False,
            resume=False,
            max_cells=max_cells,
            in_process=False,
        )
        raw_cells_map = sweep_res.get("cells") or {}
        evaluated_cells = [
            c_comp
            for c_raw in raw_cells_map.values()
            if (c_comp := compact_ss_sweep_cell_for_mcp(c_raw)) is not None
        ]
        top_cells = [
            c_comp
            for c_raw in list(sweep_res.get("top_cells") or [])[:5]
            if (c_comp := compact_ss_sweep_cell_for_mcp(c_raw)) is not None
        ]
        best_real_comp = compact_ss_sweep_cell_for_mcp(sweep_res.get("best_cell_real"))
        return redact_payload(
            {
                "datafile_slug": slug,
                "mode": mode,
                "writes_performed": 0,
                "status": sweep_res.get("status"),
                "optimization_goal": sweep_res.get("optimization_goal"),
                "objective_label": sweep_res.get("objective_label"),
                "domain": sweep_res.get("domain"),
                "has_partner": sweep_res.get("has_partner"),
                "anchor_c1": sweep_res.get("anchor_c1"),
                "anchor_c2": sweep_res.get("anchor_c2"),
                "anchor_key": sweep_res.get("anchor_key"),
                "eligible_count": sweep_res.get("eligible_count"),
                "completed_count": sweep_res.get("completed_count"),
                "anchor_cell": compact_ss_sweep_cell_for_mcp(sweep_res.get("anchor_cell")),
                "best_cell_real": best_real_comp,
                "worst_cell_real": compact_ss_sweep_cell_for_mcp(
                    sweep_res.get("worst_cell_real")
                ),
                "delta_best_vs_anchor_real": sweep_res.get("delta_best_vs_anchor_real"),
                "delta_best_vs_anchor_nominal": sweep_res.get(
                    "delta_best_vs_anchor_nominal"
                ),
                "crossover_age_vs_anchor": (
                    best_real_comp.get("crossover_age_vs_anchor")
                    if isinstance(best_real_comp, Mapping)
                    else None
                ),
                "top_cells": top_cells,
                "evaluated_cells": evaluated_cells,
            },
            redact_details=ctx.redact_details,
        )

    def handle_load_demo_datafile(args: Dict[str, Any]) -> Dict[str, Any]:
        validate_finite_args(args)
        reject_unknown_arg_keys(args, ("sample_name", "switch_active"))
        sample_name = (
            require_optional_str(args, "sample_name", default="demo_data", max_len=128)
            or "demo_data"
        )
        eff_sample = "demo_data" if sample_name == "demo" else sample_name
        if eff_sample not in BUNDLED_SAMPLE_NAMES:
            raise ValueError(
                f"Invalid 'sample_name' {sample_name!r}. Expected one of {list(BUNDLED_SAMPLE_NAMES)}."
            )
        switch_active = require_optional_bool(args, "switch_active", default=False)
        mat = materialize_or_refresh_mcp_demo_datafile(
            eff_sample,
            switch_active=switch_active,
        )
        return redact_payload(mat, redact_details=ctx.redact_details)

    def handle_update_mcp_datafile(args: Dict[str, Any]) -> Dict[str, Any]:
        validate_finite_args(args)
        reject_unknown_arg_keys(
            args,
            (
                "datafile_slug",
                "new_name",
                "switch_active",
                "reset",
                "profile_updates",
                "accounts",
                "transactions",
                "capex_items",
                "portfolio_sleeves",
                "portfolio_id",
            ),
        )
        slug_arg = require_optional_str(args, "datafile_slug", default=None, max_len=128)
        new_name_arg = require_optional_str(args, "new_name", default=None, max_len=64)
        if slug_arg is not None and new_name_arg is not None:
            raise ValueError("Pass either 'datafile_slug' or 'new_name', not both.")
        switch_active = require_optional_bool(args, "switch_active", default=False)
        reset_flag = require_optional_bool(args, "reset", default=False)

        raw_profile_updates = args.get("profile_updates")
        if raw_profile_updates is not None and not isinstance(raw_profile_updates, dict):
            raise ValueError("'profile_updates' must be a JSON object.")
        raw_accounts = args.get("accounts")
        if raw_accounts is not None:
            if not isinstance(raw_accounts, list) or not all(isinstance(a, dict) for a in raw_accounts):
                raise ValueError("'accounts' must be a list of account objects.")
        raw_transactions = args.get("transactions")
        if raw_transactions is not None:
            if not isinstance(raw_transactions, list) or not all(isinstance(t, dict) for t in raw_transactions):
                raise ValueError("'transactions' must be a list of transaction objects.")
        raw_capex = args.get("capex_items")
        if raw_capex is not None:
            if not isinstance(raw_capex, list) or not all(isinstance(c, dict) for c in raw_capex):
                raise ValueError("'capex_items' must be a list of CapEx item objects.")
        raw_sleeves = args.get("portfolio_sleeves")
        if raw_sleeves is not None and not isinstance(raw_sleeves, list):
            raise ValueError("'portfolio_sleeves' must be a list of sleeve objects.")
        portfolio_id = (
            require_optional_str(args, "portfolio_id", default=PRIMARY_PORTFOLIO_ID, max_len=128)
            or PRIMARY_PORTFOLIO_ID
        )

        data_dir = get_default_data_dir()
        files_dir = (data_dir / DATAFILES_SUBDIR).resolve(strict=False)
        nonempty_dbs = (
            [p for p in files_dir.glob("*.db") if p.is_file() and p.stat().st_size > 0]
            if files_dir.is_dir()
            else []
        )
        if not nonempty_dbs:
            with mcp_first_boot_scope():
                resolve_active_db_path()

        status = get_datafiles_status_readonly()
        prev_active_slug = str(status.get("active_slug") or "").strip()
        active_db_str = str(status.get("active_db_path") or "").strip()
        active_db_if_exists = (
            Path(active_db_str) if active_db_str and Path(active_db_str).is_file() else None
        )
        existing_files = status.get("files") or []
        existing_slugs = [str(f["slug"]) for f in existing_files if f.get("slug")]
        existing_display_names_lower = {
            str(f.get("display_name") or "").strip().lower()
            for f in existing_files
            if f.get("display_name")
        }

        created_new_datafile = False
        switched_active_during_call = False
        target_slug = ""
        target_db_path: Optional[Path] = None

        if new_name_arg is not None:
            clean_name = validate_datafile_display_name(new_name_arg)
            cand_slug = slugify_datafile_name(clean_name, existing_slugs, files_dir=files_dir)
            cand_db_path = (files_dir / f"{cand_slug}.db").resolve(strict=False)
            with mcp_clone_write_scope(cand_db_path):
                created_res = create_datafile(
                    clean_name,
                    data_dir=data_dir,
                    switch_to=False,
                    seed_market_from_db=active_db_if_exists,
                )
                target_slug = str(created_res["datafile"]["slug"])
                target_db_path = Path(str(created_res["datafile"]["db_path"])).resolve(strict=False)
                set_datafile_created_via_mcp(target_db_path, True)
                created_new_datafile = True
        elif slug_arg is not None:
            clean_slug = validate_datafile_slug(slug_arg)
            target_slug, resolved_p = resolve_datafile_db_path(clean_slug)
            target_db_path = resolved_p.resolve(strict=False)
            if not target_db_path.is_file():
                raise FileNotFoundError(
                    f"SQLite database for datafile '{target_slug}' does not exist on disk."
                )
            if not is_mcp_writable_db_file(target_db_path):
                raise PermissionError(
                    f"Datafile '{target_slug}' was not created via MCP (created_via_mcp=0) and is locked read-only. "
                    "Omit datafile_slug or pass new_name to create an MCP-writable datafile."
                )
        else:
            if active_db_if_exists is not None and is_mcp_writable_db_file(active_db_if_exists):
                target_slug = prev_active_slug
                target_db_path = active_db_if_exists.resolve(strict=False)
            else:
                target_slug = "mcp_sandbox"
                sandbox_db = (files_dir / "mcp_sandbox.db").resolve(strict=False)
                if sandbox_db.is_file():
                    if not is_mcp_writable_db_file(sandbox_db):
                        raise PermissionError(
                            "Existing 'mcp_sandbox' datafile has created_via_mcp=0 and is locked read-only."
                        )
                    target_db_path = sandbox_db
                else:
                    if "mcp test household" not in existing_display_names_lower:
                        sandbox_display_name = "MCP Test Household"
                    elif "mcp test household (sandbox)" not in existing_display_names_lower:
                        sandbox_display_name = "MCP Test Household (Sandbox)"
                    else:
                        sandbox_display_name = "mcp_sandbox"
                    with mcp_clone_write_scope(sandbox_db):
                        created_res = create_datafile(
                            "mcp_sandbox",
                            data_dir=data_dir,
                            switch_to=False,
                            seed_market_from_db=active_db_if_exists,
                        )
                        target_slug = str(created_res["datafile"]["slug"])
                        target_db_path = Path(str(created_res["datafile"]["db_path"])).resolve(strict=False)
                        set_datafile_created_via_mcp(target_db_path, True)
                        created_new_datafile = True
                        if sandbox_display_name != "mcp_sandbox":
                            rename_datafile(target_slug, sandbox_display_name, data_dir=data_dir)

        assert target_db_path is not None

        try:
            if reset_flag:
                _reset_mcp_datafile_in_place(target_db_path)

            # 1. Upfront EOD seeding for all referenced tickers (+ SPY/AGG for classic_60_40 fallback)
            existing_sleeves_before = list_portfolio_sleeves(
                portfolio_id=portfolio_id, db_path=target_db_path
            )
            all_tickers = _collect_mcp_update_tickers(
                raw_profile_updates,
                raw_accounts,
                raw_transactions,
                raw_sleeves,
                include_classic_60_40_fallback=(raw_sleeves is None and not existing_sleeves_before),
            )
            if all_tickers:
                seed_mcp_writable_eod_if_needed(target_slug, target_db_path, extra_tickers=all_tickers)

            # 2. Validate and apply profile_updates
            applied_profile_keys: List[str] = []
            if raw_profile_updates:
                base_profile = get_user_profile(db_path=target_db_path)
                clean_profile_updates = _validate_scenario_profile_updates(
                    raw_profile_updates, base_profile
                )
                applied_profile_keys = sorted(clean_profile_updates.keys())
                update_user_profile(
                    {
                        **clean_profile_updates,
                        "profile_configured": 1,
                        "onboarding_completed": 1,
                        "gdrive_sync_path": "",
                    },
                    db_path=target_db_path,
                    skip_market_seed=True,
                )

            eff_profile = get_user_profile(db_path=target_db_path)
            eff_tz = str(eff_profile.get(DecumulationKeys.USER_TIMEZONE) or DEFAULT_USER_TIMEZONE)
            today_d = user_today(eff_tz)
            today_iso = today_d.isoformat()
            as_of_opening_iso = (today_d - timedelta(days=1)).isoformat()

            # 3. Accounts Day-0 upsert
            accounts_upserted = 0
            if raw_accounts:
                existing_ledger = compute_account_ledgers(
                    db_path=target_db_path, skip_market_seed=True
                )
                existing_by_norm: Dict[str, Dict[str, Any]] = {
                    normalize_text_key(a["name"]): a for a in existing_ledger["accounts"]
                }
                for a_idx, acct_spec in enumerate(raw_accounts):
                    lbl = f"accounts[{a_idx}]"
                    reject_unknown_arg_keys(acct_spec, _UPDATE_ACCOUNT_KEYS)
                    raw_name = acct_spec.get("name")
                    if not isinstance(raw_name, str) or not raw_name.strip():
                        raise ValueError(f"{lbl}.name must be a non-empty string.")
                    clean_acct_name = raw_name.strip()
                    norm_acct_key = normalize_text_key(clean_acct_name)
                    existing_acct = existing_by_norm.get(norm_acct_key)

                    raw_type = acct_spec.get("account_type")
                    if existing_acct is None:
                        if not isinstance(raw_type, str) or not raw_type.strip():
                            raise ValueError(f"{lbl}.account_type is required for new account '{clean_acct_name}'.")
                        eff_type = raw_type.strip().lower()
                    else:
                        eff_type = (
                            raw_type.strip().lower()
                            if isinstance(raw_type, str) and raw_type.strip()
                            else str(existing_acct["account_type"]).strip().lower()
                        )
                    if eff_type not in VALID_ACCOUNT_TYPES:
                        raise ValueError(
                            f"{lbl}.account_type '{eff_type}' is invalid. Expected one of {sorted(VALID_ACCOUNT_TYPES)}."
                        )

                    raw_owner = acct_spec.get("owner")
                    if raw_owner is not None:
                        eff_owner = validate_account_owner(raw_owner, eff_type)
                    elif existing_acct is not None:
                        eff_owner = str(existing_acct.get("owner") or ACCOUNT_OWNER_PERSON_1)
                    else:
                        eff_owner = ACCOUNT_OWNER_PERSON_1

                    institution = acct_spec.get("institution")
                    if institution is not None and not isinstance(institution, str):
                        raise ValueError(f"{lbl}.institution must be a string.")
                    notes = acct_spec.get("notes")
                    if notes is not None and not isinstance(notes, str):
                        raise ValueError(f"{lbl}.notes must be a string.")
                    apy_yield = (
                        _strict_finite_real(acct_spec["apy_yield"], f"{lbl}.apy_yield")
                        if "apy_yield" in acct_spec and acct_spec["apy_yield"] is not None
                        else None
                    )
                    is_closed = _strict_optional_bool(acct_spec, "is_closed", lbl)
                    is_emp = _strict_optional_bool(acct_spec, "is_employer_plan", lbl)
                    is_mort = _strict_optional_bool(acct_spec, "is_deductible_mortgage", lbl)
                    is_inh = _strict_optional_bool(acct_spec, "is_inherited", lbl)
                    inh_recalc = _strict_optional_bool(acct_spec, "inherited_recalc_spouse", lbl)

                    has_cash_key = "cash_balance" in acct_spec and acct_spec["cash_balance"] is not None
                    cash_val: Optional[float] = None
                    if has_cash_key:
                        raw_cash = _strict_finite_real(acct_spec["cash_balance"], f"{lbl}.cash_balance")
                        if eff_type in LIABILITY_ACCOUNT_TYPES and raw_cash > 0.0:
                            raw_cash = -abs(raw_cash)
                        cash_val = round(raw_cash, 2)

                    has_positions_key = "positions" in acct_spec and acct_spec["positions"] is not None
                    clean_positions: List[Dict[str, Any]] = []
                    if has_positions_key:
                        raw_positions = acct_spec["positions"]
                        if not isinstance(raw_positions, list) or not all(
                            isinstance(p, dict) for p in raw_positions
                        ):
                            raise ValueError(f"{lbl}.positions must be a list of position objects.")
                        if raw_positions and eff_type not in INVESTMENT_ACCOUNT_TYPES:
                            raise ValueError(
                                f"{lbl} ({eff_type}) cannot hold investment positions; "
                                f"only {sorted(INVESTMENT_ACCOUNT_TYPES)} accounts support positions."
                            )
                        seen_pos_syms: Set[str] = set()
                        for p_idx, pos in enumerate(raw_positions):
                            p_lbl = f"{lbl}.positions[{p_idx}]"
                            reject_unknown_arg_keys(pos, _UPDATE_POSITION_KEYS)
                            raw_sym = pos.get("ticker")
                            if not isinstance(raw_sym, str) or not raw_sym.strip():
                                raise ValueError(f"{p_lbl}.ticker must be a non-empty string.")
                            sym = raw_sym.strip().upper()
                            if sym == "CASH":
                                raise ValueError(f"{p_lbl}.ticker cannot be 'CASH'; use cash_balance instead.")
                            if sym in seen_pos_syms:
                                raise ValueError(f"{p_lbl} has duplicate ticker '{sym}'.")
                            seen_pos_syms.add(sym)

                            has_shares = "shares" in pos and pos["shares"] is not None
                            has_mv = "market_value" in pos and pos["market_value"] is not None
                            if has_shares == has_mv:
                                raise ValueError(
                                    f"{p_lbl} ('{sym}') must specify exactly one of 'shares' (> 0) or 'market_value' (> 0)."
                                )
                            derived_px: Optional[float] = None
                            if has_shares:
                                sh_raw = _strict_finite_real(pos["shares"], f"{p_lbl}.shares")
                                if sh_raw <= 0.0:
                                    raise ValueError(f"{p_lbl}.shares must be > 0.")
                                shares_val = round(sh_raw, 6)
                                if shares_val <= 1e-6:
                                    raise ValueError(f"{p_lbl}.shares must be > 1e-6.")
                            else:
                                mv_raw = _strict_finite_real(pos["market_value"], f"{p_lbl}.market_value")
                                if mv_raw <= 0.0:
                                    raise ValueError(f"{p_lbl}.market_value must be > 0.")
                                derived_px = _resolve_latest_eod_close_price(target_db_path, sym)
                                shares_val = round(mv_raw / derived_px, 6)
                                if shares_val <= 1e-6:
                                    raise ValueError(
                                        f"{p_lbl}.market_value ({mv_raw}) rounds to 0 shares at EOD price ${derived_px:.2f}."
                                    )

                            pos_entry: Dict[str, Any] = {"ticker": sym, "shares": shares_val}
                            if "cost_basis" in pos and pos["cost_basis"] is not None:
                                cb_val = _strict_finite_real(pos["cost_basis"], f"{p_lbl}.cost_basis")
                                if cb_val < 0.0:
                                    raise ValueError(f"{p_lbl}.cost_basis must be >= 0.")
                                pos_entry["cost_basis_total"] = round(cb_val, 2)
                            if "price_per_share" in pos and pos["price_per_share"] is not None:
                                pps_val = _strict_finite_real(pos["price_per_share"], f"{p_lbl}.price_per_share")
                                if pps_val < 0.0:
                                    raise ValueError(f"{p_lbl}.price_per_share must be >= 0.")
                                pos_entry["price_per_share"] = pps_val
                            elif derived_px is not None:
                                pos_entry["price_per_share"] = derived_px
                            if "asset_class" in pos and pos["asset_class"] is not None:
                                pos_entry["asset_class"] = pos["asset_class"]
                            clean_positions.append(pos_entry)

                    if existing_acct is not None:
                        acct_id = int(existing_acct["id"])
                        acct_updates: Dict[str, Any] = {"name": clean_acct_name}
                        if raw_type is not None:
                            acct_updates["account_type"] = eff_type
                        if raw_owner is not None:
                            acct_updates["owner"] = eff_owner
                        if institution is not None:
                            acct_updates["institution"] = institution
                        if notes is not None:
                            acct_updates["notes"] = notes
                        if apy_yield is not None:
                            acct_updates["apy_yield"] = apy_yield
                        if is_closed is not None:
                            acct_updates["is_closed"] = is_closed
                        if is_emp is not None:
                            acct_updates["is_employer_plan"] = is_emp
                        if is_mort is not None:
                            acct_updates["is_deductible_mortgage"] = is_mort
                        if is_inh is not None:
                            acct_updates["is_inherited"] = is_inh
                        for ik in (
                            "inherited_rule",
                            "inherited_final_year",
                            "inherited_death_year",
                            "inherited_initial_divisor",
                            "portfolio_id",
                        ):
                            if ik in acct_spec and acct_spec[ik] is not None:
                                acct_updates[ik] = acct_spec[ik]
                        if inh_recalc is not None:
                            acct_updates["inherited_recalc_spouse"] = inh_recalc

                        updated_acct = update_account(
                            acct_id, updates=acct_updates, db_path=target_db_path
                        )
                        existing_by_norm[norm_acct_key] = updated_acct

                        if has_positions_key:
                            keep_syms = {p["ticker"] for p in clean_positions}
                            with get_db_connection(db_path=target_db_path, write=True) as sconn:
                                open_sh_rows = sconn.execute(
                                    """
                                    SELECT id, ticker
                                    FROM transactions
                                    WHERE account_id = ?
                                      AND tx_type = 'shares_in'
                                      AND category = 'opening'
                                      AND COALESCE(reconcile_status, 'active') != 'superseded'
                                    """,
                                    (acct_id,),
                                ).fetchall()
                                now_s = utc_now_iso()
                                superseded_any = False
                                for r_sh in open_sh_rows:
                                    r_sym = str(r_sh["ticker"] or "").strip().upper()
                                    if r_sym not in keep_syms:
                                        sconn.execute(
                                            "UPDATE transactions SET reconcile_status = 'superseded', version = version + 1, updated_at = ? WHERE id = ?",
                                            (now_s, int(r_sh["id"])),
                                        )
                                        superseded_any = True
                                if superseded_any:
                                    bump_state_revision("mcp_supersede_opening_positions", conn=sconn)

                        if cash_val is not None or clean_positions:
                            set_account_opening_setup(
                                acct_id,
                                as_of_date=as_of_opening_iso,
                                opening_cash_balance=cash_val,
                                opening_positions=clean_positions or None,
                                db_path=target_db_path,
                            )
                    else:
                        create_kwargs: Dict[str, Any] = {
                            "name": clean_acct_name,
                            "account_type": eff_type,
                            "owner": eff_owner,
                            "institution": institution or "",
                            "apy_yield": apy_yield if apy_yield is not None else 0.0,
                            "notes": notes or "",
                            "is_closed": bool(is_closed) if is_closed is not None else False,
                            "is_employer_plan": bool(is_emp) if is_emp is not None else False,
                            "is_deductible_mortgage": bool(is_mort) if is_mort is not None else False,
                            "is_inherited": bool(is_inh) if is_inh is not None else False,
                            "inherited_recalc_spouse": bool(inh_recalc) if inh_recalc is not None else False,
                            "portfolio_id": acct_spec.get("portfolio_id"),
                            "db_path": target_db_path,
                        }
                        if "inherited_rule" in acct_spec and acct_spec["inherited_rule"] is not None:
                            create_kwargs["inherited_rule"] = acct_spec["inherited_rule"]
                        if "inherited_final_year" in acct_spec:
                            create_kwargs["inherited_final_year"] = acct_spec["inherited_final_year"]
                        if "inherited_death_year" in acct_spec:
                            create_kwargs["inherited_death_year"] = acct_spec["inherited_death_year"]
                        if "inherited_initial_divisor" in acct_spec:
                            create_kwargs["inherited_initial_divisor"] = acct_spec["inherited_initial_divisor"]

                        created_acct = create_account(**create_kwargs)
                        acct_id = int(created_acct["id"])
                        existing_by_norm[norm_acct_key] = created_acct
                        eff_open_cash = cash_val if (cash_val is not None and abs(cash_val) >= 0.005) else None
                        if eff_open_cash is not None or clean_positions:
                            set_account_opening_setup(
                                acct_id,
                                as_of_date=as_of_opening_iso,
                                opening_cash_balance=eff_open_cash,
                                opening_positions=clean_positions or None,
                                db_path=target_db_path,
                            )
                    accounts_upserted += 1

            # Build refreshed account lookup maps for transactions & capex_items
            refreshed_ledger = compute_account_ledgers(
                db_path=target_db_path, skip_market_seed=True
            )
            acct_by_id: Dict[int, Mapping[str, Any]] = refreshed_ledger["accounts_by_id"]
            acct_id_by_norm: Dict[str, int] = {
                normalize_text_key(a["name"]): int(a["id"]) for a in refreshed_ledger["accounts"]
            }

            # 4. Transactions
            transactions_created = 0
            if raw_transactions:
                seen_batch_keys: Dict[Tuple[Any, ...], int] = {}
                for t_idx, tx_spec in enumerate(raw_transactions):
                    t_lbl = f"transactions[{t_idx}]"
                    reject_unknown_arg_keys(tx_spec, _UPDATE_TX_KEYS)
                    aid = _resolve_target_account_id(
                        tx_spec.get("account_id"),
                        tx_spec.get("account_name"),
                        acct_by_id,
                        acct_id_by_norm,
                        label=t_lbl,
                        id_field="account_id",
                        name_field="account_name",
                        required=True,
                    )
                    assert aid is not None
                    transfer_aid = _resolve_target_account_id(
                        tx_spec.get("transfer_account_id"),
                        tx_spec.get("transfer_account_name"),
                        acct_by_id,
                        acct_id_by_norm,
                        label=t_lbl,
                        id_field="transfer_account_id",
                        name_field="transfer_account_name",
                        required=False,
                    )

                    resolved_splits: Optional[List[Dict[str, Any]]] = None
                    if "splits" in tx_spec and tx_spec["splits"] is not None:
                        raw_sp_list = tx_spec["splits"]
                        if not isinstance(raw_sp_list, list):
                            raise ValueError(f"{t_lbl}.splits must be a list of split objects.")
                        resolved_splits = []
                        for s_idx, raw_sp in enumerate(raw_sp_list):
                            if not isinstance(raw_sp, dict):
                                raise ValueError(f"{t_lbl}.splits[{s_idx}] must be an object.")
                            sp_copy = dict(raw_sp)
                            sp_t_name = sp_copy.pop("transfer_account_name", None)
                            sp_t_id = sp_copy.get("transfer_account_id")
                            if sp_t_id is not None or sp_t_name is not None:
                                resolved_sp_tid = _resolve_target_account_id(
                                    sp_t_id,
                                    sp_t_name,
                                    acct_by_id,
                                    acct_id_by_norm,
                                    label=f"{t_lbl}.splits[{s_idx}]",
                                    id_field="transfer_account_id",
                                    name_field="transfer_account_name",
                                    required=False,
                                )
                                sp_copy["transfer_account_id"] = resolved_sp_tid
                            resolved_splits.append(sp_copy)

                    raw_posted = tx_spec.get("posted_date")
                    posted_dt = (
                        raw_posted.strip()
                        if isinstance(raw_posted, str) and raw_posted.strip()
                        else today_iso
                    )
                    payee_val = str(tx_spec.get("payee") or "")
                    tx_type_val = tx_spec.get("tx_type")
                    amt_val = tx_spec.get("amount")
                    ticker_val = str(tx_spec.get("ticker") or "")
                    shares_val = tx_spec.get("shares_delta")
                    ext_val = tx_spec.get("external_id")

                    batch_key = (
                        aid,
                        posted_dt[:10],
                        round(float(amt_val), 2) if amt_val is not None else None,
                        " ".join(payee_val.strip().lower().split()),
                        str(ext_val or "").strip().lower(),
                        str(tx_type_val or "").strip().lower(),
                        ticker_val.strip().upper(),
                        round(float(shares_val), 6) if shares_val is not None else 0.0,
                    )
                    batch_occ = seen_batch_keys.get(batch_key, 0)
                    seen_batch_keys[batch_key] = batch_occ + 1

                    tx_kwargs: Dict[str, Any] = {
                        "account_id": aid,
                        "posted_date": posted_dt,
                        "payee": payee_val,
                        "amount": amt_val,
                        "category": str(tx_spec.get("category") or "essential"),
                        "memo": str(tx_spec.get("memo") or ""),
                        "external_id": ext_val,
                        "tx_type": tx_type_val,
                        "ticker": ticker_val,
                        "asset_class": tx_spec.get("asset_class"),
                        "shares_delta": shares_val,
                        "price_per_share": float(tx_spec.get("price_per_share") or 0.0),
                        "fee": float(tx_spec.get("fee") or 0.0),
                        "cost_basis_delta": tx_spec.get("cost_basis_delta"),
                        "transfer_account_id": transfer_aid,
                        "splits": resolved_splits,
                        "reconciled": bool(tx_spec.get("reconciled", False)),
                        "capex_link": tx_spec.get("capex_link"),
                        "recurrence_years": int(tx_spec.get("recurrence_years") or 0),
                        "ongoing_annual_spend_delta": float(tx_spec.get("ongoing_annual_spend_delta") or 0.0),
                        "batch_occurrence_index": batch_occ,
                        "db_path": target_db_path,
                        "skip_market_seed": True,
                    }
                    create_transaction(**tx_kwargs)
                    transactions_created += 1

            # 5. CapEx items
            capex_items_created = 0
            if raw_capex:
                for c_idx, cx_spec in enumerate(raw_capex):
                    c_lbl = f"capex_items[{c_idx}]"
                    reject_unknown_arg_keys(cx_spec, _UPDATE_CAPEX_KEYS)
                    faid = _resolve_target_account_id(
                        cx_spec.get("funding_account_id"),
                        cx_spec.get("funding_account_name"),
                        acct_by_id,
                        acct_id_by_norm,
                        label=c_lbl,
                        id_field="funding_account_id",
                        name_field="funding_account_name",
                        required=False,
                    )
                    cx_kwargs: Dict[str, Any] = {
                        "name": cx_spec.get("name"),
                        "origin_type": str(cx_spec.get("origin_type") or "planned_future"),
                        "cost": cx_spec.get("cost"),
                        "start_year": cx_spec.get("start_year"),
                        "recurrence_years": int(cx_spec.get("recurrence_years") or 0),
                        "ongoing_annual_spend_delta": float(cx_spec.get("ongoing_annual_spend_delta") or 0.0),
                        "end_year": cx_spec.get("end_year"),
                        "max_cycles": cx_spec.get("max_cycles"),
                        "is_retired": bool(cx_spec.get("is_retired", False)),
                        "notes": str(cx_spec.get("notes") or ""),
                        "funding_source": str(cx_spec.get("funding_source") or "standard"),
                        "owner": str(cx_spec.get("owner") or ACCOUNT_OWNER_PERSON_1),
                        "target_date": cx_spec.get("target_date"),
                        "created_date": cx_spec.get("created_date"),
                        "funding_account_id": faid,
                        "db_path": target_db_path,
                    }
                    create_capex_item(**cx_kwargs)
                    capex_items_created += 1

            # 6. Portfolio sleeves (default classic_60_40 when empty and EOD available)
            valid_pids = {str(p["id"]) for p in list_portfolios(db_path=target_db_path)}
            if portfolio_id not in valid_pids:
                raise LookupError(
                    f"Portfolio '{portfolio_id}' not found in '{target_slug}'. Available: {sorted(valid_pids)}."
                )
            if raw_sleeves is not None:
                validated_sleeves = validate_and_normalize_sleeve_rows(
                    raw_sleeves, db_path=target_db_path
                )
                replace_portfolio_sleeves(
                    validated_sleeves, db_path=target_db_path, portfolio_id=portfolio_id
                )
            else:
                curr_sleeves = list_portfolio_sleeves(
                    portfolio_id=portfolio_id, db_path=target_db_path
                )
                if not curr_sleeves:
                    default_sleeves = [
                        {
                            "ticker": str(s["ticker"]),
                            "target_weight_pct": float(s["target_weight_pct"]),
                            "trend_rule": "none",
                            "defensive_ticker": "CASH",
                        }
                        for s in MODEL_PORTFOLIOS["classic_60_40"]["sleeves"]
                    ]
                    def_syms = [s["ticker"] for s in default_sleeves if s["ticker"] != "CASH"]
                    with get_db_connection(db_path=target_db_path, write=False) as mconn:
                        ph_def = ",".join("?" for _ in def_syms)
                        eod_syms_cnt = int(
                            mconn.execute(
                                f"SELECT COUNT(DISTINCT ticker) FROM market_prices WHERE ticker IN ({ph_def}) AND COALESCE(source, 'eod') = 'eod'",
                                def_syms,
                            ).fetchone()[0]
                        )
                    if eod_syms_cnt == len(def_syms):
                        validated_default = validate_and_normalize_sleeve_rows(
                            default_sleeves, db_path=target_db_path
                        )
                        replace_portfolio_sleeves(
                            validated_default,
                            db_path=target_db_path,
                            portfolio_id=portfolio_id,
                        )

            # 7. Switch active if requested
            if switch_active and prev_active_slug != target_slug:
                switch_datafile(target_slug, data_dir=data_dir)
                switched_active_during_call = True
        except Exception:
            if switched_active_during_call and prev_active_slug and (files_dir / f"{prev_active_slug}.db").is_file():
                try:
                    switch_datafile(prev_active_slug, data_dir=data_dir)
                except Exception:
                    pass
            if created_new_datafile and target_slug:
                try:
                    delete_datafile(target_slug, data_dir=data_dir)
                except Exception:
                    pass
            raise

        final_status = get_datafiles_status_readonly()
        target_meta = next(
            (f for f in (final_status.get("files") or []) if f.get("slug") == target_slug),
            None,
        )
        final_display_name = (
            str(target_meta.get("display_name") or target_slug)
            if target_meta is not None
            else target_slug
        )
        final_ledger = compute_account_ledgers(db_path=target_db_path, skip_market_seed=True)
        final_profile = get_user_profile(db_path=target_db_path)
        final_buckets = compute_portfolio_buckets(
            db_path=target_db_path, ledger=final_ledger, profile=final_profile
        )
        final_sleeves = list_portfolio_sleeves(
            portfolio_id=portfolio_id, db_path=target_db_path
        )

        out = {
            "datafile_slug": target_slug,
            "display_name": final_display_name,
            "mcp_writable": True,
            "active_slug": str(final_status.get("active_slug") or prev_active_slug),
            "switch_active": bool(switch_active),
            "reset_performed": bool(reset_flag),
            "applied_profile_update_keys": applied_profile_keys,
            "accounts_upserted": accounts_upserted,
            "transactions_created": transactions_created,
            "capex_items_created": capex_items_created,
            "portfolio_sleeves_count": len(final_sleeves),
            "total_net_worth": final_buckets.get("total_net_worth"),
            "liquid_net_worth": final_buckets.get("liquid_net_worth"),
            "non_mcp_datafile_mutated": False,
        }
        return redact_payload(out, redact_details=ctx.redact_details)

    def handle_export_mcp_datafile_backup(args: Dict[str, Any]) -> Dict[str, Any]:
        validate_finite_args(args)
        reject_unknown_arg_keys(
            args,
            ("datafile_slug", "part_index", "include_default_category_rules"),
        )
        slug_arg = require_optional_str(args, "datafile_slug", default=None, max_len=128)
        part_index_raw = require_optional_int(
            args, "part_index", default=0, min_val=0, required=False
        )
        part_index = int(part_index_raw if part_index_raw is not None else 0)
        include_default_cat_rules = require_optional_bool(
            args, "include_default_category_rules", default=False
        )

        slug, db_path = resolve_datafile_db_path(slug_arg)
        if not is_mcp_writable_db_file(db_path):
            raise PermissionError(
                f"Refusing to export backup for '{slug}': only MCP-created datafiles (created_via_mcp=1) "
                "can be exported via export_mcp_datafile_backup."
            )

        backup_dict = export_backup_dict(db_path=db_path)
        tables = backup_dict.get("tables")
        if isinstance(tables, dict):
            sys_rows = tables.get("system_state")
            if isinstance(sys_rows, list) and sys_rows and isinstance(sys_rows[0], dict):
                det_ts = str(sys_rows[0].get("last_mutation_at") or "").strip()
                if det_ts:
                    backup_dict["exported_at"] = det_ts
            if not include_default_cat_rules and isinstance(tables.get("category_rules"), list):
                tables["category_rules"] = [
                    row
                    for row in tables["category_rules"]
                    if not is_untouched_seed_category_rule_row(row)
                ]

        if ctx.redact_details:
            _apply_restore_safe_redaction(backup_dict)

        raw_bytes = json.dumps(backup_dict, separators=(",", ":"), allow_nan=False).encode("utf-8")
        if len(raw_bytes) <= _TIER1_RAW_MAX_BYTES:
            tier1_payload: Dict[str, Any] = {
                "datafile_slug": slug,
                "tier": 1,
                "format": "ebenezer_backup_v1",
                "redacted": bool(ctx.redact_details),
                "part_index": 0,
                "total_parts": 1,
                "sha256": hashlib.sha256(raw_bytes).hexdigest(),
                "raw_bytes": len(raw_bytes),
                "backup": backup_dict,
            }
            probe_res = build_budgeted_tool_result(
                0,
                tier1_payload,
                is_error=False,
                max_total_bytes=MAX_SERIALIZED_RESPONSE_BYTES,
            )
            probe_rpc_bytes = len(
                json.dumps(
                    {"jsonrpc": "2.0", "id": 0, "result": probe_res},
                    separators=(",", ":"),
                    allow_nan=False,
                ).encode("utf-8")
            )
            if not probe_res.get("isError") and probe_rpc_bytes <= _TIER1_RPC_MAX_BYTES:
                if part_index != 0:
                    raise ValueError(
                        f"part_index must be 0 for Tier-1 single-part backup export (got {part_index})."
                    )
                return tier1_payload

        gz_bytes = gzip.compress(raw_bytes, compresslevel=9, mtime=0)
        gz_b64 = base64.b64encode(gz_bytes).decode("ascii")
        sha256_hex = hashlib.sha256(gz_bytes).hexdigest()

        if len(gz_b64) <= _BACKUP_CHUNK_CHARS:
            if part_index != 0:
                raise ValueError(
                    f"part_index must be 0 for Tier-2 single-frame compressed backup export (got {part_index})."
                )
            return {
                "format": "ebenezer_backup_v1_gzip_b64",
                "sha256": sha256_hex,
                "gzip_b64": gz_b64,
                "datafile_slug": slug,
                "tier": 2,
                "redacted": bool(ctx.redact_details),
                "part_index": 0,
                "total_parts": 1,
                "raw_bytes": len(raw_bytes),
                "compressed_bytes": len(gz_bytes),
            }

        total_parts = (len(gz_b64) + _BACKUP_CHUNK_CHARS - 1) // _BACKUP_CHUNK_CHARS
        if part_index < 0 or part_index >= total_parts:
            raise ValueError(
                f"part_index ({part_index}) out of range [0, {total_parts - 1}] for Tier-3 backup export."
            )
        start = part_index * _BACKUP_CHUNK_CHARS
        end = min(len(gz_b64), start + _BACKUP_CHUNK_CHARS)
        return {
            "format": "ebenezer_backup_v1_gzip_b64_part",
            "target_format": "ebenezer_backup_v1_gzip_b64",
            "datafile_slug": slug,
            "tier": 3,
            "redacted": bool(ctx.redact_details),
            "part_index": part_index,
            "total_parts": total_parts,
            "sha256": sha256_hex,
            "raw_bytes": len(raw_bytes),
            "compressed_bytes": len(gz_bytes),
            "total_gzip_b64_chars": len(gz_b64),
            "gzip_b64_chunk": gz_b64[start:end],
            "next_part_index": part_index + 1 if part_index + 1 < total_parts else None,
        }

    return {
        "analyze_portfolios_and_wash_sales": handle_analyze_portfolios_and_wash_sales,
        "run_what_if_scenario": handle_run_what_if_scenario,
        "create_scenario_datafile": handle_create_scenario_datafile,
        "analyze_social_security_claiming": handle_analyze_social_security_claiming,
        "load_demo_datafile": handle_load_demo_datafile,
        "update_mcp_datafile": handle_update_mcp_datafile,
        "export_mcp_datafile_backup": handle_export_mcp_datafile_backup,
    }
