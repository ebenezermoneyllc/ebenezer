"""
MCP Simulation, Portfolio Evaluation & Safe Scenario-Clone Tools (3 Tools).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional

from ebenezer.config import (
    CALC_MAX_MC_RUNS,
    CALC_MIN_MC_RUNS,
    DEFAULT_STATE_RATES_BY_CODE,
    PRIMARY_PORTFOLIO_ID,
    get_default_data_dir,
)
from ebenezer.datafile_manager import (
    DATAFILES_SUBDIR,
    duplicate_datafile,
    get_datafiles_status_readonly,
    resolve_active_db_path,
    slugify_datafile_name,
    switch_datafile,
    validate_datafile_display_name,
)
from ebenezer.db.accounts_and_portfolios import (
    compute_account_ledgers,
    list_portfolios,
    replace_portfolio_sleeves,
    validate_and_normalize_sleeve_rows,
)
from ebenezer.db.buckets_and_history import compute_portfolio_buckets
from ebenezer.db.connection import mcp_clone_write_scope, mcp_first_boot_scope, user_today
from ebenezer.db.profile_and_quotes import (
    get_user_profile,
    update_user_profile,
    validate_and_normalize_user_profile_fields,
    validate_merged_profile_horizons,
)
from ebenezer.finance.portfolio_engine import (
    evaluate_all_portfolios,
    evaluate_portfolio_trade_history,
)
from ebenezer.finance.strategy_config import validate_and_merge_trend_strategies
from ebenezer.mcp.schemas import (
    McpContext,
    redact_payload,
    reject_unknown_arg_keys,
    require_optional_bool,
    require_optional_int,
    require_optional_str,
    require_required_str,
    resolve_datafile_db_path,
    validate_finite_args,
)
from ebenezer.snapshot_sync import (
    ALLOWED_EXTENDED_WHAT_IF_PROFILE_KEYS,
    evaluate_extended_what_if_scenario,
)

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
            "Evaluate household investment portfolios returning actual Time-Weighted Return (TWR) and Personal "
            "Return (XIRR), Buy & Hold vs. Next-Day Open (t+1) MA/SMA/MMA backtest metrics over the common "
            "historical overlap, target allocation_drift, 30-day IRC Section 1091 wash_sale_exposure pairs, and "
            "optional recent_trades. Use this for portfolio performance, trend-rule backtesting, and wash-sale "
            "checks (including stateless hypothetical_sleeves comparisons); to see how sleeve changes alter "
            "multi-year retirement taxes and survival cones, use run_what_if_scenario instead. Performs zero "
            "SQLite writes and raises LookupError on an unknown portfolio_id."
        ),
        "inputSchema": {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "datafile_slug": {
                    "type": "string",
                    "description": "Household datafile slug from list_datafiles; omit to evaluate the active datafile.",
                },
                "portfolio_id": {
                    "type": "string",
                    "description": "Single portfolio ID (such as 'primary') to evaluate; omit to evaluate all tracked portfolios.",
                },
                "include_recent_trades": {
                    "type": "boolean",
                    "default": False,
                    "description": "Set true to attach simulated trend-rule signal transitions and recent trade history.",
                },
                "hypothetical_sleeves": {
                    "type": "array",
                    "description": (
                        "Optional stateless sleeve rows [{ticker, target_weight_pct, trend_rule ('none'|'ma'|'sma'|'mma'), "
                        "defensive_ticker}] summing to 100.0, evaluated in memory without writing SQLite."
                    ),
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
            "Evaluate a stateless in-memory retirement, tax, and spending What-If comparison, returning baseline "
            "vs. scenario summary metrics, dollar and lifetime-tax deltas, optional Monte Carlo survival "
            "percentiles, and optional year-by-year trajectory rows with zero SQLite writes. Use this to test "
            "retirement age, spending, state relocation, Roth conversion goals, portfolio_sleeves, or "
            "big-purchase/QCD changes ephemerally; to persist a scenario as a new separate datafile on disk, "
            "use create_scenario_datafile instead. Rejects unknown or out-of-bounds keys with ValueError "
            "(check get_user_input_bounds_and_tax_rules for valid fields and bounds)."
        ),
        "inputSchema": {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "datafile_slug": {
                    "type": "string",
                    "description": "Baseline household datafile slug from list_datafiles; omit to simulate against the active datafile.",
                },
                "profile_updates": {
                    "type": "object",
                    "description": (
                        "In-memory user_profile field overrides (such as retirement_age, annual_spend, state, "
                        "future_state, future_state_year, filing_status, optimization_goal, or return_haircut_pct)."
                    ),
                },
                "portfolio_sleeves": {
                    "type": "array",
                    "description": "Optional in-memory sleeve overrides [{ticker, target_weight_pct, trend_rule, defensive_ticker}] summing to 100.0.",
                    "items": {"type": "object"},
                },
                "portfolio_id": {
                    "type": "string",
                    "default": PRIMARY_PORTFOLIO_ID,
                    "description": "Target portfolio ID receiving portfolio_sleeves overrides ('primary' by default).",
                },
                "capex_updates": {
                    "type": "object",
                    "description": (
                        "Optional ephemeral big-purchase, windfall, or QCD schedule overrides supporting "
                        "add_items, defer_items, exclude_item_ids, one_time_event, and qcd_overrides."
                    ),
                },
                "run_monte_carlo": {
                    "type": "boolean",
                    "default": False,
                    "description": "Set true to run randomized Monte Carlo projection survival paths alongside the Bellman DP tax solver.",
                },
                "mc_runs": {
                    "type": "integer",
                    "minimum": CALC_MIN_MC_RUNS,
                    "maximum": CALC_MAX_MC_RUNS,
                    "description": "Number of Monte Carlo simulation paths when run_monte_carlo=true (50 to 2000).",
                },
                "include_yearly_table": {
                    "type": "boolean",
                    "default": False,
                    "description": "Set true to attach year-by-year real-dollar trajectory rows (trimmed automatically if needed for the 32 KB MCP budget).",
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
            "Duplicate an existing household SQLite datafile into a new isolated scenario datafile on disk and "
            "optionally persist validated profile_updates or portfolio_sleeves to the clone only, returning "
            "source_slug, created_datafile metadata, and applied overrides. Use this only when the user "
            "explicitly asks to save a persistent scenario file to open in the Ebenezer Money UI; for fast "
            "in-memory comparisons without creating files on disk, use run_what_if_scenario instead. Never "
            "modifies or deletes the source datafile, clears gdrive_sync_path on the clone, and rolls back "
            "the new file atomically if override validation fails."
        ),
        "inputSchema": {
            "type": "object",
            "additionalProperties": False,
            "required": ["new_name"],
            "properties": {
                "datafile_slug": {
                    "type": "string",
                    "description": "Source household datafile slug from list_datafiles to clone (defaults to active datafile).",
                },
                "source_slug": {
                    "type": "string",
                    "description": "Optional alias for datafile_slug specifying the source datafile slug to duplicate.",
                },
                "new_name": {
                    "type": "string",
                    "minLength": 1,
                    "maxLength": 64,
                    "description": "Display name (1 to 64 characters) for the new scenario datafile; must not collide with an existing slug.",
                },
                "profile_updates": {
                    "type": "object",
                    "description": "Optional validated user_profile field overrides written exclusively to the newly created clone.",
                },
                "portfolio_sleeves": {
                    "type": "array",
                    "description": "Optional target sleeve rows [{ticker, target_weight_pct, trend_rule, defensive_ticker}] summing to 100.0 written to the clone.",
                    "items": {"type": "object"},
                },
                "portfolio_id": {
                    "type": "string",
                    "default": PRIMARY_PORTFOLIO_ID,
                    "description": "Portfolio ID inside the cloned datafile receiving portfolio_sleeves ('primary' by default).",
                },
                "switch_active": {
                    "type": "boolean",
                    "default": False,
                    "description": "Set true to switch active_datafile.json to the new clone (false by default so the live active file stays selected).",
                },
            },
        },
    },
]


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


def build_simulate_tool_handlers(ctx: McpContext) -> Dict[str, Callable[[Dict[str, Any]], Dict[str, Any]]]:
    """Builds the 3 simulation, What-If, and safe scenario-clone MCP tool handlers."""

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

    return {
        "analyze_portfolios_and_wash_sales": handle_analyze_portfolios_and_wash_sales,
        "run_what_if_scenario": handle_run_what_if_scenario,
        "create_scenario_datafile": handle_create_scenario_datafile,
    }
