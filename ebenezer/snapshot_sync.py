"""
Dashboard Snapshot Assembler & Local Sync Engine for Ebenezer Money.
Assembles the 9-widget dashboard payload across the 5 application tabs with per-widget
`"As of [Timestamp]"` freshness badges, writes `dashboard_snapshot.json` atomically to the local
data directory, and optionally copies it to a user-configured sync folder (`gdrive_sync_path`).
"""

from collections import OrderedDict
from datetime import datetime, time, timedelta, timezone
import json, math, numbers, os
from pathlib import Path
import threading
from contextlib import nullcontext
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

from ebenezer.capex_engine import (
    build_lumpy_capex_schedule, compute_capex_sinking_fund_telemetry,
    normalize_capex_funding_source, normalize_capex_owner,
)
from ebenezer.config import (
    ACCOUNT_OWNER_JOINT, ACCOUNT_OWNER_PERSON_1, ACCOUNT_OWNER_PERSON_2, APP_DOMAIN, APP_NAME,
    APP_TABS, APP_VERSION, CALC_MIN_MC_RUNS, CANONICAL_WIDGET_ROSTER, DEFAULT_DEFENSIVE_SWEEP_TICKER,
    DEFAULT_INTRADAY_POLL_INTERVAL, DEFAULT_MC_RUNS, DEFAULT_PERSON_1_AGE, DEFAULT_PERSON_2_AGE,
    DEFAULT_RETIREMENT_AGE_USER, DEFAULT_SLIPPAGE_RATE_PCT, DEFAULT_STATE_RATES_BY_CODE,
    DEFAULT_TRACKED_MARKET_TICKERS, DecumulationKeys, ENTRY_SOURCE_SYSTEM_ADJUSTMENT,
    INTRADAY_POLL_INTERVALS, InvalidInputError, PRIMARY_PORTFOLIO_ID,
    RETIREMENT_PLANNING_MODE_FIXED_BOTH, RETIREMENT_PLANNING_MODE_SOLVE_AGE,
    RETIREMENT_SPEND_MODE_PLANNED_BUDGET, RETURN_HAIRCUT_LABELS, TX_TYPE_BALANCE_ADJUSTMENT,
    VALID_RETURN_HAIRCUTS, get_default_data_dir, get_default_db_path, get_default_snapshot_path,
)
from ebenezer.db.accounts_and_portfolios import (
    compute_account_ledgers, create_account, list_accounts, list_portfolio_sleeves,
    list_portfolios, list_saved_strategies, validate_and_normalize_sleeve_rows,
)
from ebenezer.db.buckets_and_history import compute_net_worth_history, compute_portfolio_buckets
from ebenezer.db.cashflow_telemetry import compute_register_cash_flow_telemetry, resolve_household_paycheck_weights
from ebenezer.db.categories_and_payees import list_payee_autocomplete_suggestions, list_payee_rules
from ebenezer.db.connection import (
    get_active_user_timezone, get_system_state, is_mcp_readonly_mode,
    list_capex_items, resolve_clamped_inflation_rate, utc_now_iso,
)
from ebenezer.db.profile_and_quotes import (
    get_market_strip_quotes, get_user_profile, validate_and_normalize_user_profile_fields,
    validate_gdrive_sync_path, validate_mc_runs_int, validate_merged_profile_horizons,
)
from ebenezer.db.transactions import create_transaction, list_transactions
from ebenezer.finance.decumulation import build_planning_context, simulate_retirement_decumulation
from ebenezer.finance.decumulation_cone_engine import run_historical_monte_carlo_cones
from ebenezer.finance.decumulation_models import (
    STAGE_METADATA, detect_life_stage, normalize_optimization_goal, normalize_retirement_planning_mode,
    normalize_retirement_spend_mode, resolve_advanced_simulation_params, resolve_partner_work_horizon,
)
from ebenezer.finance.dp_common import DP_PRECISION_HIGH, DP_PRECISION_NOT_APPLICABLE, normalize_dp_precision
from ebenezer.finance.liability_engine import resolve_household_liability_payoff_plan
from ebenezer.finance.lifecycle import (
    compute_lifecycle_telemetry, resolve_plan_stage_detection, resolve_retirement_planning_mode,
)
from ebenezer.finance.lifecycle_orchestrator import prepare_lifecycle_context
from ebenezer.finance.plan_assumptions import build_plan_assumptions
from ebenezer.finance.ss_claiming_sweep import build_dashboard_saved_ss_sweep_payload
from ebenezer.finance.portfolio_engine import (
    collect_sleeves_required_eod_tickers, compute_sleeves_asset_allocation, evaluate_all_portfolios,
    evaluate_retirement_return_basis, get_valid_eod_tickers_set, resolve_effective_portfolio_sleeves,
    resolve_retirement_return_basis_selection, summarize_portfolio_rule_label,
)
from ebenezer.finance.strategy_config import (
    normalize_defensive_sweep_ticker, normalize_retirement_return_basis, validate_and_merge_trend_strategies,
)
from ebenezer.ticker_metadata import get_runtime_ticker_metadata_path, parse_tracked_market_tickers
from ebenezer.tx_type_inference import infer_cash_tx_type
from ebenezer.finance.date_utils import (
    NYSE_TZ, add_years_clamped, eastern_today, get_latest_settled_trading_date,
    get_nyse_display_session_info, user_today,
)
from ebenezer.finance.tax_engine import (
    FILING_STATUS_MARRIED_JOINT, get_tax_assumptions_reference,
    normalize_filing_status, resolve_effective_has_partner,
)
from ebenezer.market_data import (
    compute_market_price_freshness, fetch_intraday_session_sparklines, file_stat_sig,
    is_offline_market_mode, schedule_intraday_session_warmup, seed_offline_market_data_if_available,
)
from ebenezer.progress_tracker import (
    OperationCancelledError,
    cancellation_scope,
    check_progress_cancelled,
    progress_scope,
    update_progress,
)
from ebenezer.secrets_store import (
    SECRETS_FILENAME,
    atomic_write_private_text,
)


_DASHBOARD_PAYLOAD_CACHE_MAXSIZE = 12
_DASHBOARD_PAYLOAD_CACHE_LOCK = threading.Lock()
_DASHBOARD_PAYLOAD_CACHE: "OrderedDict[Tuple[Any, ...], str]" = OrderedDict()

_ALLOWED_DASHBOARD_PROFILE_OVERRIDES = frozenset(
    {
        DecumulationKeys.DP_PRECISION,
        DecumulationKeys.OPTIMIZATION_GOAL,
        DecumulationKeys.RETIREMENT_PLANNING_MODE,
        DecumulationKeys.RETIREMENT_RETURN_BASIS,
        DecumulationKeys.RETURN_HAIRCUT,
    }
)


def _normalize_dashboard_profile_overrides(
    profile_overrides: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    """Validates and normalizes stateless in-memory query overrides for `GET /api/dashboard`."""
    if not profile_overrides:
        return {}
    if not isinstance(profile_overrides, dict):
        raise InvalidInputError("profile_overrides must be a dictionary.")
    unknown = sorted(set(profile_overrides.keys()) - _ALLOWED_DASHBOARD_PROFILE_OVERRIDES)
    if unknown:
        raise InvalidInputError(
            f"Unsupported dashboard profile override key(s): {unknown}. "
            f"Allowed: {sorted(_ALLOWED_DASHBOARD_PROFILE_OVERRIDES)}."
        )
    clean: Dict[str, Any] = {}
    if (
        DecumulationKeys.OPTIMIZATION_GOAL in profile_overrides
        and profile_overrides[DecumulationKeys.OPTIMIZATION_GOAL] is not None
    ):
        clean[DecumulationKeys.OPTIMIZATION_GOAL] = normalize_optimization_goal(
            profile_overrides[DecumulationKeys.OPTIMIZATION_GOAL],
            strict=True,
        )
    if (
        DecumulationKeys.RETIREMENT_PLANNING_MODE in profile_overrides
        and profile_overrides[DecumulationKeys.RETIREMENT_PLANNING_MODE] is not None
    ):
        raw_pm = profile_overrides[DecumulationKeys.RETIREMENT_PLANNING_MODE]
        if isinstance(raw_pm, str) and not raw_pm.strip():
            raise InvalidInputError("retirement_planning_mode cannot be empty.")
        clean[DecumulationKeys.RETIREMENT_PLANNING_MODE] = normalize_retirement_planning_mode(
            raw_pm,
            strict=True,
        )
    if (
        DecumulationKeys.RETIREMENT_RETURN_BASIS in profile_overrides
        and profile_overrides[DecumulationKeys.RETIREMENT_RETURN_BASIS] is not None
    ):
        raw_basis = profile_overrides[DecumulationKeys.RETIREMENT_RETURN_BASIS]
        if not isinstance(raw_basis, str):
            raise InvalidInputError(
                f"Invalid retirement_return_basis {raw_basis!r}. Expected string."
            )
        clean[DecumulationKeys.RETIREMENT_RETURN_BASIS] = normalize_retirement_return_basis(
            raw_basis,
            strict=True,
        )
    if (
        DecumulationKeys.RETURN_HAIRCUT in profile_overrides
        and profile_overrides[DecumulationKeys.RETURN_HAIRCUT] is not None
    ):
        raw_hc = profile_overrides[DecumulationKeys.RETURN_HAIRCUT]
        if not isinstance(raw_hc, str):
            raise InvalidInputError(f"Invalid return_haircut {raw_hc!r}. Expected string.")
        clean_hc = raw_hc.strip()
        if clean_hc not in VALID_RETURN_HAIRCUTS:
            raise InvalidInputError(
                f"Invalid return_haircut '{raw_hc}'. Expected one of {sorted(VALID_RETURN_HAIRCUTS)}."
            )
        clean[DecumulationKeys.RETURN_HAIRCUT] = clean_hc
    if (
        DecumulationKeys.DP_PRECISION in profile_overrides
        and profile_overrides[DecumulationKeys.DP_PRECISION] is not None
    ):
        norm_dp = normalize_dp_precision(
            profile_overrides[DecumulationKeys.DP_PRECISION],
            strict=True,
        )
        if norm_dp == DP_PRECISION_HIGH:
            clean[DecumulationKeys.DP_PRECISION] = DP_PRECISION_HIGH
    return clean


class DashboardPrewarmSupersededError(OperationCancelledError):
    """Raised when a cooperative background prewarm detects a newer `state_revision`."""


_DASHBOARD_INFLIGHT_LOCK = threading.Lock()
_DASHBOARD_INFLIGHT: Dict[Tuple[Any, ...], Dict[str, Any]] = {}


def clear_dashboard_payload_cache() -> None:
    """Clears the bounded in-memory dashboard payload cache."""
    with _DASHBOARD_PAYLOAD_CACHE_LOCK:
        _DASHBOARD_PAYLOAD_CACHE.clear()


def build_accounts_register_state_payload(
    db_path: Optional[Union[str, Path]] = None,
    *,
    include_transactions_preview: bool = True,
) -> Dict[str, Any]:
    """
    Builds a fast single-ledger-pass register state update (`account_registers`, accounting prompts,
    `capex_items`, `portfolios`, `user_profile`, and `system_state`) for mutations on the
    `Accounts` tab, deferring heavy multi-decade Bellman DP / Monte Carlo `/api/dashboard`
    recalculation while preserving 100% untruncated account/bucket/prompt totals.
    """
    sys_state = get_system_state(db_path=db_path)
    profile = get_user_profile(db_path=db_path)
    ledger = compute_account_ledgers(db_path=db_path)
    accounts = list_accounts(db_path=db_path, ledger=ledger)
    transactions = (
        list_transactions(limit=8000, per_account_limit=500, db_path=db_path, ledger=ledger)
        if include_transactions_preview
        else []
    )
    payee_rules = list_payee_rules(db_path=db_path)
    payee_suggestions = list_payee_autocomplete_suggestions(limit=200, db_path=db_path)
    capex_items = list_capex_items(
        db_path=db_path,
        as_of_date=str(ledger.get("as_of_date") or "")[:10] or None,
    )
    portfolios_list = list_portfolios(db_path=db_path)
    lw_as_of = str(ledger.get("as_of_date") or "")[:10] or None
    buckets = compute_portfolio_buckets(db_path=db_path, ledger=ledger, profile=profile)
    cash_flow = compute_register_cash_flow_telemetry(
        db_path=db_path,
        reference_date=lw_as_of,
        profile=profile,
        buckets=buckets,
        capex_items=capex_items,
    )
    sf_summary = ledger.get("capex_sinking_fund") or compute_capex_sinking_fund_telemetry(
        capex_items=capex_items,
        accounts=accounts,
        as_of_date=lw_as_of,
    )
    enriched_capex_items = _enrich_capex_items_with_run_rate(
        sf_summary["items"],
        cash_flow["capex_breakdown"],
    )
    return {
        "system_state": sys_state,
        "user_profile": profile,
        "payee_rules": payee_rules,
        "capex_items": enriched_capex_items,
        "capex_sinking_fund": sf_summary,
        "portfolios": portfolios_list,
        "account_registers": {
            "accounts": accounts,
            "transactions": transactions,
            "transactions_omitted": not include_transactions_preview,
            "payee_rules": payee_rules,
            "payee_suggestions": payee_suggestions,
            "due_capex_items": sf_summary["due_capex_items"],
            "total_transaction_count": sum(int(a["transaction_count"]) for a in accounts),
        },
        "net_worth_buckets": buckets,
        "cash_flow_run_rate": cash_flow,
    }


def _enrich_capex_items_with_run_rate(
    sf_items: List[Dict[str, Any]],
    capex_breakdown: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Merges `annual_amortized_cost` and `is_active_amortization` from `capex_breakdown` onto `sf_items`."""
    amort_by_id = {
        item_b["id"]: item_b
        for item_b in capex_breakdown
        if item_b.get("id") is not None
    }
    return [
        {
            **it,
            "annual_amortized_cost": float(
                (amort_by_id.get(it.get("id")) or {}).get("annual_amortized_cost", 0.0)
            ),
            "is_active_amortization": bool(
                (amort_by_id.get(it.get("id")) or {}).get("is_active_amortization", False)
            ),
        }
        for it in sf_items
    ]


def _resolve_cache_db_path(db_path: Optional[Union[str, Path]]) -> Path:
    return Path(db_path) if db_path is not None else get_default_db_path()


def _shm_header_sig(path: Path) -> bytes:
    try:
        with open(path, "rb") as f:
            return f.read(48)
    except OSError:
        return b""


def _dashboard_session_temporal_key(
    now_utc: Optional[datetime] = None,
    *,
    db_path: Optional[Union[str, Path]] = None,
) -> Tuple[str, str, str, str, str, bool, bool, bool, bool]:
    eff_now = now_utc if now_utc is not None else datetime.now(timezone.utc)
    if eff_now.tzinfo is None or eff_now.utcoffset() is None:
        eff_now = eff_now.replace(tzinfo=timezone.utc)
    user_tz = get_active_user_timezone(db_path=db_path)
    display_info = get_nyse_display_session_info(eff_now)
    return (
        user_tz,
        user_today(user_tz, eff_now).isoformat(),
        eastern_today(eff_now).isoformat(),
        get_latest_settled_trading_date(eff_now).isoformat(),
        str(display_info["active_display_session_iso"]),
        bool(display_info["is_open_or_settling"]),
        bool(display_info["is_settling_window"]),
        bool(display_info["is_open_session"]),
        bool(display_info["is_trading_day"] and eff_now.astimezone(NYSE_TZ).time() >= time(8, 45)),
    )


def _dashboard_payload_cache_key(
    resolved_db: Path,
    sys_state: Dict[str, Any],
    overrides_sig: Tuple[Tuple[str, Any], ...] = (),
    now_utc: Optional[datetime] = None,
    *,
    include_projections: bool = True,
) -> Tuple[Any, ...]:
    try:
        real_db_str = str(resolved_db.resolve())
    except OSError:
        real_db_str = str(resolved_db)
    data_dir = get_default_data_dir()
    return (
        real_db_str,
        int(sys_state["state_revision"]),
        sys_state.get("last_market_poll_at"),
        sys_state.get("last_projection_poll_at"),
        file_stat_sig(Path(real_db_str)),
        file_stat_sig(Path(f"{real_db_str}-wal")),
        _shm_header_sig(Path(f"{real_db_str}-shm")),
        file_stat_sig(data_dir / SECRETS_FILENAME),
        file_stat_sig(get_runtime_ticker_metadata_path()),
        os.environ.get("EBENEZER_OFFLINE_MARKET_DATA", ""),
        os.environ.get("EBENEZER_OFFLINE_EOD_PATH", ""),
        *_dashboard_session_temporal_key(now_utc, db_path=resolved_db),
        overrides_sig,
        bool(include_projections),
    )


def _sleeve_signature(
    sleeves_seq: Optional[List[Dict[str, Any]]],
) -> List[Tuple[str, float, str, str]]:
    return [
        (
            str(s["ticker"]).strip().upper(),
            round(float(s["target_weight_pct"]), 2),
            str(s.get("trend_rule", "none")).strip(),
            str(s.get("defensive_ticker") or "CASH").strip().upper() or "CASH",
        )
        for s in (sleeves_seq or [])
        if float(s.get("target_weight_pct", 0.0)) > 0.0
    ]


def build_complete_dashboard_payload(
    db_path: Optional[Union[str, Path]] = None,
    profile_overrides: Optional[Dict[str, Any]] = None,
    *,
    in_memory_profile_updates: Optional[Dict[str, Any]] = None,
    ephemeral_capex_items: Optional[List[Dict[str, Any]]] = None,
    in_memory_portfolio_sleeves: Optional[Mapping[str, Sequence[Mapping[str, Any]]]] = None,
    capex_items_override: Optional[List[Dict[str, Any]]] = None,
    abort_on_revision_change: bool = False,
    now_utc: Optional[datetime] = None,
    include_projections: bool = True,
) -> Dict[str, Any]:
    """
    Computes and assembles all 9 canonical widgets, user profile, target portfolio strategy,
    and freshness timestamps.

    Optional `profile_overrides` (`optimization_goal`, `retirement_return_basis`, `return_haircut`),
    `in_memory_profile_updates`, and `ephemeral_capex_items` evaluate projections in memory without
    modifying SQLite or `payload['user_profile']`.
    Uses a bounded thread-safe in-memory cache keyed on the resolved SQLite path,
    `state_revision`, polling timestamps, on-disk `.db`/`-wal`/`-shm` coherence signatures,
    offline market-data mode, household `user_today` and NYSE `eastern_today` dates,
    and normalized `profile_overrides`,
    plus single-flight request deduplication and cooperative revision-change aborts for idle
    background pre-warms.
    """
    clean_overrides = _normalize_dashboard_profile_overrides(profile_overrides)
    has_ephemeral_what_if = bool(in_memory_profile_updates or ephemeral_capex_items or in_memory_portfolio_sleeves or capex_items_override is not None)
    overrides_sig = tuple(sorted(clean_overrides.items()))
    resolved_db = _resolve_cache_db_path(db_path)

    inflight_key: Optional[Tuple[Any, ...]] = None
    own_slot: Optional[Dict[str, Any]] = None
    rev_before: Optional[int] = None
    if not has_ephemeral_what_if and resolved_db.is_file():
        pre_sys_state = get_system_state(db_path=db_path)
        rev_before = int(pre_sys_state["state_revision"])
        full_pre_key = _dashboard_payload_cache_key(
            resolved_db,
            pre_sys_state,
            overrides_sig,
            now_utc=now_utc,
            include_projections=True,
        )
        pre_key = (
            full_pre_key
            if include_projections
            else _dashboard_payload_cache_key(
                resolved_db,
                pre_sys_state,
                overrides_sig,
                now_utc=now_utc,
                include_projections=False,
            )
        )
        with _DASHBOARD_PAYLOAD_CACHE_LOCK:
            cached_json = _DASHBOARD_PAYLOAD_CACHE.get(full_pre_key)
            if cached_json is not None:
                _DASHBOARD_PAYLOAD_CACHE.move_to_end(full_pre_key)
            elif not include_projections:
                cached_json = _DASHBOARD_PAYLOAD_CACHE.get(pre_key)
                if cached_json is not None:
                    _DASHBOARD_PAYLOAD_CACHE.move_to_end(pre_key)
        if cached_json is not None:
            return json.loads(cached_json)

        try:
            real_db_str = str(resolved_db.resolve())
        except OSError:
            real_db_str = str(resolved_db)
        inflight_key = (
            real_db_str,
            rev_before,
            pre_sys_state.get("last_market_poll_at"),
            pre_sys_state.get("last_projection_poll_at"),
            *_dashboard_session_temporal_key(now_utc, db_path=resolved_db),
            overrides_sig,
            bool(include_projections),
        )
        wait_slot: Optional[Dict[str, Any]] = None
        with _DASHBOARD_INFLIGHT_LOCK:
            existing_slot = _DASHBOARD_INFLIGHT.get(inflight_key)
            if existing_slot is not None:
                if not abort_on_revision_change:
                    existing_slot["has_foreground_waiter"] = True
                wait_slot = existing_slot
            else:
                own_slot = {
                    "event": threading.Event(),
                    "json": None,
                    "error": None,
                    "has_foreground_waiter": not abort_on_revision_change,
                }
                _DASHBOARD_INFLIGHT[inflight_key] = own_slot

        if wait_slot is not None:
            wait_slot["event"].wait()
            if wait_slot["json"] is not None:
                parsed_wait = json.loads(wait_slot["json"])
                if not abort_on_revision_change:
                    live_rev_now = int(get_system_state(db_path=db_path)["state_revision"])
                    built_rev = int(
                        (parsed_wait.get("system_state") or {}).get("state_revision", live_rev_now)
                    )
                    if built_rev != live_rev_now:
                        return _build_uncached_dashboard_payload(
                            db_path=db_path,
                            clean_overrides=clean_overrides,
                            has_ephemeral_what_if=has_ephemeral_what_if,
                            overrides_sig=overrides_sig,
                            resolved_db=resolved_db,
                            in_memory_profile_updates=in_memory_profile_updates,
                            ephemeral_capex_items=ephemeral_capex_items,
                            in_memory_portfolio_sleeves=in_memory_portfolio_sleeves,
                            capex_items_override=capex_items_override,
                            check_superseded=None,
                            emit_progress=True,
                            now_utc=now_utc,
                            include_projections=bool(include_projections),
                        )
                return parsed_wait
            err = wait_slot["error"]
            if err is not None:
                if isinstance(err, DashboardPrewarmSupersededError) and not abort_on_revision_change:
                    pass
                else:
                    raise err

    def _check_superseded(expected_rev: int) -> None:
        if not abort_on_revision_change:
            return
        if own_slot is not None and own_slot.get("has_foreground_waiter"):
            return
        cur_st = get_system_state(db_path=db_path)
        if int(cur_st["state_revision"]) != expected_rev:
            raise DashboardPrewarmSupersededError("Dashboard prewarm superseded by newer state_revision.")

    emit_progress = not abort_on_revision_change
    is_explicit_high = clean_overrides.get(DecumulationKeys.DP_PRECISION) == DP_PRECISION_HIGH
    scope_ctx = (
        progress_scope(
            "tax_projection" if is_explicit_high else "dashboard_ledgers",
            (
                "Refining multi-year tax & healthcare plan…"
                if is_explicit_high
                else "Computing account ledgers & net worth history…"
            ),
            current=1,
            total=4,
            cancellable=is_explicit_high,
        )
        if emit_progress
        else nullcontext()
    )
    try:
        with scope_ctx:
            result = _build_uncached_dashboard_payload(
                db_path=db_path,
                clean_overrides=clean_overrides,
                has_ephemeral_what_if=has_ephemeral_what_if,
                overrides_sig=overrides_sig,
                resolved_db=resolved_db,
                in_memory_profile_updates=in_memory_profile_updates,
                ephemeral_capex_items=ephemeral_capex_items,
                in_memory_portfolio_sleeves=in_memory_portfolio_sleeves,
                capex_items_override=capex_items_override,
                check_superseded=_check_superseded,
                emit_progress=emit_progress,
                now_utc=now_utc,
                include_projections=bool(include_projections),
            )
            if not has_ephemeral_what_if and resolved_db.is_file() and rev_before is not None:
                rev_after = int(get_system_state(db_path=db_path)["state_revision"])
                res_rev = int((result.get("system_state") or {}).get("state_revision", rev_after))
                if rev_after != rev_before or res_rev != rev_after:
                    has_fg = (not abort_on_revision_change) or bool(
                        own_slot is not None and own_slot.get("has_foreground_waiter")
                    )
                    if not has_fg:
                        raise DashboardPrewarmSupersededError(
                            "Dashboard prewarm superseded by newer state_revision."
                        )
                    result = _build_uncached_dashboard_payload(
                        db_path=db_path,
                        clean_overrides=clean_overrides,
                        has_ephemeral_what_if=has_ephemeral_what_if,
                        overrides_sig=overrides_sig,
                        resolved_db=resolved_db,
                        in_memory_profile_updates=in_memory_profile_updates,
                        ephemeral_capex_items=ephemeral_capex_items,
                        in_memory_portfolio_sleeves=in_memory_portfolio_sleeves,
                        capex_items_override=capex_items_override,
                        check_superseded=None,
                        emit_progress=emit_progress,
                        now_utc=now_utc,
                        include_projections=bool(include_projections),
                    )
        if own_slot is not None:
            own_slot["json"] = json.dumps(result)
        return result
    except BaseException as exc:
        if own_slot is not None:
            own_slot["error"] = exc
        raise
    finally:
        if own_slot is not None and inflight_key is not None:
            with _DASHBOARD_INFLIGHT_LOCK:
                if _DASHBOARD_INFLIGHT.get(inflight_key) is own_slot:
                    _DASHBOARD_INFLIGHT.pop(inflight_key, None)
            own_slot["event"].set()


def _build_uncached_dashboard_payload(
    *,
    db_path: Optional[Union[str, Path]],
    clean_overrides: Dict[str, Any],
    has_ephemeral_what_if: bool,
    overrides_sig: Tuple[Tuple[str, Any], ...],
    resolved_db: Path,
    in_memory_profile_updates: Optional[Dict[str, Any]],
    ephemeral_capex_items: Optional[List[Dict[str, Any]]],
    in_memory_portfolio_sleeves: Optional[Mapping[str, Sequence[Mapping[str, Any]]]] = None,
    capex_items_override: Optional[List[Dict[str, Any]]] = None,
    check_superseded: Optional[Callable[[int], None]] = None,
    emit_progress: bool = True,
    now_utc: Optional[datetime] = None,
    include_projections: bool = True,
) -> Dict[str, Any]:
    if not is_mcp_readonly_mode():
        seed_offline_market_data_if_available(db_path=db_path)
    # Intentional simplification (<1% impact): sub-builders inside a single uncached
    # build read `user_today()` / `eastern_today()` directly without threading `now_utc` into pure
    # finance/portfolio engines; `_dashboard_session_temporal_key` invalidates the
    # RAM cache and `_DASHBOARD_INFLIGHT` slots across midnight/session boundaries.
    start_temporal_sig = _dashboard_session_temporal_key(now_utc, db_path=db_path)
    sys_state = get_system_state(db_path=db_path)
    start_rev = int(sys_state["state_revision"])
    start_rev_sig = (
        start_rev,
        sys_state.get("last_market_poll_at"),
        sys_state.get("last_projection_poll_at"),
    )
    now_kw: Dict[str, Any] = {"now_utc": now_utc} if now_utc is not None else {}
    profile = get_user_profile(db_path=db_path, **now_kw)
    effective_profile: Dict[str, Any] = {
        **profile,
        **clean_overrides,
        **(in_memory_profile_updates or {}),
    }
    ledger = compute_account_ledgers(db_path=db_path, **now_kw)
    accounts = list_accounts(db_path=db_path, ledger=ledger)
    transactions = list_transactions(limit=8000, per_account_limit=500, db_path=db_path, ledger=ledger)
    payee_rules = list_payee_rules(db_path=db_path)
    payee_suggestions = list_payee_autocomplete_suggestions(limit=200, db_path=db_path)
    capex_items = list_capex_items(
        db_path=db_path,
        as_of_date=str(ledger.get("as_of_date") or "")[:10] or None,
    )
    effective_capex_items: List[Dict[str, Any]] = (
        list(capex_items_override)
        if capex_items_override is not None
        else [*capex_items, *(ephemeral_capex_items or [])]
    )
    saved_sleeves = (
        list(in_memory_portfolio_sleeves[PRIMARY_PORTFOLIO_ID])
        if in_memory_portfolio_sleeves is not None and PRIMARY_PORTFOLIO_ID in in_memory_portfolio_sleeves
        else list_portfolio_sleeves(db_path=db_path)
    )
    saved_strategies = list_saved_strategies(db_path=db_path)
    portfolios_list = list_portfolios(db_path=db_path)

    buckets = compute_portfolio_buckets(db_path=db_path, ledger=ledger, profile=profile, **now_kw)
    buckets["accounts_snapshot"] = [
        {
            "id": int(a["id"]),
            "name": str(a["name"]),
            "account_type": str(a["account_type"]),
            "apy_yield": float(a.get("apy_yield", 0.0) or 0.0),
            "cash_balance": float(a.get("cash_balance", 0.0) or 0.0),
            "total_balance": float(a.get("total_balance", 0.0) or 0.0),
            "is_closed": bool(a.get("is_closed", False)),
            "is_deductible_mortgage": bool(a.get("is_deductible_mortgage", False)),
            "transaction_count": int(a.get("transaction_count", 0) or 0),
        }
        for a in accounts
    ]
    if check_superseded is not None:
        check_superseded(start_rev)
    buckets["history"] = compute_net_worth_history(db_path=db_path, buckets=buckets, **now_kw)
    user_tz_snap = str(effective_profile.get(DecumulationKeys.USER_TIMEZONE) or "America/New_York")
    ledger_as_of_iso = str(ledger.get("as_of_date") or user_today(user_tz_snap, now_utc).isoformat())[:10]
    cash_flow = compute_register_cash_flow_telemetry(
        db_path=db_path,
        reference_date=ledger_as_of_iso,
        profile=effective_profile,
        buckets=buckets,
        capex_items=effective_capex_items,
    )
    tracked_tickers = parse_tracked_market_tickers(
        profile.get("tracked_market_tickers") or DEFAULT_TRACKED_MARKET_TICKERS,
        strict=False,
    ) or parse_tracked_market_tickers(DEFAULT_TRACKED_MARKET_TICKERS, strict=False)
    market_strip = get_market_strip_quotes(tracked_tickers, db_path=db_path, **now_kw)
    display_info_now = get_nyse_display_session_info(now_utc)
    intraday_cadence = str(
        profile.get("intraday_poll_interval") or DEFAULT_INTRADAY_POLL_INTERVAL
    ).strip()
    if display_info_now["is_open_or_settling"]:
        if intraday_cadence in ("15m", "1h") and not is_offline_market_mode():
            active_sess_iso = str(display_info_now["active_display_session_iso"])
            warmup_syms: List[str] = list(tracked_tickers)
            for pos_item in ledger.get("positions", []):
                if pos_item.get("is_closed"):
                    continue
                pos_sym = str(pos_item.get("ticker") or "").strip().upper()
                if pos_sym and pos_sym != "CASH" and pos_sym not in warmup_syms:
                    warmup_syms.append(pos_sym)
            if not is_mcp_readonly_mode():
                schedule_intraday_session_warmup(
                    [(sym, active_sess_iso) for sym in warmup_syms],
                    db_path=db_path,
                    max_age_seconds=INTRADAY_POLL_INTERVALS.get(intraday_cadence),
                    intraday_poll_interval=intraday_cadence,
                )
    else:
        fresh_strip_targets = [
            (str(q["ticker"]), str(q["as_of_date"]))
            for q in market_strip
            if q.get("change_dollars") is not None
            and q.get("as_of_date")
            and q.get("sparkline_source") != "intraday_5m"
        ]
        if fresh_strip_targets:
            intraday_map = fetch_intraday_session_sparklines(
                fresh_strip_targets,
                db_path=db_path,
                allow_network=False,
            )
            if intraday_map:
                market_strip = get_market_strip_quotes(
                    tracked_tickers,
                    db_path=db_path,
                    intraday_by_ticker=intraday_map,
                    **now_kw,
                )
            if len(intraday_map) < len(fresh_strip_targets) and not is_mcp_readonly_mode():
                schedule_intraday_session_warmup(
                    fresh_strip_targets,
                    db_path=db_path,
                    intraday_poll_interval=intraday_cadence,
                )
    sf_summary = compute_capex_sinking_fund_telemetry(
        capex_items=effective_capex_items,
        accounts=accounts,
        as_of_date=ledger_as_of_iso,
    )
    enriched_capex_items = _enrich_capex_items_with_run_rate(
        sf_summary["items"],
        cash_flow["capex_breakdown"],
    )

    ctx = build_planning_context(profile=effective_profile, buckets=buckets)
    current_year = ctx.current_year
    age = ctx.age
    plan_end_age = ctx.plan_end_age
    spouse_horizon = (
        ((ctx.spouse_plan_end_age or plan_end_age) - ctx.spouse_age + 1)
        if (ctx.has_partner and ctx.spouse_age is not None)
        else 0
    )
    horizon_years = max(10, plan_end_age - age + 1, spouse_horizon)

    lumpy_schedule = build_lumpy_capex_schedule(
        capex_items=effective_capex_items,
        start_year=current_year,
        horizon_years=horizon_years,
        current_age=age,
    )

    effectively_retired = ctx.effectively_retired

    eff_income = float(cash_flow["effective_annual_income"])
    core_spend = float(cash_flow["core_annual_spend"])
    inflow_bk_mc = (
        cash_flow.get("inflow_breakdown")
        if isinstance(cash_flow.get("inflow_breakdown"), dict)
        else {}
    )
    reinvested_yield_mc = max(0.0, float(inflow_bk_mc.get("taxable_yield_income", 0.0) or 0.0))
    ex_yield_inflows_mc = max(0.0, eff_income - reinvested_yield_mc)
    ds_mc = (
        cash_flow.get("debt_service_12m")
        if isinstance(cash_flow.get("debt_service_12m"), dict)
        else {}
    )
    loan_transfers_mc = max(0.0, float(ds_mc.get("committed_loan_transfers_12m", 0.0) or 0.0))
    if effectively_retired:
        ret_mc_profile, _ = resolve_retirement_planning_mode(
            profile=effective_profile,
            buckets=buckets,
            cash_flow=cash_flow,
            accum_real_return=0.0,
            accum_volatility=0.0,
            db_path=db_path,
        )
        ret_mode_mc = normalize_retirement_spend_mode(
            ret_mc_profile.get(DecumulationKeys.RETIREMENT_SPEND_MODE), strict=False
        )
        ret_spend_mc = (
            max(0.0, float(ret_mc_profile.get(DecumulationKeys.PLANNED_RETIREMENT_SPEND, 0.0) or 0.0))
            if ret_mode_mc == RETIREMENT_SPEND_MODE_PLANNED_BUDGET
            else core_spend
        )
        annual_cf_for_mc = -ret_spend_mc
    else:
        annual_cf_for_mc = ex_yield_inflows_mc - (core_spend + loan_transfers_mc)

    effective_sleeves, is_user_defined_strategy = resolve_effective_portfolio_sleeves(
        saved_sleeves=saved_sleeves,
        buckets=buckets,
        default_trend_rule=str(profile.get("trend_rule", "none")),
        db_path=db_path,
    )

    ret_basis_sel = resolve_retirement_return_basis_selection(
        retirement_return_basis=str(effective_profile.get("retirement_return_basis", "auto")),
        effectively_retired=effectively_retired,
        target_sleeves=effective_sleeves,
        saved_strategies=saved_strategies,
        db_path=db_path,
    )
    eff_defensive_sweep = str(
        effective_profile.get("defensive_sweep_ticker") or DEFAULT_DEFENSIVE_SWEEP_TICKER
    )
    extra_strat_tickers = sorted(
        set(
            collect_sleeves_required_eod_tickers(
                effective_sleeves,
                defensive_sweep_ticker=eff_defensive_sweep,
                db_path=db_path,
            )
        )
        | set(
            collect_sleeves_required_eod_tickers(
                ret_basis_sel["chosen_sleeves"],
                defensive_sweep_ticker=eff_defensive_sweep,
                db_path=db_path,
            )
        )
    )
    if extra_strat_tickers and not is_mcp_readonly_mode():
        seed_offline_market_data_if_available(db_path=db_path, extra_tickers=extra_strat_tickers)

    eff_inflation = resolve_clamped_inflation_rate(
        effective_profile.get(DecumulationKeys.INFLATION_RATE)
    )
    return_haircut_str = str(effective_profile.get("return_haircut", "0%"))
    clean_hc_str = return_haircut_str if return_haircut_str in VALID_RETURN_HAIRCUTS else "0%"
    mc_horizon = min(40, horizon_years)

    adv_params = resolve_advanced_simulation_params(effective_profile)
    eff_mc_runs = int(adv_params.get(DecumulationKeys.MC_RUNS, DEFAULT_MC_RUNS))
    eff_slippage_rate = float(adv_params.get(DecumulationKeys.SLIPPAGE_RATE_PCT, DEFAULT_SLIPPAGE_RATE_PCT)) / 100.0
    _, eff_investing_strategies = validate_and_merge_trend_strategies(
        effective_profile.get(DecumulationKeys.TREND_STRATEGY_OVERRIDES), strict=False
    )

    if check_superseded is not None:
        check_superseded(start_rev)
    check_progress_cancelled()
    if emit_progress:
        update_progress(
            "Evaluating portfolio backtests & Monte Carlo cones…",
            current=2,
            total=4,
            phase="portfolio_simulation",
        )
    all_portfolios_res = evaluate_all_portfolios(
        portfolios=portfolios_list,
        buckets=buckets,
        default_trend_rule=str(profile.get("trend_rule", "none")),
        return_haircut_label=return_haircut_str,
        annual_cash_flow=annual_cf_for_mc,
        lumpy_schedule=lumpy_schedule,
        horizon_years=mc_horizon,
        mc_runs=eff_mc_runs,
        inflation_rate=eff_inflation,
        slippage_rate=eff_slippage_rate,
        investing_strategies=eff_investing_strategies,
        defensive_sweep_ticker=eff_defensive_sweep,
        db_path=db_path,
        as_of_date=ledger_as_of_iso,
        now_utc=now_utc,
        in_memory_portfolio_sleeves=in_memory_portfolio_sleeves,
    )
    portfolio_comparison = all_portfolios_res["primary_evaluation"]
    portfolios_comparison: List[Dict[str, Any]] = all_portfolios_res["portfolios_comparison"]
    portfolios_data: Dict[str, Dict[str, Any]] = all_portfolios_res["portfolios_data"]

    mkt_as_of = sys_state["last_market_poll_at"]
    proj_as_of = sys_state["last_projection_poll_at"]
    market_price_freshness = compute_market_price_freshness(
        db_path=db_path,
        sys_state=sys_state,
        profile=profile,
        **now_kw,
    )
    valid_eod_syms = get_valid_eod_tickers_set(db_path=db_path)
    missing_plan_syms = sorted(set(extra_strat_tickers) - valid_eod_syms)
    needs_initial_eod_sync = (
        bool(market_price_freshness.get("requires_initial_eod_sync"))
        or bool(all_portfolios_res.get("requires_initial_eod_sync"))
        or bool(missing_plan_syms)
    )
    if needs_initial_eod_sync and not market_price_freshness.get("requires_initial_eod_sync"):
        market_price_freshness = {
            **market_price_freshness,
            "requires_initial_eod_sync": True,
            "is_stale": True,
            "status_state": "stale",
            "status_badge_label": "Initial sync needed",
            "status_detail": (
                "Download closing market prices to evaluate historical returns, volatility, "
                "and retirement projections."
            ),
        }

    if needs_initial_eod_sync:
        stage_info_cold = detect_life_stage(
            age=age,
            retirement_age=ctx.retirement_age,
            is_retired=ctx.is_retired,
            stage_override=int(effective_profile.get("stage_override") or 0),
            has_partner=ctx.has_partner,
            spouse_age=ctx.spouse_age,
            spouse_retirement_age=ctx.spouse_retirement_age,
            spouse_is_retired=ctx.spouse_is_retired,
            birth_year=ctx.birth_year,
            spouse_birth_year=ctx.spouse_birth_year,
            last_seen_auto_stage=effective_profile.get("last_seen_auto_stage"),
            user_timezone=user_tz_snap,
        )
        ds_cold = (
            cash_flow.get("debt_service_12m")
            if isinstance(cash_flow.get("debt_service_12m"), dict)
            else {}
        )
        resolved_liab_summary = None
        if (
            float(buckets.get("liability_bal", 0.0) or 0.0) < -0.005
            or ds_cold.get("missing_loan_account_prompt") is not None
        ):
            yrs_to_ret_cold = max(
                1, int(stage_info_cold["years_to_retirement"]) or max(1, ctx.retirement_age - age)
            )
            plan_cold, _, _ = resolve_household_liability_payoff_plan(
                accounts=list(buckets.get("accounts_snapshot") or []),
                cash_flow=cash_flow,
                start_year=current_year,
                horizon_years=45,
                inflation_rate=max(0.0, eff_inflation),
                base_core_spend=core_spend,
                retirement_year_offset=(
                    0 if bool(stage_info_cold.get("is_retired_plan")) else yrs_to_ret_cold
                ),
                subtract_temp_interest_when_starting_estimates=True,
                filing_status=ctx.filing_status,
            )
            resolved_liab_summary = plan_cold.to_summary_dict()

        buckets["liability_summary"] = resolved_liab_summary
        cash_flow["liability_summary"] = resolved_liab_summary

        accum_badge = {
            "requires_initial_eod_sync": True,
            "basis_id": "target_strategy",
            "resolved_basis_id": "target_strategy",
            "basis_label": (
                "Target Portfolio Strategy"
                if effective_sleeves
                else "No Target Sleeves Configured"
            ),
            "is_unfunded": not bool(effective_sleeves),
            "window_label": "Closing prices not yet downloaded",
            "start_date": "",
            "end_date": "",
            "sample_years": 0.0,
            "limiting_ticker": "UNSYNCED",
            "historical_cagr_pct": None,
            "historical_volatility_sigma_pct": None,
            "applied_return_haircut_label": clean_hc_str,
            "applied_return_haircut_mode": "none",
            "applied_return_haircut_display": "0% (historical avg)",
            "applied_return_haircut_pct": None,
            "effective_projection_cagr_pct": None,
            "effective_real_return_pct": None,
            "raw_historical_cagr_dec": None,
            "raw_volatility_dec": None,
            "raw_return_haircut_delta_dec": None,
            "raw_effective_nominal_cagr_dec": None,
            "raw_effective_real_return_dec": None,
            "trend_rule": (
                summarize_portfolio_rule_label(effective_sleeves)
                if effective_sleeves
                else "Not Configured"
            ),
            "defensive_sweep_ticker": eff_defensive_sweep,
            "allocation": compute_sleeves_asset_allocation(effective_sleeves),
            "sleeves": effective_sleeves,
        }
        ret_chosen_sleeves = ret_basis_sel["chosen_sleeves"]
        retirement_badge = {
            "requires_initial_eod_sync": True,
            "basis_id": ret_basis_sel["basis_id"],
            "resolved_basis_id": ret_basis_sel["resolved_basis_id"],
            "basis_label": ret_basis_sel["basis_label"],
            "is_auto": ret_basis_sel["is_auto"],
            "used_deleted_saved_fallback": ret_basis_sel["used_deleted_saved_fallback"],
            "is_unfunded": not bool(ret_chosen_sleeves),
            "defensive_sweep_ticker": eff_defensive_sweep,
            "window_label": "Closing prices not yet downloaded",
            "start_date": "",
            "end_date": "",
            "sample_years": 0.0,
            "limiting_ticker": "UNSYNCED",
            "historical_cagr_pct": None,
            "historical_volatility_sigma_pct": None,
            "applied_return_haircut_label": clean_hc_str,
            "applied_return_haircut_mode": "none",
            "applied_return_haircut_display": "0% (historical avg)",
            "applied_return_haircut_pct": None,
            "effective_projection_cagr_pct": None,
            "effective_real_return_pct": None,
            "raw_historical_cagr_dec": None,
            "raw_volatility_dec": None,
            "raw_return_haircut_delta_dec": None,
            "raw_effective_nominal_cagr_dec": None,
            "raw_effective_real_return_dec": None,
            "trend_rule": (
                summarize_portfolio_rule_label(ret_chosen_sleeves)
                if ret_chosen_sleeves
                else "Not Configured"
            ),
            "allocation": compute_sleeves_asset_allocation(ret_chosen_sleeves),
            "sleeves": ret_chosen_sleeves,
            "options": ret_basis_sel["options"],
        }
        plan_assumptions_dict = None
        empty_cone_cold = {
            "requires_initial_eod_sync": True,
            "years": [],
            "p10": [],
            "p25": [],
            "p50": [],
            "p75": [],
            "p90": [],
        }
        hh_mc_actual = dict(empty_cone_cold)
        hh_mc_classic = dict(empty_cone_cold)
        raw_cold_mode = normalize_retirement_planning_mode(
            effective_profile.get(DecumulationKeys.RETIREMENT_PLANNING_MODE), strict=False
        )
        solved_retirement_plan = {
            "mode": (
                RETIREMENT_PLANNING_MODE_FIXED_BOTH
                if (effectively_retired and raw_cold_mode == RETIREMENT_PLANNING_MODE_SOLVE_AGE)
                else raw_cold_mode
            ),
            "active": False,
            "effectively_retired": bool(effectively_retired),
        }
        decumulation = {
            "requires_initial_eod_sync": True,
            "solved_retirement_plan": solved_retirement_plan,
            "two_person_context": {
                "has_partner": bool(ctx.has_partner),
                "filing_status": ctx.filing_status,
            },
            "inflation_rate": eff_inflation,
            "trajectory": [],
            "naive_trajectory": [],
            "nominal_trajectory": [],
            "nominal_naive_trajectory": [],
            "retirement_wealth_cone": dict(empty_cone_cold),
            "nominal_retirement_wealth_cone": dict(empty_cone_cold),
            "naive_retirement_wealth_cone": dict(empty_cone_cold),
            "nominal_naive_retirement_wealth_cone": dict(empty_cone_cold),
            "summary": {"requires_initial_eod_sync": True},
            "nominal_summary": {"requires_initial_eod_sync": True},
            "sorr_scenarios": {"scenarios": []},
            "nominal_sorr_scenarios": {"scenarios": []},
            "beneficiary_account_schedules": [],
            "nominal_beneficiary_account_schedules": [],
            "liability_summary": resolved_liab_summary,
            "sample_basis_badge": retirement_badge,
            "accumulation_basis_badge": accum_badge,
            "plan_assumptions": None,
            "tax_assumptions": get_tax_assumptions_reference(),
            DecumulationKeys.DP_PRECISION: DP_PRECISION_NOT_APPLICABLE,
            DecumulationKeys.DP_CAN_REFINE: False,
        }
        lifecycle = {
            "requires_initial_eod_sync": True,
            "solved_retirement_plan": solved_retirement_plan,
            "stage_detection": stage_info_cold,
            "active_stage": int(stage_info_cold["active_stage"]),
            "active_stage_telemetry": {},
            "beneficiary_rmd_summary": None,
            "ytd_tax_action_tracker": {"year": int(current_year), "visible": False, "items": [], "warnings": []},
            "accumulation_calculators": None,
            "retirement_provenance": None,
            "liability_summary": resolved_liab_summary,
            "all_stages": {},
            "stage_catalog": list(STAGE_METADATA.values()),
            "sample_basis_badge": retirement_badge,
            "accumulation_basis_badge": accum_badge,
            "plan_assumptions": None,
        }
    else:
        sleeves_match_primary = (
            portfolio_comparison is not None
            and _sleeve_signature(effective_sleeves)
            == _sleeve_signature(portfolio_comparison.get("target_sleeves"))
        )
        if sleeves_match_primary:
            accum_badge = portfolio_comparison["sample_basis_badge"]
        else:
            hh_target_basis = evaluate_retirement_return_basis(
                retirement_return_basis="target_strategy",
                effectively_retired=effectively_retired,
                target_sleeves=effective_sleeves,
                saved_strategies=saved_strategies,
                return_haircut_label=return_haircut_str,
                inflation_rate=eff_inflation,
                slippage_rate=eff_slippage_rate,
                investing_strategies=eff_investing_strategies,
                defensive_sweep_ticker=eff_defensive_sweep,
                db_path=db_path,
                target_sample_badge=None,
            )
            accum_badge = {k: v for k, v in hh_target_basis.items() if k != "options"}

        retirement_badge = evaluate_retirement_return_basis(
            retirement_return_basis=str(effective_profile.get("retirement_return_basis", "auto")),
            effectively_retired=effectively_retired,
            target_sleeves=effective_sleeves,
            saved_strategies=saved_strategies,
            return_haircut_label=return_haircut_str,
            inflation_rate=eff_inflation,
            slippage_rate=eff_slippage_rate,
            investing_strategies=eff_investing_strategies,
            defensive_sweep_ticker=eff_defensive_sweep,
            db_path=db_path,
            target_sample_badge=accum_badge if sleeves_match_primary else None,
        )

        plan_assumptions = build_plan_assumptions(
            profile=effective_profile,
            working_badge=accum_badge,
            retirement_badge=retirement_badge,
            working_is_configured=bool(effective_sleeves),
            retirement_is_configured=bool(retirement_badge.get("is_configured", True)),
            db_path=db_path,
        )
        plan_assumptions_dict = plan_assumptions.to_provenance_dict()

        accum_nom_cagr = plan_assumptions.working_basis.effective_nominal_cagr_dec
        accum_real_return = plan_assumptions.working_basis.effective_real_return_dec
        accum_volatility = plan_assumptions.working_basis.historical_volatility_dec

        household_mc_init = max(0.0, float(buckets["liquid_net_worth"]))
        primary_p_bucket = (buckets.get("by_portfolio") or {}).get(PRIMARY_PORTFOLIO_ID) or {}
        primary_mc_init = max(0.0, float(primary_p_bucket.get("liquid_balance", 0.0)))
        if abs(household_mc_init - primary_mc_init) > 1e-6 or not sleeves_match_primary:
            hh_lumpy_flows = np.zeros(mc_horizon, dtype=float)
            if lumpy_schedule:
                for idx_l in range(min(mc_horizon, len(lumpy_schedule))):
                    hh_lumpy_flows[idx_l] = float(
                        lumpy_schedule[idx_l].get(DecumulationKeys.NET_CASH_FLOW, 0.0)
                    ) - float(lumpy_schedule[idx_l].get(DecumulationKeys.ONGOING_SPEND_DELTA, 0.0))
            hh_mc_actual = run_historical_monte_carlo_cones(
                initial_balance=household_mc_init,
                cagr_decimal=accum_nom_cagr,
                sigma_decimal=accum_volatility,
                annual_cash_flow=annual_cf_for_mc,
                lumpy_flows=hh_lumpy_flows,
                horizon_years=mc_horizon,
                runs=plan_assumptions.mc_runs,
                seed=plan_assumptions.mc_seed,
            )
            classic_basis = (
                retirement_badge
                if retirement_badge.get("resolved_basis_id") == "classic_60_40"
                else evaluate_retirement_return_basis(
                    retirement_return_basis="classic_60_40",
                    effectively_retired=effectively_retired,
                    target_sleeves=effective_sleeves,
                    saved_strategies=saved_strategies,
                    return_haircut_label=return_haircut_str,
                    inflation_rate=eff_inflation,
                    slippage_rate=eff_slippage_rate,
                    investing_strategies=eff_investing_strategies,
                    db_path=db_path,
                    target_sample_badge=None,
                )
            )
            hh_mc_classic = run_historical_monte_carlo_cones(
                initial_balance=household_mc_init,
                cagr_decimal=float(classic_basis["raw_effective_nominal_cagr_dec"]),
                sigma_decimal=float(classic_basis["raw_volatility_dec"]),
                annual_cash_flow=annual_cf_for_mc,
                lumpy_flows=hh_lumpy_flows,
                horizon_years=mc_horizon,
                runs=plan_assumptions.mc_runs,
                seed=plan_assumptions.mc_seed,
            )
        else:
            hh_mc_actual = portfolio_comparison["monte_carlo_actual"]
            hh_mc_classic = portfolio_comparison["monte_carlo_classic_60_40"]

        ret_real_return = plan_assumptions.retirement_basis.effective_real_return_dec
        ret_volatility = plan_assumptions.retirement_basis.historical_volatility_dec
        ret_alloc = retirement_badge.get("allocation")
        if ret_alloc and sum(float(v) for v in ret_alloc.values()) <= 0.0:
            ret_alloc = None

        if check_superseded is not None:
            check_superseded(start_rev)
        check_progress_cancelled()
        cancel_cb = (lambda: check_superseded(start_rev)) if check_superseded is not None else None
        if not include_projections:
            with cancellation_scope(cancel_cb, emit_dp_progress=False):
                resolved_profile, solved_retirement_plan = resolve_retirement_planning_mode(
                    profile=effective_profile,
                    buckets=buckets,
                    cash_flow=cash_flow,
                    accum_real_return=accum_real_return,
                    accum_volatility=accum_volatility,
                    retirement_real_return=ret_real_return,
                    retirement_volatility=ret_volatility,
                    mc_runs=plan_assumptions.mc_runs,
                    db_path=db_path,
                )
            prep_ctx = prepare_lifecycle_context(
                profile={
                    **resolved_profile,
                    DecumulationKeys.INFLATION_RATE: eff_inflation,
                    DecumulationKeys.DO_CONVERSIONS: plan_assumptions.do_conversions,
                },
                buckets=buckets,
                base_annual_spend=core_spend,
                capex_schedule=lumpy_schedule,
                real_return=ret_real_return,
                working_real_return=accum_real_return,
                db_path=db_path,
                cash_flow=cash_flow,
                retirement_allocation=dict(plan_assumptions.retirement_basis.allocation),
                working_allocation=dict(plan_assumptions.working_basis.allocation),
                working_equity_dividend_yield=plan_assumptions.working_basis.equity_dividend_yield_dec,
                retirement_equity_dividend_yield=plan_assumptions.retirement_basis.equity_dividend_yield_dec,
            )
            resolved_liab_summary = prep_ctx.liab_plan.to_summary_dict()
            buckets["liability_summary"] = resolved_liab_summary
            cash_flow["liability_summary"] = resolved_liab_summary
            stage_info_def = resolve_plan_stage_detection(
                profile=resolved_profile,
                buckets=buckets,
                solved_retirement_plan=solved_retirement_plan,
            )
            ben_sched_stubs = [
                {
                    "account_id": int(s.account_id),
                    "name": str(s.name),
                    "ytd_rmd_withdrawn": round(float(s.ytd_rmd_withdrawn), 2),
                    "eligible_ytd_qcd_distributed": round(
                        float(s.eligible_ytd_qcd_distributed), 2
                    ),
                    "current_year_mandatory_rmd": 0.0,
                    "rows": [],
                }
                for s in prep_ctx.ben_specs
            ]
            empty_cone_def = {
                "years": [],
                "p10": [],
                "p25": [],
                "p50": [],
                "p75": [],
                "p90": [],
            }
            decumulation = {
                "projections_deferred": True,
                "requires_initial_eod_sync": False,
                "solved_retirement_plan": solved_retirement_plan,
                "two_person_context": {
                    "has_partner": bool(prep_ctx.has_partner),
                    "filing_status": prep_ctx.norm_fs,
                },
                "inflation_rate": eff_inflation,
                "trajectory": [],
                "naive_trajectory": [],
                "nominal_trajectory": [],
                "nominal_naive_trajectory": [],
                "retirement_wealth_cone": dict(empty_cone_def),
                "nominal_retirement_wealth_cone": dict(empty_cone_def),
                "naive_retirement_wealth_cone": dict(empty_cone_def),
                "nominal_naive_retirement_wealth_cone": dict(empty_cone_def),
                "summary": {},
                "nominal_summary": {},
                "sorr_scenarios": {"scenarios": []},
                "nominal_sorr_scenarios": {"scenarios": []},
                "beneficiary_account_schedules": ben_sched_stubs,
                "nominal_beneficiary_account_schedules": [dict(b) for b in ben_sched_stubs],
                "liability_summary": resolved_liab_summary,
                "sample_basis_badge": retirement_badge,
                "accumulation_basis_badge": accum_badge,
                "plan_assumptions": plan_assumptions_dict,
                "tax_assumptions": get_tax_assumptions_reference(),
                DecumulationKeys.DP_PRECISION: DP_PRECISION_NOT_APPLICABLE,
                DecumulationKeys.DP_CAN_REFINE: False,
            }
            lifecycle = {
                "projections_deferred": True,
                "requires_initial_eod_sync": False,
                "solved_retirement_plan": solved_retirement_plan,
                "stage_detection": stage_info_def,
                "active_stage": int(stage_info_def["active_stage"]),
                "active_stage_telemetry": {},
                "beneficiary_rmd_summary": None,
                "ytd_tax_action_tracker": {
                    "year": int(prep_ctx.current_year),
                    "visible": False,
                    "items": [],
                    "warnings": [],
                },
                "accumulation_calculators": None,
                "retirement_provenance": None,
                "liability_summary": resolved_liab_summary,
                "all_stages": {},
                "stage_catalog": list(STAGE_METADATA.values()),
                "sample_basis_badge": retirement_badge,
                "accumulation_basis_badge": accum_badge,
                "plan_assumptions": plan_assumptions_dict,
            }
        else:
            if emit_progress:
                update_progress(
                    "Solving multi-year tax & withdrawal projections…",
                    current=3,
                    total=4,
                    phase="tax_projection",
                )
            is_explicit_high = clean_overrides.get(DecumulationKeys.DP_PRECISION) == DP_PRECISION_HIGH
            with cancellation_scope(
                cancel_cb,
                emit_dp_progress=bool(is_explicit_high and emit_progress),
            ):
                resolved_profile, solved_retirement_plan = resolve_retirement_planning_mode(
                    profile=effective_profile,
                    buckets=buckets,
                    cash_flow=cash_flow,
                    accum_real_return=accum_real_return,
                    accum_volatility=accum_volatility,
                    retirement_real_return=ret_real_return,
                    retirement_volatility=ret_volatility,
                    mc_runs=plan_assumptions.mc_runs,
                    db_path=db_path,
                )
                check_progress_cancelled()
                # Pass un-amortized core_annual_spend so lumpy_schedule big purchases are never double-counted
                decumulation = simulate_retirement_decumulation(
                    profile=resolved_profile,
                    buckets=buckets,
                    base_annual_spend=core_spend,
                    capex_schedule=lumpy_schedule,
                    real_return=ret_real_return,
                    volatility=ret_volatility,
                    enable_roth_conversions=plan_assumptions.do_conversions,
                    mc_runs=plan_assumptions.mc_runs,
                    working_real_return=accum_real_return,
                    retirement_allocation=ret_alloc,
                    db_path=db_path,
                    cash_flow=cash_flow,
                    working_volatility=accum_volatility,
                    working_equity_dividend_yield=plan_assumptions.working_basis.equity_dividend_yield_dec,
                    retirement_equity_dividend_yield=plan_assumptions.retirement_basis.equity_dividend_yield_dec,
                    working_allocation=dict(plan_assumptions.working_basis.allocation),
                )
            decumulation["requires_initial_eod_sync"] = False
            decumulation["solved_retirement_plan"] = solved_retirement_plan
            decumulation["sample_basis_badge"] = retirement_badge
            decumulation["accumulation_basis_badge"] = accum_badge
            decumulation["plan_assumptions"] = plan_assumptions_dict
            decumulation["saved_ss_sweep"] = build_dashboard_saved_ss_sweep_payload(
                profile=resolved_profile,
                buckets=buckets,
                cash_flow=cash_flow,
                capex_items=effective_capex_items,
                plan_assumptions_dict=plan_assumptions_dict,
                active_goal=plan_assumptions.optimization_goal,
                db_path=db_path,
                now_utc=now_utc,
            )

            if check_superseded is not None:
                check_superseded(start_rev)
            check_progress_cancelled()
            lifecycle = compute_lifecycle_telemetry(
                profile=resolved_profile,
                buckets=buckets,
                cash_flow=cash_flow,
                real_return=accum_real_return,
                volatility=accum_volatility,
                decumulation=decumulation,
                retirement_real_return=ret_real_return,
                retirement_volatility=ret_volatility,
                retirement_basis_badge=retirement_badge,
                accumulation_basis_badge=accum_badge,
                db_path=db_path,
                capex_schedule=lumpy_schedule,
            )
            lifecycle["requires_initial_eod_sync"] = False
            lifecycle["solved_retirement_plan"] = solved_retirement_plan
            lifecycle["sample_basis_badge"] = retirement_badge
            lifecycle["accumulation_basis_badge"] = accum_badge
            lifecycle["plan_assumptions"] = plan_assumptions_dict

            resolved_liab_summary = decumulation.get("liability_summary") or lifecycle.get("liability_summary")
            buckets["liability_summary"] = resolved_liab_summary
            cash_flow["liability_summary"] = resolved_liab_summary

    if emit_progress:
        update_progress(
            "Finalizing dashboard charts & summaries…",
            current=4,
            total=4,
            phase="dashboard_finalize",
        )

    widgets_meta = {
        "net_worth_buckets": {"as_of": mkt_as_of, "cadence_group": "market"},
        "cash_flow_run_rate": {"as_of": mkt_as_of, "cadence_group": "market"},
        "lifecycle_telemetry": {"as_of": proj_as_of, "cadence_group": "projection"},
        "capex_register": {"as_of": proj_as_of, "cadence_group": "projection"},
        "portfolio_vs_alternatives": {"as_of": proj_as_of, "cadence_group": "projection"},
        "monte_carlo_cones": {"as_of": proj_as_of, "cadence_group": "projection"},
        "decumulation_tax_projection": {"as_of": proj_as_of, "cadence_group": "projection"},
        "account_registers": {"as_of": mkt_as_of, "cadence_group": "market"},
        "sync_and_polling_status": {"as_of": utc_now_iso(), "cadence_group": "system"},
    }

    payload: Dict[str, Any] = {
        "app": {
            "name": APP_NAME,
            "domain": APP_DOMAIN,
            "version": APP_VERSION,
            "generated_at": utc_now_iso(),
        },
        "system_state": sys_state,
        "projections_deferred": bool(not include_projections and not needs_initial_eod_sync),
        "user_profile": profile,
        "solved_retirement_plan": solved_retirement_plan,
        "active_profile_overrides": {
            k: v for k, v in clean_overrides.items() if k != DecumulationKeys.DP_PRECISION
        },
        "retirement_basis": retirement_badge,
        "plan_assumptions": plan_assumptions_dict,
        "tax_assumptions": get_tax_assumptions_reference(),
        "portfolio_sleeves": saved_sleeves,
        "saved_strategies": saved_strategies,
        "payee_rules": payee_rules,
        "market_strip": market_strip,
        "market_price_freshness": market_price_freshness,
        "portfolios_comparison": portfolios_comparison,
        "portfolios_data": portfolios_data,
        "app_tabs": APP_TABS,
        "widget_roster": CANONICAL_WIDGET_ROSTER,
        "widget_freshness": widgets_meta,
        "widgets": {
            "net_worth_buckets": buckets,
            "cash_flow_run_rate": cash_flow,
            "lifecycle_telemetry": lifecycle,
            "capex_register": {
                "items": enriched_capex_items,
                "amortized_capex_annual": float(cash_flow["amortized_capex_annual"]),
                "active_ongoing_spend_delta": float(cash_flow["active_ongoing_spend_delta"]),
                "total_reserved_dollars": float(sf_summary["total_reserved_dollars"]),
                "total_daily_pace_dollars": float(sf_summary["total_daily_pace_dollars"]),
                "total_monthly_pace_dollars": float(sf_summary["total_monthly_pace_dollars"]),
                "due_capex_items": sf_summary["due_capex_items"],
                "lumpy_schedule": lumpy_schedule,
            },
            "portfolio_vs_alternatives": {
                "requires_initial_eod_sync": needs_initial_eod_sync,
                "strategy_source": str(portfolio_comparison.get("strategy_source") or ""),
                "sample_basis_badge": portfolio_comparison["sample_basis_badge"],
                "target_sleeves": portfolio_comparison["target_sleeves"],
                "strategy_presets": portfolio_comparison["strategy_presets"],
                "saved_strategies": saved_strategies,
                "allocation_drift": portfolio_comparison["allocation_drift"],
                "portfolios": portfolio_comparison["portfolios"],
                "trade_highlights": portfolio_comparison["trade_highlights"],
                "tracked_portfolios": portfolios_comparison,
                "portfolios_data": portfolios_data,
                "active_portfolio_id": PRIMARY_PORTFOLIO_ID,
                "actual_returns": all_portfolios_res["actual_returns"],
                "wash_sale_exposure": portfolio_comparison.get("wash_sale_exposure"),
                "backtestable_tickers": buckets.get("backtestable_tickers", []),
                "market_price_freshness": market_price_freshness,
            },
            "monte_carlo_cones": {
                "requires_initial_eod_sync": needs_initial_eod_sync,
                "sample_basis_badge": accum_badge,
                "actual_portfolio_cone": hh_mc_actual,
                "classic_60_40_cone": hh_mc_classic,
            },
            "decumulation_tax_projection": decumulation,
            "account_registers": {
                "as_of_date": ledger_as_of_iso,
                "accounts": accounts,
                "transactions": transactions,
                "payee_rules": payee_rules,
                "payee_suggestions": payee_suggestions,
                "due_capex_items": sf_summary["due_capex_items"],
                "total_transaction_count": sum(int(a["transaction_count"]) for a in accounts),
            },
            "sync_and_polling_status": {
                "market_poll_interval": profile.get("market_poll_interval", "Daily"),
                "projection_poll_interval": profile.get("projection_poll_interval", "Daily"),
                "enable_simplefin": bool(profile.get("enable_simplefin", False)),
                "last_market_poll_at": mkt_as_of,
                "last_projection_poll_at": proj_as_of,
                "gdrive_sync_path": profile.get("gdrive_sync_path", ""),
                "state_revision": sys_state["state_revision"],
                "market_price_freshness": market_price_freshness,
            },
        },
    }

    check_progress_cancelled()
    if not has_ephemeral_what_if:
        payload_json = json.dumps(payload)
        end_sys_state = get_system_state(db_path=db_path)
        end_rev_sig = (
            int(end_sys_state["state_revision"]),
            end_sys_state.get("last_market_poll_at"),
            end_sys_state.get("last_projection_poll_at"),
        )
        end_temporal_sig = _dashboard_session_temporal_key(now_utc, db_path=db_path)
        if end_rev_sig == start_rev_sig and end_temporal_sig == start_temporal_sig:
            build_end_key = _dashboard_payload_cache_key(
                resolved_db,
                end_sys_state,
                overrides_sig,
                now_utc=now_utc,
                include_projections=include_projections,
            )
            base_overrides_sig = tuple(
                (k, v) for k, v in overrides_sig if k != DecumulationKeys.DP_PRECISION
            )
            promote_base_key = (
                _dashboard_payload_cache_key(
                    resolved_db,
                    end_sys_state,
                    base_overrides_sig,
                    now_utc=now_utc,
                    include_projections=True,
                )
                if (
                    include_projections
                    and decumulation.get(DecumulationKeys.DP_PRECISION) == DP_PRECISION_HIGH
                    and base_overrides_sig != overrides_sig
                )
                else None
            )
            with _DASHBOARD_PAYLOAD_CACHE_LOCK:
                _DASHBOARD_PAYLOAD_CACHE[build_end_key] = payload_json
                _DASHBOARD_PAYLOAD_CACHE.move_to_end(build_end_key)
                if promote_base_key is not None:
                    _DASHBOARD_PAYLOAD_CACHE[promote_base_key] = payload_json
                    _DASHBOARD_PAYLOAD_CACHE.move_to_end(promote_base_key)
                while len(_DASHBOARD_PAYLOAD_CACHE) > _DASHBOARD_PAYLOAD_CACHE_MAXSIZE:
                    _DASHBOARD_PAYLOAD_CACHE.popitem(last=False)

    return payload


def resolve_what_if_mutations(
    profile: Mapping[str, Any],
    levers: Mapping[str, Any],
    *,
    cash_flow: Optional[Mapping[str, Any]] = None,
    persistence_target: str = "ephemeral",
) -> Tuple[Dict[str, Any], Optional[Dict[str, Any]], List[str]]:
    """
    Maps 1-to-1 What-If levers onto persistent `user_profile` updates (or ephemeral in-memory
    `_ephemeral_net_take_home_pay` during stateless What-If evaluation), an optional one-time
    `planned_future` Big Purchase item, and plain-English persistence notes.
    """
    profile_updates: Dict[str, Any] = {}
    capex_spec: Optional[Dict[str, Any]] = None
    notes: List[str] = []

    norm_fs = normalize_filing_status(
        str(profile.get(DecumulationKeys.FILING_STATUS, FILING_STATUS_MARRIED_JOINT))
    )
    has_partner = resolve_effective_has_partner(
        norm_fs, profile.get(DecumulationKeys.HAS_PARTNER, True)
    )

    if levers.get("annual_spending") is not None:
        ann_spend = round(max(0.0, float(levers["annual_spending"])), 2)
        profile_updates[DecumulationKeys.RETIREMENT_SPEND_MODE] = RETIREMENT_SPEND_MODE_PLANNED_BUDGET
        profile_updates[DecumulationKeys.PLANNED_RETIREMENT_SPEND] = ann_spend
        cur_ret_mode = normalize_retirement_spend_mode(
            profile.get(DecumulationKeys.RETIREMENT_SPEND_MODE), strict=False
        )
        if cur_ret_mode != RETIREMENT_SPEND_MODE_PLANNED_BUDGET:
            notes.append(
                f"Switches Settings → In Retirement spending to Planned retirement budget (${ann_spend:,.0f}/yr)."
            )
        else:
            notes.append(
                f"Updates Settings → Planned yearly retirement spending to ${ann_spend:,.0f}/yr."
            )

    if levers.get("net_take_home_pay") is not None:
        target_net = round(max(0.0, float(levers["net_take_home_pay"])), 2)
        cf_source = str((cash_flow or {}).get("cash_flow_source") or "starting_estimates")
        bootstrap_elig = bool((cash_flow or {}).get("bootstrap_eligible", True))
        can_persist_starting_pay = bootstrap_elig and cf_source in ("starting_estimates", "empty")
        if persistence_target == "ephemeral":
            profile_updates["_ephemeral_net_take_home_pay"] = target_net
            if can_persist_starting_pay:
                notes.append(
                    f"Updates Settings → Estimated net take-home pay to ${target_net:,.0f}/yr."
                )
            else:
                notes.append(
                    f"Previews ${target_net:,.0f}/yr net take-home pay in memory; Apply to Plan keeps register paychecks untouched (use Save as New Data File for income branches)."
                )
        elif can_persist_starting_pay:
            profile_updates[DecumulationKeys.STARTING_NET_PAY_ANNUAL] = target_net
            notes.append(
                f"Updates Settings → Estimated net take-home pay to ${target_net:,.0f}/yr."
            )
        elif persistence_target == "save_datafile":
            notes.append(
                f"Adds an explicit annual paycheck adjustment in the saved scenario datafile so net take-home pay equals ${target_net:,.0f}/yr."
            )
        else:
            notes.append(
                "Kept register paychecks untouched — current pay comes from your account register (use Save as New Data File or edit register entries to model permanent pay changes)."
            )

    if levers.get("retirement_age") is not None:
        r_age = int(levers["retirement_age"])
        profile_updates["retirement_age"] = r_age
        notes.append(f"Updates Settings → Planned retirement age to {r_age}.")

    if levers.get("spouse_retirement_age") is not None and has_partner:
        sr_age = int(levers["spouse_retirement_age"])
        profile_updates["spouse_retirement_age"] = sr_age
        notes.append(f"Updates Settings → Second person retirement age to {sr_age}.")

    if levers.get("swr_target_pct") is not None:
        swr_val = round(float(levers["swr_target_pct"]), 4)
        profile_updates["swr_target_pct"] = swr_val
        notes.append(f"Updates Settings → Target withdrawal rate to {swr_val:g}%.")

    if levers.get("ss_claim_age") is not None:
        ss1 = int(levers["ss_claim_age"])
        profile_updates["ss_claim_age"] = ss1
        notes.append(f"Updates Settings → Social Security start age to {ss1}.")

    if levers.get("spouse_ss_claim_age") is not None and has_partner:
        ss2 = int(levers["spouse_ss_claim_age"])
        profile_updates["spouse_ss_claim_age"] = ss2
        notes.append(f"Updates Settings → Second person Social Security start age to {ss2}.")

    eff_tz_wi = str(profile.get(DecumulationKeys.USER_TIMEZONE) or "America/New_York")
    curr_yr_wi = user_today(eff_tz_wi).year
    raw_by1_wi = profile.get(DecumulationKeys.BIRTH_YEAR)
    if (
        raw_by1_wi is not None
        and not isinstance(raw_by1_wi, bool)
        and isinstance(raw_by1_wi, int)
        and 1900 <= raw_by1_wi <= (curr_yr_wi - 18)
    ):
        p1_cur_age = curr_yr_wi - int(raw_by1_wi)
    else:
        p1_cur_age = int(profile.get(DecumulationKeys.AGE, 48))
    raw_by2_wi = profile.get(DecumulationKeys.SPOUSE_BIRTH_YEAR)
    if (
        raw_by2_wi is not None
        and not isinstance(raw_by2_wi, bool)
        and isinstance(raw_by2_wi, int)
        and 1900 <= raw_by2_wi <= (curr_yr_wi - 18)
    ):
        p2_cur_age = curr_yr_wi - int(raw_by2_wi)
    else:
        p2_cur_age = int(profile.get(DecumulationKeys.SPOUSE_AGE, p1_cur_age))

    if levers.get("plan_end_age") is not None:
        p1_end = int(levers["plan_end_age"])
        if not (50 <= p1_end <= 120):
            raise InvalidInputError(f"plan_end_age ({p1_end}) must be between 50 and 120.")
        profile_updates["plan_end_age"] = p1_end
        if has_partner and levers.get("spouse_plan_end_age") is None:
            eff_sp_ret = int(
                profile_updates.get(
                    "spouse_retirement_age", profile.get("spouse_retirement_age") or 65
                )
            )
            sp_ret_floor = (
                (eff_sp_ret + 1)
                if (not bool(profile.get(DecumulationKeys.SPOUSE_IS_RETIRED, False)) and eff_sp_ret > p2_cur_age)
                else 0
            )
            derived_sp_end = min(
                120, max(50, p2_cur_age + 1, sp_ret_floor, p1_end + (p2_cur_age - p1_cur_age))
            )
            profile_updates["spouse_plan_end_age"] = derived_sp_end
            notes.append(
                f"Updates Settings → Plan through ages to {p1_end} and {derived_sp_end}."
            )
        else:
            notes.append(f"Updates Settings → Plan through Person 1 age to {p1_end}.")

    if levers.get("spouse_plan_end_age") is not None and has_partner:
        sp_end = int(levers["spouse_plan_end_age"])
        if not (50 <= sp_end <= 120):
            raise InvalidInputError(f"spouse_plan_end_age ({sp_end}) must be between 50 and 120.")
        profile_updates["spouse_plan_end_age"] = sp_end
        notes.append(f"Updates Settings → Plan through second person age to {sp_end}.")

    raw_toolbar_overrides: Dict[str, Any] = {}
    for ovr_key in _ALLOWED_DASHBOARD_PROFILE_OVERRIDES:
        if levers.get(ovr_key) is not None:
            raw_toolbar_overrides[ovr_key] = levers[ovr_key]
    if raw_toolbar_overrides:
        clean_toolbar_overrides = _normalize_dashboard_profile_overrides(raw_toolbar_overrides)
        if DecumulationKeys.RETIREMENT_PLANNING_MODE in clean_toolbar_overrides:
            pm_val = clean_toolbar_overrides[DecumulationKeys.RETIREMENT_PLANNING_MODE]
            is_ret_plan_wi = bool(profile.get(DecumulationKeys.IS_RETIRED, False)) and (
                not has_partner or bool(profile.get(DecumulationKeys.SPOUSE_IS_RETIRED, False))
            )
            if is_ret_plan_wi and pm_val == "solve_age":
                pm_val = "fixed_both"
            cur_pm_raw = normalize_retirement_planning_mode(
                profile.get(DecumulationKeys.RETIREMENT_PLANNING_MODE), strict=False
            )
            cur_pm = (
                "fixed_both"
                if (is_ret_plan_wi and cur_pm_raw == "solve_age")
                else cur_pm_raw
            )
            if pm_val != cur_pm or pm_val != cur_pm_raw:
                profile_updates[DecumulationKeys.RETIREMENT_PLANNING_MODE] = pm_val
                pm_labels = (
                    {
                        "solve_spend": "Withdrawal rate → spend",
                        "fixed_both": "Spending budget ($/yr)",
                    }
                    if is_ret_plan_wi
                    else {
                        "solve_age": "Target spend → solve age",
                        "solve_spend": "Target age → solve spend",
                        "fixed_both": "Enter both age & spend",
                    }
                )
                notes.append(
                    f"Updates Settings → Retirement planning mode to '{pm_labels.get(pm_val, pm_val)}'."
                )
        if DecumulationKeys.RETIREMENT_RETURN_BASIS in clean_toolbar_overrides:
            rb_val = clean_toolbar_overrides[DecumulationKeys.RETIREMENT_RETURN_BASIS]
            if rb_val != profile.get(DecumulationKeys.RETIREMENT_RETURN_BASIS):
                profile_updates[DecumulationKeys.RETIREMENT_RETURN_BASIS] = rb_val
                notes.append(
                    f"Updates Settings → Retirement return basis to '{rb_val}'."
                )
        if DecumulationKeys.OPTIMIZATION_GOAL in clean_toolbar_overrides:
            og_val = clean_toolbar_overrides[DecumulationKeys.OPTIMIZATION_GOAL]
            if og_val != profile.get(DecumulationKeys.OPTIMIZATION_GOAL):
                profile_updates[DecumulationKeys.OPTIMIZATION_GOAL] = og_val
                notes.append(
                    f"Updates Settings → Optimization goal to '{og_val}'."
                )
        if DecumulationKeys.RETURN_HAIRCUT in clean_toolbar_overrides:
            hc_val = clean_toolbar_overrides[DecumulationKeys.RETURN_HAIRCUT]
            if hc_val != str(profile.get(DecumulationKeys.RETURN_HAIRCUT) or "0%"):
                profile_updates[DecumulationKeys.RETURN_HAIRCUT] = hc_val
                hc_label = RETURN_HAIRCUT_LABELS.get(hc_val, hc_val)
                notes.append(
                    f"Updates Projections → Return stress to '{hc_label}'."
                )

    if profile_updates:
        try:
            profile_updates = validate_and_normalize_user_profile_fields(
                profile_updates,
                ref_year=curr_yr_wi,
            )
        except ValueError as exc:
            raise InvalidInputError(str(exc)) from exc
    validate_merged_profile_horizons({**dict(profile), **profile_updates}, curr_yr_wi)

    raw_event = levers.get("one_time_event")
    if isinstance(raw_event, Mapping) and abs(float(raw_event.get("amount") or 0.0)) >= 1.0:
        ev_amt = round(float(raw_event["amount"]), 2)
        ev_yr = int(raw_event["year"])
        raw_nm = str(raw_event.get("name") or "").strip()
        default_nm = "One-Time Windfall" if ev_amt > 0.0 else "One-Time Outlay"
        ev_name = (raw_nm if raw_nm and raw_nm != "What-If Event" else raw_nm or default_nm)[:120]
        capex_spec = {
            "id": -1,
            "name": ev_name,
            "origin_type": "planned_future",
            "cost": ev_amt,
            "start_year": ev_yr,
            "recurrence_years": 0,
            "ongoing_annual_spend_delta": 0.0,
            "end_year": ev_yr,
            "max_cycles": 1,
            "linked_transaction_id": None,
            "is_retired": False,
            "notes": "Added from Projections What-If scenario",
        }
        sign_str = f"+${ev_amt:,.0f}" if ev_amt > 0 else f"-${abs(ev_amt):,.0f}"
        notes.append(
            f"Adds \"{ev_name}\" ({sign_str} in {ev_yr}) to Big Purchases & Replacements."
        )

    return profile_updates, capex_spec, notes


def apply_what_if_paycheck_adjustment_in_conn(
    conn: Any,
    *,
    levers: Mapping[str, Any],
    cash_flow: Mapping[str, Any],
    db_path: Path,
    profile: Optional[Mapping[str, Any]] = None,
) -> Optional[Dict[str, Any]]:
    """
    When `save-datafile` saves a What-If `net_take_home_pay` onto a `register_12m` or
    `register_annualized` scenario datafile, inserts an explicit paycheck adjustment
    transaction into the cloned scenario datafile's checking/cash account (`abs(delta_pay) >= 0.01`).
    """
    if levers.get("net_take_home_pay") is None:
        return None
    cf_source = str(cash_flow.get("cash_flow_source") or "starting_estimates")
    bootstrap_elig = bool(cash_flow.get("bootstrap_eligible", True))
    if bootstrap_elig and cf_source in ("starting_estimates", "empty"):
        return None
    if cf_source not in ("register_12m", "register_annualized"):
        return None

    eff_prof: Mapping[str, Any]
    if profile is not None:
        eff_prof = profile
    else:
        prof_row = conn.execute("SELECT * FROM user_profile WHERE id = 1").fetchone()
        eff_prof = dict(prof_row) if prof_row is not None else {}

    norm_fs = normalize_filing_status(
        str(eff_prof.get(DecumulationKeys.FILING_STATUS, FILING_STATUS_MARRIED_JOINT))
    )
    has_partner = resolve_effective_has_partner(
        norm_fs, eff_prof.get(DecumulationKeys.HAS_PARTNER, True)
    )
    # Intentional simplification (<1% impact): queries user_today(user_timezone) directly rather than
    # threading cash_flow['reference_date'], conserving household raw_tx_delta to $0.01 (<0.3% inter-account weight shift across local midnight).
    eff_tz_pay = str(eff_prof.get(DecumulationKeys.USER_TIMEZONE) or "America/New_York")
    today_dt = user_today(eff_tz_pay)
    curr_yr = today_dt.year
    raw_by1 = eff_prof.get(DecumulationKeys.BIRTH_YEAR)
    p1_age = (
        max(18, min(120, curr_yr - int(raw_by1)))
        if isinstance(raw_by1, int) and not isinstance(raw_by1, bool) and 1900 <= raw_by1 <= curr_yr - 18
        else max(18, min(120, int(eff_prof.get(DecumulationKeys.AGE, DEFAULT_PERSON_1_AGE))))
    )
    raw_by2 = eff_prof.get(DecumulationKeys.SPOUSE_BIRTH_YEAR)
    p2_age = (
        max(18, min(120, curr_yr - int(raw_by2)))
        if isinstance(raw_by2, int) and not isinstance(raw_by2, bool) and 1900 <= raw_by2 <= curr_yr - 18
        else max(18, min(120, int(eff_prof.get(DecumulationKeys.SPOUSE_AGE, DEFAULT_PERSON_2_AGE))))
    )
    p1_ret_cfg = max(
        18, min(120, int(eff_prof.get(DecumulationKeys.RETIREMENT_AGE, DEFAULT_RETIREMENT_AGE_USER)))
    )
    p2_ret_cfg = max(
        18,
        min(
            120,
            int(eff_prof.get(DecumulationKeys.SPOUSE_RETIREMENT_AGE, DEFAULT_RETIREMENT_AGE_USER)),
        ),
    )
    p1_retired = bool(
        resolve_partner_work_horizon(
            p1_age, p1_ret_cfg, bool(eff_prof.get(DecumulationKeys.IS_RETIRED, False))
        )["effectively_retired"]
    )
    p2_retired = (
        bool(
            resolve_partner_work_horizon(
                p2_age, p2_ret_cfg, bool(eff_prof.get(DecumulationKeys.SPOUSE_IS_RETIRED, False))
            )["effectively_retired"]
        )
        if has_partner
        else True
    )
    if p1_retired and p2_retired:
        return None

    target_net = round(max(0.0, float(levers["net_take_home_pay"])), 2)
    current_earned = float((cash_flow.get("inflow_breakdown") or {}).get("earned_income") or 0.0)
    delta_annual = round(target_net - current_earned, 2)
    if abs(delta_annual) < 0.01:
        return None

    ann_factor = max(1e-9, float(cash_flow.get("annualization_factor") or 1.0))
    raw_tx_delta = round(delta_annual / ann_factor, 2)
    if abs(raw_tx_delta) < 0.01:
        return None

    today_iso = today_dt.isoformat()
    cutoff_iso = (add_years_clamped(today_dt, -1) + timedelta(days=1)).isoformat()
    earned_cats_tuple = tuple(
        sorted(
            str(r["category_key"]).strip().lower()
            for r in conn.execute(
                "SELECT category_key FROM category_rules WHERE flow_group = 'earned_income'"
            ).fetchall()
            if str(r["category_key"]).strip()
        )
    ) or ("salary", "bonus")
    earned_placeholders = ",".join("?" for _ in earned_cats_tuple)

    acct_rows = conn.execute(
        f"""
        SELECT a.id AS account_id,
               EB_LOWER(TRIM(COALESCE(a.owner, 'person_1'))) AS owner,
               COALESCE((
                   SELECT SUM(t.amount)
                   FROM transactions t
                   WHERE t.account_id = a.id
                     AND COALESCE(t.reconcile_status, 'active') != 'superseded'
                     AND COALESCE(t.is_split, 0) = 0
                     AND t.tx_type IN ('cash_in', 'cash_out')
                     AND t.transfer_account_id IS NULL
                     AND t.transfer_tx_id IS NULL
                     AND SUBSTR(t.posted_date, 1, 10) >= ?
                     AND SUBSTR(t.posted_date, 1, 10) <= ?
                     AND EB_LOWER(TRIM(COALESCE(t.category, ''))) IN ({earned_placeholders})
               ), 0.0) + COALESCE((
                   SELECT SUM(ts.amount)
                   FROM transactions t2
                   JOIN transaction_splits ts ON ts.transaction_id = t2.id
                   WHERE t2.account_id = a.id
                     AND COALESCE(t2.reconcile_status, 'active') != 'superseded'
                     AND COALESCE(t2.is_split, 0) = 1
                     AND t2.tx_type IN ('cash_in', 'cash_out')
                     AND ts.transfer_account_id IS NULL
                     AND SUBSTR(t2.posted_date, 1, 10) >= ?
                     AND SUBSTR(t2.posted_date, 1, 10) <= ?
                     AND EB_LOWER(TRIM(COALESCE(ts.category, ''))) IN ({earned_placeholders})
               ), 0.0) AS net_earned_12m
        FROM accounts a
        WHERE COALESCE(a.is_closed, 0) = 0
          AND COALESCE(a.is_inherited, 0) = 0
          AND EB_LOWER(TRIM(a.account_type)) IN ('checking', 'savings', 'cash', 'taxable')
        ORDER BY CASE EB_LOWER(TRIM(a.account_type))
            WHEN 'checking' THEN 0
            WHEN 'savings' THEN 1
            WHEN 'cash' THEN 2
            ELSE 3
        END, a.id ASC
        """,
        (cutoff_iso, today_iso, *earned_cats_tuple, cutoff_iso, today_iso, *earned_cats_tuple),
    ).fetchall()

    earner_rows = [
        (int(r["account_id"]), float(r["net_earned_12m"]))
        for r in acct_rows
        if float(r["net_earned_12m"]) > 0.005
    ]
    allocations: List[Tuple[int, float]] = []
    if earner_rows:
        total_pos_earned = sum(v for _, v in earner_rows)
        allocated_so_far = 0.0
        for idx, (aid, acct_earned) in enumerate(earner_rows):
            if idx == len(earner_rows) - 1:
                share_delta = round(raw_tx_delta - allocated_so_far, 2)
            else:
                share_delta = round(raw_tx_delta * (acct_earned / total_pos_earned), 2)
                allocated_so_far = round(allocated_so_far + share_delta, 2)
            if abs(share_delta) >= 0.01:
                allocations.append((aid, share_delta))
    else:
        boot_p1_weight, _ = resolve_household_paycheck_weights(
            eff_prof,
            has_partner=has_partner,
            p1_retired=p1_retired,
            p2_retired=p2_retired,
        )

        def _find_or_create_owner_cash_acct(target_owner: str, default_name: str) -> int:
            matched = next(
                (int(r["account_id"]) for r in acct_rows if str(r["owner"]) == target_owner),
                None,
            )
            if matched is not None:
                return matched
            created_acct = create_account(
                name=default_name,
                account_type="checking",
                owner=target_owner,
                db_path=db_path,
                bump_revision=False,
                conn=conn,
            )
            return int(created_acct["id"])

        if not has_partner:
            target_acct_id = (
                int(acct_rows[0]["account_id"])
                if acct_rows
                else _find_or_create_owner_cash_acct(ACCOUNT_OWNER_PERSON_1, "Scenario Checking")
            )
            allocations.append((target_acct_id, raw_tx_delta))
        else:
            has_p1_acct = any(str(r["owner"]) == ACCOUNT_OWNER_PERSON_1 for r in acct_rows)
            has_p2_acct = any(str(r["owner"]) == ACCOUNT_OWNER_PERSON_2 for r in acct_rows)
            joint_acct_id = next(
                (int(r["account_id"]) for r in acct_rows if str(r["owner"]) == ACCOUNT_OWNER_JOINT),
                None,
            )
            if (
                not p1_retired
                and not p2_retired
                and not has_p1_acct
                and not has_p2_acct
                and joint_acct_id is not None
            ):
                allocations.append((joint_acct_id, raw_tx_delta))
            else:
                p1_delta = round(raw_tx_delta * boot_p1_weight, 2)
                p2_delta = round(raw_tx_delta - p1_delta, 2)
                if abs(p1_delta) >= 0.01:
                    aid_p1 = _find_or_create_owner_cash_acct(
                        ACCOUNT_OWNER_PERSON_1, "Scenario Checking"
                    )
                    allocations.append((aid_p1, p1_delta))
                if abs(p2_delta) >= 0.01:
                    aid_p2 = _find_or_create_owner_cash_acct(
                        ACCOUNT_OWNER_PERSON_2, "Scenario Partner Checking"
                    )
                    allocations.append((aid_p2, p2_delta))

    seq_row = conn.execute(
        "SELECT COALESCE(MAX(id), 0) + 1 AS next_seq FROM transactions"
    ).fetchone()
    seq_id = int(seq_row["next_seq"] if seq_row else 1)

    first_tx: Optional[Dict[str, Any]] = None
    for aid, adj_amt in allocations:
        pay_tx = create_transaction(
            account_id=aid,
            posted_date=today_iso,
            tx_type=infer_cash_tx_type(adj_amt, zero_is_cash_out=True),
            payee="What-If Scenario Paycheck Adjustment",
            amount=adj_amt,
            category="salary",
            memo=f"What-If scenario net take-home pay adjustment to ${target_net:,.2f}/yr",
            external_id=f"what-if-paycheck-adj:{aid}:{seq_id}",
            entry_source=ENTRY_SOURCE_SYSTEM_ADJUSTMENT,
            db_path=db_path,
            bump_revision=False,
            conn=conn,
            skip_market_seed=True,
        )
        create_transaction(
            account_id=aid,
            posted_date=today_iso,
            tx_type=TX_TYPE_BALANCE_ADJUSTMENT,
            payee="What-If Scenario Starting Cash Offset",
            amount=round(-adj_amt, 2),
            category="adjustment",
            memo="Preserves today's account cash balance for What-If paycheck scenario",
            external_id=f"what-if-cash-offset:{aid}:{seq_id}",
            entry_source=ENTRY_SOURCE_SYSTEM_ADJUSTMENT,
            db_path=db_path,
            bump_revision=False,
            conn=conn,
            skip_market_seed=True,
        )
        if first_tx is None:
            first_tx = pay_tx
    return first_tx


def _extract_what_if_mode_slice(payload: Mapping[str, Any], *, is_nominal: bool) -> Dict[str, Any]:
    widgets = payload["widgets"]
    cf = widgets["cash_flow_run_rate"]
    lc = widgets["lifecycle_telemetry"]
    dec = widgets["decumulation_tax_projection"]
    acc = lc.get("accumulation_calculators") or {}
    tfi = acc.get("time_to_fi") or {}
    acc_cone = (
        (acc.get("nominal_projected_wealth_cone") if is_nominal else acc.get("projected_wealth_cone"))
        or acc.get("projected_wealth_cone")
        or {}
    )
    ret_cone = (
        (dec.get("nominal_retirement_wealth_cone") if is_nominal else dec.get("retirement_wealth_cone"))
        or dec.get("retirement_wealth_cone")
        or {}
    )
    naive_cone = (
        (
            dec.get("nominal_naive_retirement_wealth_cone")
            if is_nominal
            else dec.get("naive_retirement_wealth_cone")
        )
        or ret_cone
    )
    dec_sum = (dec.get("nominal_summary") if is_nominal else dec.get("summary")) or dec.get("summary") or {}
    traj = (dec.get("nominal_trajectory") if is_nominal else dec.get("trajectory")) or []
    naive_traj = (
        (dec.get("nominal_naive_trajectory") if is_nominal else dec.get("naive_trajectory"))
        or []
    )
    stage_3 = (lc.get("all_stages") or {}).get("3") or {}
    breakeven_r0 = stage_3.get("zero_vol_breakeven_return_pct")

    cone_years = [int(y) for y in (ret_cone.get("years") or [])]
    opt_p50 = [float(v) for v in (ret_cone.get("p50") or [])]
    after_tax_p50 = [float(v) for v in (ret_cone.get("after_tax_p50") or [])]
    naive_years = [int(y) for y in (naive_cone.get("years") or cone_years)]
    naive_p50 = [float(v) for v in (naive_cone.get("p50") or [])]

    return {
        "solved_retirement_plan": (
            dec.get("solved_retirement_plan")
            or lc.get("solved_retirement_plan")
            or payload.get("solved_retirement_plan")
        ),
        "accumulation": {
            "years": [int(y) for y in (acc_cone.get("years") or [])],
            "p50": [float(v) for v in (acc_cone.get("p50") or [])],
            "target_fi_number": float(
                acc_cone.get("target_fi_number", tfi.get("target_fi_number", 0.0)) or 0.0
            ),
            "target_fi_series": [float(v) for v in (acc_cone.get("target_fi_series") or [])],
            "median_years_to_fi": tfi.get("median_years_to_fi"),
            "already_fi": bool(tfi.get("already_fi", False)),
            "annual_savings": float(cf.get("annual_savings", 0.0)),
            "annual_spending": float(cf.get("true_normalized_annual_run_rate", 0.0)),
            "core_annual_spend": float(cf.get("core_annual_spend", 0.0)),
        },
        "decumulation": {
            "years": cone_years,
            "optimal_p50": opt_p50,
            "after_tax_p50": after_tax_p50,
            "median_ending_wealth": float(opt_p50[-1]) if opt_p50 else 0.0,
            "median_after_tax_heir_wealth": float(after_tax_p50[-1]) if after_tax_p50 else 0.0,
            "naive_years": naive_years,
            "naive_p50": naive_p50,
            "traj_years": [int(r["year"]) for r in traj if "year" in r],
            "traj_optimal_total": [float(r.get("total_bal", 0.0)) for r in traj if "year" in r],
            "traj_naive_total": [float(r.get("total_bal", 0.0)) for r in naive_traj if "year" in r],
            "survival_rate_pct": float(
                dec_sum.get(
                    DecumulationKeys.MONTE_CARLO_SURVIVAL_RATE_PCT,
                    ret_cone.get(DecumulationKeys.SURVIVAL_RATE_PCT, 0.0),
                )
                or 0.0
            ),
            "terminal_wealth_optimal": float(
                dec_sum.get(DecumulationKeys.TERMINAL_WEALTH_OPTIMAL, 0.0) or 0.0
            ),
            "optimal_ending_gross_wealth": float(
                dec_sum.get("optimal_ending_gross_wealth", 0.0) or 0.0
            ),
            "lifetime_tax_optimal": float(
                dec_sum.get(DecumulationKeys.LIFETIME_TAX_OPTIMAL, 0.0) or 0.0
            ),
            "lifetime_friction_optimal": float(
                dec_sum.get("lifetime_friction_optimal", 0.0) or 0.0
            ),
            "zero_vol_breakeven_return_pct": (
                float(breakeven_r0) if breakeven_r0 is not None else 0.0
            ),
            DecumulationKeys.DP_PRECISION: str(
                dec.get(DecumulationKeys.DP_PRECISION, DP_PRECISION_NOT_APPLICABLE)
            ),
            DecumulationKeys.DP_CAN_REFINE: bool(dec.get(DecumulationKeys.DP_CAN_REFINE, False)),
        },
    }


def evaluate_what_if_scenario(
    levers: Mapping[str, Any],
    *,
    db_path: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """
    Evaluates a stateless in-memory What-If scenario against the current baseline
    (plus any explicit `baseline_overrides` toolbar context) without modifying SQLite or `state_revision`.
    """
    raw_base_ovr = levers.get("baseline_overrides")
    base_toolbar_overrides: Dict[str, Any] = {}
    if isinstance(raw_base_ovr, Mapping):
        for k in _ALLOWED_DASHBOARD_PROFILE_OVERRIDES:
            if raw_base_ovr.get(k) is not None:
                base_toolbar_overrides[k] = raw_base_ovr[k]
    if levers.get(DecumulationKeys.DP_PRECISION) is not None:
        base_toolbar_overrides[DecumulationKeys.DP_PRECISION] = normalize_dp_precision(
            levers[DecumulationKeys.DP_PRECISION],
            strict=True,
        )

    baseline_payload = build_complete_dashboard_payload(
        db_path=db_path,
        profile_overrides=base_toolbar_overrides or None,
    )
    if baseline_payload.get("market_price_freshness", {}).get("requires_initial_eod_sync") or (
        baseline_payload.get("widgets", {})
        .get("decumulation_tax_projection", {})
        .get("requires_initial_eod_sync")
    ):
        raise InvalidInputError(
            "Download closing market prices before running What-If projections."
        )
    base_profile = {
        **dict(baseline_payload["user_profile"]),
        **dict(baseline_payload.get("active_profile_overrides") or {}),
    }
    base_cf = baseline_payload["widgets"]["cash_flow_run_rate"]
    mutation_levers = {
        k: v for k, v in levers.items() if k != DecumulationKeys.DP_PRECISION
    }
    in_mem_updates, capex_spec, notes = resolve_what_if_mutations(
        base_profile,
        mutation_levers,
        cash_flow=base_cf,
        persistence_target="ephemeral",
    )

    if not in_mem_updates and capex_spec is None:
        what_if_payload = baseline_payload
    else:
        what_if_payload = build_complete_dashboard_payload(
            db_path=db_path,
            profile_overrides=base_toolbar_overrides or None,
            in_memory_profile_updates=in_mem_updates,
            ephemeral_capex_items=[capex_spec] if capex_spec is not None else None,
        )

    public_profile_updates = {
        k: v for k, v in in_mem_updates.items() if not str(k).startswith("_ephemeral_")
    }
    base_det = baseline_payload["widgets"]["lifecycle_telemetry"]["stage_detection"]
    wi_det = what_if_payload["widgets"]["lifecycle_telemetry"]["stage_detection"]

    return {
        "effectively_retired": bool(base_det.get("is_retired_plan", False)),
        "what_if_effectively_retired": bool(wi_det.get("is_retired_plan", False)),
        "applied_profile_updates": public_profile_updates,
        "ephemeral_capex_item": capex_spec,
        "persistence_notes": notes,
        "baseline": {
            "real": _extract_what_if_mode_slice(baseline_payload, is_nominal=False),
            "nominal": _extract_what_if_mode_slice(baseline_payload, is_nominal=True),
        },
        "what_if": {
            "real": _extract_what_if_mode_slice(what_if_payload, is_nominal=False),
            "nominal": _extract_what_if_mode_slice(what_if_payload, is_nominal=True),
        },
    }


ALLOWED_EXTENDED_WHAT_IF_PROFILE_KEYS: frozenset[str] = frozenset({
    DecumulationKeys.BIRTH_YEAR, DecumulationKeys.SPOUSE_BIRTH_YEAR, DecumulationKeys.RETIREMENT_AGE, DecumulationKeys.SPOUSE_RETIREMENT_AGE,
    DecumulationKeys.PLAN_END_AGE, DecumulationKeys.SPOUSE_PLAN_END_AGE, DecumulationKeys.IS_RETIRED, DecumulationKeys.SPOUSE_IS_RETIRED,
    DecumulationKeys.HAS_PARTNER, "stage_override", DecumulationKeys.FILING_STATUS, DecumulationKeys.HOUSEHOLD_SIZE, DecumulationKeys.STATE,
    DecumulationKeys.STATE_TAX_RATE, DecumulationKeys.LOCAL_TAX_RATE, DecumulationKeys.FUTURE_STATE, DecumulationKeys.FUTURE_STATE_YEAR,
    DecumulationKeys.EXTEND_SALT_CAP, DecumulationKeys.ASSET_LOCATION_MODE, DecumulationKeys.ITEMIZED_DEDUCTION_MODE,
    DecumulationKeys.STARTING_PROPERTY_TAX_ANNUAL, DecumulationKeys.STARTING_MORTGAGE_INTEREST_ANNUAL, DecumulationKeys.STARTING_CHARITABLE_ANNUAL,
    DecumulationKeys.STARTING_MEDICAL_ANNUAL, DecumulationKeys.OVERRIDE_PROPERTY_TAX_ANNUAL, DecumulationKeys.OVERRIDE_MORTGAGE_INTEREST_ANNUAL,
    DecumulationKeys.OVERRIDE_CHARITABLE_ANNUAL, DecumulationKeys.OVERRIDE_MEDICAL_ANNUAL, DecumulationKeys.RETIREMENT_PLANNING_MODE,
    DecumulationKeys.RETIREMENT_SPEND_MODE, DecumulationKeys.PLANNED_RETIREMENT_SPEND, DecumulationKeys.BOOTSTRAP_THRESHOLD_MONTHS,
    DecumulationKeys.STARTING_NET_PAY_ANNUAL, DecumulationKeys.STARTING_TRAD_CONTRIB_ANNUAL, DecumulationKeys.STARTING_ROTH_HSA_CONTRIB_ANNUAL,
    DecumulationKeys.STARTING_SPENDING_ANNUAL, DecumulationKeys.JOINT_PAYCHECK_P1_SHARE_PCT, DecumulationKeys.SWR_TARGET_PCT,
    DecumulationKeys.SS_ANNUAL_FRA, DecumulationKeys.SS_CLAIM_AGE, DecumulationKeys.SPOUSE_SS_ANNUAL_FRA, DecumulationKeys.SPOUSE_SS_CLAIM_AGE,
    DecumulationKeys.PENSION_ANNUAL, DecumulationKeys.PENSION_START_AGE, DecumulationKeys.PENSION_END_AGE, DecumulationKeys.PENSION_HAS_COLA,
    DecumulationKeys.SPOUSE_PENSION_ANNUAL, DecumulationKeys.SPOUSE_PENSION_START_AGE, DecumulationKeys.SPOUSE_PENSION_END_AGE,
    DecumulationKeys.SPOUSE_PENSION_HAS_COLA, DecumulationKeys.ACA_BENCHMARK_PREMIUM, DecumulationKeys.PRIOR_2YR_MAGI, DecumulationKeys.PRIOR_1YR_MAGI,
    DecumulationKeys.LEGACY_TAX_RATE, DecumulationKeys.OPTIMIZATION_GOAL, DecumulationKeys.ENABLE_SEPP, DecumulationKeys.DO_CONVERSIONS,
    DecumulationKeys.EXTEND_SENIOR_BONUS, DecumulationKeys.INFLATION_RATE, DecumulationKeys.PROJECTION_DOLLARS_MODE,
    DecumulationKeys.SPENDING_POLICY, DecumulationKeys.SWR_ADJUSTMENT, DecumulationKeys.CHANGE_CAP_UPPER, DecumulationKeys.CHANGE_CAP_LOWER,
    DecumulationKeys.WITHDRAWAL_FLOOR, DecumulationKeys.MC_RUNS, DecumulationKeys.SLIPPAGE_RATE_PCT, DecumulationKeys.RETURN_HAIRCUT,
    DecumulationKeys.RETIREMENT_RETURN_BASIS, "trend_rule", "defensive_sweep_ticker", DecumulationKeys.TREND_STRATEGY_OVERRIDES,
})
_EXT_CAPEX_KEYS = frozenset({"defer_items", "exclude_item_ids", "add_items", "capex_items", "one_time_event"})


def _strict_capex_int(val: Any, label: str, *, min_val: Optional[int] = None) -> int:
    if isinstance(val, bool) or not isinstance(val, numbers.Integral): raise ValueError(f"{label} must be an integer.")
    out = int(val)
    if min_val is not None and out < min_val: raise ValueError(f"{label} ({out}) must be >= {min_val}.")
    return out

def _strict_capex_float(val: Any, label: str) -> float:
    if isinstance(val, bool) or not isinstance(val, numbers.Real): raise ValueError(f"{label} must be a finite number.")
    out = float(val)
    if not math.isfinite(out): raise ValueError(f"{label} must be finite.")
    return out

def _strict_capex_iso_date(val: Any, label: str) -> str:
    if not isinstance(val, str): raise ValueError(f"{label} must be an ISO YYYY-MM-DD date string.")
    clean = val.strip()
    if len(clean) != 10: raise ValueError(f"{label} must be exact YYYY-MM-DD format (got {val!r}).")
    datetime.strptime(clean, "%Y-%m-%d")
    return clean

def _merge_extended_capex_updates(base_items: List[Dict[str, Any]], base_profile: Mapping[str, Any], capex_updates: Mapping[str, Any]) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    if not isinstance(capex_updates, Mapping): raise ValueError("capex_updates must be a mapping.")
    unknown_ck = sorted(set(capex_updates.keys()) - _EXT_CAPEX_KEYS)
    if unknown_ck: raise ValueError(f"Unsupported capex_updates key(s): {unknown_ck}")
    active_ids = {int(it["id"]) for it in base_items if it.get("id") is not None}
    raw_excl = capex_updates.get("exclude_item_ids") or []
    if not isinstance(raw_excl, (list, tuple)): raise ValueError("exclude_item_ids must be a list of item IDs.")
    excl = {_strict_capex_int(x, "exclude_item_ids[]") for x in raw_excl}
    if excl - active_ids: raise ValueError(f"Unknown capex item id(s) in exclude_item_ids: {sorted(excl - active_ids)}.")
    items, deferred_ids, added_names = [dict(it) for it in base_items if int(it["id"]) not in excl], [], []
    remaining_ids = {int(it["id"]) for it in items if it.get("id") is not None}
    raw_defer = capex_updates.get("defer_items") or []
    if not isinstance(raw_defer, (list, tuple)): raise ValueError("defer_items must be a list.")
    for d in raw_defer:
        if not isinstance(d, Mapping) or "id" not in d: raise ValueError("Each defer_items entry must have integer 'id'.")
        did = _strict_capex_int(d["id"], "defer_items[].id")
        if did not in remaining_ids: raise ValueError(f"Unknown or excluded capex item id {did} in defer_items.")
        for it in items:
            if int(it["id"]) == did:
                if d.get("start_year") is not None: it["start_year"] = _strict_capex_int(d["start_year"], "defer_items[].start_year", min_val=1900)
                if d.get("target_date") is not None:
                    td = _strict_capex_iso_date(d["target_date"], "defer_items[].target_date"); it["target_date"], it["start_year"] = td, int(td[:4])
                deferred_ids.append(did)
    raw_adds = [*(capex_updates.get("add_items") or []), *(capex_updates.get("capex_items") or [])]
    for idx, raw_it in enumerate(raw_adds, start=1):
        if not isinstance(raw_it, Mapping): raise ValueError(f"capex add_items[{idx}] must be an object.")
        nm = str(raw_it.get("name") or "").strip()[:120]
        if not nm: raise ValueError(f"capex add_items[{idx}].name cannot be empty.")
        raw_cost = _strict_capex_float(raw_it.get("cost"), f"capex add_items[{idx}].cost")
        fsrc = normalize_capex_funding_source(raw_it.get("funding_source", "standard"), allow_default=False)
        own = normalize_capex_owner(raw_it.get("owner", "person_1"), allow_default=False)
        orig = str(raw_it.get("origin_type") or "planned_future").strip().lower()
        if orig not in ("planned_future", "pre_existing_asset"): raise ValueError(f"Invalid capex origin_type '{orig}'.")
        td_raw, sy_raw = raw_it.get("target_date"), raw_it.get("start_year")
        if td_raw is not None and td_raw != "": td_iso = _strict_capex_iso_date(td_raw, f"capex add_items[{idx}].target_date"); sy = int(td_iso[:4])
        elif sy_raw is not None: td_iso, sy = "", _strict_capex_int(sy_raw, f"capex add_items[{idx}].start_year", min_val=1900)
        else: raise ValueError(f"capex add_items[{idx}] requires 'start_year' or 'target_date'.")
        rec_yrs = _strict_capex_int(raw_it["recurrence_years"], f"capex add_items[{idx}].recurrence_years", min_val=1) if raw_it.get("recurrence_years") is not None else 0
        spend_delta = _strict_capex_float(raw_it["ongoing_annual_spend_delta"], f"capex add_items[{idx}].ongoing_annual_spend_delta") if raw_it.get("ongoing_annual_spend_delta") is not None else 0.0
        end_yr = _strict_capex_int(raw_it["end_year"], f"capex add_items[{idx}].end_year", min_val=1900) if raw_it.get("end_year") is not None else None
        max_cyc = _strict_capex_int(raw_it["max_cycles"], f"capex add_items[{idx}].max_cycles", min_val=1) if raw_it.get("max_cycles") is not None else None
        items.append({"id": -idx, "name": nm, "origin_type": orig, "funding_source": fsrc, "owner": own, "cost": round(-abs(raw_cost) if fsrc == "qcd" else raw_cost, 2), "start_year": sy, "target_date": td_iso, "recurrence_years": rec_yrs, "ongoing_annual_spend_delta": spend_delta, "end_year": end_yr, "max_cycles": max_cyc, "linked_transaction_id": None, "is_retired": False, "notes": ""})
        added_names.append(nm)
    if capex_updates.get("one_time_event") is not None:
        raw_ot = capex_updates["one_time_event"]
        if not isinstance(raw_ot, Mapping): raise ValueError("capex_updates.one_time_event must be an object.")
        unknown_ot = sorted(set(raw_ot.keys()) - {"name", "year", "amount"})
        if unknown_ot: raise ValueError(f"Unsupported capex_updates.one_time_event key(s): {unknown_ot}.")
        if abs(_strict_capex_float(raw_ot.get("amount"), "one_time_event.amount")) < 1.0: raise ValueError("one_time_event.amount magnitude must be >= $1.00.")
        _strict_capex_int(raw_ot.get("year"), "one_time_event.year", min_val=1900)
        _, ot_spec, _ = resolve_what_if_mutations(base_profile, {"one_time_event": raw_ot}, persistence_target="ephemeral")
        if ot_spec is None: raise ValueError("Invalid one_time_event specification.")
        ot_spec["id"] = -(len(raw_adds) + 1); items.append(ot_spec); added_names.append(str(ot_spec["name"]))
    return items, {"excluded_item_ids": sorted(excl), "deferred_item_ids": deferred_ids, "added_items": added_names, "effective_item_count": len(items)}

def evaluate_extended_what_if_scenario(*, profile_updates: Optional[Mapping[str, Any]] = None, portfolio_sleeves: Optional[Sequence[Mapping[str, Any]]] = None, portfolio_id: str = PRIMARY_PORTFOLIO_ID, capex_updates: Optional[Mapping[str, Any]] = None, run_monte_carlo: bool = False, mc_runs: Optional[int] = None, db_path: Optional[Union[str, Path]] = None) -> Dict[str, Any]:
    """Evaluates extended stateless What-If scenarios (profile fields, sleeves, CapEx/QCDs, Monte Carlo) with 0 SQLite writes."""
    raw_upd: Dict[str, Any] = {}
    if profile_updates is not None:
        if not isinstance(profile_updates, Mapping): raise ValueError("profile_updates must be a mapping.")
        unknown_keys = sorted(set(profile_updates.keys()) - ALLOWED_EXTENDED_WHAT_IF_PROFILE_KEYS)
        if unknown_keys: raise ValueError(f"Unsupported profile_updates key(s): {unknown_keys}")
        for k, v in profile_updates.items():
            if v is None and k not in ("stage_override", DecumulationKeys.FUTURE_STATE_YEAR): raise ValueError(f"profile_updates['{k}'] cannot be null.")
            if k == DecumulationKeys.STATE:
                st_code = str(v).strip().upper()
                if st_code not in DEFAULT_STATE_RATES_BY_CODE: raise ValueError(f"Invalid US state code '{v}'.")
                raw_upd[k] = st_code
            else: raw_upd[k] = v
    eff_mc_ovr = validate_mc_runs_int(mc_runs) if mc_runs is not None else (DEFAULT_MC_RUNS if run_monte_carlo else CALC_MIN_MC_RUNS)
    base_prof = dict(get_user_profile(db_path=db_path))
    curr_yr = user_today(str(raw_upd.get(DecumulationKeys.USER_TIMEZONE) or base_prof.get(DecumulationKeys.USER_TIMEZONE) or "America/New_York")).year
    clean_upd = validate_and_normalize_user_profile_fields(raw_upd, ref_year=curr_yr) if raw_upd else {}
    if DecumulationKeys.TREND_STRATEGY_OVERRIDES in raw_upd: clean_upd[DecumulationKeys.TREND_STRATEGY_OVERRIDES] = validate_and_merge_trend_strategies(raw_upd[DecumulationKeys.TREND_STRATEGY_OVERRIDES], strict=True)[0]
    if "defensive_sweep_ticker" in raw_upd: clean_upd["defensive_sweep_ticker"] = normalize_defensive_sweep_ticker(raw_upd["defensive_sweep_ticker"], strict=True)
    validate_merged_profile_horizons({**base_prof, **clean_upd}, curr_yr)
    eff_pid = str(portfolio_id or PRIMARY_PORTFOLIO_ID).strip() or PRIMARY_PORTFOLIO_ID
    validated_sleeves = validate_and_normalize_sleeve_rows(portfolio_sleeves, db_path=db_path) if portfolio_sleeves is not None else None
    if validated_sleeves is not None and eff_pid not in {str(p["id"]) for p in list_portfolios(db_path=db_path)}: raise LookupError(f"Portfolio '{eff_pid}' not found.")
    base_capex_items = list_capex_items(db_path=db_path)
    capex_override, capex_sum = _merge_extended_capex_updates(base_capex_items, base_prof, capex_updates) if capex_updates is not None else (None, {"excluded_item_ids": [], "deferred_item_ids": [], "added_items": [], "effective_item_count": len(base_capex_items)})
    base_payload = build_complete_dashboard_payload(db_path=db_path, in_memory_profile_updates={DecumulationKeys.MC_RUNS: eff_mc_ovr}, include_projections=True)
    if base_payload.get("market_price_freshness", {}).get("requires_initial_eod_sync") or base_payload.get("widgets", {}).get("decumulation_tax_projection", {}).get("requires_initial_eod_sync"): raise InvalidInputError("Download closing market prices before running What-If projections.")
    scen_payload = build_complete_dashboard_payload(db_path=db_path, in_memory_profile_updates={**clean_upd, DecumulationKeys.MC_RUNS: clean_upd.get(DecumulationKeys.MC_RUNS, eff_mc_ovr)}, capex_items_override=capex_override, in_memory_portfolio_sleeves=({eff_pid: validated_sleeves} if validated_sleeves is not None else None), include_projections=True)
    b_real, s_real = _extract_what_if_mode_slice(base_payload, is_nominal=False), _extract_what_if_mode_slice(scen_payload, is_nominal=False)
    b_nom, s_nom = _extract_what_if_mode_slice(base_payload, is_nominal=True), _extract_what_if_mode_slice(scen_payload, is_nominal=True)
    delta_real = {k: round(s_real["decumulation"][k] - b_real["decumulation"][k], 2) for k in ("median_ending_wealth", "median_after_tax_heir_wealth", "terminal_wealth_optimal", "lifetime_tax_optimal", "lifetime_friction_optimal", "survival_rate_pct")}
    delta_real.update({k: round(s_real["accumulation"][k] - b_real["accumulation"][k], 2) for k in ("annual_savings", "annual_spending")})
    return {"baseline": {"real": b_real, "nominal": b_nom, "retirement_basis": base_payload.get("retirement_basis")}, "scenario": {"real": s_real, "nominal": s_nom, "retirement_basis": scen_payload.get("retirement_basis")}, "delta": delta_real, "applied_profile_updates": clean_upd, "applied_sleeves": validated_sleeves, "applied_capex_summary": capex_sum, "scenario_trajectory_real": (scen_payload.get("widgets", {}).get("decumulation_tax_projection", {}).get("trajectory") or [])}

def _atomic_write_text_file(target_file: Path, text: str) -> None:
    atomic_write_private_text(target_file, text, symlink_error_cls=ValueError, symlink_message=f"Refusing to overwrite symlinked snapshot target '{target_file}'.")

def export_dashboard_snapshot(db_path: Optional[Union[str, Path]] = None, snapshot_path: Optional[Union[str, Path]] = None, gdrive_override_path: Optional[Union[str, Path]] = None) -> Dict[str, Any]:
    """Writes `dashboard_snapshot.json` atomically to local data dir and copies it to configured `gdrive_sync_path`."""
    payload = build_complete_dashboard_payload(db_path=db_path)
    if gdrive_override_path is not None:
        raw_gd_in: Any = os.fspath(gdrive_override_path) if isinstance(gdrive_override_path, os.PathLike) else gdrive_override_path
        gdrive_path_str = validate_gdrive_sync_path(raw_gd_in)
    else:
        raw_prof_gd = str(payload["user_profile"].get("gdrive_sync_path", "")).strip()
        gdrive_path_str = validate_gdrive_sync_path(raw_prof_gd) if raw_prof_gd else ""
    serialized = json.dumps(payload, indent=2)
    target_path = Path(snapshot_path) if snapshot_path is not None else get_default_snapshot_path()
    _atomic_write_text_file(target_path, serialized)
    gdrive_synced_to: Optional[str] = None
    if gdrive_path_str:
        gd_path = Path(gdrive_path_str)
        gd_file = (gd_path / "dashboard_snapshot.json") if gd_path.suffix.lower() != ".json" else gd_path
        _atomic_write_text_file(gd_file, serialized)
        gdrive_synced_to = str(gd_file)
    return {"local_snapshot_path": str(target_path), "gdrive_synced_to": gdrive_synced_to, "generated_at": payload["app"]["generated_at"], "state_revision": payload["system_state"]["state_revision"]}
