"""
Dual-Cadence Background Polling Scheduler for Ebenezer Money (`v0.6.0`, Decision 10).
Manages the two independent user-selected polling periods:
  1. Market Prices & Account Values Poll (`Daily` after NYSE `16:20 ET` settlement / `daily_update_time`, or `Manual`)
  2. Long-Term Projections & Heavy Calculations Poll (`Daily`, `1h`, `With Market Poll`, `Manual`)
"""

from datetime import date, datetime, timedelta, timezone
import logging
from pathlib import Path
import threading
from typing import Any, Dict, List, Optional, Set, Tuple, Union

from ebenezer.config import (
    DEFAULT_INTRADAY_POLL_INTERVAL,
    DEFAULT_MARKET_POLL_INTERVAL,
    DEFAULT_USER_TIMEZONE,
    DecumulationKeys,
    INTRADAY_POLL_INTERVALS,
    MARKET_POLL_INTERVALS,
    PROJECTION_POLL_INTERVALS,
    get_default_db_path,
)
from ebenezer.db.connection import (
    bump_state_revision,
    get_db_connection,
    get_system_state,
    update_polling_timestamp,
)
from ebenezer.db.profile_and_quotes import (
    get_user_profile,
    normalize_intraday_poll_interval,
)
from ebenezer.finance.corporate_action_guard import (
    PREOPEN_REPOLL_TIME_ET,
    list_due_corporate_action_repoll_tickers,
)
from ebenezer.finance.date_utils import (
    NYSE_TZ,
    compute_daily_eod_session_target_local,
    get_nyse_display_session_info,
    is_trading_day,
    resolve_user_zoneinfo,
)
from ebenezer.ingestion import sync_simplefin_transactions
from ebenezer.market_data import (
    compute_market_price_freshness,
    is_offline_market_mode,
    is_yahoo_rate_limited,
    is_yahoo_unreachable,
    refresh_all_market_data,
    refresh_intraday_quotes,
    trigger_market_poll,
    yahoo_live_requests_allowed,
)
from ebenezer.secrets_store import (
    has_simplefin_access_url,
    resolve_datafile_slug_for_db_path,
)
from ebenezer.snapshot_sync import export_dashboard_snapshot
from ebenezer.ticker_metadata import generate_or_refresh_ticker_metadata

logger = logging.getLogger(__name__)

SIMPLEFIN_ERROR_COOLDOWN_S: float = 900.0
_SIMPLEFIN_STATE_LOCK = threading.Lock()
_SIMPLEFIN_LAST_POLL_UTC: Dict[str, datetime] = {}
_SIMPLEFIN_COOLDOWN_UNTIL_UTC: Dict[str, datetime] = {}

_CORP_ACTION_REPOLL_LOCK = threading.Lock()
_CORP_ACTION_REPOLL_ATTEMPTED: Set[Tuple[str, str, str]] = set()


def reset_corporate_action_repoll_state() -> None:
    """Clears in-memory per-NYSE-session corporate-action pre-open re-poll state."""
    with _CORP_ACTION_REPOLL_LOCK:
        _CORP_ACTION_REPOLL_ATTEMPTED.clear()


def reset_simplefin_poll_state() -> None:
    """Clears in-memory SimpleFIN attempt/cooldown and corporate-action re-poll state."""
    with _SIMPLEFIN_STATE_LOCK:
        _SIMPLEFIN_LAST_POLL_UTC.clear()
        _SIMPLEFIN_COOLDOWN_UNTIL_UTC.clear()
    reset_corporate_action_repoll_state()


def _parse_iso_utc(ts_str: Optional[str]) -> Optional[datetime]:
    if not ts_str or not isinstance(ts_str, str):
        return None
    s = ts_str.strip()
    if not s:
        return None
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(s)
    except ValueError:
        return None
    if dt.tzinfo is None or dt.tzinfo.utcoffset(dt) is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _has_daily_update_time_arrived(
    now_utc: datetime,
    last_poll_utc: Optional[datetime],
    expected_settled_iso: str,
    daily_time_str: str,
    user_timezone: str = DEFAULT_USER_TIMEZONE,
) -> bool:
    """
    Returns True when the household's wall-clock time in `user_timezone` has reached
    `daily_update_time` after NYSE closing settlement (`16:20 ET`, or `13:20 ET` on early-close days)
    for `expected_settled_iso` and `last_poll_utc` has not already polled since that target.
    """
    try:
        if now_utc.tzinfo is None or now_utc.tzinfo.utcoffset(now_utc) is None:
            eff_now = now_utc.replace(tzinfo=timezone.utc)
        else:
            eff_now = now_utc.astimezone(timezone.utc)
        expected_dt = date.fromisoformat(expected_settled_iso)
        settled_utc, session_target = compute_daily_eod_session_target_local(
            expected_dt,
            daily_time_str,
            user_timezone,
        )
        if eff_now < settled_utc:
            return False

        th = session_target.hour
        tm = session_target.minute
        if ":" in daily_time_str:
            th, tm = [int(p) for p in daily_time_str.strip().split(":", 1)]
        user_tz = resolve_user_zoneinfo(user_timezone)
        user_now = eff_now.astimezone(user_tz)
        settled_local = settled_utc.astimezone(user_tz)
        if eff_now < session_target:
            return False
        if last_poll_utc is None:
            return True

        eff_last = (
            last_poll_utc.replace(tzinfo=timezone.utc)
            if (last_poll_utc.tzinfo is None or last_poll_utc.tzinfo.utcoffset(last_poll_utc) is None)
            else last_poll_utc.astimezone(timezone.utc)
        )
        if eff_last < session_target:
            return True

        if user_now.date() > settled_local.date():
            today_target = datetime(
                user_now.year,
                user_now.month,
                user_now.day,
                th,
                tm,
                tzinfo=user_tz,
            )
            if eff_now < today_target:
                return False
            if eff_last < today_target:
                return True

        return (eff_now - eff_last).total_seconds() >= 3600.0
    except Exception:
        return last_poll_utc is None or (now_utc - last_poll_utc).total_seconds() >= 3600.0


def evaluate_and_run_due_polls(
    force_market: bool = False,
    force_projection: bool = False,
    db_path: Optional[Union[str, Path]] = None,
    snapshot_path: Optional[Union[str, Path]] = None,
    now_utc: Optional[datetime] = None,
) -> Dict[str, Any]:
    """
    Evaluates whether either the Market Poll (`Daily` / `Manual`) or the Projection Poll is due
    based on the user's selected cadences or explicit force flags.
    """
    profile = get_user_profile(db_path=db_path)
    sys_state = get_system_state(db_path=db_path)
    if now_utc is None:
        now = datetime.now(timezone.utc)
    elif now_utc.tzinfo is None or now_utc.tzinfo.utcoffset(now_utc) is None:
        now = now_utc.replace(tzinfo=timezone.utc)
    else:
        now = now_utc.astimezone(timezone.utc)

    raw_mkt_cadence = str(profile.get("market_poll_interval") or DEFAULT_MARKET_POLL_INTERVAL).strip()
    mkt_cadence = "Manual" if raw_mkt_cadence.lower() in ("manual", "disabled") else "Daily"
    intraday_cadence = normalize_intraday_poll_interval(
        profile.get("intraday_poll_interval", DEFAULT_INTRADAY_POLL_INTERVAL),
        strict=False,
    )
    proj_cadence = str(profile.get("projection_poll_interval", "Daily"))

    mkt_sec = MARKET_POLL_INTERVALS.get(mkt_cadence, 86400)
    intraday_sec = INTRADAY_POLL_INTERVALS.get(intraday_cadence)
    proj_sec = PROJECTION_POLL_INTERVALS.get(proj_cadence, 86400)

    last_mkt = _parse_iso_utc(sys_state.get("last_market_poll_at"))
    last_proj = _parse_iso_utc(sys_state.get("last_projection_poll_at"))

    sfin_on = bool(profile.get("enable_simplefin", False))
    slug = resolve_datafile_slug_for_db_path(db_path=db_path)
    has_sfin_creds = has_simplefin_access_url(slug)

    skipped_sources: List[str] = []
    if not sfin_on and has_sfin_creds:
        skipped_sources.append("simplefin")

    sfin_ready = False
    if sfin_on and has_sfin_creds:
        with get_db_connection(db_path=db_path, write=False) as rconn:
            mapped_row = rconn.execute(
                """
                SELECT 1 FROM accounts
                WHERE COALESCE(is_closed, 0) = 0
                  AND simplefin_account_id IS NOT NULL
                  AND TRIM(simplefin_account_id) != ''
                LIMIT 1
                """
            ).fetchone()
            sfin_ready = mapped_row is not None

    freshness = compute_market_price_freshness(
        db_path=db_path,
        sys_state=sys_state,
        profile=profile,
        now_utc=now,
    )
    expected_settled_iso = str(freshness["expected_eod_date"])
    latest_eod_iso = str(freshness.get("latest_eod_date") or "")
    needs_cold_boot = bool(freshness.get("requires_initial_eod_sync") or not latest_eod_iso)
    daily_time_str = str(profile.get("daily_update_time") or "16:30").strip()
    user_tz_name = str(profile.get(DecumulationKeys.USER_TIMEZONE) or DEFAULT_USER_TIMEZONE).strip()

    if mkt_cadence == "Manual" or mkt_sec <= 0:
        market_schedule_due = bool(force_market)
        sfin_schedule_due = bool(force_market)
    else:
        if force_market:
            market_schedule_due = True
        elif needs_cold_boot:
            market_schedule_due = (
                last_mkt is None
                or (now - last_mkt).total_seconds() >= 900.0
                or _has_daily_update_time_arrived(
                    now, last_mkt, expected_settled_iso, daily_time_str, user_tz_name
                )
            )
        elif latest_eod_iso < expected_settled_iso:
            market_schedule_due = _has_daily_update_time_arrived(
                now, last_mkt, expected_settled_iso, daily_time_str, user_tz_name
            )
        else:
            market_schedule_due = False

        sfin_schedule_due = bool(
            force_market
            or market_schedule_due
            or _has_daily_update_time_arrived(
                now, last_mkt, expected_settled_iso, daily_time_str, user_tz_name
            )
        )

    yahoo_blocked = bool(not force_market and not yahoo_live_requests_allowed())
    if market_schedule_due and yahoo_blocked:
        logger.info(
            "Skipping automatic market poll while Yahoo Finance is rate-limited or temporarily unreachable."
        )

    market_data_due = bool(market_schedule_due and not yahoo_blocked)

    sfin_key = str((Path(db_path) if db_path is not None else get_default_db_path()).resolve())
    sfin_cadence_sec = max(mkt_sec, 0) if mkt_sec > 0 else 86400
    with _SIMPLEFIN_STATE_LOCK:
        err_until = _SIMPLEFIN_COOLDOWN_UNTIL_UTC.get(sfin_key)
        last_sf = _SIMPLEFIN_LAST_POLL_UTC.get(sfin_key)
    sfin_in_cooldown = False
    if not force_market:
        if (
            err_until is not None
            and (err_until - timedelta(seconds=SIMPLEFIN_ERROR_COOLDOWN_S)) <= now < err_until
        ):
            sfin_in_cooldown = True
        elif last_sf is not None and 0.0 <= (now - last_sf).total_seconds() < float(sfin_cadence_sec):
            sfin_in_cooldown = True

    sfin_due = bool(sfin_schedule_due and sfin_ready and not sfin_in_cooldown)
    mkt_due = bool(market_data_due or sfin_due)

    proj_due = (
        force_projection
        or (mkt_cadence == "Daily" and mkt_due)
        or (proj_sec == -1 and mkt_due)
        or (proj_sec > 0 and (last_proj is None or (now - last_proj).total_seconds() >= proj_sec))
    )

    market_result = None
    corporate_action_repolled = False
    corporate_action_repoll_result = None
    intraday_result = None
    intraday_polled = False
    simplefin_result = None
    projection_result = None
    refreshed_sources: List[str] = []

    if mkt_due:
        if market_data_due:
            market_result = trigger_market_poll(db_path=db_path, now_utc=now)
            if isinstance(market_result, dict):
                refreshed_sources = list(market_result.get("refreshed_sources") or [])
        if sfin_due:
            try:
                rev_before_sfin = int(get_system_state(db_path=db_path)["state_revision"])
                simplefin_result = sync_simplefin_transactions(db_path=db_path, slug=slug)
                with _SIMPLEFIN_STATE_LOCK:
                    _SIMPLEFIN_LAST_POLL_UTC[sfin_key] = now
                    _SIMPLEFIN_COOLDOWN_UNTIL_UTC.pop(sfin_key, None)
                refreshed_sources.append("simplefin")
                if not market_data_due:
                    rev_after_sfin = int(get_system_state(db_path=db_path)["state_revision"])
                    if rev_after_sfin == rev_before_sfin:
                        bump_state_revision("poll_simplefin", db_path=db_path)
            except Exception as exc:
                with _SIMPLEFIN_STATE_LOCK:
                    _SIMPLEFIN_COOLDOWN_UNTIL_UTC[sfin_key] = now + timedelta(
                        seconds=SIMPLEFIN_ERROR_COOLDOWN_S
                    )
                logger.warning("Failed to sync SimpleFIN accounts during scheduled poll: %s", exc)
        if mkt_cadence == "Daily" and market_data_due:
            try:
                meta_res = generate_or_refresh_ticker_metadata(db_path=db_path)
                if isinstance(market_result, dict):
                    market_result["ticker_metadata_count"] = len(meta_res)
            except Exception as exc:
                logger.warning("Failed to refresh ticker metadata during daily poll: %s", exc)
    else:
        display_info = get_nyse_display_session_info(now)
        if (
            display_info["is_open_or_settling"]
            and intraday_sec is not None
            and not needs_cold_boot
            and not yahoo_blocked
            and not is_offline_market_mode()
        ):
            intraday_result = refresh_intraday_quotes(
                db_path=db_path,
                max_age_seconds=int(intraday_sec),
                now_utc=now,
            )
            intraday_polled = bool(intraday_result.get("updated"))
            if intraday_polled:
                refreshed_sources.append("yahoo_intraday")

    nyse_now = now.astimezone(NYSE_TZ)
    nyse_date = nyse_now.date()
    nyse_date_iso = nyse_date.isoformat()
    if (
        mkt_cadence == "Daily"
        and not market_data_due
        and not needs_cold_boot
        and is_trading_day(nyse_date)
        and nyse_now.time() >= PREOPEN_REPOLL_TIME_ET
    ):
        due_candidates = list_due_corporate_action_repoll_tickers(
            db_path=db_path,
            profile=profile,
            now_utc=now,
        )
        with _CORP_ACTION_REPOLL_LOCK:
            stale_repoll_keys = [
                item
                for item in _CORP_ACTION_REPOLL_ATTEMPTED
                if item[0] == sfin_key and item[1] < nyse_date_iso
            ]
            for sk in stale_repoll_keys:
                _CORP_ACTION_REPOLL_ATTEMPTED.discard(sk)
            due_corp_syms = [
                sym
                for sym in due_candidates
                if (sfin_key, nyse_date_iso, sym) not in _CORP_ACTION_REPOLL_ATTEMPTED
            ]
        if due_corp_syms and not is_offline_market_mode() and yahoo_live_requests_allowed():
            corporate_action_repoll_result = refresh_all_market_data(
                db_path=db_path,
                only_tickers=due_corp_syms,
                now_utc=now,
                bump_revision=True,
            )
            corporate_action_repolled = True
            failed_corp = set(corporate_action_repoll_result.get("failed_tickers") or ())
            with _CORP_ACTION_REPOLL_LOCK:
                for sym_done in due_corp_syms:
                    if sym_done not in failed_corp:
                        _CORP_ACTION_REPOLL_ATTEMPTED.add((sfin_key, nyse_date_iso, sym_done))
            if corporate_action_repoll_result.get("updated"):
                refreshed_sources.append("yahoo_corporate_action_repoll")
                try:
                    meta_res_corp = generate_or_refresh_ticker_metadata(db_path=db_path)
                    corporate_action_repoll_result["ticker_metadata_count"] = len(meta_res_corp)
                except Exception as exc:
                    logger.warning(
                        "Failed to refresh ticker metadata after corporate-action re-poll: %s",
                        exc,
                    )
                if proj_cadence != "Manual" and not proj_due:
                    export_dashboard_snapshot(db_path=db_path, snapshot_path=snapshot_path)

    if proj_due:
        state_after = update_polling_timestamp("projection", db_path=db_path)
        snap_info = export_dashboard_snapshot(db_path=db_path, snapshot_path=snapshot_path)
        projection_result = {
            "poll_type": "projection",
            "as_of": state_after["last_projection_poll_at"],
            "state_revision": state_after["state_revision"],
            "snapshot": snap_info,
        }

    final_state = get_system_state(db_path=db_path)
    return {
        "market_polled": mkt_due,
        "corporate_action_repolled": corporate_action_repolled,
        "intraday_polled": intraday_polled,
        "projection_polled": proj_due,
        "market_poll_interval": mkt_cadence,
        "intraday_poll_interval": intraday_cadence,
        "projection_poll_interval": proj_cadence,
        "enable_simplefin": sfin_on,
        "refreshed_sources": refreshed_sources,
        "skipped_sources": skipped_sources,
        "last_market_poll_at": final_state["last_market_poll_at"],
        "last_projection_poll_at": final_state["last_projection_poll_at"],
        "state_revision": final_state["state_revision"],
        "rate_limited": is_yahoo_rate_limited(),
        "network_unreachable": is_yahoo_unreachable(),
        "market_result": market_result,
        "corporate_action_repoll_result": corporate_action_repoll_result,
        "intraday_result": intraday_result,
        "simplefin_result": simplefin_result,
        "projection_result": projection_result,
    }
