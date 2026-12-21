"""
Calendar and IANA household time zone utilities alongside NYSE session and settlement helpers.
"""

import datetime
from functools import lru_cache
import math
import numbers
import re
from typing import Any, Dict, FrozenSet, List, Optional, Tuple
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError, available_timezones

from ebenezer.config import DEFAULT_USER_TIMEZONE, USER_TIMEZONE_MAX_LEN

NYSE_TZ = ZoneInfo("America/New_York")

_GEOGRAPHIC_IANA_PREFIXES: Tuple[str, ...] = (
    "Africa/",
    "America/",
    "Antarctica/",
    "Arctic/",
    "Asia/",
    "Atlantic/",
    "Australia/",
    "Europe/",
    "Indian/",
    "Pacific/",
)

_LEGACY_IANA_ALIASES: Dict[str, str] = {
    "UTC": "UTC",
    "Etc/UTC": "UTC",
    "US/Eastern": "America/New_York",
    "US/Central": "America/Chicago",
    "US/Mountain": "America/Denver",
    "US/Arizona": "America/Phoenix",
    "US/Pacific": "America/Los_Angeles",
    "US/Alaska": "America/Anchorage",
    "US/Hawaii": "Pacific/Honolulu",
}

_RAW_OFFSET_RE = re.compile(r"^(?:[+-]|(?:UTC|GMT)[+-])", re.IGNORECASE)

VALID_IANA_TIMEZONES: FrozenSet[str] = frozenset(
    {"UTC"}
    | {
        tz
        for tz in available_timezones()
        if tz.startswith(_GEOGRAPHIC_IANA_PREFIXES)
        and not tz.startswith(("posix/", "right/"))
        and "\\" not in tz
        and ".." not in tz
        and "//" not in tz
    }
)


@lru_cache(maxsize=512)
def _load_cached_zoneinfo(canonical_tz: str) -> ZoneInfo:
    return ZoneInfo(canonical_tz)


def validate_user_timezone(raw: Any) -> str:
    """
    Validates and normalizes a household IANA time zone identifier (`<= 64` ASCII chars).
    Rejects booleans, non-strings, blanks, whitespace, path traversal (`\\`, `..`, `//`, leading/trailing `/`),
    `posix/*` and `right/*` namespaces, raw UTC/GMT offsets (`+05:00`, `UTC-7`, `GMT+2`),
    POSIX `Etc/GMT*` zones, and single-token abbreviations (`EST`, `MST`, `PST8PDT`, `Factory`, `localtime`).
    Normalizes `"Etc/UTC"` -> `"UTC"` and legacy `US/*` links to canonical IANA identifiers.
    """
    if isinstance(raw, bool) or not isinstance(raw, str):
        raise ValueError("user_timezone must be a valid IANA time zone string.")
    if len(raw) > USER_TIMEZONE_MAX_LEN:
        raise ValueError(
            f"user_timezone must be at most {USER_TIMEZONE_MAX_LEN} characters."
        )
    clean = raw.strip()
    if not clean:
        raise ValueError("user_timezone cannot be empty or whitespace.")
    if not clean.isascii() or any(
        ch.isspace() or ord(ch) < 32 or ord(ch) == 127 for ch in clean
    ):
        raise ValueError(
            f"Invalid user_timezone '{raw}'. Expected a canonical ASCII IANA time zone."
        )
    if (
        "\\" in clean
        or ".." in clean
        or "//" in clean
        or clean.startswith("/")
        or clean.endswith("/")
        or clean.startswith(("posix/", "right/", "Etc/GMT"))
        or _RAW_OFFSET_RE.match(clean)
    ):
        raise ValueError(
            f"Invalid user_timezone '{clean}'. Use a geographic IANA time zone (for example 'America/New_York') or 'UTC'."
        )
    normalized = _LEGACY_IANA_ALIASES.get(clean, clean)
    if normalized not in VALID_IANA_TIMEZONES:
        raise ValueError(
            f"Invalid user_timezone '{clean}'. Use a geographic IANA time zone (for example 'America/New_York') or 'UTC'."
        )
    try:
        _load_cached_zoneinfo(normalized)
    except (ZoneInfoNotFoundError, KeyError, ValueError) as exc:
        raise ValueError(f"Unknown IANA time zone '{normalized}'.") from exc
    return normalized


def resolve_user_zoneinfo(tz_name: Optional[str] = None) -> ZoneInfo:
    """Resolves `tz_name` (defaulting to `America/New_York` when `None` or blank) to a `ZoneInfo`."""
    if tz_name is None or (isinstance(tz_name, str) and not tz_name.strip()):
        return _load_cached_zoneinfo(DEFAULT_USER_TIMEZONE)
    return _load_cached_zoneinfo(validate_user_timezone(tz_name))


def get_nth_weekday_of_month(year: int, month: int, weekday: int, n: int) -> datetime.date:
    """
    Returns the n-th weekday of a given month (0 = Monday, 3 = Thursday, etc.).
    If n is negative (e.g. -1), returns the last occurrence in the month.
    """
    if n > 0:
        first_day = datetime.date(year, month, 1)
        days_offset = (weekday - first_day.weekday()) % 7
        target_date = first_day + datetime.timedelta(days=days_offset)
        return target_date + datetime.timedelta(weeks=n - 1)
    if month == 12:
        last_day = datetime.date(year + 1, 1, 1) - datetime.timedelta(days=1)
    else:
        last_day = datetime.date(year, month + 1, 1) - datetime.timedelta(days=1)
    days_offset = (last_day.weekday() - weekday) % 7
    return last_day - datetime.timedelta(days=days_offset)


def get_observed_holiday(target_date: datetime.date, new_years_special: bool = False) -> List[datetime.date]:
    """
    Applies standard NYSE holiday observation rules:
    - Sunday holiday is observed on Monday.
    - Saturday holiday is observed on Friday (except New Year's Day on Saturday).
    """
    wday = target_date.weekday()
    if wday == 5:
        if new_years_special:
            return []
        return [target_date - datetime.timedelta(days=1)]
    if wday == 6:
        return [target_date + datetime.timedelta(days=1)]
    return [target_date]


def _good_friday_for_year(year: int) -> datetime.date:
    """Computes Good Friday (Easter Sunday minus 2 days) via the Gregorian Computus."""
    a = year % 19
    b, c = divmod(year, 100)
    d, e = divmod(b, 4)
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i, k = divmod(c, 4)
    l = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * l) // 451
    month, day = divmod(h + l - 7 * m + 114, 31)
    easter_sunday = datetime.date(year, month, day + 1)
    return easter_sunday - datetime.timedelta(days=2)


def is_nyse_holiday(dt: datetime.date) -> bool:
    """Returns True if the given date is an official NYSE market holiday."""
    year = dt.year

    if dt in get_observed_holiday(datetime.date(year, 1, 1), new_years_special=True):
        return True
    if year >= 2022 and dt in get_observed_holiday(datetime.date(year, 6, 19)):
        return True
    if dt in get_observed_holiday(datetime.date(year, 7, 4)):
        return True
    if dt in get_observed_holiday(datetime.date(year, 12, 25)):
        return True

    if year >= 1998 and dt == get_nth_weekday_of_month(year, 1, 0, 3):
        return True
    if year >= 1971 and dt == get_nth_weekday_of_month(year, 2, 0, 3):
        return True
    if year >= 1971 and dt == get_nth_weekday_of_month(year, 5, 0, -1):
        return True
    if dt == get_nth_weekday_of_month(year, 9, 0, 1):
        return True
    if dt == get_nth_weekday_of_month(year, 11, 3, 4):
        return True
    if dt == _good_friday_for_year(year):
        return True
    return False


def is_trading_day(dt: datetime.date) -> bool:
    """Returns True if the given date is an NYSE trading day."""
    if dt.weekday() >= 5:
        return False
    return not is_nyse_holiday(dt)


def is_nyse_early_close_day(dt: datetime.date) -> bool:
    """
    Returns True if `dt` is an official NYSE `13:00 ET` early-close session:
      - Day after Thanksgiving (Friday after the 4th Thursday of November, `year >= 1992`)
      - Weekday December 24 when NYSE is open
      - Weekday July 3 when NYSE is open and July 4 is not Saturday
    """
    if not is_trading_day(dt):
        return False
    if dt.year >= 1992 and dt.month == 11:
        black_friday = get_nth_weekday_of_month(dt.year, 11, 3, 4) + datetime.timedelta(days=1)
        if dt == black_friday:
            return True
    if dt.month == 12 and dt.day == 24:
        return True
    if dt.month == 7 and dt.day == 3 and datetime.date(dt.year, 7, 4).weekday() != 5:
        return True
    return False


def get_nyse_regular_session_bounds(
    dt: datetime.date,
) -> Tuple[datetime.datetime, datetime.datetime]:
    """Returns `(09:30 ET, 13:00 ET | 16:00 ET)` regular equity session bounds in `NYSE_TZ`."""
    open_dt = datetime.datetime.combine(dt, datetime.time(9, 30), tzinfo=NYSE_TZ)
    close_time = datetime.time(13, 0) if is_nyse_early_close_day(dt) else datetime.time(16, 0)
    close_dt = datetime.datetime.combine(dt, close_time, tzinfo=NYSE_TZ)
    return open_dt, close_dt


def get_next_trading_day(dt: datetime.date) -> datetime.date:
    """Returns the next official NYSE trading day strictly after dt."""
    next_day = dt + datetime.timedelta(days=1)
    while not is_trading_day(next_day):
        next_day += datetime.timedelta(days=1)
    return next_day


def _normalize_nyse_dt(dt: datetime.datetime) -> datetime.datetime:
    """Normalizes naive datetimes as UTC, then converts any datetime to America/New_York."""
    if dt.tzinfo is None or dt.tzinfo.utcoffset(dt) is None:
        dt = dt.replace(tzinfo=datetime.timezone.utc)
    return dt.astimezone(NYSE_TZ)


def get_most_recent_trading_close(now_dt: datetime.datetime | None = None) -> datetime.datetime:
    """Returns the most recent NYSE market close (`13:00` or `16:00` America/New_York) as a timezone-aware datetime."""
    eff_dt = now_dt if now_dt is not None else datetime.datetime.now(datetime.timezone.utc)
    local_dt = _normalize_nyse_dt(eff_dt)
    current_date = local_dt.date()
    _, today_close = get_nyse_regular_session_bounds(current_date)
    if is_trading_day(current_date) and local_dt >= today_close:
        return today_close
    check_date = current_date - datetime.timedelta(days=1)
    while not is_trading_day(check_date):
        check_date -= datetime.timedelta(days=1)
    return get_nyse_regular_session_bounds(check_date)[1]


def get_nyse_settlement_utc(
    session_date: datetime.date,
    *,
    settlement_buffer_minutes: int = 20,
) -> datetime.datetime:
    """
    Returns the UTC settlement instant for NYSE `session_date`:
    `13:20 ET` on official `13:00 ET` early-close days, or `16:20 ET` on regular sessions.
    """
    _, close_dt = get_nyse_regular_session_bounds(session_date)
    return close_dt.astimezone(datetime.timezone.utc) + datetime.timedelta(
        minutes=settlement_buffer_minutes
    )


def get_nyse_display_session_info(
    now_dt: datetime.datetime | None = None,
    *,
    settlement_buffer_minutes: int = 20,
) -> Dict[str, Any]:
    """
    Computes NYSE display-session state for `Market & Holdings Today` and freshness badges:
      - `is_open_session`: `09:30 ET <= local_dt < close_dt` on a trading day
      - `is_settling_window`: `close_dt <= local_dt < close_dt + 20m` on a trading day
      - `is_open_or_settling`: `09:30 ET <= local_dt < close_dt + 20m` on a trading day
      - `active_display_session_iso`: today (`nyse_date_iso`) once `>= 09:30 ET` on a trading day,
        otherwise `get_latest_settled_trading_date(...)`.
    """
    eff_dt = now_dt if now_dt is not None else datetime.datetime.now(datetime.timezone.utc)
    local_dt = _normalize_nyse_dt(eff_dt)
    current_date = local_dt.date()
    nyse_date_iso = current_date.isoformat()
    trading_day = is_trading_day(current_date)
    early_close = is_nyse_early_close_day(current_date)
    open_dt, close_dt = get_nyse_regular_session_bounds(current_date)
    settle_dt = get_nyse_settlement_utc(
        current_date, settlement_buffer_minutes=settlement_buffer_minutes
    ).astimezone(NYSE_TZ)

    is_pre_market = bool(trading_day and local_dt < open_dt)
    is_open_session = bool(trading_day and open_dt <= local_dt < close_dt)
    is_settling_window = bool(trading_day and close_dt <= local_dt < settle_dt)
    is_open_or_settling = bool(trading_day and open_dt <= local_dt < settle_dt)

    settled_dt = get_latest_settled_trading_date(
        local_dt, settlement_buffer_minutes=settlement_buffer_minutes
    )
    expected_eod_date = settled_dt.isoformat()

    if trading_day and local_dt >= open_dt:
        active_session_dt = current_date
    else:
        active_session_dt = settled_dt

    active_open_dt, active_close_dt = get_nyse_regular_session_bounds(active_session_dt)
    return {
        "nyse_date_iso": nyse_date_iso,
        "expected_eod_date": expected_eod_date,
        "is_trading_day": trading_day,
        "is_early_close": early_close,
        "is_pre_market": is_pre_market,
        "is_open_session": is_open_session,
        "is_settling_window": is_settling_window,
        "is_open_or_settling": is_open_or_settling,
        "active_display_session_iso": active_session_dt.isoformat(),
        "session_start_ts": int(active_open_dt.timestamp()),
        "session_end_ts": int(active_close_dt.timestamp()),
    }


def get_latest_settled_trading_date(
    now_dt: datetime.datetime | None = None,
    *,
    settlement_buffer_minutes: int = 20,
) -> datetime.date:
    """
    Returns the latest NYSE trading session date whose closing bar has settled
    (`get_most_recent_trading_close(now_dt)` plus a `16:20 ET` / `13:20 ET` post-close
    settlement buffer, so `16:05 ET` on a trading day still expects the prior session's close).
    """
    eff_dt = now_dt if now_dt is not None else datetime.datetime.now(datetime.timezone.utc)
    local_dt = _normalize_nyse_dt(eff_dt)
    recent_close = get_most_recent_trading_close(local_dt)
    settled_utc = get_nyse_settlement_utc(
        recent_close.date(), settlement_buffer_minutes=settlement_buffer_minutes
    )
    if local_dt.astimezone(datetime.timezone.utc) >= settled_utc:
        return recent_close.date()
    prior_close = get_most_recent_trading_close(recent_close - datetime.timedelta(minutes=1))
    return prior_close.date()


def count_trading_days_after(
    after_date: datetime.date,
    through_date: datetime.date,
) -> int:
    """Counts official NYSE trading days (`is_trading_day`) strictly in `(after_date, through_date]`."""
    if after_date >= through_date:
        return 0
    count = 0
    cursor = after_date + datetime.timedelta(days=1)
    while cursor <= through_date:
        if is_trading_day(cursor):
            count += 1
        cursor += datetime.timedelta(days=1)
    return count



def get_nyse_date(dt: datetime.datetime) -> datetime.date:
    """Converts a datetime (treating naive as UTC) to the NYSE local calendar date."""
    return _normalize_nyse_dt(dt).date()


def eastern_today(now_utc: datetime.datetime | None = None) -> datetime.date:
    """Returns the current calendar date in `America/New_York` (`NYSE_TZ`), treating naive datetimes as UTC."""
    if now_utc is not None:
        return _normalize_nyse_dt(now_utc).date()
    return datetime.datetime.now(NYSE_TZ).date()



def compute_daily_eod_session_target_local(
    session_dt: datetime.date,
    daily_time_str: str = "16:30",
    user_timezone: Optional[str] = DEFAULT_USER_TIMEZONE,
) -> Tuple[datetime.datetime, datetime.datetime]:
    """
    Computes `(settled_utc, session_target_local)` for `session_dt`:
      - `settled_utc`: NYSE closing settlement (`16:20 ET`, or `13:20 ET` on early-close days) in UTC.
      - `session_target_local`: `max(candidate_daily_time_local, settled_utc.astimezone(user_tz))` in `user_tz`,
        where `candidate_daily_time_local` applies `HH:MM` (`daily_time_str`) on `settled_utc.astimezone(user_tz).date()`.
    """
    if not isinstance(session_dt, datetime.date) or isinstance(session_dt, datetime.datetime):
        raise ValueError(f"session_dt must be a datetime.date, got {type(session_dt).__name__}.")
    clean_time = str(daily_time_str or "").strip()
    if ":" not in clean_time:
        raise ValueError(f"daily_time_str must be 'HH:MM', got {daily_time_str!r}.")
    parts = clean_time.split(":", 1)
    try:
        th = int(parts[0])
        tm = int(parts[1])
    except ValueError as exc:
        raise ValueError(f"daily_time_str must be 'HH:MM', got {daily_time_str!r}.") from exc
    if not (0 <= th <= 23 and 0 <= tm <= 59):
        raise ValueError(f"daily_time_str out of 00:00..23:59 range: {daily_time_str!r}.")
    settled_utc = get_nyse_settlement_utc(session_dt)
    user_tz = resolve_user_zoneinfo(user_timezone)
    settled_local = settled_utc.astimezone(user_tz)
    candidate_target = datetime.datetime(
        settled_local.year,
        settled_local.month,
        settled_local.day,
        th,
        tm,
        tzinfo=user_tz,
    )
    return settled_utc, max(candidate_target, settled_local)


def user_today(
    user_timezone: Optional[str] = None,
    now_utc: datetime.datetime | None = None,
) -> datetime.date:
    """
    Returns the current calendar date in the household's IANA time zone
    (`America/New_York` when `user_timezone` is `None` or blank), treating naive `now_utc` as UTC.
    """
    tz = resolve_user_zoneinfo(user_timezone)
    if now_utc is not None:
        eff_dt = now_utc
        if eff_dt.tzinfo is None or eff_dt.tzinfo.utcoffset(eff_dt) is None:
            eff_dt = eff_dt.replace(tzinfo=datetime.timezone.utc)
        return eff_dt.astimezone(tz).date()
    return datetime.datetime.now(tz).date()


def user_today_iso(
    user_timezone: Optional[str] = None,
    now_utc: datetime.datetime | None = None,
) -> str:
    """Returns `user_today(user_timezone, now_utc).isoformat()` (`YYYY-MM-DD`)."""
    return user_today(user_timezone, now_utc).isoformat()


def add_years_clamped(dt: datetime.date, years: int) -> datetime.date:
    """Adds `years` calendar years to `dt`, clamping Feb 29 to Feb 28 on non-leap years."""
    target_year = dt.year + int(years)
    try:
        return dt.replace(year=target_year)
    except ValueError:
        return dt.replace(year=target_year, day=28)


def validate_birth_year_int(
    raw_val: Any,
    col_name: str,
    ref_year: Optional[int] = None,
    *,
    user_timezone: Optional[str] = None,
) -> int:
    """
    Canonical 4-digit birth-year validator (`ref_year - 120 <= yr <= ref_year - 18`),
    rejecting booleans, strings, nulls, and non-integers (`DRY-12`, `MF-43`).
    """
    if raw_val is None or isinstance(raw_val, bool) or not isinstance(raw_val, numbers.Real):
        raise ValueError(
            f"{col_name} must be an integer (booleans, strings, and null are not allowed)."
        )
    val_f = float(raw_val)
    if not math.isfinite(val_f) or not val_f.is_integer():
        raise ValueError(f"{col_name} ({raw_val!r}) must be an integer.")
    yr = int(val_f)
    curr_yr = int(ref_year) if ref_year is not None else user_today(user_timezone).year
    min_yr = curr_yr - 120
    max_yr = curr_yr - 18
    if not (min_yr <= yr <= max_yr):
        raise ValueError(f"{col_name} ({yr}) must be between {min_yr} and {max_yr}.")
    return yr
