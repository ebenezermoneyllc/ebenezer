import datetime
from ebenezer.finance.date_utils import (
    is_nyse_holiday,
    is_trading_day,
    get_next_trading_day,
    get_most_recent_trading_close,
)
from zoneinfo import ZoneInfo

def test_weekends():
    # Saturdays and Sundays should not be trading days
    saturday = datetime.date(2026, 6, 6) # Saturday
    sunday = datetime.date(2026, 6, 7) # Sunday
    monday = datetime.date(2026, 6, 8) # Monday (normal trading day)
    
    assert not is_trading_day(saturday)
    assert not is_trading_day(sunday)
    assert is_trading_day(monday)

def test_fixed_holidays():
    # New Year's Day 2026-01-01
    assert is_nyse_holiday(datetime.date(2026, 1, 1))
    assert not is_trading_day(datetime.date(2026, 1, 1))

    # Juneteenth 2026 (June 19 is a Friday)
    assert is_nyse_holiday(datetime.date(2026, 6, 19))
    assert not is_trading_day(datetime.date(2026, 6, 19))

    # Independence Day 2026 (July 4 is a Saturday, observed on Friday July 3)
    assert is_nyse_holiday(datetime.date(2026, 7, 3)) # Observed
    assert not is_trading_day(datetime.date(2026, 7, 3))
    assert not is_trading_day(datetime.date(2026, 7, 4)) # Weekend anyway

    # Christmas Day 2026 (Dec 25 is a Friday)
    assert is_nyse_holiday(datetime.date(2026, 12, 25))
    assert not is_trading_day(datetime.date(2026, 12, 25))

def test_variable_holidays():
    # MLK Day 2026 (Third Monday in Jan: Jan 19)
    assert is_nyse_holiday(datetime.date(2026, 1, 19))
    assert not is_trading_day(datetime.date(2026, 1, 19))

    # Washington's Birthday 2026 (Third Monday in Feb: Feb 16)
    assert is_nyse_holiday(datetime.date(2026, 2, 16))

    # Memorial Day 2026 (Last Monday in May: May 25)
    assert is_nyse_holiday(datetime.date(2026, 5, 25))

    # Labor Day 2026 (First Monday in Sept: Sept 7)
    assert is_nyse_holiday(datetime.date(2026, 9, 7))

    # Thanksgiving Day 2026 (Fourth Thursday in Nov: Nov 26)
    assert is_nyse_holiday(datetime.date(2026, 11, 26))

def test_good_friday():
    # 2026 Good Friday is April 3
    assert is_nyse_holiday(datetime.date(2026, 4, 3))
    assert not is_trading_day(datetime.date(2026, 4, 3))
    
    # 2027 Good Friday is March 26
    assert is_nyse_holiday(datetime.date(2027, 3, 26))


def test_get_most_recent_trading_close():
    eastern_tz = ZoneInfo("America/New_York")
    
    # Case 1: Monday (June 8, 2026) before close (e.g. 10:00 AM Eastern)
    # The last close should be Friday (June 5, 2026) at 4:00 PM Eastern.
    dt_monday_morning = datetime.datetime(2026, 6, 8, 10, 0, tzinfo=eastern_tz)
    expected_friday_close = datetime.datetime(2026, 6, 5, 16, 0, tzinfo=eastern_tz)
    assert get_most_recent_trading_close(dt_monday_morning) == expected_friday_close

    # Case 2: Monday (June 8, 2026) after close (e.g. 4:05 PM Eastern)
    # The last close should be Monday (June 8, 2026) at 4:00 PM Eastern.
    dt_monday_afternoon = datetime.datetime(2026, 6, 8, 16, 5, tzinfo=eastern_tz)
    expected_monday_close = datetime.datetime(2026, 6, 8, 16, 0, tzinfo=eastern_tz)
    assert get_most_recent_trading_close(dt_monday_afternoon) == expected_monday_close

    # Case 3: Saturday (June 6, 2026)
    # The last close should be Friday (June 5, 2026) at 4:00 PM Eastern.
    dt_saturday = datetime.datetime(2026, 6, 6, 12, 0, tzinfo=eastern_tz)
    assert get_most_recent_trading_close(dt_saturday) == expected_friday_close

    # Case 4: Christmas Day (Friday, Dec 25, 2026) - Holiday
    # Thursday Dec 24, 2026 is an NYSE 13:00 ET early-close day.
    dt_christmas = datetime.datetime(2026, 12, 25, 12, 0, tzinfo=eastern_tz)
    expected_christmas_eve_close = datetime.datetime(2026, 12, 24, 13, 0, tzinfo=eastern_tz)
    assert get_most_recent_trading_close(dt_christmas) == expected_christmas_eve_close


def test_get_next_trading_day():
    # Regular weekday rollover (Wed -> Thu)
    assert get_next_trading_day(datetime.date(2026, 6, 10)) == datetime.date(2026, 6, 11)

    # Weekend rollover: Friday -> Monday
    assert get_next_trading_day(datetime.date(2026, 10, 2)) == datetime.date(2026, 10, 5)

    # Weekend day inputs roll to Monday
    assert get_next_trading_day(datetime.date(2026, 10, 3)) == datetime.date(2026, 10, 5)
    assert get_next_trading_day(datetime.date(2026, 10, 4)) == datetime.date(2026, 10, 5)

    # Holiday rollover: Thursday before Good Friday 2026-04-03 -> Monday 2026-04-06
    assert get_next_trading_day(datetime.date(2026, 4, 2)) == datetime.date(2026, 4, 6)

    # Holiday rollover: Friday before MLK Day (Monday 2026-01-19) -> Tuesday 2026-01-20
    assert get_next_trading_day(datetime.date(2026, 1, 16)) == datetime.date(2026, 1, 20)


def test_good_friday_computus_and_historical_holiday_gates():
    # Algorithmic Gregorian Computus across historical and post-2036 years
    assert is_nyse_holiday(datetime.date(1990, 4, 13))
    assert is_nyse_holiday(datetime.date(2020, 4, 10))
    assert is_nyse_holiday(datetime.date(2024, 3, 29))
    assert is_nyse_holiday(datetime.date(2037, 4, 3))
    assert is_nyse_holiday(datetime.date(2045, 4, 7))
    assert not is_nyse_holiday(datetime.date(2037, 3, 27))

    # Historical start-year gates
    assert not is_nyse_holiday(datetime.date(2021, 6, 18))  # Juneteenth before 2022
    assert is_nyse_holiday(datetime.date(2022, 6, 20))      # Juneteenth observed 2022
    assert not is_nyse_holiday(datetime.date(1997, 1, 20))  # MLK Day before 1998
    assert is_nyse_holiday(datetime.date(1998, 1, 19))      # MLK Day 1998
    assert not is_nyse_holiday(datetime.date(1970, 2, 16))  # 3rd Mon Feb before 1971
    assert is_nyse_holiday(datetime.date(1971, 2, 15))      # Presidents' Day 1971
    assert not is_nyse_holiday(datetime.date(1970, 5, 25))  # Last Mon May before 1971
    assert is_nyse_holiday(datetime.date(1971, 5, 31))      # Memorial Day 1971


def test_get_latest_settled_trading_date_boundaries_and_timezones():
    from ebenezer.finance.date_utils import (
        count_trading_days_after,
        get_latest_settled_trading_date,
        get_nyse_date,
    )

    et_tz = ZoneInfo("America/New_York")
    la_tz = ZoneInfo("America/Los_Angeles")
    utc_tz = datetime.timezone.utc

    # Monday 2026-06-08 (EDT, UTC-4): before 16:20 ET -> Friday 2026-06-05; at/after 16:20 ET -> Monday 2026-06-08
    assert get_latest_settled_trading_date(datetime.datetime(2026, 6, 8, 9, 30, 0, tzinfo=et_tz)) == datetime.date(2026, 6, 5)
    assert get_latest_settled_trading_date(datetime.datetime(2026, 6, 8, 15, 59, 59, tzinfo=et_tz)) == datetime.date(2026, 6, 5)
    assert get_latest_settled_trading_date(datetime.datetime(2026, 6, 8, 16, 19, 59, tzinfo=et_tz)) == datetime.date(2026, 6, 5)
    assert get_latest_settled_trading_date(datetime.datetime(2026, 6, 8, 16, 20, 0, tzinfo=et_tz)) == datetime.date(2026, 6, 8)
    assert get_latest_settled_trading_date(datetime.datetime(2026, 6, 8, 22, 0, 0, tzinfo=et_tz)) == datetime.date(2026, 6, 8)

    # Weekends and NYSE holidays resolve to the most recent settled trading session
    assert get_latest_settled_trading_date(datetime.datetime(2026, 6, 6, 12, 0, tzinfo=et_tz)) == datetime.date(2026, 6, 5)
    assert get_latest_settled_trading_date(datetime.datetime(2026, 6, 7, 18, 0, tzinfo=et_tz)) == datetime.date(2026, 6, 5)
    assert get_latest_settled_trading_date(datetime.datetime(2026, 4, 3, 17, 0, tzinfo=et_tz)) == datetime.date(2026, 4, 2)
    assert get_latest_settled_trading_date(datetime.datetime(2026, 6, 19, 17, 0, tzinfo=et_tz)) == datetime.date(2026, 6, 18)
    assert get_latest_settled_trading_date(datetime.datetime(2026, 12, 25, 17, 0, tzinfo=et_tz)) == datetime.date(2026, 12, 24)

    # Naive UTC, aware UTC, Pacific Time, Winter EST (UTC-5), and DST transitions
    assert get_latest_settled_trading_date(datetime.datetime(2026, 6, 8, 20, 19, 59)) == datetime.date(2026, 6, 5)
    assert get_latest_settled_trading_date(datetime.datetime(2026, 6, 8, 20, 20, 0, tzinfo=utc_tz)) == datetime.date(2026, 6, 8)
    assert get_latest_settled_trading_date(datetime.datetime(2026, 6, 8, 13, 19, 59, tzinfo=la_tz)) == datetime.date(2026, 6, 5)
    assert get_latest_settled_trading_date(datetime.datetime(2026, 6, 8, 13, 20, 0, tzinfo=la_tz)) == datetime.date(2026, 6, 8)
    assert get_latest_settled_trading_date(datetime.datetime(2026, 1, 5, 21, 19, 59, tzinfo=utc_tz)) == datetime.date(2026, 1, 2)
    assert get_latest_settled_trading_date(datetime.datetime(2026, 1, 5, 21, 20, 0, tzinfo=utc_tz)) == datetime.date(2026, 1, 5)
    assert get_latest_settled_trading_date(datetime.datetime(2026, 3, 9, 20, 19, 59, tzinfo=utc_tz)) == datetime.date(2026, 3, 6)
    assert get_latest_settled_trading_date(datetime.datetime(2026, 3, 9, 20, 20, 0, tzinfo=utc_tz)) == datetime.date(2026, 3, 9)
    assert get_latest_settled_trading_date(datetime.datetime(2026, 11, 2, 21, 19, 59, tzinfo=utc_tz)) == datetime.date(2026, 10, 30)
    assert get_latest_settled_trading_date(datetime.datetime(2026, 11, 2, 21, 20, 0, tzinfo=utc_tz)) == datetime.date(2026, 11, 2)

    # Naive UTC normalization on get_most_recent_trading_close & get_nyse_date
    naive_after_close_utc = datetime.datetime(2026, 6, 8, 20, 5, 0)  # 16:05 EDT
    assert get_most_recent_trading_close(naive_after_close_utc) == datetime.datetime(
        2026, 6, 8, 16, 0, tzinfo=et_tz
    )
    assert get_nyse_date(datetime.datetime(2026, 6, 9, 2, 0, 0)) == datetime.date(2026, 6, 8)

    # Trading-day distance helpers & default UTC clock argument
    assert isinstance(get_latest_settled_trading_date(), datetime.date)
    assert count_trading_days_after(datetime.date(2026, 6, 8), datetime.date(2026, 6, 8)) == 0
    assert count_trading_days_after(datetime.date(2026, 6, 5), datetime.date(2026, 6, 8)) == 1
    assert count_trading_days_after(datetime.date(2026, 4, 2), datetime.date(2026, 4, 6)) == 1


def test_nyse_early_close_bounds_and_display_session_info():
    from ebenezer.finance.date_utils import (
        get_latest_settled_trading_date,
        get_nyse_display_session_info,
        get_nyse_regular_session_bounds,
        is_nyse_early_close_day,
    )

    et_tz = ZoneInfo("America/New_York")

    # Black Friday 2026-11-27, Christmas Eve 2026-12-24, and Friday July 3, 2025 (July 4 on Friday -> July 3 early close)
    assert is_nyse_early_close_day(datetime.date(2026, 11, 27)) is True
    assert is_nyse_early_close_day(datetime.date(2026, 12, 24)) is True
    assert is_nyse_early_close_day(datetime.date(2025, 7, 3)) is True
    # July 3, 2026 is an observed full holiday (July 4 is Saturday), NOT an early-close trading day
    assert is_nyse_early_close_day(datetime.date(2026, 7, 3)) is False
    assert is_nyse_early_close_day(datetime.date(2026, 11, 30)) is False

    bf_open, bf_close = get_nyse_regular_session_bounds(datetime.date(2026, 11, 27))
    assert bf_open == datetime.datetime(2026, 11, 27, 9, 30, tzinfo=et_tz)
    assert bf_close == datetime.datetime(2026, 11, 27, 13, 0, tzinfo=et_tz)

    reg_open, reg_close = get_nyse_regular_session_bounds(datetime.date(2026, 11, 30))
    assert reg_open == datetime.datetime(2026, 11, 30, 9, 30, tzinfo=et_tz)
    assert reg_close == datetime.datetime(2026, 11, 30, 16, 0, tzinfo=et_tz)

    # Black Friday settles at 13:20 ET (13:00 ET close + 20m settlement window)
    assert get_latest_settled_trading_date(datetime.datetime(2026, 11, 27, 13, 19, 59, tzinfo=et_tz)) == datetime.date(
        2026, 11, 25
    )
    assert get_latest_settled_trading_date(datetime.datetime(2026, 11, 27, 13, 20, 0, tzinfo=et_tz)) == datetime.date(
        2026, 11, 27
    )

    # Display session lifecycle across pre-market, open bell, mid-day, half-day settling, regular settling, and settled EOD
    pre = get_nyse_display_session_info(datetime.datetime(2026, 11, 30, 8, 30, tzinfo=et_tz))
    assert pre["is_pre_market"] is True
    assert pre["is_open_or_settling"] is False
    assert pre["active_display_session_iso"] == "2026-11-27"

    bell = get_nyse_display_session_info(datetime.datetime(2026, 11, 30, 9, 35, tzinfo=et_tz))
    assert bell["is_open_session"] is True
    assert bell["is_open_or_settling"] is True
    assert bell["active_display_session_iso"] == "2026-11-30"

    bf_settle = get_nyse_display_session_info(datetime.datetime(2026, 11, 27, 13, 5, tzinfo=et_tz))
    assert bf_settle["is_open_session"] is False
    assert bf_settle["is_settling_window"] is True
    assert bf_settle["is_open_or_settling"] is True
    assert bf_settle["active_display_session_iso"] == "2026-11-27"

    bf_done = get_nyse_display_session_info(datetime.datetime(2026, 11, 27, 13, 25, tzinfo=et_tz))
    assert bf_done["is_open_or_settling"] is False
    assert bf_done["active_display_session_iso"] == "2026-11-27"

    reg_settle = get_nyse_display_session_info(datetime.datetime(2026, 11, 30, 16, 5, tzinfo=et_tz))
    assert reg_settle["is_settling_window"] is True
    assert reg_settle["is_open_or_settling"] is True
    assert reg_settle["active_display_session_iso"] == "2026-11-30"

    reg_done = get_nyse_display_session_info(datetime.datetime(2026, 11, 30, 16, 25, tzinfo=et_tz))
    assert reg_done["is_open_or_settling"] is False
    assert reg_done["active_display_session_iso"] == "2026-11-30"





