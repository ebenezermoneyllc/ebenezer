"""
Empirical Settled EOD Market Price Loader & SQLite Persistence Engine for Ebenezer Money (`v0.6.0`).

Persists strictly settled NYSE daily closing bars (`price_date <= get_latest_settled_trading_date()`,
`16:20 America/New_York`) in per-datafile SQLite `market_prices` (`source = 'eod'`), paired with
immutable pre-2000 3-month Treasury Bill yields (`ebenezer/data/pre2000_tb3ms_yields.json`,
`<= 1999-12`) and zero-key Yahoo Finance `^IRX` 13-week Treasury yields (`2000+`).
Strictly forbids shipped stock/ETF price `.gz` bundles in `ebenezer/data/`, partial mid-day
Yahoo bars, synthetic price generation, pre-inception backfilling, or external disk cache writes.
"""

from collections import OrderedDict
from contextlib import nullcontext
import copy
from datetime import date, datetime, timedelta, timezone
import gzip
import json
import logging
import math
import os
from pathlib import Path
import random
import sqlite3
import threading
import time
from typing import Any, Dict, FrozenSet, Iterable, List, Mapping, Optional, Set, Tuple, Union
from urllib.parse import quote

from curl_cffi import requests as cffi_requests
import numpy as np
import pandas as pd

from ebenezer.config import (
    DEFAULT_INTRADAY_POLL_INTERVAL, DEFAULT_MARKET_POLL_INTERVAL, DEFAULT_TRACKED_MARKET_TICKERS,
    DEFAULT_USER_TIMEZONE, FALLBACK_RISK_FREE_RATE, GUIDE_CORE_ETF_UNIVERSE,
    INTRADAY_POLL_INTERVALS, ColumnNames, get_bundle_package_dir, get_default_db_path,
)
from ebenezer.db.connection import (
    bump_state_revision, get_db_connection, get_system_state, is_mcp_readonly_mode,
    update_polling_timestamp, utc_now_iso,
)
from ebenezer.finance.date_utils import (
    NYSE_TZ, compute_daily_eod_session_target_local, count_trading_days_after, eastern_today,
    get_latest_settled_trading_date, get_nyse_display_session_info, resolve_user_zoneinfo,
)
from ebenezer.intraday_session import (
    YahooIntradaySessions, coerce_quote_price as _coerce_quote_price,
    collect_intraday_poll_tickers, is_synthetic_or_non_yahoo_symbol,
    parse_iso_utc_age_seconds as _parse_iso_utc_age_seconds, parse_yahoo_5d_5m_chart_payload,
    resolve_symbol_regular_bounds_ts as _resolve_symbol_regular_bounds_ts,
    synthesize_bars_from_plain_closes as _synthesize_bars_from_plain_closes,
    upsert_intraday_session_data,
)
from ebenezer.progress_tracker import progress_scope, update_progress
from ebenezer.ticker_metadata import parse_tracked_market_tickers

logger = logging.getLogger(__name__)

_MARKET_DATA_CACHE_LOCK = threading.Lock()
_OFFLINE_SEED_COHERENCE_CACHE_MAXSIZE = 64
_ALIGNED_PRICE_MATRIX_CACHE_MAXSIZE = 128
_TICKER_EOD_SERIES_CACHE_MAXSIZE = 32
_OFFLINE_SEED_COHERENCE_CACHE: "OrderedDict[Tuple[Any, ...], Set[FrozenSet[str]]]" = OrderedDict()
_ALIGNED_PRICE_MATRIX_CACHE: "OrderedDict[Tuple[Any, ...], Tuple[List[str], Dict[str, np.ndarray], Dict[str, np.ndarray], np.ndarray, Dict[str, Any]]]" = OrderedDict()
_TICKER_EOD_SERIES_CACHE: "OrderedDict[Tuple[Any, ...], Dict[str, Tuple[bool, Dict[str, Tuple[float, float]], Dict[str, float]]]]" = OrderedDict()


def file_stat_sig(path: Path) -> Optional[Tuple[int, int, int]]:
    try:
        st = path.stat()
        return (int(st.st_ino), int(st.st_size), int(st.st_mtime_ns))
    except OSError:
        return None


def _file_header_bytes(path: Path, n_bytes: int) -> bytes:
    try:
        with open(path, "rb") as f:
            return f.read(n_bytes)
    except OSError:
        return b""


def get_market_db_coherence_sig(
    db_path: Optional[Union[str, Path]] = None,
) -> Optional[Tuple[Any, ...]]:
    """
    Returns a SQLite file-header + WAL/SHM coherence signature for `db_path` that mutates on
    every committed write, checkpoint, or external `sqlite3.connect` update, or `None` when absent.
    """
    resolved = Path(db_path) if db_path is not None else get_default_db_path()
    try:
        real_path = resolved.resolve()
    except OSError:
        real_path = resolved
    st_sig = file_stat_sig(real_path)
    if st_sig is None or st_sig[1] == 0:
        return None
    real_db_str = str(real_path)
    return (
        real_db_str,
        st_sig,
        _file_header_bytes(real_path, 100),
        file_stat_sig(Path(f"{real_db_str}-wal")),
        _file_header_bytes(Path(f"{real_db_str}-wal"), 32),
        _file_header_bytes(Path(f"{real_db_str}-shm"), 48),
        os.environ.get("EBENEZER_OFFLINE_MARKET_DATA", ""),
        os.environ.get("EBENEZER_OFFLINE_EOD_PATH", ""),
    )


def clear_market_data_caches() -> None:
    """Clears all bounded WAL-coherent in-memory market-price caches."""
    with _MARKET_DATA_CACHE_LOCK:
        _OFFLINE_SEED_COHERENCE_CACHE.clear()
        _ALIGNED_PRICE_MATRIX_CACHE.clear()
        _TICKER_EOD_SERIES_CACHE.clear()


def list_distinct_raw_market_price_tickers(conn: sqlite3.Connection) -> List[str]:
    """Enumerates distinct raw `ticker` keys in `market_prices` via O(K · log N) recursive B-tree skip-scan."""
    cur = conn.cursor()
    cur.row_factory = None
    rows = cur.execute(
        """
        WITH RECURSIVE dt(t) AS (
            SELECT MIN(ticker) FROM market_prices
            UNION ALL
            SELECT (SELECT MIN(ticker) FROM market_prices WHERE ticker > dt.t)
            FROM dt WHERE dt.t IS NOT NULL
        )
        SELECT t FROM dt WHERE t IS NOT NULL
        """
    ).fetchall()
    return [str(r[0]) for r in rows if r and r[0] is not None]

PRE2000_TB3MS_JSON_PATH = get_bundle_package_dir() / "data" / "pre2000_tb3ms_yields.json"
YAHOO_IRX_TICKER = "^IRX"

CORE_BENCHMARK_TICKERS: Tuple[str, ...] = (
    "DIA", "SPY", "QQQ", "AGG", "VTI", "VXUS", "BND", "TLT", "IAU",
    "GLD", "IWN", "BIL", "SHV", "TFLO", "SHY", "^IRX", "^TNX",
)

REQUIRED_COLD_BOOT_EOD_TICKERS: Tuple[str, ...] = (
    "SPY", "AGG", "VTI", "VXUS", "BND", "TLT", "IAU", "BIL", "^IRX", "^TNX",
)

YAHOO_MAX_RETRIES: int = 4
YAHOO_RETRY_DELAY_S: float = 2.0
YAHOO_INTER_TICKER_DELAY_S: float = 0.15
YAHOO_INTER_TICKER_JITTER_S: float = 0.10
YAHOO_RATE_LIMIT_COOLDOWN_S: float = 900.0
YAHOO_UNREACHABLE_COOLDOWN_S: float = 60.0
_yahoo_thread_local = threading.local()
_YAHOO_PACE_LOCK = threading.Lock()
_YAHOO_LAST_REQUEST_MONOTONIC: Optional[float] = None
_YAHOO_RATE_LIMIT_LOCK = threading.Lock()
_YAHOO_RATE_LIMIT_UNTIL_MONOTONIC: float = 0.0
_YAHOO_UNREACHABLE_UNTIL_MONOTONIC: float = 0.0

_OFFLINE_EOD_FILE_CACHE: Dict[Tuple[str, int], Dict[str, Any]] = {}
_OFFLINE_EOD_LOCK = threading.Lock()

_HISTORICAL_TB3MS_RF_CACHE: Optional[Dict[str, float]] = None
_FRED_LAST_FETCH_TIME: float = 0.0
_FRED_CACHE: Optional[Dict[str, float]] = None
FRED_RATE_LIMIT_COOLDOWN_SECONDS: float = 86400.0  # At most 1 live yield refresh per 24 hours

INTRADAY_SESSION_CACHE_MAXSIZE: int = 128
INTRADAY_FAILURE_COOLDOWN_S: float = 300.0
_INTRADAY_SESSION_LOCK = threading.Lock()
_INTRADAY_SESSION_CACHE: "OrderedDict[Tuple[str, str], Tuple[Optional[float], Optional[List[float]]]]" = (
    OrderedDict()
)
_INTRADAY_INFLIGHT_KEYS: Set[Tuple[str, str]] = set()


class YahooRateLimitError(RuntimeError):
    """Raised when Yahoo Finance returns HTTP 429 or while the rate-limit cooldown is active."""


def clear_intraday_session_cache() -> None:
    """Clears the in-memory 5-minute session sparkline cache."""
    with _INTRADAY_SESSION_LOCK:
        _INTRADAY_SESSION_CACHE.clear()
        _INTRADAY_INFLIGHT_KEYS.clear()


def is_yahoo_rate_limited() -> bool:
    """Returns True while the Yahoo Finance HTTP 429 cooldown circuit breaker is active."""
    with _YAHOO_RATE_LIMIT_LOCK:
        return (
            _YAHOO_RATE_LIMIT_UNTIL_MONOTONIC > 0.0
            and time.monotonic() < _YAHOO_RATE_LIMIT_UNTIL_MONOTONIC
        )


def is_yahoo_unreachable() -> bool:
    """Returns True while the transient Yahoo network-unreachable circuit breaker is active."""
    with _YAHOO_RATE_LIMIT_LOCK:
        return (
            _YAHOO_UNREACHABLE_UNTIL_MONOTONIC > 0.0
            and time.monotonic() < _YAHOO_UNREACHABLE_UNTIL_MONOTONIC
        )


def yahoo_live_requests_allowed() -> bool:
    """
    Single owner of the Yahoo live-request gate: returns True only when neither the HTTP 429
    rate-limit cooldown nor the transient network-unreachable circuit breaker is active.
    Offline mode (`EBENEZER_OFFLINE_MARKET_DATA=1`) stays a separate caller-level check because
    offline paths seed from the in-memory bundle instead of skipping.
    """
    return not is_yahoo_rate_limited() and not is_yahoo_unreachable()


def _raise_if_yahoo_gate_closed(clean_ticker: str) -> None:
    """Raises `YahooRateLimitError` (cooldown) or `ConnectionError` (unreachable) when the gate is closed."""
    if yahoo_live_requests_allowed():
        return
    if is_yahoo_rate_limited():
        raise YahooRateLimitError(
            f"Yahoo Finance rate-limit cooldown is active; skipping live request for '{clean_ticker}'."
        )
    raise ConnectionError(
        f"Yahoo Finance is temporarily unreachable; skipping live request for '{clean_ticker}'."
    )


def reset_fred_rf_cache() -> None:
    """Resets the in-memory 24-hour `^IRX` risk-free yield cache."""
    global _FRED_CACHE, _FRED_LAST_FETCH_TIME
    _FRED_CACHE = None
    _FRED_LAST_FETCH_TIME = 0.0


def reset_yahoo_rate_limit_state() -> None:
    """Resets the Yahoo Finance and FRED rate-limit cooldown, cache, and inter-ticker pacing state."""
    global _YAHOO_RATE_LIMIT_UNTIL_MONOTONIC, _YAHOO_UNREACHABLE_UNTIL_MONOTONIC, _YAHOO_LAST_REQUEST_MONOTONIC
    with _YAHOO_RATE_LIMIT_LOCK:
        _YAHOO_RATE_LIMIT_UNTIL_MONOTONIC = 0.0
        _YAHOO_UNREACHABLE_UNTIL_MONOTONIC = 0.0
    with _YAHOO_PACE_LOCK:
        _YAHOO_LAST_REQUEST_MONOTONIC = None
    reset_fred_rf_cache()
    clear_intraday_session_cache()


def _parse_retry_after_seconds(response: Any) -> float:
    """Parses numeric `Retry-After` clamped to [60, 3600], falling back to YAHOO_RATE_LIMIT_COOLDOWN_S."""
    headers = getattr(response, "headers", None)
    if headers is not None and hasattr(headers, "items"):
        for k, v in headers.items():
            if str(k).strip().lower() == "retry-after":
                try:
                    parsed = float(str(v).strip())
                    if math.isfinite(parsed):
                        return min(3600.0, max(60.0, parsed))
                except (TypeError, ValueError):
                    pass
                break
    return float(YAHOO_RATE_LIMIT_COOLDOWN_S)


def _trip_yahoo_rate_limit(cooldown_s: float) -> float:
    """Activates the Yahoo Finance rate-limit cooldown for at least `cooldown_s` seconds."""
    global _YAHOO_RATE_LIMIT_UNTIL_MONOTONIC
    clamped = max(0.0, float(cooldown_s))
    with _YAHOO_RATE_LIMIT_LOCK:
        target = time.monotonic() + clamped
        if target > _YAHOO_RATE_LIMIT_UNTIL_MONOTONIC:
            _YAHOO_RATE_LIMIT_UNTIL_MONOTONIC = target
    return clamped


def _trip_yahoo_unreachable(cooldown_s: float = YAHOO_UNREACHABLE_COOLDOWN_S) -> float:
    """Activates a short circuit breaker when Yahoo Finance is unreachable across all retries."""
    global _YAHOO_UNREACHABLE_UNTIL_MONOTONIC
    clamped = max(0.0, float(cooldown_s))
    with _YAHOO_RATE_LIMIT_LOCK:
        target = time.monotonic() + clamped
        if target > _YAHOO_UNREACHABLE_UNTIL_MONOTONIC:
            _YAHOO_UNREACHABLE_UNTIL_MONOTONIC = target
    return clamped


def _clear_yahoo_unreachable() -> None:
    global _YAHOO_UNREACHABLE_UNTIL_MONOTONIC
    with _YAHOO_RATE_LIMIT_LOCK:
        _YAHOO_UNREACHABLE_UNTIL_MONOTONIC = 0.0


def _pace_yahoo_request() -> None:
    """Applies thread-safe monotonic jittered pacing between sequential live Yahoo requests."""
    global _YAHOO_LAST_REQUEST_MONOTONIC
    delay_s = max(0.0, float(YAHOO_INTER_TICKER_DELAY_S))
    jitter_s = max(0.0, float(YAHOO_INTER_TICKER_JITTER_S))
    jitter = random.uniform(0.0, jitter_s) if jitter_s > 0.0 else 0.0
    wait_s = 0.0
    with _YAHOO_PACE_LOCK:
        now_m = time.monotonic()
        if _YAHOO_LAST_REQUEST_MONOTONIC is None:
            _YAHOO_LAST_REQUEST_MONOTONIC = now_m
            return
        target_m = _YAHOO_LAST_REQUEST_MONOTONIC + delay_s + jitter
        if target_m > now_m:
            wait_s = target_m - now_m
            _YAHOO_LAST_REQUEST_MONOTONIC = target_m
        else:
            _YAHOO_LAST_REQUEST_MONOTONIC = now_m
    if wait_s > 0.0:
        time.sleep(wait_s)


def is_offline_market_mode() -> bool:
    """Returns True when `EBENEZER_OFFLINE_MARKET_DATA` is enabled."""
    return os.environ.get("EBENEZER_OFFLINE_MARKET_DATA", "0").strip().lower() in (
        "1",
        "true",
        "yes",
    )


def _resolve_settled_cutoff_iso(now_utc: Optional[datetime] = None) -> str:
    eff_now = now_utc if now_utc is not None else datetime.now(timezone.utc)
    return get_latest_settled_trading_date(eff_now).isoformat()


def _get_yahoo_session(reset: bool = False) -> cffi_requests.Session:
    """Returns a thread-local `curl_cffi` Session impersonating Chrome TLS and HTTP/2."""
    session = getattr(_yahoo_thread_local, "session", None)
    if session is None or reset:
        if session is not None:
            try:
                session.close()
            except Exception:
                pass
        session = cffi_requests.Session(impersonate="chrome")
        _yahoo_thread_local.session = session
    return session


def _extract_quote_series(raw_vals: Any, expected_len: int, ticker: str) -> list:
    """Validates and returns a Yahoo Finance quote array matching timestamp length."""
    if raw_vals is None:
        return [None] * expected_len
    if not isinstance(raw_vals, (list, tuple)) or len(raw_vals) != expected_len:
        raise ValueError(
            f"Malformed quote array length for '{ticker}': expected {expected_len} elements."
        )
    return list(raw_vals)


def download_ticker_data(ticker: str, min_days: int = 0, period1: int = 0) -> pd.DataFrame:
    """
    Downloads historical daily OHLC and split/dividend-adjusted bars from Yahoo Finance
    in memory using `curl_cffi` Chrome TLS impersonation with `query2`/`query1` failover.
    Makes zero disk reads or writes.
    """
    if not ticker or not isinstance(ticker, str) or not ticker.strip():
        raise ValueError("Ticker must be a non-empty string.")
    clean_ticker = ticker.strip()
    if is_offline_market_mode():
        raise ValueError(
            f"Offline market mode is enabled; skipping live Yahoo Finance download for '{clean_ticker}'."
        )
    _raise_if_yahoo_gate_closed(clean_ticker)

    encoded_ticker = quote(clean_ticker, safe="")
    current_unix_time = int(time.time())
    start_ts = int(period1)
    data: Optional[Dict[str, Any]] = None

    _pace_yahoo_request()

    for attempt in range(YAHOO_MAX_RETRIES):
        host = "query2.finance.yahoo.com" if attempt % 2 == 0 else "query1.finance.yahoo.com"
        url = (
            f"https://{host}/v8/finance/chart/{encoded_ticker}"
            f"?period1={start_ts}&period2={current_unix_time}&interval=1d"
        )
        status_code: Optional[int] = None
        parsed_ok_http = False
        try:
            session = _get_yahoo_session(reset=(attempt > 0))
            response = session.get(url, timeout=15)
            raw_status = getattr(response, "status_code", None)
            status_code = int(raw_status) if isinstance(raw_status, int) else None
            if status_code == 429:
                _clear_yahoo_unreachable()
                cooldown_s = _parse_retry_after_seconds(response)
                _trip_yahoo_rate_limit(cooldown_s)
                _get_yahoo_session(reset=True)
                raise YahooRateLimitError(
                    f"Yahoo Finance HTTP 429 rate limit for '{clean_ticker}'; cooldown active for {cooldown_s:.0f}s."
                )
            if status_code in (400, 404):
                _clear_yahoo_unreachable()
                raise ValueError(f"Ticker '{clean_ticker}' not found on Yahoo Finance (HTTP {status_code}).")
            response.raise_for_status()
            parsed_ok_http = True
            _clear_yahoo_unreachable()
            try:
                data = response.json()
            except Exception as json_err:
                raise RuntimeError(
                    f"Invalid JSON payload from Yahoo Finance for '{clean_ticker}': {json_err}"
                ) from json_err
            break
        except (ValueError, YahooRateLimitError):
            raise
        except Exception as exc:
            if attempt < YAHOO_MAX_RETRIES - 1:
                backoff_s = YAHOO_RETRY_DELAY_S * (2**attempt)
                logger.warning(
                    "Yahoo Finance attempt %d failed for %s: %s. Retrying in %ss...",
                    attempt + 1,
                    clean_ticker,
                    exc,
                    backoff_s,
                )
                time.sleep(backoff_s)
            else:
                if not parsed_ok_http and (status_code is None or status_code >= 500):
                    _trip_yahoo_unreachable()
                raise

    chart = (data or {}).get("chart") if isinstance(data, dict) else None
    results = (chart or {}).get("result") if isinstance(chart, dict) else None
    if not results or not isinstance(results, list) or not isinstance(results[0], dict):
        err_obj = (chart or {}).get("error") if isinstance(chart, dict) else None
        err_desc = err_obj.get("description") if isinstance(err_obj, dict) else None
        raise ValueError(f"No historical price data found for '{clean_ticker}' ({err_desc or 'empty chart result'}).")

    result = results[0]
    meta_raw = result.get("meta")
    meta = meta_raw if isinstance(meta_raw, dict) else {}
    raw_name = str(meta.get("longName") or meta.get("shortName") or clean_ticker).strip() or clean_ticker
    timestamps = result.get("timestamp") or []
    if not timestamps:
        if min_days > 0:
            raise ValueError(
                f"Insufficient data for '{clean_ticker}': downloaded 0 rows, minimum required is {min_days}."
            )
        raise ValueError(f"No historical price data found for '{clean_ticker}' (0 trading days).")

    indicators = result.get("indicators") or {}
    quote_list = indicators.get("quote") or [{}]
    ohlc = quote_list[0] if quote_list and isinstance(quote_list[0], dict) else {}
    adjclose_list = indicators.get("adjclose") or [{}]
    adjclose_dict = adjclose_list[0] if adjclose_list and isinstance(adjclose_list[0], dict) else {}
    adjclose = adjclose_dict.get("adjclose")
    if adjclose is None:
        adjclose = ohlc.get("close")

    n_ts = len(timestamps)
    df = pd.DataFrame(
        {
            ColumnNames.DATE: pd.to_datetime(timestamps, unit="s", utc=True)
            .tz_convert(NYSE_TZ)
            .tz_localize(None)
            .normalize(),
            ColumnNames.OPEN: pd.to_numeric(_extract_quote_series(ohlc.get("open"), n_ts, clean_ticker), errors="coerce"),
            ColumnNames.HIGH: pd.to_numeric(_extract_quote_series(ohlc.get("high"), n_ts, clean_ticker), errors="coerce"),
            ColumnNames.LOW: pd.to_numeric(_extract_quote_series(ohlc.get("low"), n_ts, clean_ticker), errors="coerce"),
            ColumnNames.CLOSE: pd.to_numeric(_extract_quote_series(ohlc.get("close"), n_ts, clean_ticker), errors="coerce"),
            ColumnNames.ADJ_CLOSE: pd.to_numeric(_extract_quote_series(adjclose, n_ts, clean_ticker), errors="coerce"),
        }
    )

    if clean_ticker.startswith("^"):
        df[ColumnNames.OPEN] = df[ColumnNames.OPEN].fillna(df[ColumnNames.CLOSE])

    close_safe = df[ColumnNames.CLOSE].where(df[ColumnNames.CLOSE] != 0)
    df[ColumnNames.ADJ_OPEN] = (
        df[ColumnNames.OPEN] * df[ColumnNames.ADJ_CLOSE] / close_safe
    ).fillna(df[ColumnNames.OPEN])
    df[ColumnNames.ADJ_LOW] = (
        df[ColumnNames.LOW] * df[ColumnNames.ADJ_CLOSE] / close_safe
    ).fillna(df[ColumnNames.LOW])
    df[ColumnNames.ADJ_HIGH] = (
        df[ColumnNames.HIGH] * df[ColumnNames.ADJ_CLOSE] / close_safe
    ).fillna(df[ColumnNames.HIGH])

    df = (
        df.dropna(subset=[ColumnNames.ADJ_CLOSE, ColumnNames.CLOSE, ColumnNames.OPEN])
        .sort_values(ColumnNames.DATE)
        .drop_duplicates(subset=[ColumnNames.DATE], keep="last")
        .reset_index(drop=True)
    )

    if len(df) < min_days:
        raise ValueError(
            f"Insufficient data for '{clean_ticker}': downloaded {len(df)} rows, minimum required is {min_days}."
        )
    if df.empty:
        raise ValueError(f"No valid price observations found for '{clean_ticker}' (0 trading days).")

    df.ffill(inplace=True)
    is_yield_sym = clean_ticker.startswith("^")
    reg_mkt_price = _coerce_quote_price(meta.get("regularMarketPrice"), is_yield_sym)
    raw_mkt_time = meta.get("regularMarketTime")
    reg_mkt_time: Optional[int] = None
    if raw_mkt_time is not None and not isinstance(raw_mkt_time, bool):
        try:
            parsed_mkt_t = int(raw_mkt_time)
            if parsed_mkt_t > 0:
                reg_mkt_time = parsed_mkt_t
        except (TypeError, ValueError):
            reg_mkt_time = None
    meta_prev_close = _coerce_quote_price(meta.get("previousClose"), is_yield_sym)
    if meta_prev_close is None:
        meta_prev_close = _coerce_quote_price(meta.get("regularMarketPreviousClose"), is_yield_sym)
    reg_period_tuple: Optional[Tuple[int, int]] = None
    cur_tp = meta.get("currentTradingPeriod")
    if isinstance(cur_tp, dict) and isinstance(cur_tp.get("regular"), dict):
        reg_obj = cur_tp["regular"]
        try:
            p_start = int(reg_obj.get("start") or 0)
            p_end = int(reg_obj.get("end") or 0)
            if p_start > 0 and p_end > p_start:
                reg_period_tuple = (p_start, p_end)
        except (TypeError, ValueError):
            reg_period_tuple = None

    df.attrs["company_name"] = raw_name
    df.attrs["ticker"] = clean_ticker
    df.attrs["regular_market_price"] = reg_mkt_price
    df.attrs["regular_market_time"] = reg_mkt_time
    df.attrs["previous_close"] = meta_prev_close
    df.attrs["regular_trading_period"] = reg_period_tuple
    return df


def _fetch_yahoo_5d_5m_sessions(ticker: str) -> YahooIntradaySessions:
    """
    Downloads 5-minute regular-session bars (`range=5d&interval=5m&includePrePost=false`)
    for `ticker` in memory and returns `YahooIntradaySessions` (`{YYYY-MM-DD: [closes...]}` plus
    `.quotes_by_date` and `.bars_by_date`) in `NYSE_TZ`. Makes zero disk reads or writes.
    """
    clean_ticker = ticker.strip().upper()
    _raise_if_yahoo_gate_closed(clean_ticker)
    encoded_ticker = quote(clean_ticker, safe="")
    data: Optional[Dict[str, Any]] = None

    _pace_yahoo_request()

    for attempt in range(2):
        host = "query2.finance.yahoo.com" if attempt % 2 == 0 else "query1.finance.yahoo.com"
        url = (
            f"https://{host}/v8/finance/chart/{encoded_ticker}"
            "?range=5d&interval=5m&includePrePost=false"
        )
        status_code: Optional[int] = None
        parsed_ok_http = False
        try:
            session = _get_yahoo_session(reset=(attempt > 0))
            response = session.get(url, timeout=6)
            raw_status = getattr(response, "status_code", None)
            status_code = int(raw_status) if isinstance(raw_status, int) else None
            if status_code == 429:
                cooldown_s = _parse_retry_after_seconds(response)
                _trip_yahoo_rate_limit(cooldown_s)
                _get_yahoo_session(reset=True)
                raise YahooRateLimitError(
                    f"Yahoo Finance HTTP 429 rate limit on 5m chart for '{clean_ticker}'."
                )
            if status_code is not None and status_code < 500:
                _clear_yahoo_unreachable()
            if status_code in (400, 404):
                return YahooIntradaySessions()
            response.raise_for_status()
            parsed_ok_http = True
            data = response.json()
            break
        except YahooRateLimitError:
            raise
        except Exception:
            if attempt == 1:
                if not parsed_ok_http and (status_code is None or status_code >= 500):
                    _trip_yahoo_unreachable()
                raise

    return parse_yahoo_5d_5m_chart_payload(clean_ticker, data)


def is_background_polling_disabled() -> bool:
    """Returns True when `EBENEZER_DISABLE_BACKGROUND_POLLING` is enabled."""
    return os.environ.get("EBENEZER_DISABLE_BACKGROUND_POLLING", "0").strip().lower() in (
        "1",
        "true",
        "yes",
    )


def fetch_intraday_session_sparklines(
    ticker_sessions: Iterable[Tuple[str, str]],
    *,
    db_path: Optional[Union[str, Path]] = None,
    now_utc: Optional[datetime] = None,
    allow_network: bool = True,
    force_refresh: bool = False,
    max_age_seconds: Optional[int] = None,
    bump_revision: bool = True,
) -> Dict[Tuple[str, str], List[float]]:
    """
    Returns 5-minute regular-session close arrays keyed by `(ticker, session_date)` up through
    `active_display_session_iso` (persisting quotes + `(bar_ts, x_frac, close_price)` bars into
    SQLite when `db_path` is provided). When `allow_network=False`, `EBENEZER_OFFLINE_MARKET_DATA=1`,
    or while the Yahoo live-request gate (`yahoo_live_requests_allowed()`) is closed, returns
    cached/stored entries only with zero network requests.
    """
    eff_now = now_utc if now_utc is not None else datetime.now(timezone.utc)
    settled_cutoff = get_latest_settled_trading_date(eff_now)
    settled_iso = settled_cutoff.isoformat()
    display_info = get_nyse_display_session_info(eff_now)
    max_allowed_iso = max(settled_iso, str(display_info["active_display_session_iso"]))
    earliest_5d_iso = (settled_cutoff - timedelta(days=9)).isoformat()

    out: Dict[Tuple[str, str], List[float]] = {}
    to_fetch: List[Tuple[str, str]] = []
    now_mono = time.monotonic()

    resolved_db = Path(db_path) if db_path is not None else None
    db_bars_hit: Dict[Tuple[str, str], List[float]] = {}
    db_fresh_keys: Set[Tuple[str, str]] = set()
    if resolved_db is not None and resolved_db.is_file() and resolved_db.stat().st_size > 0:
        req_pairs = [
            (str(rs or "").strip().upper(), str(rd or "")[:10])
            for rs, rd in ticker_sessions
            if str(rs or "").strip() and str(rd or "")[:10]
        ]
        if req_pairs:
            with get_db_connection(db_path=resolved_db, write=False) as rconn:
                has_ib = rconn.execute(
                    "SELECT 1 FROM sqlite_master WHERE type='table' AND name='intraday_session_bars'"
                ).fetchone()
                has_iq = rconn.execute(
                    "SELECT 1 FROM sqlite_master WHERE type='table' AND name='intraday_quotes'"
                ).fetchone()
                req_syms = sorted({s for s, _ in req_pairs})
                req_dts = sorted({d for _, d in req_pairs})
                req_pair_set = set(req_pairs)
                if has_ib is not None and req_syms and req_dts:
                    ph_s = ",".join("?" for _ in req_syms)
                    ph_d = ",".join("?" for _ in req_dts)
                    b_rows_all = rconn.execute(
                        f"""
                        SELECT ticker, session_date, close_price
                        FROM intraday_session_bars
                        WHERE ticker IN ({ph_s}) AND session_date IN ({ph_d})
                        ORDER BY ticker ASC, session_date ASC, bar_ts ASC
                        """,
                        [*req_syms, *req_dts],
                    ).fetchall()
                    grouped_ib: Dict[Tuple[str, str], List[float]] = {}
                    for br in b_rows_all:
                        k_ib = (str(br["ticker"]).strip().upper(), str(br["session_date"])[:10])
                        if k_ib in req_pair_set:
                            grouped_ib.setdefault(k_ib, []).append(float(br["close_price"]))
                    for k_ib, pts_ib in grouped_ib.items():
                        if len(pts_ib) >= 2:
                            db_bars_hit[k_ib] = pts_ib
                if has_iq is not None and db_bars_hit:
                    unsettled_pairs = [
                        (s, d) for (s, d) in req_pairs if (s, d) in db_bars_hit and d > settled_iso
                    ]
                    for s_f, d_f in req_pairs:
                        if (s_f, d_f) in db_bars_hit and d_f <= settled_iso:
                            db_fresh_keys.add((s_f, d_f))
                    if unsettled_pairs:
                        u_syms = sorted({s for s, _ in unsettled_pairs})
                        u_dts = sorted({d for _, d in unsettled_pairs})
                        ph_us = ",".join("?" for _ in u_syms)
                        ph_ud = ",".join("?" for _ in u_dts)
                        iq_rows = rconn.execute(
                            f"""
                            SELECT ticker, session_date, fetched_at
                            FROM intraday_quotes
                            WHERE ticker IN ({ph_us}) AND session_date IN ({ph_ud})
                            """,
                            [*u_syms, *u_dts],
                        ).fetchall()
                        eff_ttl = float(max_age_seconds) if max_age_seconds is not None else 60.0
                        unsettled_set = set(unsettled_pairs)
                        for qr in iq_rows:
                            k_iq = (str(qr["ticker"]).strip().upper(), str(qr["session_date"])[:10])
                            if k_iq in unsettled_set:
                                age_s = _parse_iso_utc_age_seconds(qr["fetched_at"], eff_now)
                                if age_s is not None and age_s < eff_ttl:
                                    db_fresh_keys.add(k_iq)

    with _INTRADAY_SESSION_LOCK:
        for raw_sym, raw_dt in ticker_sessions:
            sym = str(raw_sym or "").strip().upper()
            dt_iso = str(raw_dt or "")[:10]
            if not sym or not dt_iso or dt_iso > max_allowed_iso:
                continue
            key = (sym, dt_iso)
            if not force_refresh and key in db_fresh_keys and key in db_bars_hit:
                out[key] = list(db_bars_hit[key])
                continue
            cached = _INTRADAY_SESSION_CACHE.get(key)
            if not force_refresh and cached is not None:
                exp_mono, pts = cached
                if pts is not None and (exp_mono is None or now_mono < exp_mono):
                    _INTRADAY_SESSION_CACHE.move_to_end(key)
                    out[key] = list(pts)
                    continue
                if pts is None and exp_mono is not None and now_mono < exp_mono:
                    continue
            if not allow_network and key in db_bars_hit:
                out[key] = list(db_bars_hit[key])
                continue
            if (
                allow_network
                and not is_offline_market_mode()
                and yahoo_live_requests_allowed()
                and not is_synthetic_or_non_yahoo_symbol(sym)
                and dt_iso >= earliest_5d_iso
                and key not in to_fetch
            ):
                to_fetch.append(key)
            elif key in db_bars_hit:
                out[key] = list(db_bars_hit[key])

    if not to_fetch:
        return out

    fetched_quotes_to_persist: List[Dict[str, Any]] = []
    fetched_bars_to_persist: Dict[Tuple[str, str], List[Tuple[int, float, float]]] = {}
    fetched_syms_seen: Set[str] = set()
    sessions_by_sym: Dict[str, Any] = {}

    for sym, dt_iso in to_fetch:
        if is_offline_market_mode() or not yahoo_live_requests_allowed():
            break
        if sym not in fetched_syms_seen:
            fetched_syms_seen.add(sym)
            try:
                sessions_by_sym[sym] = _fetch_yahoo_5d_5m_sessions(sym)
            except (YahooRateLimitError, ConnectionError):
                break
            except Exception as exc:
                logger.debug("Intraday 5m sparkline unavailable for %s (%s): %s", sym, dt_iso, exc)
                sessions_by_sym[sym] = {}

        sessions_map = sessions_by_sym.get(sym, {})
        quotes_attr = getattr(sessions_map, "quotes_by_date", {}) or {}
        bars_attr = getattr(sessions_map, "bars_by_date", {}) or {}

        with _INTRADAY_SESSION_LOCK:
            for s_dt, s_pts in sessions_map.items():
                if s_dt <= max_allowed_iso and len(s_pts) >= 2:
                    ttl_exp = None if s_dt <= settled_iso else (time.monotonic() + 60.0)
                    _INTRADAY_SESSION_CACHE[(sym, s_dt)] = (ttl_exp, list(s_pts))
                    _INTRADAY_SESSION_CACHE.move_to_end((sym, s_dt))
                    if resolved_db is not None:
                        s_bars = bars_attr.get(s_dt) or _synthesize_bars_from_plain_closes(
                            sym, s_dt, s_pts
                        )
                        fetched_bars_to_persist[(sym, s_dt)] = list(s_bars)
                        q_meta = quotes_attr.get(s_dt)
                        if q_meta is not None:
                            fetched_quotes_to_persist.append(dict(q_meta))
                        elif s_bars:
                            r_s, r_e = _resolve_symbol_regular_bounds_ts(sym, s_dt)
                            fetched_quotes_to_persist.append(
                                {
                                    "ticker": sym,
                                    "session_date": s_dt,
                                    "open_price": s_bars[0][2],
                                    "last_price": s_bars[-1][2],
                                    "prev_close": None,
                                    "session_start_ts": r_s,
                                    "session_end_ts": r_e,
                                    "quote_ts": s_bars[-1][0],
                                }
                            )
            key = (sym, dt_iso)
            pts_hit = sessions_map.get(dt_iso)
            if pts_hit and len(pts_hit) >= 2:
                out[key] = list(pts_hit)
            else:
                if key in db_bars_hit:
                    out[key] = list(db_bars_hit[key])
                _INTRADAY_SESSION_CACHE[key] = (
                    time.monotonic() + INTRADAY_FAILURE_COOLDOWN_S,
                    None,
                )
                _INTRADAY_SESSION_CACHE.move_to_end(key)
            while len(_INTRADAY_SESSION_CACHE) > INTRADAY_SESSION_CACHE_MAXSIZE:
                _INTRADAY_SESSION_CACHE.popitem(last=False)

    if resolved_db is not None and (fetched_quotes_to_persist or fetched_bars_to_persist):
        upsert_intraday_session_data(
            resolved_db,
            quotes=fetched_quotes_to_persist,
            bars_by_ticker_date=fetched_bars_to_persist,
            now_utc=eff_now,
            bump_revision=bump_revision,
        )

    return out


def refresh_intraday_quotes(
    db_path: Optional[Union[str, Path]] = None,
    *,
    tickers: Optional[Iterable[str]] = None,
    max_age_seconds: Optional[int] = None,
    force: bool = False,
    now_utc: Optional[datetime] = None,
) -> Dict[str, Any]:
    """
    Refreshes active-session quotes and 5-minute curves into `intraday_quotes` + `intraday_session_bars`
    without modifying `market_prices` (`source = 'eod'`) or triggering Bellman DP projections.
    """
    resolved_db = Path(db_path) if db_path is not None else get_default_db_path()
    eff_now = now_utc if now_utc is not None else datetime.now(timezone.utc)
    display_info = get_nyse_display_session_info(eff_now)
    target_session_iso = str(display_info["active_display_session_iso"])

    if is_offline_market_mode():
        return {"updated": False, "updated_tickers": [], "session_date": target_session_iso, "disabled": True, "rate_limited": False, "network_unreachable": False}
    if not yahoo_live_requests_allowed():
        return {"updated": False, "updated_tickers": [], "session_date": target_session_iso, "disabled": False, "rate_limited": is_yahoo_rate_limited(), "network_unreachable": is_yahoo_unreachable()}

    with get_db_connection(db_path=resolved_db, write=False) as conn:
        all_poll_syms, tracked_syms = collect_intraday_poll_tickers(conn)
        candidate_syms = (
            [
                str(s).strip().upper()
                for s in tickers
                if str(s or "").strip() and not is_synthetic_or_non_yahoo_symbol(str(s))
            ]
            if tickers is not None
            else all_poll_syms
        )
        due_syms: List[str] = []
        has_iq = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='intraday_quotes'"
        ).fetchone()
        has_ib = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='intraday_session_bars'"
        ).fetchone()
        tracked_set = set(tracked_syms)
        for sym in candidate_syms:
            if force or has_iq is None:
                due_syms.append(sym)
                continue
            q_row = conn.execute(
                "SELECT fetched_at FROM intraday_quotes WHERE ticker = ? AND session_date = ?",
                (sym, target_session_iso),
            ).fetchone()
            if q_row is None:
                due_syms.append(sym)
                continue
            if sym in tracked_set and has_ib is not None:
                b_cnt = int(
                    conn.execute(
                        "SELECT COUNT(*) AS c FROM intraday_session_bars WHERE ticker = ? AND session_date = ?",
                        (sym, target_session_iso),
                    ).fetchone()["c"]
                )
                if b_cnt < 2:
                    due_syms.append(sym)
                    continue
            if max_age_seconds is not None:
                age_s = _parse_iso_utc_age_seconds(q_row["fetched_at"], eff_now)
                if age_s is None or age_s >= float(max_age_seconds):
                    due_syms.append(sym)

    if not due_syms:
        return {"updated": False, "updated_tickers": [], "session_date": target_session_iso, "disabled": False, "rate_limited": False, "network_unreachable": False}

    loaded = fetch_intraday_session_sparklines(
        [(sym, target_session_iso) for sym in due_syms],
        db_path=resolved_db,
        now_utc=eff_now,
        allow_network=True,
        force_refresh=True,
        max_age_seconds=max_age_seconds,
    )
    updated_tickers = sorted({sym for (sym, s_dt) in loaded.keys() if s_dt == target_session_iso})
    return {
        "updated": bool(updated_tickers),
        "updated_tickers": updated_tickers,
        "session_date": target_session_iso,
        "disabled": False,
        "rate_limited": is_yahoo_rate_limited(),
        "network_unreachable": is_yahoo_unreachable(),
    }


def schedule_intraday_session_warmup(
    ticker_sessions: Iterable[Tuple[str, str]],
    *,
    db_path: Optional[Union[str, Path]] = None,
    max_age_seconds: Optional[int] = None,
    intraday_poll_interval: Optional[str] = None,
    now_utc: Optional[datetime] = None,
) -> bool:
    """
    Asynchronously warms missing or due 5-minute session sparklines and active-session quotes
    in a daemon thread, persisting into `intraday_quotes` + `intraday_session_bars` and bumping
    `state_revision` when rows arrive, keeping `GET /api/dashboard` 100% non-blocking.
    No-ops when offline, while the Yahoo live-request gate is closed (rate-limited or unreachable),
    `'Manual'` during open market hours, or when
    `EBENEZER_DISABLE_BACKGROUND_POLLING=1`.
    """
    if is_offline_market_mode() or is_background_polling_disabled() or not yahoo_live_requests_allowed():
        return False

    eff_now = now_utc if now_utc is not None else datetime.now(timezone.utc)
    settled_cutoff = get_latest_settled_trading_date(eff_now)
    settled_iso = settled_cutoff.isoformat()
    display_info = get_nyse_display_session_info(eff_now)
    max_allowed_iso = max(settled_iso, str(display_info["active_display_session_iso"]))
    earliest_5d_iso = (settled_cutoff - timedelta(days=9)).isoformat()
    target_db = Path(db_path) if db_path is not None else get_default_db_path()

    eff_interval = intraday_poll_interval
    if eff_interval is None and target_db.is_file() and target_db.stat().st_size > 0:
        with get_db_connection(db_path=target_db, write=False) as rconn:
            p_cols = {
                str(r["name"]) for r in rconn.execute("PRAGMA table_info(user_profile)").fetchall()
            }
            if "intraday_poll_interval" in p_cols:
                p_row = rconn.execute(
                    "SELECT intraday_poll_interval FROM user_profile WHERE id = 1"
                ).fetchone()
                if p_row is not None and p_row["intraday_poll_interval"]:
                    eff_interval = str(p_row["intraday_poll_interval"]).strip()
    if eff_interval is None:
        eff_interval = DEFAULT_INTRADAY_POLL_INTERVAL

    if display_info["is_open_or_settling"] and eff_interval == "Manual":
        return False

    eff_max_age = (
        max_age_seconds
        if max_age_seconds is not None
        else INTRADAY_POLL_INTERVALS.get(eff_interval, 3600)
    )

    candidate_pairs: List[Tuple[str, str]] = []
    for raw_sym, raw_dt in ticker_sessions:
        sym = str(raw_sym or "").strip().upper()
        dt_iso = str(raw_dt or "")[:10]
        if (
            not sym
            or not dt_iso
            or dt_iso > max_allowed_iso
            or dt_iso < earliest_5d_iso
            or is_synthetic_or_non_yahoo_symbol(sym)
        ):
            continue
        if (sym, dt_iso) not in candidate_pairs:
            candidate_pairs.append((sym, dt_iso))

    if not candidate_pairs:
        return False

    already_fresh_db: Set[Tuple[str, str]] = set()
    if target_db.is_file() and target_db.stat().st_size > 0:
        with get_db_connection(db_path=target_db, write=False) as rconn:
            has_iq = rconn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='intraday_quotes'"
            ).fetchone()
            has_ib = rconn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='intraday_session_bars'"
            ).fetchone()
            for sym, dt_iso in candidate_pairs:
                has_bars = False
                if has_ib is not None:
                    b_cnt = int(
                        rconn.execute(
                            "SELECT COUNT(*) AS c FROM intraday_session_bars WHERE ticker = ? AND session_date = ?",
                            (sym, dt_iso),
                        ).fetchone()["c"]
                    )
                    has_bars = b_cnt >= 2
                if dt_iso <= settled_iso:
                    if has_bars:
                        already_fresh_db.add((sym, dt_iso))
                    continue
                if has_iq is not None:
                    q_row = rconn.execute(
                        "SELECT fetched_at FROM intraday_quotes WHERE ticker = ? AND session_date = ?",
                        (sym, dt_iso),
                    ).fetchone()
                    if q_row is not None and has_bars:
                        age_s = _parse_iso_utc_age_seconds(q_row["fetched_at"], eff_now)
                        if eff_max_age is not None and age_s is not None and age_s < float(eff_max_age):
                            already_fresh_db.add((sym, dt_iso))

    now_mono = time.monotonic()
    pending: List[Tuple[str, str]] = []
    with _INTRADAY_SESSION_LOCK:
        for key in candidate_pairs:
            if key in already_fresh_db or key in _INTRADAY_INFLIGHT_KEYS:
                continue
            cached = _INTRADAY_SESSION_CACHE.get(key)
            if cached is not None:
                exp_mono, pts = cached
                if pts is not None and key[1] <= settled_iso:
                    continue
                if pts is None and exp_mono is not None and now_mono < exp_mono:
                    continue
            _INTRADAY_INFLIGHT_KEYS.add(key)
            pending.append(key)

    if not pending:
        return False

    def _worker() -> None:
        try:
            fetch_intraday_session_sparklines(
                pending,
                db_path=target_db if target_db.exists() else None,
                allow_network=True,
                force_refresh=True,
                max_age_seconds=eff_max_age,
            )
        except Exception as exc:
            logger.debug("Background intraday sparkline warmup failed: %s", exc)
        finally:
            with _INTRADAY_SESSION_LOCK:
                for k in pending:
                    _INTRADAY_INFLIGHT_KEYS.discard(k)

    threading.Thread(target=_worker, name="eb-intraday-sparkline-warmup", daemon=True).start()
    return True


def get_historical_tb3ms_rf_by_month() -> Dict[str, float]:
    """
    Loads and caches immutable pre-`^IRX` monthly 3-month U.S. Treasury Bill yields
    (`1934-01` through `1999-12`) from `ebenezer/data/pre2000_tb3ms_yields.json`,
    converting annualized percent values into decimal rates (`round(val / 100.0, 5)`)
    keyed by `YYYY-MM`. Rejects any post-1999 observation so modern yields never come
    from a static historical file.
    """
    global _HISTORICAL_TB3MS_RF_CACHE
    if _HISTORICAL_TB3MS_RF_CACHE is not None:
        return _HISTORICAL_TB3MS_RF_CACHE
    if not PRE2000_TB3MS_JSON_PATH.is_file():
        raise FileNotFoundError(
            f"Pre-2000 TB3MS dataset not found at {PRE2000_TB3MS_JSON_PATH}."
        )
    raw_items = json.loads(PRE2000_TB3MS_JSON_PATH.read_text(encoding="utf-8"))
    parsed: Dict[str, float] = {}
    if isinstance(raw_items, list):
        for item in raw_items:
            if not isinstance(item, dict):
                continue
            dt_raw = str(item.get("date") or "").strip()
            val_raw = item.get("value")
            if len(dt_raw) < 7 or val_raw is None or isinstance(val_raw, bool):
                continue
            ym = dt_raw[:7]
            if ym > "1999-12":
                raise ValueError(
                    f"pre2000_tb3ms_yields.json must contain strictly <= 1999-12 observations; found {ym!r}."
                )
            try:
                val_f = float(val_raw)
            except (TypeError, ValueError):
                continue
            if math.isfinite(val_f):
                parsed[ym] = round(val_f / 100.0, 5)
    _HISTORICAL_TB3MS_RF_CACHE = parsed
    return parsed


def get_offline_eod_bundle() -> Optional[Dict[str, Any]]:
    """
    Returns the active offline EOD test bundle when `is_offline_market_mode()` is True
    (from `EBENEZER_OFFLINE_EOD_PATH`), and `None` in production.
    """
    if not is_offline_market_mode():
        return None
    raw_path = os.environ.get("EBENEZER_OFFLINE_EOD_PATH", "").strip()
    if not raw_path:
        return None
    fixture_path = Path(raw_path)
    if not fixture_path.is_file():
        return None
    stat_res = fixture_path.stat()
    cache_key = (str(fixture_path.resolve()), int(stat_res.st_mtime_ns))
    with _OFFLINE_EOD_LOCK:
        cached = _OFFLINE_EOD_FILE_CACHE.get(cache_key)
        if cached is not None:
            return cached
        with gzip.open(fixture_path, "rt", encoding="utf-8") as gz_file:
            loaded = json.load(gz_file)
        if not isinstance(loaded, dict) or "tickers" not in loaded or "rf_by_month" not in loaded:
            raise ValueError(f"Invalid offline EOD fixture at {fixture_path}.")
        tb3ms_base = get_historical_tb3ms_rf_by_month()
        merged_payload = dict(loaded)
        merged_payload["rf_by_month"] = {**tb3ms_base, **dict(loaded["rf_by_month"])}
        _OFFLINE_EOD_FILE_CACHE[cache_key] = merged_payload
        return merged_payload


def load_in_memory_eod_dataset(
    tickers: Optional[Iterable[str]] = None,
    *,
    now_utc: Optional[datetime] = None,
    end_date: Optional[str] = None,
    max_retries: int = 3,
    pacing_seconds: float = 0.08,
) -> Dict[str, Any]:
    """
    Loads settled daily OHLC + 3-month Treasury yield histories purely in memory with zero disk writes:
      - In offline test mode (`EBENEZER_OFFLINE_MARKET_DATA=1`), reads from `get_offline_eod_bundle()`.
      - In online mode, downloads settled bars (`<= 16:20 ET`) and `^IRX` yields from Yahoo Finance.
      - When `end_date` (`YYYY-MM-DD`) is provided, slices all returned bars and `rf_by_month` to `<= end_date`.
    """
    clean_end_date: Optional[str] = None
    if end_date is not None:
        candidate = str(end_date).strip()
        if candidate:
            try:
                clean_end_date = date.fromisoformat(candidate).isoformat()
            except ValueError as exc:
                raise ValueError(
                    f"Invalid end_date {end_date!r}; expected YYYY-MM-DD."
                ) from exc

    if max_retries < 1:
        raise ValueError(f"max_retries must be >= 1, got {max_retries}.")

    raw_iter = GUIDE_CORE_ETF_UNIVERSE if tickers is None else tickers
    req_syms = sorted(
        {
            str(t).strip().upper()
            for t in raw_iter
            if str(t).strip() and str(t).strip().upper() != "CASH"
        }
    )
    if not req_syms:
        raise ValueError("Provide at least one non-CASH ticker symbol.")

    if is_offline_market_mode():
        offline_bundle = get_offline_eod_bundle()
        if offline_bundle is None:
            raise ValueError(
                "Offline market mode is enabled and no offline EOD dataset is configured."
            )
        src_tickers = offline_bundle.get("tickers", {})
        selected: Dict[str, List[List[Any]]] = {}
        for sym in req_syms:
            if sym not in src_tickers:
                continue
            rows = src_tickers[sym]
            if clean_end_date is not None:
                rows = [r for r in rows if str(r[0])[:10] <= clean_end_date]
            if rows:
                selected[sym] = rows
        rf_out = dict(offline_bundle.get("rf_by_month", {}))
        if clean_end_date is not None:
            end_ym = clean_end_date[:7]
            rf_out = {ym: v for ym, v in rf_out.items() if str(ym)[:7] <= end_ym}
        return {
            "source": str(offline_bundle.get("source") or "offline_eod"),
            "rf_by_month": rf_out,
            "tickers": selected,
        }

    rf_by_month = fetch_fred_latest_rf_by_month(
        get_historical_tb3ms_rf_by_month(),
        now_utc=now_utc,
    )
    if clean_end_date is not None:
        end_ym = clean_end_date[:7]
        rf_by_month = {ym: v for ym, v in rf_by_month.items() if str(ym)[:7] <= end_ym}

    out_tickers: Dict[str, List[List[Any]]] = {}
    pace = float(pacing_seconds) if len(req_syms) > 25 and pacing_seconds > 0.0 else 0.0
    for idx, sym in enumerate(req_syms):
        if idx > 0 and pace > 0.0:
            time.sleep(pace)
        last_exc: Optional[Exception] = None
        rows: Optional[List[Tuple[str, str, float, float, float, float]]] = None
        for attempt in range(max_retries):
            try:
                rows = download_yahoo_eod_bars(
                    sym, rf_by_month, min_days=30, period1=0, now_utc=now_utc
                )
                break
            except (YahooRateLimitError, ValueError) as exc:
                last_exc = exc
                is_retryable = isinstance(exc, YahooRateLimitError) or any(
                    tok in str(exc).lower()
                    for tok in ("429", "rate limit", "too many requests", "timed out", "timeout", "temporar")
                )
                if not is_retryable or attempt + 1 >= max_retries:
                    raise
                time.sleep(1.5 * (2 ** attempt))
        if rows is None:
            raise ValueError(f"Failed to download EOD bars for '{sym}': {last_exc}")
        filtered_rows = [
            [dt_str, adj_open, close_p, adj_close]
            for (_sym, dt_str, adj_open, close_p, adj_close, _rf) in rows
            if clean_end_date is None or str(dt_str)[:10] <= clean_end_date
        ]
        if filtered_rows:
            out_tickers[sym] = filtered_rows
    return {
        "source": "live_yahoo_eod",
        "rf_by_month": rf_by_month,
        "tickers": out_tickers,
    }


def _is_valid_rf_decimal(y_dec: float) -> bool:
    return math.isfinite(y_dec) and -1.0 < y_dec < 10.0


def lookup_rf_rate(price_date: str, rf_by_month: Dict[str, float], fallback_rf: float) -> float:
    """Resolves the annualized decimal 3-month Treasury yield for `price_date` (`YYYY-MM-DD`)."""
    clean_date = (price_date or "").strip()
    if len(clean_date) < 7:
        raise ValueError(f"price_date must start with 'YYYY-MM', got {price_date!r}.")
    safe_fb = float(fallback_rf) if math.isfinite(float(fallback_rf)) else FALLBACK_RISK_FREE_RATE
    ym = clean_date[:7]
    if ym in rf_by_month and math.isfinite(float(rf_by_month[ym])):
        return float(rf_by_month[ym])
    prior_months = [k for k, v in rf_by_month.items() if k <= ym and math.isfinite(float(v))]
    if prior_months:
        return float(rf_by_month[max(prior_months)])
    tb3ms = get_historical_tb3ms_rf_by_month()
    if ym in tb3ms and math.isfinite(float(tb3ms[ym])):
        return float(tb3ms[ym])
    tb3ms_prior = [k for k, v in tb3ms.items() if k <= ym and math.isfinite(float(v))]
    if tb3ms_prior:
        return float(tb3ms[max(tb3ms_prior)])
    return safe_fb


def _fetch_yahoo_irx_rf_by_month(
    merged: Dict[str, float],
    start_date: str,
    *,
    settled_cutoff_iso: Optional[str] = None,
) -> bool:
    """
    Fetches 13-Week US Treasury Bill Yield (`^IRX`, quoted in annualized percent) from Yahoo Finance,
    filtering strictly to settled NYSE dates (`<= settled_cutoff_iso`), converting `annual_yield_pct / 100.0`
    to decimal rates keyed by `YYYY-MM`, and merging into `merged` in place.
    """
    cutoff_iso = settled_cutoff_iso or _resolve_settled_cutoff_iso()
    start_ts = max(0, int(pd.Timestamp(start_date, tz="UTC").timestamp()) - 45 * 86400)
    irx_df = download_ticker_data(YAHOO_IRX_TICKER, min_days=1, period1=start_ts)
    if irx_df is None or irx_df.empty or ColumnNames.DATE not in irx_df.columns:
        return False

    val_col = ColumnNames.CLOSE if ColumnNames.CLOSE in irx_df.columns else ColumnNames.ADJ_CLOSE
    if val_col not in irx_df.columns:
        return False

    work = irx_df[[ColumnNames.DATE, val_col]].copy()
    work[ColumnNames.DATE] = pd.to_datetime(work[ColumnNames.DATE], errors="coerce")
    work[val_col] = pd.to_numeric(work[val_col], errors="coerce")
    work = work.dropna(subset=[ColumnNames.DATE, val_col]).sort_values(ColumnNames.DATE)
    if work.empty:
        return False

    updated_any = False
    min_ym = datetime.fromtimestamp(start_ts, tz=timezone.utc).strftime("%Y-%m")
    for dt_val, y_pct in zip(work[ColumnNames.DATE], work[val_col]):
        y_raw = float(y_pct)
        if not math.isfinite(y_raw):
            continue
        dt_iso = dt_val.strftime("%Y-%m-%d")
        if dt_iso > cutoff_iso:
            continue
        ym = dt_iso[:7]
        if ym >= min_ym:
            y_dec = round(y_raw / 100.0, 5)
            if _is_valid_rf_decimal(y_dec):
                merged[ym] = y_dec
                updated_any = True
    return updated_any


def fetch_fred_latest_rf_by_month(
    base_rf_by_month: Dict[str, float],
    force: bool = False,
    disabled: bool = False,
    *,
    now_utc: Optional[datetime] = None,
) -> Dict[str, float]:
    """
    Refreshes settled post-2000 3-month Treasury yields (`rf_by_month`) from zero-key Yahoo Finance
    `^IRX` on top of `base_rf_by_month` (`1934-01`..`1999-12` built-in `pre2000_tb3ms_yields.json`)
    with a 24-hour in-memory cooldown (`FRED_RATE_LIMIT_COOLDOWN_SECONDS`). Makes zero network calls
    when `disabled=True`, `EBENEZER_OFFLINE_MARKET_DATA=1`, or while the Yahoo live-request gate is closed.
    """
    global _FRED_LAST_FETCH_TIME, _FRED_CACHE
    if disabled:
        return dict(base_rf_by_month)
    if is_offline_market_mode():
        return dict(_FRED_CACHE) if _FRED_CACHE is not None else dict(base_rf_by_month)

    now = time.time()
    if not force and _FRED_CACHE is not None and (now - _FRED_LAST_FETCH_TIME) < FRED_RATE_LIMIT_COOLDOWN_SECONDS:
        return _FRED_CACHE

    settled_cutoff_iso = _resolve_settled_cutoff_iso(now_utc)
    merged = dict(_FRED_CACHE or base_rf_by_month)
    start_date = max(merged.keys()) + "-01" if merged else "2000-01-01"

    if yahoo_live_requests_allowed():
        try:
            if _fetch_yahoo_irx_rf_by_month(
                merged, start_date=start_date, settled_cutoff_iso=settled_cutoff_iso
            ):
                _FRED_CACHE = merged
                _FRED_LAST_FETCH_TIME = now
                return merged
        except YahooRateLimitError as exc:
            logger.warning("Yahoo Finance ^IRX rate-limited during risk-free yield refresh: %s", exc)
        except Exception as exc:
            logger.warning("Yahoo Finance ^IRX risk-free yield refresh unavailable: %s", exc)

    return _FRED_CACHE if _FRED_CACHE is not None else dict(base_rf_by_month)


def download_yahoo_eod_bars(
    ticker: str,
    rf_by_month: Dict[str, float],
    min_days: int = 30,
    period1: int = 0,
    *,
    now_utc: Optional[datetime] = None,
) -> List[Tuple[str, str, float, float, float, float]]:
    """
    Downloads empirical settled daily adjusted OHLC bars (`price_date <= get_latest_settled_trading_date()`)
    for a ticker via `download_ticker_data` in memory with zero external disk cache reads/writes.
    """
    clean_ticker = ticker.strip().upper()
    if not clean_ticker:
        raise ValueError("Ticker symbol cannot be empty.")

    if is_offline_market_mode():
        raise ValueError(
            f"Offline market mode is enabled; cannot download live EOD bars for '{clean_ticker}'."
        )

    eff_now = now_utc if now_utc is not None else datetime.now(timezone.utc)
    settled_cutoff_iso = _resolve_settled_cutoff_iso(eff_now)
    display_info = get_nyse_display_session_info(eff_now)
    active_session_iso = str(display_info["active_display_session_iso"])
    try:
        df = download_ticker_data(clean_ticker, min_days=0, period1=period1)
    except (ValueError, YahooRateLimitError):
        raise
    except Exception as exc:
        raise ValueError(
            f"Unable to download empirical EOD market data for '{clean_ticker}': {exc}"
        ) from exc

    fallback_rf = float(rf_by_month[max(rf_by_month.keys())]) if rf_by_month else FALLBACK_RISK_FREE_RATE
    dedup_by_date: Dict[str, Tuple[str, str, float, float, float, float]] = {}

    dates_s = pd.to_datetime(df[ColumnNames.DATE]).dt.strftime("%Y-%m-%d")
    opens_s = (
        pd.to_numeric(df[ColumnNames.OPEN], errors="coerce")
        if ColumnNames.OPEN in df.columns
        else pd.to_numeric(df[ColumnNames.ADJ_OPEN], errors="coerce")
    )
    adj_opens_s = pd.to_numeric(df[ColumnNames.ADJ_OPEN], errors="coerce")
    closes_s = pd.to_numeric(df[ColumnNames.CLOSE], errors="coerce")
    adj_closes_s = pd.to_numeric(df[ColumnNames.ADJ_CLOSE], errors="coerce")
    is_yield_index = clean_ticker.startswith("^")

    active_bar_open: Optional[float] = None
    active_bar_close: Optional[float] = None

    for dt_str, op_raw, aop, cl, acl in zip(dates_s, opens_s, adj_opens_s, closes_s, adj_closes_s):
        dt_iso = str(dt_str)[:10]
        if dt_iso > settled_cutoff_iso:
            if display_info["is_open_or_settling"] and dt_iso == active_session_iso:
                cand_cl = _coerce_quote_price(cl, is_yield_index)
                if cand_cl is None:
                    cand_cl = _coerce_quote_price(acl, is_yield_index)
                cand_op = _coerce_quote_price(op_raw, is_yield_index)
                if cand_op is None:
                    cand_op = _coerce_quote_price(aop, is_yield_index)
                if cand_cl is not None:
                    active_bar_close = cand_cl
                    active_bar_open = cand_op if cand_op is not None else cand_cl
            continue
        if pd.isna(aop) or pd.isna(cl) or pd.isna(acl):
            continue
        aop_f, cl_f, acl_f = float(aop), float(cl), float(acl)
        if not (math.isfinite(aop_f) and math.isfinite(cl_f) and math.isfinite(acl_f)):
            continue
        if not is_yield_index and (aop_f <= 0.0 or cl_f <= 0.0 or acl_f <= 0.0):
            continue
        rf_val = lookup_rf_rate(dt_iso, rf_by_month, fallback_rf)
        dedup_by_date[dt_iso] = (
            clean_ticker,
            dt_iso,
            round(aop_f, 4),
            round(cl_f, 4),
            round(acl_f, 4),
            round(rf_val, 5),
        )

    rows = [dedup_by_date[d] for d in sorted(dedup_by_date.keys())]

    capture_sink = getattr(_yahoo_thread_local, "active_intraday_capture", None)
    if isinstance(capture_sink, dict) and display_info["is_open_or_settling"]:
        df_attrs = getattr(df, "attrs", {}) or {}
        attr_mkt_price = _coerce_quote_price(df_attrs.get("regular_market_price"), is_yield_index)
        raw_attr_t = df_attrs.get("regular_market_time")
        attr_mkt_time = (
            int(raw_attr_t)
            if isinstance(raw_attr_t, int) and not isinstance(raw_attr_t, bool) and raw_attr_t > 0
            else None
        )
        mkt_time_iso = (
            datetime.fromtimestamp(attr_mkt_time, tz=timezone.utc).astimezone(NYSE_TZ).date().isoformat()
            if attr_mkt_time is not None
            else None
        )
        attr_prev_close = _coerce_quote_price(df_attrs.get("previous_close"), is_yield_index)
        attr_reg_period = df_attrs.get("regular_trading_period")

        has_today_quote = active_bar_close is not None or (
            attr_mkt_price is not None and mkt_time_iso == active_session_iso
        )
        if has_today_quote:
            q_last = (
                attr_mkt_price
                if attr_mkt_price is not None and (mkt_time_iso in (active_session_iso, None))
                else active_bar_close
            )
            q_open = active_bar_open if active_bar_open is not None else q_last
            latest_settled_close = float(rows[-1][3]) if rows else None
            q_prev = attr_prev_close if attr_prev_close is not None else latest_settled_close
            def_s, def_e = _resolve_symbol_regular_bounds_ts(clean_ticker, active_session_iso)
            s_start, s_end = (
                (int(attr_reg_period[0]), int(attr_reg_period[1]))
                if isinstance(attr_reg_period, tuple) and len(attr_reg_period) == 2
                else (def_s, def_e)
            )
            q_ts = (
                attr_mkt_time
                if attr_mkt_time is not None and mkt_time_iso == active_session_iso
                else min(s_end, max(s_start, int(eff_now.timestamp())))
            )
            if q_open is not None and q_last is not None:
                capture_sink[clean_ticker] = {
                    "ticker": clean_ticker,
                    "session_date": active_session_iso,
                    "open_price": round(q_open, 4),
                    "last_price": round(q_last, 4),
                    "prev_close": round(q_prev, 4) if q_prev is not None else None,
                    "session_start_ts": s_start,
                    "session_end_ts": s_end,
                    "quote_ts": q_ts,
                }

    if len(rows) < min_days:
        raise ValueError(
            f"Insufficient empirical price history for '{clean_ticker}': found {len(rows)} trading days (minimum {min_days})."
        )
    return rows


def collect_needed_market_tickers(
    conn: sqlite3.Connection,
    extra_tickers: Optional[Iterable[str]] = None,
) -> Set[str]:
    """
    Collects all public Yahoo Finance tickers needed by Ebenezer Money:
    active non-superseded holdings (`transactions`, excluding symbols marked `'unavailable'`
    in `market_ticker_backfill_status`), `portfolio_sleeves` (`ticker` and `defensive_ticker`
    across all named portfolios), `saved_strategies.sleeves_json`,
    `user_profile.tracked_market_tickers`, `user_profile.defensive_sweep_ticker`,
    `CORE_BENCHMARK_TICKERS`, and `extra_tickers`.
    """
    unavailable_syms: Set[str] = set()
    try:
        has_status_tbl = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='market_ticker_backfill_status'"
        ).fetchone()
        if has_status_tbl is not None:
            unavailable_syms = {
                str(r["sym"])
                for r in conn.execute(
                    "SELECT UPPER(TRIM(ticker)) AS sym FROM market_ticker_backfill_status WHERE EB_LOWER(TRIM(status)) = 'unavailable'"
                ).fetchall()
            }
    except Exception:
        unavailable_syms = set()

    tx_cols = {r["name"] for r in conn.execute("PRAGMA table_info(transactions)").fetchall()}
    reconcile_filter = (
        "AND EB_LOWER(COALESCE(reconcile_status, 'active')) != 'superseded'"
        if "reconcile_status" in tx_cols
        else ""
    )
    holding_tickers: Set[str] = {
        str(r["ticker"]).strip().upper()
        for r in conn.execute(
            f"""
            SELECT ticker
            FROM transactions
            WHERE ticker != '' AND ticker != 'CASH'
              {reconcile_filter}
            GROUP BY account_id, ticker
            HAVING ABS(SUM(shares_delta)) > 0.000001
            """
        ).fetchall()
        if str(r["ticker"]).strip().upper() not in unavailable_syms
    }

    sleeve_tickers: Set[str] = set()
    try:
        ps_cols = {r["name"] for r in conn.execute("PRAGMA table_info(portfolio_sleeves)").fetchall()}
        if "defensive_ticker" in ps_cols:
            ps_rows = conn.execute(
                "SELECT ticker, defensive_ticker FROM portfolio_sleeves"
            ).fetchall()
            for r in ps_rows:
                for col in ("ticker", "defensive_ticker"):
                    sym = str(r[col] or "").strip().upper()
                    if sym and sym != "CASH":
                        sleeve_tickers.add(sym)
        else:
            ps_rows = conn.execute(
                "SELECT ticker FROM portfolio_sleeves WHERE ticker != '' AND ticker != 'CASH'"
            ).fetchall()
            for r in ps_rows:
                sym = str(r["ticker"] or "").strip().upper()
                if sym and sym != "CASH":
                    sleeve_tickers.add(sym)
    except Exception:
        pass

    saved_strategy_tickers: Set[str] = set()
    try:
        ss_rows = conn.execute("SELECT sleeves_json FROM saved_strategies").fetchall()
        for r in ss_rows:
            raw_json = r["sleeves_json"]
            if not raw_json:
                continue
            parsed = json.loads(raw_json) if isinstance(raw_json, str) else raw_json
            if not isinstance(parsed, list):
                continue
            for item in parsed:
                if not isinstance(item, dict):
                    continue
                for key in ("ticker", "defensive_ticker"):
                    sym = str(item.get(key) or "").strip().upper()
                    if sym and sym != "CASH":
                        saved_strategy_tickers.add(sym)
    except Exception:
        pass

    tracked_raw = DEFAULT_TRACKED_MARKET_TICKERS
    sweep_raw = ""
    try:
        prof_cols = {r["name"] for r in conn.execute("PRAGMA table_info(user_profile)").fetchall()}
        select_cols: List[str] = []
        if "tracked_market_tickers" in prof_cols:
            select_cols.append("tracked_market_tickers")
        if "defensive_sweep_ticker" in prof_cols:
            select_cols.append("defensive_sweep_ticker")
        if select_cols:
            prof_row = conn.execute(
                f"SELECT {', '.join(select_cols)} FROM user_profile WHERE id = 1"
            ).fetchone()
            if prof_row:
                if "tracked_market_tickers" in prof_cols and prof_row["tracked_market_tickers"] is not None:
                    tracked_raw = prof_row["tracked_market_tickers"]
                if "defensive_sweep_ticker" in prof_cols and prof_row["defensive_sweep_ticker"] is not None:
                    sweep_raw = str(prof_row["defensive_sweep_ticker"]).strip().upper()
    except Exception:
        pass

    tracked_set = set(parse_tracked_market_tickers(tracked_raw, strict=False))
    sweep_set = {sweep_raw} if (sweep_raw and sweep_raw != "CASH") else set()
    extra_set = {
        str(t).strip().upper()
        for t in (extra_tickers or ())
        if str(t).strip() and str(t).strip().upper() != "CASH"
    }
    candidates = holding_tickers | sleeve_tickers | saved_strategy_tickers | tracked_set | sweep_set | extra_set
    return set(CORE_BENCHMARK_TICKERS) | {
        sym for sym in candidates if not is_synthetic_or_non_yahoo_symbol(sym)
    }


def _has_full_offline_bundle_coverage(
    ticker: str,
    eod_min_date: str,
    eod_max_date: str,
    offline_tickers: Mapping[str, Any],
) -> bool:
    bars = offline_tickers.get(str(ticker or "").strip().upper())
    if not bars or not eod_min_date or not eod_max_date:
        return False
    b_min = str(bars[0][0])[:10]
    b_max = str(bars[-1][0])[:10]
    return bool(eod_min_date[:10] <= b_min and eod_max_date[:10] >= b_max)


def seed_offline_market_data_if_available(
    db_path: Optional[Union[str, Path]] = None,
    extra_tickers: Optional[Iterable[str]] = None,
) -> bool:
    """
    Fast helper for read/engine callers: seeds from `get_offline_eod_bundle()` ONLY when
    `is_offline_market_mode()` has an active offline test fixture, performing zero network
    downloads and zero writes in production or `0`-EOD cold-boot tests.
    """
    if is_mcp_readonly_mode():
        return False
    if not is_offline_market_mode():
        return False
    offline_bundle = get_offline_eod_bundle()
    if offline_bundle is None:
        return False
    extra_frozenset = frozenset(
        str(t).strip().upper()
        for t in (extra_tickers or ())
        if str(t).strip() and str(t).strip().upper() != "CASH"
    )
    coh_sig = get_market_db_coherence_sig(db_path)
    if coh_sig is not None:
        with _MARKET_DATA_CACHE_LOCK:
            verified_sets = _OFFLINE_SEED_COHERENCE_CACHE.get(coh_sig)
            if verified_sets is not None and any(extra_frozenset <= vs for vs in verified_sets):
                _OFFLINE_SEED_COHERENCE_CACHE.move_to_end(coh_sig)
                return False
    res = ensure_market_data_seeded(
        db_path=db_path,
        extra_tickers=extra_tickers,
        strict_extra_tickers=False,
    )
    if int(res.get("row_count") or 0) > 0:
        post_sig = get_market_db_coherence_sig(db_path)
        if post_sig is not None:
            verified_now = extra_frozenset | frozenset(
                str(t).strip().upper() for t in (res.get("tickers") or ()) if str(t).strip()
            )
            with _MARKET_DATA_CACHE_LOCK:
                bucket = _OFFLINE_SEED_COHERENCE_CACHE.setdefault(post_sig, set())
                bucket.add(verified_now)
                _OFFLINE_SEED_COHERENCE_CACHE.move_to_end(post_sig)
                while len(_OFFLINE_SEED_COHERENCE_CACHE) > _OFFLINE_SEED_COHERENCE_CACHE_MAXSIZE:
                    _OFFLINE_SEED_COHERENCE_CACHE.popitem(last=False)
    return bool(res.get("seeded"))


def try_seed_register_tickers(
    tickers: Iterable[str],
    db_path: Optional[Union[str, Path]] = None,
) -> None:
    """
    Best-effort settled EOD lookup for register/import symbols (`transactions`, CSV/OFX, Quick Start):
      - Never raises on non-Yahoo symbols (`401(k)` CITs, private stock), offline mode, `Manual` mode,
        or a closed Yahoo live-request gate (HTTP 429 cooldown or unreachable breaker) so register
        entries always commit at their trade/spot price.
      - In `Daily` online mode, attempts a settled EOD fetch for uncached public symbols and records
        definitive Yahoo `HTTP 404` / not-found symbols as `'unavailable'` in `market_ticker_backfill_status`.
    """
    clean_syms = sorted(
        {
            str(t).strip().upper()
            for t in (tickers or ())
            if str(t).strip()
            and str(t).strip().upper() != "CASH"
            and not is_synthetic_or_non_yahoo_symbol(str(t))
        }
    )
    if not clean_syms:
        return

    if is_offline_market_mode():
        seed_offline_market_data_if_available(db_path=db_path, extra_tickers=clean_syms)
        return

    if not yahoo_live_requests_allowed():
        return

    with get_db_connection(db_path=db_path, write=False) as rconn:
        poll_interval = DEFAULT_MARKET_POLL_INTERVAL
        prof_cols = {str(r["name"]) for r in rconn.execute("PRAGMA table_info(user_profile)").fetchall()}
        if "market_poll_interval" in prof_cols:
            prof_row = rconn.execute("SELECT market_poll_interval FROM user_profile WHERE id = 1").fetchone()
            if prof_row and prof_row["market_poll_interval"]:
                poll_interval = str(prof_row["market_poll_interval"]).strip()
        if poll_interval.lower() != "daily":
            return

        eod_cov = query_eod_coverage_by_ticker(rconn, clean_syms)
        status_by_sym, _, _ = query_backfill_and_min_tx_by_ticker(rconn, clean_syms)

    to_fetch = [
        sym
        for sym in clean_syms
        if eod_cov.get(sym, (0, "", ""))[0] == 0
        and status_by_sym.get(sym, "") not in ("backfilled", "unavailable")
    ]
    if not to_fetch:
        return

    rf_by_month = fetch_fred_latest_rf_by_month(get_historical_tb3ms_rf_by_month())
    live_rows: List[Tuple[str, str, float, float, float, float]] = []
    status_rows: List[Tuple[str, str, str, str, str]] = []
    now_iso = utc_now_iso()

    total_to_fetch = len(to_fetch)
    with progress_scope(
        "market_download",
        "Downloading closing prices…",
        current=0,
        total=total_to_fetch,
    ):
        for idx, sym in enumerate(to_fetch, start=1):
            if not yahoo_live_requests_allowed():
                break
            update_progress(
                f"Downloading closing prices ({idx:,} of {total_to_fetch:,} tickers · {sym})…",
                current=idx,
                total=total_to_fetch,
                phase="market_download",
            )
            try:
                dl_rows = download_yahoo_eod_bars(sym, rf_by_month, min_days=1, period1=0)
                live_rows.extend(dl_rows)
                if dl_rows:
                    status_rows.append((sym, "backfilled", dl_rows[0][1], "", now_iso))
            except YahooRateLimitError as exc:
                logger.warning("Yahoo Finance rate-limited during register ticker check for '%s': %s", sym, exc)
                break
            except ValueError as exc:
                if exc.__cause__ is None:
                    status_rows.append((sym, "unavailable", "", str(exc), now_iso))
                else:
                    logger.info("Transient error fetching register ticker '%s' (using register price): %s", sym, exc)

    if live_rows or status_rows:
        with get_db_connection(db_path=db_path, write=True) as wconn:
            if live_rows:
                _upsert_eod_market_prices(wconn, live_rows)
            if status_rows:
                _upsert_ticker_backfill_status(wconn, status_rows)


def _upsert_eod_market_prices(
    conn: sqlite3.Connection,
    rows: Iterable[Tuple[str, str, float, float, float, float]],
    *,
    only_upgrade_archive_spot: bool = False,
) -> None:
    """Upserts settled `'eod'` daily OHLC + risk-free rows into `market_prices`."""
    where_sql = (
        " WHERE COALESCE(market_prices.source, 'eod') = 'archive_spot'"
        if only_upgrade_archive_spot
        else ""
    )
    conn.executemany(
        f"""
        INSERT INTO market_prices (
            ticker, price_date, open_price, close_price, adj_close, rf_rate, source
        ) VALUES (?, ?, ?, ?, ?, ?, 'eod')
        ON CONFLICT(ticker, price_date) DO UPDATE SET
            open_price = excluded.open_price,
            close_price = excluded.close_price,
            adj_close = excluded.adj_close,
            rf_rate = excluded.rf_rate,
            source = 'eod'{where_sql}
        """,
        rows,
    )


def _upsert_ticker_backfill_status(
    conn: sqlite3.Connection,
    status_rows: Iterable[Tuple[str, str, str, str, str]],
) -> None:
    """Upserts `(ticker, status, earliest_fetched_date, detail, updated_at)` rows into `market_ticker_backfill_status`."""
    conn.executemany(
        """
        INSERT INTO market_ticker_backfill_status (
            ticker, status, earliest_fetched_date, detail, updated_at
        ) VALUES (?, ?, ?, ?, ?)
        ON CONFLICT(ticker) DO UPDATE SET
            status = excluded.status,
            earliest_fetched_date = excluded.earliest_fetched_date,
            detail = excluded.detail,
            updated_at = excluded.updated_at
        """,
        status_rows,
    )


def ensure_market_data_seeded(
    *,
    db_path: Optional[Union[str, Path]] = None,
    extra_tickers: Optional[Iterable[str]] = None,
    strict_extra_tickers: bool = True,
    now_utc: Optional[datetime] = None,
) -> Dict[str, Any]:
    """
    Ensures `market_prices` contains settled empirical daily EOD adjusted OHLC + 3-month Treasury
    yield series for core benchmark ETFs and requested `extra_tickers`.
      - In offline mode (`EBENEZER_OFFLINE_MARKET_DATA=1`), seeds from `get_offline_eod_bundle()`
        when configured, or returns `seeded=False` on `0`-EOD cold-boot sandboxes.
      - In online mode, downloads missing settled bars (`<= 16:20 ET`) from Yahoo Finance.
    """
    offline = is_offline_market_mode()
    offline_bundle = get_offline_eod_bundle() if offline else None
    offline_tickers: Dict[str, List[List[Any]]] = (
        dict(offline_bundle.get("tickers", {})) if offline_bundle is not None else {}
    )
    explicit_extra_set = {
        str(t).strip().upper()
        for t in (extra_tickers or ())
        if str(t).strip() and str(t).strip().upper() != "CASH"
    }

    with get_db_connection(db_path=db_path, write=False) as conn:
        cnt = int(conn.execute("SELECT COUNT(*) AS c FROM market_prices").fetchone()["c"])
        needed_tickers = collect_needed_market_tickers(conn, extra_tickers=extra_tickers)
        existing_tickers = {
            str(t).strip().upper()
            for t in list_distinct_raw_market_price_tickers(conn)
            if str(t).strip()
        }
        eod_stats = query_eod_coverage_by_ticker(conn, needed_tickers)
        status_by_sym, min_tx_by_sym, req_end_by_sym = query_backfill_and_min_tx_by_ticker(
            conn, needed_tickers
        )

    if offline and offline_bundle is None:
        if strict_extra_tickers:
            for sym in sorted(explicit_extra_set):
                if not is_synthetic_or_non_yahoo_symbol(sym) and eod_stats.get(sym, (0, "", ""))[0] == 0 and sym not in existing_tickers:
                    raise ValueError(
                        f"Offline market mode is enabled and no EOD history is loaded for '{sym}'."
                    )
        return {
            "seeded": False,
            "tickers": sorted(existing_tickers),
            "row_count": cnt,
            "rate_limited": False,
            "network_unreachable": False,
        }

    missing_tickers = sorted(
        sym
        for sym in needed_tickers
        if not ticker_has_complete_eod_history(
            sym,
            eod_stats=eod_stats,
            bundled_tickers=offline_tickers,
            status_by_sym=status_by_sym,
            min_tx_by_sym=min_tx_by_sym,
            required_end_by_sym=req_end_by_sym,
        )
    )
    rate_limited = is_yahoo_rate_limited()
    network_unreachable = bool(not offline and is_yahoo_unreachable())

    if cnt > 0 and not missing_tickers:
        return {
            "seeded": False,
            "tickers": sorted(existing_tickers),
            "row_count": cnt,
            "rate_limited": rate_limited,
            "network_unreachable": network_unreachable,
        }

    base_rf = (
        dict(offline_bundle["rf_by_month"])
        if offline_bundle is not None
        else get_historical_tb3ms_rf_by_month()
    )
    if offline:
        rf_by_month = base_rf
    else:
        rf_by_month = fetch_fred_latest_rf_by_month(base_rf, now_utc=now_utc)
        if is_yahoo_rate_limited():
            rate_limited = True
        if is_yahoo_unreachable():
            network_unreachable = True
    fallback_rf = float(rf_by_month[max(rf_by_month.keys())]) if rf_by_month else FALLBACK_RISK_FREE_RATE

    tickers_to_load = missing_tickers if cnt > 0 else sorted(needed_tickers)
    fixture_rows_to_insert: List[Tuple[str, str, float, float, float, float]] = []
    live_rows_to_insert: List[Tuple[str, str, float, float, float, float]] = []
    backfilled_status_rows: List[Tuple[str, str, str, str, str]] = []
    loaded_set: Set[str] = set()
    now_iso = utc_now_iso()

    total_seed = len(tickers_to_load)
    seed_ctx = (
        progress_scope(
            "market_download",
            "Downloading closing prices…",
            current=0,
            total=total_seed,
        )
        if (not offline and total_seed > 0)
        else nullcontext()
    )
    with seed_ctx:
        for seed_idx, ticker in enumerate(tickers_to_load, start=1):
            if offline and ticker in offline_tickers:
                for bar in offline_tickers[ticker]:
                    dt_str = str(bar[0])
                    adj_open = float(bar[1])
                    close_p = float(bar[2])
                    adj_close = float(bar[3])
                    rf_val = lookup_rf_rate(dt_str, rf_by_month, fallback_rf)
                    fixture_rows_to_insert.append((ticker, dt_str, adj_open, close_p, adj_close, rf_val))
                loaded_set.add(ticker)
            elif is_synthetic_or_non_yahoo_symbol(ticker):
                continue
            elif offline:
                if strict_extra_tickers and ticker in explicit_extra_set and ticker not in existing_tickers:
                    raise ValueError(f"Unknown or unavailable market ticker '{ticker}'.")
                continue
            else:
                if not yahoo_live_requests_allowed():
                    if is_yahoo_rate_limited():
                        rate_limited = True
                        logger.warning(
                            "Skipping live Yahoo Finance seeding for '%s' during active rate-limit cooldown.",
                            ticker,
                        )
                    else:
                        network_unreachable = True
                    continue
                update_progress(
                    f"Downloading closing prices ({seed_idx:,} of {total_seed:,} tickers · {ticker})…",
                    current=seed_idx,
                    total=total_seed,
                    phase="market_download",
                )
                try:
                    dl_rows = download_yahoo_eod_bars(ticker, rf_by_month, now_utc=now_utc)
                    live_rows_to_insert.extend(dl_rows)
                    if dl_rows:
                        backfilled_status_rows.append((ticker, "backfilled", dl_rows[0][1], "", now_iso))
                    loaded_set.add(ticker)
                except YahooRateLimitError as exc:
                    rate_limited = True
                    logger.warning(
                        "Yahoo Finance rate-limited while seeding '%s' (preserving existing tickers): %s",
                        ticker,
                        exc,
                    )
                    continue
                except ValueError as exc:
                    if exc.__cause__ is not None or is_yahoo_unreachable():
                        network_unreachable = True
                    if ticker in existing_tickers:
                        logger.info(
                            "Preserving imported spot price for '%s' (full EOD history unavailable: %s)",
                            ticker,
                            exc,
                        )
                        continue
                    if not strict_extra_tickers or ticker not in explicit_extra_set:
                        if exc.__cause__ is None and ticker not in CORE_BENCHMARK_TICKERS:
                            backfilled_status_rows.append((ticker, "unavailable", "", str(exc), now_iso))
                        continue
                    raise

    if not fixture_rows_to_insert and not live_rows_to_insert and not backfilled_status_rows:
        return {
            "seeded": False,
            "tickers": sorted(existing_tickers),
            "row_count": cnt,
            "rate_limited": rate_limited,
            "network_unreachable": bool(network_unreachable),
        }

    with get_db_connection(db_path=db_path, write=True) as conn:
        if fixture_rows_to_insert:
            _upsert_eod_market_prices(
                conn,
                fixture_rows_to_insert,
                only_upgrade_archive_spot=True,
            )
        if live_rows_to_insert:
            _upsert_eod_market_prices(conn, live_rows_to_insert)
        if backfilled_status_rows:
            _upsert_ticker_backfill_status(conn, backfilled_status_rows)
        total_rows = int(conn.execute("SELECT COUNT(*) AS c FROM market_prices").fetchone()["c"])

    inserted_cnt = len(fixture_rows_to_insert) + len(live_rows_to_insert)
    return {
        "seeded": bool(inserted_cnt > 0),
        "tickers": sorted(existing_tickers | loaded_set),
        "inserted_rows": inserted_cnt,
        "row_count": total_rows,
        "rate_limited": rate_limited,
        "network_unreachable": bool(network_unreachable),
    }


def query_eod_coverage_by_ticker(
    conn: sqlite3.Connection,
    tickers: Optional[Iterable[str]] = None,
) -> Dict[str, Tuple[int, str, str]]:
    """Returns `{SYM: (eod_count, min_eod_date, max_eod_date)}` strictly over `source = 'eod'` rows."""
    cur = conn.cursor()
    cur.row_factory = None
    mp_cols = {str(r[1]) for r in cur.execute("PRAGMA table_info(market_prices)").fetchall()}
    src_clause = "COALESCE(source, 'eod') = 'eod'" if "source" in mp_cols else "1 = 1"
    sym_set: Optional[Set[str]] = None
    if tickers is not None:
        sym_set = {str(t).strip().upper() for t in tickers if str(t).strip()}
        if not sym_set:
            return {}
    variants_by_sym: Dict[str, List[str]] = {}
    for raw_t in list_distinct_raw_market_price_tickers(conn):
        norm_sym = str(raw_t).strip().upper()
        if sym_set is not None and norm_sym not in sym_set:
            continue
        variants_by_sym.setdefault(norm_sym, []).append(raw_t)
    out: Dict[str, Tuple[int, str, str]] = {}
    for norm_sym, raw_variants in variants_by_sym.items():
        if len(raw_variants) == 1:
            row = cur.execute(
                f"SELECT COUNT(*), MIN(substr(price_date, 1, 10)), MAX(substr(price_date, 1, 10)) "
                f"FROM market_prices WHERE ticker = ? AND {src_clause}",
                (raw_variants[0],),
            ).fetchone()
        else:
            ph = ",".join("?" for _ in raw_variants)
            row = cur.execute(
                f"SELECT COUNT(*), MIN(substr(price_date, 1, 10)), MAX(substr(price_date, 1, 10)) "
                f"FROM market_prices WHERE ticker IN ({ph}) AND {src_clause}",
                raw_variants,
            ).fetchone()
        cnt = int((row[0] if row else 0) or 0)
        if cnt > 0:
            out[norm_sym] = (cnt, str(row[1] or ""), str(row[2] or ""))
    return out


def query_backfill_and_min_tx_by_ticker(
    conn: sqlite3.Connection,
    tickers: Optional[Iterable[str]] = None,
    *,
    effective_end_ref: Optional[str] = None,
) -> Tuple[Dict[str, str], Dict[str, str], Dict[str, str]]:
    """
    Returns `(status_by_sym, earliest_tx_date_by_sym, required_end_date_by_sym)` for
    evaluating EOD date coverage across `[earliest_tx_date, required_end_date]`.
    """
    sym_filter: Optional[List[str]] = None
    if tickers is not None:
        sym_filter = sorted({str(t).strip().upper() for t in tickers if str(t).strip()})
        if not sym_filter:
            return {}, {}, {}

    status_by_sym: Dict[str, str] = {}
    has_status_tbl = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='market_ticker_backfill_status'"
    ).fetchone()
    if has_status_tbl is not None:
        if sym_filter is not None:
            ph = ",".join("?" for _ in sym_filter)
            s_rows = conn.execute(
                f"SELECT UPPER(TRIM(ticker)) AS sym, status FROM market_ticker_backfill_status WHERE UPPER(TRIM(ticker)) IN ({ph})",
                sym_filter,
            ).fetchall()
        else:
            s_rows = conn.execute(
                "SELECT UPPER(TRIM(ticker)) AS sym, status FROM market_ticker_backfill_status"
            ).fetchall()
        for r in s_rows:
            status_by_sym[str(r["sym"])] = str(r["status"] or "").strip().lower()

    min_tx_by_sym: Dict[str, str] = {}
    req_end_by_sym: Dict[str, str] = {}
    has_tx_tbl = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='transactions'"
    ).fetchone()
    if has_tx_tbl is not None:
        tx_cols = {str(r["name"]) for r in conn.execute("PRAGMA table_info(transactions)").fetchall()}
        rec_clause = (
            "AND EB_LOWER(COALESCE(reconcile_status, 'active')) != 'superseded'"
            if "reconcile_status" in tx_cols
            else ""
        )
        end_ref_dt = (
            date.fromisoformat(effective_end_ref) if effective_end_ref else eastern_today()
        )
        grace_end_iso = (end_ref_dt - timedelta(days=7)).isoformat()
        if sym_filter is not None:
            ph = ",".join("?" for _ in sym_filter)
            t_rows = conn.execute(
                f"""
                SELECT UPPER(TRIM(ticker)) AS sym,
                       MIN(substr(posted_date, 1, 10)) AS min_tx_dt,
                       MAX(substr(posted_date, 1, 10)) AS max_tx_dt,
                       SUM(COALESCE(shares_delta, 0.0)) AS net_sh
                FROM transactions
                WHERE UPPER(TRIM(ticker)) IN ({ph})
                  {rec_clause}
                GROUP BY UPPER(TRIM(ticker))
                """,
                sym_filter,
            ).fetchall()
        else:
            t_rows = conn.execute(
                f"""
                SELECT UPPER(TRIM(ticker)) AS sym,
                       MIN(substr(posted_date, 1, 10)) AS min_tx_dt,
                       MAX(substr(posted_date, 1, 10)) AS max_tx_dt,
                       SUM(COALESCE(shares_delta, 0.0)) AS net_sh
                FROM transactions
                WHERE TRIM(COALESCE(ticker, '')) != ''
                  AND UPPER(TRIM(ticker)) != 'CASH'
                  {rec_clause}
                GROUP BY UPPER(TRIM(ticker))
                """
            ).fetchall()
        for r in t_rows:
            sym_k = str(r["sym"] or "").strip().upper()
            if not sym_k:
                continue
            min_dt = str(r["min_tx_dt"] or "")[:10]
            max_dt = str(r["max_tx_dt"] or "")[:10]
            if effective_end_ref and max_dt:
                max_dt = min(max_dt, effective_end_ref)
            net_sh = float(r["net_sh"] or 0.0)
            min_tx_by_sym[sym_k] = min_dt
            req_end_by_sym[sym_k] = max(max_dt, grace_end_iso) if abs(net_sh) > 1e-6 else max_dt

    return status_by_sym, min_tx_by_sym, req_end_by_sym


def ticker_has_complete_eod_history(
    ticker: str,
    eod_stats: Mapping[str, Tuple[int, str, str]],
    bundled_tickers: Mapping[str, Any],
    status_by_sym: Mapping[str, str],
    min_tx_by_sym: Mapping[str, str],
    required_end_by_sym: Optional[Mapping[str, str]] = None,
) -> bool:
    """
    Evaluates whether `ticker` already has authoritative `source = 'eod'` history:
      - In offline fixture mode (`bundled_tickers` non-empty), fixture tickers require full
        `[fixture_min_date, fixture_max_date]` `'eod'` coverage.
      - Otherwise requires `eod_count >= 30` (or `status == 'backfilled'` with `eod_count > 0`)
        covering `[earliest_tx_date, required_end_date]` when register transactions exist.
    """
    sym = str(ticker or "").strip().upper()
    eod_cnt, eod_min, eod_max = eod_stats.get(sym, (0, "", ""))
    min_tx_dt = min_tx_by_sym.get(sym, "")
    if sym in bundled_tickers:
        return _has_full_offline_bundle_coverage(sym, eod_min, eod_max, bundled_tickers)
    if eod_cnt <= 0:
        return False
    if status_by_sym.get(sym) == "backfilled":
        return True
    if min_tx_dt:
        req_end_dt = (required_end_by_sym or {}).get(sym, "")
        has_start = bool(eod_min and eod_min <= min_tx_dt)
        has_end = bool(not req_end_dt or (eod_max and eod_max >= req_end_dt))
        return eod_cnt >= 30 and has_start and has_end
    return eod_cnt >= 30


def load_risk_free_rate_series(
    db_path: Optional[Union[str, Path]] = None,
) -> Tuple[List[str], np.ndarray]:
    """
    Loads the chronological `(dates_seq, rf_array)` 3-month Treasury yield series from
    `market_prices` (`source = 'eod'`) for `CASH`-only portfolios.
    """
    seed_offline_market_data_if_available(db_path=db_path)
    with get_db_connection(db_path=db_path, write=False) as conn:
        rows = conn.execute(
            """
            SELECT price_date, MAX(rf_rate) AS rf_rate
            FROM market_prices
            WHERE COALESCE(source, 'eod') = 'eod'
              AND open_price > 0.0
              AND adj_close > 0.0
            GROUP BY price_date
            ORDER BY price_date ASC
            """
        ).fetchall()
    if len(rows) < 30:
        raise ValueError(
            f"Insufficient empirical risk-free rate trading sessions in market_prices ({len(rows)} days; minimum 30)."
        )
    dates_seq = [str(r["price_date"]) for r in rows]
    rf_array = np.array([float(r["rf_rate"]) for r in rows], dtype=float)
    return dates_seq, rf_array


def load_aligned_price_matrix(
    tickers: List[str],
    db_path: Optional[Union[str, Path]] = None,
) -> Tuple[List[str], Dict[str, np.ndarray], Dict[str, np.ndarray], np.ndarray, Dict[str, Any]]:
    """
    Loads daily empirical `open_price` (`adj_open`), `adj_close`, and `rf_rate` from `market_prices`
    for `tickers`, enforces First Valid Index (FVI) common sample alignment with zero pre-inception
    backfilling, and identifies `limiting_ticker`.
    """
    clean_tickers = sorted({t.strip().upper() for t in tickers if t.strip() and t.strip().upper() != "CASH"})
    if not clean_tickers:
        raise ValueError("At least one non-CASH ticker is required to load an aligned price matrix.")

    seed_offline_market_data_if_available(db_path=db_path, extra_tickers=clean_tickers)
    tickers_tuple = tuple(clean_tickers)
    coh_sig = get_market_db_coherence_sig(db_path)
    if coh_sig is not None:
        with _MARKET_DATA_CACHE_LOCK:
            cached_mat = _ALIGNED_PRICE_MATRIX_CACHE.get((coh_sig, tickers_tuple))
            if cached_mat is not None:
                _ALIGNED_PRICE_MATRIX_CACHE.move_to_end((coh_sig, tickers_tuple))
        if cached_mat is not None:
            c_dates, c_close, c_open, c_rf, c_meta = cached_mat
            return (
                list(c_dates),
                {k: v.copy() for k, v in c_close.items()},
                {k: v.copy() for k, v in c_open.items()},
                c_rf.copy(),
                copy.deepcopy(c_meta),
            )

    def _fetch_ticker_maps(
        req_syms: List[str], sig: Optional[Tuple[Any, ...]]
    ) -> Tuple[Dict[str, Dict[str, Tuple[float, float]]], Dict[str, Dict[str, float]], bool]:
        out_ohlc: Dict[str, Dict[str, Tuple[float, float]]] = {}
        out_rf: Dict[str, Dict[str, float]] = {}
        has_raw: Dict[str, bool] = {}
        missing_syms: List[str] = []
        if sig is not None:
            with _MARKET_DATA_CACHE_LOCK:
                sig_bucket = _TICKER_EOD_SERIES_CACHE.get(sig)
                if sig_bucket is not None:
                    _TICKER_EOD_SERIES_CACHE.move_to_end(sig)
                    for sym_k in req_syms:
                        entry = sig_bucket.get(sym_k)
                        if entry is not None:
                            has_raw[sym_k], out_ohlc[sym_k], out_rf[sym_k] = entry
                        else:
                            missing_syms.append(sym_k)
                else:
                    missing_syms = list(req_syms)
        else:
            missing_syms = list(req_syms)

        if missing_syms:
            fetched_entries: Dict[str, Tuple[bool, Dict[str, Tuple[float, float]], Dict[str, float]]] = {}
            with get_db_connection(db_path=db_path, write=False) as conn:
                cur = conn.cursor()
                cur.row_factory = None
                for sym_q in missing_syms:
                    t_rows = cur.execute(
                        "SELECT price_date, open_price, adj_close, rf_rate "
                        "FROM market_prices "
                        "WHERE ticker = ? AND COALESCE(source, 'eod') = 'eod' "
                        "ORDER BY price_date ASC",
                        (sym_q,),
                    ).fetchall()
                    ohlc_m: Dict[str, Tuple[float, float]] = {}
                    rf_m: Dict[str, float] = {}
                    for dt_r, op_r, acl_r, rf_r in t_rows:
                        op_f = float(op_r)
                        acl_f = float(acl_r)
                        if op_f > 0.0 and acl_f > 0.0:
                            dt_s = str(dt_r)
                            ohlc_m[dt_s] = (op_f, acl_f)
                            rf_m[dt_s] = float(rf_r)
                    fetched_entries[sym_q] = (bool(t_rows), ohlc_m, rf_m)
                    has_raw[sym_q] = bool(t_rows)
                    out_ohlc[sym_q] = ohlc_m
                    out_rf[sym_q] = rf_m
            if sig is not None:
                with _MARKET_DATA_CACHE_LOCK:
                    sig_bucket = _TICKER_EOD_SERIES_CACHE.setdefault(sig, {})
                    sig_bucket.update(fetched_entries)
                    _TICKER_EOD_SERIES_CACHE.move_to_end(sig)
                    while len(_TICKER_EOD_SERIES_CACHE) > _TICKER_EOD_SERIES_CACHE_MAXSIZE:
                        _TICKER_EOD_SERIES_CACHE.popitem(last=False)
        return out_ohlc, out_rf, any(has_raw.values())

    by_ticker, rf_by_ticker, any_raw_rows = _fetch_ticker_maps(clean_tickers, coh_sig)
    if not is_offline_market_mode():
        if not any_raw_rows:
            ensure_market_data_seeded(db_path=db_path, extra_tickers=clean_tickers)
            coh_sig = get_market_db_coherence_sig(db_path)
            by_ticker, rf_by_ticker, any_raw_rows = _fetch_ticker_maps(clean_tickers, coh_sig)
        else:
            missing_online = [t for t in clean_tickers if len(by_ticker[t]) < 30]
            if missing_online:
                ensure_market_data_seeded(db_path=db_path, extra_tickers=missing_online)
                coh_sig = get_market_db_coherence_sig(db_path)
                by_ticker, rf_by_ticker, any_raw_rows = _fetch_ticker_maps(clean_tickers, coh_sig)

    if not any_raw_rows:
        raise ValueError(f"No empirical market price history found for tickers: {clean_tickers}")

    fvi_by_ticker: Dict[str, str] = {}
    for t in clean_tickers:
        t_dates = sorted(by_ticker[t].keys())
        if len(t_dates) < 30:
            raise ValueError(
                f"Required ticker '{t}' has insufficient empirical price history ({len(t_dates)} days; minimum 30)."
            )
        fvi_by_ticker[t] = t_dates[0]

    limiting_ticker = max(fvi_by_ticker.items(), key=lambda kv: (kv[1], kv[0]))[0]
    common_start_date = fvi_by_ticker[limiting_ticker]

    common_dates_set = set(by_ticker[clean_tickers[0]].keys())
    for t in clean_tickers[1:]:
        common_dates_set &= set(by_ticker[t].keys())

    aligned_dates = sorted(d for d in common_dates_set if d >= common_start_date)
    if len(aligned_dates) < 30:
        raise ValueError("Insufficient overlapping trading sessions across portfolio tickers.")

    close_by_ticker: Dict[str, np.ndarray] = {}
    open_by_ticker: Dict[str, np.ndarray] = {}
    for t in clean_tickers:
        t_map = by_ticker[t]
        open_by_ticker[t] = np.array([t_map[d][0] for d in aligned_dates], dtype=float)
        close_by_ticker[t] = np.array([t_map[d][1] for d in aligned_dates], dtype=float)

    lead_rf = rf_by_ticker[clean_tickers[0]]
    rf_array = np.array([lead_rf[d] for d in aligned_dates], dtype=float)

    sample_meta: Dict[str, Any] = {
        "start_date": aligned_dates[0],
        "end_date": aligned_dates[-1],
        "trading_days": str(len(aligned_dates)),
        "sample_years": f"{len(aligned_dates) / 252.0:.2f}",
        "limiting_ticker": limiting_ticker,
        "fvi_by_ticker": fvi_by_ticker,
    }
    if coh_sig is not None:
        with _MARKET_DATA_CACHE_LOCK:
            _ALIGNED_PRICE_MATRIX_CACHE[(coh_sig, tickers_tuple)] = (
                list(aligned_dates),
                {k: v.copy() for k, v in close_by_ticker.items()},
                {k: v.copy() for k, v in open_by_ticker.items()},
                rf_array.copy(),
                copy.deepcopy(sample_meta),
            )
            _ALIGNED_PRICE_MATRIX_CACHE.move_to_end((coh_sig, tickers_tuple))
            while len(_ALIGNED_PRICE_MATRIX_CACHE) > _ALIGNED_PRICE_MATRIX_CACHE_MAXSIZE:
                _ALIGNED_PRICE_MATRIX_CACHE.popitem(last=False)
    return aligned_dates, close_by_ticker, open_by_ticker, rf_array, sample_meta


def refresh_all_market_data(
    db_path: Optional[Union[str, Path]] = None,
    extra_tickers: Optional[Iterable[str]] = None,
    force_fred: bool = False,
    full_refresh: bool = False,
    *,
    only_tickers: Optional[Iterable[str]] = None,
    now_utc: Optional[datetime] = None,
    bump_revision: bool = True,
) -> Dict[str, Any]:
    """
    Downloads and atomically updates settled daily market data (`<= get_latest_settled_trading_date()`)
    for all public tickers (or strictly `only_tickers` when provided) plus 3-month Treasury yields,
    honoring incremental `~14d` delta fetches with overlap verification, split/dividend full-history
    fallback, online failure preservation, HTTP 429 cooldowns, `'unavailable'` caching for non-Yahoo
    symbols, and `EBENEZER_OFFLINE_MARKET_DATA=1`.
    """
    offline = is_offline_market_mode()
    settled_cutoff_iso = _resolve_settled_cutoff_iso(now_utc)
    targeted_mode = only_tickers is not None
    only_set: Set[str] = set()

    if targeted_mode:
        only_set = {
            str(t).strip().upper()
            for t in (only_tickers or ())
            if str(t or "").strip()
            and str(t).strip().upper() != "CASH"
            and not is_synthetic_or_non_yahoo_symbol(str(t))
        }
        sorted_only = sorted(only_set)
        resolved_db_probe = Path(db_path) if db_path is not None else get_default_db_path()
        existing_cnt = 0
        if resolved_db_probe.is_file() and resolved_db_probe.stat().st_size > 0:
            with get_db_connection(db_path=resolved_db_probe, write=False) as rconn:
                has_mp_tbl = rconn.execute(
                    "SELECT 1 FROM sqlite_master WHERE type='table' AND name='market_prices'"
                ).fetchone()
                if has_mp_tbl is not None:
                    existing_cnt = int(
                        rconn.execute("SELECT COUNT(*) AS c FROM market_prices").fetchone()["c"]
                    )
        if not sorted_only or offline:
            return {
                "updated": False, "seeded": False, "disabled": bool(offline),
                "rate_limited": False, "network_unreachable": False,
                "tickers": sorted_only, "refreshed_tickers": [], "failed_tickers": [],
                "refreshed_sources": [], "row_count": existing_cnt,
            }
        if not yahoo_live_requests_allowed():
            return {
                "updated": False, "seeded": False, "disabled": False,
                "rate_limited": is_yahoo_rate_limited(), "network_unreachable": is_yahoo_unreachable(),
                "tickers": sorted_only, "refreshed_tickers": [], "failed_tickers": sorted_only,
                "refreshed_sources": [], "row_count": existing_cnt,
            }

    stored_rf_by_month: Dict[str, float] = {}
    recent_eod_triples: Dict[str, Dict[str, Tuple[float, float, float]]] = {}
    with get_db_connection(db_path=db_path, write=False) as conn:
        cnt = int(conn.execute("SELECT COUNT(*) AS c FROM market_prices").fetchone()["c"])
        if targeted_mode:
            tracked_strip_syms: List[str] = []
            needed_tickers = set(only_set)
            ph_only = ",".join("?" for _ in sorted(only_set))
            stray_unsettled_cnt = int(
                conn.execute(
                    f"""
                    SELECT COUNT(*) AS c
                    FROM market_prices
                    WHERE COALESCE(source, 'eod') = 'eod'
                      AND UPPER(TRIM(ticker)) IN ({ph_only})
                      AND SUBSTR(price_date, 1, 10) > ?
                    """,
                    [*sorted(only_set), settled_cutoff_iso],
                ).fetchone()["c"]
            )
            if not force_fred:
                for rf_r in conn.execute(
                    """
                    SELECT SUBSTR(price_date, 1, 7) AS ym, MAX(rf_rate) AS rf
                    FROM market_prices
                    WHERE COALESCE(source, 'eod') = 'eod'
                    GROUP BY SUBSTR(price_date, 1, 7)
                    """
                ).fetchall():
                    ym_s = str(rf_r["ym"] or "").strip()
                    rf_v = rf_r["rf"]
                    if len(ym_s) == 7 and rf_v is not None:
                        rf_f = float(rf_v)
                        if _is_valid_rf_decimal(rf_f):
                            stored_rf_by_month[ym_s] = rf_f
        else:
            prof_row = conn.execute("SELECT tracked_market_tickers FROM user_profile WHERE id = 1").fetchone()
            raw_tracked = str(
                (prof_row["tracked_market_tickers"] if prof_row else "") or DEFAULT_TRACKED_MARKET_TICKERS
            )
            tracked_strip_syms = parse_tracked_market_tickers(raw_tracked, strict=False)
            needed_tickers = collect_needed_market_tickers(conn, extra_tickers=extra_tickers)
            stray_unsettled_cnt = int(
                conn.execute(
                    """
                    SELECT COUNT(*) AS c
                    FROM market_prices
                    WHERE COALESCE(source, 'eod') = 'eod'
                      AND SUBSTR(price_date, 1, 10) > ?
                    """,
                    (settled_cutoff_iso,),
                ).fetchone()["c"]
            )
        eod_stats = query_eod_coverage_by_ticker(conn, needed_tickers)
        status_by_sym, min_tx_by_sym, req_end_by_sym = query_backfill_and_min_tx_by_ticker(
            conn, needed_tickers
        )

        recent_adj_closes: Dict[str, Dict[str, float]] = {}
        row_limit = 25 if targeted_mode else 10
        for sym_q in sorted(needed_tickers):
            s_rows = conn.execute(
                """
                SELECT price_date, open_price, close_price, adj_close
                FROM market_prices
                WHERE ticker = ?
                  AND COALESCE(source, 'eod') = 'eod'
                  AND price_date <= ?
                ORDER BY price_date DESC
                LIMIT ?
                """,
                (sym_q, settled_cutoff_iso, row_limit),
            ).fetchall()
            if s_rows:
                recent_adj_closes[sym_q] = {
                    str(r["price_date"]): float(r["adj_close"]) for r in s_rows[:10]
                }
                if targeted_mode:
                    recent_eod_triples[sym_q] = {
                        str(r["price_date"])[:10]: (
                            float(r["open_price"]),
                            float(r["close_price"]),
                            float(r["adj_close"]),
                        )
                        for r in s_rows
                    }

    sorted_needed = sorted(needed_tickers)

    if not offline and is_yahoo_rate_limited():
        logger.warning("Market data refresh skipped because Yahoo Finance rate-limit cooldown is active.")
        return {
            "updated": False, "seeded": False, "disabled": False,
            "rate_limited": True, "network_unreachable": False,
            "tickers": sorted_needed, "refreshed_tickers": [], "failed_tickers": sorted_needed,
            "refreshed_sources": [], "row_count": cnt,
        }

    offline_bundle = get_offline_eod_bundle() if offline else None
    offline_tickers: Dict[str, List[List[Any]]] = (
        dict(offline_bundle.get("tickers", {})) if offline_bundle is not None else {}
    )
    base_rf = (
        dict(offline_bundle["rf_by_month"])
        if offline_bundle is not None
        else get_historical_tb3ms_rf_by_month()
    )
    treas_refreshed = False
    if offline:
        rf_by_month = base_rf
    elif targeted_mode and not force_fred:
        rf_by_month = {**base_rf, **(_FRED_CACHE or {}), **stored_rf_by_month}
    else:
        prev_fred_ts = _FRED_LAST_FETCH_TIME
        rf_by_month = fetch_fred_latest_rf_by_month(
            base_rf,
            force=(force_fred or full_refresh),
            now_utc=now_utc,
        )
        treas_refreshed = bool(_FRED_LAST_FETCH_TIME > prev_fred_ts)
        if is_yahoo_rate_limited():
            logger.warning("Market data refresh aborted after Yahoo Finance ^IRX hit HTTP 429 cooldown.")
            return {
                "updated": False, "seeded": False, "disabled": False,
                "rate_limited": True, "network_unreachable": False,
                "tickers": sorted_needed, "refreshed_tickers": [], "failed_tickers": sorted_needed,
                "refreshed_sources": [], "row_count": cnt,
            }
    fallback_rf = float(rf_by_month[max(rf_by_month.keys())]) if rf_by_month else FALLBACK_RISK_FREE_RATE

    full_replace_bars: Dict[str, List[Tuple[str, str, float, float, float, float]]] = {}
    delta_upsert_bars: Dict[str, List[Tuple[str, str, float, float, float, float]]] = {}
    failed_tickers: List[str] = []
    rate_limited = False
    network_unreachable = bool(not offline and is_yahoo_unreachable())

    def _load_offline_bars(sym: str) -> List[Tuple[str, str, float, float, float, float]]:
        raw_bundle = offline_tickers.get(sym, [])
        out: List[Tuple[str, str, float, float, float, float]] = []
        for b in raw_bundle:
            dt_s = str(b[0])[:10]
            if dt_s > settled_cutoff_iso:
                continue
            aop = float(b[1])
            cl = float(b[2])
            acl = float(b[3])
            rf = lookup_rf_rate(dt_s, rf_by_month, fallback_rf)
            out.append((sym, dt_s, aop, cl, acl, rf))
        return out

    status_upserts_refresh: List[Tuple[str, str, str, str, str]] = []
    captured_intraday_quotes: Dict[str, Dict[str, Any]] = {}
    display_info = get_nyse_display_session_info(now_utc)
    now_refresh_iso = utc_now_iso()
    total_needed = len(sorted_needed)
    refresh_ctx = (
        progress_scope(
            "market_download",
            "Downloading closing prices…",
            current=0,
            total=total_needed,
        )
        if (not offline and total_needed > 0)
        else nullcontext()
    )

    prev_capture = getattr(_yahoo_thread_local, "active_intraday_capture", None)
    _yahoo_thread_local.active_intraday_capture = None if targeted_mode else captured_intraday_quotes
    try:
        with refresh_ctx:
            for idx, ticker in enumerate(sorted_needed):
                existing_eod_cnt, _eod_min_dt, last_stored_date = eod_stats.get(ticker, (0, "", ""))
                eff_last_stored = min(last_stored_date, settled_cutoff_iso) if last_stored_date else ""
                has_complete_eod = ticker_has_complete_eod_history(
                    ticker,
                    eod_stats=eod_stats,
                    bundled_tickers=offline_tickers,
                    status_by_sym=status_by_sym,
                    min_tx_by_sym=min_tx_by_sym,
                    required_end_by_sym=req_end_by_sym,
                )

                if offline:
                    if ticker in offline_tickers:
                        offline_bars = _load_offline_bars(ticker)
                        if offline_bars:
                            full_replace_bars[ticker] = offline_bars
                        else:
                            failed_tickers.append(ticker)
                    else:
                        failed_tickers.append(ticker)
                    continue

                if not yahoo_live_requests_allowed():
                    rate_limited = rate_limited or is_yahoo_rate_limited()
                    network_unreachable = network_unreachable or is_yahoo_unreachable()
                    failed_tickers.extend(sorted_needed[idx:])
                    break

                update_progress(
                    f"Downloading closing prices ({idx + 1:,} of {total_needed:,} tickers · {ticker})…",
                    current=idx + 1,
                    total=total_needed,
                    phase="market_download",
                )

                try:
                    delta_start_ts: Optional[int] = None
                    can_use_delta = (
                        not full_refresh
                        and bool(eff_last_stored)
                        and (has_complete_eod or (targeted_mode and existing_eod_cnt >= 2))
                    )
                    if can_use_delta:
                        try:
                            delta_start_ts = max(
                                0,
                                int((pd.Timestamp(eff_last_stored, tz="UTC") - pd.Timedelta(days=14)).timestamp()),
                            )
                        except Exception:
                            delta_start_ts = None

                    req_min_days = (
                        1
                        if (
                            status_by_sym.get(ticker) == "backfilled"
                            or (targeted_mode and existing_eod_cnt < 30)
                        )
                        else 30
                    )

                    if delta_start_ts is not None:
                        delta_bars = download_yahoo_eod_bars(
                            ticker, rf_by_month, min_days=1, period1=delta_start_ts, now_utc=now_utc
                        )
                        stored_prior = {
                            dt: val
                            for dt, val in recent_adj_closes.get(ticker, {}).items()
                            if dt < eff_last_stored
                        }
                        delta_by_date = {b[1]: float(b[4]) for b in delta_bars}
                        overlap_dates = [dt for dt in stored_prior if dt in delta_by_date]
                        is_yield = ticker.startswith("^")

                        overlap_valid = len(overlap_dates) >= 1 or (
                            existing_eod_cnt < 10
                            and (status_by_sym.get(ticker) == "backfilled" or targeted_mode)
                        )
                        if overlap_valid and overlap_dates:
                            for dt in overlap_dates:
                                old_adj = stored_prior[dt]
                                new_adj = delta_by_date[dt]
                                if not (math.isfinite(old_adj) and math.isfinite(new_adj)):
                                    overlap_valid = False
                                    break
                                tol = 0.005 if is_yield else max(0.0005, 1e-4 * abs(old_adj))
                                if abs(new_adj - old_adj) > tol:
                                    overlap_valid = False
                                    break

                        if overlap_valid:
                            if targeted_mode:
                                prior_triples = recent_eod_triples.get(ticker, {})
                                delta_changed = False
                                for _sym_d, dt_d, aop_d, cl_d, acl_d, _rf_d in delta_bars:
                                    old_triple = prior_triples.get(str(dt_d)[:10])
                                    if old_triple is None:
                                        delta_changed = True
                                        break
                                    old_aop, old_cl, old_acl = old_triple
                                    if (
                                        abs(float(aop_d) - old_aop) > 1e-6
                                        or abs(float(cl_d) - old_cl) > 1e-6
                                        or abs(float(acl_d) - old_acl) > 1e-6
                                    ):
                                        delta_changed = True
                                        break
                                if delta_changed:
                                    delta_upsert_bars[ticker] = delta_bars
                            else:
                                delta_upsert_bars[ticker] = delta_bars
                        else:
                            logger.info(
                                "Delta overlap validation for '%s' triggered full-history fallback (overlap_days=%d).",
                                ticker,
                                len(overlap_dates),
                            )
                            full_bars = download_yahoo_eod_bars(
                                ticker, rf_by_month, min_days=req_min_days, period1=0, now_utc=now_utc
                            )
                            full_replace_bars[ticker] = full_bars
                            if full_bars:
                                status_upserts_refresh.append(
                                    (ticker, "backfilled", full_bars[0][1], "", now_refresh_iso)
                                )
                    else:
                        full_bars = download_yahoo_eod_bars(
                            ticker, rf_by_month, min_days=req_min_days, period1=0, now_utc=now_utc
                        )
                        full_replace_bars[ticker] = full_bars
                        if full_bars:
                            status_upserts_refresh.append(
                                (ticker, "backfilled", full_bars[0][1], "", now_refresh_iso)
                            )
                except YahooRateLimitError as exc:
                    logger.warning("Yahoo Finance rate-limited during refresh of '%s': %s", ticker, exc)
                    rate_limited = True
                    failed_tickers.extend(sorted_needed[idx:])
                    break
                except Exception as exc:
                    if is_yahoo_unreachable() or isinstance(exc, ConnectionError) or (
                        isinstance(exc, ValueError) and exc.__cause__ is not None
                    ):
                        network_unreachable = True
                    logger.warning("Online download for '%s' failed: %s", ticker, exc)
                    if existing_eod_cnt > 0:
                        logger.warning(
                            "Preserving %d existing SQLite EOD market prices for '%s' after online download failure.",
                            existing_eod_cnt,
                            ticker,
                        )
                    elif (
                        isinstance(exc, ValueError)
                        and exc.__cause__ is None
                        and ticker not in CORE_BENCHMARK_TICKERS
                    ):
                        status_upserts_refresh.append(
                            (ticker, "unavailable", "", str(exc), now_refresh_iso)
                        )
                    failed_tickers.append(ticker)
    finally:
        _yahoo_thread_local.active_intraday_capture = prev_capture

    has_price_updates = bool(full_replace_bars or delta_upsert_bars or stray_unsettled_cnt > 0)

    if has_price_updates or status_upserts_refresh:
        with get_db_connection(db_path=db_path, write=True) as conn:
            if stray_unsettled_cnt > 0:
                if targeted_mode:
                    ph_del = ",".join("?" for _ in sorted_needed)
                    conn.execute(
                        f"""
                        DELETE FROM market_prices
                        WHERE COALESCE(source, 'eod') = 'eod'
                          AND UPPER(TRIM(ticker)) IN ({ph_del})
                          AND SUBSTR(price_date, 1, 10) > ?
                        """,
                        [*sorted_needed, settled_cutoff_iso],
                    )
                else:
                    conn.execute(
                        """
                        DELETE FROM market_prices
                        WHERE COALESCE(source, 'eod') = 'eod'
                          AND SUBSTR(price_date, 1, 10) > ?
                        """,
                        (settled_cutoff_iso,),
                    )
            for ticker, rows in full_replace_bars.items():
                first_row_dt = str(rows[0][1])[:10] if rows else ""
                if first_row_dt:
                    conn.execute(
                        "DELETE FROM market_prices WHERE ticker = ? AND (COALESCE(source, 'eod') = 'eod' OR price_date >= ?)",
                        (ticker, first_row_dt),
                    )
                else:
                    conn.execute(
                        "DELETE FROM market_prices WHERE ticker = ? AND COALESCE(source, 'eod') = 'eod'",
                        (ticker,),
                    )
                conn.executemany(
                    """
                    INSERT OR REPLACE INTO market_prices (
                        ticker, price_date, open_price, close_price, adj_close, rf_rate, source
                    ) VALUES (?, ?, ?, ?, ?, ?, 'eod')
                    """,
                    rows,
                )
            for ticker, rows in delta_upsert_bars.items():
                _upsert_eod_market_prices(conn, rows)
            if status_upserts_refresh:
                _upsert_ticker_backfill_status(conn, status_upserts_refresh)
            if has_price_updates and bump_revision:
                bump_state_revision("refresh_all_market_data", conn=conn)
            total_rows = int(conn.execute("SELECT COUNT(*) AS c FROM market_prices").fetchone()["c"])
    else:
        with get_db_connection(db_path=db_path, write=False) as conn:
            total_rows = int(conn.execute("SELECT COUNT(*) AS c FROM market_prices").fetchone()["c"])

    intraday_written = 0
    if captured_intraday_quotes and not offline:
        intraday_written = upsert_intraday_session_data(
            db_path,
            quotes=captured_intraday_quotes.values(),
            now_utc=now_utc,
            bump_revision=bool(bump_revision and not has_price_updates),
        )

    target_sparkline_session_iso = (
        str(display_info["active_display_session_iso"])
        if display_info["is_open_or_settling"]
        else settled_cutoff_iso
    )
    if not targeted_mode and not offline and not is_background_polling_disabled() and yahoo_live_requests_allowed():
        spark_loaded = fetch_intraday_session_sparklines(
            [(sym, target_sparkline_session_iso) for sym in tracked_strip_syms],
            db_path=db_path if db_path is not None else get_default_db_path(),
            now_utc=now_utc,
            allow_network=True,
            force_refresh=bool(display_info["is_open_or_settling"]),
            bump_revision=bool(bump_revision and not has_price_updates and intraday_written == 0),
        )
        if spark_loaded:
            intraday_written += len(spark_loaded)

    refreshed_tickers = sorted(
        set(full_replace_bars.keys())
        | set(delta_upsert_bars.keys())
        | set(captured_intraday_quotes.keys())
    )
    refreshed_sources: List[str] = []
    if refreshed_tickers and not offline:
        refreshed_sources.append("yahoo_finance")
    if treas_refreshed and not offline:
        refreshed_sources.append("treasury_yields")
    return {
        "updated": bool(has_price_updates or intraday_written > 0),
        "seeded": bool(full_replace_bars or delta_upsert_bars),
        "disabled": False,
        "rate_limited": rate_limited,
        "network_unreachable": bool(not offline and (network_unreachable or is_yahoo_unreachable())),
        "tickers": sorted_needed,
        "refreshed_tickers": refreshed_tickers,
        "failed_tickers": sorted(failed_tickers),
        "refreshed_sources": refreshed_sources,
        "row_count": total_rows,
    }


def trigger_market_poll(
    db_path: Optional[Union[str, Path]] = None,
    *,
    now_utc: Optional[datetime] = None,
) -> Dict[str, Any]:
    """Refreshes settled closing market prices and updates `last_market_poll_at`."""
    refresh_info = refresh_all_market_data(
        db_path=db_path,
        full_refresh=False,
        now_utc=now_utc,
        bump_revision=False,
    )
    all_online_failed = bool(
        not is_offline_market_mode()
        and not refresh_info.get("refreshed_tickers")
        and (
            refresh_info.get("rate_limited")
            or refresh_info.get("network_unreachable")
            or refresh_info.get("failed_tickers")
        )
    )
    if all_online_failed:
        if refresh_info.get("updated"):
            bump_state_revision("refresh_all_market_data", db_path=db_path)
        state = get_system_state(db_path=db_path)
    else:
        state = update_polling_timestamp("market", db_path=db_path, bump_revision=True)
    return {
        "poll_type": "market",
        "refreshed": bool(not refresh_info.get("disabled") and not all_online_failed),
        "as_of": state["last_market_poll_at"],
        "state_revision": state["state_revision"],
        **refresh_info,
    }


def backfill_historical_register_prices(
    db_path: Optional[Union[str, Path]] = None,
    retry_unavailable: bool = False,
    *,
    now_utc: Optional[datetime] = None,
) -> Dict[str, Any]:
    """
    One-time full-history (`period1=0`) Yahoo Finance EOD backfill (`<= 16:20 ET` settled cutoff)
    for public register transaction tickers, recording persistent `'backfilled'` / `'unavailable'`
    status in `market_ticker_backfill_status` so delisted or private symbols are never re-queried.
    """
    if is_offline_market_mode():
        raise ValueError(
            "Cannot download historical prices while offline market data mode is enabled."
        )

    settled_cutoff_iso = _resolve_settled_cutoff_iso(now_utc)
    with get_db_connection(db_path=db_path, write=False) as conn:
        mp_stats = query_eod_coverage_by_ticker(conn)
        db_latest_eod_iso = max(
            (v[2] for v in mp_stats.values() if v[0] >= 30 and v[2]),
            default="",
        )
        effective_end_ref = db_latest_eod_iso or settled_cutoff_iso
        status_by_sym, min_tx_by_sym, req_end_by_sym = query_backfill_and_min_tx_by_ticker(
            conn,
            effective_end_ref=effective_end_ref,
        )

    skipped_already_checked: List[str] = []
    candidates: List[str] = []

    for sym in sorted(min_tx_by_sym.keys()):
        if not sym or is_synthetic_or_non_yahoo_symbol(sym):
            continue
        cur_status = status_by_sym.get(sym, "")
        if cur_status == "backfilled" or (cur_status == "unavailable" and not retry_unavailable):
            skipped_already_checked.append(sym)
            continue
        if not ticker_has_complete_eod_history(
            sym,
            eod_stats=mp_stats,
            bundled_tickers={},
            status_by_sym={},
            min_tx_by_sym=min_tx_by_sym,
            required_end_by_sym=req_end_by_sym,
        ):
            candidates.append(sym)

    if not candidates:
        return {
            "backfilled_tickers": [], "unavailable_tickers": [],
            "skipped_already_checked": skipped_already_checked, "remaining_tickers": [],
            "inserted_rows": 0, "rate_limited": is_yahoo_rate_limited(),
            "network_unreachable": is_yahoo_unreachable(),
        }

    if not yahoo_live_requests_allowed():
        return {
            "backfilled_tickers": [], "unavailable_tickers": [],
            "skipped_already_checked": skipped_already_checked, "remaining_tickers": list(candidates),
            "inserted_rows": 0, "rate_limited": is_yahoo_rate_limited(),
            "network_unreachable": is_yahoo_unreachable(),
        }

    rf_by_month = fetch_fred_latest_rf_by_month(
        get_historical_tb3ms_rf_by_month(),
        now_utc=now_utc,
    )
    if not yahoo_live_requests_allowed():
        return {
            "backfilled_tickers": [], "unavailable_tickers": [],
            "skipped_already_checked": skipped_already_checked, "remaining_tickers": list(candidates),
            "inserted_rows": 0, "rate_limited": is_yahoo_rate_limited(),
            "network_unreachable": is_yahoo_unreachable(),
        }

    downloaded_by_sym: Dict[str, List[Tuple[str, str, float, float, float, float]]] = {}
    status_upserts: List[Tuple[str, str, str, str, str]] = []
    backfilled_tickers: List[str] = []
    unavailable_tickers: List[str] = []
    remaining_tickers: List[str] = []
    rate_limited = False
    network_unreachable = is_yahoo_unreachable()

    total_candidates = len(candidates)
    with progress_scope(
        "market_backfill",
        "Downloading historical closing prices…",
        current=0,
        total=total_candidates,
    ):
        for idx, sym in enumerate(candidates):
            if not yahoo_live_requests_allowed():
                rate_limited = rate_limited or is_yahoo_rate_limited()
                network_unreachable = network_unreachable or is_yahoo_unreachable()
                remaining_tickers.extend(candidates[idx:])
                break
            update_progress(
                f"Downloading historical closing prices ({idx + 1:,} of {total_candidates:,} tickers · {sym})…",
                current=idx + 1,
                total=total_candidates,
                phase="market_backfill",
            )
            now_iso = utc_now_iso()
            try:
                rows = download_yahoo_eod_bars(sym, rf_by_month, min_days=1, period1=0, now_utc=now_utc)
                downloaded_by_sym[sym] = rows
                status_upserts.append((sym, "backfilled", rows[0][1], "", now_iso))
                backfilled_tickers.append(sym)
            except YahooRateLimitError as exc:
                logger.warning(
                    "Yahoo Finance rate-limited during historical backfill of '%s': %s",
                    sym,
                    exc,
                )
                rate_limited = True
                remaining_tickers.extend(candidates[idx:])
                break
            except ValueError as exc:
                if exc.__cause__ is not None:
                    network_unreachable = True
                    logger.warning(
                        "Transient network error during historical backfill of '%s' (will allow retry): %s",
                        sym,
                        exc,
                    )
                    remaining_tickers.append(sym)
                else:
                    logger.info(
                        "Ticker '%s' unavailable on Yahoo Finance during historical backfill (preserving register/spot prices): %s",
                        sym,
                        exc,
                    )
                    status_upserts.append((sym, "unavailable", "", str(exc), now_iso))
                    unavailable_tickers.append(sym)

    inserted_rows = 0
    if downloaded_by_sym or status_upserts:
        with get_db_connection(db_path=db_path, write=True) as conn:
            for sym, rows in downloaded_by_sym.items():
                earliest_dt = rows[0][1]
                conn.execute(
                    "DELETE FROM market_prices WHERE ticker = ? AND price_date >= ?",
                    (sym, earliest_dt),
                )
                conn.executemany(
                    """
                    INSERT OR REPLACE INTO market_prices (
                        ticker, price_date, open_price, close_price, adj_close, rf_rate, source
                    ) VALUES (?, ?, ?, ?, ?, ?, 'eod')
                    """,
                    rows,
                )
                inserted_rows += len(rows)

            _upsert_ticker_backfill_status(conn, status_upserts)
            bump_state_revision("backfill_historical_prices", conn=conn)

    return {
        "backfilled_tickers": sorted(backfilled_tickers),
        "unavailable_tickers": sorted(unavailable_tickers),
        "skipped_already_checked": skipped_already_checked,
        "remaining_tickers": remaining_tickers,
        "inserted_rows": inserted_rows,
        "rate_limited": rate_limited,
        "network_unreachable": bool(network_unreachable or is_yahoo_unreachable()),
    }


def compute_market_price_freshness(
    db_path: Optional[Union[str, Path]] = None,
    *,
    sys_state: Optional[Mapping[str, Any]] = None,
    profile: Optional[Mapping[str, Any]] = None,
    now_utc: Optional[datetime] = None,
) -> Dict[str, Any]:
    """
    Computes canonical quote-freshness, `requires_initial_eod_sync` cold-boot status, and
    NYSE `16:20 ET` trading-session staleness over SQLite `market_prices` (`source = 'eod'`).
    """
    resolved_db = Path(db_path) if db_path is not None else get_default_db_path()
    raw_now = now_utc if now_utc is not None else datetime.now(timezone.utc)
    effective_now = (
        raw_now.replace(tzinfo=timezone.utc)
        if (raw_now.tzinfo is None or raw_now.tzinfo.utcoffset(raw_now) is None)
        else raw_now.astimezone(timezone.utc)
    )
    expected_dt = get_latest_settled_trading_date(effective_now)
    expected_eod_date = expected_dt.isoformat()
    display_info = get_nyse_display_session_info(effective_now)
    active_session_date = str(display_info["active_display_session_iso"])

    latest_eod_date = ""
    requires_initial_eod_sync = True
    intraday_count = 0
    max_intraday_quote_ts: Optional[int] = None
    db_profile_row: Optional[Dict[str, Any]] = None

    if resolved_db.is_file() and resolved_db.stat().st_size > 0:
        with get_db_connection(db_path=resolved_db, write=False) as conn:
            if profile is None:
                has_up = conn.execute(
                    "SELECT 1 FROM sqlite_master WHERE type='table' AND name='user_profile'"
                ).fetchone()
                if has_up is not None:
                    prof_cols = {
                        str(r["name"])
                        for r in conn.execute("PRAGMA table_info(user_profile)").fetchall()
                    }
                    sel_cols = [
                        c
                        for c in ("user_timezone", "market_poll_interval", "daily_update_time")
                        if c in prof_cols
                    ]
                    if sel_cols:
                        up_row = conn.execute(
                            f"SELECT {', '.join(sel_cols)} FROM user_profile WHERE id = 1"
                        ).fetchone()
                        if up_row is not None:
                            db_profile_row = dict(up_row)
            has_mp = conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='market_prices'"
            ).fetchone()
            if has_mp is not None:
                row = conn.execute(
                    """
                    SELECT MAX(SUBSTR(price_date, 1, 10)) AS max_dt
                    FROM market_prices
                    WHERE COALESCE(source, 'eod') = 'eod'
                      AND UPPER(TRIM(ticker)) != 'CASH'
                      AND SUBSTR(TRIM(ticker), 1, 1) != '^'
                    """
                ).fetchone()
                if row is not None and row["max_dt"]:
                    latest_eod_date = str(row["max_dt"]).strip()

                ph_req = ",".join("?" for _ in REQUIRED_COLD_BOOT_EOD_TICKERS)
                cnt_rows = conn.execute(
                    f"""
                    SELECT UPPER(TRIM(ticker)) AS sym, COUNT(*) AS cnt
                    FROM market_prices
                    WHERE COALESCE(source, 'eod') = 'eod'
                      AND UPPER(TRIM(ticker)) IN ({ph_req})
                    GROUP BY UPPER(TRIM(ticker))
                    """,
                    REQUIRED_COLD_BOOT_EOD_TICKERS,
                ).fetchall()
                cnt_by_sym = {str(r["sym"]): int(r["cnt"] or 0) for r in cnt_rows}
                requires_initial_eod_sync = any(
                    cnt_by_sym.get(sym, 0) < 30 for sym in REQUIRED_COLD_BOOT_EOD_TICKERS
                )

            if display_info["is_open_or_settling"]:
                has_iq = conn.execute(
                    "SELECT 1 FROM sqlite_master WHERE type='table' AND name='intraday_quotes'"
                ).fetchone()
                if has_iq is not None:
                    iq_row = conn.execute(
                        """
                        SELECT COUNT(*) AS cnt, MAX(quote_ts) AS max_qts
                        FROM intraday_quotes
                        WHERE session_date = ?
                          AND UPPER(TRIM(ticker)) != 'CASH'
                        """,
                        (active_session_date,),
                    ).fetchone()
                    if iq_row is not None:
                        intraday_count = int(iq_row["cnt"] or 0)
                        if iq_row["max_qts"] is not None:
                            max_intraday_quote_ts = int(iq_row["max_qts"])

    if latest_eod_date:
        try:
            latest_dt = date.fromisoformat(latest_eod_date)
        except ValueError as exc:
            raise ValueError(
                f"Malformed market_prices EOD date {latest_eod_date!r} in {resolved_db}."
            ) from exc
        trading_days_behind = count_trading_days_after(latest_dt, expected_dt)
    else:
        trading_days_behind = 0

    resolved_sys = (
        sys_state
        if sys_state is not None
        else (
            get_system_state(db_path=resolved_db)
            if resolved_db.is_file() and resolved_db.stat().st_size > 0
            else {"last_market_poll_at": ""}
        )
    )

    resolved_profile: Mapping[str, Any] = (
        profile if profile is not None else (db_profile_row or {})
    )
    user_tz_name = str(resolved_profile.get("user_timezone") or DEFAULT_USER_TIMEZONE).strip()
    user_tz = resolve_user_zoneinfo(user_tz_name)
    mkt_cadence = (
        "Manual"
        if str(
            resolved_profile.get("market_poll_interval") or DEFAULT_MARKET_POLL_INTERVAL
        )
        .strip()
        .lower()
        in ("manual", "disabled")
        else "Daily"
    )
    daily_update_time = str(resolved_profile.get("daily_update_time") or "16:30").strip()

    last_market_poll_at = str(resolved_sys.get("last_market_poll_at") or "").strip()
    last_market_poll_local = ""
    if last_market_poll_at:
        iso_norm = (
            last_market_poll_at[:-1] + "+00:00"
            if last_market_poll_at.endswith("Z")
            else last_market_poll_at
        )
        try:
            poll_dt = datetime.fromisoformat(iso_norm)
            if poll_dt.tzinfo is None or poll_dt.tzinfo.utcoffset(poll_dt) is None:
                poll_dt = poll_dt.replace(tzinfo=timezone.utc)
            poll_local = poll_dt.astimezone(user_tz)
            tz_abbr = poll_local.tzname() or ""
            last_market_poll_local = f"{poll_local.strftime('%Y-%m-%d %H:%M')} {tz_abbr}".strip()
        except ValueError:
            last_market_poll_local = ""

    eod_processed_today = bool(
        latest_eod_date
        and latest_eod_date >= expected_eod_date
        and (not display_info["is_trading_day"] or latest_eod_date >= active_session_date)
    )
    if requires_initial_eod_sync or not latest_eod_date:
        eod_schedule_label = "Closing prices not yet downloaded"
    elif display_info["is_trading_day"] and latest_eod_date < active_session_date:
        active_dt = date.fromisoformat(active_session_date)
        settled_utc_today, session_target_local = compute_daily_eod_session_target_local(
            active_dt,
            daily_update_time,
            user_tz_name,
        )
        settle_et = settled_utc_today.astimezone(NYSE_TZ)
        settle_et_str = (
            f"{settle_et.hour % 12 or 12}:{settle_et.minute:02d} "
            f"{'AM' if settle_et.hour < 12 else 'PM'} ET"
        )
        if mkt_cadence == "Manual":
            eod_schedule_label = (
                f"Today's EOD signals pending · Click Refresh after {settle_et_str} "
                f"(using {latest_eod_date} close)"
            )
        else:
            target_clock_str = (
                f"{session_target_local.hour % 12 or 12}:{session_target_local.minute:02d} "
                f"{'AM' if session_target_local.hour < 12 else 'PM'} "
                f"{session_target_local.tzname() or ''}"
            ).strip()
            if effective_now < session_target_local:
                eod_schedule_label = (
                    f"Next EOD signal update: Today {target_clock_str} "
                    f"(using {latest_eod_date} close)"
                )
            else:
                eod_schedule_label = (
                    f"Today's EOD signals ready to sync "
                    f"(scheduled {target_clock_str} · using {latest_eod_date} close)"
                )
    elif display_info["is_trading_day"] and latest_eod_date >= active_session_date:
        eod_schedule_label = f"Today's EOD signals processed ({latest_eod_date} close)"
    elif trading_days_behind == 0:
        eod_schedule_label = f"EOD signals processed through {latest_eod_date} close"
    else:
        sched_day_word = "trading day" if trading_days_behind == 1 else "trading days"
        eod_schedule_label = (
            f"EOD signals {trading_days_behind} {sched_day_word} behind "
            f"({latest_eod_date} close · click Refresh)"
        )

    is_unrefreshed_seed = bool(not last_market_poll_at)
    is_stale = bool(requires_initial_eod_sync or not latest_eod_date or trading_days_behind >= 1)
    intraday_active = False
    intraday_as_of_et = ""

    if requires_initial_eod_sync or not latest_eod_date:
        status_state = "stale"
        status_badge_label = "Stale · No closing prices"
        prices_through_label = "No closing prices downloaded yet"
        status_detail = (
            f"No closing market prices downloaded yet (expected through {expected_eod_date}). "
            "Connect to the internet and click Refresh to download settled daily closes."
        )
    elif trading_days_behind >= 1:
        status_state = "stale"
        day_word = "trading day" if trading_days_behind == 1 else "trading days"
        status_badge_label = f"Stale · {trading_days_behind} {day_word} behind"
        prices_through_label = f"Prices through {latest_eod_date} · {trading_days_behind} {day_word} behind"
        status_detail = (
            f"Closing prices end on {latest_eod_date} "
            f"({trading_days_behind} {day_word} behind {expected_eod_date})."
        )
    elif display_info["is_open_or_settling"] and intraday_count > 0:
        intraday_active = True
        q_dt_et = (
            datetime.fromtimestamp(max_intraday_quote_ts, tz=timezone.utc).astimezone(NYSE_TZ)
            if max_intraday_quote_ts is not None and max_intraday_quote_ts > 0
            else effective_now.astimezone(NYSE_TZ)
        )
        quote_hhmm_et = q_dt_et.strftime("%H:%M")
        intraday_as_of_et = f"{active_session_date} {quote_hhmm_et} ET"
        status_state = "current"
        if display_info["is_settling_window"]:
            status_badge_label = "Current"
            prices_through_label = (
                f"Session close · {active_session_date} · EOD through {latest_eod_date}"
            )
        else:
            status_badge_label = "Intraday · Live"
            prices_through_label = (
                f"Intraday quotes · {active_session_date} {quote_hhmm_et} ET · EOD through {latest_eod_date}"
            )
        status_detail = (
            f"Showing intraday session quotes for {active_session_date} ({quote_hhmm_et} ET); "
            f"strategy signals use settled closes through {latest_eod_date}."
        )
    elif display_info["is_open_or_settling"] and latest_eod_date < active_session_date:
        status_state = "prior_close"
        status_badge_label = "Prior close"
        prices_through_label = f"Prior close · {latest_eod_date}"
        status_detail = (
            f"Showing prior settled close ({latest_eod_date}) — "
            "click Refresh to download today's intraday quotes."
        )
    elif is_unrefreshed_seed:
        status_state = "seed_current"
        status_badge_label = "Unrefreshed offline seed"
        prices_through_label = f"Prices through {latest_eod_date}"
        status_detail = (
            f"Showing local closing prices through {latest_eod_date} — click Refresh to verify latest closing quotes."
        )
    else:
        status_state = "current"
        status_badge_label = "Current"
        prices_through_label = f"Prices through {latest_eod_date}"
        status_detail = f"Closing prices are current through {latest_eod_date}."

    return {
        "latest_eod_date": latest_eod_date, "expected_eod_date": expected_eod_date,
        "active_session_date": active_session_date, "intraday_active": intraday_active,
        "intraday_as_of_et": intraday_as_of_et, "trading_days_behind": int(trading_days_behind),
        "last_market_poll_at": last_market_poll_at, "last_market_poll_local": last_market_poll_local,
        "eod_processed_today": eod_processed_today, "eod_schedule_label": eod_schedule_label,
        "requires_initial_eod_sync": bool(requires_initial_eod_sync),
        "is_unrefreshed_seed": is_unrefreshed_seed, "is_stale": is_stale,
        "status_state": status_state, "status_badge_label": status_badge_label,
        "prices_through_label": prices_through_label, "status_detail": status_detail,
    }
