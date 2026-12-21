"""
Pure Intraday Session Parser, Quote Normalizer & SQLite Intraday Persistence for Ebenezer Money.

Parses Yahoo Finance `v8/finance/chart` `range=5d&interval=5m` payloads into regular-session
quotes (`meta.previousClose`, `meta.currentTradingPeriod.regular`) and normalized
`(bar_ts, x_frac, close_price)` 5-minute curves, and persists them into the dedicated
`intraday_quotes` and `intraday_session_bars` SQLite tables (never `market_prices`).
"""

from datetime import date, datetime, time as dt_time, timedelta, timezone
import math
from pathlib import Path
import sqlite3
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple, Union

from ebenezer.config import DEFAULT_TRACKED_MARKET_TICKERS, get_default_db_path
from ebenezer.db.connection import (
    bump_state_revision,
    get_db_connection,
)
from ebenezer.finance.date_utils import NYSE_TZ, eastern_today, get_nyse_regular_session_bounds
from ebenezer.finance.strategy_config import is_yahoo_quotable_ticker
from ebenezer.ticker_metadata import parse_tracked_market_tickers


class YahooIntradaySessions(dict):
    """
    `dict` mapping `{session_date_iso: [close_0, close_1, ...]}` while carrying full regular-session
    quote metadata (`.quotes_by_date`) and `(bar_ts, x_frac, close_price)` bars (`.bars_by_date`).
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.quotes_by_date: Dict[str, Dict[str, Any]] = {}
        self.bars_by_date: Dict[str, List[Tuple[int, float, float]]] = {}


def is_synthetic_or_non_yahoo_symbol(ticker: str) -> bool:
    """
    Identifies synthetic Moneydance placeholders (`MD_*`), 9-character alphanumeric CUSIPs,
    `'CASH'`, or invalid syntax that must never trigger Yahoo Finance network calls (`DRY-24`).
    """
    return not is_yahoo_quotable_ticker(ticker)


def coerce_quote_price(raw_val: Any, is_yield_index: bool) -> Optional[float]:
    """Validates a finite quote price (`> 0.0` for non-`^` securities, any finite float for `^` yields)."""
    if raw_val is None or isinstance(raw_val, bool):
        return None
    try:
        f_val = float(raw_val)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(f_val):
        return None
    if not is_yield_index and f_val <= 0.0:
        return None
    return f_val


def resolve_symbol_regular_bounds_ts(
    clean_ticker: str,
    session_date_iso: str,
    periods_by_date: Optional[Mapping[str, Tuple[int, int]]] = None,
) -> Tuple[int, int]:
    """Returns `(reg_start_ts, reg_end_ts)` in Unix seconds for equities (`09:30–16:00/13:00 ET`) or CBOE yields (`08:20–15:00/13:00 ET`)."""
    if periods_by_date and session_date_iso in periods_by_date:
        return periods_by_date[session_date_iso]
    dt_obj = date.fromisoformat(session_date_iso[:10])
    eq_open, eq_close = get_nyse_regular_session_bounds(dt_obj)
    if clean_ticker.startswith("^"):
        y_open = datetime.combine(dt_obj, dt_time(8, 20), tzinfo=NYSE_TZ)
        y_close_time = dt_time(13, 0) if eq_close.hour == 13 else dt_time(15, 0)
        y_close = datetime.combine(dt_obj, y_close_time, tzinfo=NYSE_TZ)
        return int(y_open.timestamp()), int(y_close.timestamp())
    return int(eq_open.timestamp()), int(eq_close.timestamp())


def parse_iso_utc_age_seconds(raw_ts: Any, ref_utc: datetime) -> Optional[float]:
    """Returns elapsed non-negative seconds from ISO-8601 `raw_ts` to `ref_utc`."""
    s = str(raw_ts or "").strip()
    if not s:
        return None
    try:
        dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return max(0.0, (ref_utc - dt.astimezone(timezone.utc)).total_seconds())
    except ValueError:
        return None


def _extract_trading_periods_by_date(meta: Mapping[str, Any]) -> Dict[str, Tuple[int, int]]:
    periods_by_date: Dict[str, Tuple[int, int]] = {}

    def _record_period(obj: Any) -> None:
        if not isinstance(obj, Mapping):
            return
        try:
            s_ts = int(obj.get("start") or 0)
            e_ts = int(obj.get("end") or 0)
        except (TypeError, ValueError):
            return
        if s_ts > 0 and e_ts > s_ts:
            dt_iso = datetime.fromtimestamp(s_ts, tz=timezone.utc).astimezone(NYSE_TZ).date().isoformat()
            periods_by_date[dt_iso] = (s_ts, e_ts)

    raw_tp = meta.get("tradingPeriods")
    tp_groups: Iterable[Any] = ()
    if isinstance(raw_tp, Mapping):
        tp_groups = raw_tp.get("regular") or ()
    elif isinstance(raw_tp, list):
        tp_groups = raw_tp
    for grp in tp_groups:
        if isinstance(grp, list):
            for item in grp:
                _record_period(item)
        else:
            _record_period(grp)

    cur_tp = meta.get("currentTradingPeriod")
    if isinstance(cur_tp, Mapping):
        _record_period(cur_tp.get("regular"))
    return periods_by_date


def parse_yahoo_5d_5m_chart_payload(
    ticker: str,
    data: Optional[Mapping[str, Any]],
) -> YahooIntradaySessions:
    """
    Parses a Yahoo Finance `v8/finance/chart` `range=5d&interval=5m` payload into regular-session
    quotes and normalized `(bar_ts, x_frac, close_price)` curves. Uses `meta.previousClose`
    (never 5-day `meta.chartPreviousClose`).
    """
    clean_ticker = ticker.strip().upper()
    is_yield_index = clean_ticker.startswith("^")
    out = YahooIntradaySessions()

    chart = data.get("chart") if isinstance(data, Mapping) else None
    results = chart.get("result") if isinstance(chart, Mapping) else None
    if not results or not isinstance(results, list) or not isinstance(results[0], Mapping):
        return out
    res0 = results[0]
    meta_raw = res0.get("meta")
    meta: Mapping[str, Any] = meta_raw if isinstance(meta_raw, Mapping) else {}
    periods_by_date = _extract_trading_periods_by_date(meta)

    reg_mkt_price = coerce_quote_price(meta.get("regularMarketPrice"), is_yield_index)
    reg_mkt_open = coerce_quote_price(meta.get("regularMarketOpen"), is_yield_index)
    raw_mkt_time = meta.get("regularMarketTime")
    reg_mkt_time: Optional[int] = None
    reg_mkt_date_iso: Optional[str] = None
    if raw_mkt_time is not None and not isinstance(raw_mkt_time, bool):
        try:
            parsed_t = int(raw_mkt_time)
            if parsed_t > 0:
                reg_mkt_time = parsed_t
                reg_mkt_date_iso = (
                    datetime.fromtimestamp(parsed_t, tz=timezone.utc).astimezone(NYSE_TZ).date().isoformat()
                )
        except (TypeError, ValueError):
            reg_mkt_time = None
            reg_mkt_date_iso = None

    # Strictly use 1-day `previousClose` / `regularMarketPreviousClose` — NEVER `chartPreviousClose`.
    meta_prev_close = coerce_quote_price(meta.get("previousClose"), is_yield_index)
    if meta_prev_close is None:
        meta_prev_close = coerce_quote_price(meta.get("regularMarketPreviousClose"), is_yield_index)

    timestamps = res0.get("timestamp") or []
    quote_list = (res0.get("indicators") or {}).get("quote") or [{}]
    ohlc = quote_list[0] if quote_list and isinstance(quote_list[0], Mapping) else {}
    closes = ohlc.get("close") or []
    opens = ohlc.get("open") or []

    raw_by_date: Dict[str, List[Tuple[int, Optional[float], float]]] = {}
    if timestamps and len(closes) == len(timestamps):
        has_opens = isinstance(opens, list) and len(opens) == len(timestamps)
        for idx, (ts_raw, cl_raw) in enumerate(zip(timestamps, closes)):
            cl_f = coerce_quote_price(cl_raw, is_yield_index)
            if cl_f is None or ts_raw is None or isinstance(ts_raw, bool):
                continue
            try:
                ts_i = int(ts_raw)
            except (TypeError, ValueError):
                continue
            op_f = coerce_quote_price(opens[idx], is_yield_index) if has_opens else None
            dt_iso = datetime.fromtimestamp(ts_i, tz=timezone.utc).astimezone(NYSE_TZ).date().isoformat()
            raw_by_date.setdefault(dt_iso, []).append((ts_i, op_f, cl_f))

    candidate_dates = set(raw_by_date.keys())
    if reg_mkt_price is not None and reg_mkt_time is not None and reg_mkt_date_iso:
        r_start_chk, _ = resolve_symbol_regular_bounds_ts(
            clean_ticker, reg_mkt_date_iso, periods_by_date
        )
        if reg_mkt_time >= r_start_chk:
            candidate_dates.add(reg_mkt_date_iso)

    sorted_dates = sorted(candidate_dates)
    if not sorted_dates:
        return out

    latest_date_iso = reg_mkt_date_iso or sorted_dates[-1]
    prev_session_last_close: Optional[float] = None

    for dt_iso in sorted_dates:
        reg_start, reg_end = resolve_symbol_regular_bounds_ts(
            clean_ticker, dt_iso, periods_by_date
        )
        span = max(60, reg_end - reg_start)
        dedup_ts: Dict[int, Tuple[Optional[float], float]] = {}
        for ts_i, op_f, cl_f in raw_by_date.get(dt_iso, ()):
            if reg_start <= ts_i <= reg_end + 60:
                dedup_ts[ts_i] = (op_f, cl_f)

        ordered_ts = sorted(dedup_ts.keys())
        bars_list: List[Tuple[int, float, float]] = []
        open_price_val: Optional[float] = None

        if ordered_ts:
            first_op, first_cl = dedup_ts[ordered_ts[0]]
            open_price_val = first_op if first_op is not None else first_cl
            for b_ts in ordered_ts:
                _, b_cl = dedup_ts[b_ts]
                xf = round(min(1.0, max(0.0, (b_ts - reg_start) / float(span))), 6)
                bars_list.append((b_ts, xf, round(b_cl, 4)))
            if bars_list[0][0] > reg_start and open_price_val is not None:
                bars_list.insert(0, (reg_start, 0.0, round(open_price_val, 4)))

        is_meta_session = (
            reg_mkt_price is not None
            and reg_mkt_time is not None
            and reg_mkt_date_iso == dt_iso
            and reg_mkt_time >= reg_start
        )
        if is_meta_session and reg_mkt_price is not None and reg_mkt_time is not None:
            if open_price_val is None:
                open_price_val = reg_mkt_open if reg_mkt_open is not None else reg_mkt_price
            if not bars_list:
                bars_list.append((reg_start, 0.0, round(open_price_val, 4)))
            eff_qts = max(reg_start, min(reg_end, int(reg_mkt_time)))
            latest_xf = round(min(1.0, max(0.0, (eff_qts - reg_start) / float(span))), 6)
            rounded_last = round(reg_mkt_price, 4)
            if eff_qts > bars_list[-1][0]:
                bars_list.append((eff_qts, latest_xf, rounded_last))
            elif len(bars_list) == 1:
                bars_list.append((max(reg_start + 1, eff_qts), latest_xf, rounded_last))
            else:
                last_b_ts, last_b_xf, _ = bars_list[-1]
                bars_list[-1] = (last_b_ts, max(last_b_xf, latest_xf), rounded_last)
            quote_ts_val = int(reg_mkt_time)
        elif bars_list:
            quote_ts_val = int(bars_list[-1][0])
        else:
            continue

        if not bars_list or open_price_val is None:
            continue

        out[dt_iso] = [b[2] for b in bars_list]
        out.bars_by_date[dt_iso] = bars_list

        resolved_prev: Optional[float] = None
        if dt_iso == latest_date_iso and meta_prev_close is not None:
            resolved_prev = round(meta_prev_close, 4)
        elif prev_session_last_close is not None:
            resolved_prev = round(prev_session_last_close, 4)

        out.quotes_by_date[dt_iso] = {
            "ticker": clean_ticker,
            "session_date": dt_iso,
            "open_price": round(open_price_val, 4),
            "last_price": round(bars_list[-1][2], 4),
            "prev_close": resolved_prev,
            "session_start_ts": int(reg_start),
            "session_end_ts": int(reg_end),
            "quote_ts": int(quote_ts_val),
        }
        prev_session_last_close = bars_list[-1][2]

    return out


def upsert_intraday_session_data(
    db_path: Optional[Union[str, Path]] = None,
    *,
    quotes: Iterable[Mapping[str, Any]] = (),
    bars_by_ticker_date: Optional[Mapping[Tuple[str, str], Sequence[Tuple[int, float, float]]]] = None,
    now_utc: Optional[datetime] = None,
    bump_revision: bool = True,
) -> int:
    """
    Atomically persists intraday quotes (`intraday_quotes`) and 5-minute regular-session bars
    (`intraday_session_bars`), prunes rows older than 7 calendar days, and bumps `state_revision`
    when rows are written. Never writes to `market_prices`.
    """
    resolved_db = Path(db_path) if db_path is not None else get_default_db_path()
    eff_now = now_utc if now_utc is not None else datetime.now(timezone.utc)
    fetched_iso = eff_now.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    nyse_today = eastern_today(eff_now)
    retention_cutoff_iso = (nyse_today - timedelta(days=7)).isoformat()

    quotes_list = [dict(q) for q in quotes if isinstance(q, Mapping)]
    bars_map = dict(bars_by_ticker_date or {})
    if not quotes_list and not bars_map:
        return 0

    written = 0
    with get_db_connection(db_path=resolved_db, write=True) as conn:
        conn.execute("DELETE FROM intraday_quotes WHERE session_date < ?", (retention_cutoff_iso,))
        conn.execute(
            "DELETE FROM intraday_session_bars WHERE session_date < ?", (retention_cutoff_iso,)
        )

        quote_rows: List[Tuple[str, str, float, float, float, int, int, int, str]] = []
        for q in quotes_list:
            sym = str(q.get("ticker") or "").strip().upper()
            s_dt = str(q.get("session_date") or "")[:10]
            if not sym or not s_dt or s_dt < retention_cutoff_iso:
                continue
            is_y = sym.startswith("^")
            op_v = coerce_quote_price(q.get("open_price"), is_y)
            lp_v = coerce_quote_price(q.get("last_price"), is_y)
            pc_v = coerce_quote_price(q.get("prev_close"), is_y)
            if pc_v is None:
                prior_row = conn.execute(
                    """
                    SELECT close_price
                    FROM market_prices
                    WHERE ticker = ?
                      AND COALESCE(source, 'eod') = 'eod'
                      AND price_date < ?
                    ORDER BY price_date DESC
                    LIMIT 1
                    """,
                    (sym, s_dt),
                ).fetchone()
                if prior_row is not None:
                    pc_v = coerce_quote_price(prior_row["close_price"], is_y)
            if op_v is None or lp_v is None or pc_v is None:
                continue
            s_start, s_end = resolve_symbol_regular_bounds_ts(sym, s_dt)
            try:
                q_start = int(q.get("session_start_ts") or s_start)
                q_end = int(q.get("session_end_ts") or s_end)
                q_ts = int(q.get("quote_ts") or q_end)
            except (TypeError, ValueError):
                q_start, q_end, q_ts = s_start, s_end, s_end
            q_fetched = str(q.get("fetched_at") or fetched_iso)
            quote_rows.append((sym, s_dt, op_v, lp_v, pc_v, q_start, q_end, q_ts, q_fetched))

        if quote_rows:
            conn.executemany(
                """
                INSERT OR REPLACE INTO intraday_quotes (
                    ticker, session_date, open_price, last_price, prev_close,
                    session_start_ts, session_end_ts, quote_ts, fetched_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                quote_rows,
            )
            written += len(quote_rows)

        for (raw_sym, raw_dt), raw_bars in bars_map.items():
            sym = str(raw_sym or "").strip().upper()
            s_dt = str(raw_dt or "")[:10]
            if not sym or not s_dt or s_dt < retention_cutoff_iso or not raw_bars:
                continue
            is_y = sym.startswith("^")
            clean_bars: List[Tuple[str, str, int, float, float]] = []
            for b_ts, b_xf, b_cl in raw_bars:
                cl_v = coerce_quote_price(b_cl, is_y)
                if cl_v is None:
                    continue
                xf_v = min(1.0, max(0.0, float(b_xf)))
                clean_bars.append((sym, s_dt, int(b_ts), round(xf_v, 6), round(cl_v, 4)))
            if clean_bars:
                conn.execute(
                    "DELETE FROM intraday_session_bars WHERE ticker = ? AND session_date = ?",
                    (sym, s_dt),
                )
                conn.executemany(
                    """
                    INSERT OR REPLACE INTO intraday_session_bars (
                        ticker, session_date, bar_ts, x_frac, close_price
                    ) VALUES (?, ?, ?, ?, ?)
                    """,
                    clean_bars,
                )
                written += len(clean_bars)

        if written > 0 and bump_revision:
            bump_state_revision("intraday_quotes", conn=conn)

    return written


def synthesize_bars_from_plain_closes(
    sym: str,
    dt_iso: str,
    closes: Sequence[float],
) -> List[Tuple[int, float, float]]:
    """Builds evenly spaced `(bar_ts, x_frac, close_price)` tuples when a test double returns plain closes."""
    if not closes:
        return []
    reg_start, reg_end = resolve_symbol_regular_bounds_ts(sym, dt_iso)
    span = max(60, reg_end - reg_start)
    n = len(closes)
    if n == 1:
        return [(reg_start, 0.0, round(float(closes[0]), 4))]
    bars: List[Tuple[int, float, float]] = []
    for idx, cl_v in enumerate(closes):
        xf = round(idx / float(n - 1), 6)
        b_ts = reg_start + int(round(xf * span))
        bars.append((b_ts, xf, round(float(cl_v), 4)))
    return bars


def collect_intraday_poll_tickers(conn: sqlite3.Connection) -> Tuple[List[str], List[str]]:
    """
    Returns `(all_intraday_tickers, tracked_strip_tickers)` combining `user_profile.tracked_market_tickers`
    and active held security symbols in open accounts (excluding `'CASH'` and non-Yahoo symbols).
    """
    prof_row = conn.execute(
        "SELECT tracked_market_tickers FROM user_profile WHERE id = 1"
    ).fetchone()
    raw_tracked = str(
        (prof_row["tracked_market_tickers"] if prof_row else "") or DEFAULT_TRACKED_MARKET_TICKERS
    )
    tracked_syms = [
        sym
        for sym in parse_tracked_market_tickers(raw_tracked, strict=False)
        if not is_synthetic_or_non_yahoo_symbol(sym)
    ]
    held_syms: Set[str] = set()
    has_tx = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='transactions'"
    ).fetchone()
    has_accts = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='accounts'"
    ).fetchone()
    if has_tx is not None and has_accts is not None:
        rows = conn.execute(
            """
            SELECT UPPER(TRIM(t.ticker)) AS sym
            FROM transactions t
            JOIN accounts a ON a.id = t.account_id
            WHERE COALESCE(a.is_closed, 0) = 0
              AND TRIM(COALESCE(t.ticker, '')) != ''
              AND UPPER(TRIM(t.ticker)) != 'CASH'
              AND COALESCE(t.reconcile_status, 'active') != 'superseded'
            GROUP BY t.account_id, UPPER(TRIM(t.ticker))
            HAVING ABS(SUM(t.shares_delta)) > 0.000001
            """
        ).fetchall()
        for r in rows:
            s_val = str(r["sym"] or "").strip().upper()
            if s_val and not is_synthetic_or_non_yahoo_symbol(s_val):
                held_syms.add(s_val)

    unavailable_syms: Set[str] = set()
    has_bf = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='market_ticker_backfill_status'"
    ).fetchone()
    if has_bf is not None:
        for r in conn.execute(
            "SELECT UPPER(TRIM(ticker)) AS sym FROM market_ticker_backfill_status WHERE EB_LOWER(TRIM(status)) = 'unavailable'"
        ).fetchall():
            unavailable_syms.add(str(r["sym"] or "").strip().upper())

    ordered_all: List[str] = []
    for sym in [*tracked_syms, *sorted(held_syms)]:
        if sym not in unavailable_syms and sym not in ordered_all:
            ordered_all.append(sym)
    return ordered_all, [s for s in tracked_syms if s not in unavailable_syms]
