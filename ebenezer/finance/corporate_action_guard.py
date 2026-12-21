"""
Stateless Ex-Dividend & Corporate-Action Adjustment Lag Guard (`v0.9.0` Workstream 6).

Evaluates settled `'eod'` daily bars in SQLite `market_prices` (`COALESCE(source, 'eod') = 'eod'`)
with zero schema changes and zero fabricated prices:
  1. Fail-closed fund-only eligibility (`classify_corporate_action_fund_eligibility`), excluding
     single stocks, leveraged ETFs (`"Leveraged ETF"` / `"Lev ETF"`), crypto, cash/ultrashort,
     currency funds, yield indices, and uncached or unverified stub tickers.
  2. 4-gate suspect corporate-action detector (`detect_suspect_corporate_actions`) across a
     `5`-NYSE-session window (`sessions_elapsed = count_trading_days_after(t, ref_nyse_date) <= 5`),
     with offline calendar-month distribution seasonality recovered from stored `adj_close / close_price`.
  3. Active portfolio due-repoll discovery (`list_due_corporate_action_repoll_tickers`) for
     `08:45 ET` pre-open targeted Yahoo checks on sessions `t + 1` through `t + 5`.
"""

from __future__ import annotations

import calendar
from datetime import date, datetime, time, timezone
import functools
import json
import math
from pathlib import Path
from typing import Any, Collection, Dict, Iterable, List, Mapping, Optional, Set, Tuple, Union

from ebenezer.config import (
    BOND_TICKERS,
    CASH_TICKERS,
    DEFAULT_MARKET_POLL_INTERVAL,
    DecumulationKeys,
    PRIMARY_PORTFOLIO_ID,
    get_default_db_path,
)
from ebenezer.db.connection import get_db_connection
from ebenezer.finance.date_utils import (
    NYSE_TZ,
    count_trading_days_after,
    get_nyse_date,
    get_nyse_display_session_info,
    get_next_trading_day,
    is_trading_day,
)
from ebenezer.finance.strategy_config import (
    is_yahoo_quotable_ticker,
    load_default_investing_strategies,
    normalize_trend_rule,
    resolve_tightest_stop_distance,
    validate_and_merge_trend_strategies,
)
from ebenezer.ticker_metadata import (
    BUNDLED_METADATA_PATH,
    EXPLICIT_TICKER_MAP,
    load_ticker_metadata,
)

__all__ = [
    "CORPORATE_ACTION_SESSION_CAP",
    "PREOPEN_REPOLL_TIME_ET",
    "classify_corporate_action_fund_eligibility",
    "detect_suspect_corporate_actions",
    "list_due_corporate_action_repoll_tickers",
]

CORPORATE_ACTION_SESSION_CAP: int = 5
PREOPEN_REPOLL_TIME_ET: time = time(8, 45)

_CANONICAL_CLASS_ALIASES: Dict[str, str] = {
    "stock": "Stock",
    "leveraged etf": "Leveraged ETF",
    "lev etf": "Leveraged ETF",
    "crypto": "Crypto",
    "cash": "Cash",
    "currency": "Currency",
    "yield index": "Yield Index",
    "bond": "Bond",
    "lt bond": "Long-Term Bond",
    "long-term bond": "Long-Term Bond",
    "commodity": "Commodity",
    "realty": "Real Estate",
    "real estate": "Real Estate",
    "tech eq": "Tech Equity",
    "tech equity": "Tech Equity",
    "val eq": "Value Equity",
    "value equity": "Value Equity",
    "equity": "Equity",
    "alternative": "Alternative",
}

_EXCLUDED_CORPORATE_ACTION_CLASSES: frozenset[str] = frozenset(
    {"Stock", "Leveraged ETF", "Crypto", "Cash", "Currency", "Yield Index"}
)

_ELIGIBLE_FUND_CLASSES: frozenset[str] = frozenset(
    {
        "Equity", "Bond", "Long-Term Bond", "Commodity", "Real Estate",
        "Tech Equity", "Value Equity", "Alternative",
    }
)


@functools.lru_cache(maxsize=1)
def _load_bundled_ticker_metadata() -> Dict[str, Dict[str, Any]]:
    if not BUNDLED_METADATA_PATH.is_file():
        return {}
    data = json.loads(BUNDLED_METADATA_PATH.read_text(encoding="utf-8"))
    return data if isinstance(data, dict) else {}


def _normalize_metadata_class_label(raw_cls: Any) -> str:
    clean = str(raw_cls or "").strip()
    if not clean:
        return ""
    return _CANONICAL_CLASS_ALIASES.get(clean.lower(), clean)


def _extract_investing_map(
    investing_strategies: Optional[Mapping[str, Any]],
) -> Mapping[str, Any]:
    if investing_strategies is None:
        return load_default_investing_strategies()
    nested = investing_strategies.get("investing")
    if isinstance(nested, Mapping) and "stock-etfs" not in investing_strategies:
        return nested
    return investing_strategies


def _build_curated_fund_lookup(
    inv_map: Mapping[str, Any],
    bundled_meta: Mapping[str, Any],
) -> Tuple[Set[str], Dict[str, str]]:
    large_cap_stocks = {
        str(t).strip().upper()
        for t in ((inv_map.get("stocks-large-cap") or {}).get("tickers") or ())
        if str(t or "").strip()
    }
    excluded_syms: Set[str] = set(CASH_TICKERS) | large_cap_stocks
    for sym_k, cls_v in EXPLICIT_TICKER_MAP.items():
        if _normalize_metadata_class_label(cls_v) in _EXCLUDED_CORPORATE_ACTION_CLASSES:
            excluded_syms.add(sym_k.strip().upper())
    for sym_k, meta_v in bundled_meta.items():
        if isinstance(meta_v, Mapping):
            norm_b = _normalize_metadata_class_label(meta_v.get("class"))
            if norm_b in _EXCLUDED_CORPORATE_ACTION_CLASSES:
                excluded_syms.add(str(sym_k).strip().upper())

    fund_class_by_sym: Dict[str, str] = {}
    for sym_b in sorted(set(BOND_TICKERS) - excluded_syms):
        fund_class_by_sym[sym_b] = "Bond"

    cat_default_cls = (
        ("stock-etfs", "Equity"),
        ("bond-etfs", "Bond"),
        ("alternative-assets", "Commodity"),
    )
    for cat_key, default_cls in cat_default_cls:
        block = inv_map.get(cat_key)
        if not isinstance(block, Mapping):
            continue
        for raw_t in block.get("tickers") or ():
            sym_t = str(raw_t or "").strip().upper()
            if sym_t and sym_t not in excluded_syms:
                fund_class_by_sym.setdefault(sym_t, default_cls)

    for sym_e, raw_cls_e in EXPLICIT_TICKER_MAP.items():
        clean_e = sym_e.strip().upper()
        norm_e = _normalize_metadata_class_label(raw_cls_e)
        if clean_e not in excluded_syms and norm_e in _ELIGIBLE_FUND_CLASSES:
            fund_class_by_sym[clean_e] = norm_e

    for sym_f in list(fund_class_by_sym.keys()):
        b_entry = bundled_meta.get(sym_f)
        if isinstance(b_entry, Mapping):
            norm_b = _normalize_metadata_class_label(b_entry.get("class"))
            if norm_b in _ELIGIBLE_FUND_CLASSES:
                fund_class_by_sym[sym_f] = norm_b

    return large_cap_stocks, fund_class_by_sym


def classify_corporate_action_fund_eligibility(
    ticker: str,
    *,
    ticker_metadata: Optional[Mapping[str, Any]] = None,
    bundled_metadata: Optional[Mapping[str, Any]] = None,
    investing_strategies: Optional[Mapping[str, Any]] = None,
) -> Tuple[bool, str]:
    """
    Fail-closed fund classifier returning `(eligible, canonical_asset_class)`:
      - Excludes empty, `'CASH'`, `CASH_TICKERS`, `^` yield indices, `-USD` crypto pairs,
        non-quotable symbols, `stocks-large-cap`, `'Stock'`, `'Leveraged ETF'` / `'Lev ETF'`,
        `'Crypto'`, `'Cash'`, `'Currency'`, and `'Yield Index'`.
      - Fails closed as `(False, 'Unknown')` on uncached symbols absent from curated fund sets
        and on auto-fallback `'Equity'` stubs (`name.strip().upper() == sym` when absent from
        `bundled_metadata` and curated fund sets).
    """
    sym = (ticker or "").strip().upper()
    if not sym:
        return False, "Unknown"
    if sym == "CASH" or sym in CASH_TICKERS:
        return False, "Cash"
    if sym.startswith("^"):
        return False, "Yield Index"
    if sym.endswith("-USD"):
        return False, "Crypto"
    if not is_yahoo_quotable_ticker(sym):
        return False, "Unknown"

    inv_map = _extract_investing_map(investing_strategies)
    bundled_meta = (
        bundled_metadata if bundled_metadata is not None else _load_bundled_ticker_metadata()
    )
    active_meta = ticker_metadata if ticker_metadata is not None else load_ticker_metadata()
    large_cap_stocks, curated_fund_classes = _build_curated_fund_lookup(inv_map, bundled_meta)

    if sym in large_cap_stocks:
        return False, "Stock"

    if sym in EXPLICIT_TICKER_MAP:
        explicit_cls = _normalize_metadata_class_label(EXPLICIT_TICKER_MAP[sym])
        if explicit_cls in _EXCLUDED_CORPORATE_ACTION_CLASSES:
            return False, explicit_cls

    entry = active_meta.get(sym) if isinstance(active_meta, Mapping) else None
    if isinstance(entry, Mapping):
        norm_cls = _normalize_metadata_class_label(entry.get("class"))
        if norm_cls in _EXCLUDED_CORPORATE_ACTION_CLASSES:
            return False, norm_cls
        if norm_cls == "Equity":
            raw_name = str(entry.get("name") or "").strip()
            has_name_key = "name" in entry
            is_stub_name = (has_name_key and raw_name.upper() == sym) or (not has_name_key)
            if (
                is_stub_name
                and sym not in bundled_meta
                and sym not in curated_fund_classes
            ):
                return False, "Unknown"
        if norm_cls in _ELIGIBLE_FUND_CLASSES:
            return True, norm_cls

    b_entry = bundled_meta.get(sym) if isinstance(bundled_meta, Mapping) else None
    if isinstance(b_entry, Mapping):
        norm_b = _normalize_metadata_class_label(b_entry.get("class"))
        if norm_b in _EXCLUDED_CORPORATE_ACTION_CLASSES:
            return False, norm_b

    if sym in curated_fund_classes:
        return True, curated_fund_classes[sym]

    return False, "Unknown"


def _normalize_utc_dt(now_utc: Optional[datetime]) -> datetime:
    eff = now_utc if now_utc is not None else datetime.now(timezone.utc)
    if eff.tzinfo is None or eff.tzinfo.utcoffset(eff) is None:
        return eff.replace(tzinfo=timezone.utc)
    return eff.astimezone(timezone.utc)


def _format_gap_magnitude_pct(abs_gap_pct: float) -> str:
    rounded_2 = round(abs_gap_pct, 2)
    if abs(rounded_2 - round(rounded_2, 1)) < 1e-9:
        return f"{rounded_2:.1f}"
    return f"{rounded_2:.2f}"


def _scan_prior_month_distribution_seasonality(
    parsed_bars: List[Tuple[date, float, float, float]],
    suspect_idx: int,
    target_month: int,
) -> Tuple[Optional[str], Optional[float], str]:
    """
    Scans stored `'eod'` pairs `(d - 1, d)` strictly prior to `suspect_idx` (`d < t`)
    for historical distribution steps `(f_d / f_{d-1}) - 1 >= 0.03` in `target_month`,
    recovering `%` of prior close via `(1 - f_{d-1} / f_d) * 100`.
    """
    step_pcts: List[float] = []
    for idx in range(1, suspect_idx):
        d_prev, _op_prev, cl_prev, adj_prev = parsed_bars[idx - 1]
        d_curr, _op_curr, cl_curr, adj_curr = parsed_bars[idx]
        if d_curr.month != target_month:
            continue
        if not (1 <= count_trading_days_after(d_prev, d_curr) <= 5):
            continue
        if not all(
            math.isfinite(v) and v > 0.0 for v in (cl_prev, adj_prev, cl_curr, adj_curr)
        ):
            continue
        f_prev = adj_prev / cl_prev
        f_curr = adj_curr / cl_curr
        if f_prev <= 0.0 or f_curr <= 0.0:
            continue
        if (f_curr / f_prev) - 1.0 >= 0.03:
            pct_of_price = (1.0 - (f_prev / f_curr)) * 100.0
            if pct_of_price > 0.0:
                step_pcts.append(pct_of_price)

    if not step_pcts:
        return None, None, ""

    month_name = calendar.month_name[target_month]
    max_pct = round(max(step_pcts), 1)
    if len(step_pcts) >= 2:
        note = f"Earlier {month_name} distributions reached {max_pct:.1f}% of price."
    else:
        note = f"An earlier {month_name} distribution reached {max_pct:.1f}% of price."
    return month_name, max_pct, note


def _resolve_next_recheck_et(
    t_date: date,
    nyse_now: datetime,
    is_daily_poll: bool,
) -> Optional[str]:
    if not is_daily_poll:
        return None
    nyse_today = nyse_now.date()
    if nyse_today <= t_date:
        candidate_day = get_next_trading_day(t_date)
    elif is_trading_day(nyse_today) and nyse_now.time() < PREOPEN_REPOLL_TIME_ET:
        candidate_day = nyse_today
    else:
        candidate_day = get_next_trading_day(nyse_today)

    if 1 <= count_trading_days_after(t_date, candidate_day) <= CORPORATE_ACTION_SESSION_CAP:
        return f"{candidate_day.isoformat()} 08:45 ET"
    return None


def detect_suspect_corporate_actions(
    tickers: Iterable[str],
    *,
    rules_by_ticker: Optional[Mapping[str, Collection[str]]] = None,
    investing_strategies: Optional[Mapping[str, Any]] = None,
    market_poll_interval: str = DEFAULT_MARKET_POLL_INTERVAL,
    db_path: Optional[Union[str, Path]] = None,
    now_utc: Optional[datetime] = None,
    ticker_metadata: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Dict[str, Any]]:
    """
    Stateless 4-gate suspect corporate-action detector over settled `'eod'` rows in `market_prices`.
    Returns `{SYM: warning_dict}` for active suspects within `<= 5` NYSE sessions of `session_date`.
    """
    eff_now = _normalize_utc_dt(now_utc)
    nyse_now = eff_now.astimezone(NYSE_TZ)
    display_info = get_nyse_display_session_info(eff_now)
    nyse_today = date.fromisoformat(str(display_info["nyse_date_iso"]))

    raw_poll = str(market_poll_interval or DEFAULT_MARKET_POLL_INTERVAL).strip().lower()
    is_daily_poll = raw_poll not in ("manual", "disabled")

    bundled_meta = _load_bundled_ticker_metadata()
    active_meta = ticker_metadata if ticker_metadata is not None else load_ticker_metadata()
    inv_cfg = (
        investing_strategies
        if investing_strategies is not None
        else load_default_investing_strategies()
    )

    eligible_class_by_sym: Dict[str, str] = {}
    for raw_t in tickers or ():
        sym = str(raw_t or "").strip().upper()
        if not sym or sym in eligible_class_by_sym:
            continue
        eligible, asset_cls = classify_corporate_action_fund_eligibility(
            sym,
            ticker_metadata=active_meta,
            bundled_metadata=bundled_meta,
            investing_strategies=inv_cfg,
        )
        if eligible:
            eligible_class_by_sym[sym] = asset_cls

    if not eligible_class_by_sym:
        return {}

    resolved_db = Path(db_path) if db_path is not None else get_default_db_path()
    if not resolved_db.is_file() or resolved_db.stat().st_size == 0:
        return {}

    sorted_syms = sorted(eligible_class_by_sym.keys())
    warnings_out: Dict[str, Dict[str, Any]] = {}
    with get_db_connection(db_path=resolved_db, write=False) as conn:
        has_mp = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='market_prices'"
        ).fetchone()
        if has_mp is None:
            return {}

        def _parse_bar_rows(raw_seq: Any) -> List[Tuple[date, float, float, float]]:
            out_b: List[Tuple[date, float, float, float]] = []
            for r in raw_seq:
                dt_str = str(r["price_date"] or "")[:10]
                if len(dt_str) != 10:
                    continue
                try:
                    dt_obj = date.fromisoformat(dt_str)
                    op_f = float(r["open_price"])
                    cl_f = float(r["close_price"])
                    acl_f = float(r["adj_close"])
                except (TypeError, ValueError):
                    continue
                out_b.append((dt_obj, op_f, cl_f, acl_f))
            return out_b

        trailing_limit = CORPORATE_ACTION_SESSION_CAP + 2
        for sym in sorted_syms:
            desc_rows = conn.execute(
                """
                SELECT price_date, open_price, close_price, adj_close
                FROM market_prices
                WHERE ticker = ?
                  AND COALESCE(source, 'eod') = 'eod'
                ORDER BY price_date DESC
                LIMIT ?
                """,
                (sym, trailing_limit),
            ).fetchall()
            if not desc_rows:
                desc_rows = conn.execute(
                    """
                    SELECT price_date, open_price, close_price, adj_close
                    FROM market_prices
                    WHERE UPPER(TRIM(ticker)) = ?
                      AND COALESCE(source, 'eod') = 'eod'
                    ORDER BY price_date DESC
                    LIMIT ?
                    """,
                    (sym, trailing_limit),
                ).fetchall()
            parsed_bars = _parse_bar_rows(reversed(desc_rows))
            if len(parsed_bars) < 2:
                continue
            max_bar_date = parsed_bars[-1][0]
            ref_nyse_date = max(max_bar_date, nyse_today)
            sym_rules = (rules_by_ticker or {}).get(sym, ())
            tightest_stop_dist = resolve_tightest_stop_distance(
                sym,
                sym_rules,
                investing_strategies=inv_cfg,
            )

            for k in range(len(parsed_bars) - 1, 0, -1):
                t_date, open_t, close_t, adj_t = parsed_bars[k]
                sessions_elapsed = count_trading_days_after(t_date, ref_nyse_date)
                if sessions_elapsed > CORPORATE_ACTION_SESSION_CAP:
                    break

                prev_date, _open_prev, close_prev, adj_prev = parsed_bars[k - 1]
                if not (1 <= count_trading_days_after(prev_date, t_date) <= 3):
                    continue

                if not all(
                    math.isfinite(v) and v > 0.0
                    for v in (open_t, close_t, adj_t, close_prev, adj_prev)
                ):
                    continue

                raw_open_t = open_t * close_t / adj_t
                gap = (raw_open_t / close_prev) - 1.0
                is_dist = (gap <= -0.04) or (
                    gap < 0.0
                    and tightest_stop_dist is not None
                    and abs(gap) >= 0.50 * tightest_stop_dist
                )
                is_rev_split = gap >= 0.40
                if not (is_dist or is_rev_split):
                    continue

                intraday_ret = (close_t / raw_open_t) - 1.0
                if not (abs(intraday_ret) <= 0.025 and abs(intraday_ret) <= 0.25 * abs(gap)):
                    continue

                if not (abs(adj_prev - close_prev) < 0.001):
                    continue

                kind = "distribution" if is_dist else "reverse_split"
                t_iso = t_date.isoformat()
                if kind == "distribution":
                    hist_rows = conn.execute(
                        """
                        SELECT price_date, open_price, close_price, adj_close
                        FROM market_prices
                        WHERE ticker = ?
                          AND COALESCE(source, 'eod') = 'eod'
                          AND price_date <= ?
                        ORDER BY price_date ASC
                        """,
                        (sym, t_iso),
                    ).fetchall()
                    if not hist_rows:
                        hist_rows = conn.execute(
                            """
                            SELECT price_date, open_price, close_price, adj_close
                            FROM market_prices
                            WHERE UPPER(TRIM(ticker)) = ?
                              AND COALESCE(source, 'eod') = 'eod'
                              AND price_date <= ?
                            ORDER BY price_date ASC
                            """,
                            (sym, t_iso),
                        ).fetchall()
                    hist_bars = _parse_bar_rows(hist_rows)
                    seasonality_month, max_step_pct, seasonality_note = (
                        _scan_prior_month_distribution_seasonality(
                            hist_bars, len(hist_bars) - 1, t_date.month
                        )
                    )
                else:
                    seasonality_month, max_step_pct, seasonality_note = None, None, ""

                next_recheck_et = _resolve_next_recheck_et(t_date, nyse_now, is_daily_poll)
                gap_pct = round(gap * 100.0, 2)
                open_to_close_pct = round(intraday_ret * 100.0, 2)
                prev_iso = prev_date.isoformat()

                abs_gap_txt = _format_gap_magnitude_pct(abs(gap * 100.0))
                o2c_sign = "+" if open_to_close_pct > 0.0 else ""
                o2c_txt = f"{o2c_sign}{open_to_close_pct:.2f}%"
                direction_word = "below" if kind == "distribution" else "above"
                event_noun = "distribution" if kind == "distribution" else "reverse split"

                sentence_1 = (
                    f"{sym} opened {abs_gap_txt}% {direction_word} the prior close on {t_iso} "
                    f"and moved {o2c_txt} after the open."
                )
                if is_daily_poll and next_recheck_et is not None:
                    closing_sentence = (
                        f"Yahoo's adjusted closes may not include this {event_noun} yet; "
                        f"Ebenezer Money re-checks before the next NYSE open ({next_recheck_et})."
                    )
                elif not is_daily_poll:
                    closing_sentence = (
                        f"Yahoo's adjusted closes may not include this {event_noun} yet; "
                        "manual polling is active, so click Refresh to re-check."
                    )
                else:
                    closing_sentence = (
                        f"Yahoo's adjusted closes may not include this {event_noun} yet; "
                        "click Refresh to re-check."
                    )

                desc_parts = [sentence_1]
                if seasonality_note:
                    desc_parts.append(seasonality_note)
                desc_parts.append(closing_sentence)

                badge_label = "Distribution Lag Check" if kind == "distribution" else "Reverse Split Check"
                title = (
                    f"Unadjusted Distribution Check ({sym})"
                    if kind == "distribution"
                    else f"Unadjusted Reverse Split Check ({sym})"
                )
                warnings_out[sym] = {
                    "ticker": sym, "asset_class": eligible_class_by_sym[sym], "kind": kind,
                    "session_date": t_iso, "prior_session_date": prev_iso,
                    "gap_pct": gap_pct, "open_to_close_pct": open_to_close_pct,
                    "sessions_elapsed": int(sessions_elapsed),
                    "sessions_remaining": int(CORPORATE_ACTION_SESSION_CAP - sessions_elapsed),
                    "seasonality_month": seasonality_month,
                    "max_prior_month_step_pct": max_step_pct,
                    "seasonality_note": seasonality_note,
                    "next_recheck_et": next_recheck_et,
                    "badge_label": badge_label, "title": title,
                    "description": " ".join(desc_parts),
                }
                break

    return warnings_out


def list_due_corporate_action_repoll_tickers(
    db_path: Optional[Union[str, Path]] = None,
    *,
    profile: Optional[Mapping[str, Any]] = None,
    now_utc: Optional[datetime] = None,
) -> List[str]:
    """
    Discovers sorted active portfolio suspect tickers whose settled `session_date` (`t`)
    satisfies `1 <= count_trading_days_after(t_date, nyse_date) <= 5` on NYSE trading day `nyse_date`.
    """
    eff_now = _normalize_utc_dt(now_utc)
    nyse_date = get_nyse_date(eff_now)
    if not is_trading_day(nyse_date):
        return []

    resolved_db = Path(db_path) if db_path is not None else get_default_db_path()
    if not resolved_db.is_file() or resolved_db.stat().st_size == 0:
        return []

    default_rule = "none"
    raw_overrides: Any = None
    poll_interval = DEFAULT_MARKET_POLL_INTERVAL

    if isinstance(profile, Mapping):
        default_rule = normalize_trend_rule(profile.get("trend_rule", "none"), strict=False)
        raw_overrides = profile.get(DecumulationKeys.TREND_STRATEGY_OVERRIDES)
        poll_interval = str(
            profile.get("market_poll_interval") or DEFAULT_MARKET_POLL_INTERVAL
        ).strip()

    rules_by_ticker: Dict[str, Set[str]] = {}
    configured_pids: Set[str] = set()
    unavailable_syms: Set[str] = set()

    with get_db_connection(db_path=resolved_db, write=False) as conn:
        tables = {
            str(r["name"])
            for r in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
        }
        if "market_prices" not in tables:
            return []

        if profile is None and "user_profile" in tables:
            prof_cols = {str(r["name"]) for r in conn.execute("PRAGMA table_info(user_profile)").fetchall()}
            sel_cols = [c for c in ("trend_rule", "trend_strategy_overrides", "market_poll_interval") if c in prof_cols]
            if sel_cols:
                prof_row = conn.execute(f"SELECT {', '.join(sel_cols)} FROM user_profile WHERE id = 1").fetchone()
                if prof_row is not None:
                    if "trend_rule" in sel_cols:
                        default_rule = normalize_trend_rule(prof_row["trend_rule"], strict=False)
                    if "trend_strategy_overrides" in sel_cols:
                        raw_overrides = prof_row["trend_strategy_overrides"]
                    if "market_poll_interval" in sel_cols and prof_row["market_poll_interval"]:
                        poll_interval = str(prof_row["market_poll_interval"]).strip()

        if poll_interval.lower() in ("manual", "disabled"):
            return []

        if "market_ticker_backfill_status" in tables:
            unavailable_syms = {
                str(r["sym"])
                for r in conn.execute(
                    "SELECT UPPER(TRIM(ticker)) AS sym FROM market_ticker_backfill_status "
                    "WHERE EB_LOWER(TRIM(status)) = 'unavailable'"
                ).fetchall()
            }

        if "portfolio_sleeves" in tables:
            ps_cols = {str(r["name"]) for r in conn.execute("PRAGMA table_info(portfolio_sleeves)").fetchall()}
            ps_select = [
                "portfolio_id" if "portfolio_id" in ps_cols else f"'{PRIMARY_PORTFOLIO_ID}' AS portfolio_id",
                "ticker", "target_weight_pct", "trend_rule",
                "defensive_ticker" if "defensive_ticker" in ps_cols else "'CASH' AS defensive_ticker",
            ]
            for r in conn.execute(f"SELECT {', '.join(ps_select)} FROM portfolio_sleeves").fetchall():
                if float(r["target_weight_pct"] or 0.0) <= 0.0:
                    continue
                pid_s = str(r["portfolio_id"] or PRIMARY_PORTFOLIO_ID).strip() or PRIMARY_PORTFOLIO_ID
                configured_pids.add(pid_s)
                sym_s = str(r["ticker"] or "").strip().upper()
                if sym_s and sym_s != "CASH" and sym_s not in unavailable_syms:
                    eff_r = "none" if sym_s == "BIL" else normalize_trend_rule(r["trend_rule"], strict=False)
                    rules_by_ticker.setdefault(sym_s, set()).add(eff_r)
                def_s = str(r["defensive_ticker"] or "").strip().upper()
                if def_s and def_s != "CASH" and def_s not in unavailable_syms:
                    rules_by_ticker.setdefault(def_s, set()).add("none")

        if "transactions" in tables:
            tx_cols = {
                str(r["name"]) for r in conn.execute("PRAGMA table_info(transactions)").fetchall()
            }
            rec_clause = (
                "AND EB_LOWER(COALESCE(t.reconcile_status, 'active')) != 'superseded'"
                if "reconcile_status" in tx_cols
                else ""
            )
            if "accounts" in tables:
                acct_cols = {
                    str(r["name"]) for r in conn.execute("PRAGMA table_info(accounts)").fetchall()
                }
                pid_expr = (
                    f"COALESCE(NULLIF(TRIM(a.portfolio_id), ''), '{PRIMARY_PORTFOLIO_ID}')"
                    if "portfolio_id" in acct_cols
                    else f"'{PRIMARY_PORTFOLIO_ID}'"
                )
                closed_clause = "AND COALESCE(a.is_closed, 0) = 0" if "is_closed" in acct_cols else ""
                hold_rows = conn.execute(
                    f"SELECT UPPER(TRIM(t.ticker)) AS sym, {pid_expr} AS pid "
                    "FROM transactions t JOIN accounts a ON a.id = t.account_id "
                    f"WHERE TRIM(COALESCE(t.ticker, '')) != '' AND UPPER(TRIM(t.ticker)) != 'CASH' {rec_clause} {closed_clause} "
                    "GROUP BY t.account_id, UPPER(TRIM(t.ticker)) "
                    "HAVING ABS(SUM(COALESCE(t.shares_delta, 0.0))) > 0.000001"
                ).fetchall()
            else:
                hold_rows = conn.execute(
                    f"SELECT UPPER(TRIM(t.ticker)) AS sym, '{PRIMARY_PORTFOLIO_ID}' AS pid "
                    "FROM transactions t "
                    f"WHERE TRIM(COALESCE(t.ticker, '')) != '' AND UPPER(TRIM(t.ticker)) != 'CASH' {rec_clause} "
                    "GROUP BY t.account_id, UPPER(TRIM(t.ticker)) "
                    "HAVING ABS(SUM(COALESCE(t.shares_delta, 0.0))) > 0.000001"
                ).fetchall()

            for hr in hold_rows:
                sym_h = str(hr["sym"] or "").strip().upper()
                pid_h = str(hr["pid"] or PRIMARY_PORTFOLIO_ID).strip() or PRIMARY_PORTFOLIO_ID
                if not sym_h or sym_h in unavailable_syms:
                    continue
                inferred_rule = (
                    "none"
                    if (pid_h in configured_pids or sym_h == "BIL")
                    else default_rule
                )
                rules_by_ticker.setdefault(sym_h, set()).add(inferred_rule)

    if not rules_by_ticker:
        return []

    _, eff_investing_strategies = validate_and_merge_trend_strategies(raw_overrides, strict=False)
    suspects = detect_suspect_corporate_actions(
        rules_by_ticker.keys(),
        rules_by_ticker=rules_by_ticker,
        investing_strategies=eff_investing_strategies,
        market_poll_interval=poll_interval,
        db_path=resolved_db,
        now_utc=eff_now,
    )
    due: List[str] = []
    for sym, warn in sorted(suspects.items()):
        t_dt = date.fromisoformat(str(warn["session_date"])[:10])
        if t_dt < nyse_date and (
            1 <= count_trading_days_after(t_dt, nyse_date) <= CORPORATE_ACTION_SESSION_CAP
        ):
            due.append(sym)
    return due
