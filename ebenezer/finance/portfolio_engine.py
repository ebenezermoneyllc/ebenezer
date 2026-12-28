"""
Target Portfolio Strategy, Trend-Following Rules (SMA / MMA), Drift vs. Live Register,
and Strategy vs. Benchmarks Engine for Ebenezer Money.

Evaluates single-sleeve and 3-band ensemble backtests via `ebenezer.finance.trade_engine`,
`ebenezer.finance.strategy_config`, and `ebenezer.finance.decumulation_cone_engine`.
"""

from collections import OrderedDict
from datetime import date, datetime
import hashlib
import json
from pathlib import Path
import struct
import threading
from typing import Any, Dict, FrozenSet, Iterable, List, Mapping, Optional, Sequence, Set, Tuple, Union
import numpy as np
import pandas as pd

from ebenezer.config import (
    DEFAULT_DEFENSIVE_SWEEP_TICKER, DEFAULT_INFLATION_RATE, DEFAULT_MARKET_POLL_INTERVAL,
    DEFAULT_MC_RUNS, DEFAULT_MC_SEED, DEFAULT_RETIREMENT_RETURN_BASIS, DEFAULT_SLIPPAGE_RATE,
    DecumulationKeys, MODEL_PORTFOLIOS, PRIMARY_PORTFOLIO_ID, RETURN_HAIRCUT_LABELS,
    STRATEGY_BUY_AND_HOLD, STRATEGY_EXCESS_RETURN_MMA, STRATEGY_EXCESS_RETURN_SMA, STRATEGY_MA,
    TRADING_DAYS_PER_YEAR, VALID_RETURN_HAIRCUTS, get_default_db_path,
)
from ebenezer.finance.actual_returns_engine import compute_actual_portfolio_returns, parse_optional_iso_date
from ebenezer.finance.core import apply_return_haircut, calculate_annualized_volatility, calculate_cagr
from ebenezer.finance.corporate_action_guard import detect_suspect_corporate_actions
from ebenezer.finance.decumulation_cone_engine import run_historical_monte_carlo_cones
from ebenezer.finance.portfolio_comparison import (
    attach_wash_sale_and_actual_returns_to_portfolios, build_allocation_drift_table,
    build_backtest_window_series, build_cold_boot_portfolio_comparison,
    build_synced_portfolio_comparison_entry, build_trade_highlights, compute_calendar_years_elapsed,
    compute_sleeves_asset_allocation, finalize_portfolio_comparison_stats, format_short_rule_label,
    format_signal_status, format_trend_rule_label, model_portfolio_sleeves,
    reconcile_row_tax_bucket_fields, resolve_retirement_return_basis_selection,
    resolve_sleeve_defensive_ticker, summarize_portfolio_rule_label,
)
from ebenezer.finance.strategy_config import (
    build_model_portfolio_presets, normalize_defensive_sweep_ticker,
    normalize_portfolio_strategy_source, normalize_trend_rule,
    resolve_investing_category_block, validate_and_merge_trend_strategies,
)
from ebenezer.finance.trade_engine import (
    calculate_first_valid_index, simulate_backtest, simulate_ensemble_backtest,
)
from ebenezer.finance.wash_sale_engine import compute_wash_sale_exposure
from ebenezer.db.connection import get_db_connection, is_mcp_readonly_mode
from ebenezer.market_data import (
    REQUIRED_COLD_BOOT_EOD_TICKERS, compute_market_price_freshness, ensure_market_data_seeded,
    get_market_db_coherence_sig, list_distinct_raw_market_price_tickers, load_aligned_price_matrix,
    load_risk_free_rate_series, seed_offline_market_data_if_available,
)
from ebenezer.models import EnsembleParams, StrategyParams
from ebenezer.ticker_metadata import is_synthetic_security_identifier, is_yahoo_quotable_ticker

_SLEEVE_BACKTEST_CACHE_MAXSIZE = 512
_GROUP_FVI_CACHE_MAXSIZE = 256
_VALID_EOD_TICKERS_CACHE_MAXSIZE = 64
_DEFENSIVE_SWEEP_MAPS_CACHE_MAXSIZE = 128
_SLEEVE_BACKTEST_CACHE_LOCK = threading.Lock()
_GROUP_FVI_CACHE_LOCK = threading.Lock()
_VALID_EOD_TICKERS_CACHE_LOCK = threading.Lock()
_DEFENSIVE_SWEEP_MAPS_CACHE_LOCK = threading.Lock()
_SLEEVE_BACKTEST_CACHE: "OrderedDict[bytes, Tuple[np.ndarray, np.ndarray, float, float, str]]" = (
    OrderedDict()
)
_GROUP_FVI_CACHE: "OrderedDict[bytes, int]" = OrderedDict()
_VALID_EOD_TICKERS_CACHE: "OrderedDict[Tuple[Any, ...], FrozenSet[str]]" = OrderedDict()
_DEFENSIVE_SWEEP_MAPS_CACHE: "OrderedDict[Tuple[Any, ...], Tuple[_TaggedDict, _TaggedDict, _TaggedDict, _TaggedDict]]" = (
    OrderedDict()
)

_PACK_F64_PAIR = struct.Struct("<dd").pack
_PACK_F64 = struct.Struct("<d").pack
_PACK_U64 = struct.Struct("<Q").pack
_PACK_I64 = struct.Struct("<q").pack


class _TaggedDict(dict):
    """Dictionary subclass carrying a precomputed content digest (`_wc_digest`) for O(1) cache keying."""

    _wc_digest: bytes


def clear_portfolio_simulation_caches() -> None:
    """Clears the thread-safe bounded LRU caches for sleeve backtests, group FVI, valid tickers, and sweeps."""
    with _SLEEVE_BACKTEST_CACHE_LOCK:
        _SLEEVE_BACKTEST_CACHE.clear()
    with _GROUP_FVI_CACHE_LOCK:
        _GROUP_FVI_CACHE.clear()
    with _VALID_EOD_TICKERS_CACHE_LOCK:
        _VALID_EOD_TICKERS_CACHE.clear()
    with _DEFENSIVE_SWEEP_MAPS_CACHE_LOCK:
        _DEFENSIVE_SWEEP_MAPS_CACHE.clear()


def _investing_strategies_sig_bytes(investing_strategies: Optional[Dict[str, Any]]) -> bytes:
    if investing_strategies is None:
        return b"DEFAULT"
    return json.dumps(investing_strategies, sort_keys=True, default=str).encode("utf-8")


def _hash_ca_map(hasher: Any, mapping: Optional[Mapping[Any, Any]]) -> None:
    if mapping is None:
        hasher.update(b"\x00")
        return
    digest = getattr(mapping, "_wc_digest", None)
    if isinstance(mapping, _TaggedDict) and isinstance(digest, bytes):
        hasher.update(b"\x01")
        hasher.update(_PACK_U64(len(digest)))
        hasher.update(digest)
        return
    hasher.update(b"\x02")
    hasher.update(_PACK_U64(len(mapping)))
    items = sorted(
        mapping.items(),
        key=lambda kv: (0, int(kv[0].toordinal())) if hasattr(kv[0], "toordinal") else (1, str(kv[0])),
    )
    for d_key, val in items:
        if hasattr(d_key, "toordinal"):
            hasher.update(b"D")
            hasher.update(_PACK_I64(int(d_key.toordinal())))
        else:
            k_bytes = str(d_key).encode("utf-8")
            hasher.update(b"S")
            hasher.update(_PACK_U64(len(k_bytes)))
            hasher.update(k_bytes)
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            hasher.update(b"F")
            hasher.update(_PACK_F64(float(val)))
        else:
            v_bytes = str(val).encode("utf-8")
            hasher.update(b"T")
            hasher.update(_PACK_U64(len(v_bytes)))
            hasher.update(v_bytes)


def _normalize_trend_rule(rule: str) -> str:
    return normalize_trend_rule(rule, strict=False)


def resolve_investing_category_and_params(
    ticker: str,
    trend_rule: str,
    slippage_rate: float = DEFAULT_SLIPPAGE_RATE,
    investing_strategies: Optional[Dict[str, Any]] = None,
) -> Tuple[str, Union[StrategyParams, List[EnsembleParams]], List[StrategyParams]]:
    """
    Resolves the `investing` asset category and exact `StrategyParams` /
    `EnsembleParams` for `ticker` and `trend_rule` from `ebenezer/data/strategies.json`
    (merged with any validated `user_profile.trend_strategy_overrides`).
    """
    norm_rule = _normalize_trend_rule(trend_rule)
    sym = (ticker or "").strip().upper()
    if not sym:
        raise ValueError("Ticker symbol cannot be empty.")
    if slippage_rate < 0.0:
        raise ValueError(f"slippage_rate cannot be negative, got {slippage_rate}.")
    matched_cat, cat_block = resolve_investing_category_block(
        sym,
        investing_strategies=investing_strategies,
    )

    if norm_rule == "none" or sym in ("BIL", "CASH"):
        bh = StrategyParams(
            strategy_id=STRATEGY_BUY_AND_HOLD,
            ma_short=0,
            ma_long=0,
            stop_loss=0.0,
            slippage_rate=0.0,
            short_term_tax_rate=0.0,
            long_term_tax_rate=0.0,
        )
        return matched_cat, bh, [bh]

    if norm_rule == "MA":
        ma_list = cat_block.get(STRATEGY_MA)
        if not isinstance(ma_list, list) or not ma_list:
            raise RuntimeError(f"Missing '{STRATEGY_MA}' configuration in category '{matched_cat}'.")
        m_cfg = ma_list[0]
        mp_ma = StrategyParams(
            strategy_id=STRATEGY_MA,
            ma_short=int(m_cfg["ma_short"]),
            ma_long=int(m_cfg["ma_long"]),
            stop_loss=float(m_cfg["stop_loss"]),
            slippage_rate=float(slippage_rate),
            short_term_tax_rate=0.0,
            long_term_tax_rate=0.0,
        )
        return matched_cat, mp_ma, [mp_ma]

    if norm_rule == "SMA":
        sma_list = cat_block.get(STRATEGY_EXCESS_RETURN_SMA)
        if not isinstance(sma_list, list) or not sma_list:
            raise RuntimeError(
                f"Missing '{STRATEGY_EXCESS_RETURN_SMA}' configuration in category '{matched_cat}'."
            )
        s_cfg = sma_list[0]
        sp = StrategyParams(
            strategy_id=STRATEGY_EXCESS_RETURN_SMA,
            ma_short=int(s_cfg["ma_short"]),
            ma_long=int(s_cfg["ma_long"]),
            stop_loss=float(s_cfg["stop_loss"]),
            slippage_rate=float(slippage_rate),
            short_term_tax_rate=0.0,
            long_term_tax_rate=0.0,
        )
        return matched_cat, sp, [sp]

    mma_list = cat_block.get(STRATEGY_EXCESS_RETURN_MMA)
    if not isinstance(mma_list, list) or len(mma_list) != 3:
        raise RuntimeError(
            f"Missing or invalid 3-band '{STRATEGY_EXCESS_RETURN_MMA}' configuration in category '{matched_cat}'."
        )
    total_pct = sum(float(item["percent_of_portfolio"]) for item in mma_list)
    if total_pct <= 0.0:
        raise RuntimeError(f"MMA band weights in '{matched_cat}' must sum to a positive total.")
    ensemble_list: List[EnsembleParams] = []
    raw_members: List[StrategyParams] = []
    for idx, item in enumerate(mma_list):
        w = float(item["percent_of_portfolio"]) / total_pct
        mp = StrategyParams(
            strategy_id=STRATEGY_EXCESS_RETURN_MMA,
            ma_short=int(item["ma_short"]),
            ma_long=int(item["ma_long"]),
            stop_loss=float(item["stop_loss"]),
            slippage_rate=float(slippage_rate),
            short_term_tax_rate=0.0,
            long_term_tax_rate=0.0,
        )
        raw_members.append(mp)
        ensemble_list.append(
            EnsembleParams(
                strategy_id=f"{STRATEGY_EXCESS_RETURN_MMA}_{idx + 1}",
                weight=w,
                params=mp,
            )
        )
    return matched_cat, ensemble_list, raw_members


def get_valid_eod_tickers_set(
    db_path: Optional[Union[str, Path]] = None,
    extra_tickers: Optional[List[str]] = None,
) -> set[str]:
    """
    Seeds any configured offline fixture (zero network calls) and returns the set of
    uppercase ticker symbols in `market_prices` that have at least 30 settled `'eod'` bars.
    """
    if not is_mcp_readonly_mode():
        seed_offline_market_data_if_available(db_path=db_path, extra_tickers=extra_tickers)
    if db_path is not None:
        resolved = Path(db_path)
        if not resolved.is_file() or resolved.stat().st_size == 0:
            return set()
    coh_sig = get_market_db_coherence_sig(db_path)
    if coh_sig is not None:
        with _VALID_EOD_TICKERS_CACHE_LOCK:
            cached = _VALID_EOD_TICKERS_CACHE.get(coh_sig)
            if cached is not None:
                _VALID_EOD_TICKERS_CACHE.move_to_end(coh_sig)
                return set(cached)

    with get_db_connection(db_path=db_path, write=False) as conn:
        cur = conn.cursor()
        cur.row_factory = None
        if cur.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='market_prices'"
        ).fetchone() is None:
            return set()
        variants_by_sym: Dict[str, List[str]] = {}
        for raw_t in list_distinct_raw_market_price_tickers(conn):
            norm_sym = str(raw_t).strip().upper()
            if norm_sym:
                variants_by_sym.setdefault(norm_sym, []).append(raw_t)
        valid_syms: Set[str] = set()
        for norm_sym, raw_variants in variants_by_sym.items():
            val_clause = (
                "1 = 1"
                if norm_sym.startswith("^")
                else "(ticker LIKE '^%' OR (open_price > 0.0 AND adj_close > 0.0))"
            )
            if len(raw_variants) == 1:
                hit = cur.execute(
                    f"SELECT 1 FROM market_prices WHERE ticker = ? "
                    f"AND COALESCE(source, 'eod') = 'eod' AND {val_clause} LIMIT 1 OFFSET 29",
                    (raw_variants[0],),
                ).fetchone()
            else:
                ph = ",".join("?" for _ in raw_variants)
                hit = cur.execute(
                    f"SELECT 1 FROM market_prices WHERE ticker IN ({ph}) "
                    f"AND COALESCE(source, 'eod') = 'eod' AND {val_clause} LIMIT 1 OFFSET 29",
                    raw_variants,
                ).fetchone()
            if hit is not None:
                valid_syms.add(norm_sym)
    if coh_sig is not None:
        with _VALID_EOD_TICKERS_CACHE_LOCK:
            _VALID_EOD_TICKERS_CACHE[coh_sig] = frozenset(valid_syms)
            _VALID_EOD_TICKERS_CACHE.move_to_end(coh_sig)
            while len(_VALID_EOD_TICKERS_CACHE) > _VALID_EOD_TICKERS_CACHE_MAXSIZE:
                _VALID_EOD_TICKERS_CACHE.popitem(last=False)
    return valid_syms


def resolve_effective_portfolio_sleeves(
    saved_sleeves: Optional[List[Dict[str, Any]]],
    buckets: Dict[str, Any],
    default_trend_rule: str = "none",
    db_path: Optional[Union[str, Path]] = None,
) -> Tuple[List[Dict[str, Any]], bool]:
    """
    Resolves `(effective_sleeves, is_user_defined)` for the target portfolio:
      1. If `saved_sleeves` has user-configured rows, returns them directly (`is_user_defined=True`).
      2. Otherwise derives an allocation from open holdings that have `>= 30` settled `'eod'` rows.
      3. Returns `([], False)` when no sleeves or backtestable holdings exist (never inventing a dummy allocation).
    """
    norm_default_rule = _normalize_trend_rule(default_trend_rule)
    if saved_sleeves:
        cleaned = [
            {
                "ticker": str(s["ticker"]).strip().upper(),
                "target_weight_pct": round(float(s["target_weight_pct"]), 4),
                "trend_rule": _normalize_trend_rule(str(s.get("trend_rule", "none"))),
                "defensive_ticker": str(s.get("defensive_ticker") or "CASH").strip().upper() or "CASH",
            }
            for s in saved_sleeves
            if float(s.get("target_weight_pct", 0.0)) > 0.0
        ]
        if cleaned:
            return cleaned, True

    raw_td = buckets.get("ticker_dollars") or {}
    raw_iw = buckets.get("invested_weights") or {}

    cand_syms = sorted(
        {
            str(sym).strip().upper()
            for sym in (*raw_td.keys(), *raw_iw.keys())
            if is_yahoo_quotable_ticker(str(sym))
        }
    )
    valid_db_tickers = get_valid_eod_tickers_set(db_path=db_path, extra_tickers=cand_syms or None)

    usable: Dict[str, float] = {}
    if raw_td:
        usable = {
            str(sym).strip().upper(): float(val)
            for sym, val in raw_td.items()
            if float(val) > 0.0
            and is_yahoo_quotable_ticker(str(sym))
            and str(sym).strip().upper() in valid_db_tickers
        }
    if not usable and raw_iw:
        has_only_synthetic_or_empty_td = not raw_td or all(
            is_synthetic_security_identifier(str(sym)) for sym in raw_td.keys()
        )
        if has_only_synthetic_or_empty_td:
            usable = {
                str(sym).strip().upper(): float(w)
                for sym, w in raw_iw.items()
                if float(w) > 0.0
                and (
                    str(sym).strip().upper() == "CASH"
                    or (
                        is_yahoo_quotable_ticker(str(sym))
                        and str(sym).strip().upper() in valid_db_tickers
                    )
                )
            }
    tot = sum(usable.values())
    if tot > 0.0:
        derived = []
        running = 0.0
        items = sorted(usable.items(), key=lambda kv: (-kv[1], kv[0]))
        for idx, (sym, w) in enumerate(items):
            if idx == len(items) - 1:
                pct = round(max(0.01, 100.0 - running), 2)
            else:
                pct = round((w / tot) * 100.0, 2)
                running += pct
            eff_r = "none" if sym in ("CASH", "BIL") else norm_default_rule
            derived.append(
                {
                    "ticker": sym,
                    "target_weight_pct": pct,
                    "trend_rule": eff_r,
                    "defensive_ticker": "CASH",
                }
            )
        return derived, False

    cash_bal_only = float(buckets.get("cash_bal", 0.0))
    if cash_bal_only > 0.0 and not raw_td:
        return [
            {
                "ticker": "CASH",
                "target_weight_pct": 100.0,
                "trend_rule": "none",
                "defensive_ticker": "CASH",
            }
        ], False

    return [], False


def _resolve_active_defensive_sweep_ticker(
    defensive_sweep_ticker: Optional[str] = None,
    db_path: Optional[Union[str, Path]] = None,
) -> str:
    """
    Resolves the active global defensive sweep ticker from explicit override,
    persisted `user_profile.defensive_sweep_ticker`, or `DEFAULT_DEFENSIVE_SWEEP_TICKER` (`'BIL'`).
    """
    if defensive_sweep_ticker is not None:
        return normalize_defensive_sweep_ticker(defensive_sweep_ticker, strict=True)
    if db_path is not None:
        resolved = Path(db_path)
        if resolved.is_file() and resolved.stat().st_size > 0:
            with get_db_connection(db_path=resolved, write=False) as conn:
                has_up = conn.execute(
                    "SELECT 1 FROM sqlite_master WHERE type='table' AND name='user_profile'"
                ).fetchone()
                if has_up:
                    cols = {
                        str(r[1]) for r in conn.execute("PRAGMA table_info(user_profile)").fetchall()
                    }
                    if "defensive_sweep_ticker" in cols:
                        row = conn.execute(
                            "SELECT defensive_sweep_ticker FROM user_profile WHERE id = 1"
                        ).fetchone()
                        if row is not None:
                            return normalize_defensive_sweep_ticker(
                                row["defensive_sweep_ticker"], strict=False
                            )
    return DEFAULT_DEFENSIVE_SWEEP_TICKER


def _resolve_active_market_poll_interval(
    db_path: Optional[Union[str, Path]] = None,
) -> str:
    resolved = Path(db_path) if db_path is not None else get_default_db_path()
    if resolved.is_file() and resolved.stat().st_size > 0:
        with get_db_connection(db_path=resolved, write=False) as conn:
            has_up = conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='user_profile'"
            ).fetchone()
            if has_up:
                cols = {
                    str(r[1]) for r in conn.execute("PRAGMA table_info(user_profile)").fetchall()
                }
                if "market_poll_interval" in cols:
                    row = conn.execute(
                        "SELECT market_poll_interval FROM user_profile WHERE id = 1"
                    ).fetchone()
                    if row is not None and row["market_poll_interval"]:
                        return str(row["market_poll_interval"]).strip()
    return DEFAULT_MARKET_POLL_INTERVAL


def collect_sleeves_required_eod_tickers(
    sleeves: Iterable[Mapping[str, Any]],
    defensive_sweep_ticker: Optional[str] = None,
    db_path: Optional[Union[str, Path]] = None,
) -> List[str]:
    """
    Returns sorted non-`'CASH'` EOD tickers required by `sleeves`, including each sleeve's
    primary `ticker`, any explicit non-`'CASH'` `defensive_ticker`, and the resolved global
    `defensive_sweep_ticker` when a trend sleeve omits an explicit `defensive_ticker`.
    """
    active_sweep = _resolve_active_defensive_sweep_ticker(
        defensive_sweep_ticker=defensive_sweep_ticker,
        db_path=db_path,
    )
    out: Set[str] = set()
    for s in sleeves:
        sym = str(s.get("ticker") or "").strip().upper()
        if sym and sym != "CASH":
            out.add(sym)
        raw_def = str(s.get("defensive_ticker") or "").strip().upper()
        if raw_def and raw_def != "CASH":
            out.add(normalize_defensive_sweep_ticker(raw_def, strict=True))
        raw_rule = str(s.get("trend_rule") or "none").strip()
        eff_rule = "none" if sym in ("CASH", "BIL") else _normalize_trend_rule(raw_rule)
        if eff_rule != "none":
            resolved_def = resolve_sleeve_defensive_ticker(dict(s), active_sweep, eff_rule)
            if resolved_def and resolved_def != "CASH":
                out.add(resolved_def)
    return sorted(out)


def _load_defensive_sweep_eod_bars(
    def_sym: str,
    db_path: Optional[Union[str, Path]] = None,
    *,
    allow_network: bool = False,
) -> List[Tuple[str, float, float]]:
    """
    Seeds offline fixture data when available (or live EOD data when `allow_network=True`) and returns
    sorted `(price_date, open_price, adj_close)` rows with `COALESCE(source, 'eod') = 'eod'`,
    raising `ValueError` if fewer than 30 valid bars exist.
    """
    if not is_mcp_readonly_mode():
        if allow_network:
            ensure_market_data_seeded(db_path=db_path, extra_tickers=[def_sym])
        else:
            seed_offline_market_data_if_available(db_path=db_path, extra_tickers=[def_sym])
    with get_db_connection(db_path=db_path, write=False) as conn:
        cur = conn.cursor()
        cur.row_factory = None
        rows = cur.execute(
            "SELECT price_date, open_price, adj_close FROM market_prices "
            "WHERE ticker = ? AND COALESCE(source, 'eod') = 'eod' "
            "AND open_price > 0.0 AND adj_close > 0.0 ORDER BY price_date ASC",
            (def_sym,),
        ).fetchall()
    if len(rows) < 30:
        raise ValueError(
            f"Defensive sweep ticker '{def_sym}' requires at least 30 empirical EOD bars (found {len(rows)})."
        )
    return [(str(r[0])[:10], float(r[1]), float(r[2])) for r in rows]


def _build_defensive_sweep_maps(
    def_sym: str,
    dates_list: List[str],
    db_path: Optional[Union[str, Path]] = None,
    cache: Optional[Dict[Any, Any]] = None,
) -> Tuple[
    Optional[Dict[date, float]],
    Optional[Dict[date, str]],
    Optional[Dict[date, float]],
    Optional[Dict[date, float]],
]:
    """
    Builds `(ca_returns, ca_holdings, ca_open_to_close_returns, ca_close_to_open_returns)` aligned
    onto `dates_list` without truncating `dates_list` to `def_sym`'s inception date.
    Pre-inception dates are omitted from `ca_returns` so `trade_engine` falls back to `^IRX` T-bill yields.
    """
    if def_sym == "CASH" or not dates_list:
        return None, None, None, None

    cache_key = (def_sym, str(dates_list[0])[:10], str(dates_list[-1])[:10], len(dates_list))
    if cache is not None and cache_key in cache:
        return cache[cache_key]

    if not is_mcp_readonly_mode():
        seed_offline_market_data_if_available(db_path=db_path, extra_tickers=[def_sym])
    coh_sig = get_market_db_coherence_sig(db_path)
    global_key = (coh_sig, *cache_key) if coh_sig is not None else None
    if global_key is not None:
        with _DEFENSIVE_SWEEP_MAPS_CACHE_LOCK:
            cached_maps = _DEFENSIVE_SWEEP_MAPS_CACHE.get(global_key)
            if cached_maps is not None:
                _DEFENSIVE_SWEEP_MAPS_CACHE.move_to_end(global_key)
        if cached_maps is not None:
            if cache is not None:
                cache[cache_key] = cached_maps
            return cached_maps

    bars = _load_defensive_sweep_eod_bars(def_sym, db_path=db_path)
    def_by_date: Dict[str, Tuple[float, float]] = {dt_s: (op, cl) for dt_s, op, cl in bars}

    first_target_iso = str(dates_list[0])[:10]
    prev_def_cl: Optional[float] = None
    for dt_s, _op, cl in bars:
        if dt_s < first_target_iso:
            prev_def_cl = cl
        else:
            break

    ca_returns: _TaggedDict = _TaggedDict()
    ca_holdings: _TaggedDict = _TaggedDict()
    ca_open_to_close: _TaggedDict = _TaggedDict()
    ca_close_to_open: _TaggedDict = _TaggedDict()

    for d_str in dates_list:
        d_iso = str(d_str)[:10]
        d_obj = date.fromisoformat(d_iso)
        bar = def_by_date.get(d_iso)
        if bar is not None:
            op, cl = bar
            ca_holdings[d_obj] = def_sym
            ca_open_to_close[d_obj] = (cl / op) - 1.0
            if prev_def_cl is not None:
                ca_returns[d_obj] = (cl / prev_def_cl) - 1.0
                ca_close_to_open[d_obj] = (op / prev_def_cl) - 1.0
            prev_def_cl = cl
        elif prev_def_cl is not None:
            ca_holdings[d_obj] = def_sym
            ca_returns[d_obj] = 0.0

    h_def = hashlib.blake2b(digest_size=16)
    def_hdr = (
        f"{def_sym}|{str(dates_list[0])[:10]}|{str(dates_list[-1])[:10]}|{len(dates_list)}\n".encode(
            "utf-8"
        )
    )
    h_def.update(_PACK_U64(len(def_hdr)))
    h_def.update(def_hdr)
    dates_join = "\n".join(str(d)[:10] for d in dates_list).encode("ascii")
    h_def.update(_PACK_U64(len(dates_join)))
    h_def.update(dates_join)
    h_def.update(_PACK_U64(len(bars)))
    for dt_s, op, cl in bars:
        h_def.update(dt_s.encode("ascii"))
        h_def.update(_PACK_F64_PAIR(float(op), float(cl)))
    base_digest = h_def.digest()
    ca_returns._wc_digest = base_digest + b":ret"
    ca_holdings._wc_digest = base_digest + b":hld"
    ca_open_to_close._wc_digest = base_digest + b":o2c"
    ca_close_to_open._wc_digest = base_digest + b":c2o"

    result = (ca_returns, ca_holdings, ca_open_to_close, ca_close_to_open)
    if global_key is not None:
        with _DEFENSIVE_SWEEP_MAPS_CACHE_LOCK:
            _DEFENSIVE_SWEEP_MAPS_CACHE[global_key] = result
            _DEFENSIVE_SWEEP_MAPS_CACHE.move_to_end(global_key)
            while len(_DEFENSIVE_SWEEP_MAPS_CACHE) > _DEFENSIVE_SWEEP_MAPS_CACHE_MAXSIZE:
                _DEFENSIVE_SWEEP_MAPS_CACHE.popitem(last=False)
    if cache is not None:
        cache[cache_key] = result
    return result


def simulate_sleeve_via_trade_engine(
    ticker: str,
    dates_list: List[str],
    closes: np.ndarray,
    opens: np.ndarray,
    rf_array: np.ndarray,
    trend_rule: str,
    force_fvi: int,
    slippage_rate: float = DEFAULT_SLIPPAGE_RATE,
    investing_strategies: Optional[Dict[str, Any]] = None,
    ca_returns: Optional[Dict[date, float]] = None,
    ca_holdings: Optional[Dict[date, str]] = None,
    ca_open_to_close_returns: Optional[Dict[date, float]] = None,
    ca_close_to_open_returns: Optional[Dict[date, float]] = None,
) -> Tuple[np.ndarray, np.ndarray, float, float, str]:
    """
    Executes `ebenezer.finance.trade_engine` (`simulate_backtest` or `simulate_ensemble_backtest`)
    on a single ticker sleeve and returns
    `(daily_returns, daily_exposure_signals, latest_signal, prev_signal, rule_details)`.
    """
    n_days = len(dates_list)
    if n_days == 0:
        raise ValueError("dates_list cannot be empty.")
    if len(closes) != n_days or len(opens) != n_days or len(rf_array) != n_days:
        raise ValueError("closes, opens, and rf_array must match len(dates_list).")
    sym = (ticker or "").strip().upper()
    if not sym:
        raise ValueError("Ticker symbol cannot be empty.")
    if slippage_rate < 0.0:
        raise ValueError(f"slippage_rate cannot be negative, got {slippage_rate}.")
    norm_rule = _normalize_trend_rule(trend_rule)
    if sym == "CASH":
        rf_daily = np.power(1.0 + np.maximum(rf_array, 0.0), 1.0 / float(TRADING_DAYS_PER_YEAR)) - 1.0
        if force_fvi > 0:
            rf_daily[:force_fvi] = 0.0
        return rf_daily, np.ones(n_days, dtype=float), 1.0, 1.0, "Cash reserve (3-month T-bill yield)"

    closes_f64 = np.ascontiguousarray(closes, dtype=np.float64)
    opens_f64 = np.ascontiguousarray(opens, dtype=np.float64)
    rf_f64 = np.ascontiguousarray(rf_array, dtype=np.float64)
    strat_sig = _investing_strategies_sig_bytes(investing_strategies)
    dates_bytes = "\n".join(str(d)[:10] for d in dates_list).encode("ascii")

    h_slv = hashlib.blake2b(digest_size=24)
    meta_bytes = f"{sym}|{norm_rule}|{int(force_fvi)}|{round(float(slippage_rate), 12):.12f}".encode(
        "utf-8"
    )
    h_slv.update(_PACK_U64(len(meta_bytes)))
    h_slv.update(meta_bytes)
    h_slv.update(_PACK_U64(len(strat_sig)))
    h_slv.update(strat_sig)
    h_slv.update(_PACK_U64(len(dates_bytes)))
    h_slv.update(dates_bytes)
    h_slv.update(_PACK_U64(n_days))
    h_slv.update(closes_f64.tobytes())
    h_slv.update(opens_f64.tobytes())
    h_slv.update(rf_f64.tobytes())
    _hash_ca_map(h_slv, ca_returns)
    _hash_ca_map(h_slv, ca_holdings)
    _hash_ca_map(h_slv, ca_open_to_close_returns)
    _hash_ca_map(h_slv, ca_close_to_open_returns)
    sleeve_cache_key = h_slv.digest()

    with _SLEEVE_BACKTEST_CACHE_LOCK:
        cached_sleeve = _SLEEVE_BACKTEST_CACHE.get(sleeve_cache_key)
        if cached_sleeve is not None:
            _SLEEVE_BACKTEST_CACHE.move_to_end(sleeve_cache_key)
    if cached_sleeve is not None:
        c_rets, c_sigs, c_latest, c_prev, c_details = cached_sleeve
        return c_rets.copy(), c_sigs.copy(), c_latest, c_prev, c_details

    rf_pct = np.maximum(rf_f64 * 100.0, 1e-4)
    df = pd.DataFrame(
        {
            "date": dates_list,
            "adj_open": opens_f64,
            "adj_close": closes_f64,
            "risk_free_interest_rate": rf_pct,
        }
    )
    matched_cat, params_obj, raw_members = resolve_investing_category_and_params(
        sym,
        norm_rule,
        slippage_rate=slippage_rate,
        investing_strategies=investing_strategies,
    )
    df.attrs["ticker"] = sym
    df.attrs["category"] = matched_cat

    if isinstance(params_obj, list):
        bt_res = simulate_ensemble_backtest(
            df,
            params_obj,
            initial_wealth=1.0,
            force_fvi=force_fvi,
            ca_returns=ca_returns,
            ca_holdings=ca_holdings,
            ca_open_to_close_returns=ca_open_to_close_returns,
            ca_close_to_open_returns=ca_close_to_open_returns,
        )
        # Inspect per-band state from ensemble trades
        active_by_sid: Dict[str, bool] = {}
        for tr in bt_res.trades:
            sid = str(getattr(tr, "strategy_id", ""))
            ttype = str(getattr(tr, "trade_type", ""))
            if ttype in ("OPEN", "PENDING_BUY"):
                active_by_sid[sid] = True
            elif ttype == "PENDING_SELL":
                active_by_sid[sid] = False
        band_parts: List[str] = []
        for cfg in params_obj:
            sid = cfg.strategy_id
            is_on = active_by_sid.get(sid, False)
            band_parts.append(f"{cfg.params.ma_short}d {'ON' if is_on else 'Cash'}")
        rf_days = raw_members[0].ma_long if raw_members else 120
        rule_details = f"{' · '.join(band_parts)} (vs. {rf_days}d T-bill yield)"
    else:
        bt_res = simulate_backtest(
            df,
            params_obj,
            initial_capital=1.0,
            force_fvi=force_fvi,
            ca_returns=ca_returns,
            ca_holdings=ca_holdings,
            ca_open_to_close_returns=ca_open_to_close_returns,
            ca_close_to_open_returns=ca_close_to_open_returns,
        )
        if norm_rule == "none" or sym == "BIL":
            rule_details = "100% invested at all times"
        elif norm_rule == "MA":
            stop_pct = int(round((1.0 - float(params_obj.stop_loss)) * 100.0)) if params_obj.stop_loss > 0 else 0
            stop_txt = f" · {stop_pct}% trailing stop" if stop_pct > 0 else ""
            rule_details = f"{params_obj.ma_short}d price average vs. {params_obj.ma_long}d price average{stop_txt}"
        else:
            stop_pct = int(round((1.0 - float(params_obj.stop_loss)) * 100.0)) if params_obj.stop_loss > 0 else 0
            stop_txt = f" · {stop_pct}% trailing stop" if stop_pct > 0 else ""
            rule_details = (
                f"{params_obj.ma_short}d annualized return vs. {params_obj.ma_long}d T-bill yield{stop_txt}"
            )

    eq = np.asarray(bt_res.equity_curve, dtype=float)
    rets = np.zeros(n_days, dtype=float)
    if n_days > 1:
        rets[1:] = (eq[1:] / np.maximum(eq[:-1], 1e-9)) - 1.0
    if force_fvi > 0:
        rets[:force_fvi] = 0.0

    sigs = np.asarray(bt_res.signals, dtype=float)
    if norm_rule == "none" or sym == "BIL":
        latest_sig = 1.0
        prev_sig = 1.0
    else:
        latest_sig = max(0.0, min(1.0, float(bt_res.latest_signal)))
        prev_sig = max(0.0, min(1.0, float(sigs[-1]))) if len(sigs) > 0 else latest_sig

    with _SLEEVE_BACKTEST_CACHE_LOCK:
        _SLEEVE_BACKTEST_CACHE[sleeve_cache_key] = (
            rets.copy(),
            sigs.copy(),
            latest_sig,
            prev_sig,
            rule_details,
        )
        _SLEEVE_BACKTEST_CACHE.move_to_end(sleeve_cache_key)
        while len(_SLEEVE_BACKTEST_CACHE) > _SLEEVE_BACKTEST_CACHE_MAXSIZE:
            _SLEEVE_BACKTEST_CACHE.popitem(last=False)
    return rets.copy(), sigs.copy(), latest_sig, prev_sig, rule_details


def _compute_group_shared_fvi(
    needed_pairs_set: set[Tuple[str, str]],
    dates_seq: List[str],
    close_map: Dict[str, np.ndarray],
    open_map: Dict[str, np.ndarray],
    rf_vec: np.ndarray,
    slippage_rate: float = DEFAULT_SLIPPAGE_RATE,
    investing_strategies: Optional[Dict[str, Any]] = None,
) -> int:
    sorted_pairs = sorted((str(s), str(r)) for s, r in needed_pairs_set)
    if slippage_rate < 0.0 and any(s != "CASH" and r != "none" for s, r in sorted_pairs):
        raise ValueError(f"slippage_rate cannot be negative, got {slippage_rate}.")

    rf_f64 = np.ascontiguousarray(rf_vec, dtype=np.float64)
    strat_sig = _investing_strategies_sig_bytes(investing_strategies)
    dates_bytes = "\n".join(str(d)[:10] for d in dates_seq).encode("ascii")

    h_fvi = hashlib.blake2b(digest_size=24)
    pairs_bytes = json.dumps(sorted_pairs).encode("utf-8")
    h_fvi.update(_PACK_U64(len(pairs_bytes)))
    h_fvi.update(pairs_bytes)
    h_fvi.update(_PACK_F64(round(float(slippage_rate), 12)))
    h_fvi.update(_PACK_U64(len(strat_sig)))
    h_fvi.update(strat_sig)
    h_fvi.update(_PACK_U64(len(dates_bytes)))
    h_fvi.update(dates_bytes)
    h_fvi.update(_PACK_U64(len(rf_f64)))
    h_fvi.update(rf_f64.tobytes())
    for sym in sorted({s for s, r in sorted_pairs if s != "CASH" and r != "none"}):
        sym_b = sym.encode("utf-8")
        h_fvi.update(_PACK_U64(len(sym_b)))
        h_fvi.update(sym_b)
        if sym in open_map:
            op_b = np.ascontiguousarray(open_map[sym], dtype=np.float64).tobytes()
            h_fvi.update(_PACK_U64(len(op_b)))
            h_fvi.update(op_b)
        else:
            h_fvi.update(_PACK_U64(0))
        if sym in close_map:
            cl_b = np.ascontiguousarray(close_map[sym], dtype=np.float64).tobytes()
            h_fvi.update(_PACK_U64(len(cl_b)))
            h_fvi.update(cl_b)
        else:
            h_fvi.update(_PACK_U64(0))
    fvi_cache_key = h_fvi.digest()

    with _GROUP_FVI_CACHE_LOCK:
        cached_fvi = _GROUP_FVI_CACHE.get(fvi_cache_key)
        if cached_fvi is not None:
            _GROUP_FVI_CACHE.move_to_end(fvi_cache_key)
    if cached_fvi is not None:
        return int(cached_fvi)

    rf_pct_vec = np.maximum(rf_f64 * 100.0, 1e-4)
    grp_fvi = 0
    for sym, rule in sorted_pairs:
        if sym == "CASH" or rule == "none":
            continue
        df_tmp = pd.DataFrame(
            {
                "date": dates_seq,
                "adj_open": open_map[sym],
                "adj_close": close_map[sym],
                "risk_free_interest_rate": rf_pct_vec,
            }
        )
        _, _, raw_members = resolve_investing_category_and_params(
            sym,
            rule,
            slippage_rate=slippage_rate,
            investing_strategies=investing_strategies,
        )
        cand_fvi = calculate_first_valid_index(df_tmp, raw_members)
        grp_fvi = max(grp_fvi, cand_fvi)
    if grp_fvi >= max(0, len(dates_seq) - 10):
        grp_fvi = 0

    with _GROUP_FVI_CACHE_LOCK:
        _GROUP_FVI_CACHE[fvi_cache_key] = int(grp_fvi)
        _GROUP_FVI_CACHE.move_to_end(fvi_cache_key)
        while len(_GROUP_FVI_CACHE) > _GROUP_FVI_CACHE_MAXSIZE:
            _GROUP_FVI_CACHE.popitem(last=False)
    return grp_fvi


def _normalize_positive_sleeves(sleeves_in: Iterable[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    """Normalizes configured target sleeves with positive target weights."""
    return [
        {
            "ticker": str(s["ticker"]).strip().upper(),
            "target_weight_pct": float(s["target_weight_pct"]),
            "trend_rule": _normalize_trend_rule(str(s.get("trend_rule", "none"))),
            "defensive_ticker": str(s.get("defensive_ticker") or "CASH").strip().upper() or "CASH",
        }
        for s in sleeves_in
        if float(s.get("target_weight_pct", 0.0)) > 0.0
    ]


def _simulate_sleeves_daily_series(
    sleeves: List[Dict[str, Any]],
    *,
    active_sweep: str,
    db_path: Optional[Union[str, Path]] = None,
    slippage_rate: float = DEFAULT_SLIPPAGE_RATE,
    investing_strategies: Optional[Dict[str, Any]] = None,
    def_maps_cache: Optional[Dict[Any, Any]] = None,
    seed_offline_tickers: bool = False,
) -> Dict[str, Any]:
    """Simulates weighted daily returns, exposure, and signal telemetry for `sleeves` over their common window."""
    local_def_maps_cache = def_maps_cache if def_maps_cache is not None else {}
    target_tickers = sorted({s["ticker"] for s in sleeves if s["ticker"] != "CASH"})
    if target_tickers:
        if seed_offline_tickers and not is_mcp_readonly_mode():
            seed_offline_market_data_if_available(db_path=db_path, extra_tickers=target_tickers)
        target_dates, target_close, target_open, target_rf, target_sample_meta = (
            load_aligned_price_matrix(target_tickers, db_path=db_path)
        )
    else:
        target_dates, target_rf = load_risk_free_rate_series(db_path=db_path)
        target_close = {}
        target_open = {}
        target_sample_meta = {"limiting_ticker": "CASH"}
    target_n_days = len(target_dates)
    if not sleeves:
        target_limiting_ticker = "NONE"
    else:
        target_limiting_ticker = target_sample_meta["limiting_ticker"] if target_tickers else "CASH"

    target_needed_pairs: set[Tuple[str, str]] = set()
    target_needed_triples: set[Tuple[str, str, str]] = set()
    for s in sleeves:
        sym = s["ticker"]
        eff_r = "none" if sym in ("CASH", "BIL") else _normalize_trend_rule(s["trend_rule"])
        def_sym = resolve_sleeve_defensive_ticker(s, active_sweep, eff_r)
        target_needed_pairs.add((sym, eff_r))
        target_needed_triples.add((sym, eff_r, def_sym))

    target_shared_fvi = _compute_group_shared_fvi(
        target_needed_pairs,
        target_dates,
        target_close,
        target_open,
        target_rf,
        slippage_rate=slippage_rate,
        investing_strategies=investing_strategies,
    )

    target_sim_cache: Dict[Tuple[str, str, str], Tuple[np.ndarray, np.ndarray, float, float]] = {}
    latest_signals: Dict[Tuple[str, str], float] = {}
    prev_signals: Dict[Tuple[str, str], float] = {}
    rule_details_map: Dict[Tuple[str, str], str] = {}
    for sym, rule, def_sym in sorted(target_needed_triples):
        closes = target_close[sym] if sym != "CASH" else np.ones(target_n_days, dtype=float)
        opens = target_open[sym] if sym != "CASH" else np.ones(target_n_days, dtype=float)
        ca_rets, ca_hlds, ca_o2c, ca_c2o = (
            _build_defensive_sweep_maps(
                def_sym, target_dates, db_path=db_path, cache=local_def_maps_cache
            )
            if rule != "none" and sym not in ("CASH", "BIL")
            else (None, None, None, None)
        )
        rets, sigs, latest_sig, prev_sig, r_details = simulate_sleeve_via_trade_engine(
            ticker=sym,
            dates_list=target_dates,
            closes=closes,
            opens=opens,
            rf_array=target_rf,
            trend_rule=rule,
            force_fvi=target_shared_fvi,
            slippage_rate=slippage_rate,
            investing_strategies=investing_strategies,
            ca_returns=ca_rets,
            ca_holdings=ca_hlds,
            ca_open_to_close_returns=ca_o2c,
            ca_close_to_open_returns=ca_c2o,
        )
        target_sim_cache[(sym, rule, def_sym)] = (rets, sigs, latest_sig, prev_sig)
        latest_signals[(sym, rule)] = latest_sig
        prev_signals[(sym, rule)] = prev_sig
        rule_details_map[(sym, rule)] = r_details

    target_active_dates = target_dates[target_shared_fvi:]
    target_n_active = len(target_active_dates)
    target_rf_active = target_rf[target_shared_fvi:]
    target_ret = np.zeros(target_n_active, dtype=float)
    target_exp = np.zeros(target_n_active, dtype=float)
    target_tot_w = sum(float(s["target_weight_pct"]) for s in sleeves)
    target_weights_out: Dict[str, float] = {}
    for s in sleeves:
        sym = s["ticker"]
        w_frac = (float(s["target_weight_pct"]) / target_tot_w) if target_tot_w > 0 else 0.0
        eff_r = "none" if sym in ("CASH", "BIL") else _normalize_trend_rule(s["trend_rule"])
        def_sym = resolve_sleeve_defensive_ticker(s, active_sweep, eff_r)
        t_ret, t_sig, _, _ = target_sim_cache[(sym, eff_r, def_sym)]
        target_ret += w_frac * t_ret[target_shared_fvi:]
        target_exp += w_frac * t_sig[target_shared_fvi:]
        target_weights_out[sym] = round(target_weights_out.get(sym, 0.0) + w_frac * 100.0, 2)

    return {
        "active_dates": target_active_dates,
        "ret": target_ret,
        "exp": target_exp,
        "rf": target_rf_active,
        "limiting_ticker": target_limiting_ticker,
        "weights": target_weights_out,
        "summary_rule_label": (
            summarize_portfolio_rule_label(sleeves) if sleeves else "Not Configured"
        ),
        "latest_signals": latest_signals,
        "prev_signals": prev_signals,
        "rule_details_map": rule_details_map,
    }


def _build_sample_basis_metrics(
    *,
    sleeves: List[Dict[str, Any]],
    active_sweep: str,
    active_dates: List[str],
    years_elapsed: float,
    limiting_ticker: str,
    raw_hist_cagr_dec: float,
    raw_vol_dec: float,
    historical_cagr_pct: float,
    historical_volatility_sigma_pct: float,
    return_haircut_label: str,
    inflation_rate: float,
    trend_rule_label: str,
) -> Dict[str, Any]:
    """Builds canonical sample-window return, volatility, return-haircut, Fisher real return, and mix telemetry."""
    clean_hc = return_haircut_label if return_haircut_label in VALID_RETURN_HAIRCUTS else "0%"
    if sleeves:
        effective_mc_cagr_dec, applied_haircut_dec, haircut_mode, haircut_plain_label = (
            apply_return_haircut(raw_hist_cagr_dec, clean_hc)
        )
        eff_real_dec = (1.0 + effective_mc_cagr_dec) / (1.0 + float(inflation_rate)) - 1.0
    else:
        effective_mc_cagr_dec = 0.0
        applied_haircut_dec = 0.0
        haircut_mode = "none"
        haircut_plain_label = RETURN_HAIRCUT_LABELS["0%"]
        eff_real_dec = 0.0
    applied_pct_pts = round(applied_haircut_dec * 100.0, 2)
    haircut_display = (
        f"{haircut_plain_label} ({applied_pct_pts:+.2f}% pts)"
        if haircut_mode == "relative"
        else haircut_plain_label
    )
    return {
        "is_unfunded": not bool(sleeves),
        "defensive_sweep_ticker": active_sweep,
        "window_label": f"{active_dates[0]} – {active_dates[-1]}" if sleeves else "No active sleeves",
        "start_date": active_dates[0] if sleeves else "",
        "end_date": active_dates[-1] if sleeves else "",
        "sample_years": round(float(years_elapsed), 2) if sleeves else 0.0,
        "limiting_ticker": limiting_ticker if sleeves else "NONE",
        "historical_cagr_pct": historical_cagr_pct if sleeves else 0.0,
        "historical_volatility_sigma_pct": historical_volatility_sigma_pct if sleeves else 0.0,
        "applied_return_haircut_label": clean_hc,
        "applied_return_haircut_mode": haircut_mode,
        "applied_return_haircut_display": haircut_display,
        "applied_return_haircut_pct": applied_pct_pts,
        "effective_projection_cagr_pct": round(effective_mc_cagr_dec * 100.0, 2),
        "effective_real_return_pct": round(eff_real_dec * 100.0, 2),
        "raw_historical_cagr_dec": float(raw_hist_cagr_dec) if sleeves else 0.0,
        "raw_volatility_dec": float(raw_vol_dec) if sleeves else 0.0,
        "raw_return_haircut_delta_dec": float(applied_haircut_dec),
        "raw_effective_nominal_cagr_dec": float(effective_mc_cagr_dec),
        "raw_effective_real_return_dec": float(eff_real_dec),
        "trend_rule": trend_rule_label if sleeves else "Not Configured",
        "allocation": compute_sleeves_asset_allocation(sleeves),
        "sleeves": sleeves,
    }


def _simulate_target_and_benchmarks(
    sleeves: List[Dict[str, Any]],
    norm_bench_rule: str,
    db_path: Optional[Union[str, Path]] = None,
    bench_cache: Optional[Dict[Any, Any]] = None,
    slippage_rate: float = DEFAULT_SLIPPAGE_RATE,
    investing_strategies: Optional[Dict[str, Any]] = None,
    defensive_sweep_ticker: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Runs full-resolution daily `trade_engine` simulations for the target strategy sleeves and all
    canonical `MODEL_PORTFOLIOS` benchmarks, preserving independent empirical date windows per portfolio.
    """
    active_sweep = _resolve_active_defensive_sweep_ticker(
        defensive_sweep_ticker=defensive_sweep_ticker,
        db_path=db_path,
    )
    def_maps_cache: Dict[Any, Any] = {}

    bench_tickers_all = sorted(
        {
            str(s["ticker"]).strip().upper()
            for mp in MODEL_PORTFOLIOS.values()
            for s in mp["sleeves"]
            if str(s["ticker"]).strip().upper() != "CASH"
        }
    )
    if bench_tickers_all and not is_mcp_readonly_mode():
        seed_offline_market_data_if_available(db_path=db_path, extra_tickers=bench_tickers_all)

    target_res = _simulate_sleeves_daily_series(
        sleeves,
        active_sweep=active_sweep,
        db_path=db_path,
        slippage_rate=slippage_rate,
        investing_strategies=investing_strategies,
        def_maps_cache=def_maps_cache,
    )

    local_cache: Dict[Any, Any] = bench_cache if bench_cache is not None else {}
    benchmarks: List[Dict[str, Any]] = []
    strat_sig = json.dumps(investing_strategies, sort_keys=True) if investing_strategies else "default"
    bench_def_key = "CASH" if norm_bench_rule == "none" else active_sweep
    for mp_spec in MODEL_PORTFOLIOS.values():
        b_name = str(mp_spec["name"])
        full_key = (
            "bench_full",
            b_name,
            norm_bench_rule,
            bench_def_key,
            round(float(slippage_rate), 6),
            strat_sig,
        )
        if full_key not in local_cache:
            b_sleeves = [
                {
                    "ticker": str(s["ticker"]),
                    "target_weight_pct": float(s["target_weight_pct"]),
                    "trend_rule": (
                        "none"
                        if str(s["ticker"]) in ("CASH", "BIL") or bool(s.get("always_buy_and_hold"))
                        else norm_bench_rule
                    ),
                }
                for s in mp_spec["sleeves"]
            ]
            b_tickers = sorted({s["ticker"] for s in b_sleeves if s["ticker"] != "CASH"})
            if b_tickers:
                b_dates, b_close, b_open, b_rf, b_sample_meta = load_aligned_price_matrix(
                    b_tickers, db_path=db_path
                )
            else:
                b_dates, b_rf = load_risk_free_rate_series(db_path=db_path)
                b_close = {}
                b_open = {}
                b_sample_meta = {"limiting_ticker": "CASH"}
            b_n_days = len(b_dates)
            b_limiting_sym = b_sample_meta["limiting_ticker"] if b_tickers else "CASH"
            b_needed_pairs = {
                (s["ticker"], "none" if s["ticker"] in ("CASH", "BIL") else s["trend_rule"])
                for s in b_sleeves
            }
            b_shared_fvi = _compute_group_shared_fvi(
                b_needed_pairs,
                b_dates,
                b_close,
                b_open,
                b_rf,
                slippage_rate=slippage_rate,
                investing_strategies=investing_strategies,
            )

            b_active_dates = b_dates[b_shared_fvi:]
            b_n_active = len(b_active_dates)
            b_port_ret_full = np.zeros(b_n_active, dtype=float)
            b_port_exp_full = np.zeros(b_n_active, dtype=float)
            b_tot_w = sum(float(s["target_weight_pct"]) for s in b_sleeves)
            b_weights_out: Dict[str, float] = {}

            for s in b_sleeves:
                sym = s["ticker"]
                w_frac = (float(s["target_weight_pct"]) / b_tot_w) if b_tot_w > 0 else 0.0
                eff_r = "none" if sym in ("CASH", "BIL") else _normalize_trend_rule(s["trend_rule"])
                b_def_sym = "CASH" if eff_r == "none" else active_sweep
                sleeve_key = (
                    "bench_sleeve",
                    b_dates[0],
                    b_dates[-1],
                    b_n_days,
                    b_shared_fvi,
                    sym,
                    eff_r,
                    b_def_sym,
                    round(float(slippage_rate), 6),
                    strat_sig,
                )
                if sleeve_key not in local_cache:
                    closes = b_close[sym] if sym != "CASH" else np.ones(b_n_days, dtype=float)
                    opens = b_open[sym] if sym != "CASH" else np.ones(b_n_days, dtype=float)
                    b_ca_rets, b_ca_hlds, b_ca_o2c, b_ca_c2o = (
                        _build_defensive_sweep_maps(
                            b_def_sym, b_dates, db_path=db_path, cache=def_maps_cache
                        )
                        if eff_r != "none" and sym not in ("CASH", "BIL")
                        else (None, None, None, None)
                    )
                    rets, sigs, _, _, _ = simulate_sleeve_via_trade_engine(
                        ticker=sym,
                        dates_list=b_dates,
                        closes=closes,
                        opens=opens,
                        rf_array=b_rf,
                        trend_rule=eff_r,
                        force_fvi=b_shared_fvi,
                        slippage_rate=slippage_rate,
                        investing_strategies=investing_strategies,
                        ca_returns=b_ca_rets,
                        ca_holdings=b_ca_hlds,
                        ca_open_to_close_returns=b_ca_o2c,
                        ca_close_to_open_returns=b_ca_c2o,
                    )
                    local_cache[sleeve_key] = (rets, sigs)
                t_ret, t_sig = local_cache[sleeve_key]
                b_port_ret_full += w_frac * t_ret[b_shared_fvi:]
                b_port_exp_full += w_frac * t_sig[b_shared_fvi:]
                b_weights_out[sym] = round(b_weights_out.get(sym, 0.0) + w_frac * 100.0, 2)

            local_cache[full_key] = {
                "name": b_name,
                "weights": b_weights_out,
                "active_dates": b_active_dates,
                "ret": b_port_ret_full,
                "exp": b_port_exp_full,
                "rf": b_rf[b_shared_fvi:],
                "limiting_ticker": b_limiting_sym,
            }
        benchmarks.append(local_cache[full_key])

    return {
        "defensive_sweep_ticker": active_sweep,
        "target": {
            "active_dates": target_res["active_dates"],
            "ret": target_res["ret"],
            "exp": target_res["exp"],
            "rf": target_res["rf"],
            "limiting_ticker": target_res["limiting_ticker"],
            "weights": target_res["weights"],
            "summary_rule_label": target_res["summary_rule_label"],
        },
        "benchmarks": benchmarks,
        "latest_signals": target_res["latest_signals"],
        "prev_signals": target_res["prev_signals"],
        "rule_details_map": target_res["rule_details_map"],
    }


def evaluate_portfolio_vs_alternatives(
    actual_weights: Optional[Dict[str, float]] = None,
    trend_rule: str = "none",
    return_haircut_label: str = "0%",
    initial_balance: float = 0.0,
    annual_cash_flow: float = 0.0,
    lumpy_schedule: Optional[List[Dict[str, Any]]] = None,
    horizon_years: int = 30,
    mc_runs: int = DEFAULT_MC_RUNS,
    db_path: Optional[Union[str, Path]] = None,
    target_sleeves: Optional[List[Dict[str, Any]]] = None,
    actual_register_weights: Optional[Dict[str, float]] = None,
    ticker_dollars: Optional[Dict[str, float]] = None,
    ticker_dollars_by_bucket: Optional[Dict[str, Dict[str, float]]] = None,
    liquid_net_worth: Optional[float] = None,
    is_user_defined_strategy: bool = False,
    inflation_rate: float = DEFAULT_INFLATION_RATE,
    slippage_rate: float = DEFAULT_SLIPPAGE_RATE,
    investing_strategies: Optional[Dict[str, Any]] = None,
    defensive_sweep_ticker: Optional[str] = None,
    strategy_source: str = "",
    now_utc: Optional[datetime] = None,
    _bench_cache: Optional[Dict[Any, Any]] = None,
) -> Dict[str, Any]:
    """
    Evaluates the user's Target Portfolio Strategy (sleeve weights + per-sleeve Buy & Hold / MA / SMA / MMA
    trend rules) via `ebenezer.finance.trade_engine`, computes live Next-Day Open (`t + 1`)
    signal-adjusted allocation drift against actual register holdings, and compares full-cycle metrics
    against the 4 canonical `MODEL_PORTFOLIOS` benchmarks.
    """
    norm_bench_rule = _normalize_trend_rule(trend_rule)
    active_sweep = _resolve_active_defensive_sweep_ticker(
        defensive_sweep_ticker=defensive_sweep_ticker,
        db_path=db_path,
    )

    if target_sleeves:
        sleeves = _normalize_positive_sleeves(target_sleeves)
    elif actual_weights:
        tot_in = sum(float(v) for v in actual_weights.values() if float(v) > 0.0)
        sleeves = [
            {
                "ticker": str(k).strip().upper(),
                "target_weight_pct": (float(v) / tot_in) * 100.0 if tot_in > 0 else 0.0,
                "trend_rule": "none" if str(k).strip().upper() in ("CASH", "BIL") else norm_bench_rule,
                "defensive_ticker": "CASH",
            }
            for k, v in actual_weights.items()
            if float(v) > 0.0
        ]
    else:
        sleeves = []

    sim_res = _simulate_target_and_benchmarks(
        sleeves=sleeves,
        norm_bench_rule=norm_bench_rule,
        db_path=db_path,
        bench_cache=_bench_cache,
        slippage_rate=slippage_rate,
        investing_strategies=investing_strategies,
        defensive_sweep_ticker=active_sweep,
    )
    tgt = sim_res["target"]
    latest_signals = sim_res["latest_signals"]
    prev_signals = sim_res["prev_signals"]
    rule_details_map = sim_res["rule_details_map"]

    target_active_dates: List[str] = tgt["active_dates"]
    if not target_active_dates:
        raise ValueError("target_active_dates cannot be empty.")
    target_n_active = len(target_active_dates)
    target_start_date = target_active_dates[0]
    target_end_date = target_active_dates[-1]
    target_years_elapsed = compute_calendar_years_elapsed(target_active_dates)
    target_rf_mean = float(np.mean(tgt["rf"])) if target_n_active > 0 else 0.0
    target_limiting_ticker = tgt["limiting_ticker"]

    target_stride = max(1, target_n_active // 600)
    target_idx_slice = list(range(0, target_n_active, target_stride))
    if target_idx_slice[-1] != target_n_active - 1:
        target_idx_slice.append(target_n_active - 1)
    target_sampled_dates = [target_active_dates[i] for i in target_idx_slice]

    user_rule_summary = tgt["summary_rule_label"]
    bench_rule_summary = format_trend_rule_label(norm_bench_rule)

    target_stats = finalize_portfolio_comparison_stats(
        name="Your Target Strategy",
        weights_out=tgt["weights"],
        summary_rule_label=user_rule_summary,
        eval_dates=target_active_dates,
        eval_ret=tgt["ret"],
        eval_exp=tgt["exp"],
        eval_rf_mean=target_rf_mean,
        limiting_sym=target_limiting_ticker,
        target_start_date=target_start_date,
        target_end_date=target_end_date,
        target_idx_slice=target_idx_slice,
        target_sampled_dates=target_sampled_dates,
        is_target=True,
    )

    comparisons_raw: List[Dict[str, Any]] = [target_stats]
    for b_info in sim_res["benchmarks"]:
        b_active_dates = b_info["active_dates"]
        b_idx_by_date = {d: i for i, d in enumerate(b_active_dates)}
        overlap_dates = [d for d in target_active_dates if d in b_idx_by_date]
        if sleeves and len(overlap_dates) >= 2:
            overlap_indices = [b_idx_by_date[d] for d in overlap_dates]
            eval_dates = overlap_dates
            eval_ret = b_info["ret"][overlap_indices]
            eval_exp = b_info["exp"][overlap_indices]
            eval_rf = b_info["rf"][overlap_indices]
        else:
            eval_dates = b_active_dates
            eval_ret = b_info["ret"]
            eval_exp = b_info["exp"]
            eval_rf = b_info["rf"]

        eval_rf_mean = float(np.mean(eval_rf)) if len(eval_rf) > 0 else 0.0
        comparisons_raw.append(
            finalize_portfolio_comparison_stats(
                name=b_info["name"],
                weights_out=b_info["weights"],
                summary_rule_label=bench_rule_summary,
                eval_dates=eval_dates,
                eval_ret=eval_ret,
                eval_exp=eval_exp,
                eval_rf_mean=eval_rf_mean,
                limiting_sym=b_info["limiting_ticker"],
                target_start_date=target_start_date,
                target_end_date=target_end_date,
                target_idx_slice=target_idx_slice,
                target_sampled_dates=target_sampled_dates,
                is_target=False,
            )
        )

    raw_hist_cagr_dec = float(target_stats["_raw_cagr_dec"])
    sigma_dec = float(target_stats["_raw_vol_dec"])
    basis_metrics = _build_sample_basis_metrics(
        sleeves=sleeves,
        active_sweep=active_sweep,
        active_dates=target_active_dates,
        years_elapsed=target_years_elapsed,
        limiting_ticker=target_limiting_ticker,
        raw_hist_cagr_dec=raw_hist_cagr_dec,
        raw_vol_dec=sigma_dec,
        historical_cagr_pct=float(target_stats["cagr"]),
        historical_volatility_sigma_pct=float(target_stats["volatility_sigma"]),
        return_haircut_label=return_haircut_label,
        inflation_rate=inflation_rate,
        trend_rule_label=user_rule_summary,
    )
    effective_mc_cagr_dec = float(basis_metrics["raw_effective_nominal_cagr_dec"])

    lumpy_flows = np.zeros(horizon_years, dtype=float)
    if lumpy_schedule:
        for i in range(min(horizon_years, len(lumpy_schedule))):
            lumpy_flows[i] = float(lumpy_schedule[i].get(DecumulationKeys.NET_CASH_FLOW, 0.0)) - float(
                lumpy_schedule[i].get(DecumulationKeys.ONGOING_SPEND_DELTA, 0.0)
            )

    eff_cf_actual = float(annual_cash_flow) if (sleeves or initial_balance > 0.0) else 0.0
    mc_actual = run_historical_monte_carlo_cones(
        initial_balance=max(0.0, float(initial_balance)),
        cagr_decimal=effective_mc_cagr_dec,
        sigma_decimal=sigma_dec,
        annual_cash_flow=eff_cf_actual,
        lumpy_flows=lumpy_flows if (sleeves or initial_balance > 0.0) else np.zeros(horizon_years, dtype=float),
        horizon_years=horizon_years,
        runs=mc_runs,
        seed=DEFAULT_MC_SEED,
    )

    classic_raw = next(
        (c for c in comparisons_raw if c["name"] == "Classic 60/40"), comparisons_raw[1]
    )
    classic_eff_cagr_dec, _, _, _ = apply_return_haircut(
        float(classic_raw["_raw_cagr_dec"]), return_haircut_label
    )
    mc_classic = run_historical_monte_carlo_cones(
        initial_balance=max(0.0, float(initial_balance)),
        cagr_decimal=classic_eff_cagr_dec,
        sigma_decimal=float(classic_raw["_raw_vol_dec"]),
        annual_cash_flow=eff_cf_actual,
        lumpy_flows=lumpy_flows if (sleeves or initial_balance > 0.0) else np.zeros(horizon_years, dtype=float),
        horizon_years=horizon_years,
        runs=mc_runs,
        seed=DEFAULT_MC_SEED,
    )

    comparisons: List[Dict[str, Any]] = [
        {k: v for k, v in item.items() if not k.startswith("_raw_")}
        for item in comparisons_raw
    ]

    eff_actual_reg_weights = (
        actual_register_weights
        if actual_register_weights is not None
        else {s["ticker"]: s["target_weight_pct"] / 100.0 for s in sleeves}
    )
    corp_rules_by_sym: Dict[str, Set[str]] = {}
    for s in sleeves:
        sym_s = str(s["ticker"]).strip().upper()
        if sym_s and sym_s != "CASH":
            eff_r_s = "none" if sym_s == "BIL" else _normalize_trend_rule(s["trend_rule"])
            corp_rules_by_sym.setdefault(sym_s, set()).add(eff_r_s)
            def_s = resolve_sleeve_defensive_ticker(s, active_sweep, eff_r_s)
            if def_s and def_s != "CASH":
                corp_rules_by_sym.setdefault(def_s, set()).add("none")
    for raw_hold_sym in set(eff_actual_reg_weights.keys()) | set((ticker_dollars or {}).keys()):
        clean_hold_sym = str(raw_hold_sym or "").strip().upper()
        if clean_hold_sym and clean_hold_sym != "CASH":
            corp_rules_by_sym.setdefault(clean_hold_sym, set()).add("none")
    corp_warnings = detect_suspect_corporate_actions(
        corp_rules_by_sym.keys(),
        rules_by_ticker=corp_rules_by_sym,
        investing_strategies=investing_strategies,
        market_poll_interval=_resolve_active_market_poll_interval(db_path=db_path),
        db_path=db_path,
        now_utc=now_utc,
    )
    allocation_drift = build_allocation_drift_table(
        sleeves=sleeves,
        latest_signals=latest_signals,
        rule_details_map=rule_details_map,
        actual_register_weights=eff_actual_reg_weights,
        ticker_dollars=ticker_dollars or {},
        liquid_net_worth=liquid_net_worth if liquid_net_worth is not None else initial_balance,
        is_user_defined=is_user_defined_strategy or bool(target_sleeves),
        prev_signals=prev_signals,
        ticker_dollars_by_bucket=ticker_dollars_by_bucket,
        defensive_sweep_ticker=active_sweep,
        corporate_action_warnings=corp_warnings,
    )
    trade_highlights = build_trade_highlights(allocation_drift, as_of_date=target_end_date)

    sample_basis_badge = {
        "basis_id": "target_strategy",
        "resolved_basis_id": "target_strategy",
        "basis_label": "Target Portfolio Strategy" if sleeves else "No Target Sleeves Configured",
        **basis_metrics,
    }

    target_sleeves_out: List[Dict[str, Any]] = []
    for s in sleeves:
        sym = s["ticker"]
        eff_r = "none" if sym in ("CASH", "BIL") else _normalize_trend_rule(s["trend_rule"])
        s_latest = float(latest_signals.get((sym, eff_r), 1.0))
        s_prev = float(prev_signals.get((sym, eff_r), s_latest))
        s_changed = abs(s_latest - s_prev) > 1e-4
        s_delta_pct = round((s_latest - s_prev) * 100.0, 2) if s_changed else 0.0
        target_sleeves_out.append(
            {
                "ticker": sym,
                "defensive_ticker": resolve_sleeve_defensive_ticker(s, active_sweep, eff_r),
                "raw_defensive_ticker": str(s.get("defensive_ticker") or "").strip().upper(),
                "target_weight_pct": round(float(s["target_weight_pct"]), 2),
                "trend_rule": eff_r,
                "trend_rule_label": format_trend_rule_label(eff_r),
                "rule_details": rule_details_map.get((sym, eff_r), ""),
                "prev_signal": round(s_prev, 4),
                "prev_signal_pct": round(s_prev * 100.0, 1),
                "latest_signal": round(s_latest, 4),
                "latest_signal_pct": round(s_latest * 100.0, 1),
                "signal_changed_today": bool(s_changed),
                "delta_exposure_pct": s_delta_pct,
            }
        )

    return {
        "is_unconfigured_portfolio": not bool(sleeves),
        "defensive_sweep_ticker": active_sweep,
        "sample_basis_badge": sample_basis_badge,
        "target_sleeves": target_sleeves_out,
        "strategy_presets": list(build_model_portfolio_presets().values()),
        "allocation_drift": allocation_drift,
        "strategy_source": normalize_portfolio_strategy_source(strategy_source, strict=False),
        "trade_highlights": trade_highlights,
        "portfolios": comparisons,
        "monte_carlo_actual": mc_actual,
        "monte_carlo_classic_60_40": mc_classic,
    }


def _evaluate_sleeves_sample_basis(
    sleeves_in: List[Dict[str, Any]],
    return_haircut_label: str = "0%",
    inflation_rate: float = DEFAULT_INFLATION_RATE,
    db_path: Optional[Union[str, Path]] = None,
    slippage_rate: float = DEFAULT_SLIPPAGE_RATE,
    investing_strategies: Optional[Dict[str, Any]] = None,
    defensive_sweep_ticker: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Evaluates full-precision historical CAGR, annualized log-return volatility, return stress,
    Fisher real return, and asset-class mix strictly over `sleeves_in`'s own common empirical window.
    """
    active_sweep = _resolve_active_defensive_sweep_ticker(
        defensive_sweep_ticker=defensive_sweep_ticker,
        db_path=db_path,
    )
    sleeves = _normalize_positive_sleeves(sleeves_in)
    if not sleeves:
        return _build_sample_basis_metrics(
            sleeves=[],
            active_sweep=active_sweep,
            active_dates=[],
            years_elapsed=0.0,
            limiting_ticker="NONE",
            raw_hist_cagr_dec=0.0,
            raw_vol_dec=0.0,
            historical_cagr_pct=0.0,
            historical_volatility_sigma_pct=0.0,
            return_haircut_label=return_haircut_label,
            inflation_rate=inflation_rate,
            trend_rule_label="Not Configured",
        )

    sim_res = _simulate_sleeves_daily_series(
        sleeves,
        active_sweep=active_sweep,
        db_path=db_path,
        slippage_rate=slippage_rate,
        investing_strategies=investing_strategies,
        seed_offline_tickers=True,
    )
    active_dates = sim_res["active_dates"]
    if not active_dates:
        raise ValueError("active_dates cannot be empty.")
    n_active = len(active_dates)
    years_elapsed = compute_calendar_years_elapsed(active_dates)
    port_ret = sim_res["ret"]

    eq_curve = np.ones(n_active, dtype=float) * 100.0
    if n_active > 1:
        eq_curve[1:] = 100.0 * np.cumprod(1.0 + port_ret[1:])

    raw_hist_cagr_dec = float(calculate_cagr(float(eq_curve[-1]), 100.0, years_elapsed))
    raw_vol_pct = float(calculate_annualized_volatility(eq_curve, TRADING_DAYS_PER_YEAR))
    return _build_sample_basis_metrics(
        sleeves=sleeves,
        active_sweep=active_sweep,
        active_dates=active_dates,
        years_elapsed=years_elapsed,
        limiting_ticker=sim_res["limiting_ticker"],
        raw_hist_cagr_dec=raw_hist_cagr_dec,
        raw_vol_dec=raw_vol_pct / 100.0,
        historical_cagr_pct=round(raw_hist_cagr_dec * 100.0, 2),
        historical_volatility_sigma_pct=round(raw_vol_pct, 2),
        return_haircut_label=return_haircut_label,
        inflation_rate=inflation_rate,
        trend_rule_label=sim_res["summary_rule_label"],
    )


def evaluate_retirement_return_basis(
    retirement_return_basis: str = DEFAULT_RETIREMENT_RETURN_BASIS,
    *,
    effectively_retired: bool = False,
    target_sleeves: Optional[List[Dict[str, Any]]] = None,
    saved_strategies: Optional[List[Dict[str, Any]]] = None,
    return_haircut_label: str = "0%",
    inflation_rate: float = DEFAULT_INFLATION_RATE,
    db_path: Optional[Union[str, Path]] = None,
    target_sample_badge: Optional[Dict[str, Any]] = None,
    slippage_rate: float = DEFAULT_SLIPPAGE_RATE,
    investing_strategies: Optional[Dict[str, Any]] = None,
    defensive_sweep_ticker: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Evaluates the authoritative post-retirement return & volatility basis (`Retirement Basis`)
    strictly against the single `MODEL_PORTFOLIOS` registry, user `target_strategy`, or `'saved:<id>'`.
    """
    active_sweep = _resolve_active_defensive_sweep_ticker(
        defensive_sweep_ticker=defensive_sweep_ticker,
        db_path=db_path,
    )
    sel = resolve_retirement_return_basis_selection(
        retirement_return_basis=retirement_return_basis,
        effectively_retired=effectively_retired,
        target_sleeves=target_sleeves,
        saved_strategies=saved_strategies,
        db_path=db_path,
    )
    basis_id = sel["basis_id"]
    resolved_basis_id = sel["resolved_basis_id"]
    basis_label = sel["basis_label"]
    is_auto = sel["is_auto"]
    used_deleted_saved_fallback = sel["used_deleted_saved_fallback"]
    chosen_sleeves = sel["chosen_sleeves"]
    options = sel["options"]

    non_cash_syms = sorted({s["ticker"] for s in chosen_sleeves if s["ticker"] != "CASH"})
    if non_cash_syms and not is_mcp_readonly_mode():
        seed_offline_market_data_if_available(db_path=db_path, extra_tickers=non_cash_syms)

    clean_hc = return_haircut_label if return_haircut_label in VALID_RETURN_HAIRCUTS else "0%"
    if (
        resolved_basis_id == "target_strategy"
        and target_sample_badge is not None
        and str(target_sample_badge.get("applied_return_haircut_label", "0%")) == clean_hc
        and str(target_sample_badge.get("defensive_sweep_ticker", active_sweep)) == active_sweep
    ):
        raw_eff_nom_dec = float(
            target_sample_badge.get(
                "raw_effective_nominal_cagr_dec",
                float(target_sample_badge["effective_projection_cagr_pct"]) / 100.0,
            )
        )
        eff_real_dec = (
            (1.0 + raw_eff_nom_dec) / (1.0 + float(inflation_rate)) - 1.0
            if chosen_sleeves
            else 0.0
        )
        alloc = target_sample_badge.get("allocation") or compute_sleeves_asset_allocation(chosen_sleeves)
        eval_meta = {
            "is_unfunded": bool(target_sample_badge.get("is_unfunded", not bool(chosen_sleeves))),
            "defensive_sweep_ticker": active_sweep,
            "window_label": target_sample_badge["window_label"],
            "start_date": target_sample_badge["start_date"],
            "end_date": target_sample_badge["end_date"],
            "sample_years": target_sample_badge["sample_years"],
            "limiting_ticker": target_sample_badge["limiting_ticker"],
            "historical_cagr_pct": target_sample_badge["historical_cagr_pct"],
            "historical_volatility_sigma_pct": target_sample_badge["historical_volatility_sigma_pct"],
            "applied_return_haircut_label": clean_hc,
            "applied_return_haircut_mode": target_sample_badge.get("applied_return_haircut_mode", "none"),
            "applied_return_haircut_display": target_sample_badge.get("applied_return_haircut_display", ""),
            "applied_return_haircut_pct": target_sample_badge["applied_return_haircut_pct"],
            "effective_projection_cagr_pct": round(raw_eff_nom_dec * 100.0, 2),
            "effective_real_return_pct": round(eff_real_dec * 100.0, 2),
            "raw_historical_cagr_dec": float(
                target_sample_badge.get(
                    "raw_historical_cagr_dec",
                    float(target_sample_badge["historical_cagr_pct"]) / 100.0,
                )
            ),
            "raw_volatility_dec": float(
                target_sample_badge.get(
                    "raw_volatility_dec",
                    float(target_sample_badge["historical_volatility_sigma_pct"]) / 100.0,
                )
            ),
            "raw_return_haircut_delta_dec": float(
                target_sample_badge.get(
                    "raw_return_haircut_delta_dec",
                    float(target_sample_badge["applied_return_haircut_pct"]) / 100.0,
                )
            ),
            "raw_effective_nominal_cagr_dec": raw_eff_nom_dec,
            "raw_effective_real_return_dec": float(eff_real_dec),
            "trend_rule": target_sample_badge.get(
                "trend_rule",
                summarize_portfolio_rule_label(chosen_sleeves) if chosen_sleeves else "Not Configured",
            ),
            "allocation": alloc,
            "sleeves": chosen_sleeves,
        }
    else:
        eval_meta = _evaluate_sleeves_sample_basis(
            sleeves_in=chosen_sleeves,
            return_haircut_label=clean_hc,
            inflation_rate=inflation_rate,
            db_path=db_path,
            slippage_rate=slippage_rate,
            investing_strategies=investing_strategies,
            defensive_sweep_ticker=active_sweep,
        )

    return {
        "basis_id": basis_id,
        "resolved_basis_id": resolved_basis_id,
        "basis_label": basis_label,
        "is_auto": is_auto,
        "used_deleted_saved_fallback": used_deleted_saved_fallback,
        **eval_meta,
        "options": options,
    }


def _prepare_portfolio_evaluation_context(
    *,
    portfolio_id: Optional[str] = None,
    defensive_sweep_ticker: Optional[str] = None,
    db_path: Optional[Union[str, Path]] = None,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    validate_window_dates: bool = False,
) -> Dict[str, Any]:
    """Resolves portfolio record, profile strategy overrides, active sweep ticker, and effective sleeves."""
    from ebenezer.db.accounts_and_portfolios import (
        get_portfolio,
        list_portfolio_sleeves,
    )
    from ebenezer.db.buckets_and_history import compute_portfolio_buckets
    from ebenezer.db.profile_and_quotes import get_user_profile

    pid = str(portfolio_id or "").strip() or PRIMARY_PORTFOLIO_ID
    port = get_portfolio(pid, db_path=db_path)
    if port is None:
        raise LookupError(f"Portfolio '{pid}' not found.")

    start_iso = parse_optional_iso_date(start_date, "start") if validate_window_dates else None
    end_iso = parse_optional_iso_date(end_date, "end") if validate_window_dates else None
    if validate_window_dates and start_iso and end_iso and start_iso > end_iso:
        raise ValueError("'start' date must be on or before 'end' date.")

    profile = get_user_profile(db_path=db_path)
    active_sweep = (
        normalize_defensive_sweep_ticker(defensive_sweep_ticker, strict=True)
        if defensive_sweep_ticker is not None
        else normalize_defensive_sweep_ticker(profile.get("defensive_sweep_ticker"), strict=False)
    )
    if defensive_sweep_ticker is not None and active_sweep != "CASH":
        _load_defensive_sweep_eod_bars(active_sweep, db_path=db_path, allow_network=True)

    saved_sleeves = port.get("sleeves") or list_portfolio_sleeves(portfolio_id=pid, db_path=db_path)
    has_positive_saved = any(float(s.get("target_weight_pct", 0.0)) > 0.0 for s in (saved_sleeves or []))
    if has_positive_saved:
        p_bucket: Dict[str, Any] = {}
    else:
        buckets = compute_portfolio_buckets(db_path=db_path)
        p_bucket = (buckets.get("by_portfolio") or {}).get(pid, {})
    norm_bench_rule = _normalize_trend_rule(str(profile.get("trend_rule", "none")))
    raw_slip_pct = profile.get(DecumulationKeys.SLIPPAGE_RATE_PCT)
    eff_slippage = (
        (float(raw_slip_pct) / 100.0) if raw_slip_pct is not None else DEFAULT_SLIPPAGE_RATE
    )
    _, eff_investing_strategies = validate_and_merge_trend_strategies(
        profile.get(DecumulationKeys.TREND_STRATEGY_OVERRIDES), strict=False
    )

    eff_sleeves, _ = resolve_effective_portfolio_sleeves(
        saved_sleeves=saved_sleeves,
        buckets=p_bucket,
        default_trend_rule=norm_bench_rule,
        db_path=db_path,
    )
    if eff_sleeves:
        extra_tickers = collect_sleeves_required_eod_tickers(
            eff_sleeves,
            defensive_sweep_ticker=active_sweep,
            db_path=db_path,
        )
        if extra_tickers:
            ensure_market_data_seeded(db_path=db_path, extra_tickers=extra_tickers)

    return {
        "portfolio_id": pid,
        "portfolio_name": str(port["name"]),
        "active_sweep": active_sweep,
        "norm_bench_rule": norm_bench_rule,
        "eff_slippage": eff_slippage,
        "eff_investing_strategies": eff_investing_strategies,
        "eff_sleeves": eff_sleeves,
        "start_iso": start_iso,
        "end_iso": end_iso,
    }


def evaluate_portfolio_backtest_window(
    portfolio_id: Optional[str] = None,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    defensive_sweep_ticker: Optional[str] = None,
    db_path: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """
    Evaluates a full-resolution daily backtest for `portfolio_id` and all overlapping
    canonical benchmarks sliced to `[start_date, end_date]` (with full prior warm-up for
    moving averages and trailing stops), rebasing `growth_of_10000` to `$10,000.00` and
    computing exact `ebenezer.finance.core` metrics over calendar years (`days / 365.25`).
    """
    ctx = _prepare_portfolio_evaluation_context(
        portfolio_id=portfolio_id,
        defensive_sweep_ticker=defensive_sweep_ticker,
        db_path=db_path,
        start_date=start_date,
        end_date=end_date,
        validate_window_dates=True,
    )
    pid = ctx["portfolio_id"]
    portfolio_name = ctx["portfolio_name"]
    active_sweep = ctx["active_sweep"]
    norm_bench_rule = ctx["norm_bench_rule"]
    eff_slippage = ctx["eff_slippage"]
    eff_investing_strategies = ctx["eff_investing_strategies"]
    eff_sleeves = ctx["eff_sleeves"]
    start_iso = ctx["start_iso"]
    end_iso = ctx["end_iso"]
    if not eff_sleeves:
        raise ValueError("Configure target sleeves or add holdings before running a portfolio backtest window.")

    sim_res = _simulate_target_and_benchmarks(
        sleeves=eff_sleeves,
        norm_bench_rule=norm_bench_rule,
        db_path=db_path,
        slippage_rate=eff_slippage,
        investing_strategies=eff_investing_strategies,
        defensive_sweep_ticker=active_sweep,
    )
    tgt = sim_res["target"]
    target_active_dates: List[str] = tgt["active_dates"]
    mask = [
        i
        for i, d in enumerate(target_active_dates)
        if (start_iso is None or d >= start_iso) and (end_iso is None or d <= end_iso)
    ]
    if len(mask) < 30:
        raise ValueError(
            f"Backtest window requires at least 30 overlapping trading sessions (found {len(mask)})."
        )

    win_dates = [target_active_dates[i] for i in mask]
    win_ret = tgt["ret"][mask]
    win_exp = tgt["exp"][mask]
    win_rf = tgt["rf"][mask]
    win_rf_mean = float(np.mean(win_rf)) if len(win_rf) > 0 else 0.0
    win_start = win_dates[0]
    win_end = win_dates[-1]

    target_series = build_backtest_window_series(
        name="Your Target Strategy",
        is_target=True,
        weights_out=tgt["weights"],
        summary_rule_label=tgt["summary_rule_label"],
        eval_dates=win_dates,
        eval_ret=win_ret,
        eval_exp=win_exp,
        eval_rf_mean=win_rf_mean,
        limiting_sym=tgt["limiting_ticker"],
        target_start_date=win_start,
        target_end_date=win_end,
    )

    bench_rule_summary = format_trend_rule_label(norm_bench_rule)
    series_list: List[Dict[str, Any]] = [target_series]
    for b_info in sim_res["benchmarks"]:
        b_idx_by_date = {d: i for i, d in enumerate(b_info["active_dates"])}
        b_overlap_dates = [d for d in win_dates if d in b_idx_by_date]
        if len(b_overlap_dates) < 2:
            continue
        b_indices = [b_idx_by_date[d] for d in b_overlap_dates]
        b_ret = b_info["ret"][b_indices]
        b_exp = b_info["exp"][b_indices]
        b_rf = b_info["rf"][b_indices]
        b_rf_mean = float(np.mean(b_rf)) if len(b_rf) > 0 else 0.0
        series_list.append(
            build_backtest_window_series(
                name=b_info["name"],
                is_target=False,
                weights_out=b_info["weights"],
                summary_rule_label=bench_rule_summary,
                eval_dates=b_overlap_dates,
                eval_ret=b_ret,
                eval_exp=b_exp,
                eval_rf_mean=b_rf_mean,
                limiting_sym=b_info["limiting_ticker"],
                target_start_date=win_start,
                target_end_date=win_end,
            )
        )

    return {
        "portfolio_id": pid,
        "portfolio_name": portfolio_name,
        "defensive_sweep_ticker": active_sweep,
        "start_date": win_start,
        "end_date": win_end,
        "limiting_ticker": tgt["limiting_ticker"],
        "sample_years": target_series["sample_years"],
        "dates": win_dates,
        "series": series_list,
    }


def evaluate_portfolio_trade_history(
    portfolio_id: Optional[str] = None,
    defensive_sweep_ticker: Optional[str] = None,
    db_path: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """
    Evaluates the full chronological strategy signal trade and defensive sweep log (`t + 1`
    next-day-open entries, exits, open positions, pending signals, and `BIL`/`CASH` risk-off
    sweep interest accruals) for `portfolio_id` over its common empirical sample window.
    """
    ctx = _prepare_portfolio_evaluation_context(
        portfolio_id=portfolio_id,
        defensive_sweep_ticker=defensive_sweep_ticker,
        db_path=db_path,
    )
    pid = ctx["portfolio_id"]
    portfolio_name = ctx["portfolio_name"]
    active_sweep = ctx["active_sweep"]
    eff_slippage = ctx["eff_slippage"]
    eff_investing_strategies = ctx["eff_investing_strategies"]
    eff_sleeves = ctx["eff_sleeves"]
    empty_summary = {
        "total_rows": 0,
        "active_rows": 0,
        "completed_trades": 0,
        "open_positions": 0,
        "pending_signals": 0,
        "sweep_periods": 0,
    }
    if not eff_sleeves:
        return {
            "portfolio_id": pid,
            "portfolio_name": portfolio_name,
            "is_unconfigured_portfolio": True,
            "defensive_sweep_ticker": active_sweep,
            "start_date": "",
            "end_date": "",
            "sleeves": [],
            "trades": [],
            "summary": empty_summary,
        }

    target_tickers = sorted({str(s["ticker"]).strip().upper() for s in eff_sleeves if str(s["ticker"]).strip().upper() != "CASH"})
    try:
        if target_tickers:
            target_dates, target_close, target_open, target_rf, _ = load_aligned_price_matrix(
                target_tickers, db_path=db_path
            )
        else:
            target_dates, target_rf = load_risk_free_rate_series(db_path=db_path)
            target_close = {}
            target_open = {}
    except ValueError:
        return {
            "portfolio_id": pid,
            "portfolio_name": portfolio_name,
            "is_unconfigured_portfolio": False,
            "requires_initial_eod_sync": True,
            "defensive_sweep_ticker": active_sweep,
            "start_date": "",
            "end_date": "",
            "sleeves": [str(s["ticker"]).strip().upper() for s in eff_sleeves],
            "trades": [],
            "summary": empty_summary,
        }

    needed_pairs: Set[Tuple[str, str]] = set()
    for s in eff_sleeves:
        sym = str(s["ticker"]).strip().upper()
        eff_r = "none" if sym in ("CASH", "BIL") else _normalize_trend_rule(str(s["trend_rule"]))
        needed_pairs.add((sym, eff_r))

    target_shared_fvi = _compute_group_shared_fvi(
        needed_pairs,
        target_dates,
        target_close,
        target_open,
        target_rf,
        slippage_rate=eff_slippage,
        investing_strategies=eff_investing_strategies,
    )
    active_dates = target_dates[target_shared_fvi:]
    start_iso = active_dates[0] if active_dates else ""
    end_iso = active_dates[-1] if active_dates else ""
    def_maps_cache: Dict[Any, Any] = {}
    rf_pct_vec = np.maximum(np.asarray(target_rf, dtype=float) * 100.0, 1e-4)

    rows_out: List[Dict[str, Any]] = []
    sleeve_Filter_tickers: List[str] = []
    seen_sleeve_syms: Set[str] = set()

    for s in eff_sleeves:
        sym = str(s["ticker"]).strip().upper()
        if sym not in seen_sleeve_syms:
            seen_sleeve_syms.add(sym)
            sleeve_Filter_tickers.append(sym)
        sleeve_w_pct = float(s["target_weight_pct"])
        raw_rule = _normalize_trend_rule(str(s.get("trend_rule", "none")))
        eff_r = "none" if sym in ("CASH", "BIL") else raw_rule
        rule_short = format_short_rule_label(eff_r)
        def_sym = resolve_sleeve_defensive_ticker(dict(s), active_sweep, eff_r)

        if sym == "CASH":
            if active_dates:
                rf_daily = (
                    np.power(
                        1.0 + np.maximum(target_rf[target_shared_fvi:], 0.0),
                        1.0 / float(TRADING_DAYS_PER_YEAR),
                    )
                    - 1.0
                )
                cash_gain = float(np.prod(1.0 + rf_daily)) if len(rf_daily) > 0 else 1.0
                dur_cash = max(
                    0,
                    (date.fromisoformat(end_iso) - date.fromisoformat(start_iso)).days,
                )
                ann_yld = (
                    round(((max(1e-9, cash_gain) ** (365.25 / max(1, dur_cash))) - 1.0) * 100.0, 2)
                    if dur_cash >= 5 and cash_gain > 0.0
                    else None
                )
                rows_out.append(
                    {
                        "sleeve_ticker": "CASH",
                        "holding_ticker": "CASH",
                        "holding_display": "CASH (3M T-Bill)",
                        "is_sweep": True,
                        "is_active": True,
                        "trend_rule": "none",
                        "trend_rule_label": "Cash Reserve",
                        "band_label": "",
                        "portfolio_weight_pct": round(sleeve_w_pct, 2),
                        "trade_type": "INTEREST",
                        "status_label": "Active Sweep",
                        "reason_label": "Cash Reserve (3M T-Bill)",
                        "open_date": start_iso,
                        "close_date": end_iso,
                        "duration_days": dur_cash,
                        "open_price": None,
                        "close_price": None,
                        "return_pct": round((cash_gain - 1.0) * 100.0, 2),
                        "annualized_yield_pct": ann_yld,
                        "exit_trigger_price": None,
                        "exit_trigger_type": None,
                        "exit_trigger_pct": None,
                    }
                )
            continue

        ca_rets, ca_hlds, ca_o2c, ca_c2o = (
            _build_defensive_sweep_maps(def_sym, target_dates, db_path=db_path, cache=def_maps_cache)
            if eff_r != "none" and sym not in ("CASH", "BIL")
            else (None, None, None, None)
        )
        df = pd.DataFrame(
            {
                "date": target_dates,
                "adj_open": np.asarray(target_open[sym], dtype=float),
                "adj_close": np.asarray(target_close[sym], dtype=float),
                "risk_free_interest_rate": rf_pct_vec,
            }
        )
        matched_cat, params_obj, _ = resolve_investing_category_and_params(
            sym,
            eff_r,
            slippage_rate=eff_slippage,
            investing_strategies=eff_investing_strategies,
        )
        df.attrs["ticker"] = sym
        df.attrs["category"] = matched_cat

        band_label_by_sid: Dict[str, str] = {}
        if isinstance(params_obj, list):
            for cfg in params_obj:
                band_label_by_sid[str(cfg.strategy_id)] = f"{cfg.params.ma_short}d band"
            bt_res = simulate_ensemble_backtest(
                df,
                params_obj,
                initial_wealth=1.0,
                force_fvi=target_shared_fvi,
                ca_returns=ca_rets,
                ca_holdings=ca_hlds,
                ca_open_to_close_returns=ca_o2c,
                ca_close_to_open_returns=ca_c2o,
            )
        else:
            bt_res = simulate_backtest(
                df,
                params_obj,
                initial_capital=1.0,
                force_fvi=target_shared_fvi,
                ca_returns=ca_rets,
                ca_holdings=ca_hlds,
                ca_open_to_close_returns=ca_o2c,
                ca_close_to_open_returns=ca_c2o,
            )

        for tr in bt_res.trades:
            ttype = str(tr.trade_type or "").strip().upper()
            open_dt_iso = str(tr.open_date)[:10] if tr.open_date is not None else start_iso
            close_dt_iso = str(tr.close_date)[:10] if tr.close_date is not None else end_iso
            dur_days = int(tr.duration_days or 0)
            raw_gain = float(tr.raw_gain if tr.raw_gain is not None else 1.0)
            is_sweep = ttype == "INTEREST"

            if is_sweep:
                # Skip synthetic Day-0 warm-up interest rows on Buy & Hold or 0-day no-op transitions
                if eff_r == "none" or (dur_days <= 0 and abs(raw_gain - 1.0) < 1e-9):
                    continue

            hold_sym = str(tr.ticker or sym).strip().upper()
            hold_disp = "CASH (3M T-Bill)" if hold_sym == "CASH" else hold_sym
            ens_w = float(tr.ensemble_weight if tr.ensemble_weight is not None else 1.0)
            band_lbl = band_label_by_sid.get(str(tr.strategy_id or ""), "")
            exit_rsn_upper = str(tr.exit_reason or "").strip().upper()

            if ttype == "PENDING_BUY":
                status_lbl = "Pending Entry (t+1)"
                reason_lbl = f"Signal turned ON (next open {open_dt_iso})"
            elif ttype == "PENDING_SELL":
                status_lbl = "Pending Exit (t+1)"
                base_rsn = "Trailing Stop" if "STOP" in exit_rsn_upper else "Trend Exit"
                sweep_dest = str(tr.target_cash_sleeve or def_sym).strip().upper()
                sweep_dest_disp = "CASH (3M T-Bill)" if sweep_dest == "CASH" else sweep_dest
                reason_lbl = f"{base_rsn} → {sweep_dest_disp}"
            elif ttype == "OPEN":
                status_lbl = "Open"
                reason_lbl = "Held (Buy & Hold)" if eff_r == "none" else "Still Invested"
            elif is_sweep:
                is_active_sweep = "MARK" in exit_rsn_upper
                status_lbl = "Active Sweep" if is_active_sweep else "Sweep Period"
                reason_lbl = f"Defensive Sweep ({hold_disp})"
            else:
                status_lbl = "Closed"
                reason_lbl = "Trailing Stop" if "STOP" in exit_rsn_upper else "Trend Exit"

            ann_yld = (
                round(((max(1e-9, raw_gain) ** (365.25 / max(1, dur_days))) - 1.0) * 100.0, 2)
                if (is_sweep and dur_days >= 5 and raw_gain > 0.0)
                else None
            )
            is_active = bool(
                ttype in ("OPEN", "PENDING_BUY", "PENDING_SELL")
                or (is_sweep and status_lbl == "Active Sweep")
            )
            has_exit_trig = (
                ttype == "OPEN"
                and eff_r != "none"
                and tr.exit_trigger_price is not None
                and tr.exit_trigger_pct is not None
            )
            rows_out.append(
                {
                    "sleeve_ticker": sym,
                    "holding_ticker": hold_sym,
                    "holding_display": hold_disp,
                    "is_sweep": is_sweep,
                    "is_active": is_active,
                    "trend_rule": eff_r,
                    "trend_rule_label": rule_short,
                    "band_label": band_lbl,
                    "portfolio_weight_pct": round(sleeve_w_pct * ens_w, 2),
                    "trade_type": ttype,
                    "status_label": status_lbl,
                    "reason_label": reason_lbl,
                    "open_date": open_dt_iso,
                    "close_date": close_dt_iso,
                    "duration_days": dur_days,
                    "open_price": None if is_sweep or tr.open_price is None else round(float(tr.open_price), 2),
                    "close_price": None if is_sweep or tr.close_price is None else round(float(tr.close_price), 2),
                    "return_pct": round((raw_gain - 1.0) * 100.0, 2),
                    "annualized_yield_pct": ann_yld,
                    "exit_trigger_price": (
                        round(float(tr.exit_trigger_price), 2) if has_exit_trig else None
                    ),
                    "exit_trigger_type": (
                        str(tr.exit_trigger_type or "Trend") if has_exit_trig else None
                    ),
                    "exit_trigger_pct": (
                        round(float(tr.exit_trigger_pct), 2) if has_exit_trig else None
                    ),
                }
            )

    def _row_sort_key(r: Dict[str, Any]) -> Tuple[int, str, str, int]:
        tt = str(r["trade_type"])
        status_rank = (
            2
            if tt in ("PENDING_BUY", "PENDING_SELL")
            else 1
            if r["is_active"]
            else 0
        )
        # Within same close_date, put the newly opened trade above the completed sweep that closed on that open
        sweep_tie = 0 if r["is_sweep"] else 1
        return (status_rank, str(r["close_date"]), str(r["open_date"]), sweep_tie)

    rows_out.sort(key=_row_sort_key, reverse=True)

    summary = {
        "total_rows": len(rows_out),
        "active_rows": sum(1 for r in rows_out if r["is_active"]),
        "completed_trades": sum(1 for r in rows_out if r["trade_type"] == "COMPLETED"),
        "open_positions": sum(1 for r in rows_out if r["trade_type"] == "OPEN"),
        "pending_signals": sum(
            1 for r in rows_out if r["trade_type"] in ("PENDING_BUY", "PENDING_SELL")
        ),
        "sweep_periods": sum(1 for r in rows_out if r["is_sweep"]),
    }

    return {
        "portfolio_id": pid,
        "portfolio_name": portfolio_name,
        "is_unconfigured_portfolio": False,
        "defensive_sweep_ticker": active_sweep,
        "start_date": start_iso,
        "end_date": end_iso,
        "sleeves": sleeve_Filter_tickers,
        "trades": rows_out,
        "summary": summary,
    }


def evaluate_all_portfolios(
    portfolios: List[Dict[str, Any]],
    buckets: Dict[str, Any],
    *,
    default_trend_rule: str = "none",
    return_haircut_label: str = "0%",
    annual_cash_flow: float = 0.0,
    lumpy_schedule: Optional[List[Dict[str, Any]]] = None,
    horizon_years: int = 30,
    mc_runs: int = DEFAULT_MC_RUNS,
    inflation_rate: float = DEFAULT_INFLATION_RATE,
    slippage_rate: float = DEFAULT_SLIPPAGE_RATE,
    investing_strategies: Optional[Dict[str, Any]] = None,
    defensive_sweep_ticker: Optional[str] = None,
    db_path: Optional[Union[str, Path]] = None,
    as_of_date: Optional[str] = None,
    now_utc: Optional[datetime] = None,
    in_memory_portfolio_sleeves: Optional[Mapping[str, Sequence[Mapping[str, Any]]]] = None,
) -> Dict[str, Any]:
    """
    Evaluates every Named Tracked Portfolio against its assigned investment accounts (`by_portfolio`)
    while sharing a single per-call benchmark simulation cache across portfolios.
    """
    active_sweep = _resolve_active_defensive_sweep_ticker(
        defensive_sweep_ticker=defensive_sweep_ticker,
        db_path=db_path,
    )
    by_portfolio = buckets.get("by_portfolio") or {}
    resolved_inputs: List[Tuple[Dict[str, Any], Dict[str, Any], List[Dict[str, Any]], bool]] = []
    union_tickers: set[str] = set()

    bench_tickers_all = sorted(
        {
            str(s["ticker"]).strip().upper()
            for mp in MODEL_PORTFOLIOS.values()
            for s in mp["sleeves"]
            if str(s["ticker"]).strip().upper() != "CASH"
        }
    )
    norm_bench_rule_check = _normalize_trend_rule(default_trend_rule)
    sweep_syms_needed: set[str] = set()
    if norm_bench_rule_check != "none" and active_sweep != "CASH":
        sweep_syms_needed.add(active_sweep)

    for p in portfolios:
        pid = str(p["id"])
        p_bucket = by_portfolio.get(pid) or {}
        raw_saved = (
            list(in_memory_portfolio_sleeves[pid])
            if in_memory_portfolio_sleeves is not None and pid in in_memory_portfolio_sleeves
            else (p.get("sleeves") or [])
        )
        eff_sleeves, is_user_def = resolve_effective_portfolio_sleeves(
            saved_sleeves=raw_saved,
            buckets=p_bucket,
            default_trend_rule=default_trend_rule,
            db_path=db_path,
        )
        for s in eff_sleeves:
            sym = str(s["ticker"]).strip().upper()
            if sym != "CASH":
                union_tickers.add(sym)
            eff_r_s = "none" if sym in ("CASH", "BIL") else _normalize_trend_rule(s["trend_rule"])
            def_s = resolve_sleeve_defensive_ticker(s, active_sweep, eff_r_s)
            if eff_r_s != "none" and def_s != "CASH":
                sweep_syms_needed.add(def_s)
        resolved_inputs.append((p, p_bucket, eff_sleeves, is_user_def))

    all_needed_offline = sorted(
        set(REQUIRED_COLD_BOOT_EOD_TICKERS) | set(bench_tickers_all) | union_tickers | sweep_syms_needed
    )
    valid_db_tickers = get_valid_eod_tickers_set(db_path=db_path, extra_tickers=all_needed_offline)
    freshness = compute_market_price_freshness(db_path=db_path, now_utc=now_utc)
    missing_eod_tickers = sorted(set(all_needed_offline) - valid_db_tickers)
    needs_initial_sync = bool(freshness.get("requires_initial_eod_sync")) or bool(missing_eod_tickers)

    bench_cache: Dict[Any, Any] = {}
    portfolios_comparison: List[Dict[str, Any]] = []
    portfolios_data: Dict[str, Dict[str, Any]] = {}
    primary_eval: Optional[Dict[str, Any]] = None

    if needs_initial_sync:
        portfolios_comparison, portfolios_data, primary_eval = build_cold_boot_portfolio_comparison(
            resolved_inputs,
            active_sweep=active_sweep,
            return_haircut_label=return_haircut_label,
        )
    else:
        total_portfolios_liq = sum(
            max(0.0, float(pb.get("liquid_balance", 0.0))) for _, pb, _, _ in resolved_inputs
        )
        is_multi_portfolio = len(resolved_inputs) > 1
        for p, p_bucket, eff_sleeves, is_user_def in resolved_inputs:
            pid = str(p["id"])
            p_liq = max(0.0, float(p_bucket.get("liquid_balance", 0.0)))
            if not is_multi_portfolio:
                port_share = 1.0
            elif total_portfolios_liq > 1e-9:
                port_share = p_liq / total_portfolios_liq
            else:
                port_share = (
                    1.0 if (pid == PRIMARY_PORTFOLIO_ID or bool(p.get("is_primary"))) else 0.0
                )
            p_annual_cf = float(annual_cash_flow) * port_share
            if lumpy_schedule is not None and abs(port_share - 1.0) > 1e-12:
                p_lumpy: Optional[List[Dict[str, Any]]] = []
                for ls_row in lumpy_schedule:
                    scaled_ls = dict(ls_row)
                    for k_ls in (
                        "capex_outflow",
                        "windfall_inflow",
                        "net_cash_flow",
                        "ongoing_spend_delta",
                        "qcd_outflow",
                        "qcd_outflow_p1",
                        "qcd_outflow_p2",
                    ):
                        if k_ls in scaled_ls and scaled_ls[k_ls] is not None:
                            scaled_ls[k_ls] = round(float(scaled_ls[k_ls]) * port_share, 2)
                    p_lumpy.append(scaled_ls)
            else:
                p_lumpy = lumpy_schedule
            p_eval = evaluate_portfolio_vs_alternatives(
                actual_weights=p_bucket.get("invested_weights") or {},
                trend_rule=default_trend_rule,
                return_haircut_label=return_haircut_label,
                initial_balance=p_liq,
                annual_cash_flow=p_annual_cf,
                lumpy_schedule=p_lumpy,
                horizon_years=horizon_years,
                mc_runs=mc_runs,
                db_path=db_path,
                target_sleeves=eff_sleeves,
                actual_register_weights=p_bucket.get("actual_register_weights", {}),
                ticker_dollars=p_bucket.get("ticker_dollars", {}),
                ticker_dollars_by_bucket=p_bucket.get("ticker_dollars_by_bucket"),
                liquid_net_worth=p_liq,
                is_user_defined_strategy=is_user_def,
                inflation_rate=inflation_rate,
                slippage_rate=slippage_rate,
                investing_strategies=investing_strategies,
                defensive_sweep_ticker=active_sweep,
                strategy_source=str(p.get("strategy_source") or ""),
                now_utc=now_utc,
                _bench_cache=bench_cache,
            )
            p_eval["requires_initial_eod_sync"] = False
            p_eval["backtestable_tickers"] = list(p_bucket.get("backtestable_tickers") or [])
            comp_entry, p_data_entry = build_synced_portfolio_comparison_entry(p, p_bucket, p_eval)
            portfolios_comparison.append(comp_entry)
            portfolios_data[pid] = p_data_entry
            if pid == PRIMARY_PORTFOLIO_ID or (primary_eval is None and bool(p.get("is_primary"))):
                primary_eval = p_eval

    if primary_eval is None and portfolios_data:
        first_pid = next(iter(portfolios_data))
        primary_eval = portfolios_data[first_pid]

    actual_returns = attach_wash_sale_and_actual_returns_to_portfolios(
        portfolios=portfolios,
        buckets=buckets,
        portfolios_data=portfolios_data,
        primary_eval=primary_eval,
        db_path=db_path,
        as_of_date=as_of_date,
        investing_strategies=investing_strategies,
        now_utc=now_utc,
    )

    return {
        "requires_initial_eod_sync": needs_initial_sync,
        "missing_eod_tickers": missing_eod_tickers,
        "defensive_sweep_ticker": active_sweep,
        "portfolios_comparison": portfolios_comparison,
        "portfolios_data": portfolios_data,
        "primary_evaluation": primary_eval,
        "actual_returns": actual_returns,
    }


__all__ = [
    "attach_wash_sale_and_actual_returns_to_portfolios",
    "build_allocation_drift_table",
    "build_backtest_window_series",
    "build_cold_boot_portfolio_comparison",
    "build_synced_portfolio_comparison_entry",
    "build_trade_highlights",
    "clear_portfolio_simulation_caches",
    "collect_sleeves_required_eod_tickers",
    "compute_actual_portfolio_returns",
    "compute_sleeves_asset_allocation",
    "compute_wash_sale_exposure",
    "evaluate_all_portfolios",
    "evaluate_portfolio_backtest_window",
    "evaluate_portfolio_trade_history",
    "evaluate_portfolio_vs_alternatives",
    "evaluate_retirement_return_basis",
    "finalize_portfolio_comparison_stats",
    "format_short_rule_label",
    "format_signal_status",
    "format_trend_rule_label",
    "get_valid_eod_tickers_set",
    "model_portfolio_sleeves",
    "parse_optional_iso_date",
    "reconcile_row_tax_bucket_fields",
    "resolve_effective_portfolio_sleeves",
    "resolve_investing_category_and_params",
    "resolve_retirement_return_basis_selection",
    "resolve_sleeve_defensive_ticker",
    "simulate_sleeve_via_trade_engine",
    "summarize_portfolio_rule_label",
]
