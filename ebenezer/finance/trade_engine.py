"""
State-machine trading and ensemble backtest engine for Ebenezer Money.
Evaluates Next-Day Open (`t + 1`) moving-average, excess-return SMA, and 3-band MMA strategies
purely in memory with zero external disk writes.
"""

from datetime import date
import logging
from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np
import pandas as pd

from ebenezer.config import (
    CASH_ALTERNATIVE_TICKERS,
    CASH_ALT_SLIPPAGE_RATE,
    CASH_SENTINEL,
    ColumnNames,
    DEFAULT_CASH_TICKER,
    DataAliases,
    LookbackPeriod,
    STRATEGY_BUY_AND_HOLD,
    STRATEGY_EXCESS_RETURN_MMA,
    STRATEGY_EXCESS_RETURN_MMA_CA,
    STRATEGY_EXCESS_RETURN_SMA,
    STRATEGY_MA,
    TRADING_DAYS_PER_YEAR,
)
from ebenezer.finance import core as finance
from ebenezer.finance.core import calculate_backtest_metrics
from ebenezer.finance.date_utils import get_next_trading_day
from ebenezer.models import (
    BacktestMetrics,
    BacktestResult,
    EnsembleParams,
    ExitReason,
    INVESTED_FULL,
    INVESTED_NONE,
    SIGNAL_BUY,
    SIGNAL_NONE,
    SIGNAL_QUICK_BUY,
    StrategyParams,
    TradeLogEntry,
    TradeType,
)

logger = logging.getLogger(__name__)

CASH_ALT_TREND_WINDOW = 25
CASH_ALT_MOMENTUM_WINDOW = 54

_CASH_ALTERNATIVE_RETURNS: Optional[Dict[date, float]] = None
_CASH_ALTERNATIVE_HOLDINGS: Optional[Dict[date, str]] = None


def normalize_price_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Standardizes a price/yield DataFrame to canonical lowercase `ColumnNames` in memory.
    Raises `ValueError` if required `date` or `adj_close` columns are missing.
    """
    if df is None:
        raise ValueError("Input DataFrame is None")

    new_df = df.copy()
    existing_cols = list(new_df.columns)
    rename_map: Dict[str, str] = {}

    for canonical_name, aliases in DataAliases.MAPPINGS.items():
        found = False
        for alias in aliases:
            match = next((c for c in existing_cols if str(c).lower() == alias.lower()), None)
            if match is not None:
                rename_map[match] = canonical_name
                found = True
                break

        if not found and canonical_name in (ColumnNames.ADJ_CLOSE, ColumnNames.DATE):
            if canonical_name == ColumnNames.DATE:
                if isinstance(new_df.index, (pd.DatetimeIndex, pd.PeriodIndex)):
                    new_df[ColumnNames.DATE] = new_df.index
                    found = True
                elif new_df.index.name and str(new_df.index.name).lower() in [a.lower() for a in aliases]:
                    new_df[ColumnNames.DATE] = new_df.index
                    found = True
            if not found:
                raise ValueError(
                    f"Required column '{canonical_name}' not found in DataFrame. Existing columns: {existing_cols}"
                )

    new_df = new_df.rename(columns=rename_map)

    if ColumnNames.ADJ_CLOSE in new_df.columns:
        first_val = new_df[ColumnNames.ADJ_CLOSE].iloc[0]
        if first_val != 0 and not pd.isna(first_val):
            new_df[ColumnNames.NORM_ADJ_CLOSE] = new_df[ColumnNames.ADJ_CLOSE] / first_val
        else:
            new_df[ColumnNames.NORM_ADJ_CLOSE] = 1.0

    new_df.columns = [str(c).lower() for c in new_df.columns]

    if ColumnNames.DATE in new_df.columns:
        if not (
            pd.api.types.is_datetime64_any_dtype(new_df[ColumnNames.DATE])
            and getattr(new_df[ColumnNames.DATE].dtype, "tz", None) is None
        ):
            if pd.api.types.is_numeric_dtype(new_df[ColumnNames.DATE]):
                new_df[ColumnNames.DATE] = pd.to_datetime(new_df[ColumnNames.DATE], unit="ms")
            else:
                new_df[ColumnNames.DATE] = pd.to_datetime(new_df[ColumnNames.DATE])
        new_df = new_df.sort_values(by=ColumnNames.DATE).reset_index(drop=True)

    if ColumnNames.RISK_FREE_INTEREST_RATE not in new_df.columns:
        new_df[ColumnNames.RISK_FREE_INTEREST_RATE] = np.nan
    if ColumnNames.ADJ_OPEN not in new_df.columns:
        if "open" in new_df.columns:
            raw_open = pd.to_numeric(new_df["open"], errors="coerce")
            if "close" in new_df.columns:
                raw_close = pd.to_numeric(new_df["close"], errors="coerce")
                adj_factor = np.where(
                    np.isfinite(raw_close) & (raw_close > 0.0),
                    new_df[ColumnNames.ADJ_CLOSE] / raw_close,
                    1.0,
                )
                cand_open = raw_open * adj_factor
            else:
                cand_open = raw_open
            new_df[ColumnNames.ADJ_OPEN] = np.where(
                np.isfinite(cand_open) & (cand_open > 0.0),
                cand_open,
                new_df[ColumnNames.ADJ_CLOSE],
            )
        else:
            new_df[ColumnNames.ADJ_OPEN] = new_df[ColumnNames.ADJ_CLOSE]
    if ColumnNames.ADJ_LOW not in new_df.columns:
        new_df[ColumnNames.ADJ_LOW] = new_df[ColumnNames.ADJ_CLOSE]

    canonical_cols = [
        ColumnNames.DATE,
        ColumnNames.ADJ_CLOSE,
        ColumnNames.ADJ_OPEN,
        ColumnNames.ADJ_LOW,
        ColumnNames.ADJ_HIGH,
        ColumnNames.RISK_FREE_INTEREST_RATE,
        ColumnNames.NORM_ADJ_CLOSE,
    ]
    final_cols = [c for c in canonical_cols if c in new_df.columns]
    final_df = new_df[final_cols].copy()
    final_df.attrs = df.attrs.copy()
    return final_df


def get_cash_alternative_returns(
    force_recalculate: bool = False,
    max_date: Optional[str] = None,
) -> Dict[date, float]:
    """
    Computes and caches in-memory daily returns of the cash-alternative sleeve
    from bundled empirical EOD bars (`ebenezer/data/real_eod_prices.json.gz`) with zero disk writes.
    """
    global _CASH_ALTERNATIVE_RETURNS, _CASH_ALTERNATIVE_HOLDINGS
    max_dt_cutoff = pd.to_datetime(max_date).date() if max_date else None
    if force_recalculate:
        _CASH_ALTERNATIVE_RETURNS = None
        _CASH_ALTERNATIVE_HOLDINGS = None

    if _CASH_ALTERNATIVE_RETURNS is not None:
        if max_dt_cutoff is None or (
            not _CASH_ALTERNATIVE_RETURNS or max(_CASH_ALTERNATIVE_RETURNS.keys()) <= max_dt_cutoff
        ):
            return _CASH_ALTERNATIVE_RETURNS
        _CASH_ALTERNATIVE_RETURNS = None
        _CASH_ALTERNATIVE_HOLDINGS = None

    from ebenezer.market_data import load_in_memory_eod_dataset

    bundle = load_in_memory_eod_dataset(CASH_ALTERNATIVE_TICKERS)
    bundled_tickers = bundle.get("tickers", {})
    available_tickers = [t for t in CASH_ALTERNATIVE_TICKERS if t in bundled_tickers]
    if not available_tickers:
        _CASH_ALTERNATIVE_RETURNS = {}
        _CASH_ALTERNATIVE_HOLDINGS = {}
        return _CASH_ALTERNATIVE_RETURNS

    data: Dict[str, pd.DataFrame] = {}
    for t in available_tickers:
        bars = bundled_tickers[t]
        df = pd.DataFrame(
            {
                ColumnNames.DATE: pd.to_datetime([b[0] for b in bars]),
                ColumnNames.ADJ_OPEN: [float(b[1]) for b in bars],
                ColumnNames.ADJ_CLOSE: [float(b[3]) for b in bars],
            }
        )
        if max_dt_cutoff is not None:
            df = df[df[ColumnNames.DATE].dt.date <= max_dt_cutoff].copy()
        df = df.sort_values(ColumnNames.DATE).set_index(ColumnNames.DATE)
        close = df[ColumnNames.ADJ_CLOSE]
        ma_trend = close.rolling(CASH_ALT_TREND_WINDOW).mean()
        trend_sig = (close > ma_trend).astype(int)
        df[ColumnNames.SIGNAL] = trend_sig.shift(1).fillna(0).astype(int)
        df[ColumnNames.MOMENTUM] = close.pct_change(CASH_ALT_MOMENTUM_WINDOW).shift(1)
        df[ColumnNames.DAILY_RETURN] = close.pct_change().fillna(0.0)
        data[t] = df

    union_dates_idx = None
    for t in available_tickers:
        idx = data[t].index
        union_dates_idx = idx if union_dates_idx is None else union_dates_idx.union(idx)
    union_dates = sorted(list(union_dates_idx)) if union_dates_idx is not None else []

    if not union_dates:
        _CASH_ALTERNATIVE_RETURNS = {}
        _CASH_ALTERNATIVE_HOLDINGS = {}
        return _CASH_ALTERNATIVE_RETURNS

    aligned_data: Dict[str, pd.DataFrame] = {}
    for t in available_tickers:
        aligned = data[t].reindex(union_dates)
        aligned[ColumnNames.ADJ_CLOSE] = aligned[ColumnNames.ADJ_CLOSE].ffill()
        aligned[ColumnNames.ADJ_OPEN] = aligned[ColumnNames.ADJ_OPEN].ffill()
        aligned[ColumnNames.DAILY_RETURN] = aligned[ColumnNames.DAILY_RETURN].fillna(0.0)
        aligned[ColumnNames.SIGNAL] = aligned[ColumnNames.SIGNAL].ffill().fillna(0).astype(int)
        aligned[ColumnNames.MOMENTUM] = aligned[ColumnNames.MOMENTUM].ffill()
        aligned_data[t] = aligned

    date_df = pd.DataFrame(index=union_dates)
    date_df["month"] = date_df.index.to_period("M")
    rebalance_days = {
        group.index[1] for _, group in date_df.groupby("month") if len(group) >= 2
    }

    default_sym = DEFAULT_CASH_TICKER if DEFAULT_CASH_TICKER in aligned_data else available_tickers[0]
    current_holding = default_sym
    portfolio_returns: Dict[date, float] = {}
    portfolio_holdings: Dict[date, str] = {}

    for idx, d in enumerate(union_dates):
        prev_holding = current_holding
        if d in rebalance_days or idx == 0:
            valid_alts = []
            for t in available_tickers:
                sig = aligned_data[t].loc[d, ColumnNames.SIGNAL]
                mom = aligned_data[t].loc[d, ColumnNames.MOMENTUM]
                if sig == 1 and not np.isnan(mom):
                    valid_alts.append((t, mom))
            if valid_alts:
                valid_alts.sort(key=lambda x: x[1], reverse=True)
                current_holding = valid_alts[0][0]
            else:
                current_holding = default_sym

        if idx > 0 and current_holding != prev_holding:
            d_prev = union_dates[idx - 1]
            if prev_holding == CASH_SENTINEL and current_holding in aligned_data:
                new_open = aligned_data[current_holding].loc[d, ColumnNames.ADJ_OPEN]
                new_close = aligned_data[current_holding].loc[d, ColumnNames.ADJ_CLOSE]
                if new_open > 0 and not np.isnan(new_close):
                    day_ret = (new_close / new_open) - 1.0 - 0.5 * CASH_ALT_SLIPPAGE_RATE
                else:
                    day_ret = aligned_data[current_holding].loc[d, ColumnNames.DAILY_RETURN] - 0.5 * CASH_ALT_SLIPPAGE_RATE
            elif current_holding == CASH_SENTINEL and prev_holding in aligned_data:
                prev_close = aligned_data[prev_holding].loc[d_prev, ColumnNames.ADJ_CLOSE]
                prev_open = aligned_data[prev_holding].loc[d, ColumnNames.ADJ_OPEN]
                if prev_close > 0 and not np.isnan(prev_open):
                    day_ret = (prev_open / prev_close) - 1.0 - 0.5 * CASH_ALT_SLIPPAGE_RATE
                else:
                    day_ret = -0.5 * CASH_ALT_SLIPPAGE_RATE
            else:
                prev_close = aligned_data[prev_holding].loc[d_prev, ColumnNames.ADJ_CLOSE]
                prev_open = aligned_data[prev_holding].loc[d, ColumnNames.ADJ_OPEN]
                new_open = aligned_data[current_holding].loc[d, ColumnNames.ADJ_OPEN]
                new_close = aligned_data[current_holding].loc[d, ColumnNames.ADJ_CLOSE]
                if prev_close > 0 and new_open > 0 and not np.isnan(prev_open) and not np.isnan(new_close):
                    day_ret = (prev_open / prev_close) * (new_close / new_open) - 1.0 - CASH_ALT_SLIPPAGE_RATE
                else:
                    day_ret = aligned_data[current_holding].loc[d, ColumnNames.DAILY_RETURN] - CASH_ALT_SLIPPAGE_RATE
        else:
            if current_holding == CASH_SENTINEL and current_holding not in aligned_data:
                day_ret = 0.0
            else:
                day_ret = aligned_data[current_holding].loc[d, ColumnNames.DAILY_RETURN]

        portfolio_returns[d.date()] = float(day_ret)
        portfolio_holdings[d.date()] = current_holding

    _CASH_ALTERNATIVE_RETURNS = portfolio_returns
    _CASH_ALTERNATIVE_HOLDINGS = portfolio_holdings
    return _CASH_ALTERNATIVE_RETURNS


def get_cash_alternative_holdings() -> Dict[date, str]:
    """Returns cached date-to-ticker map for the cash-alternative sleeve."""
    if _CASH_ALTERNATIVE_HOLDINGS is None:
        get_cash_alternative_returns()
    return _CASH_ALTERNATIVE_HOLDINGS or {}


def calculate_smoothed_annualized_return(
    price_series: pd.Series, return_window: int, smooth_window: int
) -> pd.Series:
    """Calculates rolling annualized return (%) smoothed over `smooth_window` sessions."""
    if return_window <= 0:
        return pd.Series(np.nan, index=price_series.index)
    daily_return = price_series.pct_change()
    log_returns = np.log(1 + daily_return)
    annual_return = (
        np.exp(log_returns.rolling(window=return_window).sum() * (TRADING_DAYS_PER_YEAR / return_window)) - 1
    ) * 100
    if smooth_window > 1:
        return annual_return.rolling(window=smooth_window).mean()
    return annual_return


def calculate_first_valid_index(
    df: pd.DataFrame, params: Union[List[StrategyParams], Dict[str, Any]]
) -> int:
    """Computes the latest (maximum) first valid index across strategy configurations."""
    df = normalize_price_data(df)
    adj_close = df[ColumnNames.ADJ_CLOSE]
    if ColumnNames.RISK_FREE_INTEREST_RATE not in df.columns:
        raise ValueError(
            f"Required interest rate column '{ColumnNames.RISK_FREE_INTEREST_RATE}' is missing from simulation data."
        )
    yield_series = df[ColumnNames.RISK_FREE_INTEREST_RATE]

    params_list: List[StrategyParams] = []
    if isinstance(params, dict):
        for strategy_id, p_list in params.items():
            if not isinstance(p_list, list):
                continue
            for p in p_list:
                params_list.append(
                    StrategyParams(
                        strategy_id=strategy_id,
                        ma_short=p.get("ma_short", 0),
                        ma_long=p.get("ma_long", 0),
                        stop_loss=p.get("stop_loss", 0.0),
                    )
                )
    else:
        params_list = params

    max_fvi = 0
    for p in params_list:
        strategy_id = p.strategy_id if isinstance(p.strategy_id, str) else p.strategy_id.value
        strategy_upper = strategy_id.upper()

        if strategy_upper == STRATEGY_MA:
            ma_long = adj_close.rolling(window=p.ma_long).mean()
            fvi = int(np.argmax(ma_long.notna().values)) if ma_long.notna().any() else 0
        elif strategy_upper in (
            STRATEGY_EXCESS_RETURN_SMA,
            STRATEGY_EXCESS_RETURN_MMA,
            STRATEGY_EXCESS_RETURN_MMA_CA,
        ):
            ma_er = calculate_smoothed_annualized_return(adj_close, p.ma_short, p.ma_short)
            ma_rf = yield_series.rolling(window=p.ma_long).mean()
            fvi_er = int(np.argmax(ma_er.notna().values)) if ma_er.notna().any() else 0
            fvi_rf = int(np.argmax(ma_rf.notna().values)) if ma_rf.notna().any() else 0
            fvi = max(fvi_er, fvi_rf)
        else:
            fvi = 0
        max_fvi = max(max_fvi, fvi)

    return max_fvi


def calculate_signals(
    df: pd.DataFrame,
    params: StrategyParams,
    force_fvi: Optional[int] = None,
) -> Tuple[pd.Series, pd.Series, int, Dict[str, List[List[float]]]]:
    """Vectorized trend-signal calculation for MA, SMA, MMA, and Buy & Hold strategies."""
    df = normalize_price_data(df)
    adj_close = df[ColumnNames.ADJ_CLOSE]

    strategy_id = params.strategy_id if isinstance(params.strategy_id, str) else params.strategy_id.value
    strategy_upper = strategy_id.upper()
    is_er_strategy = strategy_upper in (
        STRATEGY_EXCESS_RETURN_SMA,
        STRATEGY_EXCESS_RETURN_MMA,
        STRATEGY_EXCESS_RETURN_MMA_CA,
    )

    if is_er_strategy:
        if ColumnNames.RISK_FREE_INTEREST_RATE not in df.columns:
            raise ValueError(
                f"{strategy_upper} requires treasury yields, but column '{ColumnNames.RISK_FREE_INTEREST_RATE}' is missing."
            )
        if (
            df[ColumnNames.RISK_FREE_INTEREST_RATE].isnull().all()
            or (df[ColumnNames.RISK_FREE_INTEREST_RATE] == 0).all()
        ):
            raise ValueError(
                f"{strategy_upper} requires treasury yields, but column '{ColumnNames.RISK_FREE_INTEREST_RATE}' is all NaNs or zeros."
            )

    yield_series = df[ColumnNames.RISK_FREE_INTEREST_RATE]
    indicators: Dict[str, List[List[float]]] = {}

    has_trend_params = bool(params.trend_ma_short and params.trend_ma_long)
    if is_er_strategy and has_trend_params:
        t_ma_er = calculate_smoothed_annualized_return(adj_close, int(params.trend_ma_short), int(params.trend_ma_short))
        t_ma_rf = yield_series.rolling(window=int(params.trend_ma_long)).mean()
        trend_signal = (t_ma_er > t_ma_rf).fillna(False)
        indicators["trend_ma_er"] = [[v] for v in t_ma_er.fillna(0.0).tolist()]
        indicators["trend_ma_rf"] = [[v] for v in t_ma_rf.fillna(0.0).tolist()]
    else:
        trend_signal = pd.Series(True, index=df.index)

    if strategy_upper == STRATEGY_BUY_AND_HOLD:
        quick_buy_signal = pd.Series(False, index=df.index)
    else:
        daily_diff = adj_close.diff()
        is_consecutive_increase = (
            (daily_diff > 0).rolling(window=params.quick_buy_consecutive_days).sum()
            == params.quick_buy_consecutive_days
        )
        quick_buy_signal = (is_consecutive_increase & trend_signal).fillna(False)

    if strategy_upper == STRATEGY_MA:
        ma_short = adj_close.rolling(window=params.ma_short).mean()
        ma_long = adj_close.rolling(window=params.ma_long).mean()
        buy_signal = (ma_short > ma_long).fillna(False)
        fvi = int(np.argmax(ma_long.notna().values)) if ma_long.notna().any() else 0
        indicators["ma_short"] = [[v] for v in ma_short.fillna(0.0).tolist()]
        indicators["ma_long"] = [[v] for v in ma_long.fillna(0.0).tolist()]
    elif is_er_strategy:
        ma_er = calculate_smoothed_annualized_return(adj_close, params.ma_short, params.ma_short)
        ma_rf = yield_series.rolling(window=params.ma_long).mean()
        fvi_er_idx = int(np.argmax(ma_er.notna().values)) if ma_er.notna().any() else 0
        fvi_rf_idx = int(np.argmax(ma_rf.notna().values)) if ma_rf.notna().any() else 0
        fvi = max(fvi_er_idx, fvi_rf_idx)
        buy_signal = ((ma_er > ma_rf) & trend_signal).fillna(False)
        indicators["ma_er"] = [[v] for v in ma_er.fillna(0.0).tolist()]
        indicators["ma_rf"] = [[v] for v in ma_rf.fillna(0.0).tolist()]
    elif strategy_upper == STRATEGY_BUY_AND_HOLD:
        fvi = 0
        buy_signal = pd.Series(True, index=df.index)
    else:
        fvi = 0
        buy_signal = pd.Series(False, index=df.index)

    resolved_fvi = int(force_fvi) if force_fvi is not None else int(fvi)
    return buy_signal, quick_buy_signal, resolved_fvi, indicators


def calculate_exit_trigger_floor(
    df: pd.DataFrame,
    params: StrategyParams,
    peak_price: float,
    entry_price: float,
    current_price: float,
    status: int,
) -> Tuple[Optional[float], Optional[str], Optional[float]]:
    """Computes effective exit trigger floor (higher of trailing stop-loss or next-close crossover)."""
    if current_price <= 0.0:
        return None, None, None

    strategy_id = params.strategy_id if isinstance(params.strategy_id, str) else params.strategy_id.value
    strategy_upper = strategy_id.upper()
    if strategy_upper == STRATEGY_BUY_AND_HOLD:
        return None, None, None

    triggers: List[Tuple[float, str]] = []
    if status == SIGNAL_BUY and params.stop_loss > 0.0:
        p_stop = peak_price * params.stop_loss
        if p_stop > 0.0:
            triggers.append((float(p_stop), "Trailing Stop"))
    elif status == SIGNAL_QUICK_BUY and params.quick_buy_stop_loss > 0.0:
        p_stop = entry_price * params.quick_buy_stop_loss
        if p_stop > 0.0:
            triggers.append((float(p_stop), "Quick Buy Stop"))

    if status == SIGNAL_BUY:
        adj_close = df[ColumnNames.ADJ_CLOSE]
        is_er_strategy = strategy_upper in (
            STRATEGY_EXCESS_RETURN_SMA,
            STRATEGY_EXCESS_RETURN_MMA,
            STRATEGY_EXCESS_RETURN_MMA_CA,
        )
        if strategy_upper == STRATEGY_MA:
            ks = params.ma_short
            kl = params.ma_long
            if ks and kl and ks < kl and len(adj_close) >= kl:
                s_s = float(adj_close.iloc[-(ks - 1) :].sum()) if ks > 1 else 0.0
                s_l = float(adj_close.iloc[-(kl - 1) :].sum())
                inv_diff = (1.0 / ks) - (1.0 / kl)
                if inv_diff > 0:
                    p_trend = ((s_l / kl) - (s_s / ks)) / inv_diff
                    if p_trend > 0.0:
                        triggers.append((float(p_trend), "Trend"))
        elif is_er_strategy and ColumnNames.RISK_FREE_INTEREST_RATE in df.columns:
            yield_series = df[ColumnNames.RISK_FREE_INTEREST_RATE]
            w = params.ma_short
            if w and w > 1 and len(adj_close) >= w and len(yield_series) >= params.ma_long:
                hurdle = float(yield_series.rolling(window=params.ma_long).mean().iloc[-1])
                ar = calculate_smoothed_annualized_return(adj_close, w, 1)
                valid_ar = ar.dropna()
                if len(valid_ar) >= w - 1:
                    past_sum = float(valid_ar.iloc[-(w - 1) :].sum())
                    target_ar = w * hurdle - past_sum
                    if target_ar > -100.0:
                        base_price = float(adj_close.iloc[-w])
                        p_er = base_price * ((1.0 + target_ar / 100.0) ** (w / TRADING_DAYS_PER_YEAR))
                        if p_er > 0.0:
                            triggers.append((float(p_er), "Trend"))

    if not triggers:
        return None, None, None

    triggers.sort(key=lambda x: x[0], reverse=True)
    best_price, best_type = triggers[0]
    pct = ((best_price / current_price) - 1.0) * 100.0
    return best_price, best_type, pct


def _precompute_backtest_dates(
    dates_arr: np.ndarray,
) -> Tuple[List[Any], Optional[List[pd.Timestamp]], Optional[List[int]]]:
    """Precomputes Python `date` values, `Timestamp` objects, and integer ordinals once per backtest."""
    if len(dates_arr) == 0:
        return [], [], []
    if np.issubdtype(dates_arr.dtype, np.datetime64):
        dt_idx = pd.DatetimeIndex(dates_arr, copy=False)
        ts_list = dt_idx.tolist()
        py_dates = [ts.date() for ts in ts_list]
        ord_dates = [d.toordinal() for d in py_dates] if bool((dt_idx == dt_idx.normalize()).all()) else None
        return py_dates, ts_list, ord_dates
    first_elem = dates_arr[0]
    if isinstance(first_elem, (int, float, np.integer, np.floating)) and not isinstance(
        first_elem, (bool, np.bool_)
    ):
        return dates_arr.tolist(), None, None
    dt_idx = pd.DatetimeIndex(pd.to_datetime(dates_arr))
    ts_list = dt_idx.tolist()
    py_dates = [ts.date() for ts in ts_list]
    ord_dates = [d.toordinal() for d in py_dates] if bool((dt_idx == dt_idx.normalize()).all()) else None
    return py_dates, ts_list, ord_dates


def _days_between_indices(
    end_idx: int,
    start_idx: int,
    ord_dates: Optional[List[int]],
    ts_list: Optional[List[pd.Timestamp]],
    dates_arr: np.ndarray,
) -> int:
    """Computes integer day difference between two bar indices with zero scalar `pd.to_datetime` overhead."""
    if ord_dates is not None:
        return ord_dates[end_idx] - ord_dates[start_idx]
    if ts_list is not None:
        return int((ts_list[end_idx] - ts_list[start_idx]).days)
    return int((pd.to_datetime(dates_arr[end_idx]) - pd.to_datetime(dates_arr[start_idx])).days)


def simulate_backtest(
    df: pd.DataFrame,
    params: StrategyParams,
    initial_capital: float = 1.0,
    force_fvi: Optional[int] = None,
    ca_returns: Optional[Dict[date, float]] = None,
    ca_holdings: Optional[Dict[date, str]] = None,
    ca_open_to_close_returns: Optional[Dict[date, float]] = None,
    ca_close_to_open_returns: Optional[Dict[date, float]] = None,
) -> BacktestResult:
    """Executes Next-Day Open (`t + 1`) state-machine backtest for a single strategy sleeve."""
    df = normalize_price_data(df)
    adj_close_vals = df[ColumnNames.ADJ_CLOSE].values
    adj_open_vals = df[ColumnNames.ADJ_OPEN].values
    if ColumnNames.RISK_FREE_INTEREST_RATE not in df.columns:
        raise ValueError(
            f"Simulation failed: Interest rate column '{ColumnNames.RISK_FREE_INTEREST_RATE}' is missing."
        )
    yield_vals = df[ColumnNames.RISK_FREE_INTEREST_RATE].values
    dates = df[ColumnNames.DATE].values

    ticker = df.attrs.get("ticker")
    category = df.attrs.get("category")
    if not ticker:
        raise ValueError("Simulation failed: Ticker metadata missing from DataFrame attributes.")

    sig_vec, q_sig_vec, fvi, indicators = calculate_signals(df, params, force_fvi=force_fvi)
    strategy_id = params.strategy_id if isinstance(params.strategy_id, str) else params.strategy_id.value
    strategy_upper = strategy_id.upper()

    if pd.isna(yield_vals[fvi:]).any():
        if "EXCESS_RETURN" in strategy_upper:
            raise ValueError(
                f"Simulation failed: Active horizon contains NaN in '{ColumnNames.RISK_FREE_INTEREST_RATE}' "
                f"for excess return strategy on ticker '{ticker}'."
            )
        if pd.isna(yield_vals[fvi:]).all():
            yield_vals = np.nan_to_num(yield_vals, nan=0.0)
        else:
            raise ValueError(
                f"Simulation failed: Active horizon contains partially missing interest rate observations for '{ticker}'."
            )

    if strategy_upper == STRATEGY_EXCESS_RETURN_MMA_CA:
        if ca_returns is None:
            ca_returns = get_cash_alternative_returns()
        if ca_holdings is None:
            ca_holdings = get_cash_alternative_holdings()

    n = len(df)
    py_dates, ts_dates, ord_dates = _precompute_backtest_dates(dates)
    equity_curve = [initial_capital] * n
    signals = [INVESTED_NONE] * n
    signal_ids = [0.0] * n
    current_cap = initial_capital
    status = SIGNAL_NONE
    stop_cooldown = 0
    entry_price = 0.0
    peak_price = 0.0
    entry_wealth_trade = initial_capital
    entry_wealth_cash = initial_capital
    init_idx = fvi - 1 if fvi > 0 else 0
    trade_entry_idx = init_idx
    cash_entry_idx = init_idx
    trade_entry_date = dates[init_idx]
    cash_entry_date = dates[init_idx]

    init_dt = py_dates[cash_entry_idx]
    current_cash_holding = (ca_holdings.get(init_dt) if ca_holdings is not None else None) or "CASH"
    accumulated_loss = 0.0
    days_since_exit = 0
    pending_exit: Optional[str] = None
    pending_entry_buy = False
    pending_entry_quick = False
    trades: List[TradeLogEntry] = []

    for i in range(fvi, n):
        if stop_cooldown > 0:
            stop_cooldown -= 1

        day_of_entry = False

        if pending_exit:
            if status not in (SIGNAL_BUY, SIGNAL_QUICK_BUY):
                raise ValueError(f"Attempted to process pending_exit for status {status} at index {i}.")

            exit_price = adj_open_vals[i]
            current_cap *= exit_price / adj_close_vals[i - 1]
            if params.slippage_rate > 0.0:
                current_cap *= 1.0 - params.slippage_rate

            duration = _days_between_indices(i, trade_entry_idx, ord_dates, ts_dates, dates)
            profit = current_cap - entry_wealth_trade
            current_cap, accumulated_loss, tax_paid = _apply_tax_settlement(
                current_cap, profit, accumulated_loss, duration, params, i, dates[i], "Trade Exit"
            )

            trades.append(
                TradeLogEntry(
                    ticker=ticker,
                    open_date=py_dates[trade_entry_idx],
                    open_price=float(entry_price),
                    close_date=py_dates[i],
                    close_price=float(exit_price),
                    trade_type=TradeType.COMPLETED,
                    raw_gain=float(exit_price / entry_price),
                    net_gain=float(current_cap / entry_wealth_trade),
                    tax_paid=float(tax_paid),
                    duration_days=duration,
                    exit_reason=pending_exit,
                    ensemble_weight=1.0,
                )
            )

            status = SIGNAL_NONE
            days_since_exit = 0
            stop_cooldown = params.stop_loss_cooldown
            pending_exit = None

            entry_wealth_cash = current_cap
            cash_entry_date = dates[i]
            cash_entry_idx = i
            current_date = py_dates[i]
            if ca_holdings is not None:
                current_cash_holding = ca_holdings.get(current_date) or "CASH"
            else:
                current_cash_holding = "CASH"

            irx_ret = (1 + yield_vals[i] / 100) ** (1 / TRADING_DAYS_PER_YEAR) - 1.0
            if ca_open_to_close_returns is not None and current_date in ca_open_to_close_returns:
                day_ret = ca_open_to_close_returns[current_date]
            elif ca_returns is not None:
                day_ret = ca_returns.get(current_date, irx_ret)
            else:
                day_ret = irx_ret
            current_cap *= 1 + day_ret

            equity_curve[i] = current_cap
            signals[i] = float(status)
            continue

        if status == SIGNAL_NONE:
            days_since_exit += 1
            if pending_entry_buy or pending_entry_quick:
                will_enter = pending_entry_buy or (
                    pending_entry_quick and days_since_exit >= params.quick_buy_consecutive_days
                )
                if will_enter:
                    if ca_close_to_open_returns is not None:
                        current_date = py_dates[i]
                        if current_date in ca_close_to_open_returns:
                            current_cap *= 1.0 + ca_close_to_open_returns[current_date]
                    duration_cash = _days_between_indices(i, cash_entry_idx, ord_dates, ts_dates, dates)
                    profit = current_cap - entry_wealth_cash
                    interest_gain_ratio = (
                        float(current_cap / entry_wealth_cash) if entry_wealth_cash > 0 else 1.0
                    )
                    current_cap, accumulated_loss, tax_paid = _apply_tax_settlement(
                        current_cap,
                        profit,
                        accumulated_loss,
                        duration_cash,
                        params,
                        i,
                        dates[i],
                        "Interest Income",
                    )

                    trades.append(
                        TradeLogEntry(
                            ticker=current_cash_holding,
                            open_date=py_dates[cash_entry_idx],
                            open_price=1.0,
                            close_date=py_dates[i],
                            close_price=interest_gain_ratio,
                            trade_type=TradeType.INTEREST,
                            raw_gain=interest_gain_ratio,
                            net_gain=interest_gain_ratio,
                            tax_paid=float(tax_paid),
                            duration_days=duration_cash,
                            exit_reason=ExitReason.INTEREST,
                            ensemble_weight=1.0,
                        )
                    )

                    entry_price = adj_open_vals[i]
                    peak_price = adj_open_vals[i]
                    if pending_entry_buy:
                        status = SIGNAL_BUY
                        pending_entry_buy = False
                    else:
                        status = SIGNAL_QUICK_BUY
                        pending_entry_quick = False
                    day_of_entry = True
                    # Intentional simplification (<1% impact): entry transition cost applies symmetric
                    # (1 - s) multiplier rather than 1 / (1 + s) ask-fill convention (0.000025% at 5 bps).
                    if params.slippage_rate > 0.0:
                        current_cap *= 1.0 - params.slippage_rate
                    entry_wealth_trade = current_cap
                    trade_entry_date = dates[i]
                    trade_entry_idx = i
                else:
                    pending_entry_quick = False

        if status == SIGNAL_NONE:
            if ca_holdings is not None:
                day_holding = ca_holdings.get(py_dates[i]) or "CASH"
                if day_holding != current_cash_holding:
                    duration_cash = _days_between_indices(i - 1, cash_entry_idx, ord_dates, ts_dates, dates)
                    profit = current_cap - entry_wealth_cash
                    interest_gain_ratio = float(current_cap / entry_wealth_cash) if entry_wealth_cash > 0 else 1.0
                    current_cap, accumulated_loss, tax_paid = _apply_tax_settlement(
                        current_cap, profit, accumulated_loss, duration_cash, params, i - 1, dates[i - 1], "Interest Income"
                    )
                    trades.append(
                        TradeLogEntry(
                            ticker=current_cash_holding,
                            open_date=py_dates[cash_entry_idx],
                            open_price=1.0,
                            close_date=py_dates[i - 1],
                            close_price=interest_gain_ratio,
                            trade_type=TradeType.INTEREST,
                            raw_gain=interest_gain_ratio,
                            net_gain=interest_gain_ratio,
                            tax_paid=float(tax_paid),
                            duration_days=duration_cash,
                            exit_reason=ExitReason.INTEREST,
                            ensemble_weight=1.0,
                        )
                    )
                    entry_wealth_cash = current_cap
                    cash_entry_date = dates[i]
                    cash_entry_idx = i
                    current_cash_holding = day_holding

            if ca_returns is not None:
                current_date = py_dates[i]
                day_ret = ca_returns.get(
                    current_date, (1 + yield_vals[i] / 100) ** (1 / TRADING_DAYS_PER_YEAR) - 1.0
                )
            else:
                day_ret = (1 + yield_vals[i] / 100) ** (1 / TRADING_DAYS_PER_YEAR) - 1.0
            current_cap *= 1 + day_ret
        elif day_of_entry:
            current_cap *= adj_close_vals[i] / adj_open_vals[i]
        else:
            current_cap *= adj_close_vals[i] / adj_close_vals[i - 1]

        if status in (SIGNAL_BUY, SIGNAL_QUICK_BUY):
            peak_price = max(peak_price, adj_close_vals[i])

        equity_curve[i] = current_cap
        signals[i] = INVESTED_FULL if status in (SIGNAL_BUY, SIGNAL_QUICK_BUY) else INVESTED_NONE
        signal_ids[i] = float(status)

        if status == SIGNAL_NONE:
            if stop_cooldown == 0:
                if sig_vec.iat[i]:
                    pending_entry_buy = True
                elif q_sig_vec.iat[i] and (days_since_exit + 1) >= params.quick_buy_consecutive_days:
                    pending_entry_quick = True
        else:
            promoted_from_quick = False
            if status == SIGNAL_QUICK_BUY:
                if sig_vec.iat[i]:
                    status = SIGNAL_BUY
                    signal_ids[i] = float(status)
                    promoted_from_quick = True
                elif adj_close_vals[i] < entry_price * params.quick_buy_stop_loss:
                    pending_exit = ExitReason.STOP
            if status == SIGNAL_BUY:
                if strategy_upper == STRATEGY_BUY_AND_HOLD:
                    pending_exit = None
                else:
                    signal_exit = (not sig_vec.iat[i]) and (not day_of_entry)
                    stop_hit = adj_close_vals[i] < peak_price * params.stop_loss
                    if promoted_from_quick and adj_close_vals[i] < entry_price * params.quick_buy_stop_loss:
                        stop_hit = True
                    if stop_hit:
                        pending_exit = ExitReason.STOP
                    elif signal_exit:
                        pending_exit = ExitReason.SIGNAL

    _ = (trade_entry_date, cash_entry_date)
    if status in (SIGNAL_BUY, SIGNAL_QUICK_BUY):
        exit_price = adj_close_vals[n - 1]
        duration = _days_between_indices(n - 1, trade_entry_idx, ord_dates, ts_dates, dates)
        profit = current_cap - entry_wealth_trade
        current_cap, accumulated_loss, tax_paid = _apply_tax_settlement(
            current_cap, profit, accumulated_loss, duration, params, n - 1, dates[n - 1], "Mark-to-Market"
        )

        t_type = TradeType.PENDING_SELL if pending_exit else TradeType.OPEN
        e_reason = pending_exit if pending_exit else ExitReason.MARK_TO_MARKET
        signal_bar_date = py_dates[n - 1]
        c_date = get_next_trading_day(signal_bar_date) if pending_exit else signal_bar_date

        target_ca_ticker = None
        if t_type == TradeType.PENDING_SELL and (
            strategy_upper == STRATEGY_EXCESS_RETURN_MMA_CA or ca_holdings is not None
        ):
            target_ca_ticker = (
                ca_holdings.get(signal_bar_date) if ca_holdings is not None else None
            ) or CASH_SENTINEL

        exit_trig_p, exit_trig_type, exit_trig_pct = None, None, None
        if t_type == TradeType.OPEN:
            exit_trig_p, exit_trig_type, exit_trig_pct = calculate_exit_trigger_floor(
                df, params, peak_price, entry_price, float(exit_price), status
            )

        trades.append(
            TradeLogEntry(
                ticker=ticker,
                open_date=py_dates[trade_entry_idx],
                open_price=float(entry_price),
                close_date=c_date,
                close_price=float(exit_price),
                trade_type=t_type,
                raw_gain=float(exit_price / entry_price),
                net_gain=float(current_cap / entry_wealth_trade),
                tax_paid=float(tax_paid),
                duration_days=duration,
                exit_reason=e_reason,
                ensemble_weight=1.0,
                exit_trigger_price=exit_trig_p,
                exit_trigger_type=exit_trig_type,
                exit_trigger_pct=exit_trig_pct,
                target_cash_sleeve=target_ca_ticker,
            )
        )
        equity_curve[n - 1] = current_cap
    elif status == SIGNAL_NONE and (pending_entry_buy or pending_entry_quick):
        signal_bar_date = py_dates[n - 1]
        next_trading_day = get_next_trading_day(signal_bar_date)
        trades.append(
            TradeLogEntry(
                ticker=ticker,
                open_date=next_trading_day,
                open_price=float(adj_close_vals[n - 1]),
                close_date=next_trading_day,
                close_price=float(adj_close_vals[n - 1]),
                trade_type=TradeType.PENDING_BUY,
                raw_gain=1.0,
                net_gain=1.0,
                tax_paid=0.0,
                duration_days=0,
                exit_reason=ExitReason.PENDING,
                ensemble_weight=1.0,
            )
        )

    if status == SIGNAL_NONE:
        duration = _days_between_indices(n - 1, cash_entry_idx, ord_dates, ts_dates, dates)
        trades.append(
            TradeLogEntry(
                ticker=current_cash_holding,
                open_date=py_dates[cash_entry_idx],
                open_price=1.0,
                close_date=py_dates[n - 1],
                close_price=1.0,
                trade_type=TradeType.INTEREST,
                raw_gain=float(current_cap / entry_wealth_cash) if entry_wealth_cash > 0 else 1.0,
                net_gain=float(current_cap / entry_wealth_cash) if entry_wealth_cash > 0 else 1.0,
                duration_days=duration,
                exit_reason=ExitReason.MARK_TO_MARKET,
                ensemble_weight=1.0,
            )
        )

    equity_curve_arr = np.array(equity_curve)
    signals_arr = np.array(signals)
    main_metrics = calculate_backtest_metrics(equity_curve_arr, dates, trades, signals_arr, fvi, initial_capital)

    period_metrics: Dict[str, BacktestMetrics] = {}
    for p in LookbackPeriod:
        if p == LookbackPeriod.FULL:
            period_metrics[p.value] = main_metrics
            continue
        p_dates, p_equity = finance.slice_by_years(dates, equity_curve_arr, p.years)
        if len(p_equity) < 2:
            continue
        start_date = (
            pd.Timestamp(p_dates[0]).date()
            if isinstance(p_dates[0], (np.datetime64, pd.Timestamp))
            else pd.to_datetime(p_dates[0]).date()
        )
        p_trades = [t for t in trades if getattr(t.open_date, "date", t.open_date) >= start_date]
        mask = dates >= p_dates[0]
        p_signals = signals_arr[mask]
        period_metrics[p.value] = calculate_backtest_metrics(p_equity, p_dates, p_trades, p_signals, 0, p_equity[0])

    benchmark_equity = adj_close_vals / adj_close_vals[fvi] * initial_capital
    benchmark_metrics = calculate_backtest_metrics(
        benchmark_equity, dates, [], np.ones(n), fvi, initial_capital
    )

    benchmark_period_metrics: Dict[str, BacktestMetrics] = {}
    for p in LookbackPeriod:
        if p == LookbackPeriod.FULL:
            benchmark_period_metrics[p.value] = benchmark_metrics
            continue
        p_dates, p_bench_equity = finance.slice_by_years(dates, benchmark_equity, p.years)
        if len(p_bench_equity) < 2:
            continue
        benchmark_period_metrics[p.value] = calculate_backtest_metrics(
            p_bench_equity, p_dates, [], np.ones(len(p_bench_equity)), 0, p_bench_equity[0]
        )

    if pending_exit:
        latest_signal_val = INVESTED_NONE
    elif pending_entry_buy or pending_entry_quick:
        latest_signal_val = INVESTED_FULL
    else:
        latest_signal_val = float(signals[-1])

    return BacktestResult(
        ticker=ticker,
        category=category,
        strategy_id=params.strategy_id,
        params=params,
        latest_signal=latest_signal_val,
        dates=py_dates,
        equity_curve=equity_curve,
        signals=signals,
        first_valid_index=fvi,
        indicators={**indicators, "signal_id": [[v] for v in signal_ids]},
        trades=trades,
        metrics=main_metrics,
        benchmark_metrics=benchmark_metrics,
        period_metrics=period_metrics,
        benchmark_period_metrics=benchmark_period_metrics,
    )


def simulate_ensemble_backtest(
    df: pd.DataFrame,
    ensemble_configs: List[EnsembleParams],
    initial_wealth: float = 1.0,
    force_fvi: Optional[int] = None,
    ca_returns: Optional[Dict[date, float]] = None,
    ca_holdings: Optional[Dict[date, str]] = None,
    ca_open_to_close_returns: Optional[Dict[date, float]] = None,
    ca_close_to_open_returns: Optional[Dict[date, float]] = None,
) -> BacktestResult:
    """Simulates a multi-band ensemble of sub-strategies with daily constant-weight rebalancing."""
    if not ensemble_configs:
        raise ValueError("simulate_ensemble_backtest requires at least one EnsembleParams entry.")

    df = normalize_price_data(df)
    member_params = [config.params for config in ensemble_configs]
    worst_fvi = calculate_first_valid_index(df, member_params)
    if force_fvi is not None:
        worst_fvi = max(worst_fvi, force_fvi)

    n = len(df)
    signals = np.zeros(n, dtype=float)
    ensemble_returns = np.zeros(n)
    all_trades: List[TradeLogEntry] = []
    member_indicators_data: Dict[str, List[List[float]]] = {}

    ensemble_latest_signal = 0.0
    for config in ensemble_configs:
        weight = config.weight
        member_initial_wealth = initial_wealth * weight
        result = simulate_backtest(
            df,
            config.params,
            initial_capital=member_initial_wealth,
            force_fvi=worst_fvi,
            ca_returns=ca_returns,
            ca_holdings=ca_holdings,
            ca_open_to_close_returns=ca_open_to_close_returns,
            ca_close_to_open_returns=ca_close_to_open_returns,
        )
        ensemble_latest_signal += float(result.latest_signal) * weight

        member_curve = np.array(result.equity_curve)
        member_rets = np.zeros(n)
        member_rets[1:] = (member_curve[1:] / np.maximum(member_curve[:-1], 1e-9)) - 1.0

        ensemble_returns += member_rets * weight
        signals += np.array(result.signals).astype(float) * weight

        for trade in result.trades:
            all_trades.append(
                trade.model_copy(
                    update={
                        "ensemble_weight": weight,
                        "strategy_id": config.strategy_id,
                    }
                )
            )

        if result.indicators:
            for key, series in result.indicators.items():
                if key not in member_indicators_data:
                    member_indicators_data[key] = [[] for _ in range(n)]
                for i in range(n):
                    member_indicators_data[key][i].extend(series[i])

    equity_curve = np.ones(n) * initial_wealth
    for i in range(1, n):
        if i > worst_fvi:
            equity_curve[i] = equity_curve[i - 1] * (1.0 + ensemble_returns[i])
        else:
            equity_curve[i] = initial_wealth

    all_trades.sort(key=lambda x: x.close_date if hasattr(x.close_date, "__gt__") else date.max)
    ticker = df.attrs.get("ticker")
    category = df.attrs.get("category")
    if not ticker:
        raise ValueError("Simulation failed: Ticker metadata missing from DataFrame attributes.")

    dates_raw = df[ColumnNames.DATE].values
    py_dates_raw, _, _ = _precompute_backtest_dates(dates_raw)
    equity_curve_arr = np.array(equity_curve)
    signals_arr = np.array(signals)
    main_metrics = calculate_backtest_metrics(
        equity_curve_arr, dates_raw, all_trades, signals_arr, worst_fvi, initial_wealth
    )

    period_metrics: Dict[str, BacktestMetrics] = {}
    for p in LookbackPeriod:
        if p == LookbackPeriod.FULL:
            period_metrics[p.value] = main_metrics
            continue
        p_dates, p_equity = finance.slice_by_years(dates_raw, equity_curve_arr, p.years)
        if len(p_equity) < 2:
            continue
        start_date = (
            pd.Timestamp(p_dates[0]).date()
            if isinstance(p_dates[0], (np.datetime64, pd.Timestamp))
            else pd.to_datetime(p_dates[0]).date()
        )
        p_trades = [t for t in all_trades if getattr(t.open_date, "date", t.open_date) >= start_date]
        mask = dates_raw >= p_dates[0]
        p_signals = signals_arr[mask]
        period_metrics[p.value] = calculate_backtest_metrics(
            p_equity, p_dates, p_trades, p_signals, 0, p_equity[0]
        )

    adj_close_vals = df[ColumnNames.ADJ_CLOSE].values
    benchmark_equity = adj_close_vals / adj_close_vals[worst_fvi] * initial_wealth
    benchmark_metrics = calculate_backtest_metrics(
        benchmark_equity, dates_raw, [], np.ones(n), worst_fvi, initial_wealth
    )

    benchmark_period_metrics: Dict[str, BacktestMetrics] = {}
    for p in LookbackPeriod:
        if p == LookbackPeriod.FULL:
            benchmark_period_metrics[p.value] = benchmark_metrics
            continue
        p_dates, p_bench_equity = finance.slice_by_years(dates_raw, benchmark_equity, p.years)
        if len(p_bench_equity) < 2:
            continue
        benchmark_period_metrics[p.value] = calculate_backtest_metrics(
            p_bench_equity, p_dates, [], np.ones(len(p_bench_equity)), 0, p_bench_equity[0]
        )

    return BacktestResult(
        ticker=ticker,
        category=category,
        strategy_id=ensemble_configs[0].params.strategy_id,
        params=ensemble_configs,
        latest_signal=float(ensemble_latest_signal),
        dates=py_dates_raw,
        equity_curve=equity_curve.tolist(),
        signals=signals.tolist(),
        first_valid_index=worst_fvi,
        indicators=member_indicators_data,
        trades=all_trades,
        metrics=main_metrics,
        benchmark_metrics=benchmark_metrics,
        period_metrics=period_metrics,
        benchmark_period_metrics=benchmark_period_metrics,
    )


def _apply_tax_settlement(
    current_cap: float,
    profit: float,
    accumulated_loss: float,
    duration: int,
    params: StrategyParams,
    idx: int,
    current_date: Any,
    context: str = "Exit",
) -> Tuple[float, float, float]:
    """Applies capital gains tax settlement with loss carry-forward."""
    _ = (idx, current_date, context)
    tax_paid = 0.0
    if profit > 0:
        taxable_gain = max(0.0, profit - accumulated_loss)
        new_accumulated_loss = max(0.0, accumulated_loss - profit)
        rate = params.long_term_tax_rate if duration > 365 else params.short_term_tax_rate
        tax_paid = taxable_gain * rate
        new_cap = current_cap - tax_paid
    else:
        new_accumulated_loss = accumulated_loss + abs(profit)
        new_cap = current_cap
    return new_cap, new_accumulated_loss, tax_paid
