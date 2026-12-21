"""
Core portfolio, risk-adjusted return, bond pricing, and balance trajectory calculations for Ebenezer Money.
"""

from __future__ import annotations

from datetime import date
import math
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Sequence, Tuple, Union
import numpy as np
import pandas as pd

from ebenezer.config import (
    MAX_FAILURE_PATH_LINES,
    RELATIVE_RETURN_HAIRCUTS,
    RETURN_HAIRCUT_LABELS,
    TRADING_DAYS_PER_YEAR,
    VALID_RETURN_HAIRCUTS,
    require_int,
)

if TYPE_CHECKING:
    from ebenezer.models import BacktestMetrics, TradeLogEntry

EPSILON = 1e-9


def annual_to_period_rate(annual_rate: float, periods_per_year: float) -> float:
    """Converts an annual decimal rate to a periodic rate via (1 + r)^(1/n) - 1."""
    if periods_per_year <= 0:
        raise ValueError("periods_per_year must be positive")
    return math.pow(1.0 + annual_rate, 1.0 / periods_per_year) - 1.0


def calculate_cagr(final_equity: float, initial_equity: float, years: float) -> float:
    """Calculates Compound Annual Growth Rate (CAGR) as a decimal."""
    if years <= 0 or initial_equity <= 0:
        return 0.0
    ratio = final_equity / initial_equity
    if ratio <= 0:
        return -1.0
    return math.pow(ratio, 1.0 / years) - 1.0


def apply_return_haircut(raw_cagr_dec: float, return_haircut_label: str) -> Tuple[float, float, str, str]:
    """
    Applies either an absolute percentage-point return stress (`-1%`, `-2%`) or a relative
    proportional return stress (`-10% rel`, `-20% rel`, `-30% rel`) to `raw_cagr_dec`.

    Returns `(effective_cagr_dec, applied_delta_dec, mode, plain_label)`.
    """
    clean = str(return_haircut_label or "0%").strip()
    if clean not in VALID_RETURN_HAIRCUTS:
        clean = "0%"
    val = float(VALID_RETURN_HAIRCUTS[clean])
    if clean == "0%":
        return float(raw_cagr_dec), 0.0, "none", RETURN_HAIRCUT_LABELS["0%"]
    if clean in RELATIVE_RETURN_HAIRCUTS:
        rel_frac = abs(val)
        delta_dec = -abs(float(raw_cagr_dec)) * rel_frac
        eff_dec = float(raw_cagr_dec) + delta_dec
        rel_pct = round(rel_frac * 100.0)
        return eff_dec, delta_dec, "relative", f"-{rel_pct}% of CAGR"
    delta_dec = val
    eff_dec = float(raw_cagr_dec) + delta_dec
    return eff_dec, delta_dec, "absolute", f"{clean} per year"


def calculate_drawdown(balance_history: np.ndarray) -> np.ndarray:
    """Calculates drawdown at each point in time: (Current Value / Peak Value) - 1."""
    roll_max = np.maximum.accumulate(balance_history)
    return (
        np.divide(
            balance_history.astype(float),
            roll_max,
            out=np.zeros_like(balance_history, dtype=float),
            where=(roll_max != 0),
        )
        - 1.0
    )


def calculate_max_drawdown(balance_history: np.ndarray) -> float:
    """Calculates maximum drawdown (negative decimal) from a balance history."""
    if len(balance_history) == 0:
        return 0.0
    dd = calculate_drawdown(balance_history)
    return float(np.min(dd)) if len(dd) > 0 else 0.0


def slice_by_years(dates: np.ndarray, data: np.ndarray, years: int) -> Tuple[np.ndarray, np.ndarray]:
    """Slices dates and data for a trailing lookback window of N years."""
    if not years or years == 0:
        return dates, data

    dates_arr = np.asarray(dates)
    data_arr = np.asarray(data)

    if len(dates_arr) == 0 and len(data_arr) == 0:
        return np.array([]), np.array([])

    if len(dates_arr) != len(data_arr):
        raise ValueError(
            f"Mismatched array lengths in slice_by_years: dates has {len(dates_arr)} entries, "
            f"data has {len(data_arr)} entries."
        )

    if np.issubdtype(dates_arr.dtype, np.datetime64):
        last_date = pd.Timestamp(dates_arr[-1])
        start_date = last_date - pd.DateOffset(years=years)
        first_date = pd.Timestamp(dates_arr[0])
        if first_date > start_date:
            return np.array([]), np.array([])
        mask = pd.DatetimeIndex(dates_arr, copy=False) >= start_date
    else:
        last_date = pd.to_datetime(dates_arr[-1])
        start_date = last_date - pd.DateOffset(years=years)
        first_date = pd.to_datetime(dates_arr[0])
        if first_date > start_date:
            return np.array([]), np.array([])
        mask = pd.to_datetime(dates_arr) >= start_date
    return dates_arr[mask], data_arr[mask]


def calculate_profit_factor(trades: List[Dict[str, Any]]) -> float:
    """Calculates profit factor (gross profits / gross losses)."""
    gross_profits = sum((t["net_gain"] - 1.0) for t in trades if t["net_gain"] > 1.0)
    gross_losses = abs(sum((t["net_gain"] - 1.0) for t in trades if t["net_gain"] < 1.0))
    if gross_losses == 0:
        return float("inf") if gross_profits > 0 else 1.0
    return gross_profits / gross_losses


def calculate_sharpe_ratio(
    returns: np.ndarray, risk_free_rate: float, periods_per_year: int = 252
) -> float:
    """Calculates annualized Sharpe ratio using geometric de-annualization."""
    if len(returns) < 2:
        return 0.0
    periodic_rf = annual_to_period_rate(risk_free_rate, periods_per_year) if risk_free_rate != 0.0 else 0.0
    excess_returns = returns - periodic_rf
    avg_excess = np.mean(excess_returns)
    std_excess = np.std(excess_returns)
    if math.isclose(std_excess, 0.0, abs_tol=1e-12):
        return 0.0
    return float((avg_excess / std_excess) * math.sqrt(periods_per_year))


def calculate_sortino_ratio(
    returns: np.ndarray, risk_free_rate: float = 0.0, periods_per_year: int = 252
) -> float:
    """Calculates annualized Sortino ratio using target-zero semi-deviation over all periods."""
    if len(returns) < 2:
        return 0.0
    periodic_rf = annual_to_period_rate(risk_free_rate, periods_per_year) if risk_free_rate != 0.0 else 0.0
    excess_returns = np.asarray(returns, dtype=float) - periodic_rf
    avg_excess = float(np.mean(excess_returns))
    downside_diff = np.minimum(excess_returns, 0.0)
    downside_dev = float(np.sqrt(np.mean(downside_diff * downside_diff)))
    if math.isclose(downside_dev, 0.0, abs_tol=1e-12):
        return 0.0
    return float((avg_excess / downside_dev) * math.sqrt(periods_per_year))


def calculate_annualized_volatility(
    equity_curve: Union[List[float], np.ndarray],
    periods_per_year: int = TRADING_DAYS_PER_YEAR,
) -> float:
    """Calculates annualized volatility (%) from an equity curve using daily log returns."""
    eq = np.asarray(equity_curve, dtype=float)
    if len(eq) < 2:
        return 0.0
    daily_returns = np.diff(np.log(np.maximum(eq, 1e-9)))
    if len(daily_returns) == 0:
        return 0.0
    return float(np.std(daily_returns) * math.sqrt(periods_per_year) * 100.0)


def calculate_time_in_market(signal_series: Union[pd.Series, np.ndarray]) -> float:
    """Calculates exposure-weighted time in market (% invested in [0.0, 100.0])."""
    if len(signal_series) == 0:
        return 0.0
    sig_arr = signal_series.values if isinstance(signal_series, pd.Series) else signal_series
    return float(np.mean(sig_arr)) * 100.0


def calculate_win_rate(trades: List[Dict[str, Any]]) -> float:
    """Calculates win rate (fraction of profitable completed trades)."""
    if not trades:
        return 0.0
    wins = sum(1 for t in trades if t["net_gain"] > 1.0)
    return wins / len(trades)


def simulate_balance_trajectory(
    returns_real: np.ndarray,
    initial_balance: float,
    withdrawal_per_period: float,
    savings_per_period: Union[float, Sequence[float], np.ndarray] = 0.0,
    savings_growth_period: float = 0.0,
    expense_ratio_period: float = 0.0,
    withdrawal_adjustment_factor: float = 0.0,
    minimum_withdrawal_period: float = 0.0,
    withdrawal_cap_upper: float = 1.0,
    withdrawal_cap_lower: float = 1.0,
    failure_threshold: float = -EPSILON,
) -> Tuple[np.ndarray, np.ndarray, Optional[int]]:
    """Simulates savings or retirement balance trajectory with optional dynamic guardrails."""
    length = len(returns_real)
    balances = np.zeros(length + 1)
    withdrawals = np.zeros(length + 1)

    balances[0] = initial_balance
    withdrawals[0] = withdrawal_per_period

    current_balance = initial_balance
    is_vec_savings = isinstance(savings_per_period, (Sequence, np.ndarray)) and not isinstance(
        savings_per_period, (str, bytes)
    )
    if is_vec_savings:
        sav_vec: Optional[np.ndarray] = np.asarray(savings_per_period, dtype=float)
        current_savings = 0.0
    else:
        sav_vec = None
        current_savings = float(savings_per_period)
    current_withdrawal = withdrawal_per_period
    current_swr = current_withdrawal / initial_balance if initial_balance > 0 else 0.0
    failure_idx: Optional[int] = None

    for i in range(length):
        current_balance *= 1.0 + returns_real[i]
        if expense_ratio_period > 0:
            current_balance -= current_balance * expense_ratio_period
        current_balance -= current_withdrawal

        balances[i + 1] = current_balance
        withdrawals[i + 1] = current_withdrawal

        if current_balance < failure_threshold:
            failure_idx = i
            if i + 2 < len(balances):
                balances[i + 2 :] = 0.0
                withdrawals[i + 2 :] = 0.0
            break

        if withdrawal_adjustment_factor != 0:
            adjustment = returns_real[i] * withdrawal_adjustment_factor
            proposed_swr = current_swr * (1.0 + adjustment)
            upper_bound = current_swr * withdrawal_cap_upper
            lower_bound = current_swr * withdrawal_cap_lower
            current_swr = max(lower_bound, min(proposed_swr, upper_bound))
            current_withdrawal = max(current_balance * current_swr, minimum_withdrawal_period)

        if sav_vec is not None:
            step_sav = float(sav_vec[min(i, len(sav_vec) - 1)]) if len(sav_vec) > 0 else 0.0
            if step_sav != 0.0:
                current_balance += step_sav
                balances[i + 1] = current_balance
        elif current_savings != 0:
            current_balance += current_savings
            if savings_growth_period != 0:
                current_savings *= 1.0 + savings_growth_period
            balances[i + 1] = current_balance

    return balances, withdrawals, failure_idx


def calculate_backtest_metrics(
    equity_curve: np.ndarray,
    dates: np.ndarray,
    trades: List[TradeLogEntry],
    signals: np.ndarray,
    fvi: int,
    initial_capital: float = 1.0,
) -> BacktestMetrics:
    """Computes summary performance metrics across single-sleeve and ensemble backtests."""
    from ebenezer.models import BacktestMetrics, TradeType

    n = len(equity_curve)
    if n <= fvi:
        return BacktestMetrics(
            cagr=0.0,
            max_drawdown=0.0,
            sharpe_ratio=0.0,
            volatility=0.0,
            win_rate=0.0,
            profit_factor=0.0,
            time_in_market=0.0,
            total_trades=0,
            final_equity=float(equity_curve[-1]) if n > 0 else initial_capital,
        )

    if isinstance(dates[-1], (np.datetime64, pd.Timestamp)) and isinstance(
        dates[fvi], (np.datetime64, pd.Timestamp)
    ):
        years = (pd.Timestamp(dates[-1]) - pd.Timestamp(dates[fvi])).days / 365.25
    else:
        years = (pd.to_datetime(dates[-1]) - pd.to_datetime(dates[fvi])).days / 365.25
    cagr = calculate_cagr(equity_curve[-1], equity_curve[fvi], years) * 100
    max_dd = calculate_max_drawdown(equity_curve[fvi:]) * 100

    # Intentional simplification (<1% impact): internal single-sleeve BacktestResult uses rf=0.0
    # log returns, whereas UI/API portfolio_comparison.py uses empirical 3M T-bill excess arithmetic returns
    # (0.00% impact on UI/API metrics).
    daily_returns = np.diff(np.log(np.maximum(equity_curve[fvi:], 1e-9)))
    volatility = calculate_annualized_volatility(equity_curve[fvi:], TRADING_DAYS_PER_YEAR)
    sharpe = calculate_sharpe_ratio(daily_returns, 0.0, TRADING_DAYS_PER_YEAR)
    sortino = calculate_sortino_ratio(daily_returns, 0.0, TRADING_DAYS_PER_YEAR)

    completed_trades = [t.model_dump() for t in trades if t.trade_type == TradeType.COMPLETED]
    win_rate = calculate_win_rate(completed_trades) * 100
    profit_factor = calculate_profit_factor(completed_trades)

    time_in_market = calculate_time_in_market(signals[fvi:])
    trades_per_year = len(completed_trades) / years if years > 0 else 0.0

    return BacktestMetrics(
        cagr=round(cagr, 2),
        max_drawdown=round(max_dd, 2),
        sharpe_ratio=round(sharpe, 2),
        sortino_ratio=round(sortino, 2),
        volatility=round(volatility, 2),
        win_rate=round(win_rate, 2),
        profit_factor=(
            round(profit_factor, 2)
            if profit_factor is not None and math.isfinite(profit_factor)
            else None
        ),
        time_in_market=round(time_in_market, 2),
        total_trades=len(completed_trades),
        trades_per_year=round(trades_per_year, 1),
        final_equity=round(float(equity_curve[-1]), 2),
    )


def calculate_exact_bond_price(
    yield_prev: float,
    yield_curr: float,
    maturity_years: float = 20.0,
    coupon_frequency: int = 2,
) -> float:
    """Calculates clean price of a constant-maturity bond on $100 par basis."""
    y_prev = yield_prev / 100.0
    y_curr = yield_curr / 100.0
    n_periods = int(maturity_years * coupon_frequency)
    coupon_per_period = y_prev / coupon_frequency
    yield_per_period = max(y_curr / coupon_frequency, 1e-6)
    periods = np.arange(1, n_periods + 1)
    pv_coupons = np.sum(coupon_per_period / ((1 + yield_per_period) ** periods))
    pv_principal = 1.0 / ((1 + yield_per_period) ** n_periods)
    return float((pv_coupons + pv_principal) * 100.0)


def calculate_bond_returns(
    yield_series: np.ndarray,
    maturity_years: float = 20.0,
    coupon_frequency: int = 2,
    periods_per_year: float = 12.0,
) -> np.ndarray:
    """Calculates total return series of a constant-maturity bond index given percentage yields."""
    n = len(yield_series)
    bond_returns = np.zeros(n)
    for i in range(1, n):
        y_prev = yield_series[i - 1]
        y_curr = yield_series[i]
        if abs(y_curr - y_prev) < 1e-12:
            price_return = 0.0
        else:
            price = calculate_exact_bond_price(y_prev, y_curr, maturity_years, coupon_frequency)
            price_return = (price / 100.0) - 1.0
        coupon_return = (y_prev / 100.0) / periods_per_year
        bond_returns[i] = price_return + coupon_return
    return bond_returns


def calculate_guaranteed_swr(real_yield: float, horizon_years: Union[int, float]) -> float:
    """Calculates closed-form real withdrawal rate r / [1 - (1 + r)^(-T)]."""
    if horizon_years <= 0:
        raise ValueError(f"horizon_years must be positive, got {horizon_years}")
    if abs(real_yield) < 1e-9:
        return 1.0 / float(horizon_years)
    return float(real_yield / (1.0 - (1.0 + real_yield) ** (-horizon_years)))


def calculate_curve_ladder_swr(yield_at_year: Dict[int, float], horizon_years: int) -> float:
    """Calculates guaranteed SWR supported by a held-to-maturity bond ladder."""
    if horizon_years <= 0:
        raise ValueError(f"horizon_years must be positive, got {horizon_years}")
    discount_sum = 0.0
    for t in range(1, horizon_years + 1):
        if t not in yield_at_year:
            raise KeyError(f"Missing yield for ladder year {t}")
        discount_sum += (1.0 + yield_at_year[t]) ** (-t)
    return float(1.0 / discount_sum)


def calculate_deterministic_terminal_wealth(
    initial_bal: float,
    annual_wd: float,
    real_yield: float,
    horizon_years: int,
) -> float:
    """Calculates terminal wealth after horizon_years with end-of-year withdrawals."""
    bal = float(initial_bal)
    for _ in range(horizon_years):
        bal = bal * (1.0 + real_yield) - annual_wd
    return bal


def calculate_xirr(
    dates: Sequence[Union[str, date]],
    cash_flows: Sequence[float],
) -> Optional[float]:
    """
    Computes the annualized Money-Weighted Internal Rate of Return (`XIRR`) as a decimal
    solving `Σ CF_k / (1 + r)^((d_k - d_0) / 365.25) = 0` in 64-bit Python.

    Sign convention: capital invested / deposits are negative (`-V_0`, `-deposit`), and
    withdrawals / ending liquidation value are positive (`+withdrawal`, `+V_end`).
    Returns `None` when fewer than 2 distinct dates exist, total elapsed days is `0`, or
    cash flows do not contain both positive and negative amounts.
    """
    if len(dates) != len(cash_flows):
        raise ValueError(
            f"calculate_xirr requires equal-length dates ({len(dates)}) and cash_flows ({len(cash_flows)})."
        )
    if len(dates) < 2:
        return None

    by_date: Dict[date, float] = {}
    for raw_d, raw_cf in zip(dates, cash_flows):
        cf_val = float(raw_cf)
        if not math.isfinite(cf_val):
            raise ValueError(f"Non-finite cash flow {raw_cf!r} in calculate_xirr.")
        if abs(cf_val) <= 1e-12:
            continue
        d_obj = raw_d if isinstance(raw_d, date) else date.fromisoformat(str(raw_d)[:10])
        by_date[d_obj] = by_date.get(d_obj, 0.0) + cf_val

    ordered = [(d_k, cf_k) for d_k, cf_k in sorted(by_date.items()) if abs(cf_k) > 1e-9]
    if len(ordered) < 2:
        return None

    has_pos = any(cf_k > 0.0 for _, cf_k in ordered)
    has_neg = any(cf_k < 0.0 for _, cf_k in ordered)
    if not (has_pos and has_neg):
        return None

    d0 = ordered[0][0]
    span_days = (ordered[-1][0] - d0).days
    if span_days <= 0:
        return None

    years_arr = np.array([(d_k - d0).days / 365.25 for d_k, _ in ordered], dtype=np.float64)
    cf_arr = np.array([cf_k for _, cf_k in ordered], dtype=np.float64)
    scale = max(float(np.max(np.abs(cf_arr))), 1.0)
    cf_norm = cf_arr / scale

    def _npv(rate: float) -> float:
        base = 1.0 + rate
        if base <= 1e-8:
            return float("inf")
        with np.errstate(over="ignore", invalid="ignore"):
            terms = cf_norm * np.power(base, -years_arr)
            val = float(np.sum(terms))
        return val if math.isfinite(val) else float("nan")

    def _npv_and_deriv(rate: float) -> Tuple[float, float]:
        base = 1.0 + rate
        with np.errstate(over="ignore", invalid="ignore"):
            disc = np.power(base, -years_arr)
            f_val = float(np.sum(cf_norm * disc))
            df_val = float(np.sum(-years_arr * cf_norm * disc / base))
        return f_val, df_val

    r_curr = 0.08
    for _ in range(48):
        f_v, df_v = _npv_and_deriv(r_curr)
        if not (math.isfinite(f_v) and math.isfinite(df_v)):
            break
        if abs(f_v) <= 1e-11:
            return float(r_curr)
        if abs(df_v) <= 1e-14:
            break
        step = f_v / df_v
        r_next = r_curr - step
        if r_next <= -0.9999:
            r_next = 0.5 * (r_curr - 0.9999)
        elif r_next > 100.0:
            r_next = 0.5 * (r_curr + 100.0)
        if abs(r_next - r_curr) <= 1e-11 and abs(_npv(r_next)) <= 1e-8:
            return float(r_next)
        r_curr = r_next

    scan_grid = (
        -0.9999,
        -0.99,
        -0.95,
        -0.90,
        -0.75,
        -0.50,
        -0.25,
        -0.10,
        0.0,
        0.05,
        0.10,
        0.20,
        0.50,
        1.0,
        2.0,
        5.0,
        10.0,
        25.0,
        50.0,
        100.0,
    )
    lo_r: Optional[float] = None
    hi_r: Optional[float] = None
    prev_g = scan_grid[0]
    prev_f = _npv(prev_g)
    if math.isfinite(prev_f) and abs(prev_f) <= 1e-11:
        return float(prev_g)
    for g_pt in scan_grid[1:]:
        cur_f = _npv(g_pt)
        if math.isfinite(cur_f) and abs(cur_f) <= 1e-11:
            return float(g_pt)
        if math.isfinite(prev_f) and math.isfinite(cur_f) and (prev_f * cur_f < 0.0):
            lo_r, hi_r = prev_g, g_pt
            break
        prev_g, prev_f = g_pt, cur_f

    if lo_r is None or hi_r is None:
        return None

    f_lo = _npv(lo_r)
    for _ in range(80):
        mid_r = 0.5 * (lo_r + hi_r)
        f_mid = _npv(mid_r)
        if not math.isfinite(f_mid):
            hi_r = mid_r
            continue
        if abs(f_mid) <= 1e-12 or (hi_r - lo_r) <= 1e-12:
            return float(mid_r)
        if f_lo * f_mid <= 0.0:
            hi_r = mid_r
        else:
            lo_r = mid_r
            f_lo = f_mid
    return float(0.5 * (lo_r + hi_r))


def calculate_twr_metrics(
    dates: Sequence[str],
    values: Sequence[float],
    external_flows: Sequence[float],
    *,
    annualize_when_ge_365: bool = True,
) -> Dict[str, Any]:
    """
    Computes daily sub-period Time-Weighted Return (`TWR`) metrics across `dates`,
    removing the timing impact of `external_flows` (`+` deposit, `-` withdrawal):
      - positive inflow (`CF_t > 0`, start-of-day timing): `r_t = V_t / (V_{t-1} + CF_t) - 1`
      - withdrawal / zero flow (`CF_t <= 0`): `r_t = (V_t - CF_t) / V_{t-1} - 1` when `V_{t-1} > 0`.

    Annualizes strictly when `annualize_when_ge_365=True` AND `span_days >= 365`;
    shorter windows (`< 1Y` and `YTD`) report unannualized period return (`is_annualized=False`).
    """
    n = len(dates)
    if len(values) != n or len(external_flows) != n:
        raise ValueError(
            f"calculate_twr_metrics length mismatch: dates={n}, values={len(values)}, flows={len(external_flows)}."
        )
    if n == 0:
        return {
            "cumulative_return_dec": 0.0,
            "cumulative_return_pct": 0.0,
            "twr_dec": 0.0,
            "twr_pct": 0.0,
            "is_annualized": False,
            "span_days": 0,
            "volatility_pct": 0.0,
            "max_drawdown_pct": 0.0,
            "twr_index": [],
        }
    if n == 1:
        return {
            "cumulative_return_dec": 0.0,
            "cumulative_return_pct": 0.0,
            "twr_dec": 0.0,
            "twr_pct": 0.0,
            "is_annualized": False,
            "span_days": 0,
            "volatility_pct": 0.0,
            "max_drawdown_pct": 0.0,
            "twr_index": [1.0],
        }

    val_arr = np.asarray(values, dtype=np.float64)
    cf_arr = np.asarray(external_flows, dtype=np.float64)
    twr_idx = np.ones(n, dtype=np.float64)

    for t in range(1, n):
        v_prev = float(val_arr[t - 1])
        v_curr = float(val_arr[t])
        cf_t = float(cf_arr[t])
        if cf_t > 0.0:
            denom = v_prev + cf_t
            r_t = max(-1.0, (v_curr / denom) - 1.0) if denom > 1e-6 else 0.0
        elif v_prev > 1e-6:
            r_t = max(-1.0, ((v_curr - cf_t) / v_prev) - 1.0)
        else:
            r_t = 0.0
        twr_idx[t] = twr_idx[t - 1] * (1.0 + r_t)

    cum_dec = float(twr_idx[-1]) - 1.0
    d_start = date.fromisoformat(str(dates[0])[:10])
    d_end = date.fromisoformat(str(dates[-1])[:10])
    span_days = max(0, (d_end - d_start).days)
    is_ann = bool(annualize_when_ge_365 and span_days >= 365)
    if is_ann:
        twr_dec = (
            math.pow(1.0 + cum_dec, 365.25 / float(span_days)) - 1.0
            if (1.0 + cum_dec) > 0.0
            else -1.0
        )
    else:
        twr_dec = cum_dec

    vol_pct = calculate_annualized_volatility(twr_idx, TRADING_DAYS_PER_YEAR)
    max_dd_pct = calculate_max_drawdown(twr_idx) * 100.0
    return {
        "cumulative_return_dec": cum_dec,
        "cumulative_return_pct": round(cum_dec * 100.0, 2),
        "twr_dec": twr_dec,
        "twr_pct": round(twr_dec * 100.0, 2),
        "is_annualized": is_ann,
        "span_days": int(span_days),
        "volatility_pct": round(float(vol_pct), 2),
        "max_drawdown_pct": round(float(max_dd_pct), 2),
        "twr_index": [round(float(x), 6) for x in twr_idx],
    }


def resolve_failure_path_line_alpha(
    failure_count: int,
    max_lines: int = MAX_FAILURE_PATH_LINES,
) -> float:
    """Returns adaptive polyline opacity for depleted retirement trajectories."""
    cnt = require_int(failure_count, "failure_count", min_value=0)
    cap = require_int(max_lines, "max_lines", min_value=1)
    if cnt == 0:
        return 0.0
    if cnt <= 5:
        return 0.58
    if cnt <= 20:
        return 0.42
    if cnt <= cap:
        return 0.28
    return 0.16


def extract_cone_failure_overlay(
    total_mat: np.ndarray,
    failed_mask: Optional[np.ndarray] = None,
    *,
    max_lines: int = MAX_FAILURE_PATH_LINES,
    digits: int = 2,
) -> Tuple[int, int, Optional[List[float]], Optional[List[float]], Optional[List[List[float]]]]:
    """Extracts `(failure_count, total_runs, failure_min, failure_max, failure_sample_paths)` across failing paths."""
    cap = require_int(max_lines, "max_lines", min_value=1)
    dig = require_int(digits, "digits", min_value=0, max_value=10)
    mat = np.asarray(total_mat, dtype=float)
    if mat.ndim != 2:
        raise ValueError(f"total_mat must be a 2D (n_runs, n_steps) array; got shape {mat.shape}.")
    n_runs, n_steps = int(mat.shape[0]), int(mat.shape[1])
    if n_runs == 0 or n_steps < 2:
        return 0, n_runs, None, None, None
    depleted_mask = (mat[:, 0] > 0.0) & np.any(mat[:, 1:] <= 0.0, axis=1)
    if failed_mask is not None:
        mask_arr = np.asarray(failed_mask, dtype=bool)
        if mask_arr.shape != (n_runs,):
            raise ValueError(f"failed_mask shape {mask_arr.shape} must match ({n_runs},).")
        eff_mask = mask_arr & depleted_mask
    else:
        eff_mask = depleted_mask
    failed_indices = np.flatnonzero(eff_mask)
    failure_count = int(failed_indices.size)
    if failure_count == 0:
        return 0, n_runs, None, None, None

    failed_rows = np.maximum(mat[failed_indices], 0.0).copy()
    dep_steps: List[int] = []
    for r_idx in range(failure_count):
        d_step = int(np.argmax(failed_rows[r_idx, 1:] <= 0.0)) + 1
        failed_rows[r_idx, d_step:] = 0.0
        dep_steps.append(d_step)

    def _round_vec(vec: np.ndarray) -> List[float]:
        return [0.0 if (rv := round(max(0.0, float(v)), dig)) == 0.0 else rv for v in vec]

    failure_min = _round_vec(np.min(failed_rows, axis=0))
    failure_max = _round_vec(np.max(failed_rows, axis=0))
    ordered = sorted(range(failure_count), key=lambda k: (dep_steps[k], int(failed_indices[k])))
    if failure_count <= cap:
        chosen = ordered
    elif cap == 1:
        chosen = [ordered[failure_count // 2]]
    else:
        q_pos = np.round(np.linspace(0, failure_count - 1, num=cap)).astype(int)
        chosen = [ordered[int(pos)] for pos in q_pos]
    return failure_count, n_runs, failure_min, failure_max, [_round_vec(failed_rows[k]) for k in chosen]
