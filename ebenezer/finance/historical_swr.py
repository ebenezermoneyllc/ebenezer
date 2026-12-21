"""
Historical Safe Withdrawal Rate (SWR) and empirical daily retirement withdrawal
simulation engine for Ebenezer Money.
"""

import math
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd

from ebenezer.config import MAX_CPI_FORWARD_STALENESS_DAYS

WITHDRAWAL_MODE_CONTINUOUS_REAL: str = "CONTINUOUS_REAL"
WITHDRAWAL_MODE_ANNUAL_CPI_STEP: str = "ANNUAL_CPI_STEP"
VALID_WITHDRAWAL_MODES = frozenset(
    {WITHDRAWAL_MODE_CONTINUOUS_REAL, WITHDRAWAL_MODE_ANNUAL_CPI_STEP}
)


def _check_failure(
    current_principal_real: float,
    initial_principal: float,
    retirement_years_remaining: float,
    use_capital_floor: bool = False,
    total_horizon_years: float = 30.0,
    floor_rate: float = 0.60,
) -> bool:
    """
    Evaluates whether real portfolio principal has breached the horizon-scaled capital floor:
        threshold = initial_principal × max(0.05, floor_rate × (years_remaining ÷ total_horizon))
    When `use_capital_floor` is False, failure is defined strictly by portfolio depletion (`≤ 0`).
    """
    if not use_capital_floor:
        return False
    if total_horizon_years <= 0:
        return False
    frac = max(0.05, floor_rate * (retirement_years_remaining / total_horizon_years))
    threshold_real = initial_principal * frac
    return current_principal_real < threshold_real


def run_swr_simulation(
    df_monthly: pd.DataFrame,
    stock_col: str,
    bond_col: Optional[str] = None,
    weight_stock: float = 1.0,
    weight_bond: float = 0.0,
    start_date: Optional[pd.Timestamp] = None,
    end_date: Optional[pd.Timestamp] = None,
    swr: float = 4.0,
    return_real: bool = False,
    exit_on_fail: bool = True,
    min_months: int = 360,
    use_capital_floor: bool = False,
    floor_rate: float = 0.60,
    withdrawal_mode: str = WITHDRAWAL_MODE_CONTINUOUS_REAL,
) -> Tuple[bool, pd.Series]:
    """
    Runs a historical monthly retirement withdrawal simulation over `[start_date, end_date]`.

    Supports:
    - `CONTINUOUS_REAL`: Constant real monthly withdrawal compounded by `(1 + swr/100)^(1/12) - 1`.
    - `ANNUAL_CPI_STEP`: Annual rebalancing and annual CPI step-up adjustments (Bengen convention).
    """
    if withdrawal_mode not in VALID_WITHDRAWAL_MODES:
        raise ValueError(
            f"Invalid withdrawal_mode {withdrawal_mode!r}. Expected one of {sorted(VALID_WITHDRAWAL_MODES)}."
        )
    if swr < 0.0:
        raise ValueError(f"swr must be non-negative, got {swr}.")
    if min_months < 1:
        raise ValueError(f"min_months must be at least 1, got {min_months}.")
    if df_monthly is None or df_monthly.empty:
        return False, pd.Series(dtype=np.float64)
    for req_col in ("date", "cpi", stock_col):
        if req_col not in df_monthly.columns:
            raise ValueError(f"Required column {req_col!r} missing from df_monthly.")
    if bond_col is not None and bond_col not in df_monthly.columns:
        raise ValueError(f"Requested bond_col {bond_col!r} missing from df_monthly.")

    if start_date is None:
        start_date = df_monthly["date"].min()
    if end_date is None:
        end_date = df_monthly["date"].max()

    mask = (df_monthly["date"] >= start_date) & (df_monthly["date"] <= end_date)
    slice_m = df_monthly[mask].copy()
    n_months = len(slice_m)

    if n_months < min_months:
        return False, pd.Series(dtype=np.float64)

    wealth = 1_000_000.0
    initial_wealth = wealth
    wealth_history: List[float] = []
    cpi_vals = slice_m["cpi"].values.astype(float)
    cpi_start = float(cpi_vals[0])
    if cpi_start <= 0.0 or np.any(cpi_vals <= 0.0) or np.any(np.isnan(cpi_vals)):
        raise ValueError("CPI observations must be strictly positive and finite.")

    s_factors = slice_m[stock_col].values.astype(float)
    b_factors = slice_m[bond_col].values.astype(float) if bond_col is not None else np.ones(n_months, dtype=float)

    if withdrawal_mode == WITHDRAWAL_MODE_CONTINUOUS_REAL:
        swr_monthly = math.pow(1.0 + (swr / 100.0), 1.0 / 12.0) - 1.0
        monthly_real_withdrawal = initial_wealth * swr_monthly
        real_wealth = initial_wealth
        ever_failed = False

        for i in range(n_months):
            s_ret = s_factors[i] - 1.0
            b_ret = b_factors[i] - 1.0
            nom_ret = weight_stock * s_ret + weight_bond * b_ret
            cpi_ret = (cpi_vals[i] / cpi_vals[i - 1] - 1.0) if i > 0 else 0.0
            real_ret = (1.0 + nom_ret) / (1.0 + cpi_ret) - 1.0

            real_wealth = real_wealth * (1.0 + real_ret) - monthly_real_withdrawal

            if real_wealth <= 0.0:
                ever_failed = True
                real_wealth = 0.0
                wealth_history.append(0.0)
                if exit_on_fail:
                    return False, pd.Series(wealth_history, dtype=np.float64)
            else:
                years_remaining = (n_months - i) / 12.0
                total_horizon_years = n_months / 12.0
                if _check_failure(
                    real_wealth,
                    initial_wealth,
                    years_remaining,
                    use_capital_floor,
                    total_horizon_years,
                    floor_rate,
                ):
                    ever_failed = True
                    wealth_history.append(real_wealth)
                    if exit_on_fail:
                        return False, pd.Series(wealth_history, dtype=np.float64)
                else:
                    wealth_history.append(real_wealth)

        return not ever_failed, pd.Series(wealth_history, dtype=np.float64)

    # Mode 2: ANNUAL_CPI_STEP (annual rebalancing + annual CPI step-up)
    w_stock = wealth * weight_stock
    w_bond = wealth * weight_bond
    current_annual_withdrawal = initial_wealth * (swr / 100.0)
    ever_failed = False

    for i in range(n_months):
        if i > 0 and i % 12 == 0:
            total_w = w_stock + w_bond
            w_stock = total_w * weight_stock
            w_bond = total_w * weight_bond
            cpi_factor = cpi_vals[i] / cpi_start
            current_annual_withdrawal = (initial_wealth * (swr / 100.0)) * cpi_factor

        withdrawal = current_annual_withdrawal / 12.0
        total_w = w_stock + w_bond

        if total_w <= 0.0:
            ever_failed = True
            wealth_history.append(0.0)
            if exit_on_fail:
                return False, pd.Series(wealth_history, dtype=np.float64)
            w_stock = 0.0
            w_bond = 0.0
            total_w = 0.0
        else:
            w_stock -= withdrawal * (w_stock / total_w)
            w_bond -= withdrawal * (w_bond / total_w)
            w_stock = max(0.0, w_stock)
            w_bond = max(0.0, w_bond)
            total_w = w_stock + w_bond

        real_wealth = total_w * (cpi_start / cpi_vals[i])
        years_remaining = (n_months - i) / 12.0
        total_horizon_years = n_months / 12.0
        if _check_failure(
            real_wealth,
            initial_wealth,
            years_remaining,
            use_capital_floor,
            total_horizon_years,
            floor_rate,
        ):
            ever_failed = True
            if exit_on_fail:
                val = real_wealth if return_real else total_w
                wealth_history.append(val)
                return False, pd.Series(wealth_history, dtype=np.float64)

        if total_w <= 0.0:
            ever_failed = True
            if exit_on_fail:
                return False, pd.Series(wealth_history, dtype=np.float64)

        w_stock *= s_factors[i]
        if bond_col is not None:
            w_bond *= b_factors[i]

        total_w = w_stock + w_bond
        real_wealth_after = total_w * (cpi_start / cpi_vals[i])
        val = real_wealth_after if return_real else total_w
        wealth_history.append(val)

    real_wealth_final = (w_stock + w_bond) * (cpi_start / cpi_vals[-1])
    if _check_failure(real_wealth_final, initial_wealth, 0.0, use_capital_floor, n_months / 12.0, floor_rate):
        ever_failed = True

    return not ever_failed, pd.Series(wealth_history, dtype=np.float64)


def find_max_swr(
    df_monthly: pd.DataFrame,
    stock_col: str,
    bond_col: Optional[str] = None,
    weight_stock: float = 1.0,
    weight_bond: float = 0.0,
    start_date: Optional[pd.Timestamp] = None,
    end_date: Optional[pd.Timestamp] = None,
    partial: bool = False,
    step: float = 0.1,
    min_months: int = 360,
    use_capital_floor: bool = False,
    min_swr: float = 0.5,
    max_swr_limit: float = 10.0,
    withdrawal_mode: str = WITHDRAWAL_MODE_CONTINUOUS_REAL,
) -> float:
    """Sweeps withdrawal rates from `min_swr` up to `max_swr_limit` to find maximum sustainable SWR."""
    if step <= 0.0:
        raise ValueError(f"step must be positive, got {step}.")
    if min_swr < 0.0 or max_swr_limit <= min_swr:
        raise ValueError(f"Invalid SWR search bounds: min_swr={min_swr}, max_swr_limit={max_swr_limit}.")

    calc_min_months = 1 if partial else min_months
    max_swr = 0.0
    for swr in np.arange(min_swr, max_swr_limit, step):
        swr_r = round(float(swr), 2)
        succeeded, _ = run_swr_simulation(
            df_monthly=df_monthly,
            stock_col=stock_col,
            bond_col=bond_col,
            weight_stock=weight_stock,
            weight_bond=weight_bond,
            start_date=start_date,
            end_date=end_date,
            swr=swr_r,
            min_months=calc_min_months,
            use_capital_floor=use_capital_floor,
            withdrawal_mode=withdrawal_mode,
        )
        if succeeded:
            max_swr = swr_r
        else:
            break
    return max_swr


def simulate_empirical_decumulation(
    dates: List[str],
    equity_tf: List[float],
    equity_bh: List[float],
    start_date: str,
    initial_balance: float = 1_000_000.0,
    initial_annual_withdrawal: float = 40_000.0,
    df_cpi: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """
    Simulates daily empirical retirement withdrawals comparing an active trend-following
    equity curve (`equity_tf`) against Buy & Hold (`equity_bh`) with backward as-of CPI indexing
    (zero look-ahead bias).
    """
    if not dates or len(dates) != len(equity_tf) or len(dates) != len(equity_bh):
        raise ValueError(
            "dates, equity_tf, and equity_bh must be non-empty sequences of identical length."
        )
    if initial_balance <= 0.0:
        raise ValueError(f"initial_balance must be positive, got {initial_balance}.")
    if initial_annual_withdrawal < 0.0:
        raise ValueError(
            f"initial_annual_withdrawal must be non-negative, got {initial_annual_withdrawal}."
        )

    df = (
        pd.DataFrame(
            {
                "date": pd.to_datetime(dates).tz_localize(None),
                "date_str": [str(d)[:10] for d in dates],
                "eq_tf": np.asarray(equity_tf, dtype=np.float64),
                "eq_bh": np.asarray(equity_bh, dtype=np.float64),
            }
        )
        .sort_values("date")
        .reset_index(drop=True)
    )

    df = df.loc[df["date"] >= pd.to_datetime(start_date)].copy().reset_index(drop=True)
    if df.empty:
        raise ValueError(f"No empirical equity observations on or after start_date={start_date!r}.")
    if (
        df["eq_tf"].isna().any()
        or df["eq_bh"].isna().any()
        or not np.all(np.isfinite(df["eq_tf"].values))
        or not np.all(np.isfinite(df["eq_bh"].values))
        or np.any(df["eq_tf"].values <= 0.0)
        or np.any(df["eq_bh"].values <= 0.0)
    ):
        raise ValueError("Empirical equity curves must be strictly positive and finite.")

    df["ret_tf"] = df["eq_tf"].pct_change().fillna(0.0)
    df["ret_bh"] = df["eq_bh"].pct_change().fillna(0.0)

    cummax_tf = np.maximum.accumulate(df["eq_tf"])
    df["dd_tf"] = (df["eq_tf"] - cummax_tf) / cummax_tf * 100.0

    cummax_bh = np.maximum.accumulate(df["eq_bh"])
    df["dd_bh"] = (df["eq_bh"] - cummax_bh) / cummax_bh * 100.0

    if df_cpi is not None:
        if df_cpi.empty:
            raise RuntimeError("CPI dataset is empty in simulate_empirical_decumulation.")
        val_col = "cpi" if "cpi" in df_cpi.columns else ("value" if "value" in df_cpi.columns else None)
        if not val_col:
            raise ValueError(f"df_cpi must contain 'cpi' or 'value' column. Found: {list(df_cpi.columns)}")

        cpi_date_series = pd.to_datetime(df_cpi["date"]).dt.tz_localize(None)
        cpi_val_series = pd.to_numeric(df_cpi[val_col], errors="coerce")
        valid_mask = (~cpi_date_series.isna()) & (~cpi_val_series.isna())
        if not np.any(valid_mask):
            raise RuntimeError("CPI dataset contains no valid observations.")

        cpi_date_arr = cpi_date_series[valid_mask].values.astype("datetime64[ns]")
        cpi_val_arr = cpi_val_series[valid_mask].values.astype(float)
        cpi_sort_idx = np.argsort(cpi_date_arr)
        cpi_dates_arr = cpi_date_arr[cpi_sort_idx]
        cpi_vals_arr = cpi_val_arr[cpi_sort_idx]

        sim_dates_arr = df["date"].values.astype("datetime64[ns]")

        min_sim_date = sim_dates_arr[0]
        min_cpi_date = cpi_dates_arr[0]
        if min_sim_date < min_cpi_date:
            raise ValueError(
                f"Simulation history starts at {pd.to_datetime(min_sim_date).strftime('%Y-%m-%d')}, "
                f"which precedes earliest available CPI observation at "
                f"{pd.to_datetime(min_cpi_date).strftime('%Y-%m-%d')}."
            )

        max_sim_date = sim_dates_arr[-1]
        max_cpi_date = cpi_dates_arr[-1]
        days_forward = (max_sim_date - max_cpi_date) / np.timedelta64(1, "D")
        if days_forward > MAX_CPI_FORWARD_STALENESS_DAYS:
            raise ValueError(
                f"Latest simulation date {pd.to_datetime(max_sim_date).strftime('%Y-%m-%d')} "
                f"exceeds latest available CPI observation {pd.to_datetime(max_cpi_date).strftime('%Y-%m-%d')} "
                f"by {int(days_forward)} days (maximum allowed forward staleness: {MAX_CPI_FORWARD_STALENESS_DAYS} days)."
            )

        asof_idx = np.searchsorted(cpi_dates_arr, sim_dates_arr, side="right") - 1
        if np.any(asof_idx < 0):
            raise ValueError("One or more simulation dates precede the earliest CPI date.")

        asof_idx = np.minimum(asof_idx, len(cpi_dates_arr) - 1)
        df["cpi"] = cpi_vals_arr[asof_idx]
        cpi_start = float(df["cpi"].iloc[0])
        if cpi_start <= 0.0 or np.isnan(cpi_start):
            raise RuntimeError(f"Base CPI level at start date is non-positive or unaligned: cpi_start={cpi_start}")
    else:
        df["cpi"] = 1.0
        cpi_start = 1.0

    bal_tf = initial_balance
    bal_bh = initial_balance
    bals_tf: List[float] = []
    bals_bh: List[float] = []

    curr_year = -1
    ann_spend = initial_annual_withdrawal

    for dt_val, cpi_val, ret_tf_val, ret_bh_val in zip(
        df["date"], df["cpi"], df["ret_tf"], df["ret_bh"]
    ):
        yr = dt_val.year
        if yr != curr_year:
            curr_year = yr
            cpi_factor = (float(cpi_val) / cpi_start) if df_cpi is not None else 1.0
            ann_spend = initial_annual_withdrawal * cpi_factor

        daily_spend = ann_spend / 252.0
        bal_tf = max(0.0, bal_tf * (1.0 + float(ret_tf_val)) - daily_spend)
        bal_bh = max(0.0, bal_bh * (1.0 + float(ret_bh_val)) - daily_spend)

        bals_tf.append(bal_tf)
        bals_bh.append(bal_bh)

    df["bal_tf"] = bals_tf
    df["bal_bh"] = bals_bh
    return df
