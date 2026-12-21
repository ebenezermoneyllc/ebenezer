"""
Centralized retirement withdrawal and survival-heatmap sweep helpers
for Ebenezer Money empirical guides and projections.

Delegates calculations directly to `ebenezer.finance.historical_swr`
and `ebenezer.finance.swr_matrix_sweep`.
"""

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from ebenezer.finance.decumulation_cone_engine import generate_lognormal_returns
from ebenezer.finance.historical_swr import (
    WITHDRAWAL_MODE_ANNUAL_CPI_STEP,
    run_swr_simulation,
)
from ebenezer.finance.swr_matrix_sweep import (
    PortfolioWealthInput,
    simulate_portfolio_wealth_sor,
)

DEFAULT_HEATMAP_SWR_RANGE: np.ndarray = np.arange(3.0, 8.25, 0.25)
DEFAULT_HEATMAP_DURATIONS: np.ndarray = np.arange(10, 52, 2)


def _sample_lognormal_paths(
    rng: np.random.Generator,
    cagr_pct: float,
    stdev_pct: float,
    horizon_years: int,
    runs: int,
) -> List[np.ndarray]:
    """Samples `runs` annual lognormal return paths via canonical `generate_lognormal_returns` (`DRY-07`)."""
    mat = generate_lognormal_returns(
        cagr=float(cagr_pct) / 100.0,
        volatility=float(stdev_pct) / 100.0,
        horizon_years=horizon_years,
        runs=runs,
        seed=rng,
    )
    return [mat[i] for i in range(mat.shape[0])]


def run_historical_decumulation_sweep(
    df_m: pd.DataFrame,
    swr_annual_pct: float,
    duration_years: int,
    stock_weight: float = 1.0,
    start_year: int = 1928,
    dataset_end_year: Optional[int] = None,
    *,
    stock_col: str = "stock_factor",
    bond_col: str = "bond_factor",
) -> Tuple[Dict[str, bool], Dict[str, List[float]]]:
    """
    Executes a rolling historical SWR cohort sweep over `duration_years` and `swr_annual_pct`.

    Returns `(results_by_cohort, trajectories_by_cohort)` keyed by `'YYYY-MM'`.
    """
    if df_m is None or df_m.empty:
        raise ValueError("df_m must be a non-empty DataFrame.")
    if duration_years < 1:
        raise ValueError(f"duration_years must be at least 1, got {duration_years}.")
    if not (0.0 <= stock_weight <= 1.0):
        raise ValueError(f"stock_weight must be between 0.0 and 1.0, got {stock_weight}.")
    if swr_annual_pct < 0.0:
        raise ValueError(f"swr_annual_pct must be non-negative, got {swr_annual_pct}.")
    if stock_col not in df_m.columns:
        raise ValueError(f"Required column {stock_col!r} missing from df_m.")
    if stock_weight != 1.0 and bond_col not in df_m.columns:
        raise ValueError(f"{bond_col!r} column is required when stock_weight != 1.0.")

    resolved_end_year = (
        int(dataset_end_year)
        if dataset_end_year is not None
        else int(pd.to_datetime(df_m["date"]).dt.year.max())
    )
    last_valid_start_year = resolved_end_year - duration_years
    if last_valid_start_year < start_year:
        return {}, {}

    results: Dict[str, bool] = {}
    trajectories: Dict[str, List[float]] = {}
    m_starting = pd.date_range(
        start=f"{start_year}-01-01",
        end=f"{last_valid_start_year}-12-01",
        freq="MS",
    )

    for s_date in m_starting:
        key = s_date.strftime("%Y-%m")
        end_date = s_date + pd.DateOffset(years=duration_years) - pd.DateOffset(days=1)
        succeeded, wealth_series = run_swr_simulation(
            df_monthly=df_m,
            stock_col=stock_col,
            bond_col=None if stock_weight == 1.0 else bond_col,
            weight_stock=stock_weight,
            weight_bond=1.0 - stock_weight,
            start_date=s_date,
            end_date=end_date,
            swr=swr_annual_pct,
            return_real=True,
            exit_on_fail=False,
            min_months=duration_years * 12,
            withdrawal_mode=WITHDRAWAL_MODE_ANNUAL_CPI_STEP,
        )
        if len(wealth_series) > 0:
            results[key] = succeeded
            trajectories[key] = wealth_series.tolist()

    return results, trajectories


def run_heatmap_sweep(
    swr_rate: float,
    real_return_range: np.ndarray,
    stdev_range: np.ndarray,
    retirement_years: int = 30,
    num_simulations: int = 500,
    initial_balance: float = 1_000_000.0,
    seed: int = 0,
) -> pd.DataFrame:
    """
    Executes a 2D Monte Carlo survival sweep across real return (%) and volatility (%)
    holding retirement duration and SWR constant.
    """
    if retirement_years < 1 or num_simulations < 1 or initial_balance <= 0.0:
        raise ValueError("retirement_years >= 1, num_simulations >= 1, and initial_balance > 0 are required.")
    if swr_rate < 0.0:
        raise ValueError(f"swr_rate must be non-negative, got {swr_rate}.")

    swr_decimal = swr_rate / 100.0 if swr_rate > 1.0 else swr_rate
    swr_pct_display = swr_rate * 100.0 if swr_rate <= 1.0 else swr_rate

    rng = np.random.default_rng(seed)
    records: List[Dict[str, Any]] = []

    for r_stdev in stdev_range:
        for r_mean in real_return_range:
            real_returns_list = _sample_lognormal_paths(
                rng, float(r_mean), float(r_stdev), retirement_years, num_simulations
            )
            calc_input = PortfolioWealthInput(
                initial_balance=initial_balance,
                swr_annual=swr_decimal,
                runs=num_simulations,
                retirement_years=retirement_years,
            )
            res = simulate_portfolio_wealth_sor(real_returns_list, calc_input)
            records.append(
                {
                    "swr": float(swr_pct_display),
                    "retirement_duration": int(retirement_years),
                    "return": float(r_mean),
                    "stdev": float(r_stdev),
                    "success_rate": float(res.success_rate) * 100.0,
                }
            )

    return pd.DataFrame(records)


def run_mc_decumulation_sweep(
    swr_annual_pct: float = 4.5,
    retirement_years: int = 30,
    mean_return_pct: float = 5.8,
    stdev_return_pct: float = 6.1,
    runs: int = 500,
    initial_balance: float = 1_000_000.0,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Executes a parametric Monte Carlo withdrawal sweep via `simulate_portfolio_wealth_sor`.

    Returns `(trajectories, final_balances)` with shapes `[runs, retirement_years + 1]` and `[runs]`.
    """
    if retirement_years < 1 or runs < 1 or initial_balance <= 0.0:
        raise ValueError("retirement_years >= 1, runs >= 1, and initial_balance > 0 are required.")
    if swr_annual_pct < 0.0:
        raise ValueError(f"swr_annual_pct must be non-negative, got {swr_annual_pct}.")
    if stdev_return_pct < 0.0:
        raise ValueError(f"stdev_return_pct must be non-negative, got {stdev_return_pct}.")

    rng = np.random.default_rng(seed)
    real_returns_list = _sample_lognormal_paths(
        rng, mean_return_pct, stdev_return_pct, retirement_years, runs
    )
    calc_input = PortfolioWealthInput(
        initial_balance=initial_balance,
        swr_annual=swr_annual_pct / 100.0,
        runs=runs,
        retirement_years=retirement_years,
    )
    res = simulate_portfolio_wealth_sor(real_returns_list, calc_input)
    trajectories = np.asarray(res.all_trajectories, dtype=np.float64)
    final_balances = trajectories[:, -1]
    return trajectories, final_balances


def run_duration_vs_swr_heatmap_sweep(
    swr_range: np.ndarray = DEFAULT_HEATMAP_SWR_RANGE,
    durations: np.ndarray = DEFAULT_HEATMAP_DURATIONS,
    mean_real_return_pct: float = 5.8,
    stdev_return_pct: float = 9.0,
    runs: int = 5000,
    initial_balance: float = 1_000_000.0,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Executes a 2D Monte Carlo survival sweep across retirement duration and SWR (%)
    holding real return and volatility constant.
    """
    if runs < 1 or initial_balance <= 0.0:
        raise ValueError("runs >= 1 and initial_balance > 0 are required.")
    if stdev_return_pct < 0.0:
        raise ValueError(f"stdev_return_pct must be non-negative, got {stdev_return_pct}.")

    rng = np.random.default_rng(seed)
    records: List[Dict[str, Any]] = []

    for dur in durations:
        dur_int = int(dur)
        if dur_int < 1:
            raise ValueError(f"Duration must be >= 1, got {dur_int}.")
        for swr_val in swr_range:
            swr_float = float(swr_val)
            if swr_float < 0.0:
                raise ValueError(f"SWR (%) must be non-negative, got {swr_float}.")
            real_returns_list = _sample_lognormal_paths(
                rng, mean_real_return_pct, stdev_return_pct, dur_int, runs
            )
            calc_input = PortfolioWealthInput(
                initial_balance=initial_balance,
                swr_annual=swr_float / 100.0,
                runs=runs,
                retirement_years=dur_int,
            )
            res = simulate_portfolio_wealth_sor(real_returns_list, calc_input)
            records.append(
                {
                    "swr": swr_float,
                    "retirement_duration": dur_int,
                    "success_rate": float(res.success_rate) * 100.0,
                }
            )

    return pd.DataFrame(records)
