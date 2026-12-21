"""
Safe Withdrawal Rate (SWR) Matrix Sweep, Variable Withdrawal Strategy, Portfolio Wealth SoR,
and Standard Retirement Trajectory calculators for Ebenezer Money.
"""

from dataclasses import dataclass
from typing import Any, Dict, List, Optional
import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from ebenezer.config import (
    CALC_DEFAULT_CHANGE_CAP_LOWER,
    CALC_DEFAULT_CHANGE_CAP_UPPER,
    CALC_DEFAULT_SWR_ADJUSTMENT,
    CALC_DEFAULT_WITHDRAWAL_FLOOR,
    DEFAULT_MC_SEED,
    DecumulationKeys,
)
from ebenezer.finance.core import simulate_balance_trajectory
from ebenezer.finance.decumulation_cone_engine import generate_lognormal_returns
from ebenezer.finance.dp_common import normalize_spending_policy


class VariableWithdrawalInput(BaseModel):
    """Input parameters for a single-path Safe Withdrawal Rate / Variable Withdrawal simulation."""

    initial_balance: float = Field(1000000.0, description="Starting portfolio balance")
    swr_annual: float = Field(0.04, description="Annual Safe Withdrawal Rate (decimal)")
    retirement_duration: int = Field(30, description="Duration of retirement in years")
    swr_adjustment_factor: float = Field(0.0, description="Factor to adjust SWR based on returns")
    minimum_withdrawal_amount: float = Field(0.0, description="Floor for withdrawals")
    withdrawal_rate_change_cap_upper: float = Field(0.05, description="Max increase in SWR per year")
    withdrawal_rate_change_cap_lower: float = Field(0.02, description="Max decrease in SWR per year")
    failure_percent_of_initial_balance: float = Field(0.05, description="Threshold for failure")
    annual_expense: float = Field(0.0, description="Annual expense ratio (decimal)")


@dataclass
class SwrRunResult:
    """Result of a single SWR simulation run."""

    success: bool
    balance_history: List[float]
    withdrawal_history: List[float]
    max_early_wr: float


def simulate_variable_withdrawal_strategy(
    returns_real: np.ndarray,
    params: VariableWithdrawalInput,
) -> SwrRunResult:
    """Simulates a single retirement period using `simulate_balance_trajectory`."""
    withdrawal_starting = params.initial_balance * params.swr_annual
    cap_upper = 1.0 + params.withdrawal_rate_change_cap_upper
    cap_lower = 1.0 - params.withdrawal_rate_change_cap_lower
    threshold = params.initial_balance * params.failure_percent_of_initial_balance

    balances_array, withdrawals_array, failure_idx = simulate_balance_trajectory(
        returns_real=returns_real,
        initial_balance=params.initial_balance,
        withdrawal_per_period=withdrawal_starting,
        expense_ratio_period=params.annual_expense,
        withdrawal_adjustment_factor=params.swr_adjustment_factor,
        minimum_withdrawal_period=params.minimum_withdrawal_amount,
        withdrawal_cap_upper=cap_upper,
        withdrawal_cap_lower=cap_lower,
        failure_threshold=threshold,
    )

    max_wr = 0.0
    for index in range(1, min(6, len(balances_array))):
        balance_at_index = balances_array[index]
        if balance_at_index > 0:
            proposed_max_wr = (params.initial_balance * params.swr_annual) / balance_at_index
            if proposed_max_wr > max_wr:
                max_wr = proposed_max_wr

    return SwrRunResult(
        success=(failure_idx is None),
        balance_history=balances_array.tolist(),
        withdrawal_history=withdrawals_array.tolist(),
        max_early_wr=max_wr * 100.0,
    )


class SwrMatrixInput(BaseModel):
    """Input parameters for an SWR × Retirement Duration survival matrix sweep."""

    initial_balance: float = Field(1000000.0, description="Starting portfolio balance")
    swr_min: float = Field(0.03, description="Minimum SWR to test (decimal)")
    swr_max: float = Field(0.08, description="Maximum SWR to test (decimal)")
    swr_steps: int = Field(25, description="Number of SWR steps in the sweep")

    duration_min: int = Field(10, description="Minimum retirement duration (years)")
    duration_max: int = Field(50, description="Maximum retirement duration (years)")
    duration_step: int = Field(1, description="Step size for duration years")

    real_return: float = Field(0.058, description="Expected annual real return (decimal)")
    stdev: float = Field(0.061, description="Annual return standard deviation (decimal)")
    runs: int = Field(5000, description="Number of Monte Carlo runs per grid cell")

    swr_adjustment_factor: float = Field(0.0, description="Adjustment factor for dynamic withdrawals")
    minimum_withdrawal_amount: float = Field(0.0, description="Floor for withdrawals")
    withdrawal_floor_pct: float = Field(
        0.0, description="Floor as decimal fraction [0, 1] of each row's initial withdrawal"
    )
    change_cap_upper: float = Field(0.05, description="Max annual increase (decimal)")
    change_cap_lower: float = Field(
        CALC_DEFAULT_CHANGE_CAP_LOWER / 100.0,
        description="Max annual decrease (decimal)",
    )
    failure_threshold_pct: float = Field(0.05, description="Threshold for failure")
    annual_expense: float = Field(0.0, description="Annual expense ratio (decimal)")
    seed: Optional[int] = Field(42, description="Deterministic RNG seed for lognormal return paths")


def simulate_swr_matrix_sweep(
    params: SwrMatrixInput,
    progress_callback: Optional[Any] = None,
) -> pd.DataFrame:
    """Executes a 2D matrix sweep of SWR vs. Retirement Duration using lognormal return paths."""
    swr_values = np.linspace(params.swr_min, params.swr_max, params.swr_steps, endpoint=True)
    durations = list(range(params.duration_min, params.duration_max + 1, params.duration_step))

    returns_by_duration: Dict[int, np.ndarray] = {
        duration: generate_lognormal_returns(
            cagr=params.real_return,
            volatility=max(0.0, float(params.stdev)),
            horizon_years=duration,
            runs=params.runs,
            seed=params.seed,
        )
        for duration in durations
    }

    results = []
    total_cells = len(swr_values) * len(durations)
    completed_cells = 0

    for swr_val in swr_values:
        row_min_withdrawal = max(
            params.minimum_withdrawal_amount,
            params.initial_balance * float(swr_val) * max(0.0, float(params.withdrawal_floor_pct)),
        )
        for duration in durations:
            if progress_callback:
                progress_callback(int((completed_cells / total_cells) * 100))

            success_count = 0
            run_params = VariableWithdrawalInput(
                initial_balance=params.initial_balance,
                swr_annual=float(swr_val),
                retirement_duration=duration,
                swr_adjustment_factor=params.swr_adjustment_factor,
                minimum_withdrawal_amount=row_min_withdrawal,
                withdrawal_rate_change_cap_upper=params.change_cap_upper,
                withdrawal_rate_change_cap_lower=params.change_cap_lower,
                failure_percent_of_initial_balance=params.failure_threshold_pct,
                annual_expense=params.annual_expense,
            )

            returns_mat = returns_by_duration[duration]
            for run_idx in range(params.runs):
                if simulate_variable_withdrawal_strategy(returns_mat[run_idx], run_params).success:
                    success_count += 1

            results.append(
                {
                    "swr": float(swr_val),
                    "retirement_duration": duration,
                    "success_rate": success_count / params.runs,
                }
            )
            completed_cells += 1

    return pd.DataFrame(results)


def format_swr_matrix_rows(
    swr_df: pd.DataFrame,
    basis_wealth: float,
) -> List[Dict[str, Any]]:
    """Serializes a `simulate_swr_matrix_sweep` DataFrame into UI row dictionaries."""
    rows: List[Dict[str, Any]] = []
    for swr_val, grp in swr_df.groupby("swr", sort=True):
        by_dur = {
            str(int(row["retirement_duration"])): round(float(row["success_rate"]) * 100.0, 1)
            for _, row in grp.iterrows()
        }
        rows.append(
            {
                "swr_pct": round(float(swr_val) * 100.0, 2),
                "annual_spending_supported": round(float(basis_wealth) * float(swr_val), 2),
                "survival_by_duration": by_dur,
            }
        )
    return rows


def build_dual_policy_swr_matrix_payload(
    *,
    basis_wealth: float,
    real_return: float,
    volatility: float,
    runs: int,
    duration_min: int,
    duration_max: int,
    duration_step: int,
    spending_policy: str = "fixed",
    swr_adjustment: float = CALC_DEFAULT_SWR_ADJUSTMENT,
    change_cap_upper: float = CALC_DEFAULT_CHANGE_CAP_UPPER,
    change_cap_lower: float = CALC_DEFAULT_CHANGE_CAP_LOWER,
    withdrawal_floor: float = CALC_DEFAULT_WITHDRAWAL_FLOOR,
    swr_min: float = 0.030,
    swr_max: float = 0.055,
    swr_steps: int = 6,
    failure_threshold_pct: float = 0.01,
    seed: Optional[int] = DEFAULT_MC_SEED,
    include_return_assumptions: bool = False,
) -> Dict[str, Any]:
    """
    Canonical Fixed + Dynamic SWR × Horizon survival matrix orchestrator and payload builder
    shared across `lifecycle.py` and `time_to_fi_engine.py` (`DRY-08`).
    """
    basis = max(0.0, float(basis_wealth))
    eff_policy = normalize_spending_policy(spending_policy)
    swr_adj_clean = max(0.0, float(swr_adjustment))
    cap_up_clean = max(0.0, float(change_cap_upper))
    cap_down_clean = max(0.0, float(change_cap_lower))
    w_floor_clean = max(0.0, min(100.0, float(withdrawal_floor)))
    r_dec = max(-0.50, float(real_return))
    v_dec = max(0.0, float(volatility))
    runs_eff = max(10, int(runs))
    guardrail_params_dict = {
        "swr_adjustment_pct": round(swr_adj_clean, 2),
        "change_cap_upper_pct": round(cap_up_clean, 2),
        "change_cap_lower_pct": round(cap_down_clean, 2),
        "withdrawal_floor_pct": round(w_floor_clean, 2),
    }

    if basis <= 0.0:
        durations_sorted = list(range(int(duration_min), int(duration_max) + 1, int(duration_step)))
        fixed_rows: List[Dict[str, Any]] = []
        dynamic_rows: List[Dict[str, Any]] = []
        swr_rows: List[Dict[str, Any]] = []
        is_unfunded = True
    else:
        is_unfunded = False
        fixed_df = simulate_swr_matrix_sweep(
            SwrMatrixInput(
                initial_balance=basis,
                swr_min=swr_min,
                swr_max=swr_max,
                swr_steps=swr_steps,
                duration_min=duration_min,
                duration_max=duration_max,
                duration_step=duration_step,
                real_return=r_dec,
                stdev=v_dec,
                runs=runs_eff,
                swr_adjustment_factor=0.0,
                minimum_withdrawal_amount=0.0,
                withdrawal_floor_pct=0.0,
                failure_threshold_pct=failure_threshold_pct,
                seed=seed,
            )
        )
        durations_sorted = sorted({int(d) for d in fixed_df["retirement_duration"].tolist()})
        fixed_rows = format_swr_matrix_rows(fixed_df, basis)
        if swr_adj_clean <= 0.0:
            dynamic_rows = [
                {**r, "survival_by_duration": dict(r["survival_by_duration"])}
                for r in fixed_rows
            ]
        else:
            dynamic_df = simulate_swr_matrix_sweep(
                SwrMatrixInput(
                    initial_balance=basis,
                    swr_min=swr_min,
                    swr_max=swr_max,
                    swr_steps=swr_steps,
                    duration_min=duration_min,
                    duration_max=duration_max,
                    duration_step=duration_step,
                    real_return=r_dec,
                    stdev=v_dec,
                    runs=runs_eff,
                    swr_adjustment_factor=swr_adj_clean / 100.0,
                    minimum_withdrawal_amount=0.0,
                    withdrawal_floor_pct=w_floor_clean / 100.0,
                    change_cap_upper=cap_up_clean / 100.0,
                    change_cap_lower=cap_down_clean / 100.0,
                    failure_threshold_pct=failure_threshold_pct,
                    seed=seed,
                )
            )
            dynamic_rows = format_swr_matrix_rows(dynamic_df, basis)
        swr_rows = (
            dynamic_rows
            if eff_policy == DecumulationKeys.SPENDING_POLICY_DYNAMIC
            else fixed_rows
        )

    payload: Dict[str, Any] = {
        "is_unfunded": is_unfunded,
        "basis_wealth": 0.0 if is_unfunded else round(basis, 2),
        "durations": durations_sorted,
        "spending_policy": eff_policy,
        "rows": swr_rows,
        "fixed_rows": fixed_rows,
        "dynamic_rows": dynamic_rows,
        "guardrail_params": guardrail_params_dict,
    }
    if include_return_assumptions:
        payload["assumed_real_return_pct"] = round(r_dec * 100.0, 2)
        payload["assumed_volatility_pct"] = round(v_dec * 100.0, 2)
    return payload


class PortfolioWealthInput(BaseModel):
    """Input parameters for a Portfolio Wealth Sequence-of-Returns simulation."""

    initial_balance: float = Field(1000000.0, description="Starting portfolio balance")
    swr_annual: float = Field(0.0, description="Annual Safe Withdrawal Rate (decimal)")
    annual_savings: float = Field(0.0, description="Annual savings contribution")
    annual_savings_schedule: Optional[List[float]] = Field(
        default=None,
        description="Optional per-year real savings contribution vector",
    )
    annual_savings_growth: float = Field(0.0, description="Annual growth rate of savings")
    annual_expense: float = Field(0.0, description="Annual percentage expense ratio (decimal)")
    runs: int = Field(500, description="Number of Monte Carlo simulation runs")
    retirement_years: int = Field(30, description="Duration of simulation in years")


class WealthSimulationResult(BaseModel):
    """Results of a Portfolio Wealth Monte Carlo simulation."""

    all_trajectories: List[List[float]]
    min_trajectory: List[float]
    max_trajectory: List[float]
    median_final_balance: float
    success_rate: float


def simulate_portfolio_wealth_sor(
    real_returns_list: List[np.ndarray],
    params: PortfolioWealthInput,
) -> WealthSimulationResult:
    """Executes a Monte Carlo Sequence-of-Returns simulation across supplied return paths."""
    all_trajectories: List[List[float]] = []
    runs = len(real_returns_list)
    min_trajectory: Optional[List[float]] = None
    max_trajectory: Optional[List[float]] = None
    worst_case_failure_offset = 0
    success_count = 0
    final_balances: List[float] = []
    withdrawal_starting = params.initial_balance * params.swr_annual

    for run_idx in range(runs):
        returns = real_returns_list[run_idx]
        balances, _, failure_idx = simulate_balance_trajectory(
            returns_real=returns,
            initial_balance=params.initial_balance,
            withdrawal_per_period=withdrawal_starting,
            savings_per_period=(
                params.annual_savings_schedule
                if params.annual_savings_schedule is not None
                else params.annual_savings
            ),
            savings_growth_period=params.annual_savings_growth,
            expense_ratio_period=params.annual_expense,
        )
        balances_list = balances.tolist()
        all_trajectories.append(balances_list)
        final_balance = balances_list[-1]
        final_balances.append(final_balance)

        if failure_idx is None:
            success_count += 1

        current_failure_offset = (len(returns) - failure_idx) if failure_idx is not None else 0
        if min_trajectory is None or max_trajectory is None:
            min_trajectory = balances_list
            max_trajectory = balances_list
            worst_case_failure_offset = current_failure_offset
            continue

        if current_failure_offset > worst_case_failure_offset:
            min_trajectory = balances_list
            worst_case_failure_offset = current_failure_offset
        elif current_failure_offset == worst_case_failure_offset and final_balance < min_trajectory[-1]:
            min_trajectory = balances_list

        if final_balance > max_trajectory[-1]:
            max_trajectory = balances_list

    return WealthSimulationResult(
        all_trajectories=all_trajectories,
        min_trajectory=min_trajectory or [],
        max_trajectory=max_trajectory or [],
        median_final_balance=float(np.median(final_balances)) if final_balances else 0.0,
        success_rate=success_count / runs if runs > 0 else 0.0,
    )
