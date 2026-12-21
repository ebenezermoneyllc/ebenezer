"""
Sequence-of-Returns (SOR) Monte Carlo path engine for Ebenezer Money.
"""

from typing import List, Optional, Sequence, Tuple
import numpy as np
import pandas as pd

from ebenezer.config import SURVIVAL_FLOOR_DOLLARS
from ebenezer.finance.decumulation_cone_engine import generate_lognormal_returns
from ebenezer.finance.decumulation_models import validate_guardrail_params
from ebenezer.finance.tax_engine import compute_real_pension_at_age


def simulate_monte_carlo_paths(
    initial_balance: float,
    real_return: float,
    stdev: float,
    duration: int,
    runs: int,
    mode: str,
    annual_savings: float = 0.0,
    savings_growth: float = 0.0,
    annual_expense: float = 0.0,
    swr: float = 0.0,
    target_fi: Optional[float] = None,
    retirement_age: int = 60,
    ss_benefit: float = 0.0,
    ss_start_age: int = 67,
    pension_amount: float = 0.0,
    pension_start_age: int = 0,
    pension_end_age: int = 95,
    swr_adjustment: float = 0.0,
    change_cap_upper: float = 5.0,
    change_cap_lower: float = 2.5,
    withdrawal_floor: float = 0.0,
    seed: int = 0,
    pension_has_cola: bool = False,
    inflation_rate: float = 0.0,
    pension_anchor_age: Optional[int] = None,
    spouse_pension_amount: float = 0.0,
    spouse_pension_start_age: int = 0,
    spouse_pension_end_age: int = 95,
    spouse_pension_has_cola: bool = False,
    spouse_pension_anchor_age: Optional[int] = None,
    spouse_age_diff: int = 0,
    ss_by_year: Optional[Sequence[float]] = None,
    pension_by_year: Optional[Sequence[float]] = None,
    annual_withdrawal: Optional[float] = None,
    baseline_swr_override: Optional[float] = None,
    withdrawal_floor_dollars: Optional[float] = None,
) -> Tuple[pd.DataFrame, List[Optional[int]]]:
    """
    Executes Monte Carlo simulation paths for Accumulation (`Savings`) and Decumulation (`Retirement`).
    Supports fixed SWR, dynamic guardrails, Social Security (including two-person per-year schedules),
    and two-person time-bounded pension offsets.
    Returns `(hist_df, crossing_years)`.
    """
    has_sched_inflows = (
        ss_benefit > 0.0
        or pension_amount > 0.0
        or spouse_pension_amount > 0.0
        or bool(ss_by_year and any(float(v) > 0.0 for v in ss_by_year))
        or bool(pension_by_year and any(float(v) > 0.0 for v in pension_by_year))
    )
    if initial_balance < 0.0 or (
        mode == "Retirement"
        and initial_balance <= 0.0
        and not has_sched_inflows
        and (annual_withdrawal is None or float(annual_withdrawal) > 0.0)
    ):
        raise ValueError("Initial balance must be positive for portfolio simulation.")
    swr_adjustment, change_cap_upper, change_cap_lower, withdrawal_floor = validate_guardrail_params(
        swr_adjustment,
        change_cap_upper,
        change_cap_lower,
        withdrawal_floor,
    )

    r_mean = real_return / 100.0
    r_std = stdev / 100.0
    returns_mat = generate_lognormal_returns(
        cagr=r_mean,
        volatility=r_std,
        horizon_years=duration,
        runs=runs,
        seed=int(seed),
    )
    xp_rate = annual_expense / 100.0
    sg_rate = savings_growth / 100.0
    base_swr = (
        max(0.0, float(baseline_swr_override))
        if baseline_swr_override is not None
        else (swr / 100.0)
    )
    adj_factor = max(0.0, swr_adjustment / 100.0)
    cap_up = change_cap_upper / 100.0
    cap_down = change_cap_lower / 100.0
    floor_pct = withdrawal_floor / 100.0
    initial_withdrawal = (
        max(0.0, float(annual_withdrawal))
        if annual_withdrawal is not None
        else initial_balance * (swr / 100.0)
    )
    withdrawal_floor_amt = (
        max(0.0, float(withdrawal_floor_dollars))
        if withdrawal_floor_dollars is not None
        else (initial_withdrawal * floor_pct if floor_pct > 0 else 0.0)
    )

    eff_anchor = (
        max(int(pension_start_age), int(retirement_age if pension_anchor_age is None else pension_anchor_age))
        if int(pension_start_age) > 0
        else int(pension_start_age)
    )
    eff_sp_anchor = (
        max(
            int(spouse_pension_start_age),
            int((retirement_age + int(spouse_age_diff)) if spouse_pension_anchor_age is None else spouse_pension_anchor_age),
        )
        if int(spouse_pension_start_age) > 0
        else int(spouse_pension_start_age)
    )
    eff_inf = max(0.0, float(inflation_rate))

    def _pen_at(age_val: int) -> float:
        p1_val = compute_real_pension_at_age(
            pension_annual=pension_amount,
            age=age_val,
            start_age=int(pension_start_age),
            end_age=int(pension_end_age),
            has_cola=bool(pension_has_cola),
            inflation_rate=eff_inf,
            anchor_age=eff_anchor,
        )
        p2_val = compute_real_pension_at_age(
            pension_annual=spouse_pension_amount,
            age=age_val + int(spouse_age_diff),
            start_age=int(spouse_pension_start_age),
            end_age=int(spouse_pension_end_age),
            has_cola=bool(spouse_pension_has_cola),
            inflation_rate=eff_inf,
            anchor_age=eff_sp_anchor,
        )
        return p1_val + p2_val

    def _ss_at(y_idx: int, age_val: int) -> float:
        if ss_by_year is not None:
            if y_idx < len(ss_by_year):
                return max(0.0, float(ss_by_year[y_idx]))
            return max(0.0, float(ss_by_year[-1])) if len(ss_by_year) > 0 else 0.0
        return ss_benefit if age_val >= ss_start_age else 0.0

    def _pension_at(y_idx: int, age_val: int) -> float:
        if pension_by_year is not None:
            if y_idx < len(pension_by_year):
                return max(0.0, float(pension_by_year[y_idx]))
            return 0.0
        return _pen_at(age_val)

    all_runs: List[List[float]] = []
    all_withdrawals: List[List[float]] = []
    all_depleted: List[bool] = []
    crossing_years: List[Optional[int]] = []

    for run_idx in range(runs):
        balance = initial_balance
        history = [balance]
        current_savings = annual_savings
        withdrawal = initial_withdrawal
        current_swr = base_swr
        crossed_year: Optional[int] = None
        run_withdrawals: List[float] = []
        depleted_run = False
        run_returns = returns_mat[run_idx]

        for year in range(1, duration + 1):
            y_idx = year - 1
            year_return = float(run_returns[y_idx])
            balance *= 1.0 + year_return

            if xp_rate > 0:
                balance -= balance * xp_rate

            portfolio_draw = 0.0
            if mode == "Savings":
                balance += current_savings
                current_savings *= 1.0 + sg_rate
            else:
                curr_age = retirement_age + y_idx
                guaranteed_inc = _ss_at(y_idx, curr_age) + _pension_at(y_idx, curr_age)

                if guaranteed_inc >= withdrawal - 1e-6:
                    balance += max(0.0, guaranteed_inc - withdrawal)
                    actual_spent = withdrawal
                    portfolio_draw = 0.0
                else:
                    portfolio_draw = withdrawal - guaranteed_inc
                    if balance >= portfolio_draw:
                        balance -= portfolio_draw
                        actual_spent = withdrawal
                    else:
                        actual_spent = balance + guaranteed_inc
                        balance = 0.0

                run_withdrawals.append(actual_spent)

                if adj_factor > 0 and balance > SURVIVAL_FLOOR_DOLLARS:
                    adjustment = year_return * adj_factor
                    proposed_swr = current_swr * (1.0 + adjustment)
                    upper_bound = current_swr * (1.0 + cap_up)
                    lower_bound = current_swr * (1.0 - cap_down)
                    current_swr = max(lower_bound, min(proposed_swr, upper_bound))
                    withdrawal = max(balance * current_swr, withdrawal_floor_amt)

            balance = max(0.0, balance)
            history.append(balance)

            if target_fi is not None and balance >= target_fi and crossed_year is None:
                crossed_year = year

            if (
                balance <= SURVIVAL_FLOOR_DOLLARS
                and portfolio_draw > 1e-6
                and mode == "Retirement"
            ):
                depleted_run = True
                history.extend([0.0] * (duration - (len(history) - 1)))
                rem_years = duration - len(run_withdrawals)
                for rem_yr in range(rem_years):
                    rem_idx = len(run_withdrawals)
                    rem_age = retirement_age + rem_idx
                    rem_inc = _ss_at(rem_idx, rem_age) + _pension_at(rem_idx, rem_age)
                    run_withdrawals.append(rem_inc)
                break

        all_runs.append(history)
        crossing_years.append(crossed_year)
        if mode == "Retirement":
            all_withdrawals.append(run_withdrawals)
            all_depleted.append(depleted_run)

    hist_df = pd.DataFrame(all_runs).transpose()
    if mode == "Retirement" and len(all_withdrawals) > 0:
        hist_df.attrs["withdrawals"] = np.array(all_withdrawals)
        hist_df.attrs["depleted"] = np.array(all_depleted, dtype=bool)
    return hist_df, crossing_years
