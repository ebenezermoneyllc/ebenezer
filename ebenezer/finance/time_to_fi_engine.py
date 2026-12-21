"""
Time-to-FI & Accumulation Readiness Simulation Engine for Ebenezer Money.
"""

import math
from typing import Any, Dict, List, Optional, Sequence
import numpy as np

from ebenezer.config import (
    CALC_DEFAULT_CHANGE_CAP_LOWER,
    CALC_DEFAULT_CHANGE_CAP_UPPER,
    CALC_DEFAULT_SWR_ADJUSTMENT,
    CALC_DEFAULT_WITHDRAWAL_FLOOR,
    DEFAULT_INFLATION_RATE,
    DEFAULT_MC_RUNS,
    DEFAULT_MC_SEED,
)
from ebenezer.finance.decumulation_cone_engine import generate_lognormal_returns
from ebenezer.finance.swr_matrix_sweep import (
    PortfolioWealthInput,
    build_dual_policy_swr_matrix_payload,
    simulate_portfolio_wealth_sor,
)

MAX_SIM_YEARS: int = 45


def estimate_deterministic_years_to_fi(
    current_nw: float,
    target_fi: float,
    annual_savings: float,
    real_return: float,
    annual_savings_schedule: Optional[Sequence[float]] = None,
) -> float:
    """Computes deterministic years to reach `target_fi` given `current_nw`, `annual_savings`, and `real_return`."""
    if target_fi <= 0.0:
        return 99.0
    if current_nw >= target_fi:
        return 0.0
    sched_list = [max(0.0, float(x)) for x in annual_savings_schedule] if annual_savings_schedule else None
    max_sav = max(sched_list) if sched_list else max(0.0, float(annual_savings))
    if real_return <= 0.0 and max_sav <= 0.0:
        return 99.0
    bal = max(0.0, float(current_nw))
    sav = max(0.0, float(annual_savings))
    r_eff = max(-1.0, float(real_return))
    for yr in range(1, 80):
        prev_bal = bal
        step_sav = (
            sched_list[min(yr - 1, len(sched_list) - 1)]
            if sched_list
            else sav
        )
        bal = max(0.0, prev_bal * (1.0 + r_eff)) + step_sav
        if bal >= target_fi:
            frac = (target_fi - prev_bal) / max(1e-9, bal - prev_bal)
            return round((yr - 1) + max(0.0, min(1.0, frac)), 1)
    return 80.0


def evaluate_accumulation_readiness(
    initial_balance: float,
    annual_savings: float,
    target_fi_number: float,
    years_to_ret: int,
    real_return: float,
    volatility: float,
    start_year: int,
    mc_runs: int = DEFAULT_MC_RUNS,
    swr_runs: int = 150,
    seed: Optional[int] = DEFAULT_MC_SEED,
    retirement_real_return: Optional[float] = None,
    retirement_volatility: Optional[float] = None,
    inflation_rate: float = DEFAULT_INFLATION_RATE,
    swr_target_pct: Optional[float] = None,
    annual_spending: Optional[float] = None,
    spending_policy: str = "fixed",
    swr_adjustment: float = CALC_DEFAULT_SWR_ADJUSTMENT,
    change_cap_upper: float = CALC_DEFAULT_CHANGE_CAP_UPPER,
    change_cap_lower: float = CALC_DEFAULT_CHANGE_CAP_LOWER,
    withdrawal_floor: float = CALC_DEFAULT_WITHDRAWAL_FLOOR,
    annual_savings_schedule: Optional[Sequence[float]] = None,
) -> Dict[str, Any]:
    """
    Executes headless accumulation readiness calculations from one shared 45-year
    lognormal Monte Carlo trajectory matrix:
      1. `generate_lognormal_returns` + `simulate_portfolio_wealth_sor(..., horizon=45)` ->
         Time-to-FI crossing distribution, histogram bins, real & nominal wealth cones
      2. `simulate_swr_matrix_sweep(...)` -> Safe Withdrawal Rate × Horizon Survival Matrix
         (`retirement_real_return`, `retirement_volatility`)
    """
    init_bal = max(0.0, float(initial_balance))
    ann_sav = max(0.0, float(annual_savings))
    tgt_fi = max(0.0, float(target_fi_number))
    r_accum_dec = max(-0.50, float(real_return))
    v_accum_dec = max(0.0, float(volatility))
    r_ret_dec = max(
        -0.50,
        float(real_return if retirement_real_return is None else retirement_real_return),
    )
    v_ret_dec = max(
        0.0,
        float(volatility if retirement_volatility is None else retirement_volatility),
    )
    inf_dec = max(0.0, float(inflation_rate))
    swr_pct_clean = round(float(swr_target_pct), 4) if swr_target_pct is not None else None
    ann_spend_clean = (
        round(max(0.0, float(annual_spending)), 2) if annual_spending is not None else None
    )
    yr_to_ret_int = int(years_to_ret)
    ret_horizon = min(MAX_SIM_YEARS, max(1, yr_to_ret_int))
    base_ret_horizon = max(5, min(MAX_SIM_YEARS, yr_to_ret_int if yr_to_ret_int > 0 else 15))
    runs_acc = max(10, int(mc_runs))
    runs_swr = max(10, int(swr_runs))
    already_fi = tgt_fi > 0.0 and init_bal >= tgt_fi

    ret_mat = generate_lognormal_returns(
        cagr=r_accum_dec,
        volatility=v_accum_dec,
        horizon_years=MAX_SIM_YEARS,
        runs=runs_acc,
        seed=seed,
    )
    sor_sav_sched = (
        [max(0.0, float(x)) for x in annual_savings_schedule]
        if annual_savings_schedule is not None
        else None
    )
    sor_res = simulate_portfolio_wealth_sor(
        real_returns_list=[ret_mat[i] for i in range(ret_mat.shape[0])],
        params=PortfolioWealthInput(
            initial_balance=init_bal,
            swr_annual=0.0,
            annual_savings=ann_sav,
            annual_savings_schedule=sor_sav_sched,
            annual_savings_growth=0.0,
            annual_expense=0.0,
            runs=runs_acc,
            retirement_years=MAX_SIM_YEARS,
        ),
    )
    traj_arr = np.asarray(sor_res.all_trajectories, dtype=float)

    ret_idx = 0 if yr_to_ret_int <= 0 else ret_horizon
    ret_col = traj_arr[:, ret_idx]
    ret_nom_factor = (1.0 + inf_dec) ** ret_idx
    ret_wealth_pcts: Dict[str, float] = {
        f"p{q}": round(float(np.percentile(ret_col, q)), 2) for q in (10, 25, 50, 75, 90)
    }
    nom_ret_wealth_pcts: Dict[str, float] = {
        f"p{q}": round(float(np.percentile(ret_col, q)) * ret_nom_factor, 2)
        for q in (10, 25, 50, 75, 90)
    }

    raw_ret_wealth = float(np.percentile(traj_arr[:, ret_horizon], 50))
    est_ret_wealth = round(raw_ret_wealth, 2)
    swr_basis_wealth = max(0.0, raw_ret_wealth)
    max_sched_sav = max(sor_sav_sched, default=0.0) if sor_sav_sched else 0.0
    is_unfunded_accum = init_bal <= 0.0 and ann_sav <= 0.0 and max_sched_sav <= 0.0

    if tgt_fi <= 0.0:
        p10_y: Optional[float] = None
        p25_y: Optional[float] = None
        med_y: Optional[float] = None
        p75_y: Optional[float] = None
        p90_y: Optional[float] = None
        prob_fi_by_ret = 0.0
        prob_fi_45y = 0.0
        crossing_histogram: Dict[str, Any] = {
            "years": [],
            "counts": [],
            "year_counts": {},
            "reached_count": 0,
            "not_reached_count": runs_acc,
            "total_runs": runs_acc,
            "max_sim_years": MAX_SIM_YEARS,
        }
        plot_horizon = base_ret_horizon
    elif already_fi:
        p10_y = 0.0
        p25_y = 0.0
        med_y = 0.0
        p75_y = 0.0
        p90_y = 0.0
        prob_fi_by_ret = 100.0
        prob_fi_45y = 100.0
        crossing_histogram = {
            "years": [0],
            "counts": [runs_acc],
            "year_counts": {"0": runs_acc},
            "reached_count": runs_acc,
            "not_reached_count": 0,
            "total_runs": runs_acc,
            "max_sim_years": MAX_SIM_YEARS,
        }
        plot_horizon = base_ret_horizon
    else:
        crossed_mask = traj_arr[:, 1:] >= tgt_fi
        has_crossed = np.any(crossed_mask, axis=1)
        first_idx = np.argmax(crossed_mask, axis=1) + 1
        crossing_years: List[Optional[int]] = [
            int(first_idx[i]) if bool(has_crossed[i]) else None for i in range(runs_acc)
        ]
        valid_crossings = sorted(y for y in crossing_years if y is not None)
        never_sentinel = MAX_SIM_YEARS + 9999
        all_sortable = [y if y is not None else never_sentinel for y in crossing_years]

        p10_raw = float(np.percentile(all_sortable, 10))
        p25_raw = float(np.percentile(all_sortable, 25))
        med_raw = float(np.percentile(all_sortable, 50))
        p75_raw = float(np.percentile(all_sortable, 75))
        p90_raw = float(np.percentile(all_sortable, 90))

        p10_y = round(p10_raw, 1) if p10_raw <= float(MAX_SIM_YEARS) else None
        p25_y = round(p25_raw, 1) if p25_raw <= float(MAX_SIM_YEARS) else None
        med_y = round(med_raw, 1) if med_raw <= float(MAX_SIM_YEARS) else None
        p75_y = round(p75_raw, 1) if p75_raw <= float(MAX_SIM_YEARS) else None
        p90_y = round(p90_raw, 1) if p90_raw <= float(MAX_SIM_YEARS) else None

        reached_count = len(valid_crossings)
        not_reached_count = runs_acc - reached_count
        by_ret = sum(1 for y in valid_crossings if y <= ret_horizon)
        prob_fi_by_ret = round((by_ret / runs_acc) * 100.0, 1)
        prob_fi_45y = round((reached_count / runs_acc) * 100.0, 1)

        if reached_count == 0:
            crossing_histogram = {
                "years": [],
                "counts": [],
                "year_counts": {},
                "reached_count": 0,
                "not_reached_count": runs_acc,
                "total_runs": runs_acc,
                "max_sim_years": MAX_SIM_YEARS,
            }
        else:
            raw_counts: Dict[int, int] = {}
            for y in valid_crossings:
                raw_counts[y] = raw_counts.get(y, 0) + 1
            min_yr = valid_crossings[0]
            max_yr = valid_crossings[-1]
            hist_years = list(range(min_yr, max_yr + 1))
            hist_counts = [raw_counts.get(y, 0) for y in hist_years]
            crossing_histogram = {
                "years": hist_years,
                "counts": hist_counts,
                "year_counts": {str(y): c for y, c in zip(hist_years, hist_counts)},
                "reached_count": reached_count,
                "not_reached_count": not_reached_count,
                "total_runs": runs_acc,
                "max_sim_years": MAX_SIM_YEARS,
            }

        finite_q = [q for q in (p90_y, p75_y, med_y, p25_y, p10_y) if q is not None]
        if finite_q:
            anchor = max(finite_q)
            plot_horizon = max(
                5,
                min(MAX_SIM_YEARS, max(base_ret_horizon, int(math.ceil(anchor)) + 3)),
            )
        else:
            plot_horizon = MAX_SIM_YEARS

    time_to_fi_block: Dict[str, Any] = {
        "is_unfunded": is_unfunded_accum,
        "already_fi": already_fi,
        "target_fi_number": round(tgt_fi, 2),
        "swr_target_pct": swr_pct_clean,
        "annual_spending": ann_spend_clean,
        "max_sim_years": MAX_SIM_YEARS,
        "p10_years_to_fi": p10_y,
        "p25_years_to_fi": p25_y,
        "median_years_to_fi": med_y,
        "p75_years_to_fi": p75_y,
        "p90_years_to_fi": p90_y,
        "prob_fi_by_retirement_pct": prob_fi_by_ret,
        "prob_fi_within_45y_pct": prob_fi_45y,
        "estimated_retirement_wealth": est_ret_wealth,
        "retirement_horizon_wealth_percentiles": ret_wealth_pcts,
        "nominal_retirement_horizon_wealth_percentiles": nom_ret_wealth_pcts,
        "crossing_histogram": crossing_histogram,
    }

    cone_arr = traj_arr[:, : plot_horizon + 1]
    raw_p10 = np.percentile(cone_arr, 10, axis=0)
    raw_p25 = np.percentile(cone_arr, 25, axis=0)
    raw_p50 = np.percentile(cone_arr, 50, axis=0)
    raw_p75 = np.percentile(cone_arr, 75, axis=0)
    raw_p90 = np.percentile(cone_arr, 90, axis=0)
    cone_years = [int(start_year) + i for i in range(plot_horizon + 1)]
    inf_pct = round(inf_dec * 100.0, 2)
    tgt_fi_rounded = round(tgt_fi, 2)

    projected_wealth_cone = {
        "is_unfunded": is_unfunded_accum,
        "horizon_years": plot_horizon,
        "years": cone_years,
        "p10": [round(float(v), 2) for v in raw_p10],
        "p25": [round(float(v), 2) for v in raw_p25],
        "p50": [round(float(v), 2) for v in raw_p50],
        "p75": [round(float(v), 2) for v in raw_p75],
        "p90": [round(float(v), 2) for v in raw_p90],
        "median_final_balance": round(float(raw_p50[-1]), 2),
        "p10_final_balance": round(float(raw_p10[-1]), 2),
        "p90_final_balance": round(float(raw_p90[-1]), 2),
        "target_fi_number": tgt_fi_rounded,
        "target_fi_series": [tgt_fi_rounded for _ in range(plot_horizon + 1)],
        "swr_target_pct": swr_pct_clean,
        "annual_spending": ann_spend_clean,
        "estimated_retirement_wealth": est_ret_wealth,
        "dollars_mode": "real",
        "inflation_rate_pct": inf_pct,
    }

    factors = [(1.0 + inf_dec) ** t for t in range(plot_horizon + 1)]
    nom_p10 = [round(float(raw_p10[t]) * factors[t], 2) for t in range(plot_horizon + 1)]
    nom_p25 = [round(float(raw_p25[t]) * factors[t], 2) for t in range(plot_horizon + 1)]
    nom_p50 = [round(float(raw_p50[t]) * factors[t], 2) for t in range(plot_horizon + 1)]
    nom_p75 = [round(float(raw_p75[t]) * factors[t], 2) for t in range(plot_horizon + 1)]
    nom_p90 = [round(float(raw_p90[t]) * factors[t], 2) for t in range(plot_horizon + 1)]
    nom_est_ret_wealth = round(raw_ret_wealth * ((1.0 + inf_dec) ** ret_horizon), 2)

    nominal_projected_wealth_cone = {
        "is_unfunded": is_unfunded_accum,
        "horizon_years": plot_horizon,
        "years": list(cone_years),
        "p10": nom_p10,
        "p25": nom_p25,
        "p50": nom_p50,
        "p75": nom_p75,
        "p90": nom_p90,
        "median_final_balance": nom_p50[-1],
        "p10_final_balance": nom_p10[-1],
        "p90_final_balance": nom_p90[-1],
        "target_fi_number": tgt_fi_rounded,
        "target_fi_series": [round(tgt_fi * factors[t], 2) for t in range(plot_horizon + 1)],
        "swr_target_pct": swr_pct_clean,
        "annual_spending": ann_spend_clean,
        "estimated_retirement_wealth": nom_est_ret_wealth,
        "dollars_mode": "nominal",
        "inflation_rate_pct": inf_pct,
    }

    swr_readiness_matrix = build_dual_policy_swr_matrix_payload(
        basis_wealth=swr_basis_wealth,
        real_return=r_ret_dec,
        volatility=v_ret_dec,
        runs=runs_swr,
        duration_min=20,
        duration_max=40,
        duration_step=10,
        spending_policy=spending_policy,
        swr_adjustment=swr_adjustment,
        change_cap_upper=change_cap_upper,
        change_cap_lower=change_cap_lower,
        withdrawal_floor=withdrawal_floor,
        seed=seed,
        include_return_assumptions=True,
    )

    return {
        "time_to_fi": time_to_fi_block,
        "projected_wealth_cone": projected_wealth_cone,
        "nominal_projected_wealth_cone": nominal_projected_wealth_cone,
        "swr_readiness_matrix": swr_readiness_matrix,
    }
