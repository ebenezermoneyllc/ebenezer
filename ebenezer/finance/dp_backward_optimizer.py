"""
Two-Stage Tube Dynamic Programming Retirement Optimizer (Tax Year 2026).

Architecture:
  1. Stage 1 (`dp_stage1_tensor.solve_backward_induction`):
     - Solves Bellman's backward value equation across discretized 3D `(Traditional, Roth, Taxable)`
       balance grids from `final_age` down to `retirement_age`.
  2. Stage 2 (`run_tube_solve_withdrawal`):
     - Starts from exact initial account balances and steps forward year-by-year.
     - Evaluates every candidate `planned_conversion` (including `0.0`, micro-corridor grid points
       around the Stage-1 macro policy, and statutory cliff targets mapped via
       `map_target_magi_to_planned_conversion`) exclusively through `execute_annual_decumulation_step`.
     - Audits the solved trajectory through the independent accounting oracle
       `verify_trajectory_invariants`.

Author: Paul Dunn
"""

from collections.abc import Mapping
from dataclasses import replace
import json
import logging
import math
from typing import Any, Callable, Dict, List, Optional, Tuple, Union
import numpy as np

from ebenezer.finance.date_utils import user_today
from ebenezer.progress_tracker import check_progress_cancelled

from ebenezer.config import (
    ACCOUNT_TYPE_ROTH, CALC_DEFAULT_CASH_PERCENT_CASH, CALC_DEFAULT_CHANGE_CAP_LOWER,
    CALC_DEFAULT_CHANGE_CAP_UPPER, CALC_DEFAULT_INFLATION_RATE, CALC_DEFAULT_SWR_ADJUSTMENT,
    CALC_DEFAULT_TAXABLE_BASIS_PCT, CALC_DEFAULT_WITHDRAWAL_FLOOR, DEFAULT_OPTIMIZATION_GOAL,
    DecumulationKeys, InvalidInputError, OPTIMIZATION_GOAL_HEIRS, OPTIMIZATION_GOAL_SELF,
)
from ebenezer.finance.asset_location import ASSET_LOCATION_MODE_UNIFORM
from ebenezer.finance.state_tax_tables import resolve_active_state_for_year
from ebenezer.finance.decumulation_models import (
    AccountState, AnnualTrajectoryRow, BeneficiaryAccountSpec, RetirementSchedules,
    TaxPlanningProfile, YearCashFlowInputs, compute_pre60_5yr_spending_runway,
    filter_active_expiring_beneficiary_trad, has_active_expiring_beneficiary_trad,
    normalize_age_qcd_schedule, normalize_age_schedule, validate_guardrail_params,
)
from ebenezer.finance.beneficiary_sepp_engine import (
    advance_owner_sepp_schedules, build_stage2_post60_stepup_pivots,
    compute_year0_ytd_step_context, resolve_state_top_ltcg_rate,
)
from ebenezer.finance.decumulation_step import (
    execute_annual_decumulation_step, execute_annual_decumulation_step_once,
    execute_depleted_year_step,
)
from ebenezer.finance.naive_decumulation import simulate_naive_bridge_withdrawal
from ebenezer.finance.decumulation_verifier import verify_trajectory_invariants
from ebenezer.finance.dp_beneficiary_window import (
    BeneficiaryWindow4DResult, WindowYearSpec, quadrilinear_interpolate_4d,
    solve_beneficiary_window_4d,
)
from ebenezer.finance.dp_common import (
    DP_PRECISION_STANDARD, build_deterministic_guardrail_swr_schedule,
    compute_guardrail_target_spend, compute_retiree_effective_tax_rate,
    compute_tight_dp_grid_envelopes, get_registered_dp_tensor_cache_providers,
    normalize_dp_precision, normalize_spending_policy, quantize_dp_ceiling,
    resolve_dp_precision_config, resolve_dp_terminal_valuation, resolve_guardrail_year_spend,
)
from ebenezer.finance.dp_stage1_tensor import (
    DEFAULT_CORRIDOR_HALF_WIDTH, DEFAULT_CORRIDOR_STEP_SIZE, DEFAULT_GRID_MAX_CASH,
    DEFAULT_GRID_MAX_ROTH, DEFAULT_GRID_MAX_TRAD, DEFAULT_GRID_STEP_CASH,
    DEFAULT_GRID_STEP_ROTH, DEFAULT_GRID_STEP_TRAD, DEFAULT_LEGACY_TAX_RATE,
    deduct_deferred_irmaa_pv_scalar, generate_backward_magi_candidates,
    solve_backward_induction, trilinear_interpolate_3d,
)
from ebenezer.finance.tax_engine import (
    AGE_65_ADD_ON, FEDERAL_INCOME_BRACKETS, FILING_STATUS_MARRIED_JOINT, MARGIN,
    ROTH_PENALTY_FREE_AGE, SENIOR_AGE, STANDARD_DEDUCTION, OwnerSeppSchedule,
    ScheduleADeductionInputs, build_owner_sepp_schedules, calculate_beneficiary_rmd_divisor,
    calculate_senior_bonus, get_irmaa_tier_cost, invert_post65_magi_to_non_ss_income,
    normalize_filing_status, terminal_after_tax_value,
)

logger = logging.getLogger(__name__)

__all__ = [
    "GridCeilingExceededException",
    "OptimizationConvergenceError",
    "map_target_magi_to_planned_conversion",
    "run_tube_solve_withdrawal",
]


class OptimizationConvergenceError(RuntimeError):
    """
    Raised when the Dynamic Programming retirement optimization engine fails to converge
    within bounded numerical grid ceilings after auto-expansion retries.
    """

    def __init__(self, message: str, details: Optional[Dict[str, Any]] = None) -> None:
        super().__init__(message)
        self.details = details or {}


class GridCeilingExceededException(Exception):
    """
    Internal exception raised during Stage-2 forward playback when an account balance
    exceeds the discretized 3D value-tensor grid envelope, triggering grid auto-expansion.
    """

    def __init__(
        self,
        trad_exceeded: bool,
        roth_exceeded: bool,
        cash_exceeded: bool,
        details: Optional[Dict[str, Any]] = None,
    ) -> None:
        super().__init__("Grid ceiling exceeded")
        self.trad_exceeded = trad_exceeded
        self.roth_exceeded = roth_exceeded
        self.cash_exceeded = cash_exceeded
        self.details = details or {}


def _compute_convertible_trad_ceiling(
    state: AccountState,
    base_inputs: YearCashFlowInputs,
    profile: TaxPlanningProfile,
    baseline_row: AnnualTrajectoryRow,
    *,
    enforce_penalty_free_age: bool = False,
) -> float:
    """
    Computes the maximum voluntary Roth conversion permitted at `base_inputs.age` after
    satisfying SECURE 2.0 RMDs, respecting active per-owner Rule 72(t) SEPP lock-ins, and
    (when `enforce_penalty_free_age=True`) restricting proactive optimizer conversions to
    penalty-free (`age >= 60`) unrestricted Traditional IRA balances.
    """
    age = base_inputs.age
    _eff_fs, _eff_hh, stat_age, _stat_by, prim_alive, sp_alive = profile.survivor_status_at(age)
    is_survivor = bool(profile.is_mfj and (prim_alive != sp_alive))
    spouse_age = profile.spouse_age_at(age)
    owner_age_prim = stat_age if is_survivor else age
    owner_age_yng = stat_age if is_survivor else (spouse_age if spouse_age is not None else age)

    eff_prim_sepp = (
        base_inputs.primary_sepp_schedule if (profile.enable_sepp and prim_alive) else None
    )
    eff_yng_sepp = (
        base_inputs.spouse_sepp_schedule
        if (profile.enable_sepp and profile.is_mfj and sp_alive)
        else None
    )
    prim_locked = bool(eff_prim_sepp is not None and eff_prim_sepp.is_in_lock_in(owner_age_prim))
    yng_locked = bool(eff_yng_sepp is not None and eff_yng_sepp.is_in_lock_in(owner_age_yng))

    if profile.is_mfj:
        grown_prim = max(0.0, state.trad_primary_bal * (1.0 + baseline_row.r_trad))
        grown_yng = max(0.0, state.trad_younger_bal * (1.0 + baseline_row.r_trad))
        rem_prim = max(0.0, grown_prim - baseline_row.qcd_primary - baseline_row.w_primary_trad)
        rem_yng = max(0.0, grown_yng - baseline_row.qcd_younger - baseline_row.w_younger_trad)
    else:
        grown_prim = max(0.0, state.trad_bal * (1.0 + baseline_row.r_trad))
        rem_prim = max(
            0.0,
            grown_prim
            - baseline_row.qcd_distribution
            - baseline_row.personal_forced_rmd
            - baseline_row.w_trad
            - baseline_row.paid_trad,
        )
        rem_yng = 0.0

    if enforce_penalty_free_age:
        prim_ok = (owner_age_prim >= ROTH_PENALTY_FREE_AGE) and (not prim_locked)
        yng_ok = profile.is_mfj and (owner_age_yng >= ROTH_PENALTY_FREE_AGE) and (not yng_locked)
        return (rem_prim if prim_ok else 0.0) + (rem_yng if yng_ok else 0.0)

    return (0.0 if prim_locked else rem_prim) + (
        0.0 if (not profile.is_mfj or yng_locked) else rem_yng
    )


def _map_target_magi_core(
    target_magi: float, state: AccountState, base_inputs: YearCashFlowInputs,
    profile: TaxPlanningProfile, baseline_row: Optional[AnnualTrajectoryRow] = None, *,
    enforce_penalty_free_age: bool = False, max_conv_override: Optional[float] = None,
    fast_stepup_secant: bool = False, lo_bound: float = 0.0, lo_magi: Optional[float] = None,
) -> Tuple[float, float]:
    if baseline_row is None:
        _, baseline_row = execute_annual_decumulation_step(state, replace(base_inputs, planned_conversion=0.0), profile)
    if baseline_row.depleted:
        return 0.0, baseline_row.magi
    max_conv = (
        float(max_conv_override) if max_conv_override is not None
        else _compute_convertible_trad_ceiling(state, base_inputs, profile, baseline_row, enforce_penalty_free_age=enforce_penalty_free_age)
    )
    if max_conv <= 1e-4 or target_magi <= baseline_row.magi + 1e-3:
        return 0.0, baseline_row.magi
    _eff_fs, _eff_hh, stat_age, _stat_by, _pa, _sa = profile.survivor_status_at(base_inputs.age)
    fixed_magi_base = (
        baseline_row.forced_rmd + baseline_row.ben_voluntary_draw + baseline_row.pension_income
        + baseline_row.supplemental_income + baseline_row.taxable_interest
        + baseline_row.taxable_qualified_dividends + base_inputs.realized_ordinary_income_ytd
        + (baseline_row.ss_income if stat_age < SENIOR_AGE else 0.0)
    )
    upper_conv = min(max_conv, max(0.0, target_magi - fixed_magi_base))
    if upper_conv <= 1e-4:
        return 0.0, baseline_row.magi

    def _eval_conv_magi(conv_val: float) -> Tuple[float, bool]:
        _, cand_row = execute_annual_decumulation_step_once(state, replace(base_inputs, planned_conversion=conv_val), profile)
        return cand_row.magi, cand_row.depleted

    if not fast_stepup_secant:
        direct_probe = min(upper_conv, max(0.0, target_magi - baseline_row.magi))
        if direct_probe > 1e-4:
            probe_magi, probe_dep = _eval_conv_magi(direct_probe)
            if not probe_dep and 0.0 <= (target_magi - probe_magi) <= 1e-3:
                return round(direct_probe, 4), probe_magi
        else:
            probe_magi, probe_dep = baseline_row.magi, False
        hi_magi, hi_dep = _eval_conv_magi(upper_conv) if abs(upper_conv - direct_probe) > 1e-4 else (probe_magi, probe_dep)
        if not hi_dep and hi_magi <= target_magi:
            return round(upper_conv, 4), hi_magi
        lo = direct_probe if (not probe_dep and probe_magi <= target_magi) else 0.0
        hi = direct_probe if (probe_dep or probe_magi > target_magi) else upper_conv
        best, best_m = lo, (probe_magi if lo > 0.0 else baseline_row.magi)
        for _ in range(28):
            if (hi - lo) <= 1e-4:
                break
            mid = 0.5 * (lo + hi)
            mid_magi, mid_dep = _eval_conv_magi(mid)
            if mid_dep or mid_magi > target_magi:
                hi = mid
            else:
                best, best_m, lo = mid, mid_magi, mid
                if (target_magi - mid_magi) <= 1e-3:
                    break
        return round(best, 4), best_m

    eff_lo = min(upper_conv, max(0.0, float(lo_bound)))
    eff_lo_m = float(lo_magi) if (eff_lo > 0.0 and lo_magi is not None) else baseline_row.magi
    if eff_lo >= upper_conv - 1e-4:
        return round(eff_lo, 4), eff_lo_m
    if stat_age >= SENIOR_AGE and baseline_row.ss_income > 0.0:
        t_ns = invert_post65_magi_to_non_ss_income(
            target_magi - 2e-4, baseline_row.ss_income, _eff_fs, tax_year=base_inputs.year, inflation_rate=profile.inflation_rate,
        )
        direct_probe = min(upper_conv, max(eff_lo, t_ns - (baseline_row.magi - baseline_row.taxable_ss)))
    else:
        direct_probe = min(upper_conv, max(eff_lo, eff_lo + (target_magi - 2e-4 - eff_lo_m)))
    if direct_probe > eff_lo + 1e-4:
        probe_magi, probe_dep = _eval_conv_magi(direct_probe)
        if not probe_dep and 0.0 <= (target_magi - probe_magi) <= 1e-3:
            return round(direct_probe, 4), probe_magi
    else:
        probe_magi, probe_dep = eff_lo_m, False
    if not probe_dep and probe_magi <= target_magi:
        lo, lo_m = direct_probe, probe_magi
        if abs(upper_conv - direct_probe) <= 1e-4:
            return round(upper_conv, 4), probe_magi
        hi_magi, hi_dep = _eval_conv_magi(upper_conv)
        if not hi_dep and hi_magi <= target_magi:
            return round(upper_conv, 4), hi_magi
        hi, hi_m = upper_conv, (None if hi_dep else hi_magi)
    else:
        lo, lo_m, hi, hi_m = eff_lo, eff_lo_m, direct_probe, (None if probe_dep else probe_magi)
    best, best_m, sec_left = lo, lo_m, 4
    for _ in range(24):
        span = hi - lo
        if span <= 1e-4:
            break
        if sec_left > 0 and hi_m is not None and (hi_m - lo_m) > 1e-5:
            sec_left -= 1
            pad = min(1e-5, 0.25 * span)
            mid = min(hi - pad, max(lo + pad, lo + span * (max(0.0, target_magi - 2e-4 - lo_m) / (hi_m - lo_m))))
        else:
            mid = 0.5 * (lo + hi)
        mid_magi, mid_dep = _eval_conv_magi(mid)
        if mid_dep or mid_magi > target_magi:
            hi, hi_m = mid, (None if mid_dep else mid_magi)
        else:
            best, best_m, lo, lo_m = mid, mid_magi, mid, mid_magi
            if (target_magi - mid_magi) <= 1e-3:
                break
    return round(best, 4), best_m


def map_target_magi_to_planned_conversion(
    target_magi: float,
    state: AccountState,
    base_inputs: YearCashFlowInputs,
    profile: TaxPlanningProfile,
    baseline_row: Optional[AnnualTrajectoryRow] = None,
    *,
    enforce_penalty_free_age: bool = False,
) -> float:
    """
    Maps a statutory cliff `target_magi` to the `planned_conversion` that lands `row.magi`
    at or immediately below `target_magi` when evaluated through `execute_annual_decumulation_step`.
    """
    return _map_target_magi_core(
        target_magi, state, base_inputs, profile,
        baseline_row=baseline_row, enforce_penalty_free_age=enforce_penalty_free_age,
    )[0]


def _map_magi_to_planned_ben_vol(
    target_magi: float,
    max_ben_vol: float,
    state: AccountState,
    base_inputs: YearCashFlowInputs,
    profile: TaxPlanningProfile,
    baseline_row: AnnualTrajectoryRow,
) -> float:
    """
    Maps a statutory cliff `target_magi` to the voluntary Beneficiary Traditional draw
    `planned_ben_trad_withdrawal` in `[0.0, max_ben_vol]` that lands `row.magi` at or
    immediately below `target_magi` via `execute_annual_decumulation_step_once`.
    """
    if baseline_row.depleted or max_ben_vol <= 1e-4 or target_magi <= baseline_row.magi + 1e-3:
        return 0.0

    def _eval_bv(bv_val: float) -> Tuple[float, bool]:
        cand_in = replace(base_inputs, planned_conversion=0.0, planned_ben_trad_withdrawal=bv_val)
        _, cand_row = execute_annual_decumulation_step_once(state, cand_in, profile)
        return cand_row.magi, cand_row.depleted

    direct_probe = min(max_ben_vol, max(0.0, target_magi - baseline_row.magi))
    if direct_probe > 1e-4:
        p_magi, p_dep = _eval_bv(direct_probe)
        if not p_dep and 0.0 <= (target_magi - p_magi) <= 1.0:
            return round(direct_probe, 2)
    else:
        p_magi, p_dep = baseline_row.magi, False

    hi_magi, hi_dep = _eval_bv(max_ben_vol)
    if not hi_dep and hi_magi <= target_magi:
        return round(max_ben_vol, 2)

    lo = direct_probe if (not p_dep and p_magi <= target_magi) else 0.0
    hi = direct_probe if (p_dep or p_magi > target_magi) else max_ben_vol
    best = lo
    for _ in range(24):
        if (hi - lo) <= 1.0:
            break
        mid = 0.5 * (lo + hi)
        m_magi, m_dep = _eval_bv(mid)
        if m_dep or m_magi > target_magi:
            hi = mid
        else:
            best = mid
            lo = mid
            if (target_magi - m_magi) <= 1.0:
                break
    return round(best, 2)


def run_tube_solve_withdrawal(
    trad_bal: float,
    roth_bal: float,
    cash_bal: float,
    target_spend: float,
    retirement_age: int,
    final_age: int,
    real_return: Union[float, Dict[int, float]],
    ss_benefit: float,
    ss_benefit_start_age: int,
    household_size: int,
    state: str,
    filing_status: str,
    market_premium: float,
    spouse_age_diff: int = 0,
    spouse_ss_benefit: float = 0.0,
    spouse_ss_start_age: int = 67,
    do_conversions: bool = True,
    cash_percent_cash: float = CALC_DEFAULT_CASH_PERCENT_CASH / 100.0,
    avoid_medicaid_for_non_seniors: bool = True,
    silent: bool = True,
    optimization_goal: str = DEFAULT_OPTIMIZATION_GOAL,
    legacy_tax_rate: float = DEFAULT_LEGACY_TAX_RATE,
    supplemental_income: float = 0.0,
    supplemental_income_start_age: int = 0,
    supplemental_income_end_age: int = 95,
    younger_spouse_trad_share: float = 0.0,
    enable_sepp: bool = False,
    grid_max_trad: float = DEFAULT_GRID_MAX_TRAD,
    grid_max_roth: float = DEFAULT_GRID_MAX_ROTH,
    grid_max_cash: float = DEFAULT_GRID_MAX_CASH,
    grid_step_trad: float = DEFAULT_GRID_STEP_TRAD,
    grid_step_roth: float = DEFAULT_GRID_STEP_ROTH,
    grid_step_cash: float = DEFAULT_GRID_STEP_CASH,
    corridor_half_width: float = DEFAULT_CORRIDOR_HALF_WIDTH,
    corridor_step_size: float = DEFAULT_CORRIDOR_STEP_SIZE,
    current_year: Optional[int] = None,
    state_tax_rate: float = 0.0,
    taxable_basis_pct: float = CALC_DEFAULT_TAXABLE_BASIS_PCT,
    inflation_rate: float = CALC_DEFAULT_INFLATION_RATE,
    age_spend_schedule: Optional[Dict[int, float]] = None,
    age_nontaxable_inflow_schedule: Optional[Dict[int, float]] = None,
    age_supplemental_income_schedule: Optional[Dict[int, float]] = None,
    prior_2yr_magi: Optional[float] = None,
    prior_1yr_magi: Optional[float] = None,
    birth_year: Optional[int] = None,
    spouse_birth_year: Optional[int] = None,
    verify_alpha_domination: bool = True,
    extend_senior_bonus: bool = False,
    primary_end_age: Optional[int] = None,
    spouse_end_age: Optional[int] = None,
    initial_primary_sepp: Optional[OwnerSeppSchedule] = None,
    initial_spouse_sepp: Optional[OwnerSeppSchedule] = None,
    initial_primary_rmd_base: Optional[float] = None,
    initial_younger_rmd_base: Optional[float] = None,
    initial_primary_emp_rmd_base: Optional[float] = None,
    initial_younger_emp_rmd_base: Optional[float] = None,
    taxable_interest_yield_rate: Optional[float] = None,
    spending_policy: str = DecumulationKeys.SPENDING_POLICY_FIXED,
    swr_adjustment: float = CALC_DEFAULT_SWR_ADJUSTMENT,
    change_cap_upper: float = CALC_DEFAULT_CHANGE_CAP_UPPER,
    change_cap_lower: float = CALC_DEFAULT_CHANGE_CAP_LOWER,
    withdrawal_floor: float = CALC_DEFAULT_WITHDRAWAL_FLOOR,
    beneficiary_specs: Tuple[BeneficiaryAccountSpec, ...] = (),
    initial_ben_balances: Optional[Tuple[Tuple[int, float], ...]] = None,
    initial_ben_rmd_bases: Optional[Tuple[Tuple[int, float], ...]] = None,
    precomputed_4d_window: Optional[BeneficiaryWindow4DResult] = None,
    ss_pia_1: float = 0.0,
    ss_pia_2: float = 0.0,
    age_qcd_schedule: Optional[Dict[int, Tuple[float, float]]] = None,
    primary_qcd_ineligible_share: float = 0.0,
    younger_qcd_ineligible_share: float = 0.0,
    initial_primary_qcd_ytd: float = 0.0,
    initial_younger_qcd_ytd: float = 0.0,
    initial_primary_rmd_ytd: float = 0.0,
    initial_younger_rmd_ytd: float = 0.0,
    initial_primary_emp_rmd_ytd: Optional[float] = None,
    initial_younger_emp_rmd_ytd: Optional[float] = None,
    initial_primary_roth_converted_ytd: float = 0.0,
    initial_younger_roth_converted_ytd: float = 0.0,
    initial_primary_sepp_ytd: float = 0.0,
    initial_younger_sepp_ytd: float = 0.0,
    primary_is_person_2: bool = False,
    local_tax_rate: float = 0.0,
    flat_state_tax_rate_override: Optional[float] = None,
    future_state: str = "",
    future_state_year: Optional[int] = None,
    schedule_a: Optional[ScheduleADeductionInputs] = None,
    schedule_a_by_year: Optional[Tuple[Tuple[int, ScheduleADeductionInputs], ...]] = None,
    extend_salt_cap: bool = False,
    asset_location_mode: str = ASSET_LOCATION_MODE_UNIFORM,
    w_stock: float = 1.0,
    w_bond: float = 0.0,
    w_cash: float = 0.0,
    r_bond: float = 0.0,
    r_cash: float = 0.0,
    y_bond: Optional[float] = None,
    y_cash: Optional[float] = None,
    y_stock_div: float = 0.0,
    initial_roth_contrib_basis: Optional[float] = None,
    initial_unseasoned_conversions: Tuple[Tuple[int, float], ...] = (),
    initial_hsa_bal: float = 0.0,
    age_medical_spend_schedule: Optional[Dict[int, float]] = None,
    user_timezone: Optional[str] = None,
    dp_precision: str = DP_PRECISION_STANDARD,
    cancel_check: Optional[Callable[[], None]] = None,
    emit_progress: bool = False,
) -> List[AnnualTrajectoryRow]:
    """
    Executes Stage-1 backward induction followed by Stage-2 exact forward tube corridor
    refinement over `execute_annual_decumulation_step`, returning typed `AnnualTrajectoryRow`
    records verified by `verify_trajectory_invariants`.
    """
    if not state or not isinstance(state, str) or not state.strip():
        raise ValueError("state parameter is required and cannot be empty or None.")
    if trad_bal < 0 or roth_bal < 0 or cash_bal < 0 or initial_hsa_bal < 0:
        raise InvalidInputError(
            f"Account balances cannot be negative: Trad={trad_bal}, Roth={roth_bal}, "
            f"Cash={cash_bal}, HSA={initial_hsa_bal}"
        )
    if target_spend < 0:
        raise InvalidInputError(f"target_spend cannot be negative: {target_spend}")
    if retirement_age >= final_age:
        raise InvalidInputError(
            f"retirement_age ({retirement_age}) must be strictly less than final_age ({final_age})"
        )

    norm_policy = normalize_spending_policy(spending_policy)
    val_swr_adj, val_cap_up, val_cap_down, val_floor = validate_guardrail_params(
        swr_adjustment,
        change_cap_upper,
        change_cap_lower,
        withdrawal_floor,
    )

    norm_fs = normalize_filing_status(filing_status)
    is_mfj = norm_fs == FILING_STATUS_MARRIED_JOINT
    eff_spouse_age_diff = spouse_age_diff if is_mfj else 0
    eff_younger_trad_share = max(0.0, min(1.0, younger_spouse_trad_share)) if is_mfj else 0.0
    eff_spouse_ss_benefit = spouse_ss_benefit if is_mfj else 0.0
    eff_spouse_ss_start_age = spouse_ss_start_age if is_mfj else 67

    norm_spend_sched = normalize_age_schedule(age_spend_schedule, "age_spend_schedule")
    norm_nontax_sched = normalize_age_schedule(
        age_nontaxable_inflow_schedule, "age_nontaxable_inflow_schedule"
    )
    norm_supp_sched = normalize_age_schedule(
        age_supplemental_income_schedule, "age_supplemental_income_schedule"
    )
    norm_qcd_sched = normalize_age_qcd_schedule(age_qcd_schedule, "age_qcd_schedule")
    norm_med_sched = normalize_age_schedule(
        age_medical_spend_schedule, "age_medical_spend_schedule"
    )

    if isinstance(real_return, Mapping):
        return_map: Optional[Mapping[int, float]] = {int(k): float(v) for k, v in real_return.items()}
        missing_ret_ages = [a for a in range(int(retirement_age), int(final_age)) if a not in return_map]
        if int(retirement_age) not in return_map or missing_ret_ages:
            raise InvalidInputError(
                f"real_return mapping is missing required retirement schedule age(s): "
                f"{missing_ret_ages or [int(retirement_age)]}."
            )
        scalar_real_return = float(return_map[int(retirement_age)])
    else:
        return_map = None
        scalar_real_return = float(real_return)

    eff_goal, dp_trad_tax_rate, dp_roth_factor = resolve_dp_terminal_valuation(
        scalar_real_return, legacy_tax_rate, optimization_goal=optimization_goal
    )
    is_self_goal = eff_goal == OPTIMIZATION_GOAL_SELF
    is_heirs_goal = eff_goal == OPTIMIZATION_GOAL_HEIRS
    eff_inflation = float(inflation_rate)
    effective_current_year = (
        current_year if current_year is not None else user_today(user_timezone).year
    )
    actual_birth_year = (
        int(birth_year)
        if birth_year is not None
        else (effective_current_year - int(retirement_age))
    )
    eff_spouse_birth_year: Optional[int] = (
        int(spouse_birth_year) if (is_mfj and spouse_birth_year is not None) else None
    )

    def _run_naive_baseline(eff_sepp_lim: float) -> List[AnnualTrajectoryRow]:
        return simulate_naive_bridge_withdrawal(
            trad_bal=trad_bal, roth_bal=roth_bal, cash_bal=cash_bal, target_spend=target_spend,
            retirement_age=retirement_age, final_age=final_age, real_return=scalar_real_return,
            filing_status=norm_fs, state=state, household_size=household_size,
            market_premium=market_premium, cash_percent_cash=cash_percent_cash,
            taxable_interest_yield_rate=taxable_interest_yield_rate,
            avoid_medicaid=avoid_medicaid_for_non_seniors, spouse_age_diff=eff_spouse_age_diff,
            younger_spouse_trad_share=eff_younger_trad_share,
            supplemental_income=supplemental_income,
            supplemental_income_start_age=supplemental_income_start_age,
            supplemental_income_end_age=supplemental_income_end_age,
            ss_benefit=ss_benefit, ss_benefit_start_age=ss_benefit_start_age,
            spouse_ss_benefit=eff_spouse_ss_benefit, spouse_ss_start_age=eff_spouse_ss_start_age,
            state_tax_rate=state_tax_rate, current_year=effective_current_year,
            enable_sepp=enable_sepp, sepp_limit=eff_sepp_lim,
            taxable_basis_pct=taxable_basis_pct, inflation_rate=eff_inflation,
            age_spend_schedule=norm_spend_sched, age_nontaxable_inflow_schedule=norm_nontax_sched,
            age_supplemental_income_schedule=norm_supp_sched,
            prior_2yr_magi=prior_2yr_magi, prior_1yr_magi=prior_1yr_magi,
            birth_year=actual_birth_year, spouse_birth_year=eff_spouse_birth_year,
            extend_senior_bonus=extend_senior_bonus, primary_end_age=primary_end_age,
            spouse_end_age=spouse_end_age, initial_primary_sepp=initial_primary_sepp,
            initial_spouse_sepp=initial_spouse_sepp,
            initial_primary_rmd_base=initial_primary_rmd_base,
            initial_younger_rmd_base=initial_younger_rmd_base,
            initial_primary_emp_rmd_base=initial_primary_emp_rmd_base,
            initial_younger_emp_rmd_base=initial_younger_emp_rmd_base,
            spending_policy=norm_policy, swr_adjustment=val_swr_adj,
            change_cap_upper=val_cap_up, change_cap_lower=val_cap_down, withdrawal_floor=val_floor,
            beneficiary_specs=beneficiary_specs, initial_ben_balances=initial_ben_balances,
            initial_ben_rmd_bases=initial_ben_rmd_bases, ss_pia_1=ss_pia_1,
            ss_pia_2=(ss_pia_2 if is_mfj else 0.0), age_qcd_schedule=norm_qcd_sched,
            primary_qcd_ineligible_share=primary_qcd_ineligible_share,
            younger_qcd_ineligible_share=younger_qcd_ineligible_share,
            initial_primary_qcd_ytd=initial_primary_qcd_ytd,
            initial_younger_qcd_ytd=initial_younger_qcd_ytd,
            initial_primary_rmd_ytd=initial_primary_rmd_ytd,
            initial_younger_rmd_ytd=initial_younger_rmd_ytd,
            initial_primary_emp_rmd_ytd=initial_primary_emp_rmd_ytd,
            initial_younger_emp_rmd_ytd=initial_younger_emp_rmd_ytd,
            initial_primary_roth_converted_ytd=initial_primary_roth_converted_ytd,
            initial_younger_roth_converted_ytd=initial_younger_roth_converted_ytd,
            initial_primary_sepp_ytd=initial_primary_sepp_ytd,
            initial_younger_sepp_ytd=initial_younger_sepp_ytd,
            primary_is_person_2=primary_is_person_2, local_tax_rate=local_tax_rate,
            flat_state_tax_rate_override=flat_state_tax_rate_override,
            future_state=future_state, future_state_year=future_state_year,
            schedule_a=schedule_a, schedule_a_by_year=schedule_a_by_year,
            extend_salt_cap=extend_salt_cap, asset_location_mode=asset_location_mode,
            w_stock=w_stock, w_bond=w_bond, w_cash=w_cash, r_bond=r_bond, r_cash=r_cash,
            y_bond=y_bond, y_cash=y_cash, y_stock_div=y_stock_div,
            initial_roth_contrib_basis=initial_roth_contrib_basis,
            initial_unseasoned_conversions=initial_unseasoned_conversions,
            initial_hsa_bal=initial_hsa_bal, age_medical_spend_schedule=norm_med_sched,
        )

    profile = TaxPlanningProfile(
        filing_status=norm_fs, household_size=household_size, state=state,
        state_tax_rate=state_tax_rate, per_person_aca_premium=market_premium,
        avoid_medicaid=avoid_medicaid_for_non_seniors, spouse_age_diff=eff_spouse_age_diff,
        younger_spouse_trad_share=eff_younger_trad_share, birth_year=actual_birth_year,
        spouse_birth_year=eff_spouse_birth_year, cash_percent_cash=cash_percent_cash,
        enable_sepp=enable_sepp, inflation_rate=eff_inflation, optimization_goal=eff_goal,
        legacy_tax_rate=dp_trad_tax_rate, medicaid_margin=1.0,
        extend_senior_bonus=extend_senior_bonus, primary_end_age=primary_end_age,
        spouse_end_age=spouse_end_age, taxable_interest_yield_rate=taxable_interest_yield_rate,
        beneficiary_specs=beneficiary_specs,
        primary_qcd_ineligible_share=primary_qcd_ineligible_share,
        younger_qcd_ineligible_share=younger_qcd_ineligible_share,
        primary_is_person_2=primary_is_person_2, local_tax_rate=local_tax_rate,
        flat_state_tax_rate_override=flat_state_tax_rate_override,
        future_state=future_state, future_state_year=future_state_year,
        schedule_a=schedule_a, schedule_a_by_year=schedule_a_by_year,
        extend_salt_cap=extend_salt_cap, asset_location_mode=asset_location_mode,
        w_stock=w_stock, w_bond=w_bond, w_cash=w_cash, r_bond=r_bond, r_cash=r_cash,
        y_bond=y_bond, y_cash=y_cash, y_stock_div=y_stock_div,
    )
    schedules = RetirementSchedules(
        base_spend=target_spend,
        ss_benefit=ss_benefit,
        ss_start_age=ss_benefit_start_age,
        spouse_ss_benefit=eff_spouse_ss_benefit,
        spouse_ss_start_age=eff_spouse_ss_start_age,
        ss_pia_1=ss_pia_1,
        ss_pia_2=(ss_pia_2 if is_mfj else 0.0),
        supplemental_income=supplemental_income,
        supplemental_start_age=supplemental_income_start_age,
        supplemental_end_age=supplemental_income_end_age,
        age_spend_schedule=norm_spend_sched,
        age_nontaxable_inflow_schedule=norm_nontax_sched,
        age_supplemental_income_schedule=norm_supp_sched,
        age_qcd_schedule=norm_qcd_sched,
        age_medical_spend_schedule=norm_med_sched,
    )
    init_acct_state = AccountState.from_balances(
        trad_bal=trad_bal,
        roth_bal=roth_bal,
        taxable_bal=cash_bal,
        taxable_basis_pct=taxable_basis_pct,
        is_mfj=is_mfj,
        younger_spouse_trad_share=eff_younger_trad_share,
        beneficiary_specs=beneficiary_specs,
        beneficiary_balances=initial_ben_balances,
        primary_qcd_ineligible_share=profile.primary_qcd_ineligible_share,
        younger_qcd_ineligible_share=profile.younger_qcd_ineligible_share,
        hsa_bal=initial_hsa_bal,
        roth_contrib_basis=initial_roth_contrib_basis,
        unseasoned_conversions=initial_unseasoned_conversions,
    )
    init_ben_bal_map = dict(init_acct_state.beneficiary_balances)
    init_ben_rmd_base_map = (
        dict(initial_ben_rmd_bases)
        if initial_ben_rmd_bases is not None
        else {s.account_id: s.prior_year_end_bal for s in beneficiary_specs}
    )
    expiring_trad_specs = filter_active_expiring_beneficiary_trad(
        beneficiary_specs, init_ben_bal_map
    )
    expiring_trad_ids = frozenset(s.account_id for s in expiring_trad_specs)
    has_expiring_ben_trad = has_active_expiring_beneficiary_trad(
        beneficiary_specs, init_ben_bal_map
    )
    init_ben_total = init_acct_state.ben_trad_bal + init_acct_state.ben_roth_bal
    p_sepp_ytd_0, y_sepp_ytd_0, yr0_realized_ord_ytd, has_yr0_ytd = (
        compute_year0_ytd_step_context(
            is_mfj=is_mfj,
            beneficiary_specs=beneficiary_specs,
            initial_primary_qcd_ytd=initial_primary_qcd_ytd,
            initial_younger_qcd_ytd=initial_younger_qcd_ytd,
            initial_primary_rmd_ytd=initial_primary_rmd_ytd,
            initial_younger_rmd_ytd=initial_younger_rmd_ytd,
            initial_primary_roth_converted_ytd=initial_primary_roth_converted_ytd,
            initial_younger_roth_converted_ytd=initial_younger_roth_converted_ytd,
            initial_primary_sepp_ytd=initial_primary_sepp_ytd,
            initial_younger_sepp_ytd=initial_younger_sepp_ytd,
        )
    )
    initial_total_balance = init_acct_state.total_bal
    use_dynamic_guardrails = bool(
        norm_policy == DecumulationKeys.SPENDING_POLICY_DYNAMIC
        and val_swr_adj > 0.0
        and initial_total_balance > 0.0
    )
    withdrawal_floor_dollars = (
        target_spend * (val_floor / 100.0) if (use_dynamic_guardrails and val_floor > 0.0) else 0.0
    )
    swr_by_age: Dict[int, float] = (
        build_deterministic_guardrail_swr_schedule(
            retirement_age=retirement_age,
            final_age=final_age,
            initial_total_balance=initial_total_balance,
            base_target_spend=target_spend,
            real_return=return_map if return_map is not None else scalar_real_return,
            swr_adjustment=val_swr_adj,
            change_cap_upper=val_cap_up,
            change_cap_lower=val_cap_down,
            withdrawal_floor=val_floor,
        )
        if use_dynamic_guardrails
        else {}
    )

    init_roth_plus_hsa = roth_bal + initial_hsa_bal
    req_tier = normalize_dp_precision(dp_precision, strict=True)
    tier_cfg = resolve_dp_precision_config(req_tier)
    tight_env = compute_tight_dp_grid_envelopes(
        trad_bal=trad_bal,
        roth_bal=init_roth_plus_hsa,
        cash_bal=cash_bal,
        retirement_age=retirement_age,
        final_age=final_age,
        current_year=effective_current_year,
        real_return=(return_map if return_map is not None else scalar_real_return),
        profile=profile,
        schedules=schedules,
        do_conversions=do_conversions,
        spending_policy=norm_policy,
        swr_adjustment=val_swr_adj,
        withdrawal_floor=val_floor,
        initial_ben_balances=init_ben_bal_map,
        initial_ben_rmd_bases=init_ben_rmd_base_map,
        initial_primary_sepp=initial_primary_sepp,
        initial_spouse_sepp=initial_spouse_sepp,
        initial_primary_rmd_base=initial_primary_rmd_base,
        initial_younger_rmd_base=initial_younger_rmd_base,
        initial_primary_rmd_ytd=initial_primary_rmd_ytd,
        initial_younger_rmd_ytd=initial_younger_rmd_ytd,
        initial_primary_qcd_ytd=initial_primary_qcd_ytd,
        initial_younger_qcd_ytd=initial_younger_qcd_ytd,
        initial_primary_sepp_ytd=initial_primary_sepp_ytd,
        initial_younger_sepp_ytd=initial_younger_sepp_ytd,
    )

    is_default_max_trad = grid_max_trad == DEFAULT_GRID_MAX_TRAD
    is_default_max_roth = grid_max_roth == DEFAULT_GRID_MAX_ROTH
    is_default_max_cash = grid_max_cash == DEFAULT_GRID_MAX_CASH
    is_default_step_trad = grid_step_trad == DEFAULT_GRID_STEP_TRAD
    is_default_step_roth = grid_step_roth == DEFAULT_GRID_STEP_ROTH
    is_default_step_cash = grid_step_cash == DEFAULT_GRID_STEP_CASH
    is_default_corridor_hw = corridor_half_width == DEFAULT_CORRIDOR_HALF_WIDTH
    is_default_corridor_step = corridor_step_size == DEFAULT_CORRIDOR_STEP_SIZE
    use_canonical_grid = bool(
        is_default_max_trad
        and is_default_max_roth
        and is_default_max_cash
        and is_default_step_trad
        and is_default_step_roth
        and is_default_step_cash
    )

    cur_max_trad = tight_env.max_trad if is_default_max_trad else float(grid_max_trad)
    cur_max_roth = tight_env.max_roth if is_default_max_roth else float(grid_max_roth)
    cur_max_cash = tight_env.max_cash if is_default_max_cash else float(grid_max_cash)

    cur_step_trad = (
        tier_cfg.resolve_trad_step(cur_max_trad, do_conversions=do_conversions)
        if is_default_step_trad
        else max(float(grid_step_trad), cur_max_trad / 100.0)
    )
    cur_step_roth = (
        tier_cfg.resolve_roth_step(
            cur_max_roth,
            do_conversions=do_conversions,
            is_short_pre65_bridge=tight_env.is_short_pre65_bridge,
        )
        if is_default_step_roth
        else max(float(grid_step_roth), cur_max_roth / 100.0)
    )
    cur_step_cash = (
        tier_cfg.resolve_cash_step(cur_max_cash, do_conversions=do_conversions)
        if is_default_step_cash
        else max(float(grid_step_cash), cur_max_cash / 50.0)
    )
    use_fine_roth_knee = bool(tight_env.has_aca_bridge and is_default_step_roth)
    has_meaningful_roth = bool(init_roth_plus_hsa >= 10_000.0)

    built_prim_sepp, built_sp_sepp = build_owner_sepp_schedules(
        trad_primary_bal=init_acct_state.trad_primary_bal + p_sepp_ytd_0,
        primary_age=retirement_age,
        trad_younger_bal=init_acct_state.trad_younger_bal + y_sepp_ytd_0,
        spouse_age=profile.spouse_age_at(retirement_age),
        enable_sepp=enable_sepp,
    )
    init_prim_sepp_eff = (
        initial_primary_sepp if initial_primary_sepp is not None else built_prim_sepp
    )
    init_sp_sepp_eff = initial_spouse_sepp if initial_spouse_sepp is not None else built_sp_sepp
    exact_sepp_limit = float(
        (init_prim_sepp_eff.annual_amount if init_prim_sepp_eff is not None else 0.0)
        + (init_sp_sepp_eff.annual_amount if init_sp_sepp_eff is not None else 0.0)
    )
    precomputed_naive_res: Optional[List[AnnualTrajectoryRow]] = None
    retiree_eff_tax_rate = 0.0
    if is_self_goal:
        precomputed_naive_res = _run_naive_baseline(exact_sepp_limit)
        retiree_eff_tax_rate = compute_retiree_effective_tax_rate(precomputed_naive_res)
        eff_goal, dp_trad_tax_rate, dp_roth_factor = resolve_dp_terminal_valuation(
            scalar_real_return,
            legacy_tax_rate,
            optimization_goal=optimization_goal,
            retiree_eff_tax_rate=retiree_eff_tax_rate,
        )
        profile = replace(profile, legacy_tax_rate=dp_trad_tax_rate)
    sp_ret_age_0 = profile.spouse_age_at(retirement_age)
    prim_u60_unlocked = (retirement_age < ROTH_PENALTY_FREE_AGE) and not (
        enable_sepp
        and init_prim_sepp_eff is not None
        and init_prim_sepp_eff.is_in_lock_in(retirement_age)
    )
    sp_u60_unlocked = (
        is_mfj
        and sp_ret_age_0 is not None
        and (sp_ret_age_0 < ROTH_PENALTY_FREE_AGE)
        and not (
            enable_sepp
            and init_sp_sepp_eff is not None
            and init_sp_sepp_eff.is_in_lock_in(sp_ret_age_0)
        )
    )
    if (
        do_conversions
        and (prim_u60_unlocked or sp_u60_unlocked)
        and init_acct_state.roth_contrib_basis is None
        and not init_acct_state.unseasoned_conversions
    ):
        init_acct_state = replace(init_acct_state, roth_contrib_basis=max(0.0, float(roth_bal)))

    net_spend_by_age_s2: Dict[int, float] = {}
    net_spend_by_year_s2: Dict[int, float] = {}
    for a_ns in range(retirement_age, final_age):
        sp_ns = schedules.spend_at_age(a_ns)
        if use_dynamic_guardrails and a_ns > retirement_age:
            est_w_ns = initial_total_balance * (
                max(0.0, (1.0 + scalar_real_return) - swr_by_age[retirement_age])
                ** (a_ns - retirement_age)
            )
            sp_ns = float(
                resolve_guardrail_year_spend(
                    compute_guardrail_target_spend(
                        est_w_ns, swr_by_age[a_ns], withdrawal_floor_dollars
                    ),
                    target_spend,
                    sp_ns,
                )
            )
        inflow_ns = (
            schedules.ss_at_age(a_ns, profile)
            + schedules.pension_at_age(a_ns, profile)
            + schedules.supplemental_at_age(a_ns)
            + schedules.nontaxable_at_age(a_ns)
        )
        ns_val = max(0.0, sp_ns - inflow_ns)
        net_spend_by_age_s2[a_ns] = ns_val
        net_spend_by_year_s2[effective_current_year + (a_ns - retirement_age)] = ns_val

    win_specs: List[WindowYearSpec] = []
    post_ben_age: int = final_age
    if has_expiring_ben_trad and precomputed_4d_window is None:
        max_ben_fy = max(
            int(s.final_year) for s in expiring_trad_specs if s.final_year is not None
        )
        last_plan_yr = effective_current_year + (final_age - retirement_age) - 1
        win_end_yr = min(max_ben_fy, last_plan_yr)
        if win_end_yr >= effective_current_year:
            sim_aux_bals = {
                s.account_id: float(init_ben_bal_map.get(s.account_id, 0.0))
                for s in beneficiary_specs
                if s.account_id not in expiring_trad_ids
            }
            n_win_yrs = win_end_yr - effective_current_year + 1
            for w_i in range(n_win_yrs):
                w_yr = effective_current_year + w_i
                w_age = retirement_age + w_i
                w_r = (
                    float(return_map.get(w_age, scalar_real_return))
                    if return_map is not None
                    else scalar_real_return
                )
                w_r1 = (
                    float(return_map.get(w_age + 1, scalar_real_return))
                    if return_map is not None
                    else scalar_real_return
                )
                w_r2 = (
                    float(return_map.get(w_age + 2, scalar_real_return))
                    if return_map is not None
                    else scalar_real_return
                )
                w_fs, w_hh, w_stat_age, _w_by, w_pa, w_sa = profile.survivor_status_at(w_age)
                w_n_sen = profile.num_seniors_at_age(w_age)
                if (w_age + 2) < final_age:
                    w_lb_fs2 = profile.survivor_status_at(w_age + 2)[0]
                    w_lb_sen2 = profile.num_seniors_at_age(w_age + 2)
                else:
                    w_lb_fs2 = w_fs
                    w_lb_sen2 = 0
                w_sp_age = profile.spouse_age_at(w_age)
                w_is_surv = bool(is_mfj and (w_pa != w_sa))
                w_oa_p = w_stat_age if w_is_surv else w_age
                w_oa_y = w_stat_age if w_is_surv else (w_sp_age if w_sp_age is not None else w_age)
                w_p_locked = bool(
                    enable_sepp
                    and w_pa
                    and init_prim_sepp_eff is not None
                    and init_prim_sepp_eff.is_in_lock_in(w_oa_p)
                )
                w_y_locked = bool(
                    enable_sepp
                    and is_mfj
                    and w_sa
                    and init_sp_sepp_eff is not None
                    and init_sp_sepp_eff.is_in_lock_in(w_oa_y)
                )
                w_allow_conv = bool(
                    do_conversions and ((not w_p_locked) or (is_mfj and not w_y_locked))
                )
                br_pay = 0.0
                st_rmd = 0.0
                for s in beneficiary_specs:
                    if s.account_id in expiring_trad_ids:
                        continue
                    sb_a = sim_aux_bals.get(s.account_id, 0.0)
                    gb_a = max(0.0, sb_a * (1.0 + w_r))
                    div_a = calculate_beneficiary_rmd_divisor(
                        rule=s.rule,
                        tax_year=w_yr,
                        beneficiary_birth_year=profile.beneficiary_birth_year_for(
                            s.owner, s.beneficiary_birth_year
                        ),
                        death_year=s.death_year,
                        final_year=s.final_year,
                        recalc_spouse=s.recalc_spouse,
                        initial_divisor_override=s.initial_divisor_override,
                    )
                    is_f_a = bool(s.final_year is not None and w_yr >= s.final_year)
                    if gb_a <= 1e-9 or div_a is None:
                        m_a = 0.0
                    elif is_f_a or div_a <= 1.0 + 1e-9:
                        m_a = gb_a
                    else:
                        ytd_aux_off = (
                            (s.ytd_rmd_withdrawn + s.eligible_ytd_qcd_distributed)
                            if w_i == 0
                            else 0.0
                        )
                        rb_a = (
                            init_ben_rmd_base_map.get(s.account_id, sb_a + ytd_aux_off)
                            if w_i == 0
                            else sb_a
                        )
                        m_a = min(gb_a, max(0.0, (max(0.0, rb_a) / div_a) - ytd_aux_off))
                    sim_aux_bals[s.account_id] = max(0.0, gb_a - m_a)
                    if s.tax_type == ACCOUNT_TYPE_ROTH:
                        br_pay += m_a
                    else:
                        st_rmd += m_a
                w_q1, w_q2 = schedules.qcd_at_age(w_age)
                win_specs.append(
                    WindowYearSpec(
                        cal_year=w_yr, age=w_age, spouse_age=w_sp_age, is_working=False,
                        earned_income=0.0, pension_income=schedules.pension_at_age(w_age, profile),
                        ss_income=schedules.ss_at_age(w_age, profile),
                        supplemental_income=schedules.supplemental_at_age(w_age),
                        nontaxable_inflow=schedules.nontaxable_at_age(w_age),
                        target_spend=schedules.spend_at_age(w_age), r_ret=w_r,
                        market_premium=market_premium, allow_roth_conversion=w_allow_conv,
                        filing_status=w_fs, household_size=w_hh, num_seniors=w_n_sen,
                        lookback_seniors_t2=w_lb_sen2, lookback_fs_t2=w_lb_fs2,
                        irmaa_disc_2=max(1e-6, (1.0 + w_r1) * (1.0 + w_r2)),
                        ben_roth_mandatory_payout=br_pay, stretch_ben_trad_rmd=st_rmd,
                        stat_age=w_stat_age, planned_qcd_primary=w_q1, planned_qcd_younger=w_q2,
                        primary_qcd_ytd=(initial_primary_qcd_ytd if w_i == 0 else 0.0),
                        younger_qcd_ytd=(initial_younger_qcd_ytd if w_i == 0 else 0.0),
                        primary_rmd_ytd=(initial_primary_rmd_ytd if w_i == 0 else 0.0),
                        younger_rmd_ytd=(initial_younger_rmd_ytd if w_i == 0 else 0.0),
                        primary_roth_converted_ytd=(initial_primary_roth_converted_ytd if w_i == 0 else 0.0),
                        younger_roth_converted_ytd=(initial_younger_roth_converted_ytd if w_i == 0 else 0.0),
                        primary_sepp_ytd=(p_sepp_ytd_0 if w_i == 0 else 0.0),
                        younger_sepp_ytd=(y_sepp_ytd_0 if w_i == 0 else 0.0),
                        primary_rmd_base_override=(initial_primary_rmd_base if w_i == 0 else None),
                        younger_rmd_base_override=(initial_younger_rmd_base if w_i == 0 else None),
                        primary_emp_rmd_base_override=(initial_primary_emp_rmd_base if w_i == 0 else None),
                        younger_emp_rmd_base_override=(initial_younger_emp_rmd_base if w_i == 0 else None),
                        primary_emp_rmd_ytd=(initial_primary_emp_rmd_ytd if w_i == 0 else None),
                        younger_emp_rmd_ytd=(initial_younger_emp_rmd_ytd if w_i == 0 else None),
                        realized_ordinary_income_ytd=(yr0_realized_ord_ytd if w_i == 0 else 0.0),
                        partner_active=bool(is_mfj and w_pa and w_sa),
                        survivor_is_p2=bool(is_mfj and w_sa and not w_pa),
                    )
                )
            post_ben_age = min(final_age, retirement_age + n_win_yrs)

    max_retries = 3
    for retry in range(max_retries + 1):
        try:
            eff_roth_knee, eff_roth_fine_step = tier_cfg.resolve_fine_roth_knee(
                cur_max_roth=cur_max_roth,
                cur_step_roth=cur_step_roth,
                cur_step_trad=cur_step_trad,
                has_aca_bridge=use_fine_roth_knee,
                has_meaningful_roth=has_meaningful_roth,
            )
            eff_s1_roth_basis = (
                min(max(0.0, float(roth_bal)), max(0.0, float(initial_roth_contrib_basis or 0.0)))
                if (initial_roth_contrib_basis is not None or bool(initial_unseasoned_conversions))
                else max(0.0, float(roth_bal))
            )
            stage1_kwargs: Dict[str, Any] = {
                "retirement_age": retirement_age, "final_age": final_age,
                "target_spend": target_spend, "real_return": scalar_real_return,
                "ss_benefit": ss_benefit, "ss_start_age": ss_benefit_start_age,
                "spouse_ss_benefit": eff_spouse_ss_benefit, "spouse_ss_start_age": eff_spouse_ss_start_age,
                "younger_spouse_trad_share": eff_younger_trad_share,
                "household_size": household_size, "state": state, "filing_status": norm_fs,
                "market_premium": market_premium, "spouse_age_diff": eff_spouse_age_diff,
                "cash_percent_cash": cash_percent_cash,
                "taxable_interest_yield_rate": taxable_interest_yield_rate,
                "avoid_medicaid": avoid_medicaid_for_non_seniors,
                "legacy_tax_rate": legacy_tax_rate, "optimization_goal": eff_goal,
                "roth_heir_factor": dp_roth_factor, "retiree_eff_tax_rate": retiree_eff_tax_rate,
                "grid_max_trad": cur_max_trad, "grid_max_roth": cur_max_roth, "grid_max_cash": cur_max_cash,
                "grid_step_trad": cur_step_trad, "grid_step_roth": cur_step_roth, "grid_step_cash": cur_step_cash,
                "supplemental_income": supplemental_income,
                "supplemental_income_start_age": supplemental_income_start_age,
                "supplemental_income_end_age": supplemental_income_end_age,
                "enable_sepp": enable_sepp, "initial_trad_for_sepp": trad_bal,
                "do_conversions": do_conversions, "current_year": effective_current_year,
                "state_tax_rate": state_tax_rate, "taxable_basis_pct": taxable_basis_pct,
                "inflation_rate": eff_inflation, "age_spend_schedule": norm_spend_sched,
                "age_nontaxable_inflow_schedule": norm_nontax_sched,
                "age_supplemental_income_schedule": norm_supp_sched,
                "birth_year": actual_birth_year, "spouse_birth_year": eff_spouse_birth_year,
                "roth_fine_knee": eff_roth_knee, "roth_fine_step": eff_roth_fine_step,
                "extend_senior_bonus": extend_senior_bonus, "primary_end_age": primary_end_age,
                "spouse_end_age": spouse_end_age, "initial_primary_sepp": initial_primary_sepp,
                "initial_spouse_sepp": initial_spouse_sepp,
                "initial_primary_rmd_base": initial_primary_rmd_base,
                "initial_younger_rmd_base": initial_younger_rmd_base,
                "initial_primary_emp_rmd_base": initial_primary_emp_rmd_base,
                "initial_younger_emp_rmd_base": initial_younger_emp_rmd_base,
                "prior_2yr_magi": prior_2yr_magi, "prior_1yr_magi": prior_1yr_magi,
                "spending_policy": norm_policy, "swr_adjustment": val_swr_adj,
                "change_cap_upper": val_cap_up, "change_cap_lower": val_cap_down,
                "withdrawal_floor": val_floor, "initial_total_balance": initial_total_balance,
                "ss_pia_1": ss_pia_1, "ss_pia_2": (ss_pia_2 if is_mfj else 0.0),
                "age_qcd_schedule": norm_qcd_sched,
                "primary_qcd_ineligible_share": primary_qcd_ineligible_share,
                "younger_qcd_ineligible_share": younger_qcd_ineligible_share,
                "initial_primary_qcd_ytd": initial_primary_qcd_ytd,
                "initial_younger_qcd_ytd": initial_younger_qcd_ytd,
                "initial_primary_rmd_ytd": initial_primary_rmd_ytd,
                "initial_younger_rmd_ytd": initial_younger_rmd_ytd,
                "initial_primary_emp_rmd_ytd": initial_primary_emp_rmd_ytd,
                "initial_younger_emp_rmd_ytd": initial_younger_emp_rmd_ytd,
                "initial_primary_roth_converted_ytd": initial_primary_roth_converted_ytd,
                "initial_younger_roth_converted_ytd": initial_younger_roth_converted_ytd,
                "initial_primary_sepp_ytd": initial_primary_sepp_ytd,
                "initial_younger_sepp_ytd": initial_younger_sepp_ytd,
                "initial_realized_ordinary_income_ytd": yr0_realized_ord_ytd,
                "local_tax_rate": local_tax_rate,
                "flat_state_tax_rate_override": flat_state_tax_rate_override,
                "future_state": future_state, "future_state_year": future_state_year,
                "schedule_a": schedule_a, "schedule_a_by_year": schedule_a_by_year,
                "extend_salt_cap": extend_salt_cap,
                "asset_location_mode": profile.asset_location_mode,
                "w_stock": profile.w_stock, "w_bond": profile.w_bond, "w_cash": profile.w_cash,
                "r_bond": profile.r_bond, "r_cash": profile.r_cash,
                "y_bond": profile.y_bond, "y_cash": profile.y_cash,
                "y_stock_div": profile.y_stock_div,
                "initial_roth_contrib_basis": eff_s1_roth_basis, "user_timezone": user_timezone,
            }

            stage1_provider, ben4d_provider = get_registered_dp_tensor_cache_providers()
            ben4d_probe_kwargs: Optional[Dict[str, Any]] = (
                {
                    "year_specs": win_specs, "profile": profile,
                    "expiring_trad_specs": expiring_trad_specs,
                    "init_trad_bal": trad_bal, "init_roth_bal": init_roth_plus_hsa,
                    "init_cash_bal": cash_bal, "init_ben_balances": init_ben_bal_map,
                    "init_rmd_bases": init_ben_rmd_base_map, "post_ben_age": post_ben_age,
                    "grid_t_3d_max": cur_max_trad, "grid_r_3d_max": cur_max_roth,
                    "grid_c_3d_max": cur_max_cash, "legacy_tax_rate": legacy_tax_rate,
                    "roth_heir_factor": dp_roth_factor, "optimization_goal": eff_goal,
                    "retiree_eff_tax_rate": retiree_eff_tax_rate,
                    "taxable_basis_pct": taxable_basis_pct,
                    "initial_roth_contrib_basis": eff_s1_roth_basis,
                    "net_spend_by_year": net_spend_by_year_s2,
                }
                if (has_expiring_ben_trad and precomputed_4d_window is None and win_specs)
                else None
            )
            if use_canonical_grid and stage1_provider is not None:
                stage1, active_tier = stage1_provider(
                    dp_precision=req_tier,
                    has_aca_bridge=use_fine_roth_knee,
                    is_short_pre65_bridge=tight_env.is_short_pre65_bridge,
                    has_meaningful_roth=has_meaningful_roth,
                    stage1_kwargs=stage1_kwargs,
                    ben4d_probe_kwargs=ben4d_probe_kwargs,
                    cancel_check=cancel_check,
                    emit_progress=emit_progress,
                )
            else:
                stage1 = solve_backward_induction(
                    **stage1_kwargs,
                    cancel_check=cancel_check,
                    emit_progress=emit_progress,
                )
                active_tier = req_tier

            active_tier_cfg = resolve_dp_precision_config(active_tier)
            eff_corridor_half_width = (
                active_tier_cfg.corridor_half_width
                if is_default_corridor_hw
                else float(corridor_half_width)
            )
            eff_corridor_step_size = (
                active_tier_cfg.corridor_step_size
                if is_default_corridor_step
                else float(corridor_step_size)
            )
            n_t_4d, n_r_4d, n_c_4d, n_b_4d = active_tier_cfg.ben_4d_dims

            grid_t = stage1["grid_trad"]
            grid_r = stage1["grid_roth"]
            grid_c = stage1["grid_cash"]
            value_tables = stage1["value_tables"]
            policy_tables = stage1["policy_tables"]
            trad_spend_tables = stage1.get("trad_spend_tables", {})
            preserve_stepup_tables = stage1.get("preserve_stepup_tables", {})
            trad_irmaa_rates_1d = stage1.get("trad_irmaa_tax_rate_1d", {})
            sepp_limit = exact_sepp_limit

            # Bounded <=10-year 4D backward window for expiring Beneficiary Traditional IRAs
            win_4d: Optional[BeneficiaryWindow4DResult] = None
            if has_expiring_ben_trad:
                if precomputed_4d_window is not None:
                    win_4d = precomputed_4d_window
                elif win_specs:
                    if use_canonical_grid and ben4d_provider is not None:
                        win_4d, _ = ben4d_provider(
                            dp_precision=active_tier, year_specs=win_specs, profile=profile,
                            expiring_trad_specs=expiring_trad_specs,
                            init_trad_bal=trad_bal, init_roth_bal=init_roth_plus_hsa,
                            init_cash_bal=cash_bal, init_ben_balances=init_ben_bal_map,
                            init_rmd_bases=init_ben_rmd_base_map,
                            v_3d_post=value_tables.get(post_ben_age),
                            grid_t_3d=grid_t, grid_r_3d=grid_r, grid_c_3d=grid_c,
                            post_ben_age=post_ben_age,
                            stage1_cache_key=stage1.get("stage1_cache_key"),
                            legacy_tax_rate=legacy_tax_rate, roth_heir_factor=dp_roth_factor,
                            optimization_goal=eff_goal,
                            retiree_eff_tax_rate=retiree_eff_tax_rate,
                            taxable_basis_pct=taxable_basis_pct,
                            initial_roth_contrib_basis=eff_s1_roth_basis,
                            net_spend_by_year=net_spend_by_year_s2,
                            cancel_check=cancel_check, emit_progress=emit_progress,
                        )
                    else:
                        win_4d = solve_beneficiary_window_4d(
                            year_specs=win_specs, profile=profile,
                            expiring_trad_specs=expiring_trad_specs,
                            init_trad_bal=trad_bal, init_roth_bal=init_roth_plus_hsa,
                            init_cash_bal=cash_bal, init_ben_balances=init_ben_bal_map,
                            init_rmd_bases=init_ben_rmd_base_map,
                            v_3d_post=value_tables.get(post_ben_age),
                            grid_t_3d=grid_t, grid_r_3d=grid_r, grid_c_3d=grid_c,
                            legacy_tax_rate=legacy_tax_rate, roth_heir_factor=dp_roth_factor,
                            optimization_goal=eff_goal,
                            retiree_eff_tax_rate=retiree_eff_tax_rate,
                            taxable_basis_pct=taxable_basis_pct,
                            n_t=n_t_4d, n_r=n_r_4d, n_c=n_c_4d, n_b=n_b_4d,
                            initial_roth_contrib_basis=eff_s1_roth_basis,
                            net_spend_by_year=net_spend_by_year_s2,
                            cancel_check=cancel_check, emit_progress=emit_progress,
                        )

            prim_sepp = init_prim_sepp_eff
            sp_sepp = init_sp_sepp_eff

            acct_state = init_acct_state
            results: List[AnnualTrajectoryRow] = []
            eff_prior_2yr = max(0.0, float(prior_2yr_magi)) if prior_2yr_magi is not None else 0.0
            eff_prior_1yr = (
                max(0.0, float(prior_1yr_magi))
                if prior_1yr_magi is not None
                else eff_prior_2yr
            )
            magi_history: Dict[int, float] = {
                retirement_age - 1: eff_prior_1yr,
                retirement_age - 2: eff_prior_2yr,
            }

            for idx, age in enumerate(range(retirement_age, final_age)):
                if cancel_check is not None:
                    cancel_check()
                check_progress_cancelled()
                cal_year = effective_current_year + idx
                yr_return = (
                    float(return_map.get(age, scalar_real_return))
                    if return_map is not None
                    else scalar_real_return
                )

                # Intentional simplification (<1% impact): Stage 1 pools HSA onto R_grid while
                # Stage 2 enforces exact qualified medical ceilings on AccountState.hsa_bal.
                curr_roth_plus_hsa = acct_state.roth_bal + acct_state.hsa_bal
                if (
                    acct_state.trad_bal > (cur_max_trad + MARGIN)
                    or curr_roth_plus_hsa > (cur_max_roth + MARGIN)
                    or acct_state.taxable_bal > (cur_max_cash + MARGIN)
                ):
                    raise GridCeilingExceededException(
                        trad_exceeded=(acct_state.trad_bal > (cur_max_trad + MARGIN)),
                        roth_exceeded=(curr_roth_plus_hsa > (cur_max_roth + MARGIN)),
                        cash_exceeded=(acct_state.taxable_bal > (cur_max_cash + MARGIN)),
                        details={
                            DecumulationKeys.AGE: age,
                            "curr_trad": acct_state.trad_bal,
                            "max_trad": cur_max_trad,
                            "curr_roth": curr_roth_plus_hsa,
                            "max_roth": cur_max_roth,
                            "curr_cash": acct_state.taxable_bal,
                            "max_cash": cur_max_cash,
                        },
                    )

                lookback_m = magi_history.get(age - 2, 0.0)
                p_rmd_ovr = initial_primary_rmd_base if idx == 0 else None
                y_rmd_ovr = initial_younger_rmd_base if idx == 0 else None
                if use_dynamic_guardrails:
                    dyn_base_yr = (
                        target_spend
                        if idx == 0
                        else float(
                            compute_guardrail_target_spend(
                                acct_state.total_bal, swr_by_age[age], withdrawal_floor_dollars
                            )
                        )
                    )
                    yr_spend_override: Optional[float] = float(
                        resolve_guardrail_year_spend(
                            dyn_base_yr, target_spend, schedules.spend_at_age(age)
                        )
                    )
                else:
                    yr_spend_override = None

                zero_conv_inputs = schedules.build_year_inputs(
                    year=cal_year,
                    age=age,
                    profile=profile,
                    r_trad=yr_return,
                    r_roth=yr_return,
                    r_taxable=yr_return,
                    lookback_magi=lookback_m,
                    sepp_limit=sepp_limit,
                    planned_conversion=0.0,
                    planned_ben_trad_withdrawal=0.0,
                    target_spend_override=yr_spend_override,
                    primary_sepp_schedule=prim_sepp,
                    spouse_sepp_schedule=sp_sepp,
                    primary_rmd_base_override=p_rmd_ovr,
                    younger_rmd_base_override=y_rmd_ovr,
                    primary_emp_rmd_base_override=(initial_primary_emp_rmd_base if idx == 0 else None),
                    younger_emp_rmd_base_override=(initial_younger_emp_rmd_base if idx == 0 else None),
                    ben_rmd_base_overrides=(initial_ben_rmd_bases if idx == 0 else None),
                    primary_qcd_ytd=(initial_primary_qcd_ytd if idx == 0 else 0.0),
                    younger_qcd_ytd=(initial_younger_qcd_ytd if idx == 0 else 0.0),
                    primary_rmd_ytd=(initial_primary_rmd_ytd if idx == 0 else 0.0),
                    younger_rmd_ytd=(initial_younger_rmd_ytd if idx == 0 else 0.0),
                    primary_emp_rmd_ytd=(initial_primary_emp_rmd_ytd if idx == 0 else None),
                    younger_emp_rmd_ytd=(initial_younger_emp_rmd_ytd if idx == 0 else None),
                    primary_roth_converted_ytd=(
                        initial_primary_roth_converted_ytd if idx == 0 else 0.0
                    ),
                    younger_roth_converted_ytd=(
                        initial_younger_roth_converted_ytd if idx == 0 else 0.0
                    ),
                    primary_sepp_ytd=(p_sepp_ytd_0 if idx == 0 else 0.0),
                    younger_sepp_ytd=(y_sepp_ytd_0 if idx == 0 else 0.0),
                    realized_ordinary_income_ytd=(yr0_realized_ord_ytd if idx == 0 else 0.0),
                    apply_ytd_offsets=(idx == 0 and has_yr0_ytd),
                )

                baseline_state, baseline_row = execute_annual_decumulation_step(
                    acct_state, zero_conv_inputs, profile
                )

                if baseline_row.depleted:
                    logger.info(
                        "Insolvency detected at Age %d during forward tube corridor playback.", age
                    )
                    results.append(baseline_row)
                    magi_history[age] = baseline_row.agi
                    for rem_idx, rem_age in enumerate(range(age + 1, final_age), start=1):
                        rem_cal_year = cal_year + rem_idx
                        rem_return = (
                            float(return_map.get(rem_age, scalar_real_return))
                            if return_map is not None
                            else scalar_real_return
                        )
                        rem_lookback = magi_history.get(rem_age - 2, target_spend)
                        rem_spend_override: Optional[float] = (
                            float(
                                resolve_guardrail_year_spend(
                                    withdrawal_floor_dollars,
                                    target_spend,
                                    schedules.spend_at_age(rem_age),
                                )
                            )
                            if use_dynamic_guardrails
                            else None
                        )
                        rem_inputs = schedules.build_year_inputs(
                            year=rem_cal_year,
                            age=rem_age,
                            profile=profile,
                            r_trad=rem_return,
                            r_roth=rem_return,
                            r_taxable=rem_return,
                            lookback_magi=rem_lookback,
                            sepp_limit=0.0,
                            planned_conversion=0.0,
                            target_spend_override=rem_spend_override,
                        )
                        acct_state, rem_row = execute_depleted_year_step(rem_inputs, profile)
                        magi_history[rem_age] = rem_row.agi
                        results.append(rem_row)
                    break

                max_conv = (
                    _compute_convertible_trad_ceiling(
                        acct_state,
                        zero_conv_inputs,
                        profile,
                        baseline_row,
                        enforce_penalty_free_age=False,
                    )
                    if do_conversions
                    else 0.0
                )

                eff_fs_now, eff_hh_now, stat_age_now, _by_now, prim_alive_now, sp_alive_now = (
                    profile.survivor_status_at(age)
                )
                is_survivor_now = bool(is_mfj and (prim_alive_now != sp_alive_now))
                spouse_age_now = profile.spouse_age_at(age)
                owner_age_p_now = stat_age_now if is_survivor_now else age
                owner_age_y_now = (
                    stat_age_now
                    if is_survivor_now
                    else (spouse_age_now if spouse_age_now is not None else age)
                )
                prim_locked_now = bool(
                    enable_sepp
                    and prim_alive_now
                    and prim_sepp is not None
                    and prim_sepp.is_in_lock_in(owner_age_p_now)
                )
                sp_locked_now = bool(
                    enable_sepp
                    and is_mfj
                    and sp_alive_now
                    and sp_sepp is not None
                    and sp_sepp.is_in_lock_in(owner_age_y_now)
                )
                all_locked_now = bool(prim_locked_now and (not is_mfj or sp_locked_now))
                pen_p_now = ROTH_PENALTY_FREE_AGE if not prim_alive_now else owner_age_p_now
                pen_y_now = (
                    ROTH_PENALTY_FREE_AGE if (is_mfj and not sp_alive_now) else owner_age_y_now
                )
                both_under_60_now = owner_age_p_now < ROTH_PENALTY_FREE_AGE and (
                    not is_mfj or owner_age_y_now < ROTH_PENALTY_FREE_AGE
                )
                can_ration_bridge = bool(
                    do_conversions
                    and both_under_60_now
                    and (not all_locked_now)
                    and acct_state.trad_bal > 1e-2
                    and (acct_state.taxable_bal > 1e-2 or acct_state.roth_bal > 1e-2)
                )
                post60_p_ok_now = (pen_p_now >= ROTH_PENALTY_FREE_AGE) and (not prim_locked_now)
                post60_y_ok_now = (
                    is_mfj and (pen_y_now >= ROTH_PENALTY_FREE_AGE) and (not sp_locked_now)
                )
                any_post60_owner_now = (pen_p_now >= ROTH_PENALTY_FREE_AGE) or (
                    is_mfj and not is_survivor_now and pen_y_now >= ROTH_PENALTY_FREE_AGE
                )
                grown_tax_now = max(
                    0.0,
                    acct_state.taxable_bal * (1.0 + baseline_row.r_taxable)
                    + zero_conv_inputs.nontaxable_inflow,
                )
                grown_bas_now = (
                    acct_state.taxable_basis
                    + baseline_row.taxable_interest
                    + baseline_row.taxable_qualified_dividends
                    + zero_conv_inputs.nontaxable_inflow
                )
                actual_gf_now = (
                    max(0.0, 1.0 - min(1.0, grown_bas_now / grown_tax_now))
                    if grown_tax_now > 1.0
                    else 0.0
                )
                act_st_now, _ = resolve_active_state_for_year(
                    base_state=profile.state,
                    future_state=future_state,
                    future_state_year=future_state_year,
                    tax_year=cal_year,
                )
                top_st_cg_now = resolve_state_top_ltcg_rate(act_st_now, eff_fs_now, profile)
                has_appreciated_taxable_now = bool(
                    is_heirs_goal
                    and do_conversions
                    and any_post60_owner_now
                    and grown_tax_now > 1.0
                    and (actual_gf_now * (0.238 + top_st_cg_now) > 0.85 * max(0.0, dp_roth_factor - 1.0))
                )
                can_post60_trad_spend_now = bool(
                    has_appreciated_taxable_now
                    and (post60_p_ok_now or post60_y_ok_now)
                    and acct_state.trad_bal > 1.0
                )
                can_preserve_stepup_now = bool(
                    has_appreciated_taxable_now
                    and (
                        acct_state.roth_bal > 1.0
                        or acct_state.ben_roth_bal > 1.0
                        or can_post60_trad_spend_now
                    )
                )

                rem_exp_ben_now = (
                    sum(
                        bf.end_bal
                        for bf in baseline_row.beneficiary_flows
                        if bf.account_id in expiring_trad_ids and not bf.is_final_year
                    )
                    if (win_4d is not None and cal_year <= win_4d.max_ben_final_year)
                    else 0.0
                )
                active_ben_opt = bool(
                    win_4d is not None
                    and cal_year in win_4d.v_4d_tables
                    and rem_exp_ben_now > 1e-2
                )

                if (not do_conversions and not active_ben_opt) or (
                    max_conv <= 1e-2
                    and not can_ration_bridge
                    and not active_ben_opt
                    and not can_preserve_stepup_now
                ):
                    base_roth_plus_hsa = baseline_state.roth_bal + baseline_state.hsa_bal
                    if (
                        baseline_state.trad_bal > (cur_max_trad + MARGIN)
                        or base_roth_plus_hsa > (cur_max_roth + MARGIN)
                        or baseline_state.taxable_bal > (cur_max_cash + MARGIN)
                    ):
                        raise GridCeilingExceededException(
                            trad_exceeded=(baseline_state.trad_bal > (cur_max_trad + MARGIN)),
                            roth_exceeded=(base_roth_plus_hsa > (cur_max_roth + MARGIN)),
                            cash_exceeded=(baseline_state.taxable_bal > (cur_max_cash + MARGIN)),
                            details={
                                DecumulationKeys.AGE: age,
                                "next_trad": baseline_state.trad_bal,
                                "max_trad": cur_max_trad,
                                "next_roth": base_roth_plus_hsa,
                                "max_roth": cur_max_roth,
                                "next_cash": baseline_state.taxable_bal,
                                "max_cash": cur_max_cash,
                            },
                        )
                    results.append(baseline_row)
                    magi_history[age] = baseline_row.agi
                    acct_state = baseline_state
                    prim_sepp, sp_sepp = advance_owner_sepp_schedules(
                        prim_sepp,
                        sp_sepp,
                        baseline_row,
                        profile,
                        primary_rmd_base_override=p_rmd_ovr,
                        younger_rmd_base_override=y_rmd_ovr,
                        primary_qcd_ytd=(initial_primary_qcd_ytd if idx == 0 else 0.0),
                        younger_qcd_ytd=(initial_younger_qcd_ytd if idx == 0 else 0.0),
                        primary_rmd_ytd=(initial_primary_rmd_ytd if idx == 0 else 0.0),
                        younger_rmd_ytd=(initial_younger_rmd_ytd if idx == 0 else 0.0),
                        primary_roth_converted_ytd=(
                            initial_primary_roth_converted_ytd if idx == 0 else 0.0
                        ),
                        younger_roth_converted_ytd=(
                            initial_younger_roth_converted_ytd if idx == 0 else 0.0
                        ),
                        primary_sepp_ytd=(p_sepp_ytd_0 if idx == 0 else 0.0),
                        younger_sepp_ytd=(y_sepp_ytd_0 if idx == 0 else 0.0),
                        apply_ytd_offsets=(idx == 0 and has_yr0_ytd),
                    )
                    continue

                macro_magi = trilinear_interpolate_3d(
                    grid_trad=grid_t,
                    grid_roth=grid_r,
                    grid_cash=grid_c,
                    values_3d=policy_tables[age],
                    q_trad=acct_state.trad_bal,
                    q_roth=curr_roth_plus_hsa,
                    q_cash=acct_state.taxable_bal,
                )
                if (age + 2) < final_age:
                    eff_fs_t2 = profile.survivor_status_at(age + 2)[0]
                    n_seniors_t2 = profile.num_seniors_at_age(age + 2)
                else:
                    eff_fs_t2 = eff_fs_now
                    n_seniors_t2 = 0

                trad_grown_now = acct_state.trad_bal * (1.0 + baseline_row.r_trad)
                tax_int_now = baseline_row.taxable_interest
                max_ltcg_now = (
                    max(
                        0.0,
                        acct_state.taxable_bal * (1.0 + baseline_row.r_taxable)
                        - acct_state.taxable_basis,
                    )
                    + baseline_row.taxable_qualified_dividends
                )
                statutory_cliff_magis = generate_backward_magi_candidates(
                    age=stat_age_now, trad_grown=trad_grown_now, cash_growth=tax_int_now,
                    ss_this_year=zero_conv_inputs.ss_income,
                    supplemental_income=zero_conv_inputs.supplemental_income + zero_conv_inputs.realized_ordinary_income_ytd,
                    forced_rmd=baseline_row.forced_rmd, target_spend=zero_conv_inputs.target_spend,
                    filing_status=eff_fs_now, household_size=eff_hh_now, state=profile.state,
                    avoid_medicaid=avoid_medicaid_for_non_seniors,
                    spouse_age_diff=eff_spouse_age_diff if not is_survivor_now else 0,
                    market_premium=market_premium, tax_year=cal_year, extend_senior_bonus=extend_senior_bonus,
                    irmaa_lookback_seniors=n_seniors_t2, irmaa_lookback_filing_status=eff_fs_t2,
                    max_ltcg=max_ltcg_now, inflation_rate=eff_inflation, local_tax_rate=local_tax_rate,
                    flat_state_tax_rate_override=flat_state_tax_rate_override,
                    future_state=future_state, future_state_year=future_state_year,
                    schedule_a=profile.schedule_a_for_year(cal_year), extend_salt_cap=extend_salt_cap,
                )

                # Candidate 4-tuples `(conv, tw, ben_vol, preserve_stepup)`
                cand_actions: List[Tuple[float, float, float, bool]] = [(0.0, 0.0, 0.0, False)]
                pre_eval_actions: Dict[
                    Tuple[float, float, float, bool], Tuple[AccountState, AnnualTrajectoryRow]
                ] = {(0.0, 0.0, 0.0, False): (baseline_state, baseline_row)}
                direct_fed_ord_convs: List[float] = []
                yr_sched_a_now = profile.schedule_a_for_year(cal_year)
                if (
                    max_conv > 1e-2
                    and do_conversions
                    and (baseline_row.realized_ltcg > 1e-2 or yr_sched_a_now is not None)
                ):
                    n_sr_now = profile.num_seniors_at_age(age)
                    eff_sr_fed_now = min(n_sr_now, 2 if eff_fs_now == FILING_STATUS_MARRIED_JOINT else 1) if n_sr_now > 0 else 0
                    std_ded_now = STANDARD_DEDUCTION[eff_fs_now] + (
                        AGE_65_ADD_ON[eff_fs_now] * eff_sr_fed_now if eff_sr_fed_now > 0 else 0.0
                    )
                    base_ord_now = (
                        baseline_row.forced_rmd
                        + baseline_row.w_trad
                        + baseline_row.paid_trad
                        + baseline_row.ben_voluntary_draw
                        + zero_conv_inputs.pension_income
                        + zero_conv_inputs.supplemental_income
                        + zero_conv_inputs.realized_ordinary_income_ytd
                        + baseline_row.taxable_interest
                        + baseline_row.taxable_ss
                    )
                    sr_bonus_now = (
                        calculate_senior_bonus(
                            0.0, eff_fs_now, eff_sr_fed_now, tax_year=cal_year,
                            extend_senior_bonus=extend_senior_bonus, inflation_rate=eff_inflation,
                        )
                        if eff_sr_fed_now > 0
                        else 0.0
                    )
                    ded_cands_now = (
                        (std_ded_now, std_ded_now + sr_bonus_now)
                        if sr_bonus_now > 0.0
                        else (std_ded_now,)
                    )
                    for _br_rate, br_lim in FEDERAL_INCOME_BRACKETS[eff_fs_now]:
                        if br_lim != float("inf"):
                            for ded_cand in ded_cands_now:
                                raw_c_br = float(br_lim + ded_cand - MARGIN - base_ord_now)
                                if raw_c_br > 0.0:
                                    c_br = math.floor(raw_c_br * 10000.0) / 10000.0
                                    if 0.0 < c_br <= max_conv:
                                        direct_fed_ord_convs.append(c_br)

                def _collect_solvent_convs(
                    max_c_lim: float, base_in_c: YearCashFlowInputs, base_rw_c: AnnualTrajectoryRow,
                    tw_tag: float, ps_tag: bool, include_corridor: bool, extra_seeds: Tuple[float, ...] = (),
                ) -> List[float]:
                    mc_st, mc_rw = execute_annual_decumulation_step(
                        acct_state, replace(base_in_c, planned_conversion=max_c_lim), profile
                    )
                    if mc_rw.depleted:
                        paid_nt = (
                            mc_rw.paid_from_inflow + mc_rw.paid_hsa_med + mc_rw.paid_taxable
                            + mc_rw.paid_roth + mc_rw.paid_ben_extra
                        )
                        c_solv = max(0.0, max_c_lim - max(0.0, mc_rw.total_friction - paid_nt - mc_rw.paid_trad) - 0.05)
                        if c_solv <= 1e-2:
                            return [0.0]
                        if c_solv < max_c_lim - 1e-2:
                            mc_st, mc_rw = execute_annual_decumulation_step(
                                acct_state, replace(base_in_c, planned_conversion=c_solv), profile
                            )
                    if mc_rw.depleted:
                        eff_mc, ceil_m = max(1e-2, c_solv), float("inf")
                    else:
                        eff_mc = min(max_c_lim, mc_rw.actual_conversion)
                        mc_r2 = round(eff_mc, 2)
                        if abs(mc_r2 - eff_mc) <= 1e-4:
                            pre_eval_actions[(mc_r2, tw_tag, 0.0, ps_tag)] = (mc_st, mc_rw)
                        if eff_mc <= 1e-2:
                            return [0.0]
                        ceil_m = mc_rw.magi
                    macro_c = (
                        round(eff_mc, 4) if (not mc_rw.depleted and macro_magi >= ceil_m - 1e-3)
                        else _map_target_magi_core(
                            macro_magi, acct_state, base_in_c, profile, baseline_row=base_rw_c,
                            enforce_penalty_free_age=False, max_conv_override=eff_mc, fast_stepup_secant=ps_tag,
                        )[0]
                    )
                    out_c: List[float] = [0.0, round(min(eff_mc, macro_c), 2)]
                    for s_c in extra_seeds:
                        if 0.0 < s_c <= eff_mc + 1e-2:
                            out_c.append(min(round(eff_mc, 4), s_c))
                    if include_corridor and eff_corridor_step_size > 0.0:
                        c_lo, c_hi = max(0.0, macro_c - eff_corridor_half_width), min(eff_mc, macro_c + eff_corridor_half_width)
                        if c_hi >= c_lo:
                            out_c.extend(
                                round(float(c), 2)
                                for c in np.arange(c_lo, c_hi + eff_corridor_step_size, eff_corridor_step_size)
                                if 0.0 <= c <= eff_mc + 1e-2
                            )
                    can_analytic_ps = bool(
                        ps_tag and stat_age_now >= SENIOR_AGE
                        and acct_state.roth_contrib_basis is None and not acct_state.unseasoned_conversions
                        and (base_rw_c.w_taxable + base_rw_c.paid_taxable) <= 1e-6
                    )
                    rem_pf_r_ps = max(0.0, acct_state.roth_bal * (1.0 + base_rw_c.r_roth) - base_rw_c.w_roth) if can_analytic_ps else 0.0
                    non_ss_ps0 = base_rw_c.magi - base_rw_c.taxable_ss
                    prev_cm, prev_mm = 0.0, base_rw_c.magi
                    for cliff_magi in statutory_cliff_magis:
                        if cliff_magi <= base_rw_c.magi + 1.0:
                            continue
                        if cliff_magi >= ceil_m - 1e-3:
                            out_c.append(round(eff_mc, 4))
                            break
                        used_analytic = False
                        if can_analytic_ps:
                            t_ns_ps = (
                                invert_post65_magi_to_non_ss_income(
                                    cliff_magi - 1e-4, base_rw_c.ss_income, eff_fs_now,
                                    tax_year=cal_year, inflation_rate=eff_inflation,
                                )
                                if base_rw_c.ss_income > 0.0 else (cliff_magi - 1e-4)
                            )
                            raw_c_ps = min(eff_mc, max(0.0, t_ns_ps - non_ss_ps0))
                            if rem_pf_r_ps > (base_rw_c.total_friction + 0.55 * raw_c_ps + 5_000.0):
                                cm = round(raw_c_ps, 4)
                                prev_cm, prev_mm, used_analytic = cm, (cliff_magi - 1e-4), True
                        if not used_analytic:
                            cm, cm_m = _map_target_magi_core(
                                cliff_magi, acct_state, base_in_c, profile, baseline_row=base_rw_c,
                                enforce_penalty_free_age=False, max_conv_override=eff_mc, fast_stepup_secant=ps_tag,
                                lo_bound=(prev_cm if ps_tag else 0.0), lo_magi=(prev_mm if ps_tag else None),
                            )
                            if ps_tag and cm > prev_cm + 1e-3 and cm_m <= cliff_magi:
                                prev_cm, prev_mm = cm, cm_m
                        if 0.0 < cm <= eff_mc + 1e-2:
                            out_c.append(min(round(eff_mc, 4), cm))
                    return out_c

                if active_ben_opt and win_4d is not None:
                    cur_exp_ben_bal = sum(
                        bal for aid, bal in acct_state.beneficiary_balances if aid in expiring_trad_ids
                    )
                    macro_ben_vol = quadrilinear_interpolate_4d(
                        grid_t=win_4d.grid_t, grid_r=win_4d.grid_r, grid_c=win_4d.grid_c,
                        grid_b=win_4d.grid_b, values_4d=win_4d.policy_ben_vol_tables[cal_year],
                        q_t=acct_state.trad_bal, q_r=curr_roth_plus_hsa,
                        q_c=acct_state.taxable_bal, q_b=cur_exp_ben_bal,
                    )
                    macro_ben_vol = max(0.0, min(rem_exp_ben_now, macro_ben_vol))
                    yrs_left_win = max(1, win_4d.max_ben_final_year - cal_year + 1)
                    ben_vol_cands = [
                        0.0, round(macro_ben_vol, 2), round(rem_exp_ben_now, 2),
                        round(rem_exp_ben_now / yrs_left_win, 2),
                        round(rem_exp_ben_now * 0.25, 2),
                        round(rem_exp_ben_now * 0.50, 2),
                        round(rem_exp_ben_now * 0.75, 2),
                    ]
                    bv_lo = max(0.0, macro_ben_vol - eff_corridor_half_width)
                    bv_hi = min(rem_exp_ben_now, macro_ben_vol + eff_corridor_half_width)
                    bv_step = max(2_500.0, eff_corridor_step_size * 2.5)
                    if bv_hi >= bv_lo:
                        ben_vol_cands.extend(
                            round(float(v), 2)
                            for v in np.arange(bv_lo, bv_hi + bv_step, bv_step)
                            if 0.0 <= v <= rem_exp_ben_now
                        )
                    for cliff_magi in statutory_cliff_magis:
                        if cliff_magi > baseline_row.magi + 1.0:
                            bv_mapped = _map_magi_to_planned_ben_vol(
                                cliff_magi, rem_exp_ben_now, acct_state,
                                zero_conv_inputs, profile, baseline_row,
                            )
                            if 0.0 < bv_mapped <= rem_exp_ben_now:
                                ben_vol_cands.append(bv_mapped)
                    unique_bvs = sorted(set(ben_vol_cands))
                    cand_actions.extend((0.0, 0.0, bv, False) for bv in unique_bvs)
                    if can_preserve_stepup_now:
                        cand_actions.extend((0.0, 0.0, bv, True) for bv in unique_bvs)

                    if max_conv > 1e-2 and do_conversions:
                        macro_conv_4d = quadrilinear_interpolate_4d(
                            grid_t=win_4d.grid_t, grid_r=win_4d.grid_r, grid_c=win_4d.grid_c,
                            grid_b=win_4d.grid_b, values_4d=win_4d.policy_conv_tables[cal_year],
                            q_t=acct_state.trad_bal, q_r=curr_roth_plus_hsa,
                            q_c=acct_state.taxable_bal, q_b=cur_exp_ben_bal,
                        )
                        key_convs = [0.0, round(max(0.0, min(max_conv, macro_conv_4d)), 2)]
                        key_convs.extend(direct_fed_ord_convs)
                        for cliff_magi in statutory_cliff_magis:
                            if cliff_magi > baseline_row.magi + 1.0:
                                c_mapped = map_target_magi_to_planned_conversion(
                                    cliff_magi, acct_state, zero_conv_inputs, profile,
                                    baseline_row=baseline_row, enforce_penalty_free_age=False,
                                )
                                if 0.0 < c_mapped <= max_conv:
                                    key_convs.append(c_mapped)
                        key_bvs_for_conv = sorted(
                            set([0.0, round(macro_ben_vol, 2), round(rem_exp_ben_now, 2)])
                        )
                        for c_val in set(key_convs):
                            if c_val <= 1e-2:
                                continue
                            for bv_k in key_bvs_for_conv:
                                cand_actions.append((c_val, 0.0, bv_k, False))
                                if can_preserve_stepup_now:
                                    cand_actions.append((c_val, 0.0, bv_k, True))
                elif max_conv > 1e-2:
                    cand_convs = _collect_solvent_convs(
                        max_conv, zero_conv_inputs, baseline_row, 0.0, False,
                        include_corridor=True, extra_seeds=tuple(direct_fed_ord_convs),
                    )
                    cand_actions.extend((c_val, 0.0, 0.0, False) for c_val in set(cand_convs))

                if can_ration_bridge and not (active_ben_opt and win_4d is not None):
                    trad_bridge_ceiling = (
                        min(
                            trad_grown_now,
                            max(0.0, sepp_limit - zero_conv_inputs.primary_sepp_ytd - zero_conv_inputs.younger_sepp_ytd),
                        )
                        if (enable_sepp and sepp_limit > 0.0)
                        else trad_grown_now
                    )

                    def _map_magi_to_bridge_trad(target_m: float) -> float:
                        if target_m <= baseline_row.magi + 1e-3 or trad_bridge_ceiling <= 1e-4:
                            return 0.0
                        hi_w = min(trad_bridge_ceiling, max(0.0, target_m))
                        if hi_w <= 1e-4:
                            return 0.0
                        lo_w, best_w = 0.0, 0.0
                        for _ in range(25):
                            if (hi_w - lo_w) <= 1e-3:
                                break
                            mid_w = 0.5 * (lo_w + hi_w)
                            mid_in = replace(
                                zero_conv_inputs, planned_conversion=0.0,
                                planned_trad_withdrawal=mid_w, planned_ben_trad_withdrawal=0.0,
                            )
                            _, mid_row = execute_annual_decumulation_step(
                                acct_state, mid_in, profile
                            )
                            if mid_row.depleted or mid_row.magi > target_m:
                                hi_w = mid_w
                            else:
                                best_w = mid_w
                                lo_w = mid_w
                                if (target_m - mid_row.magi) <= 1e-2:
                                    break
                        return round(best_w, 4)

                    macro_tw = _map_magi_to_bridge_trad(macro_magi)
                    tw_lo = max(0.0, macro_tw - eff_corridor_half_width)
                    tw_hi = min(trad_bridge_ceiling, macro_tw + eff_corridor_half_width)
                    cand_tws = [0.0, macro_tw]
                    if enable_sepp and sepp_limit > 0.0:
                        cand_tws.append(round(trad_bridge_ceiling, 2))
                    if eff_corridor_step_size > 0.0 and tw_hi >= tw_lo:
                        cand_tws.extend(
                            round(float(w), 2)
                            for w in np.arange(
                                tw_lo, tw_hi + eff_corridor_step_size, eff_corridor_step_size
                            )
                            if 0.0 <= w <= trad_bridge_ceiling
                        )
                    for cliff_magi in statutory_cliff_magis:
                        if cliff_magi > baseline_row.magi + 1.0:
                            w_mapped = _map_magi_to_bridge_trad(cliff_magi)
                            if 0.0 < w_mapped <= trad_bridge_ceiling:
                                cand_tws.append(w_mapped)
                    cand_actions.extend((0.0, w_val, 0.0, False) for w_val in set(cand_tws))

                if can_preserve_stepup_now:
                    stepup_zero_inputs = replace(
                        zero_conv_inputs, preserve_taxable_for_stepup=True
                    )
                    stepup_state_0, stepup_row_0 = execute_annual_decumulation_step(
                        acct_state, stepup_zero_inputs, profile
                    )
                    cand_actions.append((0.0, 0.0, 0.0, True))
                    pre_eval_actions[(0.0, 0.0, 0.0, True)] = (stepup_state_0, stepup_row_0)
                    if not stepup_row_0.depleted:
                        has_roth_stepup_now = (acct_state.roth_bal > 1.0 or acct_state.ben_roth_bal > 1.0)
                        max_conv_ps = (
                            _compute_convertible_trad_ceiling(
                                acct_state, stepup_zero_inputs, profile, stepup_row_0,
                                enforce_penalty_free_age=False,
                            )
                            if has_roth_stepup_now
                            else 0.0
                        )
                        if max_conv_ps > 1e-2 and not (active_ben_opt and win_4d is not None):
                            ps_pref = (
                                trilinear_interpolate_3d(
                                    grid_t, grid_r, grid_c, preserve_stepup_tables[age],
                                    acct_state.trad_bal, curr_roth_plus_hsa, acct_state.taxable_bal,
                                )
                                if age in preserve_stepup_tables
                                else 0.0
                            )
                            ps_convs = _collect_solvent_convs(
                                max_conv_ps, stepup_zero_inputs, stepup_row_0, 0.0, True,
                                include_corridor=(ps_pref >= 0.20),
                            )
                            cand_actions.extend((c_ps, 0.0, 0.0, True) for c_ps in set(ps_convs))

                        avail_post60_extra = (
                            _compute_convertible_trad_ceiling(
                                acct_state, stepup_zero_inputs, profile, stepup_row_0,
                                enforce_penalty_free_age=True,
                            )
                            if can_post60_trad_spend_now
                            else 0.0
                        )
                        s1_tw_hint = (
                            trilinear_interpolate_3d(
                                grid_t, grid_r, grid_c, trad_spend_tables[age],
                                acct_state.trad_bal, curr_roth_plus_hsa, acct_state.taxable_bal,
                            )
                            if age in trad_spend_tables
                            else None
                        )
                        dedup_tw, cover_set = build_stage2_post60_stepup_pivots(
                            acct_state=acct_state,
                            stepup_zero_inputs=stepup_zero_inputs,
                            stepup_row_0=stepup_row_0,
                            profile=profile,
                            avail_post60_extra=avail_post60_extra,
                            s1_tw_hint=s1_tw_hint,
                            statutory_cliff_magis=statutory_cliff_magis,
                            pre_eval_actions=pre_eval_actions,
                            eval_step_fn=execute_annual_decumulation_step,
                            eval_step_once_fn=execute_annual_decumulation_step_once,
                            do_conversions=bool(do_conversions),
                        )
                        for tw_p in dedup_tw:
                            cand_actions.append((0.0, tw_p, 0.0, True))
                            tw_in = replace(stepup_zero_inputs, planned_trad_withdrawal=tw_p)
                            cached_tw = pre_eval_actions.get((0.0, tw_p, 0.0, True))
                            if cached_tw is None:
                                tw_st, tw_rw = execute_annual_decumulation_step(acct_state, tw_in, profile)
                                pre_eval_actions[(0.0, tw_p, 0.0, True)] = (tw_st, tw_rw)
                            else:
                                tw_st, tw_rw = cached_tw
                            if tw_p in cover_set and not tw_rw.depleted:
                                max_c_tw = _compute_convertible_trad_ceiling(
                                    acct_state, tw_in, profile, tw_rw, enforce_penalty_free_age=False,
                                )
                                if max_c_tw > 1.0:
                                    tw_convs = _collect_solvent_convs(
                                        max_c_tw, tw_in, tw_rw, tw_p, True, include_corridor=False,
                                    )
                                    cand_actions.extend(
                                        (cm_tw, tw_p, 0.0, True) for cm_tw in set(tw_convs) if cm_tw > 1.0
                                    )

                unique_actions = sorted(set(cand_actions))
                v_next = value_tables[age + 1]
                is_terminal_step = (age + 1) == final_age

                r_next_1 = (
                    float(return_map.get(age + 1, scalar_real_return))
                    if return_map is not None
                    else scalar_real_return
                )
                r_next_2 = (
                    float(return_map.get(age + 2, scalar_real_return))
                    if return_map is not None
                    else scalar_real_return
                )
                disc_1 = max(1e-6, 1.0 + r_next_1)
                disc_2 = max(1e-6, (1.0 + r_next_1) * (1.0 + r_next_2))

                pv_irmaa_t1 = 0.0
                if age >= (retirement_age + 1) and (age + 1) < final_age:
                    n_seniors_t1 = profile.num_seniors_at_age(age + 1)
                    if n_seniors_t1 > 0:
                        eff_fs_t1 = profile.survivor_status_at(age + 1)[0]
                        irmaa_t1, _ = get_irmaa_tier_cost(
                            magi_history.get(age - 1, target_spend), eff_fs_t1, n_seniors_t1
                        )
                        pv_irmaa_t1 = irmaa_t1 / disc_1

                comp_rem = 2.0 * ((1.0 + max(0.0, scalar_real_return)) ** max(1, final_age - age - 1))

                best_score = -float("inf")
                best_state: Optional[AccountState] = None
                best_row: Optional[AnnualTrajectoryRow] = None

                use_4d_next = bool(
                    win_4d is not None and (cal_year + 1) in win_4d.v_4d_tables
                )

                max_pen_age_now = (
                    max(pen_p_now, pen_y_now) if (is_mfj and not is_survivor_now) else pen_p_now
                )
                b_5yr_now = (
                    compute_pre60_5yr_spending_runway(
                        age, final_age, max_pen_age_now, net_spend_by_age_s2
                    )
                    if max_pen_age_now < ROTH_PENALTY_FREE_AGE
                    else 0.0
                )
                hor_5yr_now = (
                    max(0, min(5, ROTH_PENALTY_FREE_AGE - max_pen_age_now) - 1)
                    if max_pen_age_now < ROTH_PENALTY_FREE_AGE
                    else 0
                )

                for action_4 in unique_actions:
                    conv_cand, tw_cand, bv_cand, ps_cand = action_4
                    cached_pair = pre_eval_actions.get(action_4)
                    if cached_pair is not None:
                        cand_state, cand_row = cached_pair
                    else:
                        cand_inputs = replace(
                            zero_conv_inputs,
                            planned_conversion=conv_cand,
                            planned_trad_withdrawal=tw_cand,
                            planned_ben_trad_withdrawal=bv_cand,
                            preserve_taxable_for_stepup=ps_cand,
                        )
                        cand_state, cand_row = (
                            execute_annual_decumulation_step_once(acct_state, cand_inputs, profile)
                            if (conv_cand > 0.0 and bv_cand == 0.0)
                            else execute_annual_decumulation_step(acct_state, cand_inputs, profile)
                        )

                    if cand_row.depleted:
                        continue

                    cand_roth_plus_hsa = cand_state.roth_bal + cand_state.hsa_bal
                    if (
                        cand_state.trad_bal > (cur_max_trad + MARGIN)
                        or cand_roth_plus_hsa > (cur_max_roth + MARGIN)
                        or cand_state.taxable_bal > (cur_max_cash + MARGIN)
                    ):
                        raise GridCeilingExceededException(
                            trad_exceeded=(cand_state.trad_bal > (cur_max_trad + MARGIN)),
                            roth_exceeded=(cand_roth_plus_hsa > (cur_max_roth + MARGIN)),
                            cash_exceeded=(cand_state.taxable_bal > (cur_max_cash + MARGIN)),
                            details={
                                DecumulationKeys.AGE: age,
                                "next_trad": cand_state.trad_bal,
                                "max_trad": cur_max_trad,
                                "next_roth": cand_roth_plus_hsa,
                                "max_roth": cur_max_roth,
                                "next_cash": cand_state.taxable_bal,
                                "max_cash": cur_max_cash,
                            },
                        )

                    if is_terminal_step:
                        score = float(
                            terminal_after_tax_value(
                                cand_state.trad_bal + cand_state.ben_trad_bal,
                                cand_roth_plus_hsa + cand_state.ben_roth_bal,
                                cand_state.taxable_bal,
                                dp_trad_tax_rate,
                                dp_roth_factor,
                                is_mfj=is_mfj,
                                progressive_heir_tax=(not is_self_goal),
                                include_estate_tax=(False if is_self_goal else None),
                            )
                        )
                    else:
                        pv_irmaa_t2 = 0.0
                        if n_seniors_t2 > 0:
                            irmaa_t2, _ = get_irmaa_tier_cost(
                                cand_row.agi, eff_fs_t2, n_seniors_t2
                            )
                            pv_irmaa_t2 = irmaa_t2 / disc_2

                        recap_5yr_pv = 0.0
                        if b_5yr_now > 1e-6 and cand_state.unseasoned_conversions:
                            unseasoned_in_win = sum(
                                amt
                                for cyr, amt in cand_state.unseasoned_conversions
                                if ((cal_year + hor_5yr_now) - cyr) < 5
                            )
                            if unseasoned_in_win > 1e-6:
                                matured_in_win = sum(
                                    amt
                                    for cyr, amt in cand_state.unseasoned_conversions
                                    if ((cal_year + hor_5yr_now) - cyr) >= 5
                                )
                                base_rb = (
                                    float(cand_state.roth_contrib_basis)
                                    if cand_state.roth_contrib_basis is not None
                                    else max(
                                        0.0,
                                        cand_state.roth_bal
                                        - sum(
                                            amt for _, amt in cand_state.unseasoned_conversions
                                        ),
                                    )
                                )
                                runway_s2 = cand_state.taxable_bal + min(
                                    cand_state.roth_bal, base_rb + matured_in_win
                                )
                                recap_5yr_pv = 0.10 * min(
                                    unseasoned_in_win, max(0.0, b_5yr_now - runway_s2)
                                )

                        tot_pv_irmaa = pv_irmaa_t1 + pv_irmaa_t2 + recap_5yr_pv
                        cand_trad_tax_rate: Optional[float] = None
                        if tot_pv_irmaa > (cand_state.taxable_bal + cand_roth_plus_hsa + 1e-9):
                            w_sum = 0.0
                            r_sum = 0.0
                            if (pv_irmaa_t1 + recap_5yr_pv) > 0.0 and (age + 1) in trad_irmaa_rates_1d:
                                q_t1 = max(0.0, min(float(grid_t[-1]), cand_state.trad_bal))
                                w_t1 = pv_irmaa_t1 + recap_5yr_pv
                                r_sum += w_t1 * float(
                                    np.interp(q_t1, grid_t, trad_irmaa_rates_1d[age + 1])
                                )
                                w_sum += w_t1
                            if pv_irmaa_t2 > 0.0 and (age + 2) in trad_irmaa_rates_1d:
                                if use_dynamic_guardrails and (age + 1) < final_age:
                                    spend_t1 = float(
                                        resolve_guardrail_year_spend(
                                            compute_guardrail_target_spend(
                                                cand_state.total_bal,
                                                swr_by_age[age + 1],
                                                withdrawal_floor_dollars,
                                            ),
                                            target_spend,
                                            schedules.spend_at_age(age + 1),
                                        )
                                    )
                                else:
                                    spend_t1 = schedules.spend_at_age(age + 1)
                                q_t2 = max(
                                    0.0,
                                    min(
                                        float(grid_t[-1]),
                                        cand_state.trad_bal * (1.0 + r_next_1) - spend_t1,
                                    ),
                                )
                                r_sum += pv_irmaa_t2 * float(
                                    np.interp(q_t2, grid_t, trad_irmaa_rates_1d[age + 2])
                                )
                                w_sum += pv_irmaa_t2
                            if w_sum > 0.0:
                                cand_trad_tax_rate = r_sum / w_sum

                        eff_t, eff_r, eff_c, irmaa_unfunded = deduct_deferred_irmaa_pv_scalar(
                            cand_state.trad_bal,
                            cand_roth_plus_hsa,
                            cand_state.taxable_bal,
                            tot_pv_irmaa,
                            dp_trad_tax_rate,
                            trad_tax_rate=cand_trad_tax_rate,
                        )
                        if use_4d_next and win_4d is not None:
                            next_exp_b = sum(
                                bf.end_bal
                                for bf in cand_row.beneficiary_flows
                                if bf.account_id in expiring_trad_ids
                            )
                            score = (
                                quadrilinear_interpolate_4d(
                                    grid_t=win_4d.grid_t,
                                    grid_r=win_4d.grid_r,
                                    grid_c=win_4d.grid_c,
                                    grid_b=win_4d.grid_b,
                                    values_4d=win_4d.v_4d_tables[cal_year + 1],
                                    q_t=eff_t,
                                    q_r=eff_r,
                                    q_c=eff_c,
                                    q_b=next_exp_b,
                                )
                                - comp_rem * irmaa_unfunded
                            )
                        else:
                            score = (
                                trilinear_interpolate_3d(
                                    grid_trad=grid_t, grid_roth=grid_r, grid_cash=grid_c,
                                    values_3d=v_next, q_trad=eff_t, q_roth=eff_r, q_cash=eff_c,
                                )
                                - comp_rem * irmaa_unfunded
                            )
                        if cand_state.ben_roth_bal > 1e-2:
                            rem_y_br = max(0, final_age - 1 - age)
                            g_br, fin_cal_yr = max(0.0, 1.0 + scalar_real_return) ** rem_y_br, cal_year + rem_y_br
                            br_specs = {s.account_id: s for s in profile.beneficiary_specs if s.tax_type == ACCOUNT_TYPE_ROTH}
                            for b_aid, b_bal in cand_state.beneficiary_balances:
                                b_sp = br_specs.get(b_aid)
                                if b_sp is not None and b_bal > 1e-2:
                                    score += b_bal * g_br * (dp_roth_factor if (b_sp.final_year is None or b_sp.final_year > fin_cal_yr) else 1.0)

                    if use_dynamic_guardrails:
                        spend_comp_rem = max(0.0, 1.0 + scalar_real_return) ** (
                            final_age - 1 - age
                        )
                        score += cand_row.actual_spend * spend_comp_rem

                    if score > best_score:
                        best_score = score
                        best_state = cand_state
                        best_row = cand_row

                if best_state is None or best_row is None:
                    best_state = baseline_state
                    best_row = baseline_row

                results.append(best_row)
                magi_history[age] = best_row.agi
                acct_state = best_state
                prim_sepp, sp_sepp = advance_owner_sepp_schedules(
                    prim_sepp,
                    sp_sepp,
                    best_row,
                    profile,
                    primary_rmd_base_override=p_rmd_ovr,
                    younger_rmd_base_override=y_rmd_ovr,
                    primary_qcd_ytd=(initial_primary_qcd_ytd if idx == 0 else 0.0),
                    younger_qcd_ytd=(initial_younger_qcd_ytd if idx == 0 else 0.0),
                    primary_rmd_ytd=(initial_primary_rmd_ytd if idx == 0 else 0.0),
                    younger_rmd_ytd=(initial_younger_rmd_ytd if idx == 0 else 0.0),
                    primary_roth_converted_ytd=(
                        initial_primary_roth_converted_ytd if idx == 0 else 0.0
                    ),
                    younger_roth_converted_ytd=(
                        initial_younger_roth_converted_ytd if idx == 0 else 0.0
                    ),
                    primary_sepp_ytd=(p_sepp_ytd_0 if idx == 0 else 0.0),
                    younger_sepp_ytd=(y_sepp_ytd_0 if idx == 0 else 0.0),
                    apply_ytd_offsets=(idx == 0 and has_yr0_ytd),
                )

            # Continuous zero-conversion naive baseline domination guard (`Alpha >= 0.0`)
            has_positive_spend = target_spend > 0.0 or any(
                float(v) > 0.0 for v in (norm_spend_sched or {}).values()
            )
            total_wealth_with_nontax = (
                trad_bal
                + init_roth_plus_hsa
                + cash_bal
                + init_ben_total
                + sum(max(0.0, float(v)) for v in (norm_nontax_sched or {}).values())
            )
            if (
                (do_conversions or has_expiring_ben_trad)
                and verify_alpha_domination
                and return_map is None
                and (has_positive_spend or has_expiring_ben_trad)
                and total_wealth_with_nontax > 0.0
                and ((final_age - retirement_age) >= 1 or has_expiring_ben_trad)
            ):
                naive_res = (
                    precomputed_naive_res
                    if precomputed_naive_res is not None
                    else _run_naive_baseline(sepp_limit)
                )
                if naive_res and len(naive_res) == len(results):
                    last_opt = results[-1]
                    last_naive = naive_res[-1]
                    opt_net = float(
                        terminal_after_tax_value(
                            last_opt.trad_bal + last_opt.ben_trad_bal,
                            last_opt.roth_bal + last_opt.hsa_bal + last_opt.ben_roth_bal,
                            last_opt.taxable_bal,
                            dp_trad_tax_rate,
                            dp_roth_factor,
                            is_mfj=is_mfj,
                            progressive_heir_tax=(not is_self_goal),
                            include_estate_tax=(False if is_self_goal else None),
                        )
                    )
                    naive_net = float(
                        terminal_after_tax_value(
                            last_naive.trad_bal + last_naive.ben_trad_bal,
                            last_naive.roth_bal + last_naive.hsa_bal + last_naive.ben_roth_bal,
                            last_naive.taxable_bal,
                            dp_trad_tax_rate,
                            dp_roth_factor,
                            is_mfj=is_mfj,
                            progressive_heir_tax=(not is_self_goal),
                            include_estate_tax=(False if is_self_goal else None),
                        )
                    )
                    opt_depleted = any(r.depleted for r in results)
                    naive_depleted = any(r.depleted for r in naive_res)
                    opt_dep_age = next((r.age for r in results if r.depleted), final_age)
                    naive_dep_age = next((r.age for r in naive_res if r.depleted), final_age)
                    opt_cum_shortfall = sum(r.shortfall for r in results)
                    naive_cum_shortfall = sum(r.shortfall for r in naive_res)
                    total_conversions = sum(r.actual_conversion for r in results)
                    total_ben_vol = sum(r.ben_voluntary_draw for r in results)

                    adopt_naive = False
                    if opt_depleted and not naive_depleted:
                        adopt_naive = True
                    elif opt_depleted and naive_depleted and (
                        opt_dep_age < naive_dep_age
                        or (
                            opt_dep_age == naive_dep_age
                            and (
                                opt_cum_shortfall > naive_cum_shortfall + 1.0
                                or (
                                    total_conversions <= 1.0
                                    and total_ben_vol <= 1.0
                                    and opt_cum_shortfall >= naive_cum_shortfall - 1.0
                                )
                            )
                        )
                    ):
                        adopt_naive = True
                    elif not opt_depleted and not naive_depleted:
                        if use_dynamic_guardrails:
                            opt_real_util = opt_net + sum(
                                max(0.0, r.target_spend - r.shortfall) for r in results
                            )
                            naive_real_util = naive_net + sum(
                                max(0.0, r.target_spend - r.shortfall) for r in naive_res
                            )
                            g_fac = max(0.0, 1.0 + scalar_real_return)
                            opt_comp_util = opt_net + sum(
                                max(0.0, r.target_spend - r.shortfall)
                                * (g_fac ** (final_age - 1 - r.age))
                                for r in results
                            )
                            naive_comp_util = naive_net + sum(
                                max(0.0, r.target_spend - r.shortfall)
                                * (g_fac ** (final_age - 1 - r.age))
                                for r in naive_res
                            )
                            if (
                                naive_real_util > opt_real_util + 1.0
                                or (naive_comp_util > opt_comp_util + 1.0 and naive_net > opt_net + 1.0)
                                or (
                                    total_conversions <= 1.0
                                    and total_ben_vol <= 1.0
                                    and naive_real_util >= opt_real_util - 1.0
                                    and naive_net >= opt_net - 1.0
                                )
                            ):
                                adopt_naive = True
                        elif naive_net > opt_net + 1.0 or (
                            total_conversions <= 1.0
                            and total_ben_vol <= 1.0
                            and naive_net >= opt_net - 1.0
                        ):
                            adopt_naive = True

                    if adopt_naive:
                        logger.info(
                            "[OPTIMIZER] Adopting continuous naive baseline over DP optimization "
                            "(Naive Net: $%.2f, Dep Age: %s vs DP Net: $%.2f, Dep Age: %s, Total Conv: $%.2f).",
                            naive_net,
                            str(naive_dep_age) if naive_depleted else "None",
                            opt_net,
                            str(opt_dep_age) if opt_depleted else "None",
                            total_conversions,
                        )
                        results = naive_res

            verify_trajectory_invariants(results, profile)

            if not silent:
                print("\n" + "=" * 168)
                print(
                    f"{'Age':<4} | {'Trad (EOY)':<14} | {'Roth (EOY)':<14} | {'Cash (EOY)':<14} | "
                    f"{'MAGI':<12} | {'Friction':<12} | {'Subsidy':<12} | {'Conv':<12} | "
                    f"{'SS':<12} | {'Other Inc':<12} | {'RMD':<12} | {'Tax Rate':<8}"
                )
                print("=" * 168)
                for r in results:
                    t_str = f"${r.trad_bal:,.0f}"
                    r_str = f"${r.roth_bal:,.0f}"
                    c_str = f"${r.taxable_bal:,.0f}"
                    m_str = f"${r.magi:,.0f}"
                    f_str = f"${r.total_friction:,.0f}"
                    sub_str = f"${r.aca_subsidy:,.0f}"
                    conv_str = f"${r.actual_conversion:,.0f}"
                    ss_str = f"${r.ss_income:,.0f}"
                    oth_str = f"${r.supplemental_income + r.pension_income:,.0f}"
                    rmd_str = f"${r.forced_rmd:,.0f}"
                    tr_str = f"{r.marginal_rate * 100:.1f}%"
                    print(
                        f"{r.age:<4} | {t_str:<14} | {r_str:<14} | {c_str:<14} | "
                        f"{m_str:<12} | {f_str:<12} | {sub_str:<12} | {conv_str:<12} | "
                        f"{ss_str:<12} | {oth_str:<12} | {rmd_str:<12} | {tr_str:>7}"
                    )
                print("=" * 168 + "\n")

            return results

        except GridCeilingExceededException as e:
            if retry < max_retries:
                logger.info(
                    "Grid ceiling exceeded during retirement optimization (attempt %d/%d). "
                    "Details: %s. Auto-expanding tensor bounds...",
                    retry + 1,
                    max_retries + 1,
                    json.dumps(e.details, default=str),
                )
                failing_trad = max(
                    float(e.details.get("curr_trad", 0.0) or 0.0),
                    float(e.details.get("next_trad", 0.0) or 0.0),
                )
                failing_roth = max(
                    float(e.details.get("curr_roth", 0.0) or 0.0),
                    float(e.details.get("next_roth", 0.0) or 0.0),
                )
                failing_cash = max(
                    float(e.details.get("curr_cash", 0.0) or 0.0),
                    float(e.details.get("next_cash", 0.0) or 0.0),
                )
                any_axis_flagged = bool(e.trad_exceeded or e.roth_exceeded or e.cash_exceeded)
                if e.trad_exceeded or not any_axis_flagged:
                    cur_max_trad = quantize_dp_ceiling(
                        max(cur_max_trad * 1.5, failing_trad * 1.5)
                    )
                    cur_step_trad = tier_cfg.resolve_trad_step(
                        cur_max_trad, do_conversions=do_conversions
                    )
                if e.roth_exceeded or not any_axis_flagged:
                    cur_max_roth = quantize_dp_ceiling(
                        max(cur_max_roth * 1.5, failing_roth * 1.5)
                    )
                    cur_step_roth = tier_cfg.resolve_roth_step(
                        cur_max_roth,
                        do_conversions=do_conversions,
                        is_short_pre65_bridge=tight_env.is_short_pre65_bridge,
                    )
                if e.cash_exceeded or not any_axis_flagged:
                    cur_max_cash = quantize_dp_ceiling(
                        max(cur_max_cash * 1.5, failing_cash * 1.5)
                    )
                    cur_step_cash = tier_cfg.resolve_cash_step(
                        cur_max_cash, do_conversions=do_conversions
                    )
                continue

            err_msg = (
                f"Retirement optimization model encountered an extreme growth boundary and could not converge "
                f"with the provided scenario inputs (Trad=${trad_bal:,.0f}, Roth=${roth_bal:,.0f}, "
                f"Cash=${cash_bal:,.0f}, Target Spend=${target_spend:,.0f})."
            )
            logger.error(
                "[OPTIMIZATION_CONVERGENCE_FAILURE] Bounded grid ceiling exceeded after %d expansion retries. "
                "Details: %s",
                max_retries,
                json.dumps(e.details, default=str),
            )
            raise OptimizationConvergenceError(err_msg, details=e.details) from e

    raise OptimizationConvergenceError("Unexpected exit from optimization retry loop.")
