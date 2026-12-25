"""
Stage-1 Vectorized 3D Value Tensor Backward Induction for Retirement Optimization.

Discretizes the 3-account balance space (`Traditional`, `Roth`, `Taxable`) across all
retirement ages from `final_age` down to `retirement_age` and solves Bellman's equation
backward in time using vectorized NumPy 3D tensor transitions. Evaluates statutory
ordinary brackets, filing-status-specific long-term capital gains & NIIT breakpoints,
ACA §36B subsidy cliffs, OBBBA Senior Bonus phase-outs, Medicare IRMAA surcharges,
SECURE 2.0 RMDs, and reinvested taxable interest cost-basis step-ups (`step_up_interest_basis=True`).

Author: Paul Dunn
"""

from dataclasses import replace
import math
from typing import Any, Callable, Dict, List, Optional, Tuple
import numpy as np

from ebenezer.finance.date_utils import user_today
from ebenezer.progress_tracker import (
    check_progress_cancelled,
    is_dp_progress_enabled,
    update_progress,
)

from ebenezer.config import (
    CALC_DEFAULT_CHANGE_CAP_LOWER, CALC_DEFAULT_CHANGE_CAP_UPPER, CALC_DEFAULT_INFLATION_RATE,
    CALC_DEFAULT_SWR_ADJUSTMENT, CALC_DEFAULT_TAXABLE_BASIS_PCT, CALC_DEFAULT_WITHDRAWAL_FLOOR,
    DEFAULT_OPTIMIZATION_GOAL, DecumulationKeys, InvalidInputError,
    OPTIMIZATION_GOAL_HEIRS, OPTIMIZATION_GOAL_SELF, require_finite_float,
)
from ebenezer.finance.asset_location import (
    ASSET_LOCATION_MODE_TAX_EFFICIENT, ASSET_LOCATION_MODE_UNIFORM,
    allocate_household_sleeves_across_buckets,
)
from ebenezer.finance.beneficiary_sepp_engine import (
    compute_personal_qcd_and_rmd_step, resolve_state_top_ltcg_rate,
)
from ebenezer.finance.decumulation_models import (
    TaxPlanningProfile, compute_pre60_5yr_spending_runway, evaluate_household_ss_and_pension_at_age,
    normalize_age_qcd_schedule, normalize_age_schedule, resolve_age_nontaxable_inflow,
    resolve_age_spend, resolve_age_supplemental_income, resolve_taxable_interest_yield_rate,
    validate_guardrail_params,
)
from ebenezer.finance.dp_common import (
    build_deterministic_guardrail_swr_schedule, build_stage1_basis_ratio_schedule,
    compute_guardrail_target_spend, normalize_spending_policy,
    resolve_dp_terminal_valuation, resolve_guardrail_year_spend,
)
from ebenezer.finance.state_tax_tables import (
    NO_INCOME_TAX_STATES, STATES_TAXING_SOCIAL_SECURITY, STATE_TAX_RULES,
    WA_LTCG_STANDARD_DEDUCTION, WA_LTCG_SURTAX_THRESHOLD, evaluate_progressive_state_tax_scalar,
    get_state_bracket_knees, is_state_retirement_income_exempt, resolve_active_state_for_year,
)
from ebenezer.finance.tax_engine import (
    AGE_65_ADD_ON, CAPITAL_GAINS_TAX_BRACKETS, DEFAULT_LEGACY_TAX_RATE, DEFAULT_TAX_YEAR,
    FEDERAL_INCOME_BRACKETS, FILING_STATUS_MARRIED_JOINT, FILING_STATUS_MARRIED_SEP, IRMAA_TIERS,
    MARGIN, MEDICAID_NON_EXPANSION_STATES, MEDICARE_BASE_PREMIUM, NIIT_THRESHOLDS,
    OBBBA_SALT_ANNUAL_INDEX_RATE, OBBBA_SALT_CAP_BASE_2025, OBBBA_SALT_END_YEAR, OBBBA_SALT_FLOOR,
    OBBBA_SALT_PHASEOUT_RATE, OBBBA_SALT_PHASEOUT_THRESHOLD_2025, OBBBA_SALT_START_YEAR,
    ROTH_PENALTY_FREE_AGE, SCHEDULE_A_CHARITABLE_AGI_CAP_RATE, SCHEDULE_A_MEDICAL_AGI_FLOOR_RATE,
    SENIOR_AGE, SENIOR_BONUS_LIMIT, SOCIAL_SECURITY_COMBINED_INCOME_LIMITS, STANDARD_DEDUCTION,
    OwnerSeppSchedule, ScheduleADeductionInputs, build_owner_sepp_schedules, calculate_fpl,
    calculate_medicaid_magi_threshold, calculate_senior_bonus, calculate_ss_taxable_amount,
    calculate_state_tax, compute_schedule_a_itemized_deduction, compute_statutory_salt_cap,
    evaluate_annual_friction_grid, get_irmaa_tier_cost_vectorized, get_statutory_deflator,
    invert_post65_magi_to_non_ss_income, normalize_filing_status, terminal_after_tax_value,
)

__all__ = [
    "DEFAULT_CORRIDOR_HALF_WIDTH", "DEFAULT_CORRIDOR_STEP_SIZE",
    "DEFAULT_GRID_MAX_CASH", "DEFAULT_GRID_MAX_ROTH", "DEFAULT_GRID_MAX_TRAD",
    "DEFAULT_GRID_STEP_CASH", "DEFAULT_GRID_STEP_ROTH", "DEFAULT_GRID_STEP_TRAD",
    "DEFAULT_LEGACY_TAX_RATE", "deduct_deferred_irmaa_pv_scalar",
    "generate_backward_magi_candidates", "solve_backward_induction",
    "trilinear_interpolate_3d", "vectorized_trilinear_interp_3d",
]

DEFAULT_GRID_MAX_TRAD: float = 5_000_000.0
DEFAULT_GRID_MAX_ROTH: float = 5_000_000.0
DEFAULT_GRID_MAX_CASH: float = 1_000_000.0

DEFAULT_GRID_STEP_TRAD: float = 150_000.0
DEFAULT_GRID_STEP_ROTH: float = 150_000.0
DEFAULT_GRID_STEP_CASH: float = 100_000.0

DEFAULT_CORRIDOR_HALF_WIDTH: float = 30_000.0
DEFAULT_CORRIDOR_STEP_SIZE: float = 1_000.0


def _build_uniform_1d_grid(grid_max: float, grid_step: float) -> np.ndarray:
    """
    Constructs a uniform 1D balance grid `[0.0, ..., top]` with `top >= grid_max`, avoiding
    floating-point overshoot (`6_750_000.0 / 42.0 * 42 < 6_750_000.0`) when `grid_max` is an
    integer multiple of `grid_step`.
    """
    g_max = max(0.0, float(grid_max))
    g_step = max(1.0, float(grid_step))
    if g_max <= 0.0:
        return np.array([0.0, g_step], dtype=np.float64)
    ratio = g_max / g_step
    rounded_n = max(1, int(round(ratio)))
    if abs(ratio - float(rounded_n)) <= 1e-6:
        return np.linspace(0.0, g_max, rounded_n + 1, dtype=np.float64)
    n_steps = max(1, int(math.ceil(ratio - 1e-9)))
    return np.arange(0.0, (float(n_steps) + 0.5) * g_step, g_step, dtype=np.float64)


def trilinear_interpolate_3d(
    grid_trad: np.ndarray, grid_roth: np.ndarray, grid_cash: np.ndarray,
    values_3d: np.ndarray, q_trad: float, q_roth: float, q_cash: float,
) -> float:
    """Evaluates `(q_trad, q_roth, q_cash)` inside `values_3d` via bounded trilinear interpolation."""
    n_t, n_r, n_c = len(grid_trad), len(grid_roth), len(grid_cash)
    t_val = max(grid_trad[0], min(grid_trad[-1], q_trad))
    r_val = max(grid_roth[0], min(grid_roth[-1], q_roth))
    c_val = max(grid_cash[0], min(grid_cash[-1], q_cash))

    idx_t = min(max(0, int(np.searchsorted(grid_trad, t_val, side="right")) - 1), n_t - 2)
    t0, t1 = grid_trad[idx_t], grid_trad[idx_t + 1]
    wt = (t_val - t0) / (t1 - t0) if t1 > t0 else 0.0

    idx_r = min(max(0, int(np.searchsorted(grid_roth, r_val, side="right")) - 1), n_r - 2)
    r0, r1 = grid_roth[idx_r], grid_roth[idx_r + 1]
    wr = (r_val - r0) / (r1 - r0) if r1 > r0 else 0.0

    idx_c = min(max(0, int(np.searchsorted(grid_cash, c_val, side="right")) - 1), n_c - 2)
    c0, c1 = grid_cash[idx_c], grid_cash[idx_c + 1]
    wc = (c_val - c0) / (c1 - c0) if c1 > c0 else 0.0

    c00 = values_3d[idx_t, idx_r, idx_c] * (1.0 - wt) + values_3d[idx_t + 1, idx_r, idx_c] * wt
    c01 = values_3d[idx_t, idx_r, idx_c + 1] * (1.0 - wt) + values_3d[idx_t + 1, idx_r, idx_c + 1] * wt
    c10 = values_3d[idx_t, idx_r + 1, idx_c] * (1.0 - wt) + values_3d[idx_t + 1, idx_r + 1, idx_c] * wt
    c11 = values_3d[idx_t, idx_r + 1, idx_c + 1] * (1.0 - wt) + values_3d[idx_t + 1, idx_r + 1, idx_c + 1] * wt
    c0_val = c00 * (1.0 - wr) + c10 * wr
    c1_val = c01 * (1.0 - wr) + c11 * wr
    return float(c0_val * (1.0 - wc) + c1_val * wc)


def vectorized_trilinear_interp_3d(
    V: np.ndarray, q_t: np.ndarray, q_r: np.ndarray, q_c: np.ndarray,
    n_t: int, n_r: int, n_c: int, max_t: float, max_r: float, max_c: float,
    step_t: float, step_r: float, step_c: float, *,
    grid_r: Optional[np.ndarray] = None, r_knee: float = 0.0,
    step_r_lo: float = 0.0, n_r_lo: int = 0, inv_r_span: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Vectorized trilinear interpolation across uniform or 2-slope fine-near-zero Roth grids."""
    t_clamped = np.clip(q_t, 0.0, max_t)
    r_clamped = np.clip(q_r, 0.0, max_r)
    c_clamped = np.clip(q_c, 0.0, max_c)
    it = np.clip((t_clamped / step_t).astype(np.int32), 0, n_t - 2)
    ic = np.clip((c_clamped / step_c).astype(np.int32), 0, n_c - 2)
    wt = (t_clamped - it * step_t) / step_t
    wc = (c_clamped - ic * step_c) / step_c

    if grid_r is not None and r_knee > 0.0 and step_r_lo > 0.0 and inv_r_span is not None:
        ir = np.where(
            r_clamped < r_knee,
            (r_clamped / step_r_lo).astype(np.int32),
            n_r_lo + ((r_clamped - r_knee) / step_r).astype(np.int32),
        )
        ir = np.clip(ir, 0, n_r - 2)
        wr = (r_clamped - grid_r[ir]) * inv_r_span[ir]
    else:
        ir = np.clip((r_clamped / step_r).astype(np.int32), 0, n_r - 2)
        wr = (r_clamped - ir * step_r) / step_r

    c00 = V[it, ir, ic] * (1.0 - wt) + V[it + 1, ir, ic] * wt
    c01 = V[it, ir, ic + 1] * (1.0 - wt) + V[it + 1, ir, ic + 1] * wt
    c10 = V[it, ir + 1, ic] * (1.0 - wt) + V[it + 1, ir + 1, ic] * wt
    c11 = V[it, ir + 1, ic + 1] * (1.0 - wt) + V[it + 1, ir + 1, ic + 1] * wt
    return (c00 * (1.0 - wr) + c10 * wr) * (1.0 - wc) + (c01 * (1.0 - wr) + c11 * wr) * wc


def deduct_deferred_irmaa_pv_scalar(
    q_trad: float,
    q_roth: float,
    q_cash: float,
    pv_irmaa: float,
    legacy_tax_rate: float,
    trad_tax_rate: Optional[float] = None,
) -> Tuple[float, float, float, float]:
    """
    Deducts the discounted present value of pending Medicare IRMAA surcharges (`pv_irmaa`)
    from end-of-year `(q_trad, q_roth, q_cash)` in Step-7 settlement waterfall order
    (`Taxable -> Roth -> Traditional / (1 - eff_trad_tax_rate)`), returning
    `(eff_trad, eff_roth, eff_cash, unfunded_pv)`.
    """
    if pv_irmaa <= 0.0:
        return q_trad, q_roth, q_cash, 0.0
    take_c = min(max(0.0, q_cash), pv_irmaa)
    rem = pv_irmaa - take_c
    eff_c = q_cash - take_c
    take_r = min(max(0.0, q_roth), rem)
    rem -= take_r
    eff_r = q_roth - take_r
    if rem <= 1e-9:
        return q_trad, eff_r, eff_c, 0.0
    eff_rate = float(legacy_tax_rate if trad_tax_rate is None else trad_tax_rate)
    net_rate = max(0.25, 1.0 - max(0.0, min(0.75, eff_rate)))
    gross_t = rem / net_rate
    take_t = min(max(0.0, q_trad), gross_t)
    eff_t = q_trad - take_t
    unfunded = max(0.0, gross_t - take_t) * net_rate
    return eff_t, eff_r, eff_c, unfunded


def _deduct_deferred_irmaa_pv_grid(
    next_t: np.ndarray,
    next_r: np.ndarray,
    next_c: np.ndarray,
    pv_irmaa_grid: np.ndarray,
    legacy_tax_rate: float,
    trad_tax_rate: Optional[Any] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized counterpart to `deduct_deferred_irmaa_pv_scalar` across 3D Stage-1 tensors."""
    # Intentional simplification (<1% impact): Stage 1 folds age + 2 Medicare IRMAA surcharges
    # immediately at (1 + r)^-2 PV to avoid (MAGI_{t-2}, MAGI_{t-1}) axes (~400x expansion),
    # while Stage 2 and Monte Carlo track exact 2-year magi_history.
    take_c = np.minimum(next_c, pv_irmaa_grid)
    rem = pv_irmaa_grid - take_c
    eff_c = next_c - take_c
    take_r = np.minimum(next_r, rem)
    rem = rem - take_r
    eff_r = next_r - take_r
    if trad_tax_rate is None:
        net_rate: Any = max(0.25, 1.0 - max(0.0, min(0.75, float(legacy_tax_rate))))
    else:
        net_rate = np.maximum(0.25, 1.0 - np.clip(np.asarray(trad_tax_rate, dtype=np.float64), 0.0, 0.75))
    gross_t = rem / net_rate
    take_t = np.minimum(next_t, gross_t)
    eff_t = next_t - take_t
    unfunded = np.maximum(0.0, gross_t - take_t) * net_rate
    return eff_t, eff_r, eff_c, unfunded


def generate_backward_magi_candidates(
    age: int, trad_grown: float, cash_growth: float, ss_this_year: float,
    supplemental_income: float, forced_rmd: float, target_spend: float,
    filing_status: str, household_size: int, state: str,
    avoid_medicaid: bool = True, spouse_age_diff: int = 0,
    market_premium: Optional[float] = None, tax_year: Optional[int] = None,
    extend_senior_bonus: bool = False, irmaa_lookback_seniors: Optional[int] = None,
    irmaa_lookback_filing_status: Optional[str] = None, max_ltcg: float = 0.0,
    inflation_rate: float = 0.0, local_tax_rate: float = 0.0,
    flat_state_tax_rate_override: Optional[float] = None, future_state: str = "",
    future_state_year: Optional[int] = None, schedule_a: Optional[ScheduleADeductionInputs] = None,
    extend_salt_cap: bool = False,
) -> List[float]:
    """
    Generates statutory federal, progressive state, Schedule A / OBBBA $40,000 SALT,
    LTCG, NIIT, ACA §36B, Senior Bonus, and 2-year-lookback Medicare IRMAA inflection
    points for backward and forward Bellman evaluation.
    """
    active_state, relocated = resolve_active_state_for_year(
        base_state=state,
        future_state=future_state,
        future_state_year=future_state_year,
        tax_year=tax_year,
    )
    fs = normalize_filing_status(filing_status)
    evaluate_progressive_state_tax_scalar(
        0.0,
        active_state,
        fs,
        local_tax_rate=local_tax_rate,
        flat_state_tax_rate_override=flat_state_tax_rate_override,
    )
    eff_local_rate = 0.0 if (relocated and active_state != state.strip().upper()) else float(local_tax_rate)
    if schedule_a is not None and not isinstance(schedule_a, ScheduleADeductionInputs):
        raise ValueError(
            f"schedule_a must be a ScheduleADeductionInputs instance or None; got {schedule_a!r}."
        )
    if not isinstance(extend_salt_cap, bool):
        raise ValueError(f"extend_salt_cap must be a bool; got {extend_salt_cap!r}.")

    is_mfj = fs == FILING_STATUS_MARRIED_JOINT
    eff_spouse_diff = spouse_age_diff if is_mfj else 0
    spouse_age = age + eff_spouse_diff
    num_seniors = (1 if age >= SENIOR_AGE else 0) + (
        1 if is_mfj and spouse_age >= SENIOR_AGE else 0
    )
    max_owner_age = max(
        int(age),
        int(spouse_age) if is_mfj else int(age),
        SENIOR_AGE if num_seniors > 0 else 0,
    )
    num_aca = max(0, household_size - num_seniors)
    has_aca_subsidy_exposure = (
        num_aca > 0
        and (market_premium is None or market_premium > 0.0)
        and fs != FILING_STATUS_MARRIED_SEP
    )

    ss_in_magi_base = (
        calculate_ss_taxable_amount(
            ss_this_year,
            supplemental_income + cash_growth + forced_rmd + 0.5 * ss_this_year,
            fs,
            tax_year=tax_year,
            inflation_rate=inflation_rate,
        )
        if (age >= SENIOR_AGE and ss_this_year > 0.0)
        else ss_this_year
    )
    base_magi = ss_in_magi_base + supplemental_income + cash_growth + forced_rmd
    min_spend_magi = max(base_magi, target_spend * 0.4)

    est_medicare = MEDICARE_BASE_PREMIUM * num_seniors
    net_spend_needed = max(
        0.0, target_spend + est_medicare - ss_this_year - supplemental_income
    )

    candidates = [base_magi, min_spend_magi, target_spend]
    for spend_mult in (1.0, 1.05, 1.12, 1.20, 1.30, 1.45):
        ord_needed = supplemental_income + cash_growth + forced_rmd + net_spend_needed * spend_mult
        if age >= SENIOR_AGE and ss_this_year > 0.0:
            ss_tax_cand = calculate_ss_taxable_amount(
                ss_this_year,
                ord_needed + 0.5 * ss_this_year,
                fs,
                tax_year=tax_year,
                inflation_rate=inflation_rate,
            )
            candidates.append(ord_needed + ss_tax_cand)
        else:
            candidates.append(ss_this_year + ord_needed)

    def _aca_magi_to_reporting_magi(aca_target: float) -> float:
        """
        Converts an IRC §36B ACA MAGI target (`gross_ord + 100% * ss_this_year`) into
        reporting `row.magi` coordinates (`irmaa_magi = gross_ord + taxable_ss` when `age >= 65`,
        `aca_magi` when `age < 65`), preserving exact ACA FPL cliff alignment on mixed-age
        `65+ / <65` couples receiving Social Security.
        """
        if age >= SENIOR_AGE and ss_this_year > 0.0:
            ord_inc = max(0.0, aca_target - ss_this_year)
            t_ss = calculate_ss_taxable_amount(
                ss_this_year,
                ord_inc + 0.5 * ss_this_year,
                fs,
                tax_year=tax_year,
                inflation_rate=inflation_rate,
            )
            return ord_inc + t_ss
        return aca_target

    def _agi_to_reporting_magi(agi_target: float) -> float:
        """
        Converts a Form 1040 AGI target (`gross_ord + agi_cg + taxable_ss`) into reporting
        `row.magi` coordinates (`agi_target` when `age >= 65`, `non_ss_inc + ss_this_year`
        when `age < 65` and `ss_this_year > 0`).
        """
        if age < SENIOR_AGE and ss_this_year > 0.0:
            non_ss_inc = invert_post65_magi_to_non_ss_income(
                agi_target,
                ss_this_year,
                fs,
                tax_year=tax_year,
                inflation_rate=inflation_rate,
            )
            return non_ss_inc + ss_this_year
        return agi_target

    if has_aca_subsidy_exposure:
        base_fpl = calculate_fpl(household_size, active_state)
        medicaid_threshold = calculate_medicaid_magi_threshold(household_size, active_state)
        if avoid_medicaid:
            candidates.append(_aca_magi_to_reporting_magi(medicaid_threshold + MARGIN))
        elif active_state not in MEDICAID_NON_EXPANSION_STATES:
            candidates.append(_aca_magi_to_reporting_magi(medicaid_threshold - MARGIN))

        for fpl_mult in (1.5, 2.0, 2.5, 3.0, 4.0):
            candidates.append(_aca_magi_to_reporting_magi(base_fpl * fpl_mult - MARGIN))

    if fs not in STANDARD_DEDUCTION:
        raise ValueError(f"Invalid filing status: {fs}")
    std_ded = STANDARD_DEDUCTION[fs]
    if num_seniors > 0:
        std_ded += num_seniors * AGE_65_ADD_ON[fs]

    deflator = get_statutory_deflator(tax_year=tax_year, inflation_rate=inflation_rate)
    sr_bonus_max = (
        calculate_senior_bonus(
            0.0,
            fs,
            num_seniors,
            tax_year=tax_year,
            extend_senior_bonus=extend_senior_bonus,
            inflation_rate=inflation_rate,
        )
        if num_seniors > 0
        else 0.0
    )

    for _rate, limit in FEDERAL_INCOME_BRACKETS[fs]:
        if limit != float("inf"):
            candidates.append(_agi_to_reporting_magi(limit + std_ded - MARGIN))
            if sr_bonus_max > 0.0:
                candidates.append(_agi_to_reporting_magi(limit + std_ded + sr_bonus_max - MARGIN))

    for _cg_rate, cg_limit in CAPITAL_GAINS_TAX_BRACKETS[fs]:
        if cg_limit != float("inf"):
            candidates.append(_agi_to_reporting_magi(cg_limit + std_ded - MARGIN))

    niit_threshold = NIIT_THRESHOLDS.get(fs, 0.0) / deflator
    if niit_threshold > 0.0:
        candidates.append(_agi_to_reporting_magi(niit_threshold - MARGIN))

    # Progressive state bracket knees (active when statutory state brackets apply and
    # qualified retirement distributions are not exempt in `active_state`).
    if flat_state_tax_rate_override is None and not is_state_retirement_income_exempt(
        active_state, max_owner_age
    ):
        if active_state == "WA":
            if max_ltcg > 0.0:
                wa_ded = WA_LTCG_STANDARD_DEDUCTION * (
                    0.5 if fs == FILING_STATUS_MARRIED_SEP else 1.0
                )
                base_ord_wa = max(0.0, supplemental_income + cash_growth + forced_rmd)
                for wa_cg_knee in (wa_ded, wa_ded + WA_LTCG_SURTAX_THRESHOLD):
                    candidates.append(_agi_to_reporting_magi(wa_cg_knee - MARGIN))
                    if base_ord_wa > 0.0:
                        candidates.append(
                            _agi_to_reporting_magi(base_ord_wa + wa_cg_knee - MARGIN)
                        )
        elif active_state not in NO_INCOME_TAX_STATES and active_state != "US":
            st_rule = STATE_TAX_RULES.get(active_state)
            std_ded_state = st_rule.deduction_for(fs, num_seniors) if st_rule is not None else 0.0
            for st_limit in get_state_bracket_knees(active_state, fs, min_rate_jump=0.01):
                st_gross_knee = std_ded_state + st_limit
                candidates.append(_agi_to_reporting_magi(st_gross_knee - MARGIN))
                if ss_this_year > 0.0 and active_state not in STATES_TAXING_SOCIAL_SECURITY:
                    ord_st_target = max(0.0, st_gross_knee - MARGIN)
                    if age >= SENIOR_AGE:
                        t_ss_st = calculate_ss_taxable_amount(
                            ss_this_year,
                            ord_st_target + 0.5 * ss_this_year,
                            fs,
                            tax_year=tax_year,
                            inflation_rate=inflation_rate,
                        )
                        candidates.append(ord_st_target + t_ss_st)
                    else:
                        candidates.append(ord_st_target + ss_this_year)

    # 2-year Medicare IRMAA lookback: emit IRMAA cliff candidates whenever any living partner
    # will be Medicare-enrolled (`age >= 65`) in `t + 2`!
    eff_irmaa_seniors = (
        int(irmaa_lookback_seniors)
        if irmaa_lookback_seniors is not None
        else (
            (1 if (age + 2) >= SENIOR_AGE else 0)
            + (1 if is_mfj and (spouse_age + 2) >= SENIOR_AGE else 0)
        )
    )
    eff_irmaa_fs = (
        normalize_filing_status(irmaa_lookback_filing_status)
        if irmaa_lookback_filing_status is not None
        else fs
    )
    if eff_irmaa_seniors > 0:
        for tier_limit in IRMAA_TIERS[eff_irmaa_fs]:
            candidates.append(_agi_to_reporting_magi(tier_limit - MARGIN))

    if num_seniors > 0:
        bonus_limit = SENIOR_BONUS_LIMIT.get(fs, 0.0) / deflator
        if bonus_limit > 0.0 and sr_bonus_max > 0.0:
            candidates.append(_agi_to_reporting_magi(bonus_limit - MARGIN))

    max_non_ss = supplemental_income + cash_growth + trad_grown + max(0.0, float(max_ltcg))
    max_ss_in_magi = (
        calculate_ss_taxable_amount(
            ss_this_year,
            max_non_ss + 0.5 * ss_this_year,
            fs,
            tax_year=tax_year,
            inflation_rate=inflation_rate,
        )
        if (age >= SENIOR_AGE and ss_this_year > 0.0)
        else ss_this_year
    )
    max_possible_magi = max_ss_in_magi + max_non_ss
    max_possible_agi = (
        max_non_ss
        + calculate_ss_taxable_amount(
            ss_this_year,
            max_non_ss + 0.5 * ss_this_year,
            fs,
            tax_year=tax_year,
            inflation_rate=inflation_rate,
        )
        if ss_this_year > 0.0
        else max_non_ss
    )

    # Schedule A itemization & OBBBA $40,000 SALT cap inflection points (P.L. 119-21 §70120)
    eff_year = DEFAULT_TAX_YEAR if tax_year is None else int(tax_year)
    eff_deflator = get_statutory_deflator(tax_year=eff_year, inflation_rate=inflation_rate)
    mfs_scale = 0.5 if fs == FILING_STATUS_MARRIED_SEP else 1.0
    obbba_salt_active = (OBBBA_SALT_START_YEAR <= eff_year <= OBBBA_SALT_END_YEAR) or (
        eff_year > OBBBA_SALT_END_YEAR and extend_salt_cap
    )
    salt_thresh_real = 0.0
    salt_end_real = 0.0
    if obbba_salt_active:
        idx_salt = (1.0 + OBBBA_SALT_ANNUAL_INDEX_RATE) ** max(
            0, eff_year - OBBBA_SALT_START_YEAR
        )
        salt_cap_real = (OBBBA_SALT_CAP_BASE_2025 * mfs_scale * idx_salt) / eff_deflator
        salt_thresh_real = (
            OBBBA_SALT_PHASEOUT_THRESHOLD_2025 * mfs_scale * idx_salt
        ) / eff_deflator
        salt_floor_real = (OBBBA_SALT_FLOOR * mfs_scale) / eff_deflator
        salt_end_real = (
            salt_thresh_real + (salt_cap_real - salt_floor_real) / OBBBA_SALT_PHASEOUT_RATE
        )

    has_potential_state_or_itemized = bool(
        schedule_a is not None
        or eff_local_rate > 0.0
        or (flat_state_tax_rate_override is not None and flat_state_tax_rate_override > 0.0)
        or (
            flat_state_tax_rate_override is None
            and active_state not in NO_INCOME_TAX_STATES
            and active_state not in ("US", "WA")
            and not is_state_retirement_income_exempt(active_state, max_owner_age)
        )
    )
    if schedule_a is not None:
        if schedule_a.medical > 0.0:
            med_disappear_agi = schedule_a.medical / SCHEDULE_A_MEDICAL_AGI_FLOOR_RATE
            candidates.append(_agi_to_reporting_magi(med_disappear_agi - MARGIN))
        if schedule_a.charitable > 0.0:
            char_cap_agi = schedule_a.charitable / SCHEDULE_A_CHARITABLE_AGI_CAP_RATE
            candidates.append(_agi_to_reporting_magi(char_cap_agi + MARGIN))

    if has_potential_state_or_itemized and max_possible_agi > 0.0:
        eff_cg_int = max(0.0, float(cash_growth))
        prop_tax_val = schedule_a.property_tax if schedule_a is not None else 0.0

        def _est_state_tax_at_agi(agi_cand: float) -> float:
            agi_pos = max(0.0, agi_cand)
            non_ss_ord = (
                invert_post65_magi_to_non_ss_income(
                    agi_pos,
                    ss_this_year,
                    fs,
                    tax_year=tax_year,
                    inflation_rate=inflation_rate,
                )
                if ss_this_year > 0.0
                else agi_pos
            )
            return calculate_state_tax(
                ordinary_income=max(0.0, non_ss_ord - eff_cg_int),
                taxable_interest=eff_cg_int,
                ss_benefit=ss_this_year,
                capital_gains=0.0,
                filing_status=fs,
                state=active_state,
                num_seniors=num_seniors,
                age=age,
                tax_year=tax_year,
                inflation_rate=inflation_rate,
                max_owner_age=max_owner_age,
                local_tax_rate=eff_local_rate,
                flat_state_tax_rate_override=flat_state_tax_rate_override,
            )

        def _est_itemized_at_agi(agi_cand: float) -> float:
            st_est = _est_state_tax_at_agi(agi_cand)
            return float(
                compute_schedule_a_itemized_deduction(
                    agi_cand,
                    st_est,
                    filing_status=fs,
                    schedule_a=schedule_a,
                    tax_year=tax_year,
                    extend_salt_cap=extend_salt_cap,
                    inflation_rate=inflation_rate,
                )
            )

        # Emit OBBBA SALT phaseout onset & completion knees strictly when the household is
        # actively itemizing at the kink (`itemized_ded >= std_ded - $1`), avoiding dead
        # candidates in low/flat-tax states where `max(std_ded, itemized_ded)` stays flat.
        if obbba_salt_active:
            if _est_itemized_at_agi(salt_thresh_real) >= std_ded - 1.0:
                candidates.append(_agi_to_reporting_magi(salt_thresh_real - MARGIN))
            if _est_itemized_at_agi(salt_end_real) >= std_ded - 1.0:
                candidates.append(_agi_to_reporting_magi(salt_end_real - MARGIN))

        # SALT cap saturation knee: s_tax(agi) + prop_tax == salt_cap(agi)
        def _salt_gap(agi_cand: float) -> float:
            return (_est_state_tax_at_agi(agi_cand) + prop_tax_val) - float(
                compute_statutory_salt_cap(
                    agi_cand,
                    filing_status=fs,
                    tax_year=tax_year,
                    extend_salt_cap=extend_salt_cap,
                    inflation_rate=inflation_rate,
                )
            )

        gap_lo = _salt_gap(0.0)
        gap_hi = _salt_gap(max_possible_agi)
        if gap_lo < -0.5 and gap_hi > 0.5:
            lo_s, hi_s = 0.0, max_possible_agi
            for _ in range(22):
                mid_s = 0.5 * (lo_s + hi_s)
                if _salt_gap(mid_s) < 0.0:
                    lo_s = mid_s
                else:
                    hi_s = mid_s
            sat_agi = 0.5 * (lo_s + hi_s)
            if _est_itemized_at_agi(sat_agi) >= std_ded - 1.0:
                candidates.append(_agi_to_reporting_magi(sat_agi - MARGIN))

        # Standard-vs-itemized crossover knees: itemized_ded(agi) == std_ded
        pivot_agis = sorted(
            {
                0.0,
                *(
                    pt
                    for pt in (salt_thresh_real, salt_end_real)
                    if 0.0 < pt < max_possible_agi
                ),
                max_possible_agi,
            }
        )
        pivot_diffs = [_est_itemized_at_agi(a_pt) - std_ded for a_pt in pivot_agis]
        for idx_p in range(len(pivot_agis) - 1):
            d0, d1 = pivot_diffs[idx_p], pivot_diffs[idx_p + 1]
            if (d0 < -0.5 and d1 > 0.5) or (d0 > 0.5 and d1 < -0.5):
                lo_c, hi_c = pivot_agis[idx_p], pivot_agis[idx_p + 1]
                increasing = d1 > d0
                for _ in range(22):
                    mid_c = 0.5 * (lo_c + hi_c)
                    dm = _est_itemized_at_agi(mid_c) - std_ded
                    if (dm < 0.0 and increasing) or (dm > 0.0 and not increasing):
                        lo_c = mid_c
                    else:
                        hi_c = mid_c
                cross_agi = 0.5 * (lo_c + hi_c)
                candidates.append(_agi_to_reporting_magi(cross_agi - MARGIN))
                candidates.append(_agi_to_reporting_magi(cross_agi + MARGIN))

        # Itemized-shifted federal ordinary & LTCG bracket ceilings
        for _rate, limit in FEDERAL_INCOME_BRACKETS[fs]:
            if limit == float("inf"):
                continue
            agi_k = limit + std_ded
            item_k = 0.0
            for _ in range(12):
                item_k = _est_itemized_at_agi(agi_k)
                if item_k <= std_ded + 1.0:
                    break
                next_agi_k = limit + item_k
                if abs(next_agi_k - agi_k) < 1e-3:
                    agi_k = next_agi_k
                    break
                agi_k = next_agi_k
            if item_k > std_ded + 1.0:
                candidates.append(_agi_to_reporting_magi(agi_k - MARGIN))
                if num_seniors > 0:
                    sr_k = calculate_senior_bonus(
                        agi_k,
                        fs,
                        num_seniors,
                        tax_year=tax_year,
                        extend_senior_bonus=extend_senior_bonus,
                        inflation_rate=inflation_rate,
                    )
                    if sr_k > 0.0:
                        agi_sr = agi_k + sr_k
                        for _ in range(8):
                            item_sr = _est_itemized_at_agi(agi_sr)
                            sr_sr = calculate_senior_bonus(
                                agi_sr,
                                fs,
                                num_seniors,
                                tax_year=tax_year,
                                extend_senior_bonus=extend_senior_bonus,
                                inflation_rate=inflation_rate,
                            )
                            next_agi_sr = limit + max(std_ded, item_sr) + sr_sr
                            if abs(next_agi_sr - agi_sr) < 1e-3:
                                agi_sr = next_agi_sr
                                break
                            agi_sr = next_agi_sr
                        candidates.append(_agi_to_reporting_magi(agi_sr - MARGIN))

        for _cg_rate, cg_limit in CAPITAL_GAINS_TAX_BRACKETS[fs]:
            if cg_limit == float("inf"):
                continue
            agi_cg_k = cg_limit + std_ded
            item_cg_k = 0.0
            for _ in range(10):
                item_cg_k = _est_itemized_at_agi(agi_cg_k)
                if item_cg_k <= std_ded + 1.0:
                    break
                next_agi_cg = cg_limit + item_cg_k
                if abs(next_agi_cg - agi_cg_k) < 1e-3:
                    agi_cg_k = next_agi_cg
                    break
                agi_cg_k = next_agi_cg
            if item_cg_k > std_ded + 1.0:
                candidates.append(_agi_to_reporting_magi(agi_cg_k - MARGIN))

    min_magi_floor = base_magi
    if has_aca_subsidy_exposure and avoid_medicaid:
        medicaid_threshold = calculate_medicaid_magi_threshold(household_size, active_state)
        medicaid_magi_floor = _aca_magi_to_reporting_magi(medicaid_threshold + MARGIN)
        min_magi_floor = max(base_magi, min(max_possible_magi, medicaid_magi_floor))

    valid = [
        round(c, 2)
        for c in candidates
        if (min_magi_floor - MARGIN) <= c <= (max_possible_magi + MARGIN)
    ]
    valid.append(round(max_possible_magi, 2))
    return sorted(set(valid))


def solve_backward_induction(
    retirement_age: int, final_age: int, target_spend: float, real_return: float,
    ss_benefit: float, ss_start_age: int, household_size: int, state: str,
    filing_status: str, market_premium: float, spouse_age_diff: int, cash_percent_cash: float,
    avoid_medicaid: bool = True, legacy_tax_rate: float = DEFAULT_LEGACY_TAX_RATE,
    spouse_ss_benefit: float = 0.0, spouse_ss_start_age: int = 67,
    younger_spouse_trad_share: float = 0.0,
    grid_max_trad: float = DEFAULT_GRID_MAX_TRAD, grid_max_roth: float = DEFAULT_GRID_MAX_ROTH,
    grid_max_cash: float = DEFAULT_GRID_MAX_CASH, grid_step_trad: float = DEFAULT_GRID_STEP_TRAD,
    grid_step_roth: float = DEFAULT_GRID_STEP_ROTH, grid_step_cash: float = DEFAULT_GRID_STEP_CASH,
    supplemental_income: float = 0.0, supplemental_income_start_age: int = 0,
    supplemental_income_end_age: int = 95, enable_sepp: bool = False,
    initial_trad_for_sepp: float = 0.0, do_conversions: bool = True,
    current_year: Optional[int] = None, state_tax_rate: float = 0.0,
    taxable_basis_pct: float = CALC_DEFAULT_TAXABLE_BASIS_PCT,
    inflation_rate: float = CALC_DEFAULT_INFLATION_RATE,
    age_spend_schedule: Optional[Dict[int, float]] = None,
    age_nontaxable_inflow_schedule: Optional[Dict[int, float]] = None,
    age_supplemental_income_schedule: Optional[Dict[int, float]] = None,
    birth_year: Optional[int] = None, spouse_birth_year: Optional[int] = None,
    roth_fine_knee: float = 0.0, roth_fine_step: float = 0.0,
    extend_senior_bonus: bool = False, primary_end_age: Optional[int] = None,
    spouse_end_age: Optional[int] = None,
    initial_primary_sepp: Optional[OwnerSeppSchedule] = None,
    initial_spouse_sepp: Optional[OwnerSeppSchedule] = None,
    initial_primary_rmd_base: Optional[float] = None,
    initial_younger_rmd_base: Optional[float] = None,
    initial_primary_emp_rmd_base: Optional[float] = None,
    initial_younger_emp_rmd_base: Optional[float] = None,
    taxable_interest_yield_rate: Optional[float] = None,
    prior_2yr_magi: Optional[float] = None, prior_1yr_magi: Optional[float] = None,
    spending_policy: str = DecumulationKeys.SPENDING_POLICY_FIXED,
    swr_adjustment: float = CALC_DEFAULT_SWR_ADJUSTMENT,
    change_cap_upper: float = CALC_DEFAULT_CHANGE_CAP_UPPER,
    change_cap_lower: float = CALC_DEFAULT_CHANGE_CAP_LOWER,
    withdrawal_floor: float = CALC_DEFAULT_WITHDRAWAL_FLOOR,
    initial_total_balance: Optional[float] = None,
    optimization_goal: str = DEFAULT_OPTIMIZATION_GOAL,
    roth_heir_factor: Optional[float] = None, ss_pia_1: float = 0.0, ss_pia_2: float = 0.0,
    age_qcd_schedule: Optional[Dict[int, Tuple[float, float]]] = None,
    primary_qcd_ineligible_share: float = 0.0, younger_qcd_ineligible_share: float = 0.0,
    initial_primary_qcd_ytd: float = 0.0, initial_younger_qcd_ytd: float = 0.0,
    initial_primary_rmd_ytd: float = 0.0, initial_younger_rmd_ytd: float = 0.0,
    initial_primary_emp_rmd_ytd: Optional[float] = None,
    initial_younger_emp_rmd_ytd: Optional[float] = None,
    initial_primary_roth_converted_ytd: float = 0.0,
    initial_younger_roth_converted_ytd: float = 0.0,
    initial_primary_sepp_ytd: float = 0.0, initial_younger_sepp_ytd: float = 0.0,
    initial_realized_ordinary_income_ytd: Optional[float] = None,
    local_tax_rate: float = 0.0, flat_state_tax_rate_override: Optional[float] = None,
    future_state: str = "", future_state_year: Optional[int] = None,
    schedule_a: Optional[ScheduleADeductionInputs] = None,
    schedule_a_by_year: Optional[Tuple[Tuple[int, ScheduleADeductionInputs], ...]] = None,
    extend_salt_cap: bool = False, asset_location_mode: str = ASSET_LOCATION_MODE_UNIFORM,
    w_stock: float = 1.0, w_bond: float = 0.0, w_cash: float = 0.0,
    r_bond: float = 0.0, r_cash: float = 0.0,
    y_bond: Optional[float] = None, y_cash: Optional[float] = None, y_stock_div: float = 0.0,
    initial_roth_contrib_basis: Optional[float] = None, retiree_eff_tax_rate: float = 0.0,
    user_timezone: Optional[str] = None, cancel_check: Optional[Callable[[], None]] = None,
    emit_progress: bool = False,
) -> Dict[str, Any]:
    """
    Executes Stage-1 Bellman backward induction across discretized `(Traditional, Roth, Taxable)`
    3D balance grids using vectorized statutory friction (`evaluate_annual_friction_grid`),
    2-year Medicare IRMAA lookback attribution, per-owner RMDs, per-owner Rule 72(t) SEPP &
    mixed-age spillover penalties, and grid-level taxable interest & realized LTCG.
    """
    if not state or not isinstance(state, str) or not state.strip():
        raise ValueError("state parameter is required and cannot be empty or None.")
    if retirement_age >= final_age:
        raise ValueError(
            f"retirement_age ({retirement_age}) must be strictly less than final_age ({final_age})"
        )
    if target_spend < 0:
        raise ValueError(f"target_spend cannot be negative: {target_spend}")

    norm_policy = normalize_spending_policy(spending_policy)
    val_swr_adj, val_cap_up, val_cap_down, val_floor = validate_guardrail_params(
        swr_adjustment,
        change_cap_upper,
        change_cap_lower,
        withdrawal_floor,
    )
    if norm_policy == DecumulationKeys.SPENDING_POLICY_DYNAMIC and val_swr_adj > 0.0:
        if initial_total_balance is None:
            raise InvalidInputError(
                "initial_total_balance is required when spending_policy='dynamic' and swr_adjustment > 0."
            )
        if (
            isinstance(initial_total_balance, bool)
            or not np.isfinite(float(initial_total_balance))
            or float(initial_total_balance) < 0.0
        ):
            raise InvalidInputError(
                f"initial_total_balance must be finite and non-negative; got {initial_total_balance!r}."
            )
        eff_init_total = float(initial_total_balance)
    else:
        eff_init_total = float(initial_total_balance) if initial_total_balance is not None else 0.0

    use_dynamic_guardrails = bool(
        norm_policy == DecumulationKeys.SPENDING_POLICY_DYNAMIC
        and val_swr_adj > 0.0
        and eff_init_total > 0.0
    )
    withdrawal_floor_dollars = (
        target_spend * (val_floor / 100.0) if (use_dynamic_guardrails and val_floor > 0.0) else 0.0
    )
    # Intentional simplification (<1% impact): Stage 1 evaluates certainty-equivalent V(E[r])
    # and a 1D swr_by_age schedule to keep 160k-node 3D solves sub-second (avoiding 5x-9x
    # quadrature cost), while closed-loop Monte Carlo queries Stage1PolicySurface along realized paths.
    swr_by_age: Dict[int, float] = (
        build_deterministic_guardrail_swr_schedule(
            retirement_age=retirement_age,
            final_age=final_age,
            initial_total_balance=eff_init_total,
            base_target_spend=target_spend,
            real_return=real_return,
            swr_adjustment=val_swr_adj,
            change_cap_upper=val_cap_up,
            change_cap_lower=val_cap_down,
            withdrawal_floor=val_floor,
        )
        if use_dynamic_guardrails
        else {}
    )

    norm_fs = normalize_filing_status(filing_status)
    is_mfj = norm_fs == FILING_STATUS_MARRIED_JOINT
    eff_spouse_diff = spouse_age_diff if is_mfj else 0

    norm_spend_sched = normalize_age_schedule(age_spend_schedule, "age_spend_schedule")
    norm_nontax_sched = normalize_age_schedule(
        age_nontaxable_inflow_schedule, "age_nontaxable_inflow_schedule"
    )
    norm_supp_sched = normalize_age_schedule(
        age_supplemental_income_schedule, "age_supplemental_income_schedule"
    )
    norm_qcd_sched = normalize_age_qcd_schedule(age_qcd_schedule, "age_qcd_schedule")

    grid_trad = _build_uniform_1d_grid(grid_max_trad, grid_step_trad)
    use_piecewise_roth = (
        roth_fine_knee > 0.0
        and roth_fine_step > 0.0
        and grid_max_roth > (roth_fine_knee + roth_fine_step)
        and grid_step_roth > roth_fine_step
    )
    if use_piecewise_roth:
        n_r_lo = max(1, int(round(roth_fine_knee / roth_fine_step)))
        r_knee_eff = float(roth_fine_knee)
        step_r_lo_eff = r_knee_eff / float(n_r_lo)
        low_r = np.linspace(0.0, r_knee_eff, n_r_lo, endpoint=False, dtype=np.float64)
        n_hi_steps = max(2, int(round((grid_max_roth - r_knee_eff) / grid_step_roth)))
        high_r = np.linspace(r_knee_eff, grid_max_roth, n_hi_steps + 1, dtype=np.float64)
        grid_roth = np.concatenate([low_r, high_r])
        step_r = float(high_r[1] - high_r[0])
        inv_r_span: Optional[np.ndarray] = 1.0 / np.diff(grid_roth)
    else:
        r_knee_eff = 0.0
        step_r_lo_eff = 0.0
        n_r_lo = 0
        inv_r_span = None
        grid_roth = _build_uniform_1d_grid(grid_max_roth, grid_step_roth)
        step_r = float(grid_roth[1] - grid_roth[0]) if len(grid_roth) > 1 else 1.0

    grid_cash = _build_uniform_1d_grid(grid_max_cash, grid_step_cash)

    n_t, n_r, n_c = len(grid_trad), len(grid_roth), len(grid_cash)
    step_t = grid_trad[1] - grid_trad[0] if n_t > 1 else 1.0
    step_c = grid_cash[1] - grid_cash[0] if n_c > 1 else 1.0

    T_grid, R_grid, C_grid = np.meshgrid(grid_trad, grid_roth, grid_cash, indexing="ij")
    W_grid: Optional[np.ndarray] = (
        (T_grid + R_grid + C_grid) if use_dynamic_guardrails else None
    )

    # Intentional simplification (<1% impact): Stage 1 pools HSA onto R_grid because cumulative
    # retiree medical outlays absorb typical HSA balances under IRC §223(f); Stage 2 and Monte
    # Carlo enforce qualified medical ceilings on AccountState.hsa_bal.
    eff_goal, dp_trad_tax_rate, resolved_roth_factor = resolve_dp_terminal_valuation(
        real_return,
        legacy_tax_rate,
        optimization_goal=optimization_goal,
        retiree_eff_tax_rate=retiree_eff_tax_rate,
    )
    is_self_goal = eff_goal == OPTIMIZATION_GOAL_SELF
    is_heirs_goal = eff_goal == OPTIMIZATION_GOAL_HEIRS
    dp_roth_factor = (
        require_finite_float(roth_heir_factor, "roth_heir_factor", min_value=0.0)
        if roth_heir_factor is not None
        else resolved_roth_factor
    )
    value_tables: Dict[int, np.ndarray] = {
        final_age: terminal_after_tax_value(
            T_grid,
            R_grid,
            C_grid,
            dp_trad_tax_rate,
            dp_roth_factor,
            is_mfj=is_mfj,
            progressive_heir_tax=(not is_self_goal),
            include_estate_tax=(False if is_self_goal else None),
        )
    }
    policy_tables: Dict[int, np.ndarray] = {}
    trad_spend_tables: Dict[int, np.ndarray] = {}
    preserve_stepup_tables: Dict[int, np.ndarray] = {}
    trad_irmaa_tax_rate_1d: Dict[int, np.ndarray] = {}

    growth_factor = 1.0 + real_return
    eff_cash_yield_rate = resolve_taxable_interest_yield_rate(
        real_return=real_return,
        inflation_rate=inflation_rate,
        cash_percent_cash=cash_percent_cash,
        taxable_interest_yield_rate=taxable_interest_yield_rate,
    )
    tax_int_grid = C_grid * eff_cash_yield_rate

    effective_current_year = (
        current_year if current_year is not None else user_today(user_timezone).year
    )
    actual_birth_year = (
        int(birth_year) if birth_year is not None else (effective_current_year - retirement_age)
    )
    eff_younger_share = (
        max(0.0, min(1.0, float(younger_spouse_trad_share))) if is_mfj else 0.0
    )
    eff_primary_share = 1.0 - eff_younger_share
    eff_spouse_birth_year = (
        int(spouse_birth_year)
        if (is_mfj and spouse_birth_year is not None)
        else (actual_birth_year - eff_spouse_diff)
    )

    p_sepp_ytd_init = max(0.0, float(initial_primary_sepp_ytd)) + (
        0.0 if is_mfj else max(0.0, float(initial_younger_sepp_ytd))
    )
    y_sepp_ytd_init = max(0.0, float(initial_younger_sepp_ytd)) if is_mfj else 0.0
    built_prim_sepp, built_sp_sepp = build_owner_sepp_schedules(
        trad_primary_bal=max(0.0, float(initial_trad_for_sepp)) * eff_primary_share + p_sepp_ytd_init,
        primary_age=retirement_age,
        trad_younger_bal=max(0.0, float(initial_trad_for_sepp)) * eff_younger_share + y_sepp_ytd_init,
        spouse_age=(retirement_age + eff_spouse_diff) if is_mfj else None,
        enable_sepp=enable_sepp,
    )
    prim_sepp_0 = initial_primary_sepp if initial_primary_sepp is not None else built_prim_sepp
    sp_sepp_0 = initial_spouse_sepp if initial_spouse_sepp is not None else built_sp_sepp
    sepp_limit = (prim_sepp_0.annual_amount if prim_sepp_0 is not None else 0.0) + (
        sp_sepp_0.annual_amount if sp_sepp_0 is not None else 0.0
    )
    resolved_yr0_ord_ytd = (
        max(0.0, float(initial_realized_ordinary_income_ytd))
        if initial_realized_ordinary_income_ytd is not None
        else (
            max(0.0, float(initial_primary_rmd_ytd))
            + max(0.0, float(initial_younger_rmd_ytd))
            + max(0.0, float(initial_primary_roth_converted_ytd))
            + max(0.0, float(initial_younger_roth_converted_ytd))
            + max(0.0, float(initial_primary_sepp_ytd))
            + max(0.0, float(initial_younger_sepp_ytd))
        )
    )

    stage1_profile = TaxPlanningProfile(
        filing_status=norm_fs, household_size=household_size, state=state,
        state_tax_rate=state_tax_rate, per_person_aca_premium=market_premium,
        avoid_medicaid=avoid_medicaid, cash_percent_cash=cash_percent_cash,
        optimization_goal=eff_goal, legacy_tax_rate=dp_trad_tax_rate, medicaid_margin=1.0,
        spouse_age_diff=eff_spouse_diff, younger_spouse_trad_share=eff_younger_share,
        birth_year=actual_birth_year, spouse_birth_year=eff_spouse_birth_year if is_mfj else None,
        enable_sepp=enable_sepp, inflation_rate=inflation_rate,
        extend_senior_bonus=extend_senior_bonus, primary_end_age=primary_end_age,
        spouse_end_age=spouse_end_age if is_mfj else None,
        taxable_interest_yield_rate=taxable_interest_yield_rate,
        primary_qcd_ineligible_share=primary_qcd_ineligible_share,
        younger_qcd_ineligible_share=younger_qcd_ineligible_share,
        local_tax_rate=local_tax_rate, flat_state_tax_rate_override=flat_state_tax_rate_override,
        future_state=future_state, future_state_year=future_state_year,
        schedule_a=schedule_a, schedule_a_by_year=schedule_a_by_year,
        extend_salt_cap=extend_salt_cap, asset_location_mode=asset_location_mode,
        w_stock=w_stock, w_bond=w_bond, w_cash=w_cash, r_bond=r_bond, r_cash=r_cash,
        y_bond=y_bond, y_cash=y_cash, y_stock_div=y_stock_div,
    )

    use_sleeve_loc = stage1_profile.uses_sleeve_asset_location
    location_varies_with_r = bool(
        use_sleeve_loc
        and stage1_profile.asset_location_mode == ASSET_LOCATION_MODE_TAX_EFFICIENT
        and (stage1_profile.w_bond > 1e-9 or stage1_profile.w_cash > 1e-9)
    )
    if use_sleeve_loc:
        loc_3d = allocate_household_sleeves_across_buckets(
            trad_bal=T_grid,
            roth_bal=R_grid,
            taxable_bal=C_grid,
            r_portfolio=real_return,
            w_stock=stage1_profile.w_stock,
            w_bond=stage1_profile.w_bond,
            w_cash=stage1_profile.w_cash,
            r_bond=stage1_profile.r_bond,
            r_cash=stage1_profile.r_cash,
            y_bond=stage1_profile.y_bond if stage1_profile.y_bond is not None else 0.0,
            y_cash=stage1_profile.y_cash if stage1_profile.y_cash is not None else 0.0,
            y_stock_div=stage1_profile.y_stock_div,
            mode=stage1_profile.asset_location_mode,
        )
        base_trad_grown_grid = np.maximum(0.0, loc_3d.trad_grown)
        base_roth_grown_grid = np.maximum(0.0, loc_3d.roth_grown)
        base_cash_grown_only_grid = np.maximum(0.0, loc_3d.taxable_grown)
        if stage1_profile.y_bond is not None or stage1_profile.y_cash is not None:
            tax_int_grid = np.maximum(0.0, loc_3d.taxable_ordinary_interest)
        qual_div_grid: Any = np.maximum(0.0, loc_3d.taxable_qualified_dividends)
    else:
        base_trad_grown_grid = np.maximum(0.0, T_grid * growth_factor)
        base_roth_grown_grid = np.maximum(0.0, R_grid * growth_factor)
        base_cash_grown_only_grid = np.maximum(0.0, C_grid * growth_factor)
        qual_div_grid = 0.0
    has_qual_div = bool(
        isinstance(qual_div_grid, np.ndarray) and np.any(qual_div_grid > 1e-9)
    )

    net_spend_by_age: Dict[int, float] = {}
    for a_ns in range(retirement_age, final_age):
        sp_ns = resolve_age_spend(a_ns, target_spend, norm_spend_sched)
        if use_dynamic_guardrails and a_ns > retirement_age:
            est_w_ns = eff_init_total * (
                max(0.0, growth_factor - swr_by_age[retirement_age]) ** (a_ns - retirement_age)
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
        oi_ns = resolve_age_supplemental_income(
            a_ns,
            supplemental_income,
            supplemental_income_start_age,
            supplemental_income_end_age,
            norm_supp_sched,
        )
        nt_ns = resolve_age_nontaxable_inflow(a_ns, norm_nontax_sched)
        ss_ns, _ = evaluate_household_ss_and_pension_at_age(
            age=a_ns,
            has_partner=is_mfj,
            spouse_age_diff=eff_spouse_diff,
            primary_end_age=primary_end_age,
            spouse_end_age=spouse_end_age if is_mfj else None,
            ss_benefit=ss_benefit,
            ss_start_age=ss_start_age,
            spouse_ss_benefit=spouse_ss_benefit,
            spouse_ss_start_age=spouse_ss_start_age,
            ss_pia_1=ss_pia_1,
            ss_pia_2=ss_pia_2,
        )
        net_spend_by_age[a_ns] = max(0.0, sp_ns - (ss_ns + oi_ns + nt_ns))

    base_basis_ratio = max(0.0, float(taxable_basis_pct) / 100.0)
    if use_sleeve_loc:
        rep_c = max(1.0, 0.5 * float(grid_cash[-1]))
        rep_loc = allocate_household_sleeves_across_buckets(
            trad_bal=0.5 * float(grid_trad[-1]), roth_bal=0.5 * float(grid_roth[-1]),
            taxable_bal=rep_c, r_portfolio=real_return,
            w_stock=stage1_profile.w_stock, w_bond=stage1_profile.w_bond, w_cash=stage1_profile.w_cash,
            r_bond=stage1_profile.r_bond, r_cash=stage1_profile.r_cash,
            y_bond=stage1_profile.y_bond if stage1_profile.y_bond is not None else 0.0,
            y_cash=stage1_profile.y_cash if stage1_profile.y_cash is not None else 0.0,
            y_stock_div=stage1_profile.y_stock_div, mode=stage1_profile.asset_location_mode,
        )
        r_tax_1d = float(rep_loc.r_taxable_eff)
        y_int_1d = (
            max(0.0, float(rep_loc.taxable_ordinary_interest) / rep_c)
            if (stage1_profile.y_bond is not None or stage1_profile.y_cash is not None)
            else eff_cash_yield_rate
        )
        y_div_1d = max(0.0, float(rep_loc.taxable_qualified_dividends) / rep_c)
    else:
        r_tax_1d, y_int_1d, y_div_1d = float(real_return), float(eff_cash_yield_rate), 0.0
    basis_ratio_by_age = build_stage1_basis_ratio_schedule(
        start_index=retirement_age, end_index=final_age, initial_basis_ratio=base_basis_ratio,
        real_return=r_tax_1d, inflation_rate=inflation_rate, y_int_eff=y_int_1d, y_div_eff=y_div_1d,
    )

    # Pre-roll baseline per-owner workplace 401(k) share across ages when scheduled QCDs
    # drain IRA principal faster than employer-plan balances (`MF-01`).
    emp_share_p_by_age: Dict[int, float] = {}
    emp_share_y_by_age: Dict[int, float] = {}
    if norm_qcd_sched and (
        0.0 < stage1_profile.primary_qcd_ineligible_share < 1.0
        or (is_mfj and 0.0 < stage1_profile.younger_qcd_ineligible_share < 1.0)
    ):
        ref_t0 = max(1.0, float(initial_trad_for_sepp) if initial_trad_for_sepp > 0.0 else float(grid_max_trad * 0.5))
        cur_tp_s = ref_t0 * eff_primary_share if is_mfj else ref_t0
        cur_ty_s = ref_t0 * eff_younger_share if is_mfj else 0.0
        cur_ep_s = cur_tp_s * stage1_profile.primary_qcd_ineligible_share
        cur_ey_s = cur_ty_s * stage1_profile.younger_qcd_ineligible_share if is_mfj else 0.0
        for a_sim in range(retirement_age, final_age):
            emp_share_p_by_age[a_sim] = (
                min(1.0, max(0.0, cur_ep_s / cur_tp_s)) if cur_tp_s > 1e-9 else 1.0
            )
            emp_share_y_by_age[a_sim] = (
                min(1.0, max(0.0, cur_ey_s / cur_ty_s)) if (is_mfj and cur_ty_s > 1e-9) else 1.0
            )
            rq1_s, rq2_s = norm_qcd_sched.get(a_sim, (0.0, 0.0))
            (
                _aqp_s,
                _aqy_s,
                _qfb_s,
                _frp_s,
                _fry_s,
                cur_tp_s,
                cur_ty_s,
                cur_ep_s,
                cur_ey_s,
            ) = compute_personal_qcd_and_rmd_step(
                t_primary_grown=max(0.0, cur_tp_s * growth_factor),
                t_younger_grown=max(0.0, cur_ty_s * growth_factor),
                eff_start_prim=cur_tp_s,
                eff_start_yng=cur_ty_s,
                age=a_sim,
                spouse_age=(a_sim + eff_spouse_diff) if is_mfj else None,
                profile=stage1_profile,
                planned_qcd_primary=rq1_s,
                planned_qcd_younger=rq2_s,
                primary_qcd_ytd=(initial_primary_qcd_ytd if a_sim == retirement_age else 0.0),
                younger_qcd_ytd=(initial_younger_qcd_ytd if a_sim == retirement_age else 0.0),
                primary_rmd_ytd=(initial_primary_rmd_ytd if a_sim == retirement_age else 0.0),
                younger_rmd_ytd=(initial_younger_rmd_ytd if a_sim == retirement_age else 0.0),
                primary_emp_rmd_ytd=(initial_primary_emp_rmd_ytd if a_sim == retirement_age else None),
                younger_emp_rmd_ytd=(initial_younger_emp_rmd_ytd if a_sim == retirement_age else None),
                primary_roth_converted_ytd=(
                    initial_primary_roth_converted_ytd if a_sim == retirement_age else 0.0
                ),
                younger_roth_converted_ytd=(
                    initial_younger_roth_converted_ytd if a_sim == retirement_age else 0.0
                ),
                primary_sepp_ytd=(p_sepp_ytd_init if a_sim == retirement_age else 0.0),
                younger_sepp_ytd=(y_sepp_ytd_init if a_sim == retirement_age else 0.0),
                primary_rmd_base_override=(initial_primary_rmd_base if a_sim == retirement_age else None),
                younger_rmd_base_override=(initial_younger_rmd_base if a_sim == retirement_age else None),
                primary_emp_rmd_base_override=(
                    initial_primary_emp_rmd_base if a_sim == retirement_age else None
                ),
                younger_emp_rmd_base_override=(
                    initial_younger_emp_rmd_base if a_sim == retirement_age else None
                ),
                emp_primary_grown=max(0.0, cur_ep_s * growth_factor),
                emp_younger_grown=max(0.0, cur_ey_s * growth_factor),
                eff_start_emp_prim=cur_ep_s,
                eff_start_emp_yng=cur_ey_s,
                return_employer_split=True,
            )

    total_age_steps = max(1, int(final_age - retirement_age))
    should_emit_progress = bool(emit_progress or is_dp_progress_enabled())
    for step_idx, age in enumerate(range(final_age - 1, retirement_age - 1, -1), start=1):
        if cancel_check is not None:
            cancel_check()
        check_progress_cancelled()
        if should_emit_progress:
            update_progress(
                f"Refining multi-year tax & healthcare plan (Age {age} → {retirement_age})…",
                current=step_idx,
                total=total_age_steps,
                phase="tax_projection",
            )
        cal_year = effective_current_year + (age - retirement_age)
        eff_fs_a, eff_hh_a, stat_age_a, _, prim_alive_a, sp_alive_a = (
            stage1_profile.survivor_status_at(age)
        )
        is_survivor_a = bool(is_mfj and (prim_alive_a != sp_alive_a))
        eff_spouse_diff_a = eff_spouse_diff if (is_mfj and not is_survivor_a) else 0

        spend_this_year = resolve_age_spend(age, target_spend, norm_spend_sched)
        nontax_this_year = resolve_age_nontaxable_inflow(age, norm_nontax_sched)
        other_inc = resolve_age_supplemental_income(
            age,
            supplemental_income,
            supplemental_income_start_age,
            supplemental_income_end_age,
            norm_supp_sched,
        )

        v_current = np.full((n_t, n_r, n_c), -np.inf, dtype=np.float64)
        p_current = np.zeros((n_t, n_r, n_c), dtype=np.float64)
        tw_current = np.zeros((n_t, n_r, n_c), dtype=np.float64)
        ps_current = np.zeros((n_t, n_r, n_c), dtype=np.float64)
        v_next = value_tables[age + 1]

        spouse_age = age + eff_spouse_diff
        ss_this_year, _ = evaluate_household_ss_and_pension_at_age(
            age=age,
            has_partner=is_mfj,
            spouse_age_diff=eff_spouse_diff,
            primary_end_age=primary_end_age,
            spouse_end_age=spouse_end_age if is_mfj else None,
            ss_benefit=ss_benefit,
            ss_start_age=ss_start_age,
            spouse_ss_benefit=spouse_ss_benefit,
            spouse_ss_start_age=spouse_ss_start_age,
            ss_pia_1=ss_pia_1,
            ss_pia_2=ss_pia_2,
        )

        owner_age_p = stat_age_a if is_survivor_a else age
        owner_age_y = stat_age_a if is_survivor_a else spouse_age
        pen_age_p = ROTH_PENALTY_FREE_AGE if not prim_alive_a else owner_age_p
        pen_age_y = ROTH_PENALTY_FREE_AGE if (is_mfj and not sp_alive_a) else owner_age_y

        # Intentional simplification (<1% impact): Stage 1 splits T_grid using initial
        # younger_spouse_trad_share to avoid a 4th (T_prim, T_yng) axis (26x-43x state blow-up);
        # Stage 2 and Monte Carlo track exact per-owner balances and RMD start ages.
        T_prim_grid = (T_grid * eff_primary_share) if is_mfj else T_grid
        T_yng_grid = (T_grid * eff_younger_share) if is_mfj else np.zeros_like(T_grid)
        t_prim_grown = (
            (base_trad_grown_grid * eff_primary_share) if is_mfj else base_trad_grown_grid
        )
        t_yng_grown = (
            (base_trad_grown_grid * eff_younger_share)
            if is_mfj
            else np.zeros_like(T_grid)
        )
        roth_grown_grid = base_roth_grown_grid
        cash_grown_grid = base_cash_grown_only_grid + nontax_this_year

        raw_q1, raw_q2 = (
            norm_qcd_sched.get(age, (0.0, 0.0)) if norm_qcd_sched is not None else (0.0, 0.0)
        )
        yr0_ord_ytd = resolved_yr0_ord_ytd if age == retirement_age else 0.0
        sepp_ytd_p = p_sepp_ytd_init if age == retirement_age else 0.0
        sepp_ytd_y = y_sepp_ytd_init if age == retirement_age else 0.0
        eff_emp_sh_p = emp_share_p_by_age.get(age, stage1_profile.primary_qcd_ineligible_share)
        eff_emp_sh_y = (
            emp_share_y_by_age.get(age, stage1_profile.younger_qcd_ineligible_share)
            if is_mfj
            else 0.0
        )

        (
            actual_qcd_prim, actual_qcd_yng, qcd_fallback_grid,
            forced_rmd_prim, forced_rmd_yng, t_prim_after_rmd, t_yng_after_rmd,
        ) = compute_personal_qcd_and_rmd_step(
            t_primary_grown=t_prim_grown, t_younger_grown=t_yng_grown,
            eff_start_prim=T_prim_grid, eff_start_yng=T_yng_grid,
            age=age, spouse_age=spouse_age if is_mfj else None, profile=stage1_profile,
            planned_qcd_primary=raw_q1, planned_qcd_younger=raw_q2,
            primary_qcd_ytd=(initial_primary_qcd_ytd if age == retirement_age else 0.0),
            younger_qcd_ytd=(initial_younger_qcd_ytd if age == retirement_age else 0.0),
            primary_rmd_ytd=(initial_primary_rmd_ytd if age == retirement_age else 0.0),
            younger_rmd_ytd=(initial_younger_rmd_ytd if age == retirement_age else 0.0),
            primary_emp_rmd_ytd=(initial_primary_emp_rmd_ytd if age == retirement_age else None),
            younger_emp_rmd_ytd=(initial_younger_emp_rmd_ytd if age == retirement_age else None),
            primary_roth_converted_ytd=(initial_primary_roth_converted_ytd if age == retirement_age else 0.0),
            younger_roth_converted_ytd=(initial_younger_roth_converted_ytd if age == retirement_age else 0.0),
            primary_sepp_ytd=(p_sepp_ytd_init if age == retirement_age else 0.0),
            younger_sepp_ytd=(y_sepp_ytd_init if age == retirement_age else 0.0),
            primary_rmd_base_override=(initial_primary_rmd_base if age == retirement_age else None),
            younger_rmd_base_override=(initial_younger_rmd_base if age == retirement_age else None),
            primary_emp_rmd_base_override=(initial_primary_emp_rmd_base if age == retirement_age else None),
            younger_emp_rmd_base_override=(initial_younger_emp_rmd_base if age == retirement_age else None),
            emp_primary_grown=t_prim_grown * eff_emp_sh_p, emp_younger_grown=t_yng_grown * eff_emp_sh_y,
            eff_start_emp_prim=T_prim_grid * eff_emp_sh_p, eff_start_emp_yng=T_yng_grid * eff_emp_sh_y,
        )
        has_qcd_fallback_grid = bool(np.any(qcd_fallback_grid > 1e-6))
        t_prim_post_qcd = np.maximum(0.0, t_prim_grown - actual_qcd_prim)
        t_yng_post_qcd = np.maximum(0.0, t_yng_grown - actual_qcd_yng)
        trad_grown_grid = t_prim_post_qcd + t_yng_post_qcd
        forced_rmd_grid = forced_rmd_prim + forced_rmd_yng

        # Standardized reinvested-interest + qualified-dividend + non-taxable inflow basis step-up,
        # preserving IRC §1012 basis when underwater (`MF-18`) across the 1D `basis_ratio_by_age` schedule.
        curr_b_grid = (
            C_grid * basis_ratio_by_age[age] + tax_int_grid + qual_div_grid + nontax_this_year
        )
        eff_basis_ratio: np.ndarray = np.minimum(
            1.0,
            np.divide(
                curr_b_grid,
                cash_grown_grid,
                out=np.ones_like(cash_grown_grid),
                where=(cash_grown_grid > 0.0),
            ),
        )
        gain_frac_grid = np.maximum(0.0, 1.0 - eff_basis_ratio)

        # Accumulate prior compliant pre-60 SEPP distributions up to `age` for exact §72(t)(4) recapture
        if enable_sepp and prim_alive_a and prim_sepp_0 is not None:
            prior_p_yrs = sum(
                1
                for a_prev in range(retirement_age, age)
                if prim_sepp_0.is_in_lock_in(a_prev) and a_prev < ROTH_PENALTY_FREE_AGE
            )
            eff_p_sepp: Optional[OwnerSeppSchedule] = replace(
                prim_sepp_0,
                prior_exempt_total=prim_sepp_0.prior_exempt_total
                + prior_p_yrs * prim_sepp_0.annual_amount,
            )
        else:
            eff_p_sepp = None

        if enable_sepp and is_mfj and sp_alive_a and sp_sepp_0 is not None:
            prior_s_yrs = sum(
                1
                for a_prev in range(retirement_age, age)
                if sp_sepp_0.is_in_lock_in(a_prev + eff_spouse_diff)
                and (a_prev + eff_spouse_diff) < ROTH_PENALTY_FREE_AGE
            )
            eff_s_sepp: Optional[OwnerSeppSchedule] = replace(
                sp_sepp_0,
                prior_exempt_total=sp_sepp_0.prior_exempt_total
                + prior_s_yrs * sp_sepp_0.annual_amount,
            )
        else:
            eff_s_sepp = None

        prim_locked = bool(eff_p_sepp is not None and eff_p_sepp.is_in_lock_in(owner_age_p))
        sp_locked = bool(eff_s_sepp is not None and eff_s_sepp.is_in_lock_in(owner_age_y))

        prim_req_grid = (
            np.minimum(t_prim_after_rmd, max(0.0, eff_p_sepp.annual_amount - sepp_ytd_p))
            if (prim_locked and eff_p_sepp is not None)
            else 0.0
        )
        sp_req_grid = (
            np.minimum(t_yng_after_rmd, max(0.0, eff_s_sepp.annual_amount - sepp_ytd_y))
            if (sp_locked and eff_s_sepp is not None)
            else 0.0
        )
        mandatory_sepp_grid = prim_req_grid + sp_req_grid
        all_locked_in_sepp = bool(prim_locked and (not is_mfj or sp_locked))

        older_is_spouse = bool(
            is_mfj
            and not is_survivor_a
            and (
                spouse_age > age
                or (spouse_age == age and eff_spouse_birth_year < actual_birth_year)
            )
        )
        tier_prim = 2 if prim_locked else (0 if pen_age_p >= ROTH_PENALTY_FREE_AGE else 1)
        tier_yng = 2 if sp_locked else (0 if pen_age_y >= ROTH_PENALTY_FREE_AGE else 1)
        prim_first = (tier_prim < tier_yng) or (tier_prim == tier_yng and not older_is_spouse)

        prim_conv_ok = not prim_locked
        yng_conv_ok = is_mfj and (not sp_locked)
        eff_do_conversions = bool(do_conversions and (prim_conv_ok or yng_conv_ok))
        max_active_pen_age_a = (
            max(pen_age_p, pen_age_y) if (is_mfj and not is_survivor_a) else pen_age_p
        )
        both_conv_under_60 = bool(
            pen_age_p < ROTH_PENALTY_FREE_AGE
            and (not is_mfj or pen_age_y < ROTH_PENALTY_FREE_AGE)
        )
        b_5yr_eff = (
            compute_pre60_5yr_spending_runway(
                age, final_age, max_active_pen_age_a, net_spend_by_age
            )
            if (eff_do_conversions and max_active_pen_age_a < ROTH_PENALTY_FREE_AGE)
            else 0.0
        )

        # Year `age` own IRMAA lookback (exogenous for `retirement_age` and `retirement_age + 1`;
        # `0.0` for `age >= retirement_age + 2` since endogenous IRMAA is attributed to `age - 2`)
        eff_p2_magi = max(0.0, float(prior_2yr_magi)) if prior_2yr_magi is not None else 0.0
        if age == retirement_age:
            own_lookback_magi = eff_p2_magi
        elif age == retirement_age + 1:
            own_lookback_magi = (
                max(0.0, float(prior_1yr_magi))
                if prior_1yr_magi is not None
                else eff_p2_magi
            )
        else:
            own_lookback_magi = 0.0

        # 2-year-delayed IRMAA parameters in `age + 2` triggered by year `age`'s Form 1040 AGI
        if (age + 2) < final_age:
            eff_fs_t2 = stage1_profile.survivor_status_at(age + 2)[0]
            n_medicare_t2 = stage1_profile.num_seniors_at_age(age + 2)
        else:
            eff_fs_t2 = eff_fs_a
            n_medicare_t2 = 0

        n_medicare = stage1_profile.num_seniors_at_age(age)
        num_aca_a = max(0, eff_hh_a - n_medicare)
        active_state_a, _ = resolve_active_state_for_year(
            base_state=state,
            future_state=future_state,
            future_state_year=future_state_year,
            tax_year=cal_year,
        )
        norm_state_a = active_state_a
        yr_sched_a = stage1_profile.schedule_a_for_year(cal_year)
        has_aca_exp_a = bool(
            num_aca_a > 0
            and market_premium > 0.0
            and eff_fs_a != FILING_STATUS_MARRIED_SEP
        )
        has_downward_med_a = bool(
            has_aca_exp_a and (avoid_medicaid or norm_state_a in MEDICAID_NON_EXPANSION_STATES)
        )
        medicaid_thresh_a = (
            calculate_medicaid_magi_threshold(eff_hh_a, norm_state_a) if has_aca_exp_a else 0.0
        )

        max_qd_val = float(np.max(qual_div_grid)) if has_qual_div else 0.0
        max_grid_ltcg = float(np.max(cash_grown_grid * gain_frac_grid)) + max_qd_val
        if use_dynamic_guardrails and age > retirement_age and W_grid is not None:
            spend_is_grid = True
            dyn_base_grid = compute_guardrail_target_spend(
                W_grid, swr_by_age[age], withdrawal_floor_dollars
            )
            spend_grid_3d: Any = (
                resolve_guardrail_year_spend(dyn_base_grid, target_spend, spend_this_year)
                + qcd_fallback_grid
            )
            est_w_rep = eff_init_total * (
                max(0.0, growth_factor - swr_by_age[retirement_age]) ** (age - retirement_age)
            )
            cand_spend_rep = float(
                resolve_guardrail_year_spend(
                    compute_guardrail_target_spend(
                        est_w_rep, swr_by_age[age], withdrawal_floor_dollars
                    ),
                    target_spend,
                    spend_this_year,
                )
            ) + float(qcd_fallback_grid[-1, 0, 0])
        elif has_qcd_fallback_grid:
            spend_is_grid = True
            spend_grid_3d = spend_this_year + qcd_fallback_grid
            cand_spend_rep = spend_this_year + float(qcd_fallback_grid[-1, 0, 0])
        else:
            spend_is_grid = False
            spend_grid_3d = spend_this_year
            cand_spend_rep = spend_this_year

        master_candidates = generate_backward_magi_candidates(
            age=stat_age_a, trad_grown=float(grid_trad[-1] * growth_factor), cash_growth=0.0,
            ss_this_year=ss_this_year, supplemental_income=other_inc + yr0_ord_ytd,
            forced_rmd=0.0, target_spend=cand_spend_rep, filing_status=eff_fs_a,
            household_size=eff_hh_a, state=state, avoid_medicaid=avoid_medicaid,
            spouse_age_diff=eff_spouse_diff_a, market_premium=market_premium, tax_year=cal_year,
            extend_senior_bonus=extend_senior_bonus, irmaa_lookback_seniors=n_medicare_t2,
            irmaa_lookback_filing_status=eff_fs_t2, max_ltcg=max_grid_ltcg,
            inflation_rate=inflation_rate, local_tax_rate=local_tax_rate,
            flat_state_tax_rate_override=flat_state_tax_rate_override,
            future_state=future_state, future_state_year=future_state_year,
            schedule_a=yr_sched_a, extend_salt_cap=extend_salt_cap,
        )

        comp_mult = 2.0 * ((1.0 + max(0.0, real_return)) ** (final_age - age))
        irmaa_disc_2 = max(1e-6, growth_factor * growth_factor)
        spend_next_yr = (
            resolve_age_spend(age + 1, target_spend, norm_spend_sched)
            if (age + 1) < final_age
            else 0.0
        )
        guar_inflow = ss_this_year + other_inc
        if spend_is_grid:
            excess_inflow: Any = np.maximum(0.0, guar_inflow - spend_grid_3d)
            cash_needed_0: Any = np.maximum(0.0, spend_grid_3d - guar_inflow)
            n_r_eff = n_r
        else:
            excess_inflow = max(0.0, guar_inflow - spend_this_year)
            cash_needed_0 = max(0.0, spend_this_year - guar_inflow)
            n_r_eff = (
                n_r
                if location_varies_with_r
                else min(
                    n_r,
                    max(
                        1,
                        int(
                            np.searchsorted(
                                grid_roth * max(0.0, growth_factor), cash_needed_0, side="left"
                            )
                        )
                        + 1,
                    ),
                )
            )
        sl_r = slice(0, n_r_eff)

        t_prim_ar_s = t_prim_after_rmd[:, sl_r, :]
        t_yng_ar_s = t_yng_after_rmd[:, sl_r, :]
        prim_req_s = prim_req_grid[:, sl_r, :] if isinstance(prim_req_grid, np.ndarray) else prim_req_grid
        sp_req_s = sp_req_grid[:, sl_r, :] if isinstance(sp_req_grid, np.ndarray) else sp_req_grid
        mand_sepp_s = mandatory_sepp_grid[:, sl_r, :] if isinstance(mandatory_sepp_grid, np.ndarray) else mandatory_sepp_grid
        forced_rmd_s = forced_rmd_grid[:, sl_r, :]
        tax_int_s = tax_int_grid[:, sl_r, :]
        qual_div_s: Any = qual_div_grid[:, sl_r, :] if has_qual_div else 0.0
        cash_grown_s = cash_grown_grid[:, sl_r, :]
        gain_frac_s = gain_frac_grid[:, sl_r, :]
        roth_grown_s = roth_grown_grid[:, sl_r, :]
        excess_rmd_s = np.maximum(0.0, forced_rmd_s - cash_needed_0)
        cash_needed_1_s = np.maximum(0.0, cash_needed_0 - forced_rmd_s)
        curr_trad_ar_s = t_prim_ar_s + t_yng_ar_s
        non_locked_cap_s = (0.0 if prim_locked else t_prim_ar_s) + (
            0.0 if sp_locked else t_yng_ar_s
        )
        age_for_fric = stat_age_a if is_survivor_a else age

        def _expand_slice_r(arr_s: np.ndarray, nr_loc: int) -> np.ndarray:
            if nr_loc >= n_r:
                return arr_s
            out = np.empty((n_t, n_r, n_c), dtype=np.float64)
            out[:, :nr_loc, :] = arr_s
            out[:, nr_loc:, :] = arr_s[:, nr_loc - 1 : nr_loc, :]
            return out

        def _alloc_two_owner_grid(
            vol_non_conv: Any,
            actual_conv: Any,
            avail_p: Any = t_prim_ar_s,
            avail_y: Any = t_yng_ar_s,
            req_p: Any = prim_req_s,
            req_y: Any = sp_req_s,
        ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
            vol_rem = np.maximum(0.0, vol_non_conv)
            vol_p = np.minimum(vol_rem, req_p)
            vol_rem = vol_rem - vol_p
            vol_y = np.minimum(vol_rem, req_y)
            vol_rem = vol_rem - vol_y

            rem_p = np.maximum(0.0, avail_p - vol_p)
            rem_y = np.maximum(0.0, avail_y - vol_y)
            if prim_first:
                add_p = np.minimum(vol_rem, rem_p)
                vol_p = vol_p + add_p
                rem_p = rem_p - add_p
                add_y = np.minimum(vol_rem - add_p, rem_y)
                vol_y = vol_y + add_y
                rem_y = rem_y - add_y

                c_rem = np.maximum(0.0, actual_conv)
                c_p = np.minimum(c_rem, rem_p)
                c_y = np.minimum(np.maximum(0.0, c_rem - c_p), rem_y)
            else:
                add_y = np.minimum(vol_rem, rem_y)
                vol_y = vol_y + add_y
                rem_y = rem_y - add_y
                add_p = np.minimum(vol_rem - add_y, rem_p)
                vol_p = vol_p + add_p
                rem_p = rem_p - add_p

                c_rem = np.maximum(0.0, actual_conv)
                c_y = np.minimum(c_rem, rem_y)
                c_p = np.minimum(np.maximum(0.0, c_rem - c_y), rem_p)
            return vol_p, vol_y, c_p, c_y

        any_pen_age = bool(
            prim_locked
            or sp_locked
            or pen_age_p < ROTH_PENALTY_FREE_AGE
            or (is_mfj and pen_age_y < ROTH_PENALTY_FREE_AGE)
        )

        def _eval_friction_arrays(
            g_ord_arr: Any,
            ltcg_arr: Any,
            vol_arr: Any,
            conv_arr: Any,
            t_int_arr: Any = tax_int_s,
            av_p_arr: Any = t_prim_ar_s,
            av_y_arr: Any = t_yng_ar_s,
            rq_p_arr: Any = prim_req_s,
            rq_y_arr: Any = sp_req_s,
        ) -> Dict[str, np.ndarray]:
            if any_pen_age:
                vp, vy, cp, cy = _alloc_two_owner_grid(
                    vol_arr,
                    conv_arr,
                    avail_p=av_p_arr,
                    avail_y=av_y_arr,
                    req_p=rq_p_arr,
                    req_y=rq_y_arr,
                )
            else:
                vp = vy = cp = cy = 0.0
            return evaluate_annual_friction_grid(
                age=age_for_fric, gross_ordinary_income=g_ord_arr, realized_ltcg=ltcg_arr,
                taxable_interest=t_int_arr, state=state, ss_income=ss_this_year,
                filing_status=eff_fs_a, household_size=eff_hh_a, state_tax_rate=state_tax_rate,
                market_premium=market_premium, lookback_magi=own_lookback_magi,
                avoid_medicaid=avoid_medicaid, num_seniors=n_medicare, enable_sepp=enable_sepp,
                spouse_age_diff=eff_spouse_diff_a, tax_year=cal_year,
                extend_senior_bonus=extend_senior_bonus, primary_sepp_schedule=eff_p_sepp,
                spouse_sepp_schedule=eff_s_sepp, w_primary_voluntary=vp, w_younger_voluntary=vy,
                c_primary=cp, c_younger=cy, primary_avail_after_rmd=av_p_arr,
                younger_avail_after_rmd=av_y_arr, primary_owner_age=pen_age_p,
                younger_owner_age=pen_age_y, inflation_rate=inflation_rate,
                primary_sepp_ytd=sepp_ytd_p, younger_sepp_ytd=sepp_ytd_y,
                local_tax_rate=local_tax_rate,
                flat_state_tax_rate_override=flat_state_tax_rate_override,
                future_state=future_state, future_state_year=future_state_year,
                schedule_a=yr_sched_a, extend_salt_cap=extend_salt_cap,
            )

        top_state_cg_rate_a = resolve_state_top_ltcg_rate(norm_state_a, eff_fs_a, stage1_profile)
        roth_bonus_a = max(0.0, dp_roth_factor - 1.0)
        min_active_pen_age_a = (
            min(pen_age_p, pen_age_y) if (is_mfj and not is_survivor_a) else pen_age_p
        )
        fpl_400_a = 4.0 * calculate_fpl(eff_hh_a, norm_state_a) if has_aca_exp_a else 0.0
        eff_sr_a = (
            min(n_medicare, 2 if eff_fs_a == FILING_STATUS_MARRIED_JOINT else 1)
            if n_medicare > 0
            else 0
        )
        std_ded_cg_a = STANDARD_DEDUCTION[eff_fs_a] + (
            AGE_65_ADD_ON[eff_fs_a] * eff_sr_a if eff_sr_a > 0 else 0.0
        )
        cg_lim0_a = CAPITAL_GAINS_TAX_BRACKETS[eff_fs_a][0][1]
        defl_a = get_statutory_deflator(tax_year=cal_year, inflation_rate=inflation_rate)
        niit_lim_a = NIIT_THRESHOLDS[eff_fs_a] / defl_a
        ss_t1_a, ss_t2_a = (
            SOCIAL_SECURITY_COMBINED_INCOME_LIMITS[eff_fs_a][0] / defl_a,
            SOCIAL_SECURITY_COMBINED_INCOME_LIMITS[eff_fs_a][1] / defl_a,
        )

        def _evaluate_stage1_action_grid(
            planned_conv_s: Any,
            planned_proactive_trad_s: Any,
            is_voluntary_conv: bool,
            *,
            mask_3d: Optional[np.ndarray] = None,
            preserve_stepup: bool = False,
        ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
            is_masked = mask_3d is not None
            if is_masked:
                nr_loc = n_r
                tp_loc = t_prim_after_rmd[mask_3d]
                ty_loc = t_yng_after_rmd[mask_3d]
                pr_loc: Any = (
                    prim_req_grid[mask_3d] if isinstance(prim_req_grid, np.ndarray) else prim_req_grid
                )
                sr_loc: Any = (
                    sp_req_grid[mask_3d] if isinstance(sp_req_grid, np.ndarray) else sp_req_grid
                )
                ms_loc: Any = (
                    mandatory_sepp_grid[mask_3d]
                    if isinstance(mandatory_sepp_grid, np.ndarray)
                    else mandatory_sepp_grid
                )
                fr_loc = forced_rmd_grid[mask_3d]
                ti_loc = tax_int_grid[mask_3d]
                qd_loc: Any = qual_div_grid[mask_3d] if has_qual_div else 0.0
                cg_loc = cash_grown_grid[mask_3d]
                gf_loc = gain_frac_grid[mask_3d]
                rg_loc = roth_grown_grid[mask_3d]
                cn0_loc: Any = (
                    cash_needed_0[mask_3d] if isinstance(cash_needed_0, np.ndarray) else cash_needed_0
                )
                ei_loc: Any = (
                    excess_inflow[mask_3d] if isinstance(excess_inflow, np.ndarray) else excess_inflow
                )
                er_loc = np.maximum(0.0, fr_loc - cn0_loc)
                cn1_loc = np.maximum(0.0, cn0_loc - fr_loc)
                ct_ar_loc = tp_loc + ty_loc
                nlc_loc = (0.0 if prim_locked else tp_loc) + (0.0 if sp_locked else ty_loc)
            else:
                if isinstance(planned_conv_s, np.ndarray) and planned_conv_s.ndim == 3:
                    nr_loc = int(planned_conv_s.shape[1])
                else:
                    nr_loc = n_r_eff

                if nr_loc == n_r_eff:
                    tp_loc = t_prim_ar_s
                    ty_loc = t_yng_ar_s
                    pr_loc = prim_req_s
                    sr_loc = sp_req_s
                    ms_loc = mand_sepp_s
                    fr_loc = forced_rmd_s
                    ti_loc = tax_int_s
                    qd_loc = qual_div_s
                    cg_loc = cash_grown_s
                    gf_loc = gain_frac_s
                    rg_loc = roth_grown_s
                    er_loc = excess_rmd_s
                    cn1_loc = cash_needed_1_s
                    ct_ar_loc = curr_trad_ar_s
                    nlc_loc = non_locked_cap_s
                    ei_loc = excess_inflow
                else:
                    sl_loc = slice(0, nr_loc)
                    tp_loc = t_prim_after_rmd[:, sl_loc, :]
                    ty_loc = t_yng_after_rmd[:, sl_loc, :]
                    pr_loc = prim_req_grid[:, sl_loc, :] if isinstance(prim_req_grid, np.ndarray) else prim_req_grid
                    sr_loc = sp_req_grid[:, sl_loc, :] if isinstance(sp_req_grid, np.ndarray) else sp_req_grid
                    ms_loc = mandatory_sepp_grid[:, sl_loc, :] if isinstance(mandatory_sepp_grid, np.ndarray) else mandatory_sepp_grid
                    fr_loc = forced_rmd_grid[:, sl_loc, :]
                    ti_loc = tax_int_grid[:, sl_loc, :]
                    qd_loc = qual_div_grid[:, sl_loc, :] if has_qual_div else 0.0
                    cg_loc = cash_grown_grid[:, sl_loc, :]
                    gf_loc = gain_frac_grid[:, sl_loc, :]
                    rg_loc = roth_grown_grid[:, sl_loc, :]
                    cn0_loc = cash_needed_0[:, sl_loc, :] if spend_is_grid else cash_needed_0
                    ei_loc = excess_inflow[:, sl_loc, :] if spend_is_grid else excess_inflow
                    er_loc = np.maximum(0.0, fr_loc - cn0_loc)
                    cn1_loc = np.maximum(0.0, cn0_loc - fr_loc)
                    ct_ar_loc = tp_loc + ty_loc
                    nlc_loc = (0.0 if prim_locked else tp_loc) + (0.0 if sp_locked else ty_loc)

            desired_proactive = np.maximum(
                ms_loc,
                np.maximum(0.0, planned_proactive_trad_s - fr_loc),
            )
            proactive_trad = np.minimum(ct_ar_loc, desired_proactive)
            curr_trad_1 = ct_ar_loc - proactive_trad
            proactive_for_spend = np.minimum(proactive_trad, cn1_loc)
            cash_needed_2 = cn1_loc - proactive_for_spend
            excess_proactive_trad = proactive_trad - proactive_for_spend

            # Step 4: Spending drawdown waterfall (`Taxable -> pre-conversion Roth -> Traditional`,
            # or `0%-LTCG Taxable -> penalty-free Roth -> 15%+ Taxable -> <60 Roth` under `preserve_stepup`)
            if not preserve_stepup:
                w_taxable = np.minimum(cg_loc, cash_needed_2)
                rem_cash = cg_loc - w_taxable
                cash_needed_3 = cash_needed_2 - w_taxable
                w_roth_s = np.minimum(rg_loc, cash_needed_3)
                cash_needed_4 = cash_needed_3 - w_roth_s
                pf_roth_rem_s: Optional[np.ndarray] = None
            else:
                pf_roth_cap = (
                    rg_loc
                    if (min_active_pen_age_a >= ROTH_PENALTY_FREE_AGE or initial_roth_contrib_basis is None or (age - retirement_age) >= 5)
                    else np.minimum(rg_loc, max(0.0, float(initial_roth_contrib_basis)))
                )
                est_c4 = np.minimum(curr_trad_1, np.maximum(0.0, planned_conv_s))
                base_ord_c4 = fr_loc + proactive_trad + est_c4 + other_inc + yr0_ord_ytd + ti_loc
                if ss_this_year > 0.0:
                    half_ss_a, max_ss_a = 0.5 * ss_this_year, 0.85 * ss_this_year
                    comb_c4 = base_ord_c4 + qd_loc + half_ss_a
                    ss_c1 = np.minimum(half_ss_a, 0.5 * np.maximum(0.0, comb_c4 - ss_t1_a))
                    ss_c2 = np.minimum(
                        max_ss_a,
                        0.5 * min(ss_this_year, ss_t2_a - ss_t1_a) + 0.85 * np.maximum(0.0, comb_c4 - ss_t2_a),
                    )
                    t_ss_c4: Any = np.where(comb_c4 <= ss_t1_a, 0.0, np.where(comb_c4 <= ss_t2_a, ss_c1, ss_c2))
                else:
                    comb_c4 = base_ord_c4
                    max_ss_a = 0.0
                    t_ss_c4 = 0.0
                agi_c4 = base_ord_c4 + t_ss_c4 + qd_loc
                room_cg = np.maximum(
                    0.0, np.minimum(std_ded_cg_a + cg_lim0_a - MARGIN - agi_c4, niit_lim_a - MARGIN - agi_c4)
                )
                if ss_this_year > 0.0:
                    rm_t1 = np.maximum(0.0, ss_t1_a - comb_c4)
                    ord_c4 = base_ord_c4 + t_ss_c4
                    rm_phase = np.where(
                        ord_c4 >= std_ded_cg_a - 1.0,
                        rm_t1,
                        np.minimum(room_cg / 1.85, rm_t1 + np.maximum(0.0, std_ded_cg_a - MARGIN - ord_c4) / 0.85),
                    )
                    room_cg = np.where(t_ss_c4 < max_ss_a - 1.0, np.minimum(room_cg, rm_phase), room_cg)
                if has_aca_exp_a:
                    aca_c4 = base_ord_c4 + ss_this_year + qd_loc
                    room_cg = np.where(
                        aca_c4 <= fpl_400_a,
                        np.where(
                            gf_loc * (0.0996 + top_state_cg_rate_a) > roth_bonus_a,
                            0.0,
                            np.minimum(room_cg, np.maximum(0.0, fpl_400_a - MARGIN - aca_c4)),
                        ),
                        room_cg,
                    )
                if top_state_cg_rate_a > 0.0 and norm_state_a != "WA":
                    room_cg = np.where(gf_loc * top_state_cg_rate_a > roth_bonus_a, 0.0, room_cg)
                cap0_loc = np.where(
                    gf_loc <= 1e-9, cg_loc, np.minimum(cg_loc, room_cg / np.maximum(gf_loc, 1e-9))
                )
                w_tax_0 = np.minimum(cap0_loc, cash_needed_2)
                need_p1 = cash_needed_2 - w_tax_0
                w_r_pf = np.minimum(pf_roth_cap, need_p1)
                need_p2 = need_p1 - w_r_pf
                w_tax_1 = np.minimum(cg_loc - w_tax_0, need_p2)
                need_p3 = need_p2 - w_tax_1
                w_r_rem = np.minimum(rg_loc - w_r_pf, need_p3)
                w_taxable = w_tax_0 + w_tax_1
                w_roth_s = w_r_pf + w_r_rem
                rem_cash = cg_loc - w_taxable
                cash_needed_4 = need_p3 - w_r_rem
                pf_roth_rem_s = np.maximum(0.0, pf_roth_cap - w_roth_s)
            ltcg_4 = w_taxable * gf_loc + qd_loc

            draw_trad_spend = np.minimum(curr_trad_1, cash_needed_4)
            curr_trad_2 = curr_trad_1 - draw_trad_spend
            spend_shortfall_s = cash_needed_4 - draw_trad_spend
            w_trad_0 = proactive_trad + draw_trad_spend

            # Step 5a & 5b: Voluntary Roth conversion + Medicaid floor top-up
            actual_c_s = np.minimum(curr_trad_2, np.maximum(0.0, planned_conv_s))
            curr_trad_3 = curr_trad_2 - actual_c_s

            if avoid_medicaid and has_aca_exp_a:
                avail_topup = np.minimum(
                    curr_trad_3,
                    np.maximum(0.0, nlc_loc - (w_trad_0 - ms_loc) - actual_c_s),
                )
                proj_aca = (
                    fr_loc
                    + actual_c_s
                    + w_trad_0
                    + other_inc
                    + yr0_ord_ytd
                    + ti_loc
                    + ss_this_year
                    + ltcg_4
                )
                draw_extra = np.where(
                    proj_aca < medicaid_thresh_a,
                    np.minimum(avail_topup, np.maximum(0.0, (medicaid_thresh_a + 1.0) - proj_aca)),
                    0.0,
                )
                w_trad_pre7d_s = w_trad_0 + draw_extra
                rem_trad_s = curr_trad_3 - draw_extra
            else:
                draw_extra = 0.0
                w_trad_pre7d_s = w_trad_0
                rem_trad_s = curr_trad_3

            gross_ord_pre7d_s = (
                fr_loc + actual_c_s + w_trad_pre7d_s + other_inc + yr0_ord_ytd + ti_loc
            )
            cash_buffers_s = ei_loc + er_loc + excess_proactive_trad + draw_extra

            fric_1 = _eval_friction_arrays(
                gross_ord_pre7d_s,
                ltcg_4,
                w_trad_pre7d_s,
                actual_c_s,
                t_int_arr=ti_loc,
                av_p_arr=tp_loc,
                av_y_arr=ty_loc,
                rq_p_arr=pr_loc,
                rq_y_arr=sr_loc,
            )
            bill_s = fric_1["total_bill"].copy()
            agi_s = fric_1["agi"].copy()
            magi_s = fric_1["magi"].copy()

            unpaid_after_buf_s = np.maximum(0.0, bill_s - cash_buffers_s)
            if preserve_stepup and pf_roth_rem_s is not None:
                draw_roth_pre7a_s = np.minimum(pf_roth_rem_s, unpaid_after_buf_s)
                unpaid_after_buf_s = unpaid_after_buf_s - draw_roth_pre7a_s
            else:
                draw_roth_pre7a_s = 0.0
            draw_cash_7a_s = np.minimum(rem_cash, unpaid_after_buf_s)

            # Step 7a cliff-safe secondary LTCG settlement (splitting at downward Medicaid boundary)
            mask_7a = (unpaid_after_buf_s > 1e-2) & (rem_cash > 1e-2) & (gf_loc > 1e-9)
            if np.any(mask_7a):
                g_sub, l4_sub, gf_sub, rc_sub = (
                    gross_ord_pre7d_s[mask_7a], ltcg_4[mask_7a], gf_loc[mask_7a], rem_cash[mask_7a],
                )
                cb_sub = (cash_buffers_s + draw_roth_pre7a_s)[mask_7a]
                ti_sub = np.broadcast_to(ti_loc, mask_7a.shape)[mask_7a]
                if any_pen_age:
                    wt_sub: Any = w_trad_pre7d_s[mask_7a]
                    ac_sub: Any = np.broadcast_to(actual_c_s, mask_7a.shape)[mask_7a]
                    ap_sub: Any = np.broadcast_to(tp_loc, mask_7a.shape)[mask_7a]
                    ay_sub: Any = np.broadcast_to(ty_loc, mask_7a.shape)[mask_7a]
                    rp_sub: Any = np.broadcast_to(pr_loc, mask_7a.shape)[mask_7a]
                    ry_sub: Any = np.broadcast_to(sr_loc, mask_7a.shape)[mask_7a]
                else:
                    wt_sub = ac_sub = ap_sub = ay_sub = rp_sub = ry_sub = None
                b_sub, agi_sub, magi_sub = bill_s[mask_7a].copy(), agi_s[mask_7a].copy(), magi_s[mask_7a].copy()
                dc_sub, d_floor_7a = np.zeros_like(rc_sub), np.zeros_like(rc_sub)
                settled_7a_mask = np.zeros(rc_sub.shape, dtype=bool)

                def _eval_7a_sub(idx_s: np.ndarray, dc_v: np.ndarray) -> Dict[str, np.ndarray]:
                    return _eval_friction_arrays(
                        g_sub[idx_s], l4_sub[idx_s] + dc_v * gf_sub[idx_s],
                        wt_sub[idx_s] if any_pen_age else 0.0, ac_sub[idx_s] if any_pen_age else 0.0,
                        t_int_arr=ti_sub[idx_s],
                        av_p_arr=ap_sub[idx_s] if any_pen_age else 0.0, av_y_arr=ay_sub[idx_s] if any_pen_age else 0.0,
                        rq_p_arr=rp_sub[idx_s] if any_pen_age else 0.0, rq_y_arr=ry_sub[idx_s] if any_pen_age else 0.0,
                    )

                if has_downward_med_a:
                    aca_pre_sub = g_sub + ss_this_year + l4_sub
                    below_med = aca_pre_sub < medicaid_thresh_a
                    if np.any(below_med):
                        bm_idx = np.flatnonzero(below_med)
                        d_pre_cap = np.minimum(
                            rc_sub[bm_idx],
                            np.maximum(0.0, (medicaid_thresh_a - aca_pre_sub[bm_idx] - 1e-7) / gf_sub[bm_idx]),
                        )
                        dc_pre, b_pre, f_pre_last = np.zeros_like(d_pre_cap), b_sub[bm_idx].copy(), None
                        for _ in range(5):
                            dc_pre = np.minimum(
                                d_pre_cap, np.maximum(dc_pre, np.maximum(0.0, b_pre - cb_sub[bm_idx]))
                            )
                            f_pre_last = _eval_7a_sub(bm_idx, dc_pre)
                            b_pre = f_pre_last["total_bill"]

                        ok_pre = (b_pre - (cb_sub[bm_idx] + dc_pre)) <= 1e-2
                        if np.any(ok_pre) and f_pre_last is not None:
                            ok_glob = bm_idx[ok_pre]
                            dc_sub[ok_glob], b_sub[ok_glob] = dc_pre[ok_pre], b_pre[ok_pre]
                            agi_sub[ok_glob], magi_sub[ok_glob] = f_pre_last["agi"][ok_pre], f_pre_last["magi"][ok_pre]
                            settled_7a_mask[ok_glob] = True

                        need_post = bm_idx[~ok_pre]
                        if need_post.size > 0:
                            d_post_fl = (medicaid_thresh_a - aca_pre_sub[need_post] + 1e-5) / gf_sub[need_post]
                            d_init_p = np.minimum(rc_sub[need_post], np.maximum(0.0, d_post_fl))
                            d_floor_7a[need_post] = dc_sub[need_post] = d_init_p
                            f_post_0 = _eval_7a_sub(need_post, d_init_p)
                            b_sub[need_post], agi_sub[need_post], magi_sub[need_post] = (
                                f_post_0["total_bill"], f_post_0["agi"], f_post_0["magi"],
                            )

                hc_7a_sub = fric_1["health_cost"][mask_7a].copy()
                for step_7a in range(12):
                    act_7a = np.flatnonzero(
                        (~settled_7a_mask) & ((b_sub - (cb_sub + dc_sub)) > 1e-2) & (dc_sub < (rc_sub - 1e-6))
                    )
                    if act_7a.size == 0:
                        break
                    dc_old, b_old = dc_sub[act_7a], b_sub[act_7a]
                    dc_new = np.minimum(
                        rc_sub[act_7a], np.maximum(d_floor_7a[act_7a], np.maximum(dc_old, b_old - cb_sub[act_7a]))
                    )
                    f_a = _eval_7a_sub(act_7a, dc_new)
                    dc_sub[act_7a], b_sub[act_7a] = dc_new, f_a["total_bill"]
                    agi_sub[act_7a], magi_sub[act_7a], hc_7a_sub[act_7a] = (
                        f_a["agi"], f_a["magi"], f_a["health_cost"],
                    )
                    if step_7a in (0, 2):
                        def_7a, sp_7a = b_sub[act_7a] - (cb_sub[act_7a] + dc_new), dc_new - dc_old
                        c_loc = np.flatnonzero((def_7a > 1e-2) & (sp_7a > 1e-5))
                        if c_loc.size > 0:
                            s7_i = act_7a[c_loc]
                            m7_a = (b_sub[s7_i] - b_old[c_loc]) / sp_7a[c_loc]
                            ok7_m = (m7_a >= 0.0) & (m7_a < 0.95)
                            if np.any(ok7_m):
                                mi7, mv7 = s7_i[ok7_m], m7_a[ok7_m]
                                df7 = b_sub[mi7] - (cb_sub[mi7] + dc_sub[mi7])
                                dt7 = np.minimum(rc_sub[mi7], dc_sub[mi7] + (df7 + 1e-6) / (1.0 - mv7))
                                dd7 = np.maximum(0.0, dt7 - dc_sub[mi7])
                                ft7 = _eval_7a_sub(mi7, dt7)
                                df_t7 = ft7["total_bill"] - (cb_sub[mi7] + dt7)
                                ok_t7 = (
                                    (dd7 > 1e-6)
                                    & ((ft7["health_cost"] - hc_7a_sub[mi7]) <= (0.25 * dd7 + 5.0))
                                    & (df_t7 >= -1e-3)
                                    & ((df_t7 <= 1e-2) | (df_t7 < 0.85 * df7))
                                )
                                if np.any(ok_t7):
                                    ai7 = mi7[ok_t7]
                                    dc_sub[ai7], b_sub[ai7] = dt7[ok_t7], ft7["total_bill"][ok_t7]
                                    agi_sub[ai7], magi_sub[ai7], hc_7a_sub[ai7] = (
                                        ft7["agi"][ok_t7], ft7["magi"][ok_t7], ft7["health_cost"][ok_t7],
                                    )

                draw_cash_7a_s[mask_7a] = dc_sub
                bill_s[mask_7a] = b_sub
                agi_s[mask_7a] = agi_sub
                magi_s[mask_7a] = magi_sub

            ltcg_total_s = ltcg_4 + draw_cash_7a_s * gf_loc
            prior_pre7a_s = cash_buffers_s + draw_roth_pre7a_s
            total_over_7a_s = np.maximum(0.0, (prior_pre7a_s + draw_cash_7a_s) - bill_s)
            overshoot_cash_7a_s = np.minimum(draw_cash_7a_s, total_over_7a_s)
            paid_cash_7a_s = draw_cash_7a_s - overshoot_cash_7a_s
            rem_bill_pre7a_s = np.maximum(0.0, bill_s - paid_cash_7a_s)
            paid_buf_s = np.minimum(cash_buffers_s, rem_bill_pre7a_s)
            paid_roth_pre7a_s = (
                np.minimum(draw_roth_pre7a_s, np.maximum(0.0, rem_bill_pre7a_s - paid_buf_s))
                if preserve_stepup
                else 0.0
            )
            unspent_buf_s = cash_buffers_s - paid_buf_s
            rem_cash_after_7a_s = rem_cash - paid_cash_7a_s
            unpaid_after_7a_s = np.maximum(0.0, rem_bill_pre7a_s - paid_buf_s - paid_roth_pre7a_s)

            # Expand compressed Roth axis `(n_t, nr_loc, n_c)` -> `(n_t, n_r, n_c)` for Step 7c/7d
            if is_masked:
                rem_roth = rg_loc - w_roth_s - paid_roth_pre7a_s
                unpaid_after_7a = unpaid_after_7a_s
                draw_roth_7c = paid_roth_pre7a_s + np.minimum(rem_roth, unpaid_after_7a)
                rem_roth_after_7c = rem_roth - np.minimum(rem_roth, unpaid_after_7a)
                unpaid_after_7c = unpaid_after_7a - np.minimum(rem_roth, unpaid_after_7a)
                rem_trad = rem_trad_s
                bill_final = bill_s
                agi_final = agi_s
                magi_final = magi_s
                paid_buf = paid_buf_s
                unspent_buf = unspent_buf_s
                paid_cash_7a = paid_cash_7a_s
                rem_cash_after_7a = rem_cash_after_7a_s
                spend_shortfall = spend_shortfall_s
                actual_c = actual_c_s
                magi_pre7d_full = magi_final.copy()
                draw_trad_7d = np.zeros_like(rem_trad)
            else:
                w_roth_full = _expand_slice_r(w_roth_s, nr_loc)
                paid_roth_pre7a_full = _expand_slice_r(paid_roth_pre7a_s, nr_loc) if preserve_stepup else 0.0
                rem_roth = roth_grown_grid - w_roth_full - paid_roth_pre7a_full
                unpaid_after_7a = _expand_slice_r(unpaid_after_7a_s, nr_loc)
                draw_r_rem = np.minimum(rem_roth, unpaid_after_7a)
                draw_roth_7c = paid_roth_pre7a_full + draw_r_rem
                rem_roth_after_7c = rem_roth - draw_r_rem
                unpaid_after_7c = unpaid_after_7a - draw_r_rem

                rem_trad = _expand_slice_r(rem_trad_s, nr_loc)
                bill_final = _expand_slice_r(bill_s, nr_loc).copy() if nr_loc < n_r else bill_s
                agi_final = _expand_slice_r(agi_s, nr_loc).copy() if nr_loc < n_r else agi_s
                magi_final = _expand_slice_r(magi_s, nr_loc).copy() if nr_loc < n_r else magi_s
                paid_buf = _expand_slice_r(paid_buf_s, nr_loc)
                unspent_buf = _expand_slice_r(unspent_buf_s, nr_loc)
                paid_cash_7a = _expand_slice_r(paid_cash_7a_s, nr_loc)
                rem_cash_after_7a = _expand_slice_r(rem_cash_after_7a_s, nr_loc)
                spend_shortfall = _expand_slice_r(spend_shortfall_s, nr_loc)
                actual_c = _expand_slice_r(actual_c_s, nr_loc)
                magi_pre7d_full = magi_final.copy()
                draw_trad_7d = np.zeros_like(T_grid)

            # Step 7d: Active-subset cliff-safe Kleene + convex-safe secant Traditional settlement
            mask_7d = (unpaid_after_7c > 1e-2) & (rem_trad > 1e-2)
            if np.any(mask_7d):
                if is_masked:
                    g7_sub = gross_ord_pre7d_s[mask_7d]
                    lt7_sub = ltcg_total_s[mask_7d]
                    wt7_sub = w_trad_pre7d_s[mask_7d]
                    ac7_sub = np.broadcast_to(actual_c, mask_7d.shape)[mask_7d]
                    ti7_sub = ti_loc[mask_7d]
                    ap7_sub = tp_loc[mask_7d]
                    ay7_sub = ty_loc[mask_7d]
                    rp7_sub = np.broadcast_to(pr_loc, mask_7d.shape)[mask_7d]
                    ry7_sub = np.broadcast_to(sr_loc, mask_7d.shape)[mask_7d]
                else:
                    gross_ord_pre7d = _expand_slice_r(gross_ord_pre7d_s, nr_loc)
                    ltcg_total_full = _expand_slice_r(ltcg_total_s, nr_loc)
                    w_trad_pre7d = _expand_slice_r(w_trad_pre7d_s, nr_loc)
                    g7_sub = gross_ord_pre7d[mask_7d]
                    lt7_sub = ltcg_total_full[mask_7d]
                    wt7_sub = w_trad_pre7d[mask_7d]
                    ac7_sub = actual_c[mask_7d]
                    ti7_sub = tax_int_grid[mask_7d]
                    ap7_sub = t_prim_after_rmd[mask_7d]
                    ay7_sub = t_yng_after_rmd[mask_7d]
                    rp7_sub = np.broadcast_to(prim_req_grid, mask_7d.shape)[mask_7d]
                    ry7_sub = np.broadcast_to(sp_req_grid, mask_7d.shape)[mask_7d]
                rt7_sub = rem_trad[mask_7d]
                prior7_sub = (paid_buf + paid_cash_7a + draw_roth_7c)[mask_7d]
                b7_sub = bill_final[mask_7d].copy()
                agi7_sub = agi_final[mask_7d].copy()
                magi7_sub = magi_final[mask_7d].copy()
                d7_sub = np.zeros_like(rt7_sub)
                d_floor_7d = np.zeros_like(rt7_sub)
                settled_7d_mask = np.zeros(rt7_sub.shape, dtype=bool)

                if has_downward_med_a:
                    aca_pre7d = g7_sub + ss_this_year + lt7_sub
                    below_med7 = aca_pre7d < medicaid_thresh_a
                    if np.any(below_med7):
                        bm7 = np.flatnonzero(below_med7)
                        d_pre7_cap = np.minimum(
                            rt7_sub[bm7], np.maximum(0.0, medicaid_thresh_a - aca_pre7d[bm7] - 1e-7)
                        )
                        d_pre7 = np.zeros_like(d_pre7_cap)
                        b_pre7 = b7_sub[bm7].copy()
                        f_pre7 = None
                        for _ in range(5):
                            d_pre7 = np.minimum(
                                d_pre7_cap, np.maximum(d_pre7, np.maximum(0.0, b_pre7 - prior7_sub[bm7]))
                            )
                            f_pre7 = _eval_friction_arrays(
                                g7_sub[bm7] + d_pre7,
                                lt7_sub[bm7],
                                wt7_sub[bm7] + d_pre7,
                                ac7_sub[bm7],
                                t_int_arr=ti7_sub[bm7],
                                av_p_arr=ap7_sub[bm7],
                                av_y_arr=ay7_sub[bm7],
                                rq_p_arr=rp7_sub[bm7],
                                rq_y_arr=ry7_sub[bm7],
                            )
                            b_pre7 = f_pre7["total_bill"]

                        ok_p7 = (b_pre7 - (prior7_sub[bm7] + d_pre7)) <= 1e-2
                        if np.any(ok_p7) and f_pre7 is not None:
                            ok7_g = bm7[ok_p7]
                            d7_sub[ok7_g] = d_pre7[ok_p7]
                            b7_sub[ok7_g] = b_pre7[ok_p7]
                            agi7_sub[ok7_g] = f_pre7["agi"][ok_p7]
                            magi7_sub[ok7_g] = f_pre7["magi"][ok_p7]
                            settled_7d_mask[ok7_g] = True

                        need_p7 = bm7[~ok_p7]
                        if need_p7.size > 0:
                            d_p7_fl = np.minimum(
                                rt7_sub[need_p7],
                                np.maximum(0.0, medicaid_thresh_a - aca_pre7d[need_p7] + 1e-5),
                            )
                            d_floor_7d[need_p7] = d_p7_fl
                            d7_sub[need_p7] = d_p7_fl
                            fp7_0 = _eval_friction_arrays(
                                g7_sub[need_p7] + d_p7_fl,
                                lt7_sub[need_p7],
                                wt7_sub[need_p7] + d_p7_fl,
                                ac7_sub[need_p7],
                                t_int_arr=ti7_sub[need_p7],
                                av_p_arr=ap7_sub[need_p7],
                                av_y_arr=ay7_sub[need_p7],
                                rq_p_arr=rp7_sub[need_p7],
                                rq_y_arr=ry7_sub[need_p7],
                            )
                            b7_sub[need_p7] = fp7_0["total_bill"]
                            agi7_sub[need_p7] = fp7_0["agi"]
                            magi7_sub[need_p7] = fp7_0["magi"]

                d7_prev = d7_sub.copy()
                b7_prev = b7_sub.copy()
                hc7_sub = np.zeros_like(b7_sub)
                pen7_sub = np.zeros_like(b7_sub)
                allow_convex_sec = norm_state_a not in ("VT", "MN")

                for step_7d in range(48):
                    act = np.flatnonzero(
                        (~settled_7d_mask)
                        & ((b7_sub - (prior7_sub + d7_sub)) > 1e-2)
                        & (d7_sub < (rt7_sub - 1e-6))
                    )
                    if act.size == 0:
                        break
                    d_old = d7_sub[act]
                    b_old = b7_sub[act]
                    def_old = np.maximum(0.0, b_old - (prior7_sub[act] + d_old))
                    d_new = np.minimum(rt7_sub[act], np.maximum(d_floor_7d[act], d_old + def_old))
                    f_act = _eval_friction_arrays(
                        g7_sub[act] + d_new,
                        lt7_sub[act],
                        wt7_sub[act] + d_new,
                        ac7_sub[act],
                        t_int_arr=ti7_sub[act],
                        av_p_arr=ap7_sub[act],
                        av_y_arr=ay7_sub[act],
                        rq_p_arr=rp7_sub[act],
                        rq_y_arr=ry7_sub[act],
                    )
                    d7_prev[act] = d_old
                    b7_prev[act] = b_old
                    d7_sub[act] = d_new
                    b7_sub[act] = f_act["total_bill"]
                    agi7_sub[act] = f_act["agi"]
                    magi7_sub[act] = f_act["magi"]
                    hc7_sub[act] = f_act["health_cost"]
                    pen7_sub[act] = f_act["penalty"]

                    if step_7d in (2, 5, 9, 14):
                        def_after = b7_sub[act] - (prior7_sub[act] + d7_sub[act])
                        span_d = d7_sub[act] - d7_prev[act]
                        cand_loc = np.flatnonzero((def_after > 1e-2) & (span_d > 1e-5))
                        if cand_loc.size > 0:
                            s_idx = act[cand_loc]
                            m_est = (b7_sub[s_idx] - b7_prev[s_idx]) / (d7_sub[s_idx] - d7_prev[s_idx])
                            ok_m = (m_est >= 0.0) & (m_est < 0.99)
                            if np.any(ok_m):
                                m_idx = s_idx[ok_m]
                                m_val_s = m_est[ok_m]
                                def_s = b7_sub[m_idx] - (prior7_sub[m_idx] + d7_sub[m_idx])
                                d_try = np.minimum(
                                    rt7_sub[m_idx], d7_sub[m_idx] + def_s / np.maximum(0.01, 1.0 - m_val_s)
                                )
                                dd_try = np.maximum(0.0, d_try - d7_sub[m_idx])
                                f_try = _eval_friction_arrays(
                                    g7_sub[m_idx] + d_try,
                                    lt7_sub[m_idx],
                                    wt7_sub[m_idx] + d_try,
                                    ac7_sub[m_idx],
                                    t_int_arr=ti7_sub[m_idx],
                                    av_p_arr=ap7_sub[m_idx],
                                    av_y_arr=ay7_sub[m_idx],
                                    rq_p_arr=rp7_sub[m_idx],
                                    rq_y_arr=ry7_sub[m_idx],
                                )
                                b_try = f_try["total_bill"]
                                def_try = b_try - (prior7_sub[m_idx] + d_try)
                                no_cliff = (
                                    (dd_try > 1e-6)
                                    & ((f_try["health_cost"] - hc7_sub[m_idx]) <= (0.25 * dd_try + 5.0))
                                    & ((f_try["penalty"] - pen7_sub[m_idx]) <= (0.10 * dd_try + 0.50))
                                    & ((b_try - b7_sub[m_idx]) <= 0.985 * dd_try)
                                )
                                accept_settled = no_cliff & (def_try <= 1e-2)
                                accept_convex = (
                                    allow_convex_sec
                                    & no_cliff
                                    & (def_try > 1e-2)
                                    & (def_try < 0.90 * def_s)
                                )
                                accept_any = accept_settled | accept_convex
                                hc_try = f_try["health_cost"].copy()
                                pen_try = f_try["penalty"].copy()
                                agi_try = f_try["agi"].copy()
                                magi_try = f_try["magi"].copy()
                                if np.any(accept_any):
                                    # Refine any concave overshoots (`def_try < -0.02`) via 16-step bracket bisection
                                    over_loc = np.flatnonzero(accept_settled & (def_try < -0.02))
                                    if over_loc.size > 0:
                                        o_idx = m_idx[over_loc]
                                        lo_b = d7_sub[o_idx].copy()
                                        hi_b = d_try[over_loc].copy()
                                        best_d_b = hi_b.copy()
                                        best_b_b = b_try[over_loc].copy()
                                        best_agi_b = agi_try[over_loc].copy()
                                        best_magi_b = magi_try[over_loc].copy()
                                        best_hc_b = hc_try[over_loc].copy()
                                        best_pen_b = pen_try[over_loc].copy()
                                        for _ in range(16):
                                            mid_b = 0.5 * (lo_b + hi_b)
                                            f_mb = _eval_friction_arrays(
                                                g7_sub[o_idx] + mid_b,
                                                lt7_sub[o_idx],
                                                wt7_sub[o_idx] + mid_b,
                                                ac7_sub[o_idx],
                                                t_int_arr=ti7_sub[o_idx],
                                                av_p_arr=ap7_sub[o_idx],
                                                av_y_arr=ay7_sub[o_idx],
                                                rq_p_arr=rp7_sub[o_idx],
                                                rq_y_arr=ry7_sub[o_idx],
                                            )
                                            ok_mb = (f_mb["total_bill"] - (prior7_sub[o_idx] + mid_b)) <= 0.0
                                            best_d_b = np.where(ok_mb, mid_b, best_d_b)
                                            best_b_b = np.where(ok_mb, f_mb["total_bill"], best_b_b)
                                            best_agi_b = np.where(ok_mb, f_mb["agi"], best_agi_b)
                                            best_magi_b = np.where(ok_mb, f_mb["magi"], best_magi_b)
                                            best_hc_b = np.where(ok_mb, f_mb["health_cost"], best_hc_b)
                                            best_pen_b = np.where(ok_mb, f_mb["penalty"], best_pen_b)
                                            hi_b = np.where(ok_mb, mid_b, hi_b)
                                            lo_b = np.where(ok_mb, lo_b, mid_b)
                                        d_try[over_loc] = best_d_b
                                        b_try[over_loc] = best_b_b
                                        agi_try[over_loc] = best_agi_b
                                        magi_try[over_loc] = best_magi_b
                                        hc_try[over_loc] = best_hc_b
                                        pen_try[over_loc] = best_pen_b

                                    acc_idx = m_idx[accept_any]
                                    d7_sub[acc_idx] = d_try[accept_any]
                                    b7_sub[acc_idx] = b_try[accept_any]
                                    agi7_sub[acc_idx] = agi_try[accept_any]
                                    magi7_sub[acc_idx] = magi_try[accept_any]
                                    hc7_sub[acc_idx] = hc_try[accept_any]
                                    pen7_sub[acc_idx] = pen_try[accept_any]

                draw_trad_7d[mask_7d] = d7_sub
                bill_final[mask_7d] = b7_sub
                agi_final[mask_7d] = agi7_sub
                magi_final[mask_7d] = magi7_sub

            total_settled = paid_buf + paid_cash_7a + draw_roth_7c + draw_trad_7d
            bill_shortfall = np.maximum(0.0, bill_final - total_settled)
            overshoot_7d = np.maximum(0.0, total_settled - bill_final)
            deficit = spend_shortfall + bill_shortfall

            next_t = np.maximum(0.0, rem_trad - draw_trad_7d)
            next_r = np.maximum(0.0, rem_roth_after_7c + actual_c)
            next_c = np.maximum(0.0, rem_cash_after_7a + unspent_buf + overshoot_7d)

            pv_drag: Optional[np.ndarray] = None
            if n_medicare_t2 > 0:
                irmaa_t2_grid = get_irmaa_tier_cost_vectorized(agi_final, eff_fs_t2, n_medicare_t2)
                pv_drag = irmaa_t2_grid / irmaa_disc_2
            w_roth_drawn = (w_roth_s if is_masked else w_roth_full) + draw_roth_7c
            if (
                max_active_pen_age_a < ROTH_PENALTY_FREE_AGE
                and (age - retirement_age) < 5
                and initial_roth_contrib_basis is not None
            ):
                u60_draw_pen = 0.10 * np.maximum(
                    0.0, w_roth_drawn - max(0.0, float(initial_roth_contrib_basis))
                )
                pv_drag = u60_draw_pen if pv_drag is None else (pv_drag + u60_draw_pen)
            if is_voluntary_conv and b_5yr_eff > 1e-6:
                if initial_roth_contrib_basis is not None:
                    init_rb_rem = np.maximum(
                        0.0, max(0.0, float(initial_roth_contrib_basis)) - w_roth_drawn
                    )
                    if (age - retirement_age) < 5:
                        avail_rb = np.minimum(rem_roth_after_7c, init_rb_rem)
                    else:
                        avail_rb = np.minimum(
                            rem_roth_after_7c,
                            np.maximum(
                                init_rb_rem,
                                rem_roth_after_7c / ((1.0 + max(0.0, float(real_return))) ** 5),
                            ),
                        )
                else:
                    avail_rb = np.maximum(0.0, rem_roth_after_7c)
                runway_gap = np.maximum(0.0, b_5yr_eff - (next_c + avail_rb))
                if both_conv_under_60:
                    u60_c: Any = actual_c
                else:
                    wt_full_u = (
                        w_trad_pre7d_s
                        if is_masked
                        else _expand_slice_r(w_trad_pre7d_s, nr_loc)
                    )
                    ap_full_u = tp_loc if is_masked else t_prim_after_rmd
                    ay_full_u = ty_loc if is_masked else t_yng_after_rmd
                    rp_full_u = pr_loc if is_masked else prim_req_grid
                    ry_full_u = sr_loc if is_masked else sp_req_grid
                    _, _, cp_u, cy_u = _alloc_two_owner_grid(
                        wt_full_u,
                        actual_c,
                        avail_p=ap_full_u,
                        avail_y=ay_full_u,
                        req_p=rp_full_u,
                        req_y=ry_full_u,
                    )
                    u60_c = (cp_u if pen_age_p < ROTH_PENALTY_FREE_AGE else 0.0) + (
                        cy_u if (is_mfj and pen_age_y < ROTH_PENALTY_FREE_AGE) else 0.0
                    )
                recap_pen_pv = 0.10 * np.minimum(u60_c, runway_gap)
                pv_drag = recap_pen_pv if pv_drag is None else (pv_drag + recap_pen_pv)

            if pv_drag is not None:
                t_rate_lookup_age = (age + 2) if n_medicare_t2 > 0 else (age + 1)
                t2_rates_1d = trad_irmaa_tax_rate_1d.get(t_rate_lookup_age)
                if t2_rates_1d is not None:
                    if use_dynamic_guardrails and (age + 1) < final_age:
                        eff_spend_next: Any = resolve_guardrail_year_spend(
                            compute_guardrail_target_spend(
                                next_t + next_r + next_c,
                                swr_by_age[age + 1],
                                withdrawal_floor_dollars,
                            ),
                            target_spend,
                            spend_next_yr,
                        )
                    else:
                        eff_spend_next = spend_next_yr
                    est_t2 = np.clip(next_t * growth_factor - eff_spend_next, 0.0, grid_trad[-1])
                    t2_tax_rate_grid: Optional[Any] = np.interp(est_t2, grid_trad, t2_rates_1d)
                else:
                    t2_tax_rate_grid = None
                q_t, q_r, q_c, irmaa_unfunded = _deduct_deferred_irmaa_pv_grid(
                    next_t, next_r, next_c, pv_drag, dp_trad_tax_rate, trad_tax_rate=t2_tax_rate_grid
                )
            else:
                q_t, q_r, q_c = next_t, next_r, next_c
                irmaa_unfunded = np.zeros_like(next_t)

            scores = (
                vectorized_trilinear_interp_3d(
                    V=v_next, q_t=q_t, q_r=q_r, q_c=q_c, n_t=n_t, n_r=n_r, n_c=n_c,
                    max_t=grid_trad[-1], max_r=grid_roth[-1], max_c=grid_cash[-1],
                    step_t=step_t, step_r=step_r, step_c=step_c,
                    grid_r=grid_roth if use_piecewise_roth else None, r_knee=r_knee_eff,
                    step_r_lo=step_r_lo_eff, n_r_lo=n_r_lo, inv_r_span=inv_r_span,
                )
                - comp_mult * irmaa_unfunded
            )
            if use_dynamic_guardrails:
                spend_comp_factor = max(0.0, growth_factor) ** (final_age - 1 - age)
                spend_base_loc: Any = (
                    (spend_grid_3d[mask_3d] if is_masked else spend_grid_3d)
                    if spend_is_grid
                    else spend_this_year
                )
                actual_spend_grid = np.maximum(0.0, spend_base_loc - spend_shortfall)
                scores = scores + actual_spend_grid * spend_comp_factor

            step_deficit_penalty = float(v_next[0, 0, 0]) - comp_mult * np.maximum(0.0, deficit)
            if is_voluntary_conv:
                has_pos_conv = actual_c > 1e-3
                scores = np.where(
                    deficit > 0.01,
                    np.where(has_pos_conv, -np.inf, step_deficit_penalty),
                    scores,
                )
            else:
                scores = np.where(deficit > 0.01, step_deficit_penalty, scores)

            return scores, magi_final, magi_pre7d_full, unpaid_after_7c, ltcg_total_s, w_trad_pre7d_s

        # Always evaluate Candidate 0: exact zero-conversion baseline Step transition
        scores_0, magi_0, magi_pre7d_0, unpaid_7c_0, ltcg_0_s, w_trad_base_s = (
            _evaluate_stage1_action_grid(0.0, 0.0, is_voluntary_conv=False)
        )
        v_current = scores_0.copy()
        p_current = magi_0.copy()

        if eff_do_conversions:
            base_gross_ord_0_s = forced_rmd_s + w_trad_base_s + other_inc + yr0_ord_ytd + tax_int_s
            vp_0, vy_0, _, _ = _alloc_two_owner_grid(w_trad_base_s, 0.0)
            rem_p_0 = np.maximum(0.0, t_prim_ar_s - vp_0)
            rem_y_0 = np.maximum(0.0, t_yng_ar_s - vy_0)
            max_conv_s = (rem_p_0 if prim_conv_ok else 0.0) + (rem_y_0 if yng_conv_ok else 0.0)
            max_conv_full = _expand_slice_r(max_conv_s, n_r_eff)

            if spend_is_grid or location_varies_with_r:
                last_c_full = np.zeros((n_t, n_r, n_c), dtype=np.float64)
                last_magi = magi_0.copy()
                last_magi_pre7d = magi_pre7d_0.copy()
                last_unpaid_7c = unpaid_7c_0.copy()

                for m_val in master_candidates:
                    if stat_age_a >= SENIOR_AGE:
                        target_non_ss = invert_post65_magi_to_non_ss_income(
                            m_val,
                            ss_this_year,
                            eff_fs_a,
                            tax_year=cal_year,
                            inflation_rate=inflation_rate,
                        )
                    else:
                        target_non_ss = max(0.0, m_val - ss_this_year)

                    cand_c_full = np.clip(
                        target_non_ss - (base_gross_ord_0_s + ltcg_0_s), 0.0, max_conv_s
                    )
                    if not np.any(cand_c_full > 1.0):
                        continue

                    changed_mask = np.abs(cand_c_full - last_c_full) > 1e-6
                    if np.any(changed_mask):
                        sc_m, mg_m, mp7_m, u7c_m, _, _ = _evaluate_stage1_action_grid(
                            cand_c_full[changed_mask],
                            0.0,
                            is_voluntary_conv=True,
                            mask_3d=changed_mask,
                        )
                        last_c_full[changed_mask] = cand_c_full[changed_mask]
                        last_magi[changed_mask] = mg_m
                        last_magi_pre7d[changed_mask] = mp7_m
                        last_unpaid_7c[changed_mask] = u7c_m
                        cur_v_sub = v_current[changed_mask]
                        better_sub = sc_m > cur_v_sub
                        if np.any(better_sub):
                            v_current[changed_mask] = np.where(better_sub, sc_m, cur_v_sub)
                            p_current[changed_mask] = np.where(
                                better_sub, mg_m, p_current[changed_mask]
                            )

                    overshot_mask = (cand_c_full > 1.0) & ((last_magi - m_val) > 5.0)
                    if np.any(overshot_mask):
                        ltcg_over_m = np.maximum(0.0, last_magi_pre7d[overshot_mask] - m_val)
                        total_over_m = last_unpaid_7c[overshot_mask] + ltcg_over_m
                        cand_b_sub = np.clip(
                            cand_c_full[overshot_mask] - total_over_m,
                            0.0,
                            max_conv_full[overshot_mask],
                        )
                        if np.any(cand_b_sub > 1.0):
                            pos_b = cand_b_sub > 0.0
                            if np.all(pos_b):
                                mask_b = overshot_mask
                                vals_b = cand_b_sub
                            else:
                                mask_b = np.zeros_like(overshot_mask)
                                mask_b[overshot_mask] = pos_b
                                vals_b = cand_b_sub[pos_b]
                            sc_b, mg_b, _, _, _, _ = _evaluate_stage1_action_grid(
                                vals_b, 0.0, is_voluntary_conv=True, mask_3d=mask_b
                            )
                            cur_vb = v_current[mask_b]
                            better_b = sc_b > cur_vb
                            if np.any(better_b):
                                v_current[mask_b] = np.where(better_b, sc_b, cur_vb)
                                p_current[mask_b] = np.where(better_b, mg_b, p_current[mask_b])
            else:
                last_c_s = np.zeros_like(max_conv_s)
                last_magi = magi_0
                last_magi_pre7d = magi_pre7d_0
                last_unpaid_7c = unpaid_7c_0

                for m_val in master_candidates:
                    if stat_age_a >= SENIOR_AGE:
                        target_non_ss = invert_post65_magi_to_non_ss_income(
                            m_val,
                            ss_this_year,
                            eff_fs_a,
                            tax_year=cal_year,
                            inflation_rate=inflation_rate,
                        )
                    else:
                        target_non_ss = max(0.0, m_val - ss_this_year)

                    cand_c_s = np.clip(
                        target_non_ss - (base_gross_ord_0_s + ltcg_0_s), 0.0, max_conv_s
                    )
                    if not np.any(cand_c_s > 1.0):
                        continue

                    if np.any(np.abs(cand_c_s - last_c_s) > 1e-6):
                        scores, last_magi, last_magi_pre7d, last_unpaid_7c, _, _ = (
                            _evaluate_stage1_action_grid(cand_c_s, 0.0, is_voluntary_conv=True)
                        )
                        last_c_s = cand_c_s
                        better_mask = scores > v_current
                        v_current = np.where(better_mask, scores, v_current)
                        p_current = np.where(better_mask, last_magi, p_current)

                    cand_c_full = _expand_slice_r(cand_c_s, n_r_eff)
                    overshot_mask = (cand_c_full > 1.0) & ((last_magi - m_val) > 5.0)
                    if np.any(overshot_mask):
                        ltcg_over = np.maximum(0.0, last_magi_pre7d - m_val)
                        total_over = last_unpaid_7c + ltcg_over
                        max_u7c = float(np.max(last_unpaid_7c))
                        nr_back = (
                            min(
                                n_r,
                                max(
                                    n_r_eff,
                                    int(
                                        np.searchsorted(
                                            grid_roth * max(0.0, growth_factor),
                                            cash_needed_0 + max_u7c,
                                            side="left",
                                        )
                                    )
                                    + 1,
                                ),
                            )
                            if max_u7c > 1e-2
                            else n_r_eff
                        )
                        sl_b = slice(0, nr_back)
                        cand_c_backed = np.where(
                            overshot_mask[:, sl_b, :],
                            np.clip(
                                cand_c_full[:, sl_b, :] - total_over[:, sl_b, :],
                                0.0,
                                max_conv_full[:, sl_b, :],
                            ),
                            0.0,
                        )
                        if np.any(cand_c_backed > 1.0):
                            scores_b, magi_b, _, _, _, _ = _evaluate_stage1_action_grid(
                                cand_c_backed, 0.0, is_voluntary_conv=True
                            )
                            better_b = scores_b > v_current
                            v_current = np.where(better_b, scores_b, v_current)
                            p_current = np.where(better_b, magi_b, p_current)

        if (
            do_conversions
            and (not all_locked_in_sepp)
            and (
                pen_age_p < ROTH_PENALTY_FREE_AGE
                or (is_mfj and pen_age_y < ROTH_PENALTY_FREE_AGE)
            )
        ):
            # Pre-60 Bridge Rationing candidates (`planned_trad_withdrawal > 0`, capped at `sepp_limit`
            # when SEPP is active; Candidate 0 above already handles mandatory excess draws for solvency)
            trad_grown_s = trad_grown_grid[:, sl_r, :]
            min_tw_full = forced_rmd_grid + mandatory_sepp_grid + 1.0
            last_tw_full = np.zeros((n_t, n_r, n_c), dtype=np.float64)
            for m_val in master_candidates:
                if stat_age_a >= SENIOR_AGE:
                    target_non_ss = invert_post65_magi_to_non_ss_income(
                        m_val,
                        ss_this_year,
                        eff_fs_a,
                        tax_year=cal_year,
                        inflation_rate=inflation_rate,
                    )
                else:
                    target_non_ss = max(0.0, m_val - ss_this_year)

                cand_tw_s = np.maximum(
                    0.0, target_non_ss - other_inc - yr0_ord_ytd - tax_int_s - ltcg_0_s
                )
                if enable_sepp and sepp_limit > 0.0:
                    cand_tw_s = np.minimum(
                        cand_tw_s, max(0.0, sepp_limit - sepp_ytd_p - sepp_ytd_y)
                    )
                cand_tw_s = np.minimum(cand_tw_s, trad_grown_s)
                if not np.any(cand_tw_s > (forced_rmd_s + mand_sepp_s + 1.0)):
                    continue

                if spend_is_grid or location_varies_with_r:
                    cand_tw_full = _expand_slice_r(cand_tw_s, n_r_eff)
                    act_tw = (cand_tw_full > min_tw_full) & (
                        np.abs(cand_tw_full - last_tw_full) > 1e-6
                    )
                    if not np.any(act_tw):
                        continue
                    last_tw_full[act_tw] = cand_tw_full[act_tw]
                    sc_tw, mg_tw, _, _, _, _ = _evaluate_stage1_action_grid(
                        0.0, cand_tw_full[act_tw], is_voluntary_conv=False, mask_3d=act_tw
                    )
                    cur_vtw = v_current[act_tw]
                    better_tw = sc_tw > cur_vtw
                    if np.any(better_tw):
                        v_current[act_tw] = np.where(better_tw, sc_tw, cur_vtw)
                        p_current[act_tw] = np.where(better_tw, mg_tw, p_current[act_tw])
                else:
                    scores, magi_cand, _, _, _, _ = _evaluate_stage1_action_grid(
                        0.0, cand_tw_s, is_voluntary_conv=False
                    )
                    better_mask = scores > v_current
                    v_current = np.where(better_mask, scores, v_current)
                    p_current = np.where(better_mask, magi_cand, p_current)

        if is_heirs_goal and do_conversions and max_active_pen_age_a >= ROTH_PENALTY_FREE_AGE:
            # 5.1 IRC §1014 Step-Up Preservation (`preserve_stepup=True` across post-60 `Roth > 0` nodes)
            cn1_full = np.maximum(0.0, cash_needed_0 - forced_rmd_grid)
            pf_roth_grid = (
                roth_grown_grid
                if (min_active_pen_age_a >= ROTH_PENALTY_FREE_AGE or initial_roth_contrib_basis is None or (age - retirement_age) >= 5)
                else np.minimum(roth_grown_grid, max(0.0, float(initial_roth_contrib_basis)))
            )
            stepup_gain_ok = (cash_grown_grid > 1.0) & (
                gain_frac_grid * (0.238 + top_state_cg_rate_a) > 0.85 * roth_bonus_a
            )
            hurdle_mask = (
                stepup_gain_ok
                & (pf_roth_grid > 1.0)
                & ((cash_grown_grid + pf_roth_grid) > (cn1_full + 1.0))
            )
            if np.any(hurdle_mask):
                sc_ps0, mg_ps0, _mp_ps0, _u7_ps0, ltcg_ps0, wt_ps0 = _evaluate_stage1_action_grid(
                    0.0, 0.0, is_voluntary_conv=False, mask_3d=hurdle_mask, preserve_stepup=True
                )
                cur_vps = v_current[hurdle_mask]
                bet_ps0 = sc_ps0 > (cur_vps + 1e-6)
                if np.any(bet_ps0):
                    v_current[hurdle_mask] = np.where(bet_ps0, sc_ps0, cur_vps)
                    p_current[hurdle_mask] = np.where(bet_ps0, mg_ps0, p_current[hurdle_mask])
                    ps_current[hurdle_mask] = np.where(bet_ps0, 1.0, ps_current[hurdle_mask])
                if eff_do_conversions:
                    base_ord_ps = (
                        forced_rmd_grid[hurdle_mask] + wt_ps0 + other_inc + yr0_ord_ytd + tax_int_grid[hurdle_mask]
                    )
                    max_c_ps = np.maximum(
                        0.0,
                        ((t_prim_after_rmd[hurdle_mask] if prim_conv_ok else 0.0) + (t_yng_after_rmd[hurdle_mask] if yng_conv_ok else 0.0))
                        - np.maximum(0.0, wt_ps0 - (mandatory_sepp_grid[hurdle_mask] if isinstance(mandatory_sepp_grid, np.ndarray) else mandatory_sepp_grid)),
                    )
                    min_req_ns = float(np.min(base_ord_ps + ltcg_ps0)) + 1.0
                    max_req_ns = float(np.max(base_ord_ps + ltcg_ps0 + max_c_ps)) + 1.0
                    last_cps = np.zeros_like(max_c_ps)
                    for m_val in master_candidates:
                        t_ns = (
                            invert_post65_magi_to_non_ss_income(m_val, ss_this_year, eff_fs_a, tax_year=cal_year, inflation_rate=inflation_rate)
                            if stat_age_a >= SENIOR_AGE
                            else max(0.0, m_val - ss_this_year)
                        )
                        if t_ns <= min_req_ns:
                            continue
                        c_ps = np.clip(t_ns - (base_ord_ps + ltcg_ps0), 0.0, max_c_ps)
                        chg_ps = (c_ps > 1.0) & (np.abs(c_ps - last_cps) > 10.0)
                        if not np.any(chg_ps):
                            if t_ns > max_req_ns:
                                break
                            continue
                        last_cps[chg_ps] = c_ps[chg_ps]
                        sub_m = np.zeros_like(hurdle_mask)
                        sub_m[hurdle_mask] = chg_ps
                        sc_c, mg_c, _, _, _, _ = _evaluate_stage1_action_grid(
                            c_ps[chg_ps], 0.0, is_voluntary_conv=True, mask_3d=sub_m, preserve_stepup=True
                        )
                        cur_vc = v_current[sub_m]
                        bet_c = sc_c > (cur_vc + 1e-6)
                        if np.any(bet_c):
                            v_current[sub_m] = np.where(bet_c, sc_c, cur_vc)
                            p_current[sub_m] = np.where(bet_c, mg_c, p_current[sub_m])
                            ps_current[sub_m] = np.where(bet_c, 1.0, ps_current[sub_m])

            # Post-60 proactive Traditional spending draw when penalty-free Roth < spending deficit
            post60_p_ok = (pen_age_p >= ROTH_PENALTY_FREE_AGE) and (not prim_locked)
            post60_y_ok = is_mfj and (pen_age_y >= ROTH_PENALTY_FREE_AGE) and (not sp_locked)
            if post60_p_ok or post60_y_ok:
                post60_cap = (t_prim_after_rmd if post60_p_ok else 0.0) + (t_yng_after_rmd if post60_y_ok else 0.0)
                tw_mask = (
                    stepup_gain_ok
                    & (cn1_full > 1.0)
                    & (post60_cap > 1.0)
                    & ((pf_roth_grid < cn1_full - 1.0) | (not eff_do_conversions))
                )
                if np.any(tw_mask):
                    fr_tw = forced_rmd_grid[tw_mask]
                    cap_tw = post60_cap[tw_mask]
                    rem_def_tw = np.maximum(0.0, cn1_full[tw_mask] - pf_roth_grid[tw_mask])
                    max_sp_tw = fr_tw + np.minimum(cap_tw, rem_def_tw / 0.58 + market_premium * num_aca_a + 2_500.0)
                    for g_div in (1.0, 0.85, 0.74):
                        c_tw = np.minimum(fr_tw + cap_tw, fr_tw + np.maximum(1.0, rem_def_tw) / g_div)
                        sc_t, mg_t, _, _, _, _ = _evaluate_stage1_action_grid(
                            0.0, c_tw, is_voluntary_conv=False, mask_3d=tw_mask, preserve_stepup=True
                        )
                        cur_vt = v_current[tw_mask]
                        bet_t = sc_t > (cur_vt + 1e-6)
                        if np.any(bet_t):
                            v_current[tw_mask] = np.where(bet_t, sc_t, cur_vt)
                            p_current[tw_mask] = np.where(bet_t, mg_t, p_current[tw_mask])
                            tw_current[tw_mask] = np.where(bet_t, c_tw, tw_current[tw_mask])
                            ps_current[tw_mask] = np.where(bet_t, 1.0, ps_current[tw_mask])
                    base_ord_tw = other_inc + yr0_ord_ytd + tax_int_grid[tw_mask]
                    max_sp_ceil = float(np.max(max_sp_tw + base_ord_tw)) + 1.0
                    last_mtw = np.zeros_like(fr_tw)
                    for m_val in master_candidates:
                        t_ns = (
                            invert_post65_magi_to_non_ss_income(m_val, ss_this_year, eff_fs_a, tax_year=cal_year, inflation_rate=inflation_rate)
                            if stat_age_a >= SENIOR_AGE
                            else max(0.0, m_val - ss_this_year)
                        )
                        c_tw_m = np.clip(t_ns - base_ord_tw, 0.0, max_sp_tw)
                        act_m = (c_tw_m > fr_tw + 1.0) & (np.abs(c_tw_m - last_mtw) > 10.0)
                        if not np.any(act_m):
                            if t_ns > max_sp_ceil:
                                break
                            continue
                        last_mtw[act_m] = c_tw_m[act_m]
                        sub_tw = np.zeros_like(tw_mask)
                        sub_tw[tw_mask] = act_m
                        sc_tm, mg_tm, _, _, _, _ = _evaluate_stage1_action_grid(
                            0.0, c_tw_m[act_m], is_voluntary_conv=False, mask_3d=sub_tw, preserve_stepup=True
                        )
                        cur_vtm = v_current[sub_tw]
                        bet_tm = sc_tm > (cur_vtm + 1e-6)
                        if np.any(bet_tm):
                            v_current[sub_tw] = np.where(bet_tm, sc_tm, cur_vtm)
                            p_current[sub_tw] = np.where(bet_tm, mg_tm, p_current[sub_tw])
                            tw_current[sub_tw] = np.where(bet_tm, c_tw_m[act_m], tw_current[sub_tw])
                            ps_current[sub_tw] = np.where(bet_tm, 1.0, ps_current[sub_tw])

        max_spend_yr = float(np.max(spend_grid_3d)) if spend_is_grid else spend_this_year
        fallback_insolvent = float(v_next[0, 0, 0]) - 2.0 * (
            (1.0 + max(0.0, real_return)) ** (final_age - age)
        ) * max(max_spend_yr, 1.0)
        v_current = np.where(np.isneginf(v_current), fallback_insolvent, v_current)
        value_tables[age] = v_current
        policy_tables[age] = p_current
        if np.any(tw_current > 1.0):
            trad_spend_tables[age] = tw_current
        if np.any(ps_current > 0.5):
            preserve_stepup_tables[age] = ps_current

        # Record 1D post-settlement Traditional marginal friction rate along `(T, R=0, C=0)` for
        # endogenous 2-year-lookback IRMAA gross-up when prior years have `$0` Cash and `$0` Roth.
        if stat_age_a >= SENIOR_AGE and ss_this_year > 0.0:
            g_ord_00 = np.array(
                [
                    invert_post65_magi_to_non_ss_income(
                        float(m),
                        ss_this_year,
                        eff_fs_a,
                        tax_year=cal_year,
                        inflation_rate=inflation_rate,
                    )
                    for m in p_current[:, 0, 0]
                ],
                dtype=np.float64,
            )
        else:
            g_ord_00 = np.maximum(0.0, p_current[:, 0, 0] - ss_this_year)
        vol_00 = np.maximum(0.0, g_ord_00 - forced_rmd_grid[:, 0, 0] - other_inc - yr0_ord_ytd)
        rp_00 = prim_req_grid[:, 0, 0] if isinstance(prim_req_grid, np.ndarray) else prim_req_grid
        ry_00 = sp_req_grid[:, 0, 0] if isinstance(sp_req_grid, np.ndarray) else sp_req_grid
        f_00_base = _eval_friction_arrays(
            g_ord_00,
            0.0,
            vol_00,
            0.0,
            t_int_arr=0.0,
            av_p_arr=t_prim_after_rmd[:, 0, 0],
            av_y_arr=t_yng_after_rmd[:, 0, 0],
            rq_p_arr=rp_00,
            rq_y_arr=ry_00,
        )
        f_00_plus = _eval_friction_arrays(
            g_ord_00 + 50.0,
            0.0,
            vol_00 + 50.0,
            0.0,
            t_int_arr=0.0,
            av_p_arr=t_prim_after_rmd[:, 0, 0] + (50.0 * eff_primary_share if is_mfj else 50.0),
            av_y_arr=t_yng_after_rmd[:, 0, 0] + (50.0 * eff_younger_share if is_mfj else 0.0),
            rq_p_arr=rp_00,
            rq_y_arr=ry_00,
        )
        trad_irmaa_tax_rate_1d[age] = np.clip(
            (f_00_plus["total_bill"] - f_00_base["total_bill"]) / 50.0, 0.0, 0.70
        )

    return {
        "grid_trad": grid_trad,
        "grid_roth": grid_roth,
        "grid_cash": grid_cash,
        "value_tables": value_tables,
        "policy_tables": policy_tables,
        "trad_spend_tables": trad_spend_tables,
        "preserve_stepup_tables": preserve_stepup_tables,
        "trad_irmaa_tax_rate_1d": trad_irmaa_tax_rate_1d,
        "sepp_limit": sepp_limit,
    }
