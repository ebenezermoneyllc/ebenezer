"""
Pre-Retirement Working-Year Stepping Engine & Lifecycle Input Helpers.

Provides `execute_pre_retirement_working_step` along with CapEx schedule
extraction helpers (`extract_capex_outflow_and_windfall`,
`extract_capex_qcd_by_owner`), strict input validation
(`require_profile_or_bucket_input`), `resolve_legacy_tax_rate`, and 3D/4D
working-horizon Roth conversion & Beneficiary IRA replay solvers.

Author: Paul Dunn
"""

from dataclasses import replace
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np

from ebenezer.config import DecumulationKeys, OPTIMIZATION_GOAL_SELF
from ebenezer.progress_tracker import check_progress_cancelled
from ebenezer.finance.asset_location import allocate_household_sleeves_across_buckets
from ebenezer.finance.beneficiary_sepp_engine import (
    advance_owner_sepp_schedules, compute_personal_qcd_and_rmd_step, finalize_beneficiary_step,
    step_beneficiary_accounts,
)
from ebenezer.finance.decumulation_models import (
    AccountState, AnnualTrajectoryRow, TaxPlanningProfile, YearCashFlowInputs,
    evaluate_form_8606_roth_step,
)
from ebenezer.finance.decumulation_step import execute_annual_decumulation_step
from ebenezer.finance.dp_beneficiary_window import (
    BeneficiaryWindow4DResult, quadrilinear_interpolate_4d,
)
from ebenezer.finance.dp_common import (
    DP_PRECISION_HIGH, DP_PRECISION_STANDARD, normalize_dp_precision, quantize_dp_ceiling,
)
from ebenezer.finance.dp_stage1_tensor import (
    deduct_deferred_irmaa_pv_scalar, trilinear_interpolate_3d, vectorized_trilinear_interp_3d,
)
from ebenezer.finance.state_tax_tables import (
    NO_INCOME_TAX_STATES, STATE_TAX_RULES, get_state_bracket_knees,
    is_state_retirement_income_exempt, resolve_active_state_for_year,
)
from ebenezer.finance.tax_engine import (
    AGE_65_ADD_ON, DEFAULT_LEGACY_TAX_RATE, FEDERAL_INCOME_BRACKETS, FILING_STATUS_MARRIED_SEP,
    IRMAA_TIERS, MEDICAID_FPL_EXPANSION, MEDICAID_FPL_NON_EXPANSION, MEDICAID_NON_EXPANSION_STATES,
    OwnerSeppSchedule, ROTH_PENALTY_FREE_AGE, SENIOR_AGE, STANDARD_DEDUCTION,
    build_owner_sepp_schedule, calculate_federal_tax, calculate_fpl, calculate_state_tax,
    evaluate_annual_friction_grid, evaluate_annual_friction_state, get_irmaa_tier_cost,
    get_irmaa_tier_cost_vectorized, normalize_filing_status, progressive_heir_marginal_tax_rate,
    terminal_after_tax_value,
)

__all__ = [
    "build_working_year_conversion_candidates", "compute_working_year_max_conversion",
    "execute_pre_retirement_working_step", "extract_capex_outflow_and_windfall",
    "extract_capex_qcd_by_owner", "replay_working_beneficiary_4d_window",
    "require_profile_or_bucket_input", "resolve_legacy_tax_rate",
    "solve_working_conversion_3d_window",
]


class _WorkingOwnerTradContext:
    def __init__(self, **kwargs: Any) -> None:
        self.__dict__.update(kwargs)


def _prepare_working_owner_rmd_sepp_context(
    state: AccountState, *, age_1: int, age_2: Optional[int], has_partner: bool, p1_retired: bool,
    p2_retired: bool, real_return: float, profile: TaxPlanningProfile,
    p1_rmd_exempt_bal: Optional[float] = None, p2_rmd_exempt_bal: Optional[float] = None,
    p1_sepp_schedule: Optional[OwnerSeppSchedule] = None,
    p2_sepp_schedule: Optional[OwnerSeppSchedule] = None,
    p1_rmd_base_override: Optional[float] = None, p2_rmd_base_override: Optional[float] = None,
    p1_emp_rmd_base_override: Optional[float] = None,
    p2_emp_rmd_base_override: Optional[float] = None, planned_qcd_1: float = 0.0,
    planned_qcd_2: float = 0.0, p1_qcd_ytd: float = 0.0, p2_qcd_ytd: float = 0.0,
    p1_rmd_ytd: float = 0.0, p2_rmd_ytd: float = 0.0, p1_emp_rmd_ytd: Optional[float] = None,
    p2_emp_rmd_ytd: Optional[float] = None, p1_roth_converted_ytd: float = 0.0,
    p2_roth_converted_ytd: float = 0.0, p1_sepp_ytd: float = 0.0, p2_sepp_ytd: float = 0.0,
    apply_ytd_offsets: bool = False,
) -> _WorkingOwnerTradContext:
    """
    Canonical per-owner RMD, QCD, Rule 72(t) SEPP, and workplace `401(k)` in-service lock
    evaluator shared by `execute_pre_retirement_working_step` and `compute_working_year_max_conversion`.
    """
    is_mfj = profile.is_mfj
    eff_partner = bool(has_partner and is_mfj and age_2 is not None)
    cur_a1 = int(age_1)
    a2_mfs = int(age_2) if age_2 is not None else cur_a1
    cur_a2 = a2_mfs if eff_partner else cur_a1

    eff_fs_w, eff_hh_w, stat_age_w, _stat_by_w, p1_alive_w, p2_alive_w = profile.survivor_status_at(
        cur_a1
    )
    if has_partner and not is_mfj and age_2 is not None:
        p2_end_chk = profile.spouse_end_age if profile.spouse_end_age is not None else 120
        p2_alive_w = a2_mfs <= int(p2_end_chk)
    is_survivor_w = bool(is_mfj and (p1_alive_w != p2_alive_w))

    orig_t1 = state.trad_primary_bal
    orig_t2 = state.trad_younger_bal
    orig_tot_t = orig_t1 + orig_t2
    t_bal_1 = orig_t1 if eff_partner else state.trad_bal
    t_bal_2 = orig_t2 if eff_partner else 0.0
    r_ret = float(real_return)

    if profile.uses_sleeve_asset_location:
        loc_w = allocate_household_sleeves_across_buckets(
            trad_bal=state.trad_bal, roth_bal=state.roth_bal + state.hsa_bal,
            taxable_bal=state.taxable_bal, r_portfolio=r_ret, w_stock=profile.w_stock,
            w_bond=profile.w_bond, w_cash=profile.w_cash, r_bond=profile.r_bond,
            r_cash=profile.r_cash, y_bond=profile.y_bond if profile.y_bond is not None else 0.0,
            y_cash=profile.y_cash if profile.y_cash is not None else 0.0,
            y_stock_div=profile.y_stock_div, mode=profile.asset_location_mode,
        )
        eff_r_trad_w = float(loc_w.r_trad_eff)
        eff_r_roth_w = float(loc_w.r_roth_eff)
        eff_r_hsa_w = float(loc_w.r_roth_eff)
        eff_r_tax_w = float(loc_w.r_taxable_eff)
        tax_int = (
            max(0.0, float(loc_w.taxable_ordinary_interest))
            if (profile.y_bond is not None or profile.y_cash is not None)
            else profile.compute_taxable_interest(state.taxable_bal, r_ret)
        )
        qual_div_w = max(0.0, float(loc_w.taxable_qualified_dividends))
    else:
        eff_r_trad_w = r_ret
        eff_r_roth_w = r_ret
        eff_r_hsa_w = r_ret
        eff_r_tax_w = r_ret
        tax_int = profile.compute_taxable_interest(state.taxable_bal, r_ret)
        qual_div_w = 0.0

    p1_raw_ex = p1_rmd_exempt_bal if p1_rmd_exempt_bal is not None else profile.employer_plan_bal
    p2_raw_ex = p2_rmd_exempt_bal if p2_rmd_exempt_bal is not None else profile.spouse_employer_plan_bal
    p1_active_emp = min(orig_t1, max(0.0, float(p1_raw_ex))) if (p1_alive_w and not p1_retired) else 0.0
    p2_active_emp = min(orig_t2, max(0.0, float(p2_raw_ex))) if (has_partner and p2_alive_w and not p2_retired) else 0.0
    start_emp_p1 = (
        min(orig_t1, max(0.0, float(state.trad_primary_emp_bal)))
        if state.trad_primary_emp_bal is not None
        else min(orig_t1, max(p1_active_emp, orig_t1 * profile.primary_qcd_ineligible_share))
    )
    start_emp_p2 = (
        min(orig_t2, max(0.0, float(state.trad_younger_emp_bal)))
        if (has_partner and state.trad_younger_emp_bal is not None)
        else (min(orig_t2, max(p2_active_emp, orig_t2 * profile.younger_qcd_ineligible_share)) if has_partner else 0.0)
    )
    if eff_partner:
        eff_emp_1, eff_emp_2, eff_start_emp_1, eff_start_emp_2 = p1_active_emp, p2_active_emp, start_emp_p1, start_emp_p2
    else:
        eff_emp_1, eff_emp_2 = p1_active_emp + p2_active_emp, 0.0
        eff_start_emp_1, eff_start_emp_2 = min(t_bal_1, start_emp_p1 + start_emp_p2), 0.0

    grown_t1_pre = max(0.0, t_bal_1 * (1.0 + eff_r_trad_w))
    grown_t2_pre = max(0.0, t_bal_2 * (1.0 + eff_r_trad_w))
    emp_1_grown = min(grown_t1_pre, max(0.0, eff_start_emp_1 * (1.0 + eff_r_trad_w)))
    emp_2_grown = min(grown_t2_pre, max(0.0, eff_start_emp_2 * (1.0 + eff_r_trad_w)))

    q_sched_w1 = max(0.0, float(planned_qcd_1)) + (0.0 if eff_partner else max(0.0, float(planned_qcd_2)))
    q_sched_w2 = max(0.0, float(planned_qcd_2)) if eff_partner else 0.0
    rmd_ytd_w1 = max(0.0, float(p1_rmd_ytd)) + (0.0 if eff_partner else max(0.0, float(p2_rmd_ytd)))
    rmd_ytd_w2 = max(0.0, float(p2_rmd_ytd)) if eff_partner else 0.0
    roth_conv_ytd_w1 = max(0.0, float(p1_roth_converted_ytd)) + (0.0 if eff_partner else max(0.0, float(p2_roth_converted_ytd)))
    roth_conv_ytd_w2 = max(0.0, float(p2_roth_converted_ytd)) if eff_partner else 0.0
    sepp_ytd_w1 = max(0.0, float(p1_sepp_ytd)) + (0.0 if eff_partner else max(0.0, float(p2_sepp_ytd)))
    sepp_ytd_w2 = max(0.0, float(p2_sepp_ytd)) if eff_partner else 0.0

    fold_mfs = not eff_partner and has_partner
    eff_p1_base_ovr = (p1_rmd_base_override + (p2_rmd_base_override or 0.0)) if (fold_mfs and p1_rmd_base_override is not None) else p1_rmd_base_override
    eff_p2_base_ovr = p2_rmd_base_override if eff_partner else None
    eff_p1_emp_base_ovr = (p1_emp_rmd_base_override + (p2_emp_rmd_base_override or 0.0)) if (fold_mfs and p1_emp_rmd_base_override is not None) else p1_emp_rmd_base_override
    eff_p2_emp_base_ovr = p2_emp_rmd_base_override if eff_partner else None

    (
        actual_qcd_w1, actual_qcd_w2, qcd_fallback_w, rmd_1, rmd_2,
        t1_after_rmd_w, t2_after_rmd_w, emp_1_after_rmd_w, emp_2_after_rmd_w,
    ) = compute_personal_qcd_and_rmd_step(
        t_primary_grown=grown_t1_pre, t_younger_grown=grown_t2_pre,
        eff_start_prim=t_bal_1, eff_start_yng=t_bal_2, age=cur_a1,
        spouse_age=(cur_a2 if eff_partner else None), profile=profile,
        planned_qcd_primary=q_sched_w1, planned_qcd_younger=q_sched_w2,
        primary_qcd_ytd=p1_qcd_ytd, younger_qcd_ytd=p2_qcd_ytd,
        primary_rmd_ytd=p1_rmd_ytd, younger_rmd_ytd=p2_rmd_ytd,
        primary_emp_rmd_ytd=p1_emp_rmd_ytd, younger_emp_rmd_ytd=p2_emp_rmd_ytd,
        primary_roth_converted_ytd=p1_roth_converted_ytd, younger_roth_converted_ytd=p2_roth_converted_ytd,
        primary_sepp_ytd=p1_sepp_ytd, younger_sepp_ytd=p2_sepp_ytd,
        primary_rmd_exempt_bal=eff_emp_1, younger_rmd_exempt_bal=eff_emp_2,
        primary_rmd_base_override=eff_p1_base_ovr, younger_rmd_base_override=eff_p2_base_ovr,
        primary_emp_rmd_base_override=eff_p1_emp_base_ovr, younger_emp_rmd_base_override=eff_p2_emp_base_ovr,
        emp_primary_grown=emp_1_grown, emp_younger_grown=emp_2_grown,
        eff_start_emp_prim=eff_start_emp_1, eff_start_emp_yng=eff_start_emp_2,
        apply_ytd_offsets=apply_ytd_offsets, return_employer_split=True,
    )
    grown_t1_post_qcd = max(0.0, grown_t1_pre - actual_qcd_w1)
    grown_t2_post_qcd = max(0.0, grown_t2_pre - actual_qcd_w2)

    eff_sepp_1 = p1_sepp_schedule if (profile.enable_sepp and p1_alive_w and p1_retired) else None
    eff_sepp_2 = (
        p2_sepp_schedule
        if (profile.enable_sepp and eff_partner and p2_alive_w and p2_retired)
        else None
    )
    sepp_req_1 = (
        eff_sepp_1.required_distribution(
            cur_a1, max(0.0, grown_t1_post_qcd - rmd_1), ytd_withdrawn=sepp_ytd_w1
        )
        if eff_sepp_1 is not None
        else 0.0
    )
    sepp_req_2 = (
        eff_sepp_2.required_distribution(
            cur_a2, max(0.0, grown_t2_post_qcd - rmd_2), ytd_withdrawn=sepp_ytd_w2
        )
        if eff_sepp_2 is not None
        else 0.0
    )

    ira_1_after_rmd = max(0.0, t1_after_rmd_w - emp_1_after_rmd_w)
    sepp_ira_1 = min(ira_1_after_rmd, sepp_req_1)
    ira_2_after_rmd = max(0.0, t2_after_rmd_w - emp_2_after_rmd_w)
    sepp_ira_2 = min(ira_2_after_rmd, sepp_req_2)

    pen_age_1 = (
        ROTH_PENALTY_FREE_AGE if not p1_alive_w else (stat_age_w if is_survivor_w else cur_a1)
    )
    pen_age_2 = (
        ROTH_PENALTY_FREE_AGE
        if (eff_partner and not p2_alive_w)
        else (stat_age_w if is_survivor_w else cur_a2)
    )
    pen_a2_mfs = ROTH_PENALTY_FREE_AGE if not p2_alive_w else a2_mfs
    max_w_owner_age = (
        max(pen_age_1, pen_age_2)
        if (eff_partner and not is_survivor_w)
        else (max(pen_age_1, pen_a2_mfs) if (has_partner and not eff_partner) else pen_age_1)
    )
    min_w_owner_age = (
        min(pen_age_1, pen_age_2)
        if (eff_partner and not is_survivor_w)
        else (min(pen_age_1, pen_a2_mfs) if (has_partner and not eff_partner) else pen_age_1)
    )

    p1_sepp_locked = bool(
        eff_sepp_1 is not None and not eff_sepp_1.busted and eff_sepp_1.is_in_lock_in(cur_a1)
    )
    p2_sepp_locked = bool(
        eff_partner
        and eff_sepp_2 is not None
        and not eff_sepp_2.busted
        and eff_sepp_2.is_in_lock_in(cur_a2)
    )
    p2_sepp_mfs = (
        p2_sepp_schedule
        if (profile.enable_sepp and has_partner and not eff_partner and p2_alive_w and p2_retired)
        else None
    )
    p2_sepp_locked_mfs = bool(
        p2_sepp_mfs is not None and not p2_sepp_mfs.busted and p2_sepp_mfs.is_in_lock_in(a2_mfs)
    )

    mfs_t1_ar, mfs_t2_ar = t1_after_rmd_w, 0.0
    mfs_emp1_ar, mfs_emp2_ar = emp_1_after_rmd_w, 0.0
    mfs_ira1_ar, mfs_ira2_ar = ira_1_after_rmd, 0.0
    mfs_rmd1, mfs_rmd2 = rmd_1, 0.0
    mfs_sepp1, mfs_sepp2 = sepp_req_1, 0.0
    mfs_sepp_ira1, mfs_sepp_ira2 = sepp_ira_1, 0.0
    mfs_cap1 = mfs_cap2 = 0.0

    if eff_partner:
        if p1_sepp_locked:
            conv_cap_1 = 0.0
        elif p1_alive_w and not p1_retired:
            conv_cap_1 = max(0.0, ira_1_after_rmd - sepp_ira_1)
        else:
            conv_cap_1 = max(0.0, t1_after_rmd_w - sepp_req_1)

        if p2_sepp_locked:
            conv_cap_2 = 0.0
        elif p2_alive_w and not p2_retired:
            conv_cap_2 = max(0.0, ira_2_after_rmd - sepp_ira_2)
        else:
            conv_cap_2 = max(0.0, t2_after_rmd_w - sepp_req_2)
    elif has_partner and orig_tot_t > 0.0:
        g_t1 = max(0.0, orig_t1 * (1.0 + eff_r_trad_w))
        g_t2 = max(0.0, orig_t2 * (1.0 + eff_r_trad_w))
        g_emp1 = min(g_t1, max(0.0, start_emp_p1 * (1.0 + eff_r_trad_w)))
        g_emp2 = min(g_t2, max(0.0, start_emp_p2 * (1.0 + eff_r_trad_w)))
        g_ira1 = max(0.0, g_t1 - g_emp1)
        g_ira2 = max(0.0, g_t2 - g_emp2)
        tot_g_ira = g_ira1 + g_ira2
        q1_mfs = actual_qcd_w1 * (g_ira1 / tot_g_ira) if tot_g_ira > 1e-9 else 0.0
        q2_mfs = max(0.0, actual_qcd_w1 - q1_mfs)
        ira1_pq = max(0.0, g_ira1 - q1_mfs)
        ira2_pq = max(0.0, g_ira2 - q2_mfs)

        emp_rmd_tot = max(0.0, (g_emp1 + g_emp2) - emp_1_after_rmd_w)
        el_emp1 = 0.0 if (p1_alive_w and not p1_retired) else g_emp1
        el_emp2 = 0.0 if (p2_alive_w and not p2_retired) else g_emp2
        if el_emp1 + el_emp2 > 1e-9:
            er1 = min(g_emp1, emp_rmd_tot * (el_emp1 / (el_emp1 + el_emp2)))
        elif g_emp1 + g_emp2 > 1e-9:
            er1 = min(g_emp1, emp_rmd_tot * (g_emp1 / (g_emp1 + g_emp2)))
        else:
            er1 = 0.0
        er2 = min(g_emp2, max(0.0, emp_rmd_tot - er1))
        mfs_emp1_ar = max(0.0, g_emp1 - er1)
        mfs_emp2_ar = min(g_emp2, max(0.0, emp_1_after_rmd_w - mfs_emp1_ar))

        ira_rmd_tot = max(0.0, rmd_1 - (er1 + er2))
        tot_ira_pq = ira1_pq + ira2_pq
        ir1 = min(ira1_pq, ira_rmd_tot * (ira1_pq / tot_ira_pq)) if tot_ira_pq > 1e-9 else 0.0
        mfs_rmd1 = er1 + ir1
        mfs_rmd2 = max(0.0, rmd_1 - mfs_rmd1)
        mfs_t1_ar = min(t1_after_rmd_w, max(0.0, g_t1 - q1_mfs - mfs_rmd1))
        mfs_t2_ar = max(0.0, t1_after_rmd_w - mfs_t1_ar)
        mfs_ira1_ar = max(0.0, mfs_t1_ar - mfs_emp1_ar)
        mfs_ira2_ar = max(0.0, mfs_t2_ar - mfs_emp2_ar)

        mfs_sepp1 = min(mfs_t1_ar, sepp_req_1)
        mfs_sepp2 = min(mfs_t2_ar, max(0.0, sepp_req_1 - mfs_sepp1))
        mfs_sepp_ira1 = min(mfs_ira1_ar, mfs_sepp1)
        mfs_sepp_ira2 = min(mfs_ira2_ar, mfs_sepp2)

        mfs_cap1 = (
            0.0
            if p1_sepp_locked
            else (
                max(0.0, mfs_ira1_ar - mfs_sepp_ira1)
                if (p1_alive_w and not p1_retired)
                else max(0.0, mfs_t1_ar - mfs_sepp1)
            )
        )
        mfs_cap2 = (
            0.0
            if p2_sepp_locked_mfs
            else (
                max(0.0, mfs_ira2_ar - mfs_sepp_ira2)
                if (p2_alive_w and not p2_retired)
                else max(0.0, mfs_t2_ar - mfs_sepp2)
            )
        )
        conv_cap_1 = mfs_cap1 + mfs_cap2
        conv_cap_2 = 0.0
    else:
        if p1_sepp_locked:
            conv_cap_1 = 0.0
        elif p1_alive_w and not p1_retired:
            conv_cap_1 = max(0.0, ira_1_after_rmd - sepp_ira_1)
        else:
            conv_cap_1 = max(0.0, t1_after_rmd_w - sepp_req_1)
        mfs_cap1 = conv_cap_1
        conv_cap_2 = 0.0

    return _WorkingOwnerTradContext(
        eff_partner=eff_partner, cur_a1=cur_a1, cur_a2=cur_a2, a2_mfs=a2_mfs, eff_fs_w=eff_fs_w,
        eff_hh_w=eff_hh_w, stat_age_w=stat_age_w, p1_alive_w=p1_alive_w, p2_alive_w=p2_alive_w,
        is_survivor_w=is_survivor_w, orig_t1=orig_t1, orig_t2=orig_t2, orig_tot_t=orig_tot_t,
        t_bal_1=t_bal_1, t_bal_2=t_bal_2, eff_r_trad_w=eff_r_trad_w, eff_r_roth_w=eff_r_roth_w,
        eff_r_hsa_w=eff_r_hsa_w, eff_r_tax_w=eff_r_tax_w, tax_int=tax_int, qual_div_w=qual_div_w,
        eff_emp_1=eff_emp_1, eff_emp_2=eff_emp_2, eff_start_emp_1=eff_start_emp_1,
        eff_start_emp_2=eff_start_emp_2, q_sched_w1=q_sched_w1, q_sched_w2=q_sched_w2,
        rmd_ytd_w1=rmd_ytd_w1, rmd_ytd_w2=rmd_ytd_w2, roth_conv_ytd_w1=roth_conv_ytd_w1,
        roth_conv_ytd_w2=roth_conv_ytd_w2, sepp_ytd_w1=sepp_ytd_w1, sepp_ytd_w2=sepp_ytd_w2,
        eff_p1_base_ovr=eff_p1_base_ovr, eff_p2_base_ovr=eff_p2_base_ovr,
        eff_p1_emp_base_ovr=eff_p1_emp_base_ovr, eff_p2_emp_base_ovr=eff_p2_emp_base_ovr,
        actual_qcd_w1=actual_qcd_w1, actual_qcd_w2=actual_qcd_w2, qcd_fallback_w=qcd_fallback_w,
        rmd_1=rmd_1, rmd_2=rmd_2, t1_after_rmd_w=t1_after_rmd_w, t2_after_rmd_w=t2_after_rmd_w,
        emp_1_after_rmd_w=emp_1_after_rmd_w, emp_2_after_rmd_w=emp_2_after_rmd_w,
        grown_t1_post_qcd=grown_t1_post_qcd, grown_t2_post_qcd=grown_t2_post_qcd,
        eff_sepp_1=eff_sepp_1, eff_sepp_2=eff_sepp_2, sepp_req_1=sepp_req_1, sepp_req_2=sepp_req_2,
        conv_cap_1=conv_cap_1, conv_cap_2=conv_cap_2, pen_age_1=pen_age_1, pen_age_2=pen_age_2,
        pen_a2_mfs=pen_a2_mfs, min_w_owner_age=min_w_owner_age, max_w_owner_age=max_w_owner_age,
        ira_1_after_rmd=ira_1_after_rmd, sepp_ira_1=sepp_ira_1, ira_2_after_rmd=ira_2_after_rmd,
        sepp_ira_2=sepp_ira_2, mfs_t1_ar=mfs_t1_ar, mfs_t2_ar=mfs_t2_ar, mfs_emp1_ar=mfs_emp1_ar,
        mfs_emp2_ar=mfs_emp2_ar, mfs_ira1_ar=mfs_ira1_ar, mfs_ira2_ar=mfs_ira2_ar,
        mfs_rmd1=mfs_rmd1, mfs_rmd2=mfs_rmd2, mfs_sepp1=mfs_sepp1, mfs_sepp2=mfs_sepp2,
        mfs_sepp_ira1=mfs_sepp_ira1, mfs_sepp_ira2=mfs_sepp_ira2, mfs_cap1=mfs_cap1,
        mfs_cap2=mfs_cap2, p1_sepp_locked=p1_sepp_locked, p2_sepp_locked_mfs=p2_sepp_locked_mfs,
    )


def _allocate_mfs_partner_conv(
    req_conv: float, tc: _WorkingOwnerTradContext, cap1: Optional[float] = None,
    cap2: Optional[float] = None,
) -> Tuple[float, float, float, float]:
    """Allocates MFS folded conversion across `(P1, P2)` caps prioritizing `>= 60` partner first."""
    c_cap1 = tc.mfs_cap1 if cap1 is None else cap1
    c_cap2 = tc.mfs_cap2 if cap2 is None else cap2
    clean_req = min(c_cap1 + c_cap2, max(0.0, float(req_conv)))
    if clean_req <= 1e-9:
        return 0.0, 0.0, 0.0, 0.0
    t1_tier = 0 if tc.pen_age_1 >= ROTH_PENALTY_FREE_AGE else 1
    t2_tier = 0 if tc.pen_a2_mfs >= ROTH_PENALTY_FREE_AGE else 1
    p1_first = (t1_tier < t2_tier) or (t1_tier == t2_tier and tc.cur_a1 >= tc.a2_mfs)
    if p1_first:
        c1 = min(c_cap1, clean_req)
        c2 = min(c_cap2, max(0.0, clean_req - c1))
    else:
        c2 = min(c_cap2, clean_req)
        c1 = min(c_cap1, max(0.0, clean_req - c2))
    u60 = (c1 if tc.pen_age_1 < ROTH_PENALTY_FREE_AGE else 0.0) + (
        c2 if tc.pen_a2_mfs < ROTH_PENALTY_FREE_AGE else 0.0
    )
    return c1, c2, u60, max(0.0, (c1 + c2) - u60)


def _roll_forward_mfs_partner_trad(
    tc: _WorkingOwnerTradContext, *, p1_retired: bool, p2_retired: bool, vol_non_sepp_draw: float,
    actual_conv: float, add_t1_contrib: float,
) -> Tuple[float, float, float, float, float, float, float, float]:
    """
    Rolls forward per-partner `(new_t1, new_t2, new_emp_1, new_emp_2, w_p1, w_p2, u60_c, p60_c)`
    under `MFS` (`has_partner and not eff_partner`), locking active workplace `401(k)`s against
    in-service conversions and drawing unlocked IRAs before active `401(k)`s.
    """
    lock1 = tc.mfs_emp1_ar if (tc.p1_alive_w and not p1_retired) else 0.0
    lock2 = tc.mfs_emp2_ar if (tc.p2_alive_w and not p2_retired) else 0.0
    rem1 = max(0.0, tc.mfs_t1_ar - tc.mfs_sepp1)
    rem2 = max(0.0, tc.mfs_t2_ar - tc.mfs_sepp2)
    free1 = max(0.0, rem1 - lock1)
    free2 = max(0.0, rem2 - lock2)

    v_rem = max(0.0, float(vol_non_sepp_draw))
    tot_free = free1 + free2
    v_free = min(v_rem, tot_free)
    vf1 = v_free * (free1 / tot_free) if tot_free > 1e-9 else 0.0
    vf2 = max(0.0, v_free - vf1)
    v_spill = max(0.0, v_rem - v_free)
    tot_lock = lock1 + lock2
    if v_spill > 1e-9 and tot_lock > 1e-9:
        vl1 = min(lock1, v_spill * (lock1 / tot_lock))
        vl2 = min(lock2, max(0.0, v_spill - vl1))
    else:
        vl1 = 0.0
        vl2 = 0.0
    v1 = vf1 + vl1
    v2 = vf2 + vl2

    rem1_pv = max(0.0, rem1 - v1)
    rem2_pv = max(0.0, rem2 - v2)
    free1_pv = max(0.0, free1 - vf1)
    free2_pv = max(0.0, free2 - vf2)
    c_cap1 = 0.0 if tc.p1_sepp_locked else free1_pv
    c_cap2 = 0.0 if tc.p2_sepp_locked_mfs else free2_pv
    c1, c2, u60_c, p60_c = _allocate_mfs_partner_conv(actual_conv, tc, c_cap1, c_cap2)

    new_t1 = max(0.0, rem1_pv - c1) + add_t1_contrib
    new_t2 = max(0.0, rem2_pv - c2)

    emp_sp1 = max(0.0, tc.mfs_sepp1 - tc.mfs_sepp_ira1)
    emp_sp2 = max(0.0, tc.mfs_sepp2 - tc.mfs_sepp_ira2)
    ira_rem1 = max(0.0, tc.mfs_ira1_ar - tc.mfs_sepp_ira1)
    ira_rem2 = max(0.0, tc.mfs_ira2_ar - tc.mfs_sepp_ira2)
    emp_rem1 = max(0.0, tc.mfs_emp1_ar - emp_sp1)
    emp_rem2 = max(0.0, tc.mfs_emp2_ar - emp_sp2)
    if tc.p1_alive_w and not p1_retired:
        emp_d1 = max(0.0, (v1 + c1) - ira_rem1)
    else:
        emp_d1 = min(emp_rem1, v1 + c1)
    if tc.p2_alive_w and not p2_retired:
        emp_d2 = max(0.0, (v2 + c2) - ira_rem2)
    else:
        emp_d2 = min(emp_rem2, v2 + c2)

    new_emp_1 = min(
        new_t1,
        max(0.0, emp_rem1 - emp_d1)
        + (add_t1_contrib if (tc.p1_alive_w and not p1_retired) else 0.0),
    )
    new_emp_2 = min(new_t2, max(0.0, emp_rem2 - emp_d2))
    w_p1 = tc.mfs_rmd1 + tc.mfs_sepp1 + v1
    w_p2 = tc.mfs_rmd2 + tc.mfs_sepp2 + v2
    return new_t1, new_t2, new_emp_1, new_emp_2, w_p1, w_p2, u60_c, p60_c


def _allocate_working_conversion(
    req_conv: float, tc: _WorkingOwnerTradContext, has_partner: bool, profile: TaxPlanningProfile,
) -> Tuple[float, float, float, float]:
    """
    Allocates `req_conv` across `(conv_1, conv_2)` prioritizing `>= 60` penalty-free owners first
    (immediately seasoned on Form 8606), breaking ties by older owner first.
    Returns `(conv_1, conv_2, u60_conv, p60_conv)`.
    """
    clean_req = min(tc.conv_cap_1 + tc.conv_cap_2, max(0.0, float(req_conv)))
    if clean_req <= 1e-9:
        return 0.0, 0.0, 0.0, 0.0
    if not tc.eff_partner:
        if has_partner and tc.orig_tot_t > 0.0:
            c1_m, c2_m, u60_m, p60_m = _allocate_mfs_partner_conv(clean_req, tc)
            return c1_m + c2_m, 0.0, u60_m, p60_m
        c1 = min(tc.conv_cap_1, clean_req)
        u60 = c1 if tc.pen_age_1 < ROTH_PENALTY_FREE_AGE else 0.0
        return c1, 0.0, u60, max(0.0, c1 - u60)
    if tc.is_survivor_w:
        c1 = min(tc.conv_cap_1, clean_req)
        u60 = c1 if tc.pen_age_1 < ROTH_PENALTY_FREE_AGE else 0.0
        return c1, 0.0, u60, max(0.0, c1 - u60)

    tier_1 = 0 if tc.pen_age_1 >= ROTH_PENALTY_FREE_AGE else 1
    tier_2 = 0 if tc.pen_age_2 >= ROTH_PENALTY_FREE_AGE else 1
    older_is_2 = bool(
        tc.cur_a2 > tc.cur_a1
        or (
            tc.cur_a2 == tc.cur_a1
            and profile.spouse_birth_year_at(tc.cur_a1, tc.cur_a2) < profile.birth_year
        )
    )
    p1_first = (tier_1 < tier_2) or (tier_1 == tier_2 and not older_is_2)
    if p1_first:
        c1 = min(tc.conv_cap_1, clean_req)
        c2 = min(tc.conv_cap_2, max(0.0, clean_req - c1))
    else:
        c2 = min(tc.conv_cap_2, clean_req)
        c1 = min(tc.conv_cap_1, max(0.0, clean_req - c2))
    tot_c = c1 + c2
    u60 = (c1 if tc.pen_age_1 < ROTH_PENALTY_FREE_AGE else 0.0) + (
        c2 if tc.pen_age_2 < ROTH_PENALTY_FREE_AGE else 0.0
    )
    return c1, c2, u60, max(0.0, tot_c - u60)


def _deflate_taxable_basis(raw_basis: float, new_x: float, inflation_rate: float) -> float:
    if new_x <= 1e-9:
        return 0.0
    return max(0.0, raw_basis / (1.0 + inflation_rate)) if inflation_rate > 0.0 else raw_basis


def _compute_working_wage_taxes(
    gross_wages: float, profile: TaxPlanningProfile, filing_status: str,
    num_seniors: int, eval_age: int, cal_yr: int, yr_sched_a: Any,
) -> Tuple[float, float]:
    """Evaluates `(fed_tax, state_tax)` on non-retirement working wages."""
    if gross_wages <= 0.0:
        return 0.0, 0.0
    w_st = calculate_state_tax(
        ordinary_income=gross_wages, state_tax_rate=profile.state_tax_rate, state=profile.state,
        filing_status=filing_status, num_seniors=num_seniors, age=eval_age, tax_year=cal_yr,
        inflation_rate=profile.inflation_rate, non_retirement_ordinary_income=gross_wages,
        local_tax_rate=profile.local_tax_rate,
        flat_state_tax_rate_override=profile.flat_state_tax_rate_override,
        future_state=profile.future_state, future_state_year=profile.future_state_year,
    )
    w_fed, _ = calculate_federal_tax(
        ordinary_income=gross_wages, filing_status=filing_status, num_seniors=num_seniors,
        tax_year=cal_yr, extend_senior_bonus=profile.extend_senior_bonus,
        inflation_rate=profile.inflation_rate, state_tax_paid=w_st,
        schedule_a=yr_sched_a, extend_salt_cap=profile.extend_salt_cap,
    )
    return w_fed, w_st


def execute_pre_retirement_working_step(
    state: AccountState, *, year: int, age_1: int, age_2: Optional[int], has_partner: bool,
    p1_retired: bool, p2_retired: bool, inc_1: float, inc_2: float, ss_income: float,
    pension_income: float, working_spend: float, capex_outflow: float, windfall_inflow: float,
    real_return: float, profile: TaxPlanningProfile, lookback_magi: Optional[float] = None,
    p1_rmd_exempt_bal: Optional[float] = None, p2_rmd_exempt_bal: Optional[float] = None,
    p1_sepp_schedule: Optional[OwnerSeppSchedule] = None,
    p2_sepp_schedule: Optional[OwnerSeppSchedule] = None,
    p1_rmd_base_override: Optional[float] = None, p2_rmd_base_override: Optional[float] = None,
    p1_emp_rmd_base_override: Optional[float] = None,
    p2_emp_rmd_base_override: Optional[float] = None, planned_ben_trad_withdrawal: float = 0.0,
    ben_rmd_base_overrides: Optional[Tuple[Tuple[int, float], ...]] = None,
    auto_trad_contrib: float = 0.0, auto_roth_hsa_contrib: float = 0.0,
    p1_trad_contrib: Optional[float] = None, p2_trad_contrib: Optional[float] = None,
    planned_cc_paydown: float = 0.0, ending_liability_bal: float = 0.0, planned_qcd_1: float = 0.0,
    planned_qcd_2: float = 0.0, p1_qcd_ytd: float = 0.0, p2_qcd_ytd: float = 0.0,
    p1_rmd_ytd: float = 0.0, p2_rmd_ytd: float = 0.0, p1_emp_rmd_ytd: Optional[float] = None,
    p2_emp_rmd_ytd: Optional[float] = None, p1_roth_converted_ytd: float = 0.0,
    p2_roth_converted_ytd: float = 0.0, p1_sepp_ytd: float = 0.0, p2_sepp_ytd: float = 0.0,
    realized_ordinary_income_ytd: float = 0.0, apply_ytd_offsets: bool = False,
    planned_conversion: float = 0.0,
) -> Tuple[AccountState, AnnualTrajectoryRow]:
    """
    Executes a single pre-retirement working year (when at least one partner is working):
      - `state.trad_primary_bal` represents Person 1's Traditional balance and
        `state.trad_younger_bal` represents Person 2's Traditional balance.
      - Treats `inc_1` and `inc_2` directly as Net take-home pay ($/yr) with zero double tax
        deduction, crediting external 12-month register retirement additions (`auto_trad_contrib`,
        `auto_roth_hsa_contrib`) directly to Traditional and Roth.
      - When baseline working cash inflows (`cash_in_avail_0`) cover `required_cash`, settles
        living outlays and any voluntary Roth conversion in the working step (tapping `Taxable`
        only for incremental conversion taxes above remaining working cash surplus).
      - Whenever `cash_in_avail_0 < required_cash` (for both `planned_conversion == 0` and `> 0`),
        delegates continuously to `execute_annual_decumulation_step` while preserving per-owner
        active workplace `401(k)` conversion locks.
    """
    cal_yr = int(year)
    tc = _prepare_working_owner_rmd_sepp_context(
        state, age_1=age_1, age_2=age_2, has_partner=has_partner, p1_retired=p1_retired,
        p2_retired=p2_retired, real_return=real_return, profile=profile,
        p1_rmd_exempt_bal=p1_rmd_exempt_bal, p2_rmd_exempt_bal=p2_rmd_exempt_bal,
        p1_sepp_schedule=p1_sepp_schedule, p2_sepp_schedule=p2_sepp_schedule,
        p1_rmd_base_override=p1_rmd_base_override, p2_rmd_base_override=p2_rmd_base_override,
        p1_emp_rmd_base_override=p1_emp_rmd_base_override,
        p2_emp_rmd_base_override=p2_emp_rmd_base_override, planned_qcd_1=planned_qcd_1,
        planned_qcd_2=planned_qcd_2, p1_qcd_ytd=p1_qcd_ytd, p2_qcd_ytd=p2_qcd_ytd,
        p1_rmd_ytd=p1_rmd_ytd, p2_rmd_ytd=p2_rmd_ytd, p1_emp_rmd_ytd=p1_emp_rmd_ytd,
        p2_emp_rmd_ytd=p2_emp_rmd_ytd, p1_roth_converted_ytd=p1_roth_converted_ytd,
        p2_roth_converted_ytd=p2_roth_converted_ytd, p1_sepp_ytd=p1_sepp_ytd,
        p2_sepp_ytd=p2_sepp_ytd, apply_ytd_offsets=apply_ytd_offsets,
    )
    eff_partner = tc.eff_partner
    cur_a1 = tc.cur_a1
    cur_a2 = tc.cur_a2
    p1_alive_w = tc.p1_alive_w
    p2_alive_w = tc.p2_alive_w
    is_survivor_w = tc.is_survivor_w

    c_out = max(0.0, float(capex_outflow))
    c_win = max(0.0, float(windfall_inflow))
    net_cf = c_win - c_out

    earned_1 = max(0.0, float(inc_1)) if (p1_alive_w and not p1_retired) else 0.0
    earned_2 = max(0.0, float(inc_2)) if (eff_partner and p2_alive_w and not p2_retired) else 0.0
    earned_this_yr = earned_1 + earned_2
    if earned_this_yr > 0.0:
        if p1_trad_contrib is not None or p2_trad_contrib is not None:
            resolved_add_t1 = (
                max(0.0, float(p1_trad_contrib or 0.0)) if (p1_alive_w and not p1_retired) else 0.0
            )
            resolved_add_t2 = (
                max(0.0, float(p2_trad_contrib or 0.0))
                if (eff_partner and p2_alive_w and not p2_retired)
                else 0.0
            )
            resolved_trad_contrib = resolved_add_t1 + resolved_add_t2
        else:
            resolved_trad_contrib = max(0.0, float(auto_trad_contrib))
            p1_earn_share = (earned_1 / earned_this_yr) if eff_partner else 1.0
            resolved_add_t1 = resolved_trad_contrib * p1_earn_share
            resolved_add_t2 = (resolved_trad_contrib - resolved_add_t1) if eff_partner else 0.0
    else:
        resolved_trad_contrib = resolved_add_t1 = resolved_add_t2 = 0.0
    gross_wages = (earned_this_yr / 0.75) if earned_this_yr > 0.0 else 0.0
    ss_this_yr = max(0.0, float(ss_income))
    pen_this_yr = max(0.0, float(pension_income))
    eff_work_spend = max(0.0, float(working_spend))
    required_cash = eff_work_spend + c_out + tc.qcd_fallback_w

    n_seniors_w = profile.num_seniors_at_age(cur_a1)
    r_bal = state.roth_bal
    h_bal = state.hsa_bal
    x_bal = state.taxable_bal
    x_basis = state.taxable_basis
    r_ret = float(real_return)
    yr_sched_a_w = profile.schedule_a_for_year(cal_yr)
    ord_ytd_w = max(0.0, float(realized_ordinary_income_ytd))

    actual_qcd_w = tc.actual_qcd_w1 + tc.actual_qcd_w2
    forced_rmd_work = tc.rmd_1 + tc.rmd_2
    mandatory_sepp_work = tc.sepp_req_1 + tc.sepp_req_2

    ben_yr_off_w = 0 if (apply_ytd_offsets or ben_rmd_base_overrides is not None) else 1
    (
        ben_records_w,
        ben_mand_w,
        ben_vol_w,
        ben_roth_mand_w,
        _rem_bt_w,
        _rem_br_w,
    ) = step_beneficiary_accounts(
        state=state,
        profile=profile,
        tax_year=cal_yr,
        r_trad=tc.eff_r_trad_w,
        r_roth=tc.eff_r_roth_w,
        planned_ben_trad_withdrawal=planned_ben_trad_withdrawal,
        ben_rmd_base_overrides=ben_rmd_base_overrides,
        year_offset=ben_yr_off_w,
    )
    ben_trad_total_w = ben_mand_w + ben_vol_w

    eval_age_w = tc.stat_age_w if is_survivor_w else cur_a1
    w_ord = (
        gross_wages
        + pen_this_yr
        + forced_rmd_work
        + mandatory_sepp_work
        + ben_trad_total_w
        + ord_ytd_w
    )
    # Intentional simplification (<1% impact): Working-year net-to-gross Form 1040 wage inversion
    # models federal + state income tax withholding without separate employee 7.65% FICA wage-base
    # caps (`0%` working cash-flow drift; `< 1%` terminal wealth shift near age-63 IRMAA lookback).
    wage_fed_w, wage_state_w = _compute_working_wage_taxes(
        gross_wages if earned_this_yr > 0.0 else 0.0, profile, tc.eff_fs_w,
        n_seniors_w, eval_age_w, cal_yr, yr_sched_a_w,
    )

    emp_sepp_spill_1 = max(0.0, tc.sepp_req_1 - tc.sepp_ira_1)
    emp_sepp_spill_2 = max(0.0, tc.sepp_req_2 - tc.sepp_ira_2)
    tax_int = tc.tax_int
    qual_div_w = tc.qual_div_w

    def _eval_working_fric(
        conv_1_v: float, conv_2_v: float, extra_ltcg_v: float = 0.0,
    ) -> Tuple[Any, float, float, float, float, float, float]:
        tot_conv_v = conv_1_v + conv_2_v
        fr_v = evaluate_annual_friction_state(
            age=eval_age_w, gross_ordinary_income=w_ord + tax_int + tot_conv_v,
            realized_ltcg=qual_div_w + extra_ltcg_v, total_trad_withdrawal=mandatory_sepp_work,
            state=profile.state, taxable_interest=tax_int, ss_income=ss_this_yr,
            filing_status=tc.eff_fs_w, household_size=tc.eff_hh_w,
            state_tax_rate=profile.state_tax_rate,
            market_premium=0.0 if earned_this_yr > 0.0 else profile.per_person_aca_premium,
            lookback_magi=lookback_magi,
            avoid_medicaid=bool(profile.avoid_medicaid and earned_this_yr <= 0.0 and profile.per_person_aca_premium > 0.0),
            num_seniors=n_seniors_w, enable_sepp=profile.enable_sepp,
            spouse_age_diff=(cur_a2 - cur_a1) if (eff_partner and not is_survivor_w) else 0,
            tax_year=cal_yr, extend_senior_bonus=profile.extend_senior_bonus,
            primary_sepp_schedule=tc.eff_sepp_1, spouse_sepp_schedule=tc.eff_sepp_2,
            w_primary_voluntary=tc.sepp_req_1, w_younger_voluntary=tc.sepp_req_2,
            c_primary=conv_1_v, c_younger=conv_2_v,
            primary_avail_after_rmd=max(0.0, tc.grown_t1_post_qcd - tc.rmd_1),
            younger_avail_after_rmd=max(0.0, tc.grown_t2_post_qcd - tc.rmd_2),
            younger_owner_age=tc.pen_age_2, primary_owner_age=tc.pen_age_1,
            inflation_rate=profile.inflation_rate, primary_sepp_ytd=tc.sepp_ytd_w1,
            younger_sepp_ytd=tc.sepp_ytd_w2, primary_qcd_outflow=tc.actual_qcd_w1,
            younger_qcd_outflow=tc.actual_qcd_w2, non_retirement_ordinary_income=gross_wages,
            local_tax_rate=profile.local_tax_rate,
            flat_state_tax_rate_override=profile.flat_state_tax_rate_override,
            future_state=profile.future_state, future_state_year=profile.future_state_year,
            schedule_a=yr_sched_a_w, extend_salt_cap=profile.extend_salt_cap,
        )
        i_fed = max(0.0, fr_v.fed_tax - wage_fed_w)
        i_st = max(0.0, fr_v.state_tax - wage_state_w)
        i_pen = fr_v.penalty
        i_tax = i_fed + i_st + i_pen
        i_hlth = fr_v.health_cost
        return fr_v, i_fed, i_st, i_pen, i_tax, i_hlth, i_tax + i_hlth

    base_inflows = (
        earned_this_yr
        + pen_this_yr
        + ss_this_yr
        + forced_rmd_work
        + mandatory_sepp_work
        + ben_trad_total_w
        + ben_roth_mand_w
        + c_win
    )
    (
        fric_0, inc_fed_0, inc_state_0, inc_pen_0, inc_total_tax_0, inc_health_0, inc_total_bill_0,
    ) = _eval_working_fric(0.0, 0.0, 0.0)
    cash_in_avail_0 = base_inflows - inc_total_bill_0
    grown_x = max(0.0, x_bal * (1.0 + tc.eff_r_tax_w))
    clean_end_liab = min(0.0, float(ending_liability_bal))
    req_conv = min(tc.conv_cap_1 + tc.conv_cap_2, max(0.0, float(planned_conversion)))

    # Strict working cash-surplus gate (`cash_in_avail_0 >= required_cash`): guarantees 100%
    # continuity between `planned_conversion == 0` and `> 0` across both surplus and deficit years.
    if cash_in_avail_0 >= required_cash:
        conv_1 = conv_2 = u60_conv_w = p60_conv_w = 0.0
        w_taxable_w = paid_taxable_w = overshoot_redeposit_w = sale_ltcg_w = 0.0
        net_x_add = actual_cc_paydown = 0.0
        fric, inc_fed, inc_state, inc_pen = fric_0, inc_fed_0, inc_state_0, inc_pen_0
        inc_total_tax, inc_health, inc_total_bill = inc_total_tax_0, inc_health_0, inc_total_bill_0
        new_x, new_b = grown_x, x_basis
        inf_r = profile.inflation_rate

        if req_conv <= 1e-9:
            avail_surplus = cash_in_avail_0 - required_cash
            actual_cc_paydown = min(avail_surplus, max(0.0, float(planned_cc_paydown)))
            net_x_add = max(0.0, avail_surplus - actual_cc_paydown)
            new_x = grown_x + net_x_add
            new_b = _deflate_taxable_basis(max(0.0, x_basis) + tax_int + qual_div_w + net_x_add, new_x, inf_r)
        else:
            cc_paydown_0 = min(max(0.0, cash_in_avail_0 - required_cash), max(0.0, float(planned_cc_paydown)))
            base_out_req = required_cash + cc_paydown_0
            c1_try, c2_try, u60_try, p60_try = _allocate_working_conversion(req_conv, tc, has_partner, profile)
            res_c = _eval_working_fric(c1_try, c2_try, 0.0)
            cash_in_avail_c = base_inflows - res_c[6]
            if cash_in_avail_c >= base_out_req:
                # Case 1: Working cash inflows cover living spend + CapEx + debt paydown + conversion tax
                conv_1, conv_2, u60_conv_w, p60_conv_w = c1_try, c2_try, u60_try, p60_try
                fric, inc_fed, inc_state, inc_pen, inc_total_tax, inc_health, inc_total_bill = res_c
                avail_surplus = cash_in_avail_c - required_cash
                actual_cc_paydown = min(avail_surplus, max(0.0, float(planned_cc_paydown)))
                net_x_add = max(0.0, avail_surplus - actual_cc_paydown)
                new_x = grown_x + net_x_add
                new_b = _deflate_taxable_basis(max(0.0, x_basis) + tax_int + qual_div_w + net_x_add, new_x, inf_r)
            elif grown_x > 1e-9:
                # Case 2: Working cash inflows + Taxable fund incremental conversion tax
                pre_draw_basis = max(0.0, x_basis) + tax_int + qual_div_w
                lot_basis_ratio = min(1.0, max(0.0, pre_draw_basis / grown_x))
                gain_frac_x = max(0.0, 1.0 - lot_basis_ratio)

                def _solve_taxable_draw_for_conv(
                    c_val: float,
                ) -> Tuple[bool, float, float, Tuple[float, float, float, float], Any]:
                    alloc_v = _allocate_working_conversion(c_val, tc, has_partner, profile)
                    c1_v, c2_v = alloc_v[0], alloc_v[1]
                    res_d0 = _eval_working_fric(c1_v, c2_v, 0.0)
                    need_0 = max(0.0, base_out_req + res_d0[6] - base_inflows)
                    if need_0 <= 0.0:
                        return True, 0.0, 0.0, alloc_v, res_d0
                    if gain_frac_x <= 1e-9:
                        if need_0 <= grown_x + 1e-6:
                            return True, min(grown_x, need_0), 0.0, alloc_v, res_d0
                        return False, grown_x, 0.0, alloc_v, res_d0

                    ltcg_hi = max(0.0, grown_x - min(pre_draw_basis, grown_x * lot_basis_ratio))
                    if ltcg_hi < 1e-9:
                        ltcg_hi = 0.0
                    res_hi = _eval_working_fric(c1_v, c2_v, ltcg_hi)
                    need_hi = max(0.0, base_out_req + res_hi[6] - base_inflows)
                    if need_hi > grown_x + 1e-6:
                        return False, grown_x, ltcg_hi, alloc_v, res_hi

                    d_cur = min(grown_x, need_0)
                    for _ in range(8):
                        b_cur = min(pre_draw_basis, d_cur * lot_basis_ratio)
                        cg_cur = max(0.0, d_cur - b_cur)
                        if cg_cur < 1e-9:
                            cg_cur = 0.0
                        res_cur = _eval_working_fric(c1_v, c2_v, cg_cur)
                        need_cur = max(0.0, base_out_req + res_cur[6] - base_inflows)
                        if abs(need_cur - d_cur) <= 1e-5 and need_cur <= grown_x + 1e-6:
                            d_fin = min(grown_x, max(d_cur, need_cur))
                            b_fin = min(pre_draw_basis, d_fin * lot_basis_ratio)
                            cg_fin = max(0.0, d_fin - b_fin)
                            if cg_fin < 1e-9:
                                cg_fin = 0.0
                            res_fin = _eval_working_fric(c1_v, c2_v, cg_fin)
                            if base_inflows + d_fin >= base_out_req + res_fin[6] - 1e-5:
                                return True, d_fin, cg_fin, alloc_v, res_fin
                        if need_cur > grown_x + 1e-6:
                            break
                        d_cur = need_cur

                    d_lo = 0.0
                    d_hi = grown_x
                    best_d = grown_x
                    best_cg = ltcg_hi
                    best_res = res_hi
                    for _ in range(22):
                        d_mid = 0.5 * (d_lo + d_hi)
                        b_mid = min(pre_draw_basis, d_mid * lot_basis_ratio)
                        cg_mid = max(0.0, d_mid - b_mid)
                        if cg_mid < 1e-9:
                            cg_mid = 0.0
                        res_mid = _eval_working_fric(c1_v, c2_v, cg_mid)
                        if base_inflows + d_mid >= base_out_req + res_mid[6] - 1e-7:
                            best_d = d_mid
                            best_cg = cg_mid
                            best_res = res_mid
                            d_hi = d_mid
                        else:
                            d_lo = d_mid
                    return True, best_d, best_cg, alloc_v, best_res

                ok_full, d_sol, cg_sol, alloc_sol, res_sol = _solve_taxable_draw_for_conv(req_conv)
                if not ok_full:
                    c_lo = 0.0
                    c_hi = req_conv
                    _, d_sol, cg_sol, alloc_sol, res_sol = _solve_taxable_draw_for_conv(0.0)
                    for _ in range(22):
                        c_mid = 0.5 * (c_lo + c_hi)
                        ok_m, d_m, cg_m, alloc_m, res_m = _solve_taxable_draw_for_conv(c_mid)
                        if ok_m:
                            d_sol, cg_sol, alloc_sol, res_sol = d_m, cg_m, alloc_m, res_m
                            c_lo = c_mid
                        else:
                            c_hi = c_mid

                conv_1, conv_2, u60_conv_w, p60_conv_w = alloc_sol
                fric, inc_fed, inc_state, inc_pen, inc_total_tax, inc_health, inc_total_bill = res_sol
                exact_net_draw = max(0.0, base_out_req + inc_total_bill - base_inflows)
                if exact_net_draw <= 0.0 and d_sol <= 0.0:
                    avail_surplus = max(0.0, (base_inflows - inc_total_bill) - required_cash)
                    actual_cc_paydown = min(avail_surplus, max(0.0, float(planned_cc_paydown)))
                    net_x_add = max(0.0, avail_surplus - actual_cc_paydown)
                    w_taxable_w = paid_taxable_w = overshoot_redeposit_w = sale_ltcg_w = 0.0
                    new_x = grown_x + net_x_add
                    new_b = _deflate_taxable_basis(max(0.0, pre_draw_basis) + net_x_add, new_x, inf_r)
                else:
                    actual_cc_paydown = cc_paydown_0
                    d_gross = d_sol
                    overshoot_x = min(d_gross, max(0.0, d_gross - exact_net_draw))
                    basis_drawn_x = min(pre_draw_basis, d_gross * lot_basis_ratio)
                    sale_ltcg_w = cg_sol
                    base_spend_draw_x = max(0.0, base_out_req - cash_in_avail_0)
                    net_draw_x = max(0.0, d_gross - overshoot_x)
                    w_taxable_w = min(net_draw_x, base_spend_draw_x)
                    paid_taxable_w = max(0.0, net_draw_x - w_taxable_w)
                    overshoot_redeposit_w = overshoot_x
                    net_x_add = 0.0
                    new_x = max(0.0, grown_x - d_gross) + overshoot_x
                    new_b = _deflate_taxable_basis(max(0.0, pre_draw_basis - basis_drawn_x) + overshoot_x, new_x, inf_r)
            else:
                # Zero Taxable account (`grown_x == 0`): bisect conversion up to working cash surplus
                c_lo, c_hi = 0.0, req_conv
                best_alloc = (0.0, 0.0, 0.0, 0.0)
                best_res_0 = (fric_0, inc_fed_0, inc_state_0, inc_pen_0, inc_total_tax_0, inc_health_0, inc_total_bill_0)
                for _ in range(22):
                    c_mid = 0.5 * (c_lo + c_hi)
                    alloc_m = _allocate_working_conversion(c_mid, tc, has_partner, profile)
                    res_m = _eval_working_fric(alloc_m[0], alloc_m[1], 0.0)
                    if base_inflows - res_m[6] >= base_out_req - 1e-7:
                        best_alloc, best_res_0, c_lo = alloc_m, res_m, c_mid
                    else:
                        c_hi = c_mid
                conv_1, conv_2, u60_conv_w, p60_conv_w = best_alloc
                fric, inc_fed, inc_state, inc_pen, inc_total_tax, inc_health, inc_total_bill = best_res_0
                avail_surplus = max(0.0, (base_inflows - inc_total_bill) - required_cash)
                actual_cc_paydown = min(avail_surplus, max(0.0, float(planned_cc_paydown)))
                net_x_add = max(0.0, avail_surplus - actual_cc_paydown)
                new_x = grown_x + net_x_add
                new_b = _deflate_taxable_basis(max(0.0, x_basis) + tax_int + qual_div_w + net_x_add, new_x, inf_r)

        actual_conv_w = conv_1 + conv_2
        roth_contrib = max(0.0, float(auto_roth_hsa_contrib)) if earned_this_yr > 0.0 else 0.0
        trad_contrib, add_t1, add_t2 = (
            resolved_trad_contrib,
            resolved_add_t1,
            resolved_add_t2,
        )

        ira_avail_1 = max(0.0, tc.ira_1_after_rmd - tc.sepp_ira_1)
        emp_conv_1 = max(0.0, conv_1 - ira_avail_1)
        ira_avail_2 = max(0.0, tc.ira_2_after_rmd - tc.sepp_ira_2)
        emp_conv_2 = max(0.0, conv_2 - ira_avail_2)

        if eff_partner:
            new_t1 = max(0.0, tc.t1_after_rmd_w - tc.sepp_req_1 - conv_1) + add_t1
            new_t2 = max(0.0, tc.t2_after_rmd_w - tc.sepp_req_2 - conv_2) + add_t2
            new_emp_1 = min(
                new_t1,
                max(0.0, tc.emp_1_after_rmd_w - emp_sepp_spill_1 - emp_conv_1)
                + (add_t1 if (p1_alive_w and not p1_retired) else 0.0),
            )
            new_emp_2 = min(
                new_t2,
                max(0.0, tc.emp_2_after_rmd_w - emp_sepp_spill_2 - emp_conv_2)
                + (add_t2 if (p2_alive_w and not p2_retired) else 0.0),
            )
            row_start_t1 = tc.orig_t1
            row_start_t2 = tc.orig_t2
            row_spouse_age = cur_a2
            row_w_prim = tc.rmd_1 + tc.sepp_req_1
            row_w_yng = tc.rmd_2 + tc.sepp_req_2
        elif has_partner and tc.orig_tot_t > 0.0:
            (
                new_t1,
                new_t2,
                new_emp_1,
                new_emp_2,
                row_w_prim,
                row_w_yng,
                u60_conv_w,
                p60_conv_w,
            ) = _roll_forward_mfs_partner_trad(
                tc,
                p1_retired=p1_retired,
                p2_retired=p2_retired,
                vol_non_sepp_draw=0.0,
                actual_conv=conv_1,
                add_t1_contrib=trad_contrib,
            )
            row_start_t1 = tc.orig_t1
            row_start_t2 = tc.orig_t2
            row_spouse_age = int(age_2) if (p2_alive_w and age_2 is not None) else None
        else:
            new_t1 = max(0.0, tc.t1_after_rmd_w - tc.sepp_req_1 - conv_1) + trad_contrib
            new_t2 = 0.0
            new_emp_1 = min(
                new_t1,
                max(0.0, tc.emp_1_after_rmd_w - emp_sepp_spill_1 - emp_conv_1)
                + (trad_contrib if (p1_alive_w and not p1_retired) else 0.0),
            )
            new_emp_2 = 0.0
            row_start_t1 = tc.t_bal_1
            row_start_t2 = 0.0
            row_spouse_age = int(age_2) if (has_partner and p2_alive_w and age_2 is not None) else None
            row_w_prim = tc.rmd_1 + tc.sepp_req_1
            row_w_yng = 0.0

        grown_r_w = max(0.0, r_bal * (1.0 + tc.eff_r_roth_w))
        new_r = grown_r_w + roth_contrib + actual_conv_w
        new_hsa = max(0.0, h_bal * (1.0 + tc.eff_r_hsa_w))

        f8606_w = evaluate_form_8606_roth_step(
            cal_year=cal_yr, start_roth_contrib_basis=state.roth_contrib_basis,
            start_unseasoned_conversions=state.unseasoned_conversions, grown_roth_bal=grown_r_w,
            start_roth_bal=r_bal, total_roth_draw=0.0,
            owner_under_60=(tc.max_w_owner_age < ROTH_PENALTY_FREE_AGE),
            unseasoned_under_60=(tc.min_w_owner_age < ROTH_PENALTY_FREE_AGE),
            older_owner_age=tc.max_w_owner_age, new_under60_conversion=u60_conv_w,
            new_60plus_conversion=p60_conv_w, roth_contribution_added=roth_contrib,
        )
        next_rb_w = (
            min(new_r, float(f8606_w.next_roth_contrib_basis))
            if f8606_w.next_roth_contrib_basis is not None
            else None
        )
        (
            next_ben_bals_w, next_ben_rids_w, ben_flows_w, end_ben_trad_w, end_ben_roth_w,
            fin_ben_mand_w, fin_ben_vol_w, fin_ben_roth_draw_w,
        ) = finalize_beneficiary_step(ben_records_w, depleted=False)

        next_state = AccountState(
            trad_primary_bal=new_t1, trad_younger_bal=new_t2, roth_bal=new_r, taxable_bal=new_x,
            taxable_basis=new_b, beneficiary_balances=next_ben_bals_w,
            beneficiary_roth_ids=next_ben_rids_w, trad_primary_emp_bal=new_emp_1,
            trad_younger_emp_bal=new_emp_2, hsa_bal=new_hsa, roth_contrib_basis=next_rb_w,
            unseasoned_conversions=f8606_w.next_unseasoned_conversions,
        )
        w_label = (
            f"Working Conversion (MAGI ${fric.magi:,.0f})"
            if actual_conv_w > 1e-2
            else f"Working Surplus (MAGI ${fric.magi:,.0f})"
        )
        row = AnnualTrajectoryRow(
            year=cal_yr, age=cur_a1, spouse_age=row_spouse_age, start_trad_bal=state.trad_bal,
            start_trad_primary_bal=row_start_t1, start_trad_younger_bal=row_start_t2,
            start_roth_bal=r_bal, start_taxable_bal=x_bal, start_taxable_basis=x_basis,
            r_trad=tc.eff_r_trad_w, r_roth=tc.eff_r_roth_w, r_taxable=tc.eff_r_tax_w,
            trad_bal=next_state.trad_bal, trad_primary_bal=new_t1, trad_younger_bal=new_t2,
            roth_bal=new_r, taxable_bal=new_x, taxable_basis=new_b, total_bal=next_state.total_bal,
            depleted=False, target_spend=required_cash + actual_qcd_w,
            actual_spend=required_cash + actual_qcd_w, shortfall=0.0, ss_income=ss_this_yr,
            pension_income=earned_this_yr + pen_this_yr + trad_contrib + roth_contrib,
            supplemental_income=0.0, nontaxable_inflow=c_win, taxable_interest=tax_int,
            forced_rmd=forced_rmd_work + fin_ben_mand_w, actual_conversion=actual_conv_w,
            w_trad=mandatory_sepp_work, w_primary_trad=row_w_prim, w_younger_trad=row_w_yng,
            w_roth=0.0, w_taxable=w_taxable_w, paid_trad=0.0, paid_roth=0.0,
            paid_taxable=paid_taxable_w, taxable_overshoot_redeposit=overshoot_redeposit_w,
            surplus_deposited_taxable=net_x_add, pre_tax_contrib=trad_contrib,
            roth_contrib=roth_contrib, realized_ltcg=sale_ltcg_w, start_hsa_bal=h_bal,
            hsa_bal=new_hsa, r_hsa=tc.eff_r_hsa_w, taxable_qualified_dividends=qual_div_w,
            roth_contrib_basis=(float(next_rb_w) if next_rb_w is not None else new_r),
            magi=fric.magi, aca_magi=fric.aca_magi, agi=fric.agi, taxable_ss=fric.taxable_ss,
            fed_tax=inc_fed, state_tax=inc_state, penalty=inc_pen, total_tax=inc_total_tax,
            health_cost=inc_health, aca_subsidy=fric.aca_subsidy, irmaa_cost=fric.irmaa_cost,
            irmaa_tier=fric.irmaa_tier, marginal_rate=fric.marginal_rate,
            total_friction=inc_total_bill, corridor_label=w_label, capex_net_flow=net_cf,
            start_ben_trad_bal=state.ben_trad_bal, start_ben_roth_bal=state.ben_roth_bal,
            ben_trad_bal=end_ben_trad_w, ben_roth_bal=end_ben_roth_w,
            ben_mandatory_rmd=fin_ben_mand_w, ben_voluntary_draw=fin_ben_vol_w,
            ben_roth_draw=fin_ben_roth_draw_w, beneficiary_flows=ben_flows_w,
            liability_bal=clean_end_liab, debt_payments=actual_cc_paydown,
            qcd_distribution=actual_qcd_w, qcd_primary=tc.actual_qcd_w1,
            qcd_younger=tc.actual_qcd_w2,
        )
        return next_state, row

    # Deficit / large-CapEx / sabbatical working year (`cash_in_avail_0 < required_cash`):
    # orient older partner as primary for `execute_annual_decumulation_step`.
    t_bal_1 = tc.t_bal_1
    t_bal_2 = tc.t_bal_2
    tot_t_now = t_bal_1 + t_bal_2
    built_s1 = tc.eff_sepp_1 or (
        build_owner_sepp_schedule(t_bal_1 + tc.sepp_ytd_w1, max(18, cur_a1), profile.enable_sepp)
        if (p1_alive_w and p1_retired)
        else None
    )
    built_s2 = tc.eff_sepp_2 or (
        build_owner_sepp_schedule(t_bal_2 + tc.sepp_ytd_w2, max(18, cur_a2), profile.enable_sepp)
        if (eff_partner and p2_alive_w and p2_retired)
        else None
    )
    if eff_partner and cur_a2 > cur_a1:
        p1_is_primary = False
        sim_age = cur_a2
        sim_spouse_diff = cur_a1 - cur_a2
        sim_younger_share = (t_bal_1 / tot_t_now) if tot_t_now > 0.0 else 0.0
        sim_birth_year = profile.spouse_birth_year_at(cur_a1, cur_a2)
        sim_spouse_birth_year: Optional[int] = profile.birth_year
        sim_prim_end = profile.spouse_end_age
        sim_sp_end = profile.primary_end_age
        sim_prim_sepp = built_s2
        sim_sp_sepp = built_s1
        sim_prim_rmd_ex = tc.eff_emp_2
        sim_yng_rmd_ex = tc.eff_emp_1
        sim_prim_rmd_base = p2_rmd_base_override
        sim_yng_rmd_base = p1_rmd_base_override
        sim_prim_emp_rmd_base = p2_emp_rmd_base_override
        sim_yng_emp_rmd_base = p1_emp_rmd_base_override
        sim_max_prim_conv = tc.conv_cap_2
        sim_max_yng_conv = tc.conv_cap_1
        sim_state_in = AccountState(
            trad_primary_bal=t_bal_2, trad_younger_bal=t_bal_1, roth_bal=r_bal, taxable_bal=x_bal,
            taxable_basis=x_basis, beneficiary_balances=state.beneficiary_balances,
            beneficiary_roth_ids=state.beneficiary_roth_ids,
            trad_primary_emp_bal=tc.eff_start_emp_2, trad_younger_emp_bal=tc.eff_start_emp_1,
            hsa_bal=h_bal, roth_contrib_basis=state.roth_contrib_basis,
            unseasoned_conversions=state.unseasoned_conversions,
        )
    else:
        p1_is_primary = True
        sim_age = cur_a1
        sim_spouse_diff = (cur_a2 - cur_a1) if eff_partner else 0
        sim_younger_share = (t_bal_2 / tot_t_now) if (eff_partner and tot_t_now > 0.0) else 0.0
        sim_birth_year = profile.birth_year
        sim_spouse_birth_year = profile.spouse_birth_year_at(cur_a1, cur_a2) if eff_partner else None
        sim_prim_end = profile.primary_end_age
        sim_sp_end = profile.spouse_end_age if eff_partner else None
        sim_prim_sepp = built_s1
        sim_sp_sepp = built_s2
        sim_prim_rmd_ex = tc.eff_emp_1
        sim_yng_rmd_ex = tc.eff_emp_2
        sim_prim_rmd_base = tc.eff_p1_base_ovr
        sim_yng_rmd_base = tc.eff_p2_base_ovr
        sim_prim_emp_rmd_base = tc.eff_p1_emp_base_ovr
        sim_yng_emp_rmd_base = tc.eff_p2_emp_base_ovr
        sim_max_prim_conv = tc.conv_cap_1
        sim_max_yng_conv = tc.conv_cap_2 if eff_partner else 0.0
        sim_state_in = AccountState(
            trad_primary_bal=t_bal_1, trad_younger_bal=t_bal_2, roth_bal=r_bal, taxable_bal=x_bal,
            taxable_basis=x_basis, beneficiary_balances=state.beneficiary_balances,
            beneficiary_roth_ids=state.beneficiary_roth_ids,
            trad_primary_emp_bal=tc.eff_start_emp_1, trad_younger_emp_bal=tc.eff_start_emp_2,
            hsa_bal=h_bal, roth_contrib_basis=state.roth_contrib_basis,
            unseasoned_conversions=state.unseasoned_conversions,
        )

    sim_profile = replace(
        profile,
        per_person_aca_premium=0.0 if earned_this_yr > 0.0 else profile.per_person_aca_premium,
        avoid_medicaid=(
            profile.avoid_medicaid
            and earned_this_yr <= 0.0
            and profile.per_person_aca_premium > 0.0
        ),
        spouse_age_diff=sim_spouse_diff,
        younger_spouse_trad_share=sim_younger_share,
        birth_year=sim_birth_year,
        spouse_birth_year=sim_spouse_birth_year,
        primary_end_age=sim_prim_end,
        spouse_end_age=sim_sp_end,
        primary_qcd_ineligible_share=(
            profile.younger_qcd_ineligible_share
            if (eff_partner and not p1_is_primary)
            else profile.primary_qcd_ineligible_share
        ),
        younger_qcd_ineligible_share=(
            profile.primary_qcd_ineligible_share
            if (eff_partner and not p1_is_primary)
            else (profile.younger_qcd_ineligible_share if eff_partner else 0.0)
        ),
        primary_is_person_2=(
            (not profile.primary_is_person_2)
            if (eff_partner and not p1_is_primary)
            else profile.primary_is_person_2
        ),
    )
    if earned_this_yr > 0.0:
        w_lo, w_hi = earned_this_yr, max(earned_this_yr * 2.5, earned_this_yr + 100_000.0)
        for _ in range(28):
            w_mid = 0.5 * (w_lo + w_hi)
            f_mid, s_mid = _compute_working_wage_taxes(
                w_mid, profile, tc.eff_fs_w, n_seniors_w, eval_age_w, cal_yr, yr_sched_a_w
            )
            if (w_mid - f_mid - s_mid) < earned_this_yr:
                w_lo = w_mid
            else:
                w_hi = w_mid
        eff_1040_wages = 0.5 * (w_lo + w_hi)
    else:
        eff_1040_wages = 0.0

    swap_p = bool(eff_partner and not p1_is_primary)
    sim_inputs = YearCashFlowInputs(
        year=cal_yr, age=sim_age,
        spouse_age=(cur_a1 if not p1_is_primary else (cur_a2 if eff_partner else None)),
        target_spend=eff_work_spend + c_out, ss_income=ss_this_yr,
        pension_income=eff_1040_wages + pen_this_yr,
        non_retirement_ordinary_income=eff_1040_wages, supplemental_income=0.0,
        nontaxable_inflow=c_win, capex_net_flow=net_cf, planned_conversion=req_conv,
        max_primary_conversion=sim_max_prim_conv, max_younger_conversion=sim_max_yng_conv,
        planned_ben_trad_withdrawal=planned_ben_trad_withdrawal,
        r_trad=r_ret, r_roth=r_ret, r_taxable=r_ret, lookback_magi=lookback_magi, sepp_limit=0.0,
        taxable_interest=(None if sim_profile.uses_sleeve_asset_location else tax_int),
        primary_sepp_schedule=sim_prim_sepp, spouse_sepp_schedule=sim_sp_sepp,
        primary_rmd_exempt_bal=sim_prim_rmd_ex, younger_rmd_exempt_bal=sim_yng_rmd_ex,
        primary_rmd_base_override=sim_prim_rmd_base, younger_rmd_base_override=sim_yng_rmd_base,
        primary_emp_rmd_base_override=sim_prim_emp_rmd_base,
        younger_emp_rmd_base_override=sim_yng_emp_rmd_base,
        ben_rmd_base_overrides=ben_rmd_base_overrides,
        planned_qcd_primary=(tc.q_sched_w2 if swap_p else tc.q_sched_w1),
        planned_qcd_younger=(tc.q_sched_w1 if swap_p else (tc.q_sched_w2 if eff_partner else 0.0)),
        primary_qcd_ytd=(p2_qcd_ytd if swap_p else p1_qcd_ytd),
        younger_qcd_ytd=(p1_qcd_ytd if swap_p else (p2_qcd_ytd if eff_partner else 0.0)),
        primary_rmd_ytd=(tc.rmd_ytd_w2 if swap_p else tc.rmd_ytd_w1),
        younger_rmd_ytd=(tc.rmd_ytd_w1 if swap_p else (tc.rmd_ytd_w2 if eff_partner else 0.0)),
        primary_emp_rmd_ytd=(p2_emp_rmd_ytd if swap_p else p1_emp_rmd_ytd),
        younger_emp_rmd_ytd=(p1_emp_rmd_ytd if swap_p else (p2_emp_rmd_ytd if eff_partner else None)),
        primary_roth_converted_ytd=(tc.roth_conv_ytd_w2 if swap_p else tc.roth_conv_ytd_w1),
        younger_roth_converted_ytd=(tc.roth_conv_ytd_w1 if swap_p else (tc.roth_conv_ytd_w2 if eff_partner else 0.0)),
        primary_sepp_ytd=(tc.sepp_ytd_w2 if swap_p else tc.sepp_ytd_w1),
        younger_sepp_ytd=(tc.sepp_ytd_w1 if swap_p else (tc.sepp_ytd_w2 if eff_partner else 0.0)),
        realized_ordinary_income_ytd=ord_ytd_w, apply_ytd_offsets=apply_ytd_offsets,
    )

    sim_next, sim_row = execute_annual_decumulation_step(sim_state_in, sim_inputs, sim_profile)
    # Prevent voluntary working-year conversions from raiding Traditional (`paid_trad`) or causing depletion
    if req_conv > 1e-9 and sim_row.actual_conversion > 1e-6 and (
        sim_row.paid_trad > 1e-4 or sim_row.depleted
    ):
        sim_0_next, sim_0_row = execute_annual_decumulation_step(
            sim_state_in, replace(sim_inputs, planned_conversion=0.0), sim_profile
        )
        if (sim_row.depleted and not sim_0_row.depleted) or (
            sim_row.paid_trad > sim_0_row.paid_trad + 1e-4
        ):
            c_lo_d = 0.0
            c_hi_d = sim_row.actual_conversion
            best_sn = sim_0_next
            best_sr = sim_0_row
            for _ in range(18):
                c_mid_d = 0.5 * (c_lo_d + c_hi_d)
                sn_m, sr_m = execute_annual_decumulation_step(
                    sim_state_in, replace(sim_inputs, planned_conversion=c_mid_d), sim_profile
                )
                if (not sr_m.depleted) and (sr_m.paid_trad <= sim_0_row.paid_trad + 1e-4):
                    best_sn, best_sr = sn_m, sr_m
                    c_lo_d = c_mid_d
                else:
                    c_hi_d = c_mid_d
            sim_next, sim_row = best_sn, best_sr

    if eff_partner and not p1_is_primary:
        next_state = AccountState(
            trad_primary_bal=sim_next.trad_younger_bal, trad_younger_bal=sim_next.trad_primary_bal,
            roth_bal=sim_next.roth_bal, taxable_bal=sim_next.taxable_bal,
            taxable_basis=sim_next.taxable_basis,
            beneficiary_balances=sim_next.beneficiary_balances,
            beneficiary_roth_ids=sim_next.beneficiary_roth_ids,
            trad_primary_emp_bal=sim_next.trad_younger_emp_bal,
            trad_younger_emp_bal=sim_next.trad_primary_emp_bal, hsa_bal=sim_next.hsa_bal,
            roth_contrib_basis=sim_next.roth_contrib_basis,
            unseasoned_conversions=sim_next.unseasoned_conversions,
        )
        row = replace(
            sim_row, age=cur_a1, spouse_age=cur_a2, start_trad_primary_bal=t_bal_1,
            start_trad_younger_bal=t_bal_2, trad_primary_bal=sim_next.trad_younger_bal,
            trad_younger_bal=sim_next.trad_primary_bal, w_primary_trad=sim_row.w_younger_trad,
            w_younger_trad=sim_row.w_primary_trad, qcd_primary=sim_row.qcd_younger,
            qcd_younger=sim_row.qcd_primary,
        )
    elif not eff_partner and has_partner and tc.orig_tot_t > 0.0:
        if sim_row.depleted:
            new_t1 = 0.0
            new_t2 = 0.0
            new_emp_1 = 0.0
            new_emp_2 = 0.0
            p1_frac = tc.orig_t1 / tc.orig_tot_t
            tot_w_trad = sim_row.w_primary_trad + sim_row.w_younger_trad
            w_p1 = tot_w_trad * p1_frac
            w_p2 = max(0.0, tot_w_trad - w_p1)
        else:
            vol_extra_mfs = max(
                0.0, (sim_row.w_trad + sim_row.paid_trad) - (tc.mfs_sepp1 + tc.mfs_sepp2)
            )
            (
                new_t1,
                new_t2,
                new_emp_1,
                new_emp_2,
                w_p1,
                w_p2,
                _u60_d,
                _p60_d,
            ) = _roll_forward_mfs_partner_trad(
                tc,
                p1_retired=p1_retired,
                p2_retired=p2_retired,
                vol_non_sepp_draw=vol_extra_mfs,
                actual_conv=sim_row.actual_conversion,
                add_t1_contrib=0.0,
            )
        next_state = AccountState(
            trad_primary_bal=new_t1, trad_younger_bal=new_t2, roth_bal=sim_next.roth_bal,
            taxable_bal=sim_next.taxable_bal, taxable_basis=sim_next.taxable_basis,
            beneficiary_balances=sim_next.beneficiary_balances,
            beneficiary_roth_ids=sim_next.beneficiary_roth_ids, trad_primary_emp_bal=new_emp_1,
            trad_younger_emp_bal=new_emp_2, hsa_bal=sim_next.hsa_bal,
            roth_contrib_basis=sim_next.roth_contrib_basis,
            unseasoned_conversions=sim_next.unseasoned_conversions,
        )
        row = replace(
            sim_row, age=cur_a1, spouse_age=int(age_2) if age_2 is not None else None,
            start_trad_primary_bal=tc.orig_t1, start_trad_younger_bal=tc.orig_t2,
            trad_primary_bal=new_t1, trad_younger_bal=new_t2, w_primary_trad=w_p1,
            w_younger_trad=w_p2,
        )
    else:
        next_state = sim_next
        row = replace(
            sim_row, age=cur_a1,
            spouse_age=cur_a2 if eff_partner else (int(age_2) if (has_partner and age_2 is not None) else None),
        )

    if earned_this_yr > 0.0 and not row.depleted:
        work_roth_c = max(0.0, float(auto_roth_hsa_contrib))
        work_trad_c, add_t1_s, add_t2_s = (
            resolved_trad_contrib,
            resolved_add_t1,
            resolved_add_t2,
        )
        if work_trad_c > 0.0 or work_roth_c > 0.0:
            next_emp_1_s = (
                (float(next_state.trad_primary_emp_bal) + (add_t1_s if (p1_alive_w and not p1_retired) else 0.0))
                if next_state.trad_primary_emp_bal is not None
                else None
            )
            next_emp_2_s = (
                (
                    float(next_state.trad_younger_emp_bal)
                    + (add_t2_s if (eff_partner and p2_alive_w and not p2_retired) else 0.0)
                )
                if next_state.trad_younger_emp_bal is not None
                else None
            )
            next_rb_s = (
                min(next_state.roth_bal + work_roth_c, next_state.roth_contrib_basis + work_roth_c)
                if next_state.roth_contrib_basis is not None
                else None
            )
            next_state = AccountState(
                trad_primary_bal=next_state.trad_primary_bal + add_t1_s,
                trad_younger_bal=next_state.trad_younger_bal + add_t2_s,
                roth_bal=next_state.roth_bal + work_roth_c, taxable_bal=next_state.taxable_bal,
                taxable_basis=next_state.taxable_basis,
                beneficiary_balances=next_state.beneficiary_balances,
                beneficiary_roth_ids=next_state.beneficiary_roth_ids,
                trad_primary_emp_bal=next_emp_1_s, trad_younger_emp_bal=next_emp_2_s,
                hsa_bal=next_state.hsa_bal, roth_contrib_basis=next_rb_s,
                unseasoned_conversions=next_state.unseasoned_conversions,
            )
            row = replace(
                row,
                trad_primary_bal=next_state.trad_primary_bal,
                trad_younger_bal=next_state.trad_younger_bal,
                trad_bal=next_state.trad_bal,
                roth_bal=next_state.roth_bal,
                total_bal=next_state.total_bal,
                pre_tax_contrib=work_trad_c,
                roth_contrib=work_roth_c,
                roth_contrib_basis=(
                    float(next_rb_s) if next_rb_s is not None else next_state.roth_bal
                ),
                pension_income=row.pension_income + work_trad_c + work_roth_c,
            )

    if clean_end_liab < 0.0:
        row = replace(row, liability_bal=clean_end_liab)

    return next_state, row


def extract_capex_outflow_and_windfall(capex_entry: Dict[str, Any]) -> Tuple[float, float, float]:
    """
    Splits a CapEx schedule entry into `(purchase_outflow, windfall_inflow, ongoing_delta)`,
    supporting `build_lumpy_capex_schedule` rows (`capex_outflow`, `windfall_inflow`,
    `net_cash_flow`, `ongoing_spend_delta`) and direct `"cost"` entries.
    """
    ongoing_delta = float(capex_entry.get(DecumulationKeys.ONGOING_SPEND_DELTA, 0.0) or 0.0)
    if (
        DecumulationKeys.CAPEX_OUTFLOW in capex_entry
        or DecumulationKeys.WINDFALL_INFLOW in capex_entry
    ):
        return (
            max(0.0, float(capex_entry.get(DecumulationKeys.CAPEX_OUTFLOW, 0.0) or 0.0)),
            max(0.0, float(capex_entry.get(DecumulationKeys.WINDFALL_INFLOW, 0.0) or 0.0)),
            ongoing_delta,
        )
    if DecumulationKeys.NET_CASH_FLOW in capex_entry:
        net_cf = float(capex_entry.get(DecumulationKeys.NET_CASH_FLOW, 0.0) or 0.0)
        return (
            abs(net_cf) if net_cf < 0.0 else 0.0, net_cf if net_cf > 0.0 else 0.0, ongoing_delta,
        )
    if "cost" in capex_entry:
        cost_val = float(capex_entry["cost"] or 0.0)
        return (
            abs(cost_val) if cost_val < 0.0 else 0.0, cost_val if cost_val > 0.0 else 0.0,
            ongoing_delta,
        )
    return 0.0, 0.0, ongoing_delta


def extract_capex_qcd_by_owner(capex_entry: Dict[str, Any]) -> Tuple[float, float]:
    """Extracts `(qcd_outflow_p1, qcd_outflow_p2)` from a `build_lumpy_capex_schedule` row."""
    if not capex_entry:
        return 0.0, 0.0
    if (
        DecumulationKeys.QCD_OUTFLOW_P1 in capex_entry
        or DecumulationKeys.QCD_OUTFLOW_P2 in capex_entry
    ):
        return (
            max(0.0, float(capex_entry.get(DecumulationKeys.QCD_OUTFLOW_P1, 0.0) or 0.0)),
            max(0.0, float(capex_entry.get(DecumulationKeys.QCD_OUTFLOW_P2, 0.0) or 0.0)),
        )
    if DecumulationKeys.QCD_OUTFLOW in capex_entry:
        return max(0.0, float(capex_entry.get(DecumulationKeys.QCD_OUTFLOW, 0.0) or 0.0)), 0.0
    event_items = capex_entry.get("event_items")
    if isinstance(event_items, list) and event_items:
        q1 = 0.0
        q2 = 0.0
        for ev in event_items:
            if not isinstance(ev, dict):
                continue
            if str(ev.get("funding_source") or "").strip().lower() == "qcd":
                amt = abs(float(ev.get("cost") or 0.0))
                if str(ev.get("owner") or "").strip().lower() == "person_2":
                    q2 += amt
                else:
                    q1 += amt
        return q1, q2
    return 0.0, 0.0


def require_profile_or_bucket_input(mapping: Dict[str, Any], key: str, label: str) -> Any:
    """Returns `mapping[key]`, raising `ValueError` when the input is missing or None."""
    if key not in mapping or mapping[key] is None:
        raise ValueError(
            f"Missing required {label} input '{key}'. Supply it explicitly; "
            "no silent default is applied."
        )
    return mapping[key]


def resolve_legacy_tax_rate(profile: Dict[str, Any]) -> float:
    """
    Single heir tax rate on Traditional balances: the user's `legacy_tax_rate` (decimal fraction
    in [0, 1]) when supplied, otherwise `DEFAULT_LEGACY_TAX_RATE` (0.24).
    """
    raw = profile.get(DecumulationKeys.LEGACY_TAX_RATE)
    if raw is None:
        return DEFAULT_LEGACY_TAX_RATE
    rate = float(raw)
    if not (0.0 <= rate <= 1.0):
        raise ValueError(
            f"legacy_tax_rate must be a decimal fraction in [0.0, 1.0]; got {rate}."
        )
    return rate


def compute_working_year_max_conversion(
    state: AccountState, *, age_1: int, age_2: Optional[int], has_partner: bool,
    p1_retired: bool, p2_retired: bool, real_return: float, profile: TaxPlanningProfile,
    p1_rmd_exempt_bal: Optional[float] = None, p2_rmd_exempt_bal: Optional[float] = None,
    p1_sepp_schedule: Optional[OwnerSeppSchedule] = None,
    p2_sepp_schedule: Optional[OwnerSeppSchedule] = None,
    p1_rmd_base_override: Optional[float] = None, p2_rmd_base_override: Optional[float] = None,
    p1_emp_rmd_base_override: Optional[float] = None,
    p2_emp_rmd_base_override: Optional[float] = None, planned_qcd_1: float = 0.0,
    planned_qcd_2: float = 0.0, p1_qcd_ytd: float = 0.0, p2_qcd_ytd: float = 0.0,
    p1_rmd_ytd: float = 0.0, p2_rmd_ytd: float = 0.0, p1_emp_rmd_ytd: Optional[float] = None,
    p2_emp_rmd_ytd: Optional[float] = None, p1_roth_converted_ytd: float = 0.0,
    p2_roth_converted_ytd: float = 0.0, p1_sepp_ytd: float = 0.0, p2_sepp_ytd: float = 0.0,
    apply_ytd_offsets: bool = False,
) -> Tuple[float, float]:
    """
    Returns `(total_convertible_trad, penalty_free_60plus_convertible_trad)` for a single
    pre-retirement or staggered-spouse working year after QCDs, RMDs, Rule 72(t) SEPP lock-ins,
    and active workplace `401(k)` in-service restrictions.
    """
    if state.trad_bal <= 1e-2:
        return 0.0, 0.0
    tc = _prepare_working_owner_rmd_sepp_context(
        state, age_1=age_1, age_2=age_2, has_partner=has_partner, p1_retired=p1_retired,
        p2_retired=p2_retired, real_return=real_return, profile=profile,
        p1_rmd_exempt_bal=p1_rmd_exempt_bal, p2_rmd_exempt_bal=p2_rmd_exempt_bal,
        p1_sepp_schedule=p1_sepp_schedule, p2_sepp_schedule=p2_sepp_schedule,
        p1_rmd_base_override=p1_rmd_base_override, p2_rmd_base_override=p2_rmd_base_override,
        p1_emp_rmd_base_override=p1_emp_rmd_base_override,
        p2_emp_rmd_base_override=p2_emp_rmd_base_override, planned_qcd_1=planned_qcd_1,
        planned_qcd_2=planned_qcd_2, p1_qcd_ytd=p1_qcd_ytd, p2_qcd_ytd=p2_qcd_ytd,
        p1_rmd_ytd=p1_rmd_ytd, p2_rmd_ytd=p2_rmd_ytd, p1_emp_rmd_ytd=p1_emp_rmd_ytd,
        p2_emp_rmd_ytd=p2_emp_rmd_ytd, p1_roth_converted_ytd=p1_roth_converted_ytd,
        p2_roth_converted_ytd=p2_roth_converted_ytd, p1_sepp_ytd=p1_sepp_ytd,
        p2_sepp_ytd=p2_sepp_ytd, apply_ytd_offsets=apply_ytd_offsets,
    )
    tot_cap = tc.conv_cap_1 + tc.conv_cap_2
    if tc.eff_partner:
        p60_cap = (tc.conv_cap_1 if tc.pen_age_1 >= ROTH_PENALTY_FREE_AGE else 0.0) + (
            tc.conv_cap_2 if tc.pen_age_2 >= ROTH_PENALTY_FREE_AGE else 0.0
        )
    elif has_partner and tc.orig_tot_t > 0.0:
        p60_cap = (tc.mfs_cap1 if tc.pen_age_1 >= ROTH_PENALTY_FREE_AGE else 0.0) + (
            tc.mfs_cap2 if tc.pen_a2_mfs >= ROTH_PENALTY_FREE_AGE else 0.0
        )
    else:
        p60_cap = tc.conv_cap_1 if tc.pen_age_1 >= ROTH_PENALTY_FREE_AGE else 0.0
    return tot_cap, p60_cap


def build_working_year_conversion_candidates(
    base_row: AnnualTrajectoryRow, *, max_conv: float, older_60p_cap: float, macro_conv: float,
    age_1: int, age_2: Optional[int], has_partner: bool, cal_year: int, earned_income: float,
    profile: TaxPlanningProfile, lookback_seniors_t2: int = 0, lookback_fs_t2: str = "Single",
) -> List[float]:
    """
    Constructs statutory working-year Roth conversion candidates spanning `0.0`, interpolated
    3D/4D macro conversion + local `$1,000` corridor, federal ordinary bracket ceilings,
    progressive state bracket knees, 2-year Medicare IRMAA lookback ceilings, `$0`-wage
    sabbatical ACA §36B FPL cliffs, `older_60p_cap`, and `max_conv`.
    """
    cap = max(0.0, float(max_conv))
    if cap <= 1e-2:
        return [0.0]

    clean_macro = min(cap, max(0.0, float(macro_conv)))
    cands: List[float] = [0.0, round(clean_macro, 2), round(cap, 2)]
    if 1.0 < older_60p_cap < cap - 1.0:
        cands.append(round(older_60p_cap, 2))

    raw_fs, eff_hh, stat_a, _by, _p1_a, p2_a = profile.survivor_status_at(int(age_1))
    fs = normalize_filing_status(raw_fs)
    n_sen = profile.num_seniors_at_age(int(age_1))
    std_ded = STANDARD_DEDUCTION[fs] + AGE_65_ADD_ON[fs] * n_sen
    active_st, _ = resolve_active_state_for_year(
        profile.state, profile.future_state, profile.future_state_year, int(cal_year)
    )

    has_ss = base_row.ss_income > 1.0
    for rate_b, lim_b in FEDERAL_INCOME_BRACKETS[fs]:
        if rate_b > 0.33 or lim_b == float("inf"):
            continue
        room_b = (std_ded + float(lim_b) - 25.0) - base_row.agi
        if 50.0 < room_b < cap:
            cands.append(round(room_b, 2))
            if has_ss:
                cands.append(round(room_b / 1.85, 2))
                cands.append(round(room_b / 1.50, 2))

    max_oa = max(
        int(stat_a),
        int(age_2) if (has_partner and profile.is_mfj and age_2 is not None and p2_a) else int(stat_a),
        SENIOR_AGE if n_sen > 0 else 0,
    )
    if (
        profile.flat_state_tax_rate_override is None
        and active_st not in NO_INCOME_TAX_STATES
        and active_st not in ("US", "WA")
        and not is_state_retirement_income_exempt(active_st, max_oa)
    ):
        st_rule = STATE_TAX_RULES.get(active_st)
        st_ded = st_rule.deduction_for(fs, n_sen) if st_rule is not None else 0.0
        for st_lim in get_state_bracket_knees(active_st, fs, min_rate_jump=0.01):
            room_st = (st_ded + float(st_lim) - 25.0) - base_row.agi
            if 50.0 < room_st < cap:
                cands.append(round(room_st, 2))

    if lookback_seniors_t2 > 0:
        lb_fs = normalize_filing_status(lookback_fs_t2)
        for idx_t, tlim in enumerate(IRMAA_TIERS.get(lb_fs, ())):
            tlim_val = float(tlim)
            if idx_t >= 3 or tlim_val == float("inf"):
                continue
            room_i = (tlim_val - 25.0) - base_row.agi
            if 50.0 < room_i < cap:
                cands.append(round(room_i, 2))
                if has_ss:
                    cands.append(round(room_i / 1.85, 2))

    num_aca = max(0, eff_hh - n_sen)
    if (
        earned_income <= 0.0
        and num_aca > 0
        and profile.per_person_aca_premium > 0.0
        and fs != FILING_STATUS_MARRIED_SEP
    ):
        fpl_100 = calculate_fpl(eff_hh, active_st)
        med_ratio = (
            MEDICAID_FPL_NON_EXPANSION
            if active_st in MEDICAID_NON_EXPANSION_STATES
            else MEDICAID_FPL_EXPANSION
        )
        for mult in (med_ratio + 0.02, 1.50, 2.00, 2.50, 3.00, 3.50, 3.999):
            room_aca = (fpl_100 * mult - 25.0) - base_row.aca_magi
            if 50.0 < room_aca < cap:
                cands.append(round(room_aca, 2))

    corr_lo = max(0.0, clean_macro - 20_000.0)
    corr_hi = min(cap, clean_macro + 20_000.0)
    n_corr = int(round((corr_hi - corr_lo) / 1_000.0))
    for i_c in range(max(0, n_corr) + 1):
        cands.append(round(min(cap, corr_lo + i_c * 1_000.0), 2))
    for frac in (0.10, 0.25, 0.50, 0.75):
        v_f = round(cap * frac, 2)
        if 100.0 < v_f < cap:
            cands.append(v_f)

    return sorted(set(v for v in cands if 0.0 <= v <= cap))


def _resample_3d_surface_onto_meshgrid(
    v_src: np.ndarray, gt_src: np.ndarray, gr_src: np.ndarray, gc_src: np.ndarray, q_t: np.ndarray,
    q_r: np.ndarray, q_c: np.ndarray, legacy_tax_rate: float, roth_heir_factor: float = 1.0,
    *, progressive_heir_tax: bool = True,
) -> np.ndarray:
    """
    Resamples an arbitrary monotonic 3D value surface `(gt_src, gr_src, gc_src, v_src)`
    onto `(q_t, q_r, q_c)` with linear ceiling extrapolation matching `trilinear_interpolate_3d`.
    """
    max_t_s = float(gt_src[-1])
    max_r_s = float(gr_src[-1])
    max_c_s = float(gc_src[-1])
    ex_t = np.maximum(0.0, q_t - max_t_s)
    ex_r = np.maximum(0.0, q_r - max_r_s)
    ex_c = np.maximum(0.0, q_c - max_c_s)
    tc = np.clip(q_t, float(gt_src[0]), max_t_s)
    rc = np.clip(q_r, float(gr_src[0]), max_r_s)
    cc = np.clip(q_c, float(gc_src[0]), max_c_s)

    it = np.clip(np.searchsorted(gt_src, tc, side="right") - 1, 0, len(gt_src) - 2)
    ir = np.clip(np.searchsorted(gr_src, rc, side="right") - 1, 0, len(gr_src) - 2)
    ic = np.clip(np.searchsorted(gc_src, cc, side="right") - 1, 0, len(gc_src) - 2)

    dt = np.maximum(1e-9, gt_src[it + 1] - gt_src[it])
    dr = np.maximum(1e-9, gr_src[ir + 1] - gr_src[ir])
    dc = np.maximum(1e-9, gc_src[ic + 1] - gc_src[ic])
    wt = (tc - gt_src[it]) / dt
    wr = (rc - gr_src[ir]) / dr
    wc = (cc - gc_src[ic]) / dc

    c00 = v_src[it, ir, ic] * (1.0 - wt) + v_src[it + 1, ir, ic] * wt
    c01 = v_src[it, ir, ic + 1] * (1.0 - wt) + v_src[it + 1, ir, ic + 1] * wt
    c10 = v_src[it, ir + 1, ic] * (1.0 - wt) + v_src[it + 1, ir + 1, ic] * wt
    c11 = v_src[it, ir + 1, ic + 1] * (1.0 - wt) + v_src[it + 1, ir + 1, ic + 1] * wt
    c0 = c00 * (1.0 - wr) + c10 * wr
    c1 = c01 * (1.0 - wr) + c11 * wr
    base_v = c0 * (1.0 - wc) + c1 * wc
    ceil_t_slope = 1.0 - (
        float(progressive_heir_marginal_tax_rate(max_t_s, legacy_tax_rate))
        if progressive_heir_tax
        else float(legacy_tax_rate)
    )
    return base_v + ex_t * ceil_t_slope + ex_r * float(roth_heir_factor) + ex_c


def _replay_working_window_stage2(
    *, init_work_state: AccountState, work_year_context: Sequence[Dict[str, Any]],
    work_profile: TaxPlanningProfile, has_partner: bool, enable_sepp: bool,
    enable_roth_conversions: bool, end_age_1: int, end_age_2: int, current_year: int,
    total_horizon: int, ret_offset: int, eff_working_real_return: float,
    retirement_real_return: float, dp_trad_tax_rate: float, dp_roth_factor: float,
    prior_2yr_magi: float, prior_1yr_magi: float,
    base_agi_history: Optional[Dict[int, float]] = None,
    net_spend_by_year: Optional[Dict[int, float]] = None,
    win_4d: Optional[BeneficiaryWindow4DResult] = None,
    expiring_ben_trad_ids: frozenset[int] = frozenset(),
    v_work_3d: Optional[Dict[int, np.ndarray]] = None,
    policy_conv_3d: Optional[Dict[int, np.ndarray]] = None,
    grid_t_w: Optional[np.ndarray] = None, grid_r_w: Optional[np.ndarray] = None,
    grid_c_w: Optional[np.ndarray] = None, v3d_anchor: Optional[np.ndarray] = None,
    v3d_ret_start: Optional[np.ndarray] = None, gt_3d: Optional[np.ndarray] = None,
    gr_3d: Optional[np.ndarray] = None, gc_3d: Optional[np.ndarray] = None,
    prior_t1_yr0: Optional[float] = None, prior_t2_yr0: Optional[float] = None,
    raw_yr0_emp_1: Optional[float] = None, raw_yr0_emp_2: Optional[float] = None,
    init_ben_rmd_bases: Optional[Tuple[Tuple[int, float], ...]] = None,
    yr0_p1_qcd_ytd: float = 0.0, yr0_p2_qcd_ytd: float = 0.0,
    yr0_p1_rmd_ytd: float = 0.0, yr0_p2_rmd_ytd: float = 0.0,
    yr0_p1_emp_rmd_ytd: Optional[float] = None, yr0_p2_emp_rmd_ytd: Optional[float] = None,
    yr0_p1_roth_conv_ytd: float = 0.0, yr0_p2_roth_conv_ytd: float = 0.0,
    yr0_p1_sepp_ytd: float = 0.0, yr0_p2_sepp_ytd: float = 0.0,
    yr0_realized_ord_ytd: float = 0.0, has_yr0_ytd: bool = False,
) -> Tuple[
    List[AnnualTrajectoryRow], AccountState, Dict[int, float],
    Optional[OwnerSeppSchedule], Optional[OwnerSeppSchedule], bool,
]:
    """
    Canonical Stage-2 exact forward replay shared by `solve_working_conversion_3d_window`
    and `replay_working_beneficiary_4d_window`, applying seam IRMAA baseline subtraction
    and pre-60 `B_5yr` 5-year runway drag across both 3D and 4D working solvers.
    """
    opt_w_state = init_work_state
    opt_w_rows: List[AnnualTrajectoryRow] = []
    opt_w_agi: Dict[int, float] = {
        int(current_year) - 2: float(prior_2yr_magi), int(current_year) - 1: float(prior_1yr_magi),
    }
    opt_ws1: Optional[OwnerSeppSchedule] = None
    opt_ws2: Optional[OwnerSeppSchedule] = None
    any_work_act = False
    r_w = float(eff_working_real_return)
    ret_start_yr = int(current_year) + int(ret_offset)
    n_ret_years = max(0, int(total_horizon) - int(ret_offset))
    has_ret_post = (
        v3d_anchor is not None
        or (
            v3d_ret_start is not None
            and gt_3d is not None
            and gr_3d is not None
            and gc_3d is not None
        )
    )

    for wctx in work_year_context:
        check_progress_cancelled()
        w_off = int(wctx["yr_off"])
        w_cal = int(wctx["cal_yr"])
        w_a1 = int(wctx["cur_a1"])
        w_a2 = wctx["cur_a2"]
        p1_ret_w = bool(wctx["p1_ret"])
        p2_ret_w = bool(wctx["p2_ret"])
        if (
            enable_sepp
            and (w_a1 <= end_age_1)
            and p1_ret_w
            and opt_ws1 is None
            and w_a1 < ROTH_PENALTY_FREE_AGE
        ):
            opt_ws1 = build_owner_sepp_schedule(
                opt_w_state.trad_primary_bal + (yr0_p1_sepp_ytd if w_off == 0 else 0.0), w_a1, True,
            )
        if (
            enable_sepp
            and has_partner
            and w_a2 is not None
            and (w_a2 <= end_age_2)
            and p2_ret_w
            and opt_ws2 is None
            and w_a2 < ROTH_PENALTY_FREE_AGE
        ):
            opt_ws2 = build_owner_sepp_schedule(
                opt_w_state.trad_younger_bal + (yr0_p2_sepp_ytd if w_off == 0 else 0.0), w_a2, True,
            )

        owner_cap_kw: Dict[str, Any] = {
            "age_1": w_a1, "age_2": w_a2, "has_partner": has_partner,
            "p1_retired": p1_ret_w, "p2_retired": p2_ret_w, "real_return": r_w, "profile": work_profile,
            "p1_rmd_exempt_bal": float(wctx["emp_bal_1"]), "p2_rmd_exempt_bal": float(wctx["emp_bal_2"]),
            "p1_sepp_schedule": opt_ws1, "p2_sepp_schedule": opt_ws2,
            "p1_rmd_base_override": (prior_t1_yr0 if w_off == 0 else None),
            "p2_rmd_base_override": (prior_t2_yr0 if w_off == 0 else None),
            "p1_emp_rmd_base_override": (raw_yr0_emp_1 if w_off == 0 else None),
            "p2_emp_rmd_base_override": (raw_yr0_emp_2 if (has_partner and w_off == 0) else None),
            "planned_qcd_1": float(wctx.get("qcd_1", 0.0)), "planned_qcd_2": float(wctx.get("qcd_2", 0.0)),
            "p1_qcd_ytd": (yr0_p1_qcd_ytd if w_off == 0 else 0.0),
            "p2_qcd_ytd": (yr0_p2_qcd_ytd if w_off == 0 else 0.0),
            "p1_rmd_ytd": (yr0_p1_rmd_ytd if w_off == 0 else 0.0),
            "p2_rmd_ytd": (yr0_p2_rmd_ytd if w_off == 0 else 0.0),
            "p1_emp_rmd_ytd": (yr0_p1_emp_rmd_ytd if w_off == 0 else None),
            "p2_emp_rmd_ytd": (yr0_p2_emp_rmd_ytd if (has_partner and w_off == 0) else None),
            "p1_roth_converted_ytd": (yr0_p1_roth_conv_ytd if w_off == 0 else 0.0),
            "p2_roth_converted_ytd": (yr0_p2_roth_conv_ytd if w_off == 0 else 0.0),
            "p1_sepp_ytd": (yr0_p1_sepp_ytd if w_off == 0 else 0.0),
            "p2_sepp_ytd": (yr0_p2_sepp_ytd if w_off == 0 else 0.0),
            "apply_ytd_offsets": (w_off == 0 and has_yr0_ytd),
        }
        step_common_kw: Dict[str, Any] = {
            "year": w_cal,
            **owner_cap_kw,
            "inc_1": float(wctx["earned_1_yr"]), "inc_2": float(wctx["earned_2_yr"]),
            "ss_income": float(wctx["ss_this_yr"]), "pension_income": float(wctx["pen_this_yr"]),
            "working_spend": float(wctx["working_spend"]), "capex_outflow": float(wctx["c_out"]),
            "windfall_inflow": float(wctx["c_win"]), "lookback_magi": opt_w_agi[w_cal - 2],
            "ben_rmd_base_overrides": (init_ben_rmd_bases if w_off == 0 else None),
            "auto_trad_contrib": float(wctx["auto_trad_yr"]),
            "auto_roth_hsa_contrib": float(wctx["auto_roth_yr"]),
            "p1_trad_contrib": float(wctx["p1_trad_yr"]), "p2_trad_contrib": float(wctx["p2_trad_yr"]),
            "planned_cc_paydown": float(wctx.get("cc_paydown", 0.0)),
            "ending_liability_bal": float(wctx.get("end_liab", 0.0)),
            "realized_ordinary_income_ytd": (yr0_realized_ord_ytd if w_off == 0 else 0.0),
        }
        base_w_state, base_w_row = execute_pre_retirement_working_step(
            opt_w_state, planned_ben_trad_withdrawal=0.0, planned_conversion=0.0, **step_common_kw,
        )
        max_conv_w, older_60p_cap_w = (
            compute_working_year_max_conversion(opt_w_state, **owner_cap_kw)
            if enable_roth_conversions else (0.0, 0.0)
        )

        w_fs_c, _hh_p, stat_a_p, _by_p, p1_a_p, p2_a_p = work_profile.survivor_status_at(w_a1)
        w_lb_sen2 = (
            work_profile.num_seniors_at_age(w_a1 + 2) if (w_off + 2) < total_horizon else 0
        )
        w_lb_fs2 = (
            work_profile.survivor_status_at(w_a1 + 2)[0]
            if (w_off + 2) < total_horizon
            else w_fs_c
        )
        earned_yr = (
            (max(0.0, float(wctx["earned_1_yr"])) if not p1_ret_w else 0.0)
            + (
                max(0.0, float(wctx["earned_2_yr"]))
                if (has_partner and work_profile.is_mfj and not p2_ret_w)
                else 0.0
            )
        )

        action_pairs: List[Tuple[float, float]] = []
        if win_4d is not None:
            rem_exp_w = sum(
                bf.end_bal
                for bf in base_w_row.beneficiary_flows
                if bf.account_id in expiring_ben_trad_ids and not bf.is_final_year
            )
            in_4d_yr = w_cal in win_4d.v_4d_tables
            if not base_w_row.depleted and (
                (in_4d_yr and (rem_exp_w > 1e-2 or max_conv_w > 1e-2))
                or (not in_4d_yr and max_conv_w > 1e-2)
            ):
                cur_exp_w = sum(
                    bal for aid, bal in opt_w_state.beneficiary_balances if aid in expiring_ben_trad_ids
                )
                w_bv_cands = [0.0]
                if in_4d_yr and rem_exp_w > 1e-2:
                    macro_bv_w = max(
                        0.0,
                        min(
                            rem_exp_w,
                            quadrilinear_interpolate_4d(
                                win_4d.grid_t, win_4d.grid_r, win_4d.grid_c, win_4d.grid_b,
                                win_4d.policy_ben_vol_tables[w_cal], opt_w_state.trad_bal,
                                opt_w_state.roth_bal + opt_w_state.hsa_bal, opt_w_state.taxable_bal,
                                cur_exp_w,
                            ),
                        ),
                    )
                    yrs_left_w = max(1, win_4d.max_ben_final_year - w_cal + 1)
                    w_bv_cands.extend(
                        [
                            round(macro_bv_w, 2), round(rem_exp_w, 2),
                            round(rem_exp_w / yrs_left_w, 2), round(rem_exp_w * 0.25, 2),
                            round(rem_exp_w * 0.50, 2), round(rem_exp_w * 0.75, 2),
                        ]
                    )
                    w_sded = (
                        STANDARD_DEDUCTION[w_fs_c]
                        + AGE_65_ADD_ON[w_fs_c] * work_profile.num_seniors_at_age(w_a1)
                    )
                    for rate_b, lim_b in FEDERAL_INCOME_BRACKETS[w_fs_c]:
                        if rate_b > 0.33 or lim_b == float("inf"):
                            continue
                        room_b = (w_sded + lim_b - 50.0) - base_w_row.agi
                        if 100.0 < room_b < rem_exp_w:
                            w_bv_cands.append(round(room_b, 2))
                    if w_lb_sen2 > 0:
                        for idx_t, tlim in enumerate(IRMAA_TIERS.get(w_lb_fs2, ())):
                            tlim_val = float(tlim)
                            if idx_t >= 3 or tlim_val == float("inf"):
                                continue
                            room_i = (tlim_val - 50.0) - base_w_row.agi
                            if 100.0 < room_i < rem_exp_w:
                                w_bv_cands.append(round(room_i, 2))

                w_conv_cands_4d = [0.0]
                if max_conv_w > 1e-2:
                    macro_c_4d = (
                        quadrilinear_interpolate_4d(
                            win_4d.grid_t, win_4d.grid_r, win_4d.grid_c, win_4d.grid_b,
                            win_4d.policy_conv_tables[w_cal], opt_w_state.trad_bal,
                            opt_w_state.roth_bal + opt_w_state.hsa_bal, opt_w_state.taxable_bal,
                            cur_exp_w,
                        )
                        if in_4d_yr
                        else 0.0
                    )
                    w_conv_cands_4d = build_working_year_conversion_candidates(
                        base_w_row, max_conv=max_conv_w, older_60p_cap=older_60p_cap_w,
                        macro_conv=macro_c_4d, age_1=w_a1, age_2=w_a2, has_partner=has_partner,
                        cal_year=w_cal, earned_income=earned_yr, profile=work_profile,
                        lookback_seniors_t2=w_lb_sen2, lookback_fs_t2=w_lb_fs2,
                    )
                    if len(w_bv_cands) > 1 and len(w_conv_cands_4d) > 8:
                        w_conv_cands_4d = sorted(
                            set(
                                [
                                    0.0, round(min(max_conv_w, max(0.0, macro_c_4d)), 2),
                                    round(max_conv_w, 2),
                                ]
                                + [c for c in w_conv_cands_4d if c % 1_000.0 != 0.0]
                            )
                        )
                action_pairs = [(bv_c, 0.0) for bv_c in sorted(set(w_bv_cands))]
                if max_conv_w > 1e-2:
                    for cv_c in w_conv_cands_4d:
                        if cv_c > 1e-4:
                            action_pairs.append((0.0, cv_c))
                            if rem_exp_w > 1e-2:
                                action_pairs.append((round(rem_exp_w, 2), cv_c))
        elif (
            max_conv_w > 1e-2
            and not base_w_row.depleted
            and policy_conv_3d is not None
            and w_cal in policy_conv_3d
            and grid_t_w is not None
            and grid_r_w is not None
            and grid_c_w is not None
        ):
            macro_conv_w = max(
                0.0,
                min(
                    max_conv_w,
                    trilinear_interpolate_3d(
                        grid_t_w, grid_r_w, grid_c_w, policy_conv_3d[w_cal], opt_w_state.trad_bal,
                        opt_w_state.roth_bal + opt_w_state.hsa_bal, opt_w_state.taxable_bal,
                    ),
                ),
            )
            w_conv_cands = build_working_year_conversion_candidates(
                base_w_row, max_conv=max_conv_w, older_60p_cap=older_60p_cap_w,
                macro_conv=macro_conv_w, age_1=w_a1, age_2=w_a2, has_partner=has_partner,
                cal_year=w_cal, earned_income=earned_yr, profile=work_profile,
                lookback_seniors_t2=w_lb_sen2, lookback_fs_t2=w_lb_fs2,
            )
            action_pairs = [(0.0, c_cand) for c_cand in w_conv_cands]

        if action_pairs:
            r1_w = r_w if (w_off + 1) < ret_offset else float(retirement_real_return)
            r2_w = r_w if (w_off + 2) < ret_offset else float(retirement_real_return)
            disc2_w = max(1e-6, (1.0 + r1_w) * (1.0 + r2_w))
            seam_emb_w = 0.0
            if (
                has_ret_post
                and base_agi_history is not None
                and w_lb_sen2 > 0
                and (w_cal + 2) in (ret_start_yr, ret_start_yr + 1)
                and ((w_cal + 2 - ret_start_yr) < n_ret_years)
            ):
                seam_emb_w, _ = get_irmaa_tier_cost(
                    float(base_agi_history.get(w_cal, 0.0)), w_lb_fs2, w_lb_sen2
                )

            eff_p_p = bool(has_partner and work_profile.is_mfj and w_a2 is not None)
            is_surv_p = bool(work_profile.is_mfj and (p1_a_p != p2_a_p))
            max_pen_a_w = (
                max(int(stat_a_p), int(w_a2))
                if (eff_p_p and not is_surv_p and w_a2 is not None)
                else int(stat_a_p)
            )
            b_5yr_w = 0.0
            if net_spend_by_year is not None and max_pen_a_w < ROTH_PENALTY_FREE_AGE:
                hor_5w = min(5, ROTH_PENALTY_FREE_AGE - max_pen_a_w) - 1
                for off_5w in range(1, max(0, hor_5w) + 1):
                    b_5yr_w += max(0.0, float(net_spend_by_year.get(w_cal + off_5w, 0.0)))

            best_w_sc = -float("inf")
            best_w_st = base_w_state
            best_w_rw = base_w_row

            for bv_c, cv_c in sorted(set(action_pairs)):
                if bv_c <= 1e-4 and cv_c <= 1e-4:
                    c_st, c_rw = base_w_state, base_w_row
                else:
                    c_st, c_rw = execute_pre_retirement_working_step(
                        opt_w_state, planned_ben_trad_withdrawal=bv_c, planned_conversion=cv_c,
                        **step_common_kw,
                    )
                if c_rw.depleted:
                    continue
                pv_drag_w = 0.0
                if w_lb_sen2 > 0:
                    ic2_w, _ = get_irmaa_tier_cost(c_rw.agi, w_lb_fs2, w_lb_sen2)
                    pv_drag_w += (ic2_w - seam_emb_w) / disc2_w
                u60_c_actual = max(0.0, c_rw.actual_conversion - older_60p_cap_w)
                if u60_c_actual > 1e-2 and b_5yr_w > 1e-6:
                    has_tr_rb = c_st.roth_contrib_basis is not None or bool(
                        c_st.unseasoned_conversions
                    )
                    avail_seas_r = (
                        (
                            max(0.0, float(c_st.roth_contrib_basis or 0.0))
                            + sum(
                                float(ca)
                                for cy, ca in c_st.unseasoned_conversions
                                if (w_cal - int(cy)) >= 5
                            )
                        )
                        if has_tr_rb
                        else c_st.roth_bal
                    )
                    pv_drag_w += 0.10 * min(
                        u60_c_actual, max(0.0, b_5yr_w - (c_st.taxable_bal + avail_seas_r)),
                    )

                if pv_drag_w >= 0.0:
                    et_w, er_w, ec_w, iunf_w = deduct_deferred_irmaa_pv_scalar(
                        c_st.trad_bal, c_st.roth_bal + c_st.hsa_bal, c_st.taxable_bal, pv_drag_w,
                        dp_trad_tax_rate,
                    )
                else:
                    et_w = c_st.trad_bal
                    er_w = c_st.roth_bal + c_st.hsa_bal
                    ec_w = c_st.taxable_bal - pv_drag_w
                    iunf_w = 0.0

                if win_4d is not None and (w_cal + 1) in win_4d.v_4d_tables:
                    nxt_exp_w = sum(
                        bf.end_bal for bf in c_rw.beneficiary_flows if bf.account_id in expiring_ben_trad_ids
                    )
                    base_cont_v = quadrilinear_interpolate_4d(
                        win_4d.grid_t, win_4d.grid_r, win_4d.grid_c, win_4d.grid_b,
                        win_4d.v_4d_tables[w_cal + 1], et_w, er_w, ec_w, nxt_exp_w,
                    )
                elif win_4d is not None and v3d_anchor is not None:
                    base_cont_v = trilinear_interpolate_3d(
                        win_4d.grid_t, win_4d.grid_r, win_4d.grid_c, win_4d.v_post_3d,
                        et_w, er_w, ec_w,
                    )
                elif (
                    win_4d is None and v_work_3d is not None and (w_cal + 1) in v_work_3d
                    and grid_t_w is not None and grid_r_w is not None and grid_c_w is not None
                ):
                    base_cont_v = trilinear_interpolate_3d(
                        grid_t_w, grid_r_w, grid_c_w, v_work_3d[w_cal + 1],
                        et_w, er_w, ec_w,
                    )
                elif v3d_ret_start is not None and gt_3d is not None and gr_3d is not None and gc_3d is not None:
                    base_cont_v = trilinear_interpolate_3d(
                        gt_3d, gr_3d, gc_3d, v3d_ret_start, et_w, er_w, ec_w,
                    )
                else:
                    is_self_w = work_profile.optimization_goal == OPTIMIZATION_GOAL_SELF
                    base_cont_v = float(
                        terminal_after_tax_value(
                            et_w + c_st.ben_trad_bal, er_w + c_st.ben_roth_bal, ec_w,
                            dp_trad_tax_rate, dp_roth_factor,
                            is_mfj=has_partner and work_profile.is_mfj,
                            progressive_heir_tax=(not is_self_w),
                            include_estate_tax=(False if is_self_w else None),
                        )
                    )
                sc_w = base_cont_v - 2.0 * iunf_w

                if sc_w > best_w_sc + 1e-6:
                    best_w_sc = sc_w
                    best_w_st = c_st
                    best_w_rw = c_rw

            if best_w_rw.ben_voluntary_draw > 1e-2 or best_w_rw.actual_conversion > 1e-2:
                any_work_act = True
            opt_w_state = best_w_st
            opt_w_row = best_w_rw
        else:
            opt_w_state = base_w_state
            opt_w_row = base_w_row

        opt_ws1, opt_ws2 = advance_owner_sepp_schedules(
            opt_ws1, opt_ws2, opt_w_row, work_profile,
            primary_rmd_exempt_bal=float(wctx["emp_bal_1"]),
            younger_rmd_exempt_bal=float(wctx["emp_bal_2"]),
            primary_rmd_base_override=(prior_t1_yr0 if w_off == 0 else None),
            younger_rmd_base_override=(prior_t2_yr0 if w_off == 0 else None),
            primary_emp_rmd_base_override=(raw_yr0_emp_1 if w_off == 0 else None),
            younger_emp_rmd_base_override=(raw_yr0_emp_2 if (has_partner and w_off == 0) else None),
            primary_qcd_ytd=(yr0_p1_qcd_ytd if w_off == 0 else 0.0),
            younger_qcd_ytd=(yr0_p2_qcd_ytd if w_off == 0 else 0.0),
            primary_rmd_ytd=(yr0_p1_rmd_ytd if w_off == 0 else 0.0),
            younger_rmd_ytd=(yr0_p2_rmd_ytd if w_off == 0 else 0.0),
            primary_emp_rmd_ytd=(yr0_p1_emp_rmd_ytd if w_off == 0 else None),
            younger_emp_rmd_ytd=(yr0_p2_emp_rmd_ytd if (has_partner and w_off == 0) else None),
            primary_roth_converted_ytd=(yr0_p1_roth_conv_ytd if w_off == 0 else 0.0),
            younger_roth_converted_ytd=(yr0_p2_roth_conv_ytd if w_off == 0 else 0.0),
            primary_sepp_ytd=(yr0_p1_sepp_ytd if w_off == 0 else 0.0),
            younger_sepp_ytd=(yr0_p2_sepp_ytd if w_off == 0 else 0.0),
            apply_ytd_offsets=(w_off == 0 and has_yr0_ytd),
        )
        opt_w_agi[w_cal] = opt_w_row.agi
        opt_w_rows.append(opt_w_row)

    return opt_w_rows, opt_w_state, opt_w_agi, opt_ws1, opt_ws2, any_work_act


def solve_working_conversion_3d_window(
    *, init_work_state: AccountState, work_year_context: Sequence[Dict[str, Any]],
    work_profile: TaxPlanningProfile, has_partner: bool, enable_sepp: bool,
    end_age_1: int, end_age_2: int, current_year: int, total_horizon: int, ret_offset: int,
    eff_working_real_return: float, retirement_real_return: float, dp_trad_tax_rate: float,
    dp_roth_factor: float, prior_2yr_magi: float, prior_1yr_magi: float,
    base_agi_history: Dict[int, float], net_spend_by_year: Dict[int, float],
    dp_precision: str = DP_PRECISION_STANDARD, v_3d_post: Optional[np.ndarray] = None,
    grid_t_3d: Optional[np.ndarray] = None, grid_r_3d: Optional[np.ndarray] = None,
    grid_c_3d: Optional[np.ndarray] = None, prior_t1_yr0: Optional[float] = None,
    prior_t2_yr0: Optional[float] = None, raw_yr0_emp_1: Optional[float] = None,
    raw_yr0_emp_2: Optional[float] = None,
    init_ben_rmd_bases: Optional[Tuple[Tuple[int, float], ...]] = None,
    yr0_p1_qcd_ytd: float = 0.0, yr0_p2_qcd_ytd: float = 0.0,
    yr0_p1_rmd_ytd: float = 0.0, yr0_p2_rmd_ytd: float = 0.0,
    yr0_p1_emp_rmd_ytd: Optional[float] = None, yr0_p2_emp_rmd_ytd: Optional[float] = None,
    yr0_p1_roth_conv_ytd: float = 0.0, yr0_p2_roth_conv_ytd: float = 0.0,
    yr0_p1_sepp_ytd: float = 0.0, yr0_p2_sepp_ytd: float = 0.0,
    yr0_realized_ord_ytd: float = 0.0, has_yr0_ytd: bool = False,
) -> Tuple[
    List[AnnualTrajectoryRow], AccountState, Dict[int, float],
    Optional[OwnerSeppSchedule], Optional[OwnerSeppSchedule], bool,
]:
    """
    Solves a vectorized 3D Bellman backward-induction window across pre-retirement /
    staggered-spouse working years `0 .. ret_offset - 1` anchored onto `v_3d_post`
    (`V_3D[sim_ret_age]` when `n_ret_years > 0`, or `terminal_after_tax_value` otherwise),
    followed by exact forward replay via `_replay_working_window_stage2`.
    """
    n_work = len(work_year_context)
    n_ret_years = max(0, int(total_horizon) - int(ret_offset))
    is_high = bool(
        n_ret_years <= 0 and normalize_dp_precision(dp_precision, strict=False) == DP_PRECISION_HIGH
    )

    comp_w = (1.0 + max(0.04, float(eff_working_real_return))) ** max(1, n_work)
    tot_work_trad_c = sum(max(0.0, float(wc["auto_trad_yr"])) for wc in work_year_context)
    tot_work_roth_c = sum(max(0.0, float(wc["auto_roth_yr"])) for wc in work_year_context)
    init_t = max(0.0, init_work_state.trad_bal)
    init_r = max(0.0, init_work_state.roth_bal + init_work_state.hsa_bal)
    init_c = max(0.0, init_work_state.taxable_bal)
    sim_c_env = init_c
    peak_c_env = init_c
    r_env_pos = max(0.0, float(eff_working_real_return))
    for wc in work_year_context:
        yr_surp = max(
            0.0,
            float(wc["earned_1_yr"])
            + float(wc["earned_2_yr"])
            + float(wc["ss_this_yr"])
            + float(wc["pen_this_yr"])
            + float(wc["c_win"])
            - float(wc["working_spend"])
            - float(wc["c_out"]),
        )
        sim_c_env = sim_c_env * (1.0 + r_env_pos) + yr_surp
        peak_c_env = max(peak_c_env, sim_c_env)

    max_t_w = quantize_dp_ceiling(max(50_000.0, (init_t + tot_work_trad_c) * comp_w * 1.15))
    max_r_w = quantize_dp_ceiling(
        max(50_000.0, (init_r + init_t + tot_work_trad_c + tot_work_roth_c) * comp_w * 1.15)
    )
    max_c_w = quantize_dp_ceiling(max(50_000.0, peak_c_env * 1.15))
    if grid_t_3d is not None:
        max_t_w = min(max(max_t_w, init_t * 1.15), float(grid_t_3d[-1]))
    if grid_r_3d is not None:
        max_r_w = min(max(max_r_w, (init_r + init_t) * 1.05), float(grid_r_3d[-1]))
    if grid_c_3d is not None:
        max_c_w = min(max(max_c_w, init_c * 1.15), float(grid_c_3d[-1]))

    n_t_w = 29 if is_high else 19
    n_r_w = 29 if is_high else 19
    n_c_w = 21 if is_high else 14
    grid_t_w = np.linspace(0.0, max_t_w, n_t_w, dtype=np.float64)
    grid_r_w = np.linspace(0.0, max_r_w, n_r_w, dtype=np.float64)
    grid_c_w = np.linspace(0.0, max_c_w, n_c_w, dtype=np.float64)
    step_t_w = float(grid_t_w[1] - grid_t_w[0])
    step_r_w = float(grid_r_w[1] - grid_r_w[0])
    step_c_w = float(grid_c_w[1] - grid_c_w[0])

    T3, R3, C3 = np.meshgrid(grid_t_w, grid_r_w, grid_c_w, indexing="ij")
    has_post_surface = (
        v_3d_post is not None
        and grid_t_3d is not None
        and grid_r_3d is not None
        and grid_c_3d is not None
    )
    is_self_w3 = work_profile.optimization_goal == OPTIMIZATION_GOAL_SELF
    if has_post_surface:
        assert (
            v_3d_post is not None
            and grid_t_3d is not None
            and grid_r_3d is not None
            and grid_c_3d is not None
        )
        v_next_w = _resample_3d_surface_onto_meshgrid(
            v_3d_post, grid_t_3d, grid_r_3d, grid_c_3d, T3, R3, C3, dp_trad_tax_rate,
            dp_roth_factor, progressive_heir_tax=(not is_self_w3),
        )
    else:
        v_next_w = np.asarray(
            terminal_after_tax_value(
                T3, R3, C3, dp_trad_tax_rate, dp_roth_factor, is_mfj=work_profile.is_mfj,
                progressive_heir_tax=(not is_self_w3),
                include_estate_tax=(False if is_self_w3 else None),
            ),
            dtype=np.float64,
        )

    base_basis_ratio_w = (
        min(1.0, max(0.0, init_work_state.taxable_basis / init_c)) if init_c > 0.0 else 1.0
    )
    eff_leg_net = max(0.25, 1.0 - max(0.0, min(0.75, float(dp_trad_tax_rate))))
    use_sleeve_w = work_profile.uses_sleeve_asset_location
    r_w = float(eff_working_real_return)
    ret_start_yr = int(current_year) + int(ret_offset)

    v_work_3d: Dict[int, np.ndarray] = {}
    policy_conv_3d: Dict[int, np.ndarray] = {}

    for idx_k in range(n_work - 1, -1, -1):
        check_progress_cancelled()
        wctx = work_year_context[idx_k]
        w_off = int(wctx["yr_off"])
        cal_yr = int(wctx["cal_yr"])
        cur_a1 = int(wctx["cur_a1"])
        raw_a2 = wctx["cur_a2"]
        p1_ret = bool(wctx["p1_ret"])
        p2_ret = bool(wctx["p2_ret"])

        fs_k, hh_k, stat_age_k, _by_k, p1_a_k, p2_a_k = work_profile.survivor_status_at(cur_a1)
        fs_norm_k = normalize_filing_status(fs_k)
        eff_partner_k = bool(has_partner and work_profile.is_mfj and raw_a2 is not None)
        cur_a2 = int(raw_a2) if eff_partner_k and raw_a2 is not None else cur_a1
        is_surv_k = bool(work_profile.is_mfj and (p1_a_k != p2_a_k))
        eval_age_k = stat_age_k if is_surv_k else cur_a1
        n_sen_k = work_profile.num_seniors_at_age(cur_a1)
        yr_sched_a_k = work_profile.schedule_a_for_year(cal_yr)

        earned_1_k = max(0.0, float(wctx["earned_1_yr"])) if (p1_a_k and not p1_ret) else 0.0
        earned_2_k = (
            max(0.0, float(wctx["earned_2_yr"]))
            if (eff_partner_k and p2_a_k and not p2_ret)
            else 0.0
        )
        earned_k = earned_1_k + earned_2_k
        gross_wages_k = (earned_k / 0.75) if earned_k > 0.0 else 0.0
        ss_k = max(0.0, float(wctx["ss_this_yr"]))
        pen_k = max(0.0, float(wctx["pen_this_yr"]))
        c_out_k = max(0.0, float(wctx["c_out"]))
        c_win_k = max(0.0, float(wctx["c_win"]))
        cc_pay_k = max(0.0, float(wctx.get("cc_paydown", 0.0)))
        spend_k = max(0.0, float(wctx["working_spend"])) + c_out_k + cc_pay_k

        if use_sleeve_w:
            loc_k = allocate_household_sleeves_across_buckets(
                trad_bal=T3, roth_bal=R3, taxable_bal=C3, r_portfolio=r_w,
                w_stock=work_profile.w_stock, w_bond=work_profile.w_bond,
                w_cash=work_profile.w_cash, r_bond=work_profile.r_bond, r_cash=work_profile.r_cash,
                y_bond=work_profile.y_bond if work_profile.y_bond is not None else 0.0,
                y_cash=work_profile.y_cash if work_profile.y_cash is not None else 0.0,
                y_stock_div=work_profile.y_stock_div, mode=work_profile.asset_location_mode,
            )
            t_grown = np.maximum(0.0, loc_k.trad_grown)
            r_grown = np.maximum(0.0, loc_k.roth_grown)
            c_grown = np.maximum(0.0, loc_k.taxable_grown) + c_win_k
            eff_r_trad_k = loc_k.r_trad_eff
            if work_profile.y_bond is not None or work_profile.y_cash is not None:
                tax_int = np.maximum(0.0, loc_k.taxable_ordinary_interest)
            else:
                y_rate_w = work_profile.effective_taxable_interest_yield_rate(r_w)
                tax_int = np.maximum(0.0, C3 * y_rate_w) if y_rate_w > 0.0 else np.zeros_like(C3)
            qual_div_k: np.ndarray | float = np.maximum(0.0, loc_k.taxable_qualified_dividends)
        else:
            t_grown = np.maximum(0.0, T3 * (1.0 + r_w))
            r_grown = np.maximum(0.0, R3 * (1.0 + r_w))
            c_grown = np.maximum(0.0, C3 * (1.0 + r_w)) + c_win_k
            eff_r_trad_k = r_w
            y_rate_w = work_profile.effective_taxable_interest_yield_rate(r_w)
            tax_int = np.maximum(0.0, C3 * y_rate_w) if y_rate_w > 0.0 else np.zeros_like(C3)
            qual_div_k = 0.0

        c_basis_k = C3 * base_basis_ratio_w + tax_int + qual_div_k + c_win_k
        gf_k = np.where(
            c_grown > 1e-9, np.clip(1.0 - c_basis_k / np.maximum(c_grown, 1e-9), 0.0, 1.0), 0.0,
        )

        yng_sh_k = (
            max(0.0, min(1.0, float(work_profile.younger_spouse_trad_share)))
            if work_profile.is_mfj
            else 0.0
        )
        T1_k = T3 * (1.0 - yng_sh_k) if work_profile.is_mfj else T3
        T2_k = T3 * yng_sh_k if work_profile.is_mfj else np.zeros_like(T3)
        t1_g_k = t_grown * (1.0 - yng_sh_k) if work_profile.is_mfj else t_grown
        t2_g_k = t_grown * yng_sh_k if work_profile.is_mfj else np.zeros_like(T3)
        emp1_k = float(wctx["emp_bal_1"])
        emp2_k = float(wctx["emp_bal_2"])

        _aq1, _aq2, qcd_fb_k, rmd1_k, rmd2_k, t1_ar_k, t2_ar_k = compute_personal_qcd_and_rmd_step(
            t_primary_grown=t1_g_k, t_younger_grown=t2_g_k, eff_start_prim=T1_k, eff_start_yng=T2_k,
            age=cur_a1, spouse_age=(cur_a2 if eff_partner_k else None), profile=work_profile,
            planned_qcd_primary=float(wctx.get("qcd_1", 0.0)),
            planned_qcd_younger=float(wctx.get("qcd_2", 0.0)),
            primary_qcd_ytd=(yr0_p1_qcd_ytd if w_off == 0 else 0.0),
            younger_qcd_ytd=(yr0_p2_qcd_ytd if w_off == 0 else 0.0),
            primary_rmd_ytd=(yr0_p1_rmd_ytd if w_off == 0 else 0.0),
            younger_rmd_ytd=(yr0_p2_rmd_ytd if w_off == 0 else 0.0),
            primary_emp_rmd_ytd=(yr0_p1_emp_rmd_ytd if w_off == 0 else None),
            younger_emp_rmd_ytd=(yr0_p2_emp_rmd_ytd if (has_partner and w_off == 0) else None),
            primary_roth_converted_ytd=(yr0_p1_roth_conv_ytd if w_off == 0 else 0.0),
            younger_roth_converted_ytd=(yr0_p2_roth_conv_ytd if w_off == 0 else 0.0),
            primary_sepp_ytd=(yr0_p1_sepp_ytd if w_off == 0 else 0.0),
            younger_sepp_ytd=(yr0_p2_sepp_ytd if w_off == 0 else 0.0),
            primary_rmd_exempt_bal=emp1_k, younger_rmd_exempt_bal=emp2_k,
            primary_rmd_base_override=(prior_t1_yr0 if w_off == 0 else None),
            younger_rmd_base_override=(prior_t2_yr0 if w_off == 0 else None),
            primary_emp_rmd_base_override=(raw_yr0_emp_1 if w_off == 0 else None),
            younger_emp_rmd_base_override=(raw_yr0_emp_2 if (has_partner and w_off == 0) else None),
            apply_ytd_offsets=(w_off == 0 and has_yr0_ytd),
        )
        pers_rmd_k = rmd1_k + rmd2_k
        t_after_rmd_k = t1_ar_k + t2_ar_k

        if earned_k > 0.0:
            w_fed_k, w_st_k = _compute_working_wage_taxes(
                gross_wages_k, work_profile, fs_k, n_sen_k, eval_age_k, cal_yr, yr_sched_a_k
            )
            wage_withheld_k = w_fed_k + w_st_k
            pre_tax_c_k = max(0.0, float(wctx["auto_trad_yr"]))
            roth_c_k = max(0.0, float(wctx["auto_roth_yr"]))
        else:
            wage_withheld_k = pre_tax_c_k = roth_c_k = 0.0

        ord_ytd_k = max(0.0, float(yr0_realized_ord_ytd)) if w_off == 0 else 0.0
        base_ord_k = gross_wages_k + pen_k + pers_rmd_k + ord_ytd_k + tax_int
        cash_in_base_k = earned_k + pen_k + ss_k + pers_rmd_k
        eff_spend_k = spend_k + qcd_fb_k
        cash_need_k = np.maximum(0.0, eff_spend_k - cash_in_base_k)
        excess_cash_k = np.maximum(0.0, cash_in_base_k - eff_spend_k)

        w_c_k = np.minimum(c_grown, cash_need_k)
        rem_need_k = cash_need_k - w_c_k
        c_after_spend_k = c_grown - w_c_k
        ltcg_k = w_c_k * gf_k + qual_div_k

        w_r_k = np.minimum(r_grown, rem_need_k)
        rem_need_k = rem_need_k - w_r_k
        r_after_spend_k = r_grown - w_r_k

        w_t_k = np.minimum(t_after_rmd_k, rem_need_k)
        rem_need_k = rem_need_k - w_t_k
        t_after_spend_k = t_after_rmd_k - w_t_k

        raw_emp_restrict = max(0.0, emp1_k + emp2_k)
        if raw_emp_restrict > 0.0:
            emp_grown_restrict = np.minimum(
                t_after_spend_k, np.maximum(0.0, raw_emp_restrict * (1.0 + eff_r_trad_k)),
            )
            conv_cap_3d = np.maximum(0.0, t_after_spend_k - emp_grown_restrict)
        else:
            conv_cap_3d = t_after_spend_k
        conv_cap_3d = np.where((w_r_k + w_t_k) > 1e-2, 0.0, conv_cap_3d)

        std_ded_k = STANDARD_DEDUCTION[fs_norm_k] + AGE_65_ADD_ON[fs_norm_k] * n_sen_k
        active_st_k, _ = resolve_active_state_for_year(
            work_profile.state, work_profile.future_state, work_profile.future_state_year, cal_yr,
        )
        ord_targets_k: List[Optional[float]] = [None]
        num_aca_k = max(0, hh_k - n_sen_k)
        mkt_prem_k = 0.0 if earned_k > 0.0 else work_profile.per_person_aca_premium
        if num_aca_k > 0 and mkt_prem_k > 0.0 and fs_norm_k != FILING_STATUS_MARRIED_SEP:
            fpl_k = calculate_fpl(hh_k, active_st_k)
            med_r_k = (
                MEDICAID_FPL_NON_EXPANSION
                if active_st_k in MEDICAID_NON_EXPANSION_STATES
                else MEDICAID_FPL_EXPANSION
            )
            for mult_k in (med_r_k + 0.02, 1.50, 2.00, 2.50, 3.00, 3.50, 3.999):
                ord_targets_k.append(max(0.0, fpl_k * mult_k - 50.0 - ss_k))
        for rate_b, lim_b in FEDERAL_INCOME_BRACKETS[fs_norm_k]:
            if rate_b > 0.33 or lim_b == float("inf"):
                continue
            ord_targets_k.append(max(0.0, std_ded_k + float(lim_b) - 50.0 - 0.85 * ss_k))

        max_oa_k = max(
            int(stat_age_k), int(cur_a2) if eff_partner_k else int(stat_age_k),
            SENIOR_AGE if n_sen_k > 0 else 0,
        )
        if (
            work_profile.flat_state_tax_rate_override is None
            and active_st_k not in NO_INCOME_TAX_STATES
            and active_st_k not in ("US", "WA")
            and not is_state_retirement_income_exempt(active_st_k, max_oa_k)
        ):
            st_rule_k = STATE_TAX_RULES.get(active_st_k)
            st_ded_k = st_rule_k.deduction_for(fs_norm_k, n_sen_k) if st_rule_k is not None else 0.0
            for st_lim_k in get_state_bracket_knees(active_st_k, fs_norm_k, min_rate_jump=0.015):
                ord_targets_k.append(max(0.0, st_ded_k + float(st_lim_k) - 50.0 - 0.85 * ss_k))

        lb_sen2_k = (
            work_profile.num_seniors_at_age(cur_a1 + 2) if (w_off + 2) < total_horizon else 0
        )
        lb_fs2_k = (
            normalize_filing_status(work_profile.survivor_status_at(cur_a1 + 2)[0])
            if (w_off + 2) < total_horizon
            else fs_norm_k
        )
        if lb_sen2_k > 0:
            for idx_t, tlim in enumerate(IRMAA_TIERS.get(lb_fs2_k, ())):
                if idx_t >= 3 or float(tlim) == float("inf"):
                    continue
                ord_targets_k.append(max(0.0, float(tlim) - 50.0 - 0.85 * ss_k))

        dedup_targets: List[Optional[float]] = [None]
        sorted_num_t = sorted(
            set(round(float(v), 0) for v in ord_targets_k if v is not None and v > 0.0)
        )
        last_tv = -1e18
        for tv in sorted_num_t:
            if tv - last_tv >= 1_500.0:
                dedup_targets.append(tv)
                last_tv = tv
        dedup_targets.append(float("inf"))

        r1_k = r_w if (w_off + 1) < ret_offset else float(retirement_real_return)
        r2_k = r_w if (w_off + 2) < ret_offset else float(retirement_real_return)
        disc2_k = max(1e-6, (1.0 + r1_k) * (1.0 + r2_k))
        seam_embedded_irmaa = 0.0
        if (
            has_post_surface
            and lb_sen2_k > 0
            and (cal_yr + 2) in (ret_start_yr, ret_start_yr + 1)
            and ((cal_yr + 2 - ret_start_yr) < n_ret_years)
        ):
            base_agi_seam = float(base_agi_history.get(cal_yr, 0.0))
            seam_embedded_irmaa, _ = get_irmaa_tier_cost(base_agi_seam, lb_fs2_k, lb_sen2_k)

        max_pen_age_k = (
            max(int(stat_age_k), int(cur_a2)) if (eff_partner_k and not is_surv_k) else int(stat_age_k)
        )
        b_5yr_k = 0.0
        if max_pen_age_k < ROTH_PENALTY_FREE_AGE:
            hor_5 = min(5, ROTH_PENALTY_FREE_AGE - max_pen_age_k) - 1
            for off_5 in range(1, max(0, hor_5) + 1):
                b_5yr_k += max(0.0, float(net_spend_by_year.get(cal_yr + off_5, 0.0)))

        sp_diff_k = (cur_a2 - cur_a1) if (eff_partner_k and not is_surv_k) else 0
        avoid_med_k = bool(work_profile.avoid_medicaid and mkt_prem_k > 0.0)
        fric_grid_kw: Dict[str, Any] = {
            "age": eval_age_k, "state": work_profile.state, "ss_income": ss_k,
            "filing_status": fs_k, "household_size": hh_k,
            "state_tax_rate": work_profile.state_tax_rate, "market_premium": mkt_prem_k,
            "lookback_magi": None, "avoid_medicaid": avoid_med_k, "num_seniors": n_sen_k,
            "enable_sepp": False, "spouse_age_diff": sp_diff_k, "tax_year": cal_yr,
            "extend_senior_bonus": work_profile.extend_senior_bonus, "w_younger_voluntary": 0.0,
            "c_younger": 0.0, "inflation_rate": work_profile.inflation_rate,
            "non_retirement_ordinary_income": gross_wages_k,
            "local_tax_rate": work_profile.local_tax_rate,
            "flat_state_tax_rate_override": work_profile.flat_state_tax_rate_override,
            "future_state": work_profile.future_state,
            "future_state_year": work_profile.future_state_year, "schedule_a": yr_sched_a_k,
            "extend_salt_cap": work_profile.extend_salt_cap,
        }
        best_val = np.full(T3.shape, -1e18, dtype=np.float64)
        best_conv = np.zeros(T3.shape, dtype=np.float64)

        for tgt_ord in dedup_targets:
            if tgt_ord is None:
                conv_amt = np.zeros_like(T3)
            elif math.isinf(tgt_ord):
                conv_amt = conv_cap_3d
            else:
                conv_want = np.maximum(0.0, tgt_ord - (base_ord_k + w_t_k + qual_div_k))
                conv_amt = np.minimum(conv_cap_3d, conv_want)

            t_after_conv = t_after_spend_k - conv_amt
            gross_ord = base_ord_k + w_t_k + conv_amt
            fric_g = evaluate_annual_friction_grid(
                gross_ordinary_income=gross_ord, realized_ltcg=ltcg_k, taxable_interest=tax_int,
                w_primary_voluntary=w_t_k, c_primary=conv_amt, **fric_grid_kw,
            )
            bill_g = np.maximum(0.0, fric_g["total_bill"] - wage_withheld_k)
            pay_buf = np.minimum(excess_cash_k, bill_g)
            unpaid_pre = bill_g - pay_buf
            pay_c = np.minimum(c_after_spend_k, unpaid_pre)
            mask_7a = (unpaid_pre > 1e-2) & (c_after_spend_k > 1e-2) & (gf_k > 1e-9)
            if np.any(mask_7a):
                g_m, l_m = gross_ord[mask_7a], np.broadcast_to(ltcg_k, mask_7a.shape)[mask_7a]
                gf_m, rc_m, ec_m = gf_k[mask_7a], c_after_spend_k[mask_7a], excess_cash_k[mask_7a]
                ti_m = np.broadcast_to(tax_int, mask_7a.shape)[mask_7a]
                wt_m, cv_m = w_t_k[mask_7a], conv_amt[mask_7a]
                dc_m, b_m, agi_m = pay_c[mask_7a].copy(), bill_g[mask_7a].copy(), fric_g["agi"][mask_7a].copy()
                for _ in range(6):
                    f_m = evaluate_annual_friction_grid(
                        gross_ordinary_income=g_m, realized_ltcg=l_m + dc_m * gf_m,
                        taxable_interest=ti_m, w_primary_voluntary=wt_m, c_primary=cv_m,
                        **fric_grid_kw,
                    )
                    b_m = np.maximum(0.0, f_m["total_bill"] - wage_withheld_k)
                    agi_m = f_m["agi"]
                    dc_next = np.minimum(rc_m, np.maximum(dc_m, np.maximum(0.0, b_m - ec_m)))
                    if float(np.max(np.abs(dc_next - dc_m))) <= 1e-2:
                        dc_m = dc_next
                        break
                    dc_m = dc_next
                bill_g = bill_g.copy()
                bill_g[mask_7a] = b_m
                fric_agi = fric_g["agi"].copy()
                fric_agi[mask_7a] = agi_m
                pay_c[mask_7a] = dc_m
            else:
                fric_agi = fric_g["agi"]

            over_7a = np.maximum(0.0, (excess_cash_k + pay_c) - bill_g)
            overshoot_c = np.minimum(pay_c, over_7a)
            paid_c = pay_c - overshoot_c
            pay_buf = np.minimum(excess_cash_k, np.maximum(0.0, bill_g - paid_c))
            leftover_buf = excess_cash_k - pay_buf
            unpaid = np.maximum(0.0, bill_g - pay_buf - paid_c)
            c_post = c_after_spend_k - paid_c

            conv_tax_shortfall = (tgt_ord is not None) & (conv_amt > 1.0) & (unpaid > 1.0)
            pay_r = np.minimum(r_after_spend_k, unpaid)
            unpaid = unpaid - pay_r
            r_post = r_after_spend_k - pay_r

            gross_t_pay = unpaid / eff_leg_net
            pay_t = np.minimum(t_after_conv, gross_t_pay)
            unpaid_final = np.maximum(0.0, gross_t_pay - pay_t) * eff_leg_net
            t_post = t_after_conv - pay_t

            if earned_k > 0.0:
                is_solv = (rem_need_k <= 1e-9) & (unpaid_final <= 1e-9)
                next_t = t_post + np.where(is_solv, pre_tax_c_k, 0.0)
                next_r = r_post + conv_amt + np.where(is_solv, roth_c_k, 0.0)
                next_c = c_post + leftover_buf
            else:
                next_t = t_post
                next_r = r_post + conv_amt
                next_c = c_post + leftover_buf

            pv_drag: Optional[np.ndarray] = None
            if lb_sen2_k > 0:
                irmaa_t2 = get_irmaa_tier_cost_vectorized(fric_agi, lb_fs2_k, lb_sen2_k)
                pv_drag = (irmaa_t2 - seam_embedded_irmaa) / disc2_k
            if tgt_ord is not None and b_5yr_k > 1e-6:
                avail_rb_k = (
                    np.minimum(r_post, max(0.0, float(init_work_state.roth_contrib_basis or 0.0)))
                    if init_work_state.roth_contrib_basis is not None
                    else r_post
                )
                recap_k = 0.10 * np.minimum(
                    conv_amt, np.maximum(0.0, b_5yr_k - (next_c + avail_rb_k))
                )
                pv_drag = recap_k if pv_drag is None else (pv_drag + recap_k)

            if pv_drag is not None:
                pos_drag = np.maximum(0.0, pv_drag)
                neg_credit = np.maximum(0.0, -pv_drag)
                take_ic = np.minimum(next_c, pos_drag)
                rem_i = pos_drag - take_ic
                eff_c = next_c - take_ic + neg_credit
                take_ir = np.minimum(next_r, rem_i)
                rem_i = rem_i - take_ir
                eff_r = next_r - take_ir
                gross_it = rem_i / eff_leg_net
                take_it = np.minimum(next_t, gross_it)
                eff_t = next_t - take_it
                irmaa_unfunded = np.maximum(0.0, gross_it - take_it) * eff_leg_net
            else:
                eff_t, eff_r, eff_c = next_t, next_r, next_c
                irmaa_unfunded = 0.0

            cand_val = vectorized_trilinear_interp_3d(
                V=v_next_w, q_t=eff_t, q_r=eff_r, q_c=eff_c, n_t=n_t_w, n_r=n_r_w, n_c=n_c_w,
                max_t=max_t_w, max_r=max_r_w, max_c=max_c_w, step_t=step_t_w, step_r=step_r_w,
                step_c=step_c_w,
            )
            cand_val = cand_val - 2.0 * irmaa_unfunded
            insolvent = (rem_need_k > 1.0) | (unpaid_final > 1.0) | conv_tax_shortfall
            cand_val = np.where(insolvent, -1e15, cand_val)

            better = cand_val > best_val
            best_val = np.where(better, cand_val, best_val)
            best_conv = np.where(better, conv_amt, best_conv)

        v_work_3d[cal_yr] = best_val
        policy_conv_3d[cal_yr] = best_conv
        v_next_w = best_val

    return _replay_working_window_stage2(
        init_work_state=init_work_state, work_year_context=work_year_context,
        work_profile=work_profile, has_partner=has_partner, enable_sepp=enable_sepp,
        enable_roth_conversions=True, end_age_1=end_age_1, end_age_2=end_age_2,
        current_year=current_year, total_horizon=total_horizon, ret_offset=ret_offset,
        eff_working_real_return=eff_working_real_return,
        retirement_real_return=retirement_real_return, dp_trad_tax_rate=dp_trad_tax_rate,
        dp_roth_factor=dp_roth_factor, prior_2yr_magi=prior_2yr_magi, prior_1yr_magi=prior_1yr_magi,
        base_agi_history=base_agi_history, net_spend_by_year=net_spend_by_year, v_work_3d=v_work_3d,
        policy_conv_3d=policy_conv_3d, grid_t_w=grid_t_w, grid_r_w=grid_r_w, grid_c_w=grid_c_w,
        v3d_ret_start=v_3d_post, gt_3d=grid_t_3d, gr_3d=grid_r_3d, gc_3d=grid_c_3d,
        prior_t1_yr0=prior_t1_yr0, prior_t2_yr0=prior_t2_yr0, raw_yr0_emp_1=raw_yr0_emp_1,
        raw_yr0_emp_2=raw_yr0_emp_2, init_ben_rmd_bases=init_ben_rmd_bases,
        yr0_p1_qcd_ytd=yr0_p1_qcd_ytd, yr0_p2_qcd_ytd=yr0_p2_qcd_ytd, yr0_p1_rmd_ytd=yr0_p1_rmd_ytd,
        yr0_p2_rmd_ytd=yr0_p2_rmd_ytd, yr0_p1_emp_rmd_ytd=yr0_p1_emp_rmd_ytd,
        yr0_p2_emp_rmd_ytd=yr0_p2_emp_rmd_ytd, yr0_p1_roth_conv_ytd=yr0_p1_roth_conv_ytd,
        yr0_p2_roth_conv_ytd=yr0_p2_roth_conv_ytd, yr0_p1_sepp_ytd=yr0_p1_sepp_ytd,
        yr0_p2_sepp_ytd=yr0_p2_sepp_ytd, yr0_realized_ord_ytd=yr0_realized_ord_ytd,
        has_yr0_ytd=has_yr0_ytd,
    )


def replay_working_beneficiary_4d_window(
    *, init_work_state: AccountState, work_year_context: Sequence[Dict[str, Any]],
    work_profile: TaxPlanningProfile, win_4d: BeneficiaryWindow4DResult,
    expiring_ben_trad_ids: frozenset[int], has_partner: bool, enable_sepp: bool,
    enable_roth_conversions: bool, end_age_1: int, end_age_2: int, current_year: int,
    total_horizon: int, ret_offset: int, eff_working_real_return: float,
    retirement_real_return: float, dp_trad_tax_rate: float, dp_roth_factor: float,
    prior_2yr_magi: float, prior_1yr_magi: float,
    base_agi_history: Optional[Dict[int, float]] = None,
    net_spend_by_year: Optional[Dict[int, float]] = None,
    v3d_anchor: Optional[np.ndarray] = None, v3d_ret_start: Optional[np.ndarray] = None,
    gt_3d: Optional[np.ndarray] = None, gr_3d: Optional[np.ndarray] = None,
    gc_3d: Optional[np.ndarray] = None, prior_t1_yr0: Optional[float] = None,
    prior_t2_yr0: Optional[float] = None, raw_yr0_emp_1: Optional[float] = None,
    raw_yr0_emp_2: Optional[float] = None,
    init_ben_rmd_bases: Optional[Tuple[Tuple[int, float], ...]] = None,
    yr0_p1_qcd_ytd: float = 0.0, yr0_p2_qcd_ytd: float = 0.0,
    yr0_p1_rmd_ytd: float = 0.0, yr0_p2_rmd_ytd: float = 0.0,
    yr0_p1_emp_rmd_ytd: Optional[float] = None, yr0_p2_emp_rmd_ytd: Optional[float] = None,
    yr0_p1_roth_conv_ytd: float = 0.0, yr0_p2_roth_conv_ytd: float = 0.0,
    yr0_p1_sepp_ytd: float = 0.0, yr0_p2_sepp_ytd: float = 0.0,
    yr0_realized_ord_ytd: float = 0.0, has_yr0_ytd: bool = False,
) -> Tuple[
    List[AnnualTrajectoryRow], AccountState, Dict[int, float],
    Optional[OwnerSeppSchedule], Optional[OwnerSeppSchedule], bool,
]:
    """
    Forward-replays working years `0 .. ret_offset - 1` against a solved 4D Beneficiary window
    `win_4d` (plus optional `v3d_ret_start` continuation) via `_replay_working_window_stage2`.
    """
    return _replay_working_window_stage2(
        init_work_state=init_work_state, work_year_context=work_year_context,
        work_profile=work_profile, has_partner=has_partner, enable_sepp=enable_sepp,
        enable_roth_conversions=enable_roth_conversions, end_age_1=end_age_1, end_age_2=end_age_2,
        current_year=current_year, total_horizon=total_horizon, ret_offset=ret_offset,
        eff_working_real_return=eff_working_real_return,
        retirement_real_return=retirement_real_return, dp_trad_tax_rate=dp_trad_tax_rate,
        dp_roth_factor=dp_roth_factor, prior_2yr_magi=prior_2yr_magi, prior_1yr_magi=prior_1yr_magi,
        base_agi_history=base_agi_history, net_spend_by_year=net_spend_by_year, win_4d=win_4d,
        expiring_ben_trad_ids=expiring_ben_trad_ids, v3d_anchor=v3d_anchor,
        v3d_ret_start=v3d_ret_start, gt_3d=gt_3d, gr_3d=gr_3d, gc_3d=gc_3d,
        prior_t1_yr0=prior_t1_yr0, prior_t2_yr0=prior_t2_yr0, raw_yr0_emp_1=raw_yr0_emp_1,
        raw_yr0_emp_2=raw_yr0_emp_2, init_ben_rmd_bases=init_ben_rmd_bases,
        yr0_p1_qcd_ytd=yr0_p1_qcd_ytd, yr0_p2_qcd_ytd=yr0_p2_qcd_ytd, yr0_p1_rmd_ytd=yr0_p1_rmd_ytd,
        yr0_p2_rmd_ytd=yr0_p2_rmd_ytd, yr0_p1_emp_rmd_ytd=yr0_p1_emp_rmd_ytd,
        yr0_p2_emp_rmd_ytd=yr0_p2_emp_rmd_ytd, yr0_p1_roth_conv_ytd=yr0_p1_roth_conv_ytd,
        yr0_p2_roth_conv_ytd=yr0_p2_roth_conv_ytd, yr0_p1_sepp_ytd=yr0_p1_sepp_ytd,
        yr0_p2_sepp_ytd=yr0_p2_sepp_ytd, yr0_realized_ord_ytd=yr0_realized_ord_ytd,
        has_yr0_ytd=has_yr0_ytd,
    )
