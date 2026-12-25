"""
Beneficiary (Inherited) IRA & Two-Owner Rule 72(t) SEPP Stepping Engine.

Handles per-account Beneficiary IRA growth, IRS Table I / Year-10 mandatory
distributions, Earliest-Deadline-First (EDF) voluntary withdrawals, two-owner
Traditional flow allocation, and per-owner Rule 72(t) SEPP schedule advancement.

Author: Paul Dunn
"""

from dataclasses import replace
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from ebenezer.config import (
    ACCOUNT_TYPE_ROTH,
    ACCOUNT_TYPE_TRADITIONAL,
    LIMIT_QCD_PER_PERSON_2026,
    OPTIMIZATION_GOAL_SELF,
    QCD_ELIGIBLE_AGE,
)
from ebenezer.finance.decumulation_models import (
    AccountState,
    AnnualTrajectoryRow,
    BeneficiaryAccountSpec,
    BeneficiaryAccountYearFlow,
    TaxPlanningProfile,
    YearCashFlowInputs,
)
from ebenezer.finance.state_tax_tables import (
    NO_INCOME_TAX_STATES,
    STATE_TAX_RULES,
    WA_LTCG_STANDARD_DEDUCTION,
    get_state_top_marginal_rate,
)
from ebenezer.finance.tax_engine import (
    AGE_65_ADD_ON,
    CAPITAL_GAINS_TAX_BRACKETS,
    FILING_STATUS_MARRIED_JOINT,
    FILING_STATUS_MARRIED_SEP,
    MARGIN,
    NIIT_THRESHOLDS,
    ROTH_PENALTY_FREE_AGE,
    STANDARD_DEDUCTION,
    OwnerSeppSchedule,
    ScheduleADeductionInputs,
    calculate_aca_subsidy,
    calculate_beneficiary_rmd_divisor,
    calculate_federal_tax,
    calculate_fpl,
    calculate_medicaid_magi_threshold,
    calculate_senior_bonus,
    calculate_taxable_ss,
    compute_schedule_a_itemized_deduction,
    evaluate_owner_sepp_step,
    get_joint_life_rmd_factor,
    get_rmd_start_age,
    get_statutory_deflator,
    roth_inheritance_value_factor,
)

__all__ = [
    "BeneficiaryAccountWork",
    "advance_owner_sepp_schedules",
    "allocate_two_owner_trad_flows",
    "build_stage2_post60_stepup_pivots",
    "compute_annual_beneficiary_rmds",
    "compute_personal_qcd_and_rmd_step",
    "compute_year0_ytd_step_context",
    "compute_zero_tax_taxable_harvest_cap",
    "draw_beneficiary_extra",
    "execute_step4_spending_drawdown",
    "finalize_beneficiary_step",
    "resolve_state_top_ltcg_rate",
    "step_beneficiary_accounts",
]


class BeneficiaryAccountWork:
    __slots__ = (
        "spec",
        "start_bal",
        "grown_bal",
        "divisor",
        "mandatory_rmd",
        "voluntary_draw",
        "rem_bal",
        "is_final_year",
    )

    def __init__(
        self,
        spec: BeneficiaryAccountSpec,
        start_bal: float,
        grown_bal: float,
        divisor: Optional[float],
        mandatory_rmd: float,
        voluntary_draw: float,
        rem_bal: float,
        is_final_year: bool,
    ) -> None:
        self.spec = spec
        self.start_bal = start_bal
        self.grown_bal = grown_bal
        self.divisor = divisor
        self.mandatory_rmd = mandatory_rmd
        self.voluntary_draw = voluntary_draw
        self.rem_bal = rem_bal
        self.is_final_year = is_final_year


def compute_year0_ytd_step_context(
    *,
    is_mfj: bool,
    beneficiary_specs: Tuple[BeneficiaryAccountSpec, ...],
    initial_primary_qcd_ytd: float = 0.0,
    initial_younger_qcd_ytd: float = 0.0,
    initial_primary_rmd_ytd: float = 0.0,
    initial_younger_rmd_ytd: float = 0.0,
    initial_primary_roth_converted_ytd: float = 0.0,
    initial_younger_roth_converted_ytd: float = 0.0,
    initial_primary_sepp_ytd: float = 0.0,
    initial_younger_sepp_ytd: float = 0.0,
) -> Tuple[float, float, float, bool]:
    """
    Resolves `(p_sepp_ytd_0, y_sepp_ytd_0, yr0_realized_ord_ytd, has_yr0_ytd)` for Year 0 of a
    retirement simulation so personal/beneficiary RMDs, Roth conversions, and Rule 72(t) SEPP
    draws already realized in the current calendar year enter Form 1040 / ACA / IRMAA taxes
    without double-withdrawing from live balances.
    """
    p_sepp_ytd_0 = max(0.0, float(initial_primary_sepp_ytd)) + (
        0.0 if is_mfj else max(0.0, float(initial_younger_sepp_ytd))
    )
    y_sepp_ytd_0 = max(0.0, float(initial_younger_sepp_ytd)) if is_mfj else 0.0
    yr0_ben_trad_rmd_ytd = sum(
        s.ytd_rmd_withdrawn for s in beneficiary_specs if s.tax_type == ACCOUNT_TYPE_TRADITIONAL
    )
    yr0_realized_ord_ytd = (
        max(0.0, float(initial_primary_rmd_ytd))
        + max(0.0, float(initial_younger_rmd_ytd))
        + yr0_ben_trad_rmd_ytd
        + max(0.0, float(initial_primary_roth_converted_ytd))
        + max(0.0, float(initial_younger_roth_converted_ytd))
        + max(0.0, float(initial_primary_sepp_ytd))
        + max(0.0, float(initial_younger_sepp_ytd))
    )
    has_yr0_ytd = bool(
        yr0_realized_ord_ytd > 0.0
        or initial_primary_qcd_ytd > 0.0
        or initial_younger_qcd_ytd > 0.0
        or any(s.eligible_ytd_qcd_distributed > 0.0 for s in beneficiary_specs)
    )
    return p_sepp_ytd_0, y_sepp_ytd_0, yr0_realized_ord_ytd, has_yr0_ytd


def compute_personal_qcd_and_rmd_step(
    *,
    t_primary_grown: Any,
    t_younger_grown: Any,
    eff_start_prim: Any,
    eff_start_yng: Any,
    age: int,
    spouse_age: Optional[int],
    profile: TaxPlanningProfile,
    planned_qcd_primary: float = 0.0,
    planned_qcd_younger: float = 0.0,
    primary_qcd_ytd: float = 0.0,
    younger_qcd_ytd: float = 0.0,
    primary_rmd_ytd: float = 0.0,
    younger_rmd_ytd: float = 0.0,
    primary_emp_rmd_ytd: Optional[float] = None,
    younger_emp_rmd_ytd: Optional[float] = None,
    primary_roth_converted_ytd: float = 0.0,
    younger_roth_converted_ytd: float = 0.0,
    primary_sepp_ytd: float = 0.0,
    younger_sepp_ytd: float = 0.0,
    primary_rmd_exempt_bal: float = 0.0,
    younger_rmd_exempt_bal: float = 0.0,
    primary_rmd_base_override: Optional[float] = None,
    younger_rmd_base_override: Optional[float] = None,
    primary_emp_rmd_base_override: Optional[float] = None,
    younger_emp_rmd_base_override: Optional[float] = None,
    emp_primary_grown: Optional[Any] = None,
    emp_younger_grown: Optional[Any] = None,
    eff_start_emp_prim: Optional[Any] = None,
    eff_start_emp_yng: Optional[Any] = None,
    apply_ytd_offsets: bool = False,
    partner_active_override: Optional[bool] = None,
    survivor_is_p2_override: Optional[bool] = None,
    clamp_to_balance: bool = True,
    return_employer_split: bool = False,
) -> Any:
    """
    Canonical scalar/NumPy-polymorphic personal IRC §408(d)(8) QCD & SECURE 2.0 RMD evaluator:
      1. Separates non-employer Traditional IRAs from workplace 401(k)/403(b) balances so IRA QCDs
         never draw from employer plans and never offset workplace 401(k) RMDs (Treas. Reg. §1.408-8).
      2. Under IRC §408(d)(3) survivor spousal IRA rollover (`prim_alive != sp_alive`), pools the
         deceased partner's non-employer Traditional IRA into the surviving spouse's QCD-eligible
         IRA pool up to `LIMIT_QCD_PER_PERSON_2026` (`$111,000/yr`) at survivor age >= 70.
      3. Offsets Year-0 personal IRA RMDs by YTD IRA RMDs + YTD/current-step IRA QCDs and workplace
         401(k) RMDs strictly by YTD workplace RMDs.
    """
    is_mfj_struct = profile.is_mfj
    _eff_fs, _eff_hh, stat_age, stat_birth_year, prim_alive, sp_alive = profile.survivor_status_at(
        age
    )
    if (
        is_mfj_struct
        and partner_active_override is False
        and (prim_alive == sp_alive or survivor_is_p2_override is not None)
    ):
        surv_p2 = (
            bool(survivor_is_p2_override)
            if survivor_is_p2_override is not None
            else bool(sp_alive and not prim_alive)
        )
        prim_alive = not surv_p2
        sp_alive = surv_p2
        if surv_p2:
            sp_a_eff = int(spouse_age) if spouse_age is not None else (int(age) + profile.spouse_age_diff)
            stat_age = sp_a_eff
            stat_birth_year = profile.spouse_birth_year_at(age, sp_a_eff)
        else:
            stat_age = int(age)
            stat_birth_year = profile.birth_year

    is_survivor_single = bool(is_mfj_struct and (prim_alive != sp_alive))

    owner_age_prim = stat_age if is_survivor_single else int(age)
    owner_birth_prim = stat_birth_year if is_survivor_single else profile.birth_year
    owner_age_yng = (
        stat_age
        if is_survivor_single
        else (int(spouse_age) if spouse_age is not None else int(age))
    )
    owner_birth_yng = (
        stat_birth_year
        if is_survivor_single
        else profile.spouse_birth_year_at(age, spouse_age)
    )

    ref_arr: Optional[np.ndarray] = None
    for cand in (
        t_primary_grown,
        t_younger_grown,
        eff_start_prim,
        eff_start_yng,
        emp_primary_grown,
        emp_younger_grown,
        eff_start_emp_prim,
        eff_start_emp_yng,
    ):
        if isinstance(cand, np.ndarray):
            ref_arr = cand
            break
    is_arr = ref_arr is not None

    def _zero() -> Any:
        return np.zeros_like(ref_arr, dtype=np.float64) if is_arr else 0.0

    def _max0(val: Any) -> Any:
        return np.maximum(0.0, val) if is_arr else max(0.0, float(val))

    def _min2(a: Any, b: Any) -> Any:
        return np.minimum(a, b) if is_arr else min(float(a), float(b))

    def _max2(a: Any, b: Any) -> Any:
        return np.maximum(a, b) if is_arr else max(float(a), float(b))

    tp_grown = _max0(t_primary_grown)
    ty_grown = _max0(t_younger_grown) if is_mfj_struct else _zero()
    p_exempt = max(0.0, float(primary_rmd_exempt_bal))
    y_exempt = max(0.0, float(younger_rmd_exempt_bal)) if is_mfj_struct else 0.0

    if emp_primary_grown is not None:
        emp_p_grown = _min2(tp_grown, _max0(emp_primary_grown))
    else:
        emp_p_grown = _min2(
            tp_grown, _max2(p_exempt, tp_grown * profile.primary_qcd_ineligible_share)
        )
    if is_mfj_struct:
        if emp_younger_grown is not None:
            emp_y_grown = _min2(ty_grown, _max0(emp_younger_grown))
        else:
            emp_y_grown = _min2(
                ty_grown, _max2(y_exempt, ty_grown * profile.younger_qcd_ineligible_share)
            )
    else:
        emp_y_grown = _zero()

    ira_p_grown = _max0(tp_grown - emp_p_grown)
    ira_y_grown = _max0(ty_grown - emp_y_grown)

    qcd_sched_p = max(0.0, float(planned_qcd_primary)) + (
        0.0 if is_mfj_struct else max(0.0, float(planned_qcd_younger))
    )
    qcd_sched_y = max(0.0, float(planned_qcd_younger)) if is_mfj_struct else 0.0

    q_ytd_p = max(0.0, float(primary_qcd_ytd)) + (
        0.0 if is_mfj_struct else max(0.0, float(younger_qcd_ytd))
    )
    q_ytd_y = max(0.0, float(younger_qcd_ytd)) if is_mfj_struct else 0.0
    rmd_ytd_p = max(0.0, float(primary_rmd_ytd)) + (
        0.0 if is_mfj_struct else max(0.0, float(younger_rmd_ytd))
    )
    rmd_ytd_y = max(0.0, float(younger_rmd_ytd)) if is_mfj_struct else 0.0
    roth_conv_ytd_p = max(0.0, float(primary_roth_converted_ytd)) + (
        0.0 if is_mfj_struct else max(0.0, float(younger_roth_converted_ytd))
    )
    roth_conv_ytd_y = max(0.0, float(younger_roth_converted_ytd)) if is_mfj_struct else 0.0
    sepp_ytd_p = max(0.0, float(primary_sepp_ytd)) + (
        0.0 if is_mfj_struct else max(0.0, float(younger_sepp_ytd))
    )
    sepp_ytd_y = max(0.0, float(younger_sepp_ytd)) if is_mfj_struct else 0.0

    has_explicit_emp_rmd_ytd_p = primary_emp_rmd_ytd is not None or (
        not is_mfj_struct and younger_emp_rmd_ytd is not None
    )
    emp_cash_ytd_p = (
        min(
            rmd_ytd_p,
            max(0.0, float(primary_emp_rmd_ytd or 0.0))
            + (0.0 if is_mfj_struct else max(0.0, float(younger_emp_rmd_ytd or 0.0))),
        )
        if has_explicit_emp_rmd_ytd_p
        else 0.0
    )
    ira_cash_ytd_p = max(0.0, rmd_ytd_p - emp_cash_ytd_p)

    has_explicit_emp_rmd_ytd_y = bool(is_mfj_struct and younger_emp_rmd_ytd is not None)
    emp_cash_ytd_y = (
        min(rmd_ytd_y, max(0.0, float(younger_emp_rmd_ytd or 0.0)))
        if has_explicit_emp_rmd_ytd_y
        else 0.0
    )
    ira_cash_ytd_y = max(0.0, rmd_ytd_y - emp_cash_ytd_y)

    if is_survivor_single:
        qcd_sched_surv = qcd_sched_p + qcd_sched_y
        if stat_age >= QCD_ELIGIBLE_AGE and qcd_sched_surv > 0.0:
            qcd_cap_surv = max(0.0, LIMIT_QCD_PER_PERSON_2026 - (q_ytd_p + q_ytd_y))
            target_qcd_surv = min(qcd_cap_surv, qcd_sched_surv)
            if prim_alive:
                actual_qcd_prim = _min2(ira_p_grown, target_qcd_surv)
                rem_q_surv = _max0(target_qcd_surv - actual_qcd_prim)
                actual_qcd_yng = _min2(ira_y_grown, rem_q_surv)
            else:
                actual_qcd_yng = _min2(ira_y_grown, target_qcd_surv)
                rem_q_surv = _max0(target_qcd_surv - actual_qcd_yng)
                actual_qcd_prim = _min2(ira_p_grown, rem_q_surv)
        else:
            actual_qcd_prim = _zero()
            actual_qcd_yng = _zero()
        qcd_fallback_spend = _max0(qcd_sched_surv - (actual_qcd_prim + actual_qcd_yng))
    else:
        if prim_alive and owner_age_prim >= QCD_ELIGIBLE_AGE and qcd_sched_p > 0.0:
            qcd_cap_p = max(0.0, LIMIT_QCD_PER_PERSON_2026 - q_ytd_p)
            actual_qcd_prim = _min2(ira_p_grown, min(qcd_cap_p, qcd_sched_p))
        else:
            actual_qcd_prim = _zero()

        if is_mfj_struct and sp_alive and owner_age_yng >= QCD_ELIGIBLE_AGE and qcd_sched_y > 0.0:
            qcd_cap_y = max(0.0, LIMIT_QCD_PER_PERSON_2026 - q_ytd_y)
            actual_qcd_yng = _min2(ira_y_grown, min(qcd_cap_y, qcd_sched_y))
        else:
            actual_qcd_yng = _zero()

        qcd_fallback_spend = _max0(qcd_sched_p - actual_qcd_prim) + _max0(
            qcd_sched_y - actual_qcd_yng
        )

    ira_p_post_qcd = _max0(ira_p_grown - actual_qcd_prim)
    ira_y_post_qcd = _max0(ira_y_grown - actual_qcd_yng)
    emp_p_post_qcd = emp_p_grown
    emp_y_post_qcd = emp_y_grown

    use_ytd_p = bool(
        apply_ytd_offsets
        or primary_rmd_base_override is not None
        or rmd_ytd_p > 0.0
        or q_ytd_p > 0.0
        or roth_conv_ytd_p > 0.0
        or sepp_ytd_p > 0.0
    )
    eff_p_base_ovr = (
        float(primary_rmd_base_override)
        + (0.0 if is_mfj_struct else float(younger_rmd_base_override or 0.0))
        if primary_rmd_base_override is not None
        else None
    )
    start_p = _max0(eff_start_prim)
    raw_base_prim = (
        (_zero() + eff_p_base_ovr)
        if eff_p_base_ovr is not None
        else (
            start_p
            + (rmd_ytd_p + q_ytd_p + roth_conv_ytd_p + sepp_ytd_p if use_ytd_p else 0.0)
        )
    )
    if primary_emp_rmd_base_override is not None or (
        not is_mfj_struct and younger_emp_rmd_base_override is not None
    ):
        eff_emp_p_ovr = float(primary_emp_rmd_base_override or 0.0) + (
            0.0 if is_mfj_struct else float(younger_emp_rmd_base_override or 0.0)
        )
        raw_emp_base_prim = _min2(raw_base_prim, max(0.0, eff_emp_p_ovr))
    elif eff_start_emp_prim is not None:
        raw_emp_base_prim = _min2(
            raw_base_prim,
            _max0(eff_start_emp_prim) + (emp_cash_ytd_p if use_ytd_p else 0.0),
        )
    else:
        share_base_p = _max0(
            raw_base_prim - (q_ytd_p + sepp_ytd_p if use_ytd_p else 0.0)
        )
        raw_emp_base_prim = _min2(
            raw_base_prim,
            _max2(p_exempt, share_base_p * profile.primary_qcd_ineligible_share),
        )
    emp_rmd_base_prim = _max0(raw_emp_base_prim - p_exempt)
    ira_rmd_base_prim = _max0(raw_base_prim - raw_emp_base_prim)

    both_spouses_alive_mfj = bool(is_mfj_struct and prim_alive and sp_alive)
    p_rmd_start = get_rmd_start_age(owner_birth_prim)
    f_prim = (
        get_joint_life_rmd_factor(
            owner_age_prim,
            owner_age_yng if both_spouses_alive_mfj else None,
            is_mfj=both_spouses_alive_mfj,
        )
        if owner_age_prim >= p_rmd_start
        else 0.0
    )
    gross_ira_rmd_p = (ira_rmd_base_prim / f_prim) if f_prim > 0.0 else _zero()
    gross_emp_rmd_p = (emp_rmd_base_prim / f_prim) if f_prim > 0.0 else _zero()

    use_ytd_y = bool(
        is_mfj_struct
        and (
            apply_ytd_offsets
            or younger_rmd_base_override is not None
            or rmd_ytd_y > 0.0
            or q_ytd_y > 0.0
            or roth_conv_ytd_y > 0.0
            or sepp_ytd_y > 0.0
        )
    )
    start_y = _max0(eff_start_yng) if is_mfj_struct else _zero()
    raw_base_yng = (
        (
            (_zero() + float(younger_rmd_base_override))
            if younger_rmd_base_override is not None
            else (
                start_y
                + (rmd_ytd_y + q_ytd_y + roth_conv_ytd_y + sepp_ytd_y if use_ytd_y else 0.0)
            )
        )
        if is_mfj_struct
        else _zero()
    )
    if is_mfj_struct:
        if younger_emp_rmd_base_override is not None:
            raw_emp_base_yng = _min2(raw_base_yng, max(0.0, float(younger_emp_rmd_base_override)))
        elif eff_start_emp_yng is not None:
            raw_emp_base_yng = _min2(
                raw_base_yng,
                _max0(eff_start_emp_yng) + (emp_cash_ytd_y if use_ytd_y else 0.0),
            )
        else:
            share_base_y = _max0(
                raw_base_yng - (q_ytd_y + sepp_ytd_y if use_ytd_y else 0.0)
            )
            raw_emp_base_yng = _min2(
                raw_base_yng,
                _max2(y_exempt, share_base_y * profile.younger_qcd_ineligible_share),
            )
    else:
        raw_emp_base_yng = _zero()
    emp_rmd_base_yng = _max0(raw_emp_base_yng - y_exempt)
    ira_rmd_base_yng = _max0(raw_base_yng - raw_emp_base_yng)

    y_rmd_start = get_rmd_start_age(owner_birth_yng) if is_mfj_struct else 0
    f_yng = (
        get_joint_life_rmd_factor(
            owner_age_yng,
            owner_age_prim if both_spouses_alive_mfj else None,
            is_mfj=both_spouses_alive_mfj,
        )
        if (is_mfj_struct and owner_age_yng >= y_rmd_start)
        else 0.0
    )
    gross_ira_rmd_y = (ira_rmd_base_yng / f_yng) if f_yng > 0.0 else _zero()
    gross_emp_rmd_y = (emp_rmd_base_yng / f_yng) if f_yng > 0.0 else _zero()

    curr_emp_start_p = (
        _min2(start_p, _max0(eff_start_emp_prim))
        if eff_start_emp_prim is not None
        else _min2(start_p, _max2(p_exempt, start_p * profile.primary_qcd_ineligible_share))
    )
    curr_emp_start_y = (
        (
            _min2(start_y, _max0(eff_start_emp_yng))
            if eff_start_emp_yng is not None
            else _min2(start_y, _max2(y_exempt, start_y * profile.younger_qcd_ineligible_share))
        )
        if is_mfj_struct
        else _zero()
    )

    if is_survivor_single:
        comb_ira_after_qcd = _max0(
            (gross_ira_rmd_p + gross_ira_rmd_y)
            - actual_qcd_prim
            - actual_qcd_yng
            - (q_ytd_p if use_ytd_p else 0.0)
            - (q_ytd_y if use_ytd_y else 0.0)
        )
        if has_explicit_emp_rmd_ytd_p or has_explicit_emp_rmd_ytd_y:
            rem_ira_surv = _max0(comb_ira_after_qcd - ira_cash_ytd_p - ira_cash_ytd_y)
            rem_emp_p = _max0(gross_emp_rmd_p - emp_cash_ytd_p)
            rem_emp_y = _max0(gross_emp_rmd_y - emp_cash_ytd_y)
        else:
            comb_cash_ytd = rmd_ytd_p + rmd_ytd_y
            rem_ira_surv = _max0(comb_ira_after_qcd - comb_cash_ytd)
            spill_cash = _max0(comb_cash_ytd - comb_ira_after_qcd)
            rem_emp_p = _max0(gross_emp_rmd_p - spill_cash)
            spill_cash_2 = _max0(spill_cash - gross_emp_rmd_p)
            rem_emp_y = _max0(gross_emp_rmd_y - spill_cash_2)
        if clamp_to_balance:
            if prim_alive:
                forced_ira_rmd_p = _min2(ira_p_post_qcd, rem_ira_surv)
                forced_ira_rmd_y = _min2(ira_y_post_qcd, _max0(rem_ira_surv - forced_ira_rmd_p))
            else:
                forced_ira_rmd_y = _min2(ira_y_post_qcd, rem_ira_surv)
                forced_ira_rmd_p = _min2(ira_p_post_qcd, _max0(rem_ira_surv - forced_ira_rmd_y))
            forced_emp_rmd_p = _min2(emp_p_post_qcd, rem_emp_p)
            forced_emp_rmd_y = _min2(emp_y_post_qcd, rem_emp_y)
            # IRC §402(c)(4)(B) & Treas. Reg. §1.401(a)(9)-7 Q&A-2: Year-0 IRA RMD rolled into an employer plan
            # is not an eligible rollover distribution and must still be distributed.
            if use_ytd_p or use_ytd_y:
                unmet_ira_surv = _max0(rem_ira_surv - forced_ira_rmd_p - forced_ira_rmd_y)
                if use_ytd_p:
                    rolled_in_emp_p = _max0(curr_emp_start_p - _max0(raw_emp_base_prim - emp_cash_ytd_p))
                    recap_emp_p = _min2(
                        _max0(emp_p_post_qcd - forced_emp_rmd_p),
                        _min2(rolled_in_emp_p, unmet_ira_surv),
                    )
                    forced_emp_rmd_p = forced_emp_rmd_p + recap_emp_p
                    unmet_ira_surv = _max0(unmet_ira_surv - recap_emp_p)
                if use_ytd_y:
                    rolled_in_emp_y = _max0(curr_emp_start_y - _max0(raw_emp_base_yng - emp_cash_ytd_y))
                    recap_emp_y = _min2(
                        _max0(emp_y_post_qcd - forced_emp_rmd_y),
                        _min2(rolled_in_emp_y, unmet_ira_surv),
                    )
                    forced_emp_rmd_y = forced_emp_rmd_y + recap_emp_y
        else:
            if prim_alive:
                forced_ira_rmd_p = rem_ira_surv
                forced_ira_rmd_y = _zero()
            else:
                forced_ira_rmd_y = rem_ira_surv
                forced_ira_rmd_p = _zero()
            forced_emp_rmd_p = rem_emp_p
            forced_emp_rmd_y = rem_emp_y
    else:
        ira_after_qcd_p = _max0(
            gross_ira_rmd_p - actual_qcd_prim - (q_ytd_p if use_ytd_p else 0.0)
        )
        if has_explicit_emp_rmd_ytd_p:
            rem_ira_p = _max0(ira_after_qcd_p - ira_cash_ytd_p)
            rem_emp_p = _max0(gross_emp_rmd_p - emp_cash_ytd_p)
        else:
            rem_ira_p = _max0(ira_after_qcd_p - rmd_ytd_p)
            rem_emp_p = _max0(gross_emp_rmd_p - _max0(rmd_ytd_p - ira_after_qcd_p))

        ira_after_qcd_y = _max0(
            gross_ira_rmd_y - actual_qcd_yng - (q_ytd_y if use_ytd_y else 0.0)
        )
        if has_explicit_emp_rmd_ytd_y:
            rem_ira_y = _max0(ira_after_qcd_y - ira_cash_ytd_y)
            rem_emp_y = _max0(gross_emp_rmd_y - emp_cash_ytd_y)
        else:
            rem_ira_y = _max0(ira_after_qcd_y - rmd_ytd_y)
            rem_emp_y = _max0(gross_emp_rmd_y - _max0(rmd_ytd_y - ira_after_qcd_y))

        if clamp_to_balance:
            forced_ira_rmd_p = _min2(ira_p_post_qcd, rem_ira_p)
            forced_emp_rmd_p = _min2(emp_p_post_qcd, rem_emp_p)
            forced_ira_rmd_y = _min2(ira_y_post_qcd, rem_ira_y)
            forced_emp_rmd_y = _min2(emp_y_post_qcd, rem_emp_y)
            if use_ytd_p:
                unmet_ira_p = _max0(rem_ira_p - forced_ira_rmd_p)
                rolled_in_emp_p = _max0(curr_emp_start_p - _max0(raw_emp_base_prim - emp_cash_ytd_p))
                recap_emp_p = _min2(
                    _max0(emp_p_post_qcd - forced_emp_rmd_p),
                    _min2(rolled_in_emp_p, unmet_ira_p),
                )
                forced_emp_rmd_p = forced_emp_rmd_p + recap_emp_p
            if use_ytd_y:
                unmet_ira_y = _max0(rem_ira_y - forced_ira_rmd_y)
                rolled_in_emp_y = _max0(curr_emp_start_y - _max0(raw_emp_base_yng - emp_cash_ytd_y))
                recap_emp_y = _min2(
                    _max0(emp_y_post_qcd - forced_emp_rmd_y),
                    _min2(rolled_in_emp_y, unmet_ira_y),
                )
                forced_emp_rmd_y = forced_emp_rmd_y + recap_emp_y
        else:
            forced_ira_rmd_p = rem_ira_p
            forced_emp_rmd_p = rem_emp_p
            forced_ira_rmd_y = rem_ira_y
            forced_emp_rmd_y = rem_emp_y

    ira_primary_after_rmd = _max0(ira_p_post_qcd - forced_ira_rmd_p)
    emp_primary_after_rmd = _max0(emp_p_post_qcd - forced_emp_rmd_p)
    ira_younger_after_rmd = _max0(ira_y_post_qcd - forced_ira_rmd_y)
    emp_younger_after_rmd = _max0(emp_y_post_qcd - forced_emp_rmd_y)

    forced_rmd_primary = forced_ira_rmd_p + forced_emp_rmd_p
    forced_rmd_younger = forced_ira_rmd_y + forced_emp_rmd_y
    t_primary_after_rmd = ira_primary_after_rmd + emp_primary_after_rmd
    t_younger_after_rmd = ira_younger_after_rmd + emp_younger_after_rmd

    if return_employer_split:
        return (
            actual_qcd_prim,
            actual_qcd_yng,
            qcd_fallback_spend,
            forced_rmd_primary,
            forced_rmd_younger,
            t_primary_after_rmd,
            t_younger_after_rmd,
            emp_primary_after_rmd,
            emp_younger_after_rmd,
        )
    return (
        actual_qcd_prim,
        actual_qcd_yng,
        qcd_fallback_spend,
        forced_rmd_primary,
        forced_rmd_younger,
        t_primary_after_rmd,
        t_younger_after_rmd,
    )


def compute_annual_beneficiary_rmds(
    state: AccountState,
    profile: TaxPlanningProfile,
    tax_year: int,
    r_trad: float,
    r_roth: float,
    ben_rmd_base_overrides: Optional[Tuple[Tuple[int, float], ...]] = None,
    year_offset: int = 1,
) -> Tuple[List[BeneficiaryAccountWork], float, float]:
    """
    Grows each Beneficiary IRA account and computes IRS Table I / Year-10 mandatory distributions.
    On `year_offset == 0`, offsets non-final annual RMDs by `spec.ytd_rmd_withdrawn` and
    `spec.eligible_ytd_qcd_distributed` so already-taken YTD RMDs are not double-withdrawn.
    """
    if not profile.beneficiary_specs:
        return [], 0.0, 0.0

    bal_map = dict(state.beneficiary_balances)
    base_ovr_map = dict(ben_rmd_base_overrides) if ben_rmd_base_overrides else {}
    sorted_specs = sorted(
        profile.beneficiary_specs,
        key=lambda s: (
            0 if s.final_year is not None else 1,
            s.final_year if s.final_year is not None else 999999,
            s.account_id,
        ),
    )

    records: List[BeneficiaryAccountWork] = []
    ben_mandatory_rmd = 0.0
    ben_roth_mandatory = 0.0
    for spec in sorted_specs:
        start_b = max(0.0, float(bal_map.get(spec.account_id, 0.0)))
        r_acct = r_trad if spec.tax_type == ACCOUNT_TYPE_TRADITIONAL else r_roth
        grown_b = max(0.0, start_b * (1.0 + r_acct))
        ben_by = profile.beneficiary_birth_year_for(spec.owner, spec.beneficiary_birth_year)
        divisor = calculate_beneficiary_rmd_divisor(
            rule=spec.rule,
            tax_year=tax_year,
            beneficiary_birth_year=ben_by,
            death_year=spec.death_year,
            final_year=spec.final_year,
            recalc_spouse=spec.recalc_spouse,
            initial_divisor_override=spec.initial_divisor_override,
        )
        is_final = bool(spec.final_year is not None and tax_year >= spec.final_year)
        if grown_b <= 1e-9 or divisor is None:
            mandatory = 0.0
        elif is_final or divisor <= 1.0 + 1e-9:
            mandatory = grown_b
        else:
            ytd_ben_off = (
                (spec.ytd_rmd_withdrawn + spec.eligible_ytd_qcd_distributed)
                if year_offset == 0
                else 0.0
            )
            rmd_base = float(base_ovr_map.get(spec.account_id, start_b + ytd_ben_off))
            full_ben_rmd = max(0.0, rmd_base) / divisor
            mandatory = min(grown_b, max(0.0, full_ben_rmd - ytd_ben_off))
        rem_b = max(0.0, grown_b - mandatory)
        if rem_b <= 1e-9:
            mandatory = grown_b
            rem_b = 0.0
        records.append(
            BeneficiaryAccountWork(
                spec=spec,
                start_bal=start_b,
                grown_bal=grown_b,
                divisor=divisor,
                mandatory_rmd=mandatory,
                voluntary_draw=0.0,
                rem_bal=rem_b,
                is_final_year=is_final,
            )
        )
        if spec.tax_type == ACCOUNT_TYPE_ROTH:
            ben_roth_mandatory += mandatory
        else:
            ben_mandatory_rmd += mandatory
    return records, ben_mandatory_rmd, ben_roth_mandatory


def step_beneficiary_accounts(
    state: AccountState,
    profile: TaxPlanningProfile,
    tax_year: int,
    r_trad: float,
    r_roth: float,
    planned_ben_trad_withdrawal: float = 0.0,
    ben_rmd_base_overrides: Optional[Tuple[Tuple[int, float], ...]] = None,
    year_offset: Optional[int] = None,
) -> Tuple[List[BeneficiaryAccountWork], float, float, float, float, float]:
    """
    Grows each Beneficiary IRA account, computes IRS Table I / Year-10 mandatory distributions,
    and allocates voluntary Beneficiary Traditional draws Earliest-Deadline-First (`final_year ASC`,
    lifetime stretch last). Never permits Roth conversions from Beneficiary accounts.

    Returns `(work_records, ben_mandatory_rmd, ben_voluntary_draw, ben_roth_mandatory,
              rem_ben_trad, rem_ben_roth)`.
    """
    eff_yr_off = (
        int(year_offset)
        if year_offset is not None
        else (0 if ben_rmd_base_overrides is not None else 1)
    )
    records, ben_mandatory_rmd, ben_roth_mandatory = compute_annual_beneficiary_rmds(
        state=state,
        profile=profile,
        tax_year=tax_year,
        r_trad=r_trad,
        r_roth=r_roth,
        ben_rmd_base_overrides=ben_rmd_base_overrides,
        year_offset=eff_yr_off,
    )
    if not records:
        return [], 0.0, 0.0, 0.0, 0.0, 0.0

    # Allocate voluntary Beneficiary Traditional draw in EDF order
    vol_rem = max(0.0, float(planned_ben_trad_withdrawal))
    ben_voluntary_draw = 0.0
    if vol_rem > 0.0:
        for rec in records:
            if rec.spec.tax_type != ACCOUNT_TYPE_TRADITIONAL or rec.rem_bal <= 0.0:
                continue
            take = min(vol_rem, rec.rem_bal)
            rec.voluntary_draw += take
            rec.rem_bal = max(0.0, rec.rem_bal - take)
            vol_rem -= take
            ben_voluntary_draw += take
            if vol_rem <= 1e-9:
                break

    rem_ben_trad = sum(
        rec.rem_bal for rec in records if rec.spec.tax_type == ACCOUNT_TYPE_TRADITIONAL
    )
    rem_ben_roth = sum(
        rec.rem_bal for rec in records if rec.spec.tax_type == ACCOUNT_TYPE_ROTH
    )
    return records, ben_mandatory_rmd, ben_voluntary_draw, ben_roth_mandatory, rem_ben_trad, rem_ben_roth


def draw_beneficiary_extra(
    records: List[BeneficiaryAccountWork],
    tax_type: str,
    amount: float,
) -> float:
    """Draws up to `amount` from remaining Beneficiary accounts of `tax_type` in EDF order."""
    rem_need = max(0.0, float(amount))
    drawn = 0.0
    if rem_need <= 0.0 or not records:
        return 0.0
    for rec in records:
        if rec.spec.tax_type != tax_type or rec.rem_bal <= 0.0:
            continue
        take = min(rem_need, rec.rem_bal)
        rec.voluntary_draw += take
        rec.rem_bal = max(0.0, rec.rem_bal - take)
        rem_need -= take
        drawn += take
        if rem_need <= 1e-9:
            break
    return drawn


def finalize_beneficiary_step(
    records: List[BeneficiaryAccountWork],
    *,
    depleted: bool = False,
) -> Tuple[
    Tuple[Tuple[int, float], ...],
    Tuple[int, ...],
    Tuple[BeneficiaryAccountYearFlow, ...],
    float,
    float,
    float,
    float,
    float,
]:
    """Finalizes per-account Beneficiary balances, flows, and aggregate sums."""
    if not records:
        return (), (), (), 0.0, 0.0, 0.0, 0.0, 0.0
    next_bals: List[Tuple[int, float]] = []
    roth_ids: List[int] = []
    flows: List[BeneficiaryAccountYearFlow] = []
    end_trad = 0.0
    end_roth = 0.0
    tot_mand_trad = 0.0
    tot_vol_trad = 0.0
    tot_roth_draw = 0.0
    for rec in records:
        end_b = 0.0 if depleted else max(0.0, rec.rem_bal)
        vol_d = (
            max(0.0, rec.grown_bal - rec.mandatory_rmd) if depleted else rec.voluntary_draw
        )
        tot_d = rec.mandatory_rmd + vol_d
        next_bals.append((rec.spec.account_id, end_b))
        if rec.spec.tax_type == ACCOUNT_TYPE_ROTH:
            roth_ids.append(rec.spec.account_id)
            end_roth += end_b
            tot_roth_draw += tot_d
        else:
            end_trad += end_b
            tot_mand_trad += rec.mandatory_rmd
            tot_vol_trad += vol_d
        flows.append(
            BeneficiaryAccountYearFlow(
                account_id=rec.spec.account_id,
                name=rec.spec.name,
                owner=rec.spec.owner,
                tax_type=rec.spec.tax_type,
                rule=rec.spec.rule,
                divisor=rec.divisor,
                start_bal=rec.start_bal,
                mandatory_rmd=rec.mandatory_rmd,
                voluntary_draw=vol_d,
                total_draw=tot_d,
                end_bal=end_b,
                is_final_year=rec.is_final_year,
            )
        )
    return (
        tuple(next_bals),
        tuple(roth_ids),
        tuple(flows),
        end_trad,
        end_roth,
        tot_mand_trad,
        tot_vol_trad,
        tot_roth_draw,
    )


def allocate_two_owner_trad_flows(
    vol_non_conv: float,
    actual_c: float,
    t_primary_after_rmd: float,
    t_younger_after_rmd: float,
    owner_age_prim: int,
    owner_age_yng: int,
    prim_sepp: Optional[OwnerSeppSchedule],
    yng_sepp: Optional[OwnerSeppSchedule],
    prefer_spouse_when_tied: bool,
    primary_sepp_ytd: float = 0.0,
    younger_sepp_ytd: float = 0.0,
    max_conv_prim: Optional[float] = None,
    max_conv_yng: Optional[float] = None,
) -> Tuple[float, float, float, float]:
    """
    Allocates `(vol_non_conv, actual_c)` across `(primary, younger)` post-RMD Traditional balances:
      1. Satisfy each owner's mandatory fixed Rule 72(t) SEPP distribution from their own IRA first.
      2. Allocate voluntary non-SEPP draws and Roth conversions in statutory cost order:
         - Penalty-free (`age >= 60`) and NOT in an active SEPP lock-in (`tier 0`)
         - Under-60 non-SEPP (`tier 1`, 10% current penalty without retroactive recapture)
         - Active SEPP lock-in (`tier 2`, last resort; modifies series under IRC §72(t)(4))
    """
    req_prim = (
        prim_sepp.required_distribution(
            owner_age_prim, t_primary_after_rmd, ytd_withdrawn=primary_sepp_ytd
        )
        if prim_sepp is not None
        else 0.0
    )
    req_yng = (
        yng_sepp.required_distribution(
            owner_age_yng, t_younger_after_rmd, ytd_withdrawn=younger_sepp_ytd
        )
        if yng_sepp is not None
        else 0.0
    )

    vol_rem = max(0.0, float(vol_non_conv))
    vol_prim = min(vol_rem, req_prim)
    vol_rem -= vol_prim
    vol_yng = min(vol_rem, req_yng)
    vol_rem -= vol_yng

    rem_prim = max(0.0, t_primary_after_rmd - vol_prim)
    rem_yng = max(0.0, t_younger_after_rmd - vol_yng)

    prim_locked = bool(prim_sepp is not None and prim_sepp.is_in_lock_in(owner_age_prim))
    yng_locked = bool(yng_sepp is not None and yng_sepp.is_in_lock_in(owner_age_yng))
    tier_prim = 2 if prim_locked else (0 if owner_age_prim >= ROTH_PENALTY_FREE_AGE else 1)
    tier_yng = 2 if yng_locked else (0 if owner_age_yng >= ROTH_PENALTY_FREE_AGE else 1)

    prim_first = (tier_prim < tier_yng) or (tier_prim == tier_yng and not prefer_spouse_when_tied)

    if vol_rem > 0.0:
        if prim_first:
            add_p = min(vol_rem, rem_prim)
            vol_prim += add_p
            rem_prim -= add_p
            vol_rem -= add_p
            add_y = min(vol_rem, rem_yng)
            vol_yng += add_y
            rem_yng -= add_y
        else:
            add_y = min(vol_rem, rem_yng)
            vol_yng += add_y
            rem_yng -= add_y
            vol_rem -= add_y
            add_p = min(vol_rem, rem_prim)
            vol_prim += add_p
            rem_prim -= add_p

    cap_c_prim = (
        rem_prim
        if max_conv_prim is None
        else min(rem_prim, max(0.0, float(max_conv_prim) - max(0.0, vol_prim - req_prim)))
    )
    cap_c_yng = (
        rem_yng
        if max_conv_yng is None
        else min(rem_yng, max(0.0, float(max_conv_yng) - max(0.0, vol_yng - req_yng)))
    )
    conv_rem = max(0.0, float(actual_c))
    if prim_first:
        conv_prim = min(conv_rem, cap_c_prim)
        conv_yng = min(max(0.0, conv_rem - conv_prim), cap_c_yng)
    else:
        conv_yng = min(conv_rem, cap_c_yng)
        conv_prim = min(max(0.0, conv_rem - conv_yng), cap_c_prim)

    return vol_prim, vol_yng, conv_prim, conv_yng


def advance_owner_sepp_schedules(
    prim_sepp: Optional[OwnerSeppSchedule],
    sp_sepp: Optional[OwnerSeppSchedule],
    row: AnnualTrajectoryRow,
    profile: TaxPlanningProfile,
    primary_rmd_exempt_bal: float = 0.0,
    younger_rmd_exempt_bal: float = 0.0,
    primary_rmd_base_override: Optional[float] = None,
    younger_rmd_base_override: Optional[float] = None,
    primary_emp_rmd_base_override: Optional[float] = None,
    younger_emp_rmd_base_override: Optional[float] = None,
    primary_qcd_ytd: float = 0.0,
    younger_qcd_ytd: float = 0.0,
    primary_rmd_ytd: float = 0.0,
    younger_rmd_ytd: float = 0.0,
    primary_emp_rmd_ytd: Optional[float] = None,
    younger_emp_rmd_ytd: Optional[float] = None,
    primary_roth_converted_ytd: float = 0.0,
    younger_roth_converted_ytd: float = 0.0,
    primary_sepp_ytd: float = 0.0,
    younger_sepp_ytd: float = 0.0,
    apply_ytd_offsets: bool = False,
) -> Tuple[Optional[OwnerSeppSchedule], Optional[OwnerSeppSchedule]]:
    """Advances per-owner `OwnerSeppSchedule` state (`prior_exempt_total` / `busted`) across one step."""
    if not profile.enable_sepp or (prim_sepp is None and sp_sepp is None):
        return None, None

    age = row.age
    _eff_fs, _eff_hh, stat_age, _stat_birth_year, prim_alive, sp_alive = profile.survivor_status_at(age)
    is_mfj_struct = profile.is_mfj
    spouse_age = row.spouse_age if row.spouse_age is not None else profile.spouse_age_at(age)
    is_survivor_single = bool(is_mfj_struct and (prim_alive != sp_alive))

    eff_start_prim = row.start_trad_primary_bal if is_mfj_struct else row.start_trad_bal
    eff_start_yng = row.start_trad_younger_bal if is_mfj_struct else 0.0
    t_primary_grown = max(0.0, eff_start_prim * (1.0 + row.r_trad))
    t_younger_grown = max(0.0, eff_start_yng * (1.0 + row.r_trad))

    owner_age_prim = stat_age if is_survivor_single else age
    owner_age_yng = (
        stat_age
        if is_survivor_single
        else (spouse_age if spouse_age is not None else age)
    )
    pen_age_prim = ROTH_PENALTY_FREE_AGE if not prim_alive else owner_age_prim
    pen_age_yng = ROTH_PENALTY_FREE_AGE if (is_mfj_struct and not sp_alive) else owner_age_yng

    if row.qcd_primary > 0.0 or row.qcd_younger > 0.0:
        p1_qcd = row.qcd_primary
        p2_qcd = row.qcd_younger if is_mfj_struct else 0.0
    elif row.qcd_distribution > 0.0:
        if not is_mfj_struct:
            p1_qcd = row.qcd_distribution
            p2_qcd = 0.0
        elif owner_age_prim >= QCD_ELIGIBLE_AGE and owner_age_yng < QCD_ELIGIBLE_AGE:
            p1_qcd = row.qcd_distribution
            p2_qcd = 0.0
        elif owner_age_yng >= QCD_ELIGIBLE_AGE and owner_age_prim < QCD_ELIGIBLE_AGE:
            p1_qcd = 0.0
            p2_qcd = row.qcd_distribution
        else:
            p1_qcd = row.qcd_distribution
            p2_qcd = 0.0
    else:
        p1_qcd = 0.0
        p2_qcd = 0.0

    (
        actual_qcd_prim,
        actual_qcd_yng,
        _qcd_fb,
        _forced_rmd_primary,
        _forced_rmd_younger,
        t_primary_after_rmd,
        t_younger_after_rmd,
    ) = compute_personal_qcd_and_rmd_step(
        t_primary_grown=t_primary_grown,
        t_younger_grown=t_younger_grown,
        eff_start_prim=eff_start_prim,
        eff_start_yng=eff_start_yng,
        age=age,
        spouse_age=spouse_age,
        profile=profile,
        planned_qcd_primary=p1_qcd,
        planned_qcd_younger=p2_qcd,
        primary_qcd_ytd=primary_qcd_ytd,
        younger_qcd_ytd=younger_qcd_ytd,
        primary_rmd_ytd=primary_rmd_ytd,
        younger_rmd_ytd=younger_rmd_ytd,
        primary_emp_rmd_ytd=primary_emp_rmd_ytd,
        younger_emp_rmd_ytd=younger_emp_rmd_ytd,
        primary_roth_converted_ytd=primary_roth_converted_ytd,
        younger_roth_converted_ytd=younger_roth_converted_ytd,
        primary_sepp_ytd=primary_sepp_ytd,
        younger_sepp_ytd=younger_sepp_ytd,
        primary_rmd_exempt_bal=primary_rmd_exempt_bal,
        younger_rmd_exempt_bal=younger_rmd_exempt_bal,
        primary_rmd_base_override=primary_rmd_base_override,
        younger_rmd_base_override=younger_rmd_base_override,
        primary_emp_rmd_base_override=primary_emp_rmd_base_override,
        younger_emp_rmd_base_override=younger_emp_rmd_base_override,
        apply_ytd_offsets=apply_ytd_offsets,
    )

    eff_prim_sepp = prim_sepp if prim_alive else None
    eff_yng_sepp = sp_sepp if (is_mfj_struct and sp_alive) else None

    older_is_spouse = bool(
        is_mfj_struct
        and not is_survivor_single
        and spouse_age is not None
        and (
            spouse_age > age
            or (
                spouse_age == age
                and profile.spouse_birth_year_at(age, spouse_age) < profile.birth_year
            )
        )
    )
    vol_prim, vol_yng, conv_prim, conv_yng = allocate_two_owner_trad_flows(
        vol_non_conv=row.w_trad + row.paid_trad,
        actual_c=row.actual_conversion,
        t_primary_after_rmd=t_primary_after_rmd,
        t_younger_after_rmd=t_younger_after_rmd,
        owner_age_prim=pen_age_prim,
        owner_age_yng=pen_age_yng,
        prim_sepp=eff_prim_sepp,
        yng_sepp=eff_yng_sepp,
        prefer_spouse_when_tied=older_is_spouse,
        primary_sepp_ytd=primary_sepp_ytd,
        younger_sepp_ytd=younger_sepp_ytd,
    )

    next_prim: Optional[OwnerSeppSchedule] = None
    if eff_prim_sepp is not None:
        _, next_prim = evaluate_owner_sepp_step(
            schedule=eff_prim_sepp,
            owner_age=owner_age_prim,
            owner_voluntary_trad_draw=vol_prim,
            owner_conversion=conv_prim,
            owner_avail_after_rmd=t_primary_after_rmd,
            owner_sepp_ytd=primary_sepp_ytd,
            owner_qcd_outflow=actual_qcd_prim,
        )
    next_sp: Optional[OwnerSeppSchedule] = None
    if eff_yng_sepp is not None:
        _, next_sp = evaluate_owner_sepp_step(
            schedule=eff_yng_sepp,
            owner_age=owner_age_yng,
            owner_voluntary_trad_draw=vol_yng,
            owner_conversion=conv_yng,
            owner_avail_after_rmd=t_younger_after_rmd,
            owner_sepp_ytd=younger_sepp_ytd,
            owner_qcd_outflow=actual_qcd_yng,
        )
    return next_prim, next_sp


def resolve_state_top_ltcg_rate(
    active_state: str,
    eff_fs: str,
    profile: TaxPlanningProfile,
) -> float:
    """Resolves the active state + local top marginal rate applicable to long-term capital gains."""
    if profile.flat_state_tax_rate_override is not None:
        return max(0.0, float(profile.flat_state_tax_rate_override) / 100.0)
    st_code = str(active_state or "").strip().upper()
    if st_code in NO_INCOME_TAX_STATES:
        return 0.0
    local_dec = max(0.0, float(profile.local_tax_rate) / 100.0)
    if st_code == "US":
        return max(0.0, float(profile.state_tax_rate) / 100.0) + local_dec
    st_rule = STATE_TAX_RULES.get(st_code)
    cg_inc = max(0.0, 1.0 - float(st_rule.ltcg_exclusion_pct)) if st_rule is not None else 1.0
    return max(0.0, float(get_state_top_marginal_rate(st_code, eff_fs)) * cg_inc + local_dec)


def compute_zero_tax_taxable_harvest_cap(
    *,
    curr_taxable: float,
    curr_basis: float,
    base_gross_ord: float,
    taxable_interest: float,
    existing_ltcg: float,
    ss_income: float,
    eff_fs: str,
    eff_hh_size: int,
    num_seniors: int,
    active_state: str,
    cal_year: int,
    profile: TaxPlanningProfile,
    r_roth: float,
    base_sched_a: Optional[ScheduleADeductionInputs] = None,
) -> float:
    """
    Computes the maximum `Taxable` principal harvestable under `preserve_taxable_for_stepup=True`
    at `$0` federal LTCG tax without triggering IRC §86 taxable-SS ordinary tax or Senior-Bonus
    phaseout tax, without breaching `400%` FPL ACA or eroding ACA PTC subsidies above the 10-year
    Roth heir bonus, without crossing deflated `3.8%` NIIT, and returning `0.0` whenever state
    LTCG drag `gain_frac * top_state_rate` exceeds `max(0.0, dp_roth_factor - 1.0)`.
    """
    if curr_taxable <= 1e-9:
        return 0.0
    lot_basis_ratio = max(0.0, curr_basis / curr_taxable)
    gain_frac = max(0.0, 1.0 - min(1.0, lot_basis_ratio))
    if gain_frac <= 1e-9:
        return curr_taxable

    dp_roth_factor = (
        1.0
        if profile.optimization_goal == OPTIMIZATION_GOAL_SELF
        else float(roth_inheritance_value_factor(r_roth, profile.legacy_tax_rate, years=10))
    )
    roth_bonus = max(0.0, dp_roth_factor - 1.0)
    top_state_rate = resolve_state_top_ltcg_rate(active_state, eff_fs, profile)
    max_extra_cg = curr_taxable * gain_frac

    if gain_frac * top_state_rate > roth_bonus:
        if active_state == "WA":
            wa_room = max(0.0, WA_LTCG_STANDARD_DEDUCTION - MARGIN - existing_ltcg)
            if wa_room <= 1e-6:
                return 0.0
            max_extra_cg = min(max_extra_cg, wa_room)
        else:
            return 0.0

    num_aca = max(0, eff_hh_size - num_seniors)
    mkt_hh = float(profile.per_person_aca_premium) * num_aca
    if num_aca > 0 and mkt_hh > 0.0 and eff_fs != FILING_STATUS_MARRIED_SEP:
        fpl_400 = 4.0 * calculate_fpl(eff_hh_size, active_state)
        base_aca_magi = base_gross_ord + ss_income + existing_ltcg
        if base_aca_magi <= fpl_400:
            med_floor = calculate_medicaid_magi_threshold(eff_hh_size, active_state)
            if base_aca_magi >= med_floor:
                sub_0, _ = calculate_aca_subsidy(base_aca_magi, eff_hh_size, active_state, mkt_hh)
                probe_m = min(fpl_400, base_aca_magi + 100.0)
                sub_1, _ = calculate_aca_subsidy(probe_m, eff_hh_size, active_state, mkt_hh)
                aca_slope = max(0.0, sub_0 - sub_1) / max(1.0, probe_m - base_aca_magi)
                if gain_frac * (aca_slope + top_state_rate) > roth_bonus:
                    return 0.0
                max_extra_cg = min(max_extra_cg, max(0.0, fpl_400 - MARGIN - base_aca_magi))
            elif profile.avoid_medicaid:
                floor_target = med_floor + profile.medicaid_margin
                if gain_frac * (0.0996 + top_state_rate) > roth_bonus:
                    max_extra_cg = min(max_extra_cg, max(0.0, floor_target - base_aca_magi))
                else:
                    max_extra_cg = min(max_extra_cg, max(0.0, fpl_400 - MARGIN - base_aca_magi))
            else:
                return 0.0

    deflator = get_statutory_deflator(tax_year=cal_year, inflation_rate=profile.inflation_rate)
    niit_thresh = NIIT_THRESHOLDS[eff_fs] / deflator
    eff_int = max(0.0, min(base_gross_ord, taxable_interest))
    non_int_ord = max(0.0, base_gross_ord - eff_int)
    t_ss_0 = calculate_taxable_ss(
        base_gross_ord + existing_ltcg,
        ss_income,
        eff_fs,
        tax_year=cal_year,
        inflation_rate=profile.inflation_rate,
    )
    agi_0 = base_gross_ord + t_ss_0 + existing_ltcg
    if agi_0 >= niit_thresh - MARGIN:
        return 0.0
    max_extra_cg = min(max_extra_cg, max(0.0, niit_thresh - MARGIN - agi_0))

    eff_sr = min(num_seniors, 2 if eff_fs == FILING_STATUS_MARRIED_JOINT else 1) if num_seniors > 0 else 0
    std_plus_65 = STANDARD_DEDUCTION[eff_fs] + (AGE_65_ADD_ON[eff_fs] * eff_sr if eff_sr > 0 else 0.0)
    sr_b0 = (
        calculate_senior_bonus(
            agi_0,
            eff_fs,
            eff_sr,
            tax_year=cal_year,
            extend_senior_bonus=profile.extend_senior_bonus,
            inflation_rate=profile.inflation_rate,
        )
        if eff_sr > 0
        else 0.0
    )
    item_0 = (
        float(
            compute_schedule_a_itemized_deduction(
                agi_0,
                0.0,
                filing_status=eff_fs,
                schedule_a=base_sched_a,
                tax_year=cal_year,
                extend_salt_cap=profile.extend_salt_cap,
                inflation_rate=profile.inflation_rate,
            )
        )
        if base_sched_a is not None
        else 0.0
    )
    ded_0 = max(std_plus_65, item_0) + sr_b0
    cg_lim0 = CAPITAL_GAINS_TAX_BRACKETS[eff_fs][0][1]
    top_stack_0 = agi_0 - ded_0
    if top_stack_0 >= cg_lim0 - MARGIN:
        return 0.0
    cg_ub = min(max_extra_cg, max(0.0, cg_lim0 - MARGIN - top_stack_0))
    if cg_ub <= 1e-6:
        return 0.0

    if ss_income <= 0.0 and sr_b0 <= 0.0 and base_sched_a is None:
        return min(curr_taxable, max(0.0, cg_ub / gain_frac))

    fed_0, _ = calculate_federal_tax(
        ordinary_income=non_int_ord,
        ss_benefit=ss_income,
        capital_gains=existing_ltcg,
        taxable_interest=eff_int,
        filing_status=eff_fs,
        num_seniors=num_seniors,
        tax_year=cal_year,
        extend_senior_bonus=profile.extend_senior_bonus,
        inflation_rate=profile.inflation_rate,
        schedule_a=base_sched_a,
        extend_salt_cap=profile.extend_salt_cap,
    )
    fed_ub, _ = calculate_federal_tax(
        ordinary_income=non_int_ord,
        ss_benefit=ss_income,
        capital_gains=existing_ltcg + cg_ub,
        taxable_interest=eff_int,
        filing_status=eff_fs,
        num_seniors=num_seniors,
        tax_year=cal_year,
        extend_senior_bonus=profile.extend_senior_bonus,
        inflation_rate=profile.inflation_rate,
        schedule_a=base_sched_a,
        extend_salt_cap=profile.extend_salt_cap,
    )
    if fed_ub <= fed_0 + 1e-4:
        return min(curr_taxable, max(0.0, cg_ub / gain_frac))

    lo, hi, best_cg = 0.0, cg_ub, 0.0
    for _ in range(18):
        mid = 0.5 * (lo + hi)
        fed_m, _ = calculate_federal_tax(
            ordinary_income=non_int_ord,
            ss_benefit=ss_income,
            capital_gains=existing_ltcg + mid,
            taxable_interest=eff_int,
            filing_status=eff_fs,
            num_seniors=num_seniors,
            tax_year=cal_year,
            extend_senior_bonus=profile.extend_senior_bonus,
            inflation_rate=profile.inflation_rate,
            schedule_a=base_sched_a,
            extend_salt_cap=profile.extend_salt_cap,
        )
        if fed_m <= fed_0 + 1e-4:
            best_cg = mid
            lo = mid
        else:
            hi = mid
    return min(curr_taxable, max(0.0, best_cg / gain_frac))


def execute_step4_spending_drawdown(
    *,
    cash_needed: float,
    curr_hsa: float,
    year_med_outflow: float,
    curr_taxable: float,
    curr_basis: float,
    curr_roth: float,
    curr_ben_roth: float,
    curr_ben_trad: float,
    curr_trad: float,
    ben_records: List[BeneficiaryAccountWork],
    ben_vol_draw: float,
    preserve_taxable_for_stepup: bool = False,
    zero_tax_taxable_cap: float = 0.0,
    penalty_free_roth_cap: float = 0.0,
) -> Tuple[
    float, float, float, float, float, float, float, float,
    float, float, float, float, float, float, float, float,
]:
    """
    Executes Step 4 living-expense drawdown across tax buckets.
    When `preserve_taxable_for_stepup == False`: `HSA(med) -> Taxable -> Roth -> Ben Roth -> Ben Trad -> Trad -> HSA(non-med)`.
    When `preserve_taxable_for_stepup == True`: `HSA(med) -> 0%-LTCG Taxable -> penalty-free Roth -> Ben Roth -> 15%+ Taxable -> <60 unseasoned Roth -> Ben Trad -> Trad -> HSA(non-med)`.
    """
    w_taxable = 0.0
    w_roth = 0.0
    w_hsa_med = 0.0
    w_hsa_nonmed = 0.0
    draw_trad_spend = 0.0
    realized_ltcg = 0.0

    if cash_needed > 0.0 and curr_hsa > 0.0 and year_med_outflow > 0.0:
        w_hsa_med = min(curr_hsa, cash_needed, year_med_outflow)
        curr_hsa = max(0.0, curr_hsa - w_hsa_med)
        cash_needed -= w_hsa_med
    rem_med_outflow = max(0.0, year_med_outflow - w_hsa_med)

    # Intentional simplification (<1% impact): Taxable sales realize account-wide proportional
    # Average Cost basis (1 - curr_basis / curr_taxable) to preserve pure-register parsimony
    # without SpecID/HIFO tax-lot ledgers.
    def _draw_taxable_slice(max_slice: float) -> None:
        nonlocal cash_needed, curr_taxable, curr_basis, w_taxable, realized_ltcg
        if cash_needed <= 0.0 or curr_taxable <= 0.0 or max_slice <= 0.0:
            return
        d_tax = min(curr_taxable, max_slice, cash_needed)
        lot_ratio = max(0.0, curr_basis / curr_taxable)
        b_drawn = min(curr_basis, d_tax * lot_ratio)
        cg_slice = max(0.0, d_tax - b_drawn)
        w_taxable += d_tax
        realized_ltcg += 0.0 if cg_slice < 1e-9 else cg_slice
        curr_taxable = max(0.0, curr_taxable - d_tax)
        curr_basis = 0.0 if curr_taxable <= 1e-9 else max(0.0, curr_basis - b_drawn)
        cash_needed -= d_tax

    if not preserve_taxable_for_stepup:
        _draw_taxable_slice(curr_taxable)
        if cash_needed > 0.0 and curr_roth > 0.0:
            w_roth = min(curr_roth, cash_needed)
            curr_roth = max(0.0, curr_roth - w_roth)
            cash_needed -= w_roth
        if cash_needed > 0.0 and curr_ben_roth > 0.0:
            d_br = draw_beneficiary_extra(ben_records, ACCOUNT_TYPE_ROTH, cash_needed)
            curr_ben_roth = max(0.0, curr_ben_roth - d_br)
            cash_needed -= d_br
    else:
        _draw_taxable_slice(zero_tax_taxable_cap)
        if cash_needed > 0.0 and curr_roth > 0.0 and penalty_free_roth_cap > 0.0:
            d_r_pf = min(curr_roth, penalty_free_roth_cap, cash_needed)
            w_roth += d_r_pf
            curr_roth = max(0.0, curr_roth - d_r_pf)
            cash_needed -= d_r_pf
        if cash_needed > 0.0 and curr_ben_roth > 0.0:
            d_br = draw_beneficiary_extra(ben_records, ACCOUNT_TYPE_ROTH, cash_needed)
            curr_ben_roth = max(0.0, curr_ben_roth - d_br)
            cash_needed -= d_br
        _draw_taxable_slice(curr_taxable)
        if cash_needed > 0.0 and curr_roth > 0.0:
            d_r_rem = min(curr_roth, cash_needed)
            w_roth += d_r_rem
            curr_roth = max(0.0, curr_roth - d_r_rem)
            cash_needed -= d_r_rem

    if realized_ltcg < 1e-9:
        realized_ltcg = 0.0

    if cash_needed > 0.0 and curr_ben_trad > 0.0:
        d_bt = draw_beneficiary_extra(ben_records, ACCOUNT_TYPE_TRADITIONAL, cash_needed)
        curr_ben_trad = max(0.0, curr_ben_trad - d_bt)
        ben_vol_draw += d_bt
        cash_needed -= d_bt

    if cash_needed > 0.0 and curr_trad > 0.0:
        draw_trad_spend = min(curr_trad, cash_needed)
        curr_trad = max(0.0, curr_trad - draw_trad_spend)
        cash_needed -= draw_trad_spend

    if cash_needed > 0.0 and curr_hsa > 0.0:
        w_hsa_nonmed = min(curr_hsa, cash_needed)
        curr_hsa = max(0.0, curr_hsa - w_hsa_nonmed)
        cash_needed -= w_hsa_nonmed

    return (
        cash_needed,
        curr_hsa,
        curr_taxable,
        curr_basis,
        curr_roth,
        curr_ben_roth,
        curr_ben_trad,
        curr_trad,
        ben_vol_draw,
        w_taxable,
        w_roth,
        w_hsa_med,
        w_hsa_nonmed,
        draw_trad_spend,
        realized_ltcg,
        rem_med_outflow,
    )


def build_stage2_post60_stepup_pivots(
    *,
    acct_state: AccountState,
    stepup_zero_inputs: YearCashFlowInputs,
    stepup_row_0: AnnualTrajectoryRow,
    profile: TaxPlanningProfile,
    avail_post60_extra: float,
    s1_tw_hint: Optional[float],
    statutory_cliff_magis: Sequence[float],
    pre_eval_actions: Dict[Tuple[float, float, float, bool], Tuple[AccountState, AnnualTrajectoryRow]],
    eval_step_fn: Callable[[AccountState, YearCashFlowInputs, TaxPlanningProfile], Tuple[AccountState, AnnualTrajectoryRow]],
    eval_step_once_fn: Callable[[AccountState, YearCashFlowInputs, TaxPlanningProfile], Tuple[AccountState, AnnualTrajectoryRow]],
    do_conversions: bool = True,
) -> Tuple[List[float], Set[float]]:
    """
    Resolves deduplicated post-60 proactive `planned_trad_withdrawal` pivots `(dedup_tw, cover_set)`
    under `preserve_taxable_for_stepup=True` (bisecting full-cover LTCG/Roth pivots plus interior
    statutory MAGI cliffs strictly below the full-cover ceiling).
    """
    if avail_post60_extra < 0.0:
        raise ValueError(f"avail_post60_extra must be >= 0.0; got {avail_post60_extra}.")
    if (
        avail_post60_extra <= 1.0
        or (stepup_row_0.w_taxable + stepup_row_0.paid_taxable + stepup_row_0.w_roth + stepup_row_0.paid_roth) <= 1.0
    ):
        return [], set()

    tw_floor_p60 = stepup_row_0.forced_rmd + stepup_row_0.w_trad
    max_tw_p60 = tw_floor_p60 + avail_post60_extra
    roth_used_0 = stepup_row_0.w_roth + stepup_row_0.paid_roth
    taxable_used_0 = stepup_row_0.w_taxable + stepup_row_0.paid_taxable
    if (
        do_conversions
        and taxable_used_0 <= 1.0
        and (s1_tw_hint is None or s1_tw_hint <= tw_floor_p60 + 1.0)
        and acct_state.roth_contrib_basis is None
        and not acct_state.unseasoned_conversions
        and acct_state.roth_bal > (roth_used_0 + 0.50 * avail_post60_extra + 15_000.0)
    ):
        return [], set()

    def _bisect_cover(cover_roth_too: bool, rem_0: float) -> float:
        def _rem_draw(tw_v: float) -> Tuple[float, bool]:
            _, r_v = eval_step_once_fn(
                acct_state, replace(stepup_zero_inputs, planned_trad_withdrawal=tw_v), profile
            )
            rem_d = (
                (r_v.w_taxable + r_v.paid_taxable + r_v.w_roth + r_v.paid_roth)
                if cover_roth_too
                else max(0.0, (r_v.realized_ltcg - r_v.taxable_qualified_dividends))
            )
            return rem_d, r_v.depleted

        rem_hi, dep_hi = _rem_draw(max_tw_p60)
        if not dep_hi and rem_hi > 1.0:
            return round(max_tw_p60, 2)
        lo_t, lo_r = tw_floor_p60, rem_0
        hi_t, best_t = max_tw_p60, max_tw_p60
        sec_est = min(hi_t - 0.5, max(lo_t + 0.5, lo_t + rem_0 / 0.78))
        if hi_t - lo_t > 2.0 and lo_t < sec_est < hi_t:
            rs_v, ds_v = _rem_draw(sec_est)
            if not ds_v and rs_v <= 0.5:
                best_t, hi_t = sec_est, sec_est
            elif not ds_v:
                if rs_v < lo_r - 1.0:
                    sec2 = min(hi_t - 0.25, max(sec_est + 0.25, sec_est + rs_v * ((sec_est - lo_t) / (lo_r - rs_v))))
                    rs2, ds2 = _rem_draw(sec2)
                    if not ds2 and rs2 <= 0.5:
                        best_t, hi_t, lo_t = sec2, sec2, sec_est
                    else:
                        lo_t = sec2 if (not ds2 and rs2 > 0.5) else sec_est
                else:
                    lo_t = sec_est
        for _ in range(18):
            if (hi_t - lo_t) <= 0.5:
                break
            mid_t = 0.5 * (lo_t + hi_t)
            rem_m, dep_m = _rem_draw(mid_t)
            if not dep_m and rem_m <= 0.5:
                best_t, hi_t = mid_t, mid_t
            else:
                lo_t = mid_t
        return round(best_t, 2)

    cover_pivots: List[float] = []
    sale_cg_0 = max(0.0, stepup_row_0.realized_ltcg - stepup_row_0.taxable_qualified_dividends)
    if sale_cg_0 > 1.0:
        cover_pivots.append(_bisect_cover(False, sale_cg_0))
    if (roth_used_0 > 1.0 or not cover_pivots) and (roth_used_0 + taxable_used_0) > 1.0:
        cover_pivots.append(_bisect_cover(True, roth_used_0 + taxable_used_0))
    if s1_tw_hint is not None and tw_floor_p60 + 1.0 < s1_tw_hint <= max_tw_p60:
        cover_pivots.append(round(float(s1_tw_hint), 2))

    tw_pivots: List[float] = list(cover_pivots)
    max_deficit_tw = max(cover_pivots) if cover_pivots else tw_floor_p60
    if max_deficit_tw > tw_floor_p60 + 1.0:
        max_def_st, max_def_rw = eval_step_fn(
            acct_state, replace(stepup_zero_inputs, planned_trad_withdrawal=max_deficit_tw), profile
        )
        pre_eval_actions[(0.0, round(max_deficit_tw, 2), 0.0, True)] = (max_def_st, max_def_rw)
        magi_ceil_tw = float("inf") if max_def_rw.depleted else (max_def_rw.magi - 1.0)
        prev_tw, prev_m = tw_floor_p60, stepup_row_0.magi
        prev_sl = (
            max(0.5, (max_def_rw.magi - stepup_row_0.magi) / (max_deficit_tw - tw_floor_p60))
            if not max_def_rw.depleted
            else 1.0
        )
        for cliff_magi in statutory_cliff_magis:
            if cliff_magi <= stepup_row_0.magi + 1.0:
                continue
            if cliff_magi >= magi_ceil_tw:
                break
            lo_c, lo_m_c = prev_tw, prev_m
            hi_c, hi_m_c = max_deficit_tw, (None if max_def_rw.depleted else max_def_rw.magi)
            best_c_tw = lo_c
            probe_tw = min(hi_c - 0.25, max(lo_c + 0.25, lo_c + (cliff_magi - 0.05 - lo_m_c) / prev_sl))
            if lo_c + 0.5 < probe_tw < hi_c - 0.5:
                _, r_pr = eval_step_once_fn(
                    acct_state, replace(stepup_zero_inputs, planned_trad_withdrawal=probe_tw), profile
                )
                if r_pr.depleted or r_pr.magi > cliff_magi:
                    hi_c, hi_m_c = probe_tw, (None if r_pr.depleted else r_pr.magi)
                else:
                    best_c_tw, lo_c, lo_m_c = probe_tw, probe_tw, r_pr.magi
            sec_rem = 3
            for _ in range(16):
                if (hi_c - lo_c) <= 1.0 or (cliff_magi - lo_m_c) <= 0.5:
                    break
                if sec_rem > 0 and hi_m_c is not None and (hi_m_c - lo_m_c) > 0.1:
                    sec_rem -= 1
                    raw_s = lo_c + (hi_c - lo_c) * (max(0.0, cliff_magi - 0.05 - lo_m_c) / (hi_m_c - lo_m_c))
                    mid_c = min(hi_c - 0.2, max(lo_c + 0.2, raw_s))
                else:
                    mid_c = 0.5 * (lo_c + hi_c)
                _, rc_m = eval_step_once_fn(
                    acct_state, replace(stepup_zero_inputs, planned_trad_withdrawal=mid_c), profile
                )
                if rc_m.depleted or rc_m.magi > cliff_magi:
                    hi_c, hi_m_c = mid_c, (None if rc_m.depleted else rc_m.magi)
                else:
                    best_c_tw, lo_c, lo_m_c = mid_c, mid_c, rc_m.magi
            if best_c_tw > prev_tw + 0.5 and lo_m_c <= cliff_magi:
                if lo_m_c > prev_m + 1.0:
                    prev_sl = max(0.5, (lo_m_c - prev_m) / (best_c_tw - prev_tw))
                prev_tw, prev_m = best_c_tw, lo_m_c
            if best_c_tw > tw_floor_p60 + 1.0:
                tw_pivots.append(round(best_c_tw, 2))

    dedup_cover: List[float] = []
    for cp in sorted(set(round(p, 2) for p in cover_pivots if p > tw_floor_p60 + 1.0)):
        if not dedup_cover or (cp - dedup_cover[-1]) > 25.0:
            dedup_cover.append(cp)
    cover_set = set(dedup_cover)
    dedup_tw: List[float] = []
    for tp in sorted(set(round(p, 2) for p in tw_pivots if p > tw_floor_p60 + 1.0)):
        if tp in cover_set or not dedup_tw or (tp - dedup_tw[-1]) > 2.0:
            dedup_tw.append(tp)
    return dedup_tw, cover_set
