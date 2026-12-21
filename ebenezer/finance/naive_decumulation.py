"""
Deterministic Zero-Conversion Baseline (`Taxable -> Roth -> Traditional`) Trajectory Simulator.
"""

from typing import Dict, List, Optional, Tuple

from ebenezer.config import (
    CALC_DEFAULT_CASH_PERCENT_CASH,
    CALC_DEFAULT_CHANGE_CAP_LOWER,
    CALC_DEFAULT_CHANGE_CAP_UPPER,
    CALC_DEFAULT_INFLATION_RATE,
    CALC_DEFAULT_SWR_ADJUSTMENT,
    CALC_DEFAULT_TAXABLE_BASIS_PCT,
    CALC_DEFAULT_WITHDRAWAL_FLOOR,
    DecumulationKeys,
    InvalidInputError,
)
from ebenezer.finance.asset_location import ASSET_LOCATION_MODE_UNIFORM
from ebenezer.finance.beneficiary_sepp_engine import (
    advance_owner_sepp_schedules,
    compute_year0_ytd_step_context,
)
from ebenezer.finance.date_utils import user_today
from ebenezer.finance.decumulation_models import (
    AccountState,
    AnnualTrajectoryRow,
    BeneficiaryAccountSpec,
    RetirementSchedules,
    TaxPlanningProfile,
    normalize_age_qcd_schedule,
    validate_guardrail_params,
)
from ebenezer.finance.decumulation_step import (
    execute_annual_decumulation_step,
    execute_depleted_year_step,
)
from ebenezer.finance.decumulation_verifier import verify_trajectory_invariants
from ebenezer.finance.dp_common import (
    build_deterministic_guardrail_swr_schedule,
    compute_guardrail_target_spend,
    normalize_spending_policy,
    resolve_guardrail_year_spend,
)
from ebenezer.finance.tax_engine import (
    OwnerSeppSchedule,
    ScheduleADeductionInputs,
    build_owner_sepp_schedules,
)

__all__ = [
    "simulate_naive_bridge_withdrawal",
]


def simulate_naive_bridge_withdrawal(
    trad_bal: float,
    roth_bal: float,
    cash_bal: float,
    target_spend: float,
    retirement_age: int,
    final_age: int,
    real_return: float,
    filing_status: str,
    state: str,
    household_size: int,
    market_premium: float,
    cash_percent_cash: float = CALC_DEFAULT_CASH_PERCENT_CASH / 100.0,
    avoid_medicaid: bool = False,
    spouse_age_diff: int = 0,
    younger_spouse_trad_share: float = 0.0,
    supplemental_income: float = 0.0,
    supplemental_income_start_age: int = 0,
    supplemental_income_end_age: int = 95,
    ss_benefit: float = 0.0,
    ss_benefit_start_age: int = 67,
    spouse_ss_benefit: float = 0.0,
    spouse_ss_start_age: int = 67,
    state_tax_rate: float = 0.0,
    current_year: Optional[int] = None,
    enable_sepp: bool = False,
    sepp_limit: float = 0.0,
    taxable_basis_pct: float = CALC_DEFAULT_TAXABLE_BASIS_PCT,
    inflation_rate: float = CALC_DEFAULT_INFLATION_RATE,
    age_spend_schedule: Optional[Dict[int, float]] = None,
    age_nontaxable_inflow_schedule: Optional[Dict[int, float]] = None,
    age_supplemental_income_schedule: Optional[Dict[int, float]] = None,
    prior_2yr_magi: Optional[float] = None,
    prior_1yr_magi: Optional[float] = None,
    birth_year: Optional[int] = None,
    spouse_birth_year: Optional[int] = None,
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
) -> List[AnnualTrajectoryRow]:
    """
    Simulates a deterministic zero-conversion withdrawal order (`Taxable -> Roth -> Traditional`)
    by executing `execute_annual_decumulation_step` year-by-year and auditing the resulting
    trajectory with `verify_trajectory_invariants`.
    """
    if retirement_age >= final_age:
        raise InvalidInputError(
            f"retirement_age ({retirement_age}) must be strictly less than final_age ({final_age})."
        )

    norm_policy = normalize_spending_policy(spending_policy)
    val_swr_adj, val_cap_up, val_cap_down, val_floor = validate_guardrail_params(
        swr_adjustment,
        change_cap_upper,
        change_cap_lower,
        withdrawal_floor,
    )

    eff_current_year = (
        current_year if current_year is not None else user_today(user_timezone).year
    )
    actual_birth_year = (
        int(birth_year)
        if birth_year is not None
        else (eff_current_year - int(retirement_age))
    )

    profile = TaxPlanningProfile(
        filing_status=filing_status,
        household_size=household_size,
        state=state,
        state_tax_rate=state_tax_rate,
        per_person_aca_premium=market_premium,
        avoid_medicaid=avoid_medicaid,
        spouse_age_diff=spouse_age_diff,
        younger_spouse_trad_share=younger_spouse_trad_share,
        birth_year=actual_birth_year,
        spouse_birth_year=spouse_birth_year,
        cash_percent_cash=cash_percent_cash,
        enable_sepp=enable_sepp,
        inflation_rate=inflation_rate,
        medicaid_margin=1.0,
        extend_senior_bonus=extend_senior_bonus,
        primary_end_age=primary_end_age,
        spouse_end_age=spouse_end_age,
        taxable_interest_yield_rate=taxable_interest_yield_rate,
        beneficiary_specs=beneficiary_specs,
        primary_qcd_ineligible_share=primary_qcd_ineligible_share,
        younger_qcd_ineligible_share=younger_qcd_ineligible_share,
        primary_is_person_2=primary_is_person_2,
        local_tax_rate=local_tax_rate,
        flat_state_tax_rate_override=flat_state_tax_rate_override,
        future_state=future_state,
        future_state_year=future_state_year,
        schedule_a=schedule_a,
        schedule_a_by_year=schedule_a_by_year,
        extend_salt_cap=extend_salt_cap,
        asset_location_mode=asset_location_mode,
        w_stock=w_stock,
        w_bond=w_bond,
        w_cash=w_cash,
        r_bond=r_bond,
        r_cash=r_cash,
        y_bond=y_bond,
        y_cash=y_cash,
        y_stock_div=y_stock_div,
    )
    schedules = RetirementSchedules(
        base_spend=target_spend,
        ss_benefit=ss_benefit,
        ss_start_age=ss_benefit_start_age,
        spouse_ss_benefit=spouse_ss_benefit,
        spouse_ss_start_age=spouse_ss_start_age,
        ss_pia_1=ss_pia_1,
        ss_pia_2=(ss_pia_2 if profile.is_mfj else 0.0),
        supplemental_income=supplemental_income,
        supplemental_start_age=supplemental_income_start_age,
        supplemental_end_age=supplemental_income_end_age,
        age_spend_schedule=age_spend_schedule,
        age_nontaxable_inflow_schedule=age_nontaxable_inflow_schedule,
        age_supplemental_income_schedule=age_supplemental_income_schedule,
        age_qcd_schedule=normalize_age_qcd_schedule(age_qcd_schedule, "age_qcd_schedule"),
        age_medical_spend_schedule=age_medical_spend_schedule,
    )
    acct_state = AccountState.from_balances(
        trad_bal=trad_bal,
        roth_bal=roth_bal,
        taxable_bal=cash_bal,
        taxable_basis_pct=taxable_basis_pct,
        is_mfj=profile.is_mfj,
        younger_spouse_trad_share=profile.eff_younger_trad_share,
        beneficiary_specs=beneficiary_specs,
        beneficiary_balances=initial_ben_balances,
        primary_qcd_ineligible_share=profile.primary_qcd_ineligible_share,
        younger_qcd_ineligible_share=profile.younger_qcd_ineligible_share,
        hsa_bal=initial_hsa_bal,
        roth_contrib_basis=initial_roth_contrib_basis,
        unseasoned_conversions=initial_unseasoned_conversions,
    )

    p_sepp_ytd_0, y_sepp_ytd_0, yr0_realized_ord_ytd, has_yr0_ytd = (
        compute_year0_ytd_step_context(
            is_mfj=profile.is_mfj,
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
    built_prim_sepp, built_sp_sepp = build_owner_sepp_schedules(
        trad_primary_bal=acct_state.trad_primary_bal + p_sepp_ytd_0,
        primary_age=retirement_age,
        trad_younger_bal=acct_state.trad_younger_bal + y_sepp_ytd_0,
        spouse_age=profile.spouse_age_at(retirement_age),
        enable_sepp=enable_sepp,
    )
    prim_sepp = initial_primary_sepp if initial_primary_sepp is not None else built_prim_sepp
    sp_sepp = initial_spouse_sepp if initial_spouse_sepp is not None else built_sp_sepp

    eff_prior_2yr = max(0.0, float(prior_2yr_magi)) if prior_2yr_magi is not None else 0.0
    eff_prior_1yr = (
        max(0.0, float(prior_1yr_magi)) if prior_1yr_magi is not None else eff_prior_2yr
    )
    magi_history: Dict[int, float] = {
        retirement_age - 1: eff_prior_1yr,
        retirement_age - 2: eff_prior_2yr,
    }

    rows: List[AnnualTrajectoryRow] = []
    shortfall_active = False
    initial_total_balance = acct_state.total_bal
    use_dynamic_guardrails = bool(
        norm_policy == DecumulationKeys.SPENDING_POLICY_DYNAMIC
        and val_swr_adj > 0.0
        and initial_total_balance > 0.0
    )
    withdrawal_floor_dollars = (
        schedules.base_spend * (val_floor / 100.0)
        if (use_dynamic_guardrails and val_floor > 0.0)
        else 0.0
    )
    swr_by_age: Dict[int, float] = (
        build_deterministic_guardrail_swr_schedule(
            retirement_age=retirement_age,
            final_age=final_age,
            initial_total_balance=initial_total_balance,
            base_target_spend=schedules.base_spend,
            real_return=real_return,
            swr_adjustment=val_swr_adj,
            change_cap_upper=val_cap_up,
            change_cap_lower=val_cap_down,
            withdrawal_floor=val_floor,
        )
        if use_dynamic_guardrails
        else {}
    )

    for idx, age in enumerate(range(retirement_age, final_age)):
        cal_year = eff_current_year + idx
        lookback = magi_history.get(age - 2, 0.0)
        p_rmd_ovr = initial_primary_rmd_base if idx == 0 else None
        y_rmd_ovr = initial_younger_rmd_base if idx == 0 else None
        if use_dynamic_guardrails:
            dyn_base_yr = (
                schedules.base_spend
                if idx == 0
                else float(
                    compute_guardrail_target_spend(
                        0.0 if shortfall_active else acct_state.total_bal,
                        swr_by_age[age],
                        withdrawal_floor_dollars,
                    )
                )
            )
            yr_spend_override: Optional[float] = float(
                resolve_guardrail_year_spend(
                    dyn_base_yr, schedules.base_spend, schedules.spend_at_age(age)
                )
            )
        else:
            yr_spend_override = None

        year_inputs = schedules.build_year_inputs(
            year=cal_year,
            age=age,
            profile=profile,
            r_trad=real_return,
            r_roth=real_return,
            r_taxable=real_return,
            lookback_magi=lookback,
            sepp_limit=float(sepp_limit),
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
            primary_roth_converted_ytd=(initial_primary_roth_converted_ytd if idx == 0 else 0.0),
            younger_roth_converted_ytd=(initial_younger_roth_converted_ytd if idx == 0 else 0.0),
            primary_sepp_ytd=(p_sepp_ytd_0 if idx == 0 else 0.0),
            younger_sepp_ytd=(y_sepp_ytd_0 if idx == 0 else 0.0),
            realized_ordinary_income_ytd=(yr0_realized_ord_ytd if idx == 0 else 0.0),
            apply_ytd_offsets=(idx == 0 and has_yr0_ytd),
        )
        if shortfall_active:
            acct_state, row = execute_depleted_year_step(year_inputs, profile)
        else:
            acct_state, row = execute_annual_decumulation_step(acct_state, year_inputs, profile)
            prim_sepp, sp_sepp = advance_owner_sepp_schedules(
                prim_sepp,
                sp_sepp,
                row,
                profile,
                primary_rmd_base_override=p_rmd_ovr,
                younger_rmd_base_override=y_rmd_ovr,
                primary_qcd_ytd=(initial_primary_qcd_ytd if idx == 0 else 0.0),
                younger_qcd_ytd=(initial_younger_qcd_ytd if idx == 0 else 0.0),
                primary_rmd_ytd=(initial_primary_rmd_ytd if idx == 0 else 0.0),
                younger_rmd_ytd=(initial_younger_rmd_ytd if idx == 0 else 0.0),
                primary_roth_converted_ytd=(initial_primary_roth_converted_ytd if idx == 0 else 0.0),
                younger_roth_converted_ytd=(initial_younger_roth_converted_ytd if idx == 0 else 0.0),
                primary_sepp_ytd=(p_sepp_ytd_0 if idx == 0 else 0.0),
                younger_sepp_ytd=(y_sepp_ytd_0 if idx == 0 else 0.0),
                apply_ytd_offsets=(idx == 0 and has_yr0_ytd),
            )
            if row.depleted:
                shortfall_active = True

        magi_history[age] = row.agi
        rows.append(row)

    verify_trajectory_invariants(rows, profile)
    return rows
