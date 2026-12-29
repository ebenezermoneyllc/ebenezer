"""
Full-Lifecycle Retirement & Accumulation Trajectory Orchestrator.

Coordinates pre-retirement / staggered-retirement working years, 4D Beneficiary
IRA working-window optimization, Bellman DP optimal vs. naive retirement solving
(via `decumulation_cache`), stochastic wealth cones, and invariant verification.

Author: Paul Dunn
"""

from dataclasses import dataclass, replace
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

from ebenezer.config import (
    ACCOUNT_TYPE_ROTH, ACCOUNT_TYPE_TRADITIONAL, CALC_DEFAULT_INFLATION_RATE,
    DEFAULT_JOINT_PAYCHECK_P1_SHARE_PCT, DEFAULT_MC_RUNS, DEFAULT_MC_SEED, DecumulationKeys,
    OPTIMIZATION_GOAL_HEIRS, OPTIMIZATION_GOAL_SELF, RETIREMENT_SPEND_MODE_PLANNED_BUDGET,
)
from ebenezer.db.accounts_and_portfolios import list_accounts
from ebenezer.db.cashflow_telemetry import compute_register_cash_flow_telemetry
from ebenezer.finance import decumulation_cache
from ebenezer.finance.asset_location import (
    ASSET_LOCATION_MODE_TAX_EFFICIENT, ASSET_LOCATION_MODE_UNIFORM, normalize_asset_location_mode,
)
from ebenezer.finance.beneficiary_sepp_engine import advance_owner_sepp_schedules
from ebenezer.finance.decumulation_cone_engine import simulate_decumulation_cone
from ebenezer.finance.decumulation_models import (
    AccountState, AnnualTrajectoryRow, BeneficiaryAccountSpec, LifecycleTrajectoryResult,
    LifecycleTrajectorySummary, StochasticDecumulationConeResult, TaxPlanningProfile,
    TwoPersonPlanningContext, build_beneficiary_specs_from_buckets,
    evaluate_household_ss_and_pension_at_age, normalize_optimization_goal,
    normalize_retirement_spend_mode, resolve_age_spend, resolve_guardrail_params,
    resolve_partner_work_horizon, strip_beneficiary_ytd_offsets, sum_retirement_spending_rows,
    summarize_retirement_spending_rows,
)
from ebenezer.finance.date_utils import user_today
from ebenezer.finance.decumulation_verifier import verify_trajectory_invariants
from ebenezer.finance.dp_common import (
    DP_PRECISION_HIGH, DP_PRECISION_NOT_APPLICABLE, DP_PRECISION_STANDARD,
    compute_retiree_effective_tax_rate, normalize_dp_precision, normalize_spending_policy,
    resolve_dp_terminal_valuation, resolve_guardrail_year_spend,
)
from ebenezer.finance.liability_engine import (
    resolve_household_liability_payoff_plan, resolve_household_schedule_a_inputs,
)
from ebenezer.finance.plan_assumptions import (
    FixedIncomeSleeveAssumptions, resolve_default_lifecycle_location_inputs,
    resolve_fixed_income_assumptions_from_profile,
)
from ebenezer.finance.tax_engine import (
    FILING_STATUS_MARRIED_JOINT, OwnerSeppSchedule, ROTH_PENALTY_FREE_AGE,
    SOCIAL_SECURITY_FULL_RETIREMENT_AGE, ScheduleADeductionInputs, adjust_ss_benefit_for_claim_age,
    build_owner_sepp_schedule, fold_single_filer_owner_amounts, normalize_filing_status,
    resolve_effective_has_partner, roth_inheritance_value_factor, terminal_after_tax_value,
)
from ebenezer.finance.working_beneficiary_opt import (
    PreparedLifecycleContext,
    WorkingBeneficiaryOptResult,
    WorkingPhaseResult,
    build_capex_lookup,
    optimize_working_beneficiary_window,
)
from ebenezer.finance.working_accumulation_step import (
    execute_pre_retirement_working_step,
    extract_capex_outflow_and_windfall,
    extract_capex_qcd_by_owner,
    require_profile_or_bucket_input,
    resolve_legacy_tax_rate,
)

__all__ = [
    "prepare_lifecycle_context",
    "simulate_lifecycle_trajectories",
]


@dataclass
class _RetirementSolveMetadata:
    opt_ret_rows: List[AnnualTrajectoryRow]
    naive_ret_rows: List[AnnualTrajectoryRow]
    sim_ret_age: Optional[int]
    sim_final_age: Optional[int]
    sim_spouse_diff: int
    sim_birth_year: Optional[int]
    sim_spouse_birth_year: Optional[int]
    sim_ss_primary: float
    sim_ss_start_primary: int
    sim_ss_spouse: float
    sim_ss_start_spouse: int
    sim_ss_pia_primary: float
    sim_ss_pia_spouse: float
    sim_younger_trad_share: float
    sim_primary_end_age: Optional[int]
    sim_spouse_end_age: Optional[int]
    sim_init_prim_sepp: Optional[OwnerSeppSchedule]
    sim_init_sp_sepp: Optional[OwnerSeppSchedule]
    sim_init_prim_rmd_base: Optional[float]
    sim_init_yng_rmd_base: Optional[float]
    sim_init_prim_emp_rmd_base: Optional[float]
    sim_init_yng_emp_rmd_base: Optional[float]
    sim_prim_qcd_inelig: float
    sim_yng_qcd_inelig: float
    sim_init_prim_qcd_ytd: float
    sim_init_yng_qcd_ytd: float
    sim_init_prim_rmd_ytd: float
    sim_init_yng_rmd_ytd: float
    sim_init_prim_emp_rmd_ytd: Optional[float]
    sim_init_yng_emp_rmd_ytd: Optional[float]
    sim_init_prim_roth_conv_ytd: float
    sim_init_yng_roth_conv_ytd: float
    sim_init_prim_sepp_ytd: float
    sim_init_yng_sepp_ytd: float
    ret_ben_specs: Tuple[BeneficiaryAccountSpec, ...]
    p1_is_older_primary: bool
    basis_pct: float
    spend_sched: Dict[int, float]
    nontax_sched: Dict[int, float]
    supp_sched: Dict[int, float]
    qcd_items_tuple: Tuple[Tuple[int, float, float], ...]
    ret_cash_pct: float
    ret_taxable_yield_rate: Optional[float]
    ret_lookback: float
    ret_lookback_1yr: float
    ret_ben_bals_naive: Tuple[Tuple[int, float], ...]
    ret_ben_rmd_bases_arg: Optional[Tuple[Tuple[int, float], ...]]
    ret_dp_can_refine: bool = False
    ret_effective_dp_precision: str = DP_PRECISION_NOT_APPLICABLE




def _resolve_household_sleeve_weights(
    buckets: Dict[str, Any],
    alloc_override: Optional[Dict[str, float]],
    *,
    trad_tot: float,
    roth_hsa_tot: float,
    raw_taxable_bal: float,
    cash_in_buckets: float,
) -> Tuple[float, float, float]:
    if alloc_override is not None:
        ws = max(0.0, float(alloc_override.get(DecumulationKeys.STOCK_PCT, 0.0)) / 100.0)
        wb = max(0.0, float(alloc_override.get(DecumulationKeys.BOND_PCT, 0.0)) / 100.0)
        wc = max(0.0, float(alloc_override.get(DecumulationKeys.CASH_PCT, 0.0)) / 100.0)
    elif DecumulationKeys.OVERALL_ALLOCATION in buckets and buckets[DecumulationKeys.OVERALL_ALLOCATION]:
        oa = buckets[DecumulationKeys.OVERALL_ALLOCATION]
        ws = max(0.0, float(oa.get(DecumulationKeys.STOCK_PCT, 0.0)) / 100.0)
        wb = max(0.0, float(oa.get(DecumulationKeys.BOND_PCT, 0.0)) / 100.0)
        wc = max(0.0, float(oa.get(DecumulationKeys.CASH_PCT, 0.0)) / 100.0)
    elif DecumulationKeys.BUCKET_ALLOCATIONS in buckets:
        ba = buckets[DecumulationKeys.BUCKET_ALLOCATIONS] or {}
        ws = wb = wc = 0.0
        for b_key, b_bal in (
            (DecumulationKeys.TRADITIONAL, trad_tot),
            (DecumulationKeys.ROTH, roth_hsa_tot),
            (DecumulationKeys.TAXABLE, raw_taxable_bal),
        ):
            if b_key in ba and b_bal > 0.0:
                bm = ba[b_key] or {}
                ws += b_bal * max(0.0, float(bm.get(DecumulationKeys.STOCK_PCT, 0.0)) / 100.0)
                wb += b_bal * max(0.0, float(bm.get(DecumulationKeys.BOND_PCT, 0.0)) / 100.0)
                wc += b_bal * max(0.0, float(bm.get(DecumulationKeys.CASH_PCT, 0.0)) / 100.0)
        if cash_in_buckets > 0.0:
            wc += cash_in_buckets
    else:
        tot_w = max(0.0, trad_tot + roth_hsa_tot + raw_taxable_bal + cash_in_buckets)
        c_frac = min(1.0, max(0.0, cash_in_buckets / tot_w)) if tot_w > 0.0 else 0.0
        ws, wb, wc = 1.0 - c_frac, 0.0, c_frac
    w_sum = ws + wb + wc
    if w_sum <= 1e-12:
        return (1.0, 0.0, 0.0)
    return (ws / w_sum, wb / w_sum, wc / w_sum)


def prepare_lifecycle_context(
    profile: Dict[str, Any],
    buckets: Dict[str, Any],
    base_annual_spend: float,
    capex_schedule: List[Dict[str, Any]],
    real_return: float = 0.055,
    current_year: Optional[int] = None,
    working_real_return: Optional[float] = None,
    db_path: Optional[Union[str, Path]] = None,
    cash_flow: Optional[Dict[str, Any]] = None,
    retirement_allocation: Optional[Dict[str, float]] = None,
    working_equity_dividend_yield: Optional[float] = None,
    retirement_equity_dividend_yield: Optional[float] = None,
    working_allocation: Optional[Dict[str, float]] = None,
    fixed_income_assumptions: Optional[FixedIncomeSleeveAssumptions] = None,
) -> PreparedLifecycleContext:
    """
    Validates and normalizes household profile, tax buckets, beneficiary IRA specs,
    YTD tax-action offsets, and the pure-register liability payoff plan into a single
    canonical `PreparedLifecycleContext`.
    """
    if not isinstance(profile, dict):
        raise ValueError("profile must be a dictionary.")
    if not isinstance(buckets, dict):
        raise ValueError("buckets must be a dictionary.")
    if (
        isinstance(base_annual_spend, bool)
        or not math.isfinite(float(base_annual_spend))
        or float(base_annual_spend) < 0.0
    ):
        raise ValueError("base_annual_spend must be a finite non-negative number.")
    if isinstance(real_return, bool) or not math.isfinite(float(real_return)):
        raise ValueError("real_return must be a finite number.")
    eff_working_real_return = (
        float(real_return) if working_real_return is None else float(working_real_return)
    )

    resolved_year = (
        int(current_year)
        if current_year is not None
        else (
            min(
                int(item_c[DecumulationKeys.YEAR])
                for item_c in capex_schedule
                if isinstance(item_c, dict) and item_c.get(DecumulationKeys.YEAR) is not None
            )
            if any(
                isinstance(item_c, dict) and item_c.get(DecumulationKeys.YEAR) is not None
                for item_c in capex_schedule
            )
            else user_today(profile.get(DecumulationKeys.USER_TIMEZONE)).year
        )
    )
    current_year = resolved_year
    norm_fs = normalize_filing_status(
        profile.get(DecumulationKeys.FILING_STATUS, FILING_STATUS_MARRIED_JOINT)
    )
    is_mfj = norm_fs == FILING_STATUS_MARRIED_JOINT
    has_partner = resolve_effective_has_partner(
        norm_fs, profile.get(DecumulationKeys.HAS_PARTNER, is_mfj)
    )

    age_1 = int(profile[DecumulationKeys.AGE])
    raw_ret_age_1 = int(profile[DecumulationKeys.RETIREMENT_AGE])
    end_age_1 = max(age_1, int(profile.get(DecumulationKeys.PLAN_END_AGE, 95)))
    birth_year_1 = int(profile.get(DecumulationKeys.BIRTH_YEAR, current_year - age_1))
    p1_horizon = resolve_partner_work_horizon(
        max(18, min(120, age_1)),
        max(18, min(120, raw_ret_age_1)),
        bool(profile.get(DecumulationKeys.IS_RETIRED, False)),
    )
    is_retired_1 = bool(p1_horizon["effectively_retired"])
    ret_age_1 = raw_ret_age_1 if is_retired_1 else int(p1_horizon["effective_retirement_age"])
    ss_fra_1 = max(0.0, float(require_profile_or_bucket_input(profile, DecumulationKeys.SS_ANNUAL_FRA, "profile")))
    ss_claim_1 = int(profile.get(DecumulationKeys.SS_CLAIM_AGE, 67))
    adj_ss_1 = adjust_ss_benefit_for_claim_age(ss_fra_1 / 12.0, claim_age=ss_claim_1) * 12.0
    pen_1 = max(0.0, float(profile.get(DecumulationKeys.PENSION_ANNUAL, 0.0)))
    pen_start_1 = int(profile.get(DecumulationKeys.PENSION_START_AGE, ret_age_1))
    pen_end_1 = int(profile.get(DecumulationKeys.PENSION_END_AGE, 120))
    pen_cola_1 = bool(profile.get(DecumulationKeys.PENSION_HAS_COLA, False))

    if has_partner:
        age_2 = int(profile.get(DecumulationKeys.SPOUSE_AGE) or age_1)
        raw_ret_age_2 = int(profile.get(DecumulationKeys.SPOUSE_RETIREMENT_AGE) or raw_ret_age_1)
        raw_sp_end = profile.get(
            DecumulationKeys.SPOUSE_PLAN_END_AGE,
            profile.get(DecumulationKeys.PLAN_END_AGE, 95),
        )
        end_age_2 = max(age_2, int(raw_sp_end))
        birth_year_2: Optional[int] = int(
            profile.get(DecumulationKeys.SPOUSE_BIRTH_YEAR) or (current_year - age_2)
        )
        p2_horizon = resolve_partner_work_horizon(
            max(18, min(120, age_2)),
            max(18, min(120, raw_ret_age_2)),
            bool(profile.get(DecumulationKeys.SPOUSE_IS_RETIRED, False)),
        )
        is_retired_2 = bool(p2_horizon["effectively_retired"])
        ret_age_2 = raw_ret_age_2 if is_retired_2 else int(p2_horizon["effective_retirement_age"])
        ss_fra_2 = max(
            0.0, float(require_profile_or_bucket_input(profile, DecumulationKeys.SPOUSE_SS_ANNUAL_FRA, "profile"))
        )
        ss_claim_2 = int(profile.get(DecumulationKeys.SPOUSE_SS_CLAIM_AGE, 67))
        adj_ss_2 = adjust_ss_benefit_for_claim_age(ss_fra_2 / 12.0, claim_age=ss_claim_2) * 12.0
        pen_2 = max(0.0, float(profile.get(DecumulationKeys.SPOUSE_PENSION_ANNUAL, 0.0)))
        pen_start_2 = int(profile.get(DecumulationKeys.SPOUSE_PENSION_START_AGE, ret_age_2))
        pen_end_2 = int(profile.get(DecumulationKeys.SPOUSE_PENSION_END_AGE, 120))
        pen_cola_2 = bool(profile.get(DecumulationKeys.SPOUSE_PENSION_HAS_COLA, False))
    else:
        age_2 = age_1
        ret_age_2 = ret_age_1
        end_age_2 = end_age_1
        birth_year_2 = None
        is_retired_2 = True
        ss_fra_2 = 0.0
        ss_claim_2 = 67
        adj_ss_2 = 0.0
        pen_2 = 0.0
        pen_start_2 = 0
        pen_end_2 = 0
        pen_cola_2 = False

    cf_map = cash_flow if isinstance(cash_flow, dict) else {}
    raw_j_share = profile.get(
        DecumulationKeys.JOINT_PAYCHECK_P1_SHARE_PCT,
        DEFAULT_JOINT_PAYCHECK_P1_SHARE_PCT,
    )
    joint_p1_frac = min(
        1.0,
        max(
            0.0,
            float(
                raw_j_share
                if raw_j_share is not None
                else DEFAULT_JOINT_PAYCHECK_P1_SHARE_PCT
            )
            / 100.0,
        ),
    )
    if (not is_retired_1) and (has_partner and not is_retired_2):
        eff_joint_p1_w = joint_p1_frac
        eff_joint_p2_w = 1.0 - joint_p1_frac
    elif not is_retired_1:
        eff_joint_p1_w = 1.0
        eff_joint_p2_w = 0.0
    elif has_partner and not is_retired_2:
        eff_joint_p1_w = 0.0
        eff_joint_p2_w = 1.0
    else:
        eff_joint_p1_w = 0.0
        eff_joint_p2_w = 0.0

    has_cf_owner_earned = any(
        k in cf_map
        for k in (
            "reg_earned_p1_12m",
            "reg_earned_p2_12m",
            "reg_earned_joint_12m",
            "cash_flow_source",
        )
    )
    if has_cf_owner_earned:
        raw_p1_earn = max(0.0, float(cf_map.get("reg_earned_p1_12m") or 0.0))
        raw_p2_earn = max(0.0, float(cf_map.get("reg_earned_p2_12m") or 0.0))
        raw_j_earn = max(0.0, float(cf_map.get("reg_earned_joint_12m") or 0.0))
        if has_partner:
            inc_1 = (raw_p1_earn + raw_j_earn * eff_joint_p1_w) if not is_retired_1 else 0.0
            inc_2 = (raw_p2_earn + raw_j_earn * eff_joint_p2_w) if not is_retired_2 else 0.0
        else:
            folded_earn, _ = fold_single_filer_owner_amounts(False, raw_p1_earn, raw_p2_earn, raw_j_earn)
            inc_1 = folded_earn if not is_retired_1 else 0.0
            inc_2 = 0.0
    elif "reg_earned_12m" in cf_map:
        reg_earned_12m = max(0.0, float(cf_map.get("reg_earned_12m") or 0.0))
        inc_1 = reg_earned_12m * eff_joint_p1_w
        inc_2 = reg_earned_12m * eff_joint_p2_w
    else:
        raw_start_pay = (
            profile.get("_ephemeral_net_take_home_pay")
            if profile.get("_ephemeral_net_take_home_pay") is not None
            else profile.get(DecumulationKeys.STARTING_NET_PAY_ANNUAL, 0.0)
        )
        tot_start_pay = max(0.0, float(raw_start_pay or 0.0))
        inc_1 = tot_start_pay * eff_joint_p1_w
        inc_2 = tot_start_pay * eff_joint_p2_w

    if any(
        k in cf_map
        for k in ("auto_trad_contrib_p1_12m", "auto_trad_contrib_p2_12m", "cash_flow_source")
    ):
        p1_trad_c_base, p2_trad_c_base = fold_single_filer_owner_amounts(
            has_partner,
            max(0.0, float(cf_map.get("auto_trad_contrib_p1_12m") or 0.0)),
            max(0.0, float(cf_map.get("auto_trad_contrib_p2_12m") or 0.0)),
        )
    elif "auto_trad_contrib_12m" in cf_map:
        tot_tc = max(0.0, float(cf_map.get("auto_trad_contrib_12m") or 0.0))
        p1_trad_c_base = tot_tc * eff_joint_p1_w
        p2_trad_c_base = tot_tc * eff_joint_p2_w
    else:
        tot_tc = max(
            0.0, float(profile.get(DecumulationKeys.STARTING_TRAD_CONTRIB_ANNUAL, 0.0) or 0.0)
        )
        p1_trad_c_base = tot_tc * eff_joint_p1_w
        p2_trad_c_base = tot_tc * eff_joint_p2_w

    if any(
        k in cf_map
        for k in (
            "auto_roth_hsa_contrib_p1_12m",
            "auto_roth_hsa_contrib_p2_12m",
            "cash_flow_source",
        )
    ):
        p1_roth_c_base, p2_roth_c_base = fold_single_filer_owner_amounts(
            has_partner,
            max(0.0, float(cf_map.get("auto_roth_hsa_contrib_p1_12m") or 0.0)),
            max(0.0, float(cf_map.get("auto_roth_hsa_contrib_p2_12m") or 0.0)),
        )
    elif "auto_roth_hsa_contrib_12m" in cf_map:
        tot_rc = max(0.0, float(cf_map.get("auto_roth_hsa_contrib_12m") or 0.0))
        p1_roth_c_base = tot_rc * eff_joint_p1_w
        p2_roth_c_base = tot_rc * eff_joint_p2_w
    else:
        tot_rc = max(
            0.0, float(profile.get(DecumulationKeys.STARTING_ROTH_HSA_CONTRIB_ANNUAL, 0.0) or 0.0)
        )
        p1_roth_c_base = tot_rc * eff_joint_p1_w
        p2_roth_c_base = tot_rc * eff_joint_p2_w

    raw_auto_trad_12m = p1_trad_c_base + p2_trad_c_base
    raw_auto_roth_hsa_12m = p1_roth_c_base + p2_roth_c_base

    household_size = max(
        2 if has_partner else 1,
        int(profile.get(DecumulationKeys.HOUSEHOLD_SIZE, 2 if has_partner else 1)),
    )
    state_code = str(require_profile_or_bucket_input(profile, DecumulationKeys.STATE, "profile")).strip().upper()
    if not state_code:
        raise ValueError("profile['state'] is required and cannot be empty.")
    state_tax_rate = max(
        0.0, float(require_profile_or_bucket_input(profile, DecumulationKeys.STATE_TAX_RATE, "profile"))
    )
    per_person_aca = max(
        0.0, float(require_profile_or_bucket_input(profile, DecumulationKeys.ACA_BENCHMARK_PREMIUM, "profile"))
    ) / max(1, household_size)
    prior_2yr_magi = max(0.0, float(require_profile_or_bucket_input(profile, DecumulationKeys.PRIOR_2YR_MAGI, "profile")))
    prior_1yr_magi = max(0.0, float(require_profile_or_bucket_input(profile, DecumulationKeys.PRIOR_1YR_MAGI, "profile")))
    legacy_tax_rate = resolve_legacy_tax_rate(profile)
    eff_optimization_goal, dp_trad_tax_rate, dp_roth_factor = resolve_dp_terminal_valuation(
        real_return,
        legacy_tax_rate,
        optimization_goal=normalize_optimization_goal(
            profile.get(DecumulationKeys.OPTIMIZATION_GOAL), strict=False
        ),
    )
    enable_sepp = bool(profile.get(DecumulationKeys.ENABLE_SEPP, False))
    extend_senior_bonus = bool(profile.get(DecumulationKeys.EXTEND_SENIOR_BONUS, False))
    inflation_rate = max(
        0.0,
        float(profile.get(DecumulationKeys.INFLATION_RATE, CALC_DEFAULT_INFLATION_RATE)),
    )
    derived_emp_1 = max(0.0, float(buckets.get("derived_p1_employer_plan_bal") or 0.0))
    derived_emp_2 = max(0.0, float(buckets.get("derived_p2_employer_plan_bal") or 0.0))
    raw_emp_1, raw_emp_2 = fold_single_filer_owner_amounts(has_partner, derived_emp_1, derived_emp_2)
    p1_prior_emp_raw = max(
        0.0,
        float(
            buckets.get("prior_year_end_p1_employer_plan_bal", derived_emp_1)
            if buckets.get("prior_year_end_p1_employer_plan_bal") is not None
            else derived_emp_1
        ),
    )
    p2_prior_emp_raw = max(
        0.0,
        float(
            buckets.get("prior_year_end_p2_employer_plan_bal", derived_emp_2)
            if buckets.get("prior_year_end_p2_employer_plan_bal") is not None
            else derived_emp_2
        ),
    )
    raw_yr0_emp_1, raw_yr0_emp_2 = fold_single_filer_owner_amounts(
        has_partner, p1_prior_emp_raw, p2_prior_emp_raw
    )

    ben_specs, init_ben_bals, init_ben_rmd_bases = build_beneficiary_specs_from_buckets(
        buckets=buckets,
        birth_year_1=birth_year_1,
        birth_year_2=birth_year_2,
    )
    ben_roth_ids = tuple(s.account_id for s in ben_specs if s.tax_type == ACCOUNT_TYPE_ROTH)
    ben_bal_map_init = dict(init_ben_bals)
    ben_trad_init = sum(
        bal for s in ben_specs if s.tax_type == ACCOUNT_TYPE_TRADITIONAL for bal in (ben_bal_map_init.get(s.account_id, 0.0),)
    )
    ben_roth_init = sum(
        bal for s in ben_specs if s.tax_type == ACCOUNT_TYPE_ROTH for bal in (ben_bal_map_init.get(s.account_id, 0.0),)
    )
    expiring_ben_trad_specs = tuple(
        s
        for s in ben_specs
        if s.tax_type == ACCOUNT_TYPE_TRADITIONAL
        and s.final_year is not None
        and ben_bal_map_init.get(s.account_id, 0.0) > 1e-2
    )
    expiring_ben_trad_ids = frozenset(s.account_id for s in expiring_ben_trad_specs)
    has_expiring_ben_trad = len(expiring_ben_trad_specs) > 0

    raw_trad_bucket = max(0.0, float(buckets.get(DecumulationKeys.TRAD_BAL, 0.0)))
    total_trad_init = max(0.0, raw_trad_bucket - ben_trad_init)
    if has_partner:
        p1_trad_raw = float(require_profile_or_bucket_input(buckets, DecumulationKeys.PERSON_1_TRAD_BAL, "buckets"))
        p2_trad_raw = float(require_profile_or_bucket_input(buckets, DecumulationKeys.PERSON_2_TRAD_BAL, "buckets"))
    else:
        p1_trad_raw = total_trad_init
        p2_trad_raw = 0.0
    if has_partner and (p1_trad_raw + p2_trad_raw) > 0.0:
        scale_t = total_trad_init / (p1_trad_raw + p2_trad_raw)
        init_t1 = p1_trad_raw * scale_t
        init_t2 = p2_trad_raw * scale_t
    else:
        init_t1 = total_trad_init
        init_t2 = 0.0

    if has_partner:
        raw_prior_t1 = buckets.get(DecumulationKeys.PRIOR_YEAR_END_PERSON_1_TRAD_BAL)
        raw_prior_t2 = buckets.get(DecumulationKeys.PRIOR_YEAR_END_PERSON_2_TRAD_BAL)
        prior_t1_yr0: Optional[float] = (
            max(0.0, float(raw_prior_t1)) if raw_prior_t1 is not None else None
        )
        prior_t2_yr0: Optional[float] = (
            max(0.0, float(raw_prior_t2)) if raw_prior_t2 is not None else None
        )
    else:
        raw_prior_tot = buckets.get(
            DecumulationKeys.PRIOR_YEAR_END_TRAD_BAL,
            buckets.get(DecumulationKeys.PRIOR_YEAR_END_PERSON_1_TRAD_BAL),
        )
        prior_t1_yr0 = max(0.0, float(raw_prior_tot)) if raw_prior_tot is not None else None
        prior_t2_yr0 = None

    raw_roth_bucket = max(0.0, float(buckets.get(DecumulationKeys.ROTH_BAL, 0.0) or 0.0))
    init_hsa = max(0.0, float(buckets.get(DecumulationKeys.HSA_BAL, 0.0) or 0.0))
    if raw_roth_bucket <= 1e-9 and buckets.get("roth_only_bal") is not None:
        r_bal = max(0.0, float(buckets["roth_only_bal"] or 0.0) - ben_roth_init)
    else:
        r_bal = max(0.0, raw_roth_bucket - ben_roth_init - init_hsa)
    raw_roth_basis = buckets.get("roth_contribution_basis")
    init_roth_basis = (
        min(r_bal, max(0.0, float(raw_roth_basis))) if raw_roth_basis is not None else r_bal
    )
    init_unseasoned_convs = tuple(
        (int(yr), round(float(amt), 2))
        for yr, amt in (buckets.get("initial_unseasoned_conversions") or ())
        if float(amt) > 1e-4
    )
    raw_taxable_bal = max(0.0, float(buckets.get(DecumulationKeys.TAXABLE_BAL, 0.0)))
    cash_in_buckets = max(0.0, float(buckets.get(DecumulationKeys.CASH_BAL, 0.0)))
    x_bal = raw_taxable_bal + cash_in_buckets
    x_basis = (
        0.0
        if x_bal <= 1e-9
        else max(
            0.0,
            float(require_profile_or_bucket_input(buckets, DecumulationKeys.TAXABLE_BASIS_TOTAL, "buckets"))
            + cash_in_buckets,
        )
    )

    if fixed_income_assumptions is not None:
        fi_assumptions = fixed_income_assumptions
    else:
        fi_assumptions, _ = resolve_fixed_income_assumptions_from_profile(
            {**profile, DecumulationKeys.INFLATION_RATE: inflation_rate},
            db_path=db_path,
        )

    has_legacy_cash_override = (
        profile.get(DecumulationKeys.CASH_PERCENT_CASH) is not None
        and working_allocation is None
        and retirement_allocation is None
        and working_equity_dividend_yield is None
        and retirement_equity_dividend_yield is None
    )
    if profile.get(DecumulationKeys.CASH_PERCENT_CASH) is not None:
        eff_cash_pct = min(1.0, max(0.0, float(profile[DecumulationKeys.CASH_PERCENT_CASH])))
        work_taxable_yield_rate: Optional[float] = None
    else:
        if DecumulationKeys.BUCKET_ALLOCATIONS in buckets and x_bal > 0.0:
            tax_alloc_map = buckets[DecumulationKeys.BUCKET_ALLOCATIONS].get(
                DecumulationKeys.TAXABLE, {}
            )
            b_sh = min(1.0, max(0.0, float(tax_alloc_map.get(DecumulationKeys.BOND_PCT, 0.0)) / 100.0))
            c_sh = min(1.0, max(0.0, float(tax_alloc_map.get(DecumulationKeys.CASH_PCT, 0.0)) / 100.0))
            work_bond_share = min(1.0, max(0.0, (raw_taxable_bal * b_sh) / x_bal))
            work_cash_share = min(1.0, max(0.0, (raw_taxable_bal * c_sh + cash_in_buckets) / x_bal))
        elif DecumulationKeys.OVERALL_ALLOCATION in buckets:
            oa_map = buckets[DecumulationKeys.OVERALL_ALLOCATION]
            work_bond_share = min(1.0, max(0.0, float(oa_map.get(DecumulationKeys.BOND_PCT, 0.0)) / 100.0))
            work_cash_share = min(1.0, max(0.0, float(oa_map.get(DecumulationKeys.CASH_PCT, 0.0)) / 100.0))
        else:
            work_bond_share = 0.0
            work_cash_share = min(1.0, max(0.0, cash_in_buckets / x_bal)) if x_bal > 0.0 else 0.0
        eff_cash_pct = min(1.0, max(0.0, work_bond_share + work_cash_share))
        work_taxable_yield_rate = fi_assumptions.taxable_interest_yield_rate(
            work_bond_share, work_cash_share
        )

    (
        resolved_work_alloc,
        resolved_ret_alloc,
        resolved_work_div,
        resolved_ret_div,
    ) = resolve_default_lifecycle_location_inputs(
        profile=profile,
        buckets=buckets,
        effectively_retired=bool(is_retired_1 and (not has_partner or is_retired_2)),
        working_allocation=working_allocation,
        retirement_allocation=retirement_allocation,
        working_equity_dividend_yield=working_equity_dividend_yield,
        retirement_equity_dividend_yield=retirement_equity_dividend_yield,
        db_path=db_path,
    )
    eff_asset_location_mode = (
        ASSET_LOCATION_MODE_UNIFORM
        if has_legacy_cash_override
        else normalize_asset_location_mode(
            profile.get("asset_location_mode", ASSET_LOCATION_MODE_TAX_EFFICIENT)
        )
    )
    if resolved_work_alloc is not None:
        work_w_stock, work_w_bond, work_w_cash = _resolve_household_sleeve_weights(
            buckets,
            resolved_work_alloc,
            trad_tot=total_trad_init,
            roth_hsa_tot=r_bal + init_hsa,
            raw_taxable_bal=raw_taxable_bal,
            cash_in_buckets=cash_in_buckets,
        )
    elif working_real_return is not None:
        work_w_stock, work_w_bond, work_w_cash = (1.0, 0.0, 0.0)
    else:
        work_w_stock, work_w_bond, work_w_cash = _resolve_household_sleeve_weights(
            buckets,
            None,
            trad_tot=total_trad_init,
            roth_hsa_tot=r_bal + init_hsa,
            raw_taxable_bal=raw_taxable_bal,
            cash_in_buckets=cash_in_buckets,
        )
    ret_w_stock, ret_w_bond, ret_w_cash = _resolve_household_sleeve_weights(
        buckets,
        resolved_ret_alloc,
        trad_tot=total_trad_init,
        roth_hsa_tot=r_bal + init_hsa,
        raw_taxable_bal=raw_taxable_bal,
        cash_in_buckets=cash_in_buckets,
    )
    eff_y_bond: Optional[float] = (
        None if has_legacy_cash_override else fi_assumptions.bond_nominal_yield_dec
    )
    eff_y_cash: Optional[float] = (
        None if has_legacy_cash_override else fi_assumptions.cash_nominal_yield_dec
    )
    prof_div_fallback = max(0.0, float(profile.get("equity_dividend_yield_dec", 0.0) or 0.0))
    eff_work_y_div = (
        max(0.0, float(working_equity_dividend_yield))
        if working_equity_dividend_yield is not None
        else (
            prof_div_fallback
            if has_legacy_cash_override
            else (
                max(0.0, float(resolved_work_div))
                if resolved_work_div is not None
                else prof_div_fallback
            )
        )
    )
    eff_ret_y_div = (
        max(0.0, float(retirement_equity_dividend_yield))
        if retirement_equity_dividend_yield is not None
        else (
            prof_div_fallback
            if has_legacy_cash_override
            else (
                max(0.0, float(resolved_ret_div))
                if resolved_ret_div is not None
                else prof_div_fallback
            )
        )
    )
    local_tax_rate = max(0.0, float(profile.get("local_tax_rate", 0.0) or 0.0))
    raw_flat_st_ovr = profile.get("flat_state_tax_rate_override")
    flat_state_tax_rate_override: Optional[float] = (
        max(0.0, float(raw_flat_st_ovr)) if raw_flat_st_ovr is not None else None
    )
    future_state = str(profile.get("future_state", "") or "").strip().upper()
    raw_fut_yr = profile.get("future_state_year")
    future_state_year: Optional[int] = (
        int(raw_fut_yr) if (future_state and raw_fut_yr is not None) else None
    )
    extend_salt_cap = bool(profile.get("extend_salt_cap", False))
    raw_sched_a = profile.get("schedule_a")
    if isinstance(raw_sched_a, ScheduleADeductionInputs):
        schedule_a: Optional[ScheduleADeductionInputs] = raw_sched_a
    elif isinstance(raw_sched_a, dict):
        schedule_a = ScheduleADeductionInputs(
            property_tax=max(0.0, float(raw_sched_a.get("property_tax", 0.0) or 0.0)),
            mortgage_interest=max(0.0, float(raw_sched_a.get("mortgage_interest", 0.0) or 0.0)),
            charitable=max(0.0, float(raw_sched_a.get("charitable", 0.0) or 0.0)),
            medical=max(0.0, float(raw_sched_a.get("medical", 0.0) or 0.0)),
        )
    else:
        schedule_a = None
    raw_sched_a_by_yr = profile.get("schedule_a_by_year")
    schedule_a_by_year: Optional[Tuple[Tuple[int, ScheduleADeductionInputs], ...]] = (
        tuple((int(y_k), sa_v) for y_k, sa_v in raw_sched_a_by_yr)
        if raw_sched_a_by_yr
        else None
    )

    capex_lookup = build_capex_lookup(capex_schedule, current_year, age_1)

    emp_bal_1 = min(init_t1, raw_emp_1) if not is_retired_1 else 0.0
    emp_bal_2 = min(init_t2, raw_emp_2) if (has_partner and not is_retired_2) else 0.0
    p1_qcd_inelig_sh = min(1.0, raw_emp_1 / init_t1) if init_t1 > 0.0 else 0.0
    p2_qcd_inelig_sh = (
        min(1.0, raw_emp_2 / init_t2) if (has_partner and init_t2 > 0.0) else 0.0
    )
    def _ytd_val(key: str) -> float:
        raw_v = cf_map.get(key)
        if raw_v is None:
            raw_v = buckets.get(key, 0.0)
        return max(0.0, float(raw_v or 0.0))

    yr0_p1_qcd_ytd, yr0_p2_qcd_ytd = fold_single_filer_owner_amounts(
        has_partner,
        _ytd_val(DecumulationKeys.PERSON_1_QCD_YTD),
        _ytd_val(DecumulationKeys.PERSON_2_QCD_YTD),
    )
    yr0_p1_rmd_ytd, yr0_p2_rmd_ytd = fold_single_filer_owner_amounts(
        has_partner,
        _ytd_val(DecumulationKeys.PERSON_1_RMD_WITHDRAWN_YTD),
        _ytd_val(DecumulationKeys.PERSON_2_RMD_WITHDRAWN_YTD),
    )
    has_emp_rmd_ytd_keys = any(
        k in cf_map or k in buckets
        for k in ("person_1_emp_rmd_withdrawn_ytd", "person_2_emp_rmd_withdrawn_ytd")
    )
    if has_emp_rmd_ytd_keys:
        raw_p1_emp_rmd_ytd, raw_p2_emp_rmd_ytd = fold_single_filer_owner_amounts(
            has_partner,
            _ytd_val("person_1_emp_rmd_withdrawn_ytd"),
            _ytd_val("person_2_emp_rmd_withdrawn_ytd"),
        )
        yr0_p1_emp_rmd_ytd: Optional[float] = raw_p1_emp_rmd_ytd
        yr0_p2_emp_rmd_ytd: Optional[float] = raw_p2_emp_rmd_ytd if has_partner else None
    else:
        yr0_p1_emp_rmd_ytd = None
        yr0_p2_emp_rmd_ytd = None
    yr0_p1_roth_conv_ytd, yr0_p2_roth_conv_ytd = fold_single_filer_owner_amounts(
        has_partner,
        _ytd_val(DecumulationKeys.PERSON_1_ROTH_CONVERTED_YTD),
        _ytd_val(DecumulationKeys.PERSON_2_ROTH_CONVERTED_YTD),
    )
    yr0_p1_non_rmd_trad_ytd, yr0_p2_non_rmd_trad_ytd = fold_single_filer_owner_amounts(
        has_partner,
        _ytd_val("person_1_non_rmd_trad_withdrawn_ytd"),
        _ytd_val("person_2_non_rmd_trad_withdrawn_ytd"),
    )
    yr0_p1_sepp_ytd, yr0_p2_sepp_ytd = fold_single_filer_owner_amounts(
        has_partner,
        _ytd_val(DecumulationKeys.PERSON_1_SEPP_WITHDRAWN_YTD),
        _ytd_val(DecumulationKeys.PERSON_2_SEPP_WITHDRAWN_YTD),
    )
    yr0_p1_sepp_ytd += yr0_p1_non_rmd_trad_ytd
    yr0_p2_sepp_ytd += yr0_p2_non_rmd_trad_ytd
    yr0_ben_trad_rmd_ytd = sum(
        s.ytd_rmd_withdrawn for s in ben_specs if s.tax_type == ACCOUNT_TYPE_TRADITIONAL
    )
    yr0_realized_ord_ytd = (
        yr0_p1_rmd_ytd
        + yr0_p2_rmd_ytd
        + yr0_ben_trad_rmd_ytd
        + yr0_p1_roth_conv_ytd
        + yr0_p2_roth_conv_ytd
        + yr0_p1_sepp_ytd
        + yr0_p2_sepp_ytd
    )
    has_yr0_ytd = bool(
        yr0_realized_ord_ytd > 0.0
        or yr0_p1_qcd_ytd > 0.0
        or yr0_p2_qcd_ytd > 0.0
        or any(s.eligible_ytd_qcd_distributed > 0.0 for s in ben_specs)
    )

    init_work_state = AccountState(
        trad_primary_bal=init_t1,
        trad_younger_bal=init_t2,
        roth_bal=r_bal,
        hsa_bal=init_hsa,
        roth_contrib_basis=init_roth_basis,
        unseasoned_conversions=init_unseasoned_convs,
        taxable_bal=x_bal,
        taxable_basis=x_basis,
        beneficiary_balances=init_ben_bals,
        beneficiary_roth_ids=ben_roth_ids,
        trad_primary_emp_bal=min(init_t1, raw_emp_1),
        trad_younger_emp_bal=(min(init_t2, raw_emp_2) if has_partner else 0.0),
    )
    horizon_1 = end_age_1 - age_1 + 1
    horizon_2 = (end_age_2 - age_2 + 1) if has_partner else horizon_1
    total_horizon = max(1, horizon_1, horizon_2) if has_partner else max(1, horizon_1)

    # Pure-register liability payoff plan (Item 11: 0 synthetic overrides, Checking -> Loan transfers + card APR avalanche)
    raw_accts_snap = buckets.get("accounts_snapshot") or buckets.get("accounts")
    if raw_accts_snap is None and db_path is not None and float(buckets.get("liability_bal", 0.0) or 0.0) < -0.005:
        raw_accts_snap = list_accounts(db_path=db_path)
        if not cf_map:
            cf_map = compute_register_cash_flow_telemetry(
                db_path=db_path,
                profile=profile,
                buckets=buckets,
            )
    accts_for_liab = list(raw_accts_snap) if isinstance(raw_accts_snap, (list, tuple)) else []

    planned_ret_offset = total_horizon
    for _y_probe in range(total_horizon):
        _ca1 = age_1 + _y_probe
        _ca2 = age_2 + _y_probe
        _p1a = _ca1 <= end_age_1
        _p2a = has_partner and (_ca2 <= end_age_2)
        _p1r = (not _p1a) or is_retired_1 or (_ca1 >= ret_age_1)
        _p2r = (not has_partner) or (not _p2a) or is_retired_2 or (_ca2 >= ret_age_2)
        if _p1r and _p2r:
            planned_ret_offset = _y_probe
            break

    resolved_planning = bool(profile.get("_retirement_planning_resolved"))
    ret_spend_mode = normalize_retirement_spend_mode(
        (
            profile.get(DecumulationKeys.RETIREMENT_SPEND_MODE)
            or cf_map.get("retirement_spend_mode")
        )
        if resolved_planning
        else (
            cf_map.get("retirement_spend_mode")
            or profile.get(DecumulationKeys.RETIREMENT_SPEND_MODE)
        ),
        strict=False,
    )
    # Intentional simplification (<1% impact): pre-retirement liability payoff uses steady-state
    # cash-flow run-rate without iterative tax/CapEx feedback coupling (<1% impact relative to σ
    # variance), while tracking any unpaid working-year revolving shortfall so non-mortgage debt
    # is settled at retirement rather than erased (`P1-23`).
    liab_plan, liab_specs, working_permanent_spend = resolve_household_liability_payoff_plan(
        accounts=accts_for_liab,
        cash_flow=cf_map,
        start_year=current_year,
        horizon_years=max(total_horizon, 45),
        inflation_rate=inflation_rate,
        base_core_spend=base_annual_spend,
        retirement_year_offset=planned_ret_offset,
        fallback_earned_income=(inc_1 + inc_2),
        fallback_external_ret_contrib=(raw_auto_trad_12m + raw_auto_roth_hsa_12m),
        subtract_temp_interest_when_starting_estimates=False,
        filing_status=norm_fs,
    )
    has_liabilities = len(liab_specs) > 0
    if schedule_a is None and schedule_a_by_year is None:
        schedule_a, schedule_a_by_year = resolve_household_schedule_a_inputs(
            profile=profile,
            cash_flow=cf_map,
            liab_plan=liab_plan,
            start_year=current_year,
            horizon_years=total_horizon,
        )
    work_profile = TaxPlanningProfile(
        filing_status=norm_fs,
        household_size=household_size,
        state=state_code,
        state_tax_rate=state_tax_rate,
        per_person_aca_premium=per_person_aca,
        avoid_medicaid=(per_person_aca > 0.0),
        spouse_age_diff=(age_2 - age_1) if has_partner else 0,
        younger_spouse_trad_share=(init_t2 / total_trad_init) if (has_partner and total_trad_init > 0.0) else 0.0,
        birth_year=birth_year_1,
        spouse_birth_year=birth_year_2,
        cash_percent_cash=eff_cash_pct,
        enable_sepp=enable_sepp,
        inflation_rate=inflation_rate,
        optimization_goal=eff_optimization_goal,
        legacy_tax_rate=legacy_tax_rate,
        medicaid_margin=1.0,
        employer_plan_bal=emp_bal_1,
        spouse_employer_plan_bal=emp_bal_2,
        extend_senior_bonus=extend_senior_bonus,
        primary_end_age=end_age_1,
        spouse_end_age=end_age_2 if has_partner else None,
        taxable_interest_yield_rate=work_taxable_yield_rate,
        beneficiary_specs=ben_specs,
        primary_qcd_ineligible_share=p1_qcd_inelig_sh,
        younger_qcd_ineligible_share=p2_qcd_inelig_sh,
        local_tax_rate=local_tax_rate,
        flat_state_tax_rate_override=flat_state_tax_rate_override,
        future_state=future_state,
        future_state_year=future_state_year,
        schedule_a=schedule_a,
        schedule_a_by_year=schedule_a_by_year,
        extend_salt_cap=extend_salt_cap,
        asset_location_mode=eff_asset_location_mode,
        w_stock=work_w_stock,
        w_bond=work_w_bond,
        w_cash=work_w_cash,
        r_bond=fi_assumptions.bond_real_return_dec,
        r_cash=fi_assumptions.cash_real_return_dec,
        y_bond=eff_y_bond,
        y_cash=eff_y_cash,
        y_stock_div=eff_work_y_div,
    )
    if ret_spend_mode == RETIREMENT_SPEND_MODE_PLANNED_BUDGET:
        if resolved_planning and DecumulationKeys.PLANNED_RETIREMENT_SPEND in profile:
            raw_planned_ret_spend = profile[DecumulationKeys.PLANNED_RETIREMENT_SPEND]
        else:
            raw_planned_ret_spend = (
                cf_map["planned_retirement_spend"]
                if "planned_retirement_spend" in cf_map
                else profile.get(DecumulationKeys.PLANNED_RETIREMENT_SPEND, 0.0)
            )
        retirement_base_spend = max(0.0, float(raw_planned_ret_spend or 0.0))
    else:
        retirement_base_spend = working_permanent_spend

    return PreparedLifecycleContext(
        eff_working_real_return=eff_working_real_return,
        current_year=current_year,
        norm_fs=norm_fs,
        has_partner=has_partner,
        age_1=age_1,
        age_2=age_2,
        ret_age_1=ret_age_1,
        ret_age_2=ret_age_2,
        end_age_1=end_age_1,
        end_age_2=end_age_2,
        birth_year_1=birth_year_1,
        birth_year_2=birth_year_2,
        is_retired_1=is_retired_1,
        is_retired_2=is_retired_2,
        ss_fra_1=ss_fra_1,
        ss_fra_2=ss_fra_2,
        ss_claim_1=ss_claim_1,
        ss_claim_2=ss_claim_2,
        adj_ss_1=adj_ss_1,
        adj_ss_2=adj_ss_2,
        pen_1=pen_1,
        pen_2=pen_2,
        pen_start_1=pen_start_1,
        pen_start_2=pen_start_2,
        pen_end_1=pen_end_1,
        pen_end_2=pen_end_2,
        pen_cola_1=pen_cola_1,
        pen_cola_2=pen_cola_2,
        inc_1=inc_1,
        inc_2=inc_2,
        p1_trad_c_base=p1_trad_c_base,
        p2_trad_c_base=p2_trad_c_base,
        p1_roth_c_base=p1_roth_c_base,
        p2_roth_c_base=p2_roth_c_base,
        household_size=household_size,
        state_code=state_code,
        state_tax_rate=state_tax_rate,
        per_person_aca=per_person_aca,
        prior_2yr_magi=prior_2yr_magi,
        prior_1yr_magi=prior_1yr_magi,
        legacy_tax_rate=legacy_tax_rate,
        eff_optimization_goal=eff_optimization_goal,
        dp_trad_tax_rate=dp_trad_tax_rate,
        dp_roth_factor=dp_roth_factor,
        enable_sepp=enable_sepp,
        extend_senior_bonus=extend_senior_bonus,
        inflation_rate=inflation_rate,
        raw_emp_1=raw_emp_1,
        raw_emp_2=raw_emp_2,
        raw_yr0_emp_1=raw_yr0_emp_1,
        raw_yr0_emp_2=raw_yr0_emp_2,
        ben_specs=ben_specs,
        init_ben_bals=init_ben_bals,
        init_ben_rmd_bases=init_ben_rmd_bases,
        ben_bal_map_init=ben_bal_map_init,
        expiring_ben_trad_specs=expiring_ben_trad_specs,
        expiring_ben_trad_ids=expiring_ben_trad_ids,
        has_expiring_ben_trad=has_expiring_ben_trad,
        init_t1=init_t1,
        init_t2=init_t2,
        prior_t1_yr0=prior_t1_yr0,
        prior_t2_yr0=prior_t2_yr0,
        r_bal=r_bal,
        x_bal=x_bal,
        x_basis=x_basis,
        cash_in_buckets=cash_in_buckets,
        fi_assumptions=fi_assumptions,
        eff_cash_pct=eff_cash_pct,
        work_taxable_yield_rate=work_taxable_yield_rate,
        capex_lookup=capex_lookup,
        emp_bal_1=emp_bal_1,
        emp_bal_2=emp_bal_2,
        p1_qcd_inelig_sh=p1_qcd_inelig_sh,
        p2_qcd_inelig_sh=p2_qcd_inelig_sh,
        yr0_p1_qcd_ytd=yr0_p1_qcd_ytd,
        yr0_p2_qcd_ytd=yr0_p2_qcd_ytd,
        yr0_p1_rmd_ytd=yr0_p1_rmd_ytd,
        yr0_p2_rmd_ytd=yr0_p2_rmd_ytd,
        yr0_p1_roth_conv_ytd=yr0_p1_roth_conv_ytd,
        yr0_p2_roth_conv_ytd=yr0_p2_roth_conv_ytd,
        yr0_p1_sepp_ytd=yr0_p1_sepp_ytd,
        yr0_p2_sepp_ytd=yr0_p2_sepp_ytd,
        yr0_realized_ord_ytd=yr0_realized_ord_ytd,
        has_yr0_ytd=has_yr0_ytd,
        work_profile=work_profile,
        init_work_state=init_work_state,
        total_horizon=total_horizon,
        liab_plan=liab_plan,
        has_liabilities=has_liabilities,
        working_permanent_spend=working_permanent_spend,
        retirement_base_spend=retirement_base_spend,
        yr0_p1_emp_rmd_ytd=yr0_p1_emp_rmd_ytd,
        yr0_p2_emp_rmd_ytd=yr0_p2_emp_rmd_ytd,
        ret_asset_location_mode=eff_asset_location_mode,
        ret_w_stock=ret_w_stock,
        ret_w_bond=ret_w_bond,
        ret_w_cash=ret_w_cash,
        ret_r_bond=fi_assumptions.bond_real_return_dec,
        ret_r_cash=fi_assumptions.cash_real_return_dec,
        ret_y_bond=eff_y_bond,
        ret_y_cash=eff_y_cash,
        ret_y_stock_div=eff_ret_y_div,
        has_explicit_working_return=(working_real_return is not None),
        work_w_stock=work_w_stock,
        work_w_bond=work_w_bond,
        work_w_cash=work_w_cash,
        work_y_stock_div=eff_work_y_div,
    )


def _run_working_horizon_phase(ctx: PreparedLifecycleContext) -> WorkingPhaseResult:
    curr_state = ctx.init_work_state
    work_year_context: List[Dict[str, Any]] = []
    pre_ret_rows: List[AnnualTrajectoryRow] = []
    agi_history: Dict[int, float] = {
        ctx.current_year - 2: ctx.prior_2yr_magi,
        ctx.current_year - 1: ctx.prior_1yr_magi,
    }
    ret_offset = 0
    emp_bal_1 = ctx.emp_bal_1
    emp_bal_2 = ctx.emp_bal_2
    adj_ss_1 = ctx.adj_ss_1
    adj_ss_2 = ctx.adj_ss_2
    work_sepp_1: Optional[OwnerSeppSchedule] = None
    work_sepp_2: Optional[OwnerSeppSchedule] = None
    withheld_ss_months_1 = 0.0
    withheld_ss_months_2 = 0.0
    unpaid_cc_shortfall_real = 0.0

    for yr_off in range(ctx.total_horizon):
        cur_a1 = ctx.age_1 + yr_off
        cur_a2 = ctx.age_2 + yr_off
        p1_alive = cur_a1 <= ctx.end_age_1
        p2_alive = ctx.has_partner and (cur_a2 <= ctx.end_age_2)
        p1_ret = (not p1_alive) or ctx.is_retired_1 or (cur_a1 >= ctx.ret_age_1)
        p2_ret = (not ctx.has_partner) or (not p2_alive) or ctx.is_retired_2 or (cur_a2 >= ctx.ret_age_2)
        if p1_ret and p2_ret:
            ret_offset = yr_off
            break

        if p1_ret:
            emp_bal_1 = 0.0
        if p2_ret:
            emp_bal_2 = 0.0

        if ctx.enable_sepp and p1_alive and p1_ret and work_sepp_1 is None and cur_a1 < ROTH_PENALTY_FREE_AGE:
            work_sepp_1 = build_owner_sepp_schedule(
                curr_state.trad_primary_bal + (ctx.yr0_p1_sepp_ytd if yr_off == 0 else 0.0),
                cur_a1,
                True,
            )
        if ctx.enable_sepp and p2_alive and p2_ret and work_sepp_2 is None and cur_a2 < ROTH_PENALTY_FREE_AGE:
            work_sepp_2 = build_owner_sepp_schedule(
                curr_state.trad_younger_bal + (ctx.yr0_p2_sepp_ytd if yr_off == 0 else 0.0),
                cur_a2,
                True,
            )

        cal_yr = ctx.current_year + yr_off
        c_entry = ctx.capex_lookup.for_offset(yr_off)
        c_out, c_win, c_ongoing = extract_capex_outflow_and_windfall(c_entry)
        c_qcd_p1, c_qcd_p2 = fold_single_filer_owner_amounts(
            ctx.has_partner, *extract_capex_qcd_by_owner(c_entry)
        )
        if yr_off == 0:
            c_qcd_p1 = max(0.0, c_qcd_p1 - ctx.yr0_p1_qcd_ytd)
            c_qcd_p2 = max(0.0, c_qcd_p2 - ctx.yr0_p2_qcd_ytd)

        earned_1_yr = ctx.inc_1 if (p1_alive and not p1_ret) else 0.0
        earned_2_yr = ctx.inc_2 if (p2_alive and not p2_ret) else 0.0

        # SSA §402(q)(7): recompute benefit at FRA (67) crediting pre-FRA earnings-test withheld months
        eff_adj_ss_1 = adj_ss_1
        if cur_a1 >= SOCIAL_SECURITY_FULL_RETIREMENT_AGE and withheld_ss_months_1 > 0.0 and ctx.ss_claim_1 < SOCIAL_SECURITY_FULL_RETIREMENT_AGE:
            recomp_age_1 = min(
                SOCIAL_SECURITY_FULL_RETIREMENT_AGE,
                int(round(ctx.ss_claim_1 + (withheld_ss_months_1 / 12.0))),
            )
            eff_adj_ss_1 = adjust_ss_benefit_for_claim_age(ctx.ss_fra_1 / 12.0, claim_age=recomp_age_1) * 12.0

        eff_adj_ss_2 = adj_ss_2
        if ctx.has_partner and cur_a2 >= SOCIAL_SECURITY_FULL_RETIREMENT_AGE and withheld_ss_months_2 > 0.0 and ctx.ss_claim_2 < SOCIAL_SECURITY_FULL_RETIREMENT_AGE:
            recomp_age_2 = min(
                SOCIAL_SECURITY_FULL_RETIREMENT_AGE,
                int(round(ctx.ss_claim_2 + (withheld_ss_months_2 / 12.0))),
            )
            eff_adj_ss_2 = adjust_ss_benefit_for_claim_age(ctx.ss_fra_2 / 12.0, claim_age=recomp_age_2) * 12.0

        ss_this_yr, pen_this_yr, add_wm_1, add_wm_2 = evaluate_household_ss_and_pension_at_age(
            age=cur_a1,
            has_partner=ctx.has_partner,
            spouse_age_diff=(ctx.age_2 - ctx.age_1) if ctx.has_partner else 0,
            primary_end_age=ctx.end_age_1,
            spouse_end_age=ctx.end_age_2 if ctx.has_partner else None,
            ss_benefit=eff_adj_ss_1,
            ss_start_age=ctx.ss_claim_1,
            spouse_ss_benefit=eff_adj_ss_2 if ctx.has_partner else 0.0,
            spouse_ss_start_age=ctx.ss_claim_2,
            ss_pia_1=ctx.ss_fra_1,
            ss_pia_2=ctx.ss_fra_2 if ctx.has_partner else 0.0,
            pension_income=ctx.pen_1,
            pension_start_age=ctx.pen_start_1,
            pension_end_age=ctx.pen_end_1,
            pension_1_has_cola=ctx.pen_cola_1,
            pension_anchor_age=ctx.age_1,
            spouse_pension_income=ctx.pen_2 if ctx.has_partner else 0.0,
            spouse_pension_start_age=ctx.pen_start_2,
            spouse_pension_end_age=ctx.pen_end_2,
            pension_2_has_cola=ctx.pen_cola_2,
            spouse_pension_anchor_age=ctx.age_2 if ctx.has_partner else None,
            inflation_rate=ctx.inflation_rate,
            primary_pension_active=bool(p1_ret),
            spouse_pension_active=bool(p2_ret),
            earned_income_1=(earned_1_yr / 0.75),
            earned_income_2=(earned_2_yr / 0.75),
            apply_earnings_test=True,
            return_withheld_months=True,
        )
        withheld_ss_months_1 += add_wm_1
        withheld_ss_months_2 += add_wm_2
        has_household_wages_yr = (earned_1_yr + earned_2_yr) > 0.0
        yr_p1_trad_c = ctx.p1_trad_c_base if (p1_alive and not p1_ret and has_household_wages_yr) else 0.0
        yr_p2_trad_c = (
            ctx.p2_trad_c_base
            if (ctx.has_partner and p2_alive and not p2_ret and has_household_wages_yr)
            else 0.0
        )
        yr_p1_roth_c = ctx.p1_roth_c_base if (p1_alive and not p1_ret and has_household_wages_yr) else 0.0
        yr_p2_roth_c = (
            ctx.p2_roth_c_base
            if (ctx.has_partner and p2_alive and not p2_ret and has_household_wages_yr)
            else 0.0
        )
        auto_trad_yr = yr_p1_trad_c + yr_p2_trad_c
        auto_roth_yr = yr_p1_roth_c + yr_p2_roth_c
        yr_loan_real = ctx.liab_plan.real_loan_outflow_for_year(cal_yr) if ctx.has_liabilities else 0.0
        yr_cc_real = ctx.liab_plan.real_cc_paydown_for_year(cal_yr) if ctx.has_liabilities else 0.0
        yr_end_liab_real = ctx.liab_plan.real_liability_bal_for_year(cal_yr) if ctx.has_liabilities else 0.0
        eff_work_spend_yr = max(0.0, ctx.working_permanent_spend + c_ongoing + yr_loan_real)
        yr_eff_emp_1 = (
            (
                min(
                    ctx.prior_t1_yr0 if ctx.prior_t1_yr0 is not None else ctx.init_t1,
                    ctx.raw_yr0_emp_1,
                )
                if not p1_ret
                else 0.0
            )
            if yr_off == 0
            else emp_bal_1
        )
        yr_eff_emp_2 = (
            (
                min(
                    ctx.prior_t2_yr0 if ctx.prior_t2_yr0 is not None else ctx.init_t2,
                    ctx.raw_yr0_emp_2,
                )
                if (ctx.has_partner and not p2_ret)
                else 0.0
            )
            if yr_off == 0
            else emp_bal_2
        )
        work_year_context.append(
            {
                "yr_off": yr_off,
                "cal_yr": cal_yr,
                "cur_a1": cur_a1,
                "cur_a2": cur_a2 if ctx.has_partner else None,
                "p1_ret": p1_ret,
                "p2_ret": p2_ret,
                "earned_1_yr": earned_1_yr,
                "earned_2_yr": earned_2_yr,
                "ss_this_yr": ss_this_yr,
                "pen_this_yr": pen_this_yr,
                "working_spend": eff_work_spend_yr,
                "cc_paydown": yr_cc_real,
                "end_liab": yr_end_liab_real,
                "c_out": c_out,
                "c_win": c_win,
                "qcd_1": c_qcd_p1,
                "qcd_2": c_qcd_p2,
                "emp_bal_1": yr_eff_emp_1,
                "emp_bal_2": yr_eff_emp_2,
                "auto_trad_yr": auto_trad_yr,
                "auto_roth_yr": auto_roth_yr,
                "p1_trad_yr": yr_p1_trad_c,
                "p2_trad_yr": yr_p2_trad_c,
            }
        )
        curr_state, work_row = execute_pre_retirement_working_step(
            curr_state,
            year=cal_yr,
            age_1=cur_a1,
            age_2=cur_a2 if ctx.has_partner else None,
            has_partner=ctx.has_partner,
            p1_retired=p1_ret,
            p2_retired=p2_ret,
            inc_1=earned_1_yr,
            inc_2=earned_2_yr,
            ss_income=ss_this_yr,
            pension_income=pen_this_yr,
            working_spend=eff_work_spend_yr,
            capex_outflow=c_out,
            windfall_inflow=c_win,
            real_return=ctx.eff_working_real_return,
            profile=ctx.work_profile,
            lookback_magi=agi_history[cal_yr - 2],
            p1_rmd_exempt_bal=yr_eff_emp_1,
            p2_rmd_exempt_bal=yr_eff_emp_2,
            p1_sepp_schedule=work_sepp_1,
            p2_sepp_schedule=work_sepp_2,
            p1_rmd_base_override=(ctx.prior_t1_yr0 if yr_off == 0 else None),
            p2_rmd_base_override=(ctx.prior_t2_yr0 if yr_off == 0 else None),
            p1_emp_rmd_base_override=(ctx.raw_yr0_emp_1 if yr_off == 0 else None),
            p2_emp_rmd_base_override=(ctx.raw_yr0_emp_2 if (ctx.has_partner and yr_off == 0) else None),
            planned_ben_trad_withdrawal=0.0,
            ben_rmd_base_overrides=(ctx.init_ben_rmd_bases if yr_off == 0 else None),
            auto_trad_contrib=auto_trad_yr,
            auto_roth_hsa_contrib=auto_roth_yr,
            p1_trad_contrib=yr_p1_trad_c,
            p2_trad_contrib=yr_p2_trad_c,
            planned_cc_paydown=yr_cc_real,
            ending_liability_bal=yr_end_liab_real,
            planned_qcd_1=c_qcd_p1,
            planned_qcd_2=c_qcd_p2,
            p1_qcd_ytd=(ctx.yr0_p1_qcd_ytd if yr_off == 0 else 0.0),
            p2_qcd_ytd=(ctx.yr0_p2_qcd_ytd if yr_off == 0 else 0.0),
            p1_rmd_ytd=(ctx.yr0_p1_rmd_ytd if yr_off == 0 else 0.0),
            p2_rmd_ytd=(ctx.yr0_p2_rmd_ytd if yr_off == 0 else 0.0),
            p1_emp_rmd_ytd=(ctx.yr0_p1_emp_rmd_ytd if yr_off == 0 else None),
            p2_emp_rmd_ytd=(ctx.yr0_p2_emp_rmd_ytd if (ctx.has_partner and yr_off == 0) else None),
            p1_roth_converted_ytd=(ctx.yr0_p1_roth_conv_ytd if yr_off == 0 else 0.0),
            p2_roth_converted_ytd=(ctx.yr0_p2_roth_conv_ytd if yr_off == 0 else 0.0),
            p1_sepp_ytd=(ctx.yr0_p1_sepp_ytd if yr_off == 0 else 0.0),
            p2_sepp_ytd=(ctx.yr0_p2_sepp_ytd if yr_off == 0 else 0.0),
            realized_ordinary_income_ytd=(ctx.yr0_realized_ord_ytd if yr_off == 0 else 0.0),
            apply_ytd_offsets=(yr_off == 0 and ctx.has_yr0_ytd),
        )
        work_sepp_1, work_sepp_2 = advance_owner_sepp_schedules(
            work_sepp_1,
            work_sepp_2,
            work_row,
            ctx.work_profile,
            primary_rmd_exempt_bal=yr_eff_emp_1,
            younger_rmd_exempt_bal=yr_eff_emp_2,
            primary_rmd_base_override=(ctx.prior_t1_yr0 if yr_off == 0 else None),
            younger_rmd_base_override=(ctx.prior_t2_yr0 if yr_off == 0 else None),
            primary_emp_rmd_base_override=(ctx.raw_yr0_emp_1 if yr_off == 0 else None),
            younger_emp_rmd_base_override=(ctx.raw_yr0_emp_2 if (ctx.has_partner and yr_off == 0) else None),
            primary_qcd_ytd=(ctx.yr0_p1_qcd_ytd if yr_off == 0 else 0.0),
            younger_qcd_ytd=(ctx.yr0_p2_qcd_ytd if yr_off == 0 else 0.0),
            primary_rmd_ytd=(ctx.yr0_p1_rmd_ytd if yr_off == 0 else 0.0),
            younger_rmd_ytd=(ctx.yr0_p2_rmd_ytd if yr_off == 0 else 0.0),
            primary_emp_rmd_ytd=(ctx.yr0_p1_emp_rmd_ytd if yr_off == 0 else None),
            younger_emp_rmd_ytd=(ctx.yr0_p2_emp_rmd_ytd if (ctx.has_partner and yr_off == 0) else None),
            primary_roth_converted_ytd=(ctx.yr0_p1_roth_conv_ytd if yr_off == 0 else 0.0),
            younger_roth_converted_ytd=(ctx.yr0_p2_roth_conv_ytd if yr_off == 0 else 0.0),
            primary_sepp_ytd=(ctx.yr0_p1_sepp_ytd if yr_off == 0 else 0.0),
            younger_sepp_ytd=(ctx.yr0_p2_sepp_ytd if yr_off == 0 else 0.0),
            apply_ytd_offsets=(yr_off == 0 and ctx.has_yr0_ytd),
        )
        applied_p1_tc = yr_p1_trad_c if work_row.pre_tax_contrib > 0.0 else 0.0
        applied_p2_tc = yr_p2_trad_c if work_row.pre_tax_contrib > 0.0 else 0.0
        if not p1_ret and emp_bal_1 > 0.0:
            emp_bal_1 = min(
                curr_state.trad_primary_bal,
                max(0.0, emp_bal_1 * (1.0 + ctx.eff_working_real_return)) + applied_p1_tc,
            )
        elif not p1_ret and applied_p1_tc > 0.0 and ctx.raw_emp_1 > 0.0:
            emp_bal_1 = min(curr_state.trad_primary_bal, applied_p1_tc)
        if ctx.has_partner and not p2_ret and emp_bal_2 > 0.0:
            emp_bal_2 = min(
                curr_state.trad_younger_bal,
                max(0.0, emp_bal_2 * (1.0 + ctx.eff_working_real_return)) + applied_p2_tc,
            )
        elif ctx.has_partner and not p2_ret and applied_p2_tc > 0.0 and ctx.raw_emp_2 > 0.0:
            emp_bal_2 = min(curr_state.trad_younger_bal, applied_p2_tc)

        yr_cc_miss = max(0.0, yr_cc_real - work_row.debt_payments)
        if yr_cc_miss > 1e-6:
            unpaid_cc_shortfall_real = round(unpaid_cc_shortfall_real + yr_cc_miss, 2)
        if unpaid_cc_shortfall_real > 1e-6:
            work_row = replace(
                work_row,
                liability_bal=round(work_row.liability_bal - unpaid_cc_shortfall_real, 2),
            )
        agi_history[cal_yr] = work_row.agi
        pre_ret_rows.append(work_row)
    else:
        ret_offset = ctx.total_horizon

    # Apply any accumulated pre-FRA SSA §402(q)(7) recomputation credits entering retirement
    if withheld_ss_months_1 > 0.0 and ctx.ss_claim_1 < SOCIAL_SECURITY_FULL_RETIREMENT_AGE:
        recomp_age_1 = min(
            SOCIAL_SECURITY_FULL_RETIREMENT_AGE,
            int(round(ctx.ss_claim_1 + (withheld_ss_months_1 / 12.0))),
        )
        adj_ss_1 = adjust_ss_benefit_for_claim_age(ctx.ss_fra_1 / 12.0, claim_age=recomp_age_1) * 12.0
    if ctx.has_partner and withheld_ss_months_2 > 0.0 and ctx.ss_claim_2 < SOCIAL_SECURITY_FULL_RETIREMENT_AGE:
        recomp_age_2 = min(
            SOCIAL_SECURITY_FULL_RETIREMENT_AGE,
            int(round(ctx.ss_claim_2 + (withheld_ss_months_2 / 12.0))),
        )
        adj_ss_2 = adjust_ss_benefit_for_claim_age(ctx.ss_fra_2 / 12.0, claim_age=recomp_age_2) * 12.0

    return WorkingPhaseResult(
        pre_ret_rows=pre_ret_rows,
        work_year_context=work_year_context,
        curr_state=curr_state,
        agi_history=agi_history,
        ret_offset=ret_offset,
        work_sepp_1=work_sepp_1,
        work_sepp_2=work_sepp_2,
        adj_ss_1=adj_ss_1,
        adj_ss_2=adj_ss_2,
        unpaid_cc_shortfall_real=unpaid_cc_shortfall_real,
    )



def _resolve_retirement_cash_and_yield(
    ctx: PreparedLifecycleContext,
    profile: Dict[str, Any],
    retirement_allocation: Optional[Dict[str, float]],
) -> Tuple[float, Optional[float]]:
    if profile.get(DecumulationKeys.CASH_PERCENT_CASH) is not None:
        return ctx.eff_cash_pct, None
    if retirement_allocation is not None:
        ret_b_sh = min(
            1.0,
            max(0.0, float(retirement_allocation.get(DecumulationKeys.BOND_PCT, 0.0)) / 100.0),
        )
        ret_c_sh = min(
            1.0,
            max(0.0, float(retirement_allocation.get(DecumulationKeys.CASH_PCT, 0.0)) / 100.0),
        )
        return (
            min(1.0, max(0.0, ret_b_sh + ret_c_sh)),
            ctx.fi_assumptions.taxable_interest_yield_rate(ret_b_sh, ret_c_sh),
        )
    return ctx.eff_cash_pct, ctx.work_taxable_yield_rate


def _run_retirement_dp_and_naive_phase(
    ctx: PreparedLifecycleContext,
    profile: Dict[str, Any],
    work_res: WorkingPhaseResult,
    work_ben_opt: WorkingBeneficiaryOptResult,
    real_return: float,
    enable_roth_conversions: bool,
    retirement_allocation: Optional[Dict[str, float]],
    norm_spending_policy: str,
    swr_adj_cfg: float,
    cap_upper_cfg: float,
    cap_lower_cfg: float,
    floor_cfg: float,
    requested_dp_precision: str = DP_PRECISION_STANDARD,
) -> _RetirementSolveMetadata:
    ret_offset = work_res.ret_offset
    n_ret_years = ctx.total_horizon - ret_offset
    ret_t1 = work_res.curr_state.trad_primary_bal
    ret_t2 = work_res.curr_state.trad_younger_bal
    ret_start_trad = work_res.curr_state.trad_bal
    ret_start_roth = work_res.curr_state.roth_bal
    ret_start_cash = work_res.curr_state.taxable_bal
    ret_start_basis = work_res.curr_state.taxable_basis
    ret_start_ben_bals = work_res.curr_state.beneficiary_balances

    if n_ret_years <= 0:
        return _RetirementSolveMetadata(
            opt_ret_rows=[],
            naive_ret_rows=[],
            sim_ret_age=None,
            sim_final_age=None,
            sim_spouse_diff=0,
            sim_birth_year=None,
            sim_spouse_birth_year=None,
            sim_ss_primary=0.0,
            sim_ss_start_primary=67,
            sim_ss_spouse=0.0,
            sim_ss_start_spouse=67,
            sim_ss_pia_primary=0.0,
            sim_ss_pia_spouse=0.0,
            sim_younger_trad_share=0.0,
            sim_primary_end_age=None,
            sim_spouse_end_age=None,
            sim_init_prim_sepp=None,
            sim_init_sp_sepp=None,
            sim_init_prim_rmd_base=None,
            sim_init_yng_rmd_base=None,
            sim_init_prim_emp_rmd_base=None,
            sim_init_yng_emp_rmd_base=None,
            sim_prim_qcd_inelig=0.0,
            sim_yng_qcd_inelig=0.0,
            sim_init_prim_qcd_ytd=0.0,
            sim_init_yng_qcd_ytd=0.0,
            sim_init_prim_rmd_ytd=0.0,
            sim_init_yng_rmd_ytd=0.0,
            sim_init_prim_emp_rmd_ytd=None,
            sim_init_yng_emp_rmd_ytd=None,
            sim_init_prim_roth_conv_ytd=0.0,
            sim_init_yng_roth_conv_ytd=0.0,
            sim_init_prim_sepp_ytd=0.0,
            sim_init_yng_sepp_ytd=0.0,
            ret_ben_specs=strip_beneficiary_ytd_offsets(ctx.ben_specs),
            p1_is_older_primary=True,
            basis_pct=100.0,
            spend_sched={},
            nontax_sched={},
            supp_sched={},
            qcd_items_tuple=(),
            ret_cash_pct=ctx.eff_cash_pct,
            ret_taxable_yield_rate=ctx.work_taxable_yield_rate,
            ret_lookback=0.0,
            ret_lookback_1yr=0.0,
            ret_ben_bals_naive=(),
            ret_ben_rmd_bases_arg=None,
        )

    a1_ret_start = ctx.age_1 + ret_offset
    a2_ret_start = ctx.age_2 + ret_offset
    ret_start_year = ctx.current_year + ret_offset

    ret_emp_1 = (
        float(work_res.curr_state.trad_primary_emp_bal)
        if work_res.curr_state.trad_primary_emp_bal is not None
        else (ret_t1 * ctx.p1_qcd_inelig_sh)
    )
    ret_emp_2 = (
        float(work_res.curr_state.trad_younger_emp_bal)
        if work_res.curr_state.trad_younger_emp_bal is not None
        else (ret_t2 * ctx.p2_qcd_inelig_sh if ctx.has_partner else 0.0)
    )
    dyn_p1_inelig = min(1.0, max(0.0, ret_emp_1 / ret_t1)) if ret_t1 > 1e-9 else 0.0
    dyn_p2_inelig = (
        min(1.0, max(0.0, ret_emp_2 / ret_t2)) if (ctx.has_partner and ret_t2 > 1e-9) else 0.0
    )

    if ctx.has_partner and a2_ret_start > a1_ret_start:
        p1_is_older_primary = False
        sim_ret_age = a2_ret_start
        sim_spouse_diff = a1_ret_start - a2_ret_start
        sim_birth_year = ctx.birth_year_2 if ctx.birth_year_2 is not None else (ret_start_year - a2_ret_start)
        sim_spouse_birth_year: Optional[int] = ctx.birth_year_1
        sim_ss_primary = work_res.adj_ss_2
        sim_ss_start_primary = ctx.ss_claim_2
        sim_ss_spouse = work_res.adj_ss_1
        sim_ss_start_spouse = ctx.ss_claim_1
        sim_ss_pia_primary = ctx.ss_fra_2
        sim_ss_pia_spouse = ctx.ss_fra_1
        sim_younger_trad_share = (ret_t1 / ret_start_trad) if ret_start_trad > 0.0 else 0.0
        sim_primary_end_age: Optional[int] = ctx.end_age_2
        sim_spouse_end_age: Optional[int] = ctx.end_age_1
        sim_init_prim_sepp = work_res.work_sepp_2
        sim_init_sp_sepp = work_res.work_sepp_1
        sim_init_prim_rmd_base = ctx.prior_t2_yr0 if ret_offset == 0 else None
        sim_init_yng_rmd_base = ctx.prior_t1_yr0 if ret_offset == 0 else None
        sim_init_prim_emp_rmd_base = ctx.raw_yr0_emp_2 if ret_offset == 0 else None
        sim_init_yng_emp_rmd_base = ctx.raw_yr0_emp_1 if ret_offset == 0 else None
        sim_prim_qcd_inelig = dyn_p2_inelig
        sim_yng_qcd_inelig = dyn_p1_inelig
        sim_init_prim_qcd_ytd = ctx.yr0_p2_qcd_ytd if ret_offset == 0 else 0.0
        sim_init_yng_qcd_ytd = ctx.yr0_p1_qcd_ytd if ret_offset == 0 else 0.0
        sim_init_prim_rmd_ytd = ctx.yr0_p2_rmd_ytd if ret_offset == 0 else 0.0
        sim_init_yng_rmd_ytd = ctx.yr0_p1_rmd_ytd if ret_offset == 0 else 0.0
        sim_init_prim_emp_rmd_ytd = ctx.yr0_p2_emp_rmd_ytd if ret_offset == 0 else None
        sim_init_yng_emp_rmd_ytd = ctx.yr0_p1_emp_rmd_ytd if ret_offset == 0 else None
        sim_init_prim_roth_conv_ytd = ctx.yr0_p2_roth_conv_ytd if ret_offset == 0 else 0.0
        sim_init_yng_roth_conv_ytd = ctx.yr0_p1_roth_conv_ytd if ret_offset == 0 else 0.0
        sim_init_prim_sepp_ytd = ctx.yr0_p2_sepp_ytd if ret_offset == 0 else 0.0
        sim_init_yng_sepp_ytd = ctx.yr0_p1_sepp_ytd if ret_offset == 0 else 0.0
    else:
        p1_is_older_primary = True
        sim_ret_age = a1_ret_start
        sim_spouse_diff = (a2_ret_start - a1_ret_start) if ctx.has_partner else 0
        sim_birth_year = ctx.birth_year_1
        sim_spouse_birth_year = ctx.birth_year_2 if ctx.has_partner else None
        sim_ss_primary = work_res.adj_ss_1
        sim_ss_start_primary = ctx.ss_claim_1
        sim_ss_spouse = work_res.adj_ss_2 if ctx.has_partner else 0.0
        sim_ss_start_spouse = ctx.ss_claim_2 if ctx.has_partner else 67
        sim_ss_pia_primary = ctx.ss_fra_1
        sim_ss_pia_spouse = ctx.ss_fra_2 if ctx.has_partner else 0.0
        sim_younger_trad_share = (
            (ret_t2 / ret_start_trad) if (ctx.has_partner and ret_start_trad > 0.0) else 0.0
        )
        sim_primary_end_age = ctx.end_age_1
        sim_spouse_end_age = ctx.end_age_2 if ctx.has_partner else None
        sim_init_prim_sepp = work_res.work_sepp_1
        sim_init_sp_sepp = work_res.work_sepp_2 if ctx.has_partner else None
        sim_init_prim_rmd_base = ctx.prior_t1_yr0 if ret_offset == 0 else None
        sim_init_yng_rmd_base = (ctx.prior_t2_yr0 if ctx.has_partner else None) if ret_offset == 0 else None
        sim_init_prim_emp_rmd_base = ctx.raw_yr0_emp_1 if ret_offset == 0 else None
        sim_init_yng_emp_rmd_base = (ctx.raw_yr0_emp_2 if ctx.has_partner else None) if ret_offset == 0 else None
        sim_prim_qcd_inelig = dyn_p1_inelig
        sim_yng_qcd_inelig = dyn_p2_inelig if ctx.has_partner else 0.0
        sim_init_prim_qcd_ytd = ctx.yr0_p1_qcd_ytd if ret_offset == 0 else 0.0
        sim_init_yng_qcd_ytd = (ctx.yr0_p2_qcd_ytd if ctx.has_partner else 0.0) if ret_offset == 0 else 0.0
        sim_init_prim_rmd_ytd = ctx.yr0_p1_rmd_ytd if ret_offset == 0 else 0.0
        sim_init_yng_rmd_ytd = (ctx.yr0_p2_rmd_ytd if ctx.has_partner else 0.0) if ret_offset == 0 else 0.0
        sim_init_prim_emp_rmd_ytd = ctx.yr0_p1_emp_rmd_ytd if ret_offset == 0 else None
        sim_init_yng_emp_rmd_ytd = (ctx.yr0_p2_emp_rmd_ytd if ctx.has_partner else None) if ret_offset == 0 else None
        sim_init_prim_roth_conv_ytd = ctx.yr0_p1_roth_conv_ytd if ret_offset == 0 else 0.0
        sim_init_yng_roth_conv_ytd = (ctx.yr0_p2_roth_conv_ytd if ctx.has_partner else 0.0) if ret_offset == 0 else 0.0
        sim_init_prim_sepp_ytd = ctx.yr0_p1_sepp_ytd if ret_offset == 0 else 0.0
        sim_init_yng_sepp_ytd = (ctx.yr0_p2_sepp_ytd if ctx.has_partner else 0.0) if ret_offset == 0 else 0.0

    ret_ben_specs = ctx.ben_specs if ret_offset == 0 else strip_beneficiary_ytd_offsets(ctx.ben_specs)

    sim_final_age = sim_ret_age + n_ret_years
    basis_pct = (
        max(0.0, ret_start_basis / ret_start_cash) * 100.0
        if ret_start_cash > 0.0
        else 100.0
    )

    spend_sched: Dict[int, float] = {}
    nontax_sched: Dict[int, float] = {}
    supp_sched: Dict[int, float] = {}
    qcd_sched_map: Dict[int, Tuple[float, float]] = {}
    capex_net_by_idx: List[float] = []

    for k in range(n_ret_years):
        sim_age = sim_ret_age + k
        cal_yr_k = ret_start_year + k
        cur_a1 = a1_ret_start + k
        c_entry = ctx.capex_lookup.for_offset(ret_offset + k)
        c_out, c_win, c_ongoing = extract_capex_outflow_and_windfall(c_entry)
        q_p1_k, q_p2_k = fold_single_filer_owner_amounts(
            ctx.has_partner, *extract_capex_qcd_by_owner(c_entry)
        )
        if (ret_offset + k) == 0:
            q_p1_k = max(0.0, q_p1_k - ctx.yr0_p1_qcd_ytd)
            q_p2_k = max(0.0, q_p2_k - ctx.yr0_p2_qcd_ytd)
        if q_p1_k > 1e-3 or q_p2_k > 1e-3:
            qcd_sched_map[sim_age] = (
                (round(q_p1_k, 2), round(q_p2_k if ctx.has_partner else 0.0, 2))
                if p1_is_older_primary
                else (round(q_p2_k, 2), round(q_p1_k, 2))
            )
        capex_net_by_idx.append(c_win - c_out)

        yr_ret_debt = (
            (
                ctx.liab_plan.real_loan_outflow_for_year(cal_yr_k)
                + ctx.liab_plan.real_cc_retirement_settle_for_year(cal_yr_k)
                + (work_res.unpaid_cc_shortfall_real if k == 0 else 0.0)
            )
            if ctx.has_liabilities
            else 0.0
        )
        yr_spend = max(0.0, ctx.retirement_base_spend + c_ongoing + c_out + yr_ret_debt)
        if abs(yr_spend - ctx.retirement_base_spend) > 1e-3:
            spend_sched[sim_age] = round(yr_spend, 2)
        if c_win > 1e-3:
            nontax_sched[sim_age] = round(c_win, 2)

        _, yr_pen = evaluate_household_ss_and_pension_at_age(
            age=cur_a1,
            has_partner=ctx.has_partner,
            spouse_age_diff=(ctx.age_2 - ctx.age_1) if ctx.has_partner else 0,
            primary_end_age=ctx.end_age_1,
            spouse_end_age=ctx.end_age_2 if ctx.has_partner else None,
            pension_income=ctx.pen_1,
            pension_start_age=ctx.pen_start_1,
            pension_end_age=ctx.pen_end_1,
            pension_1_has_cola=ctx.pen_cola_1,
            pension_anchor_age=ctx.age_1,
            spouse_pension_income=ctx.pen_2 if ctx.has_partner else 0.0,
            spouse_pension_start_age=ctx.pen_start_2,
            spouse_pension_end_age=ctx.pen_end_2,
            pension_2_has_cola=ctx.pen_cola_2,
            spouse_pension_anchor_age=ctx.age_2 if ctx.has_partner else None,
            inflation_rate=ctx.inflation_rate,
        )
        if yr_pen > 1e-3:
            supp_sched[sim_age] = round(yr_pen, 2)

    ret_cash_pct, ret_taxable_yield_rate = _resolve_retirement_cash_and_yield(
        ctx, profile, retirement_allocation
    )
    ret_lookback = work_res.agi_history[ret_start_year - 2]
    ret_lookback_1yr = work_res.agi_history[ret_start_year - 1]
    ret_ben_bals_naive = tuple((aid, round(bal, 2)) for aid, bal in ret_start_ben_bals)
    ret_ben_rmd_bases_arg = ctx.init_ben_rmd_bases if ret_offset == 0 else None

    qcd_items_tuple = tuple(
        (int(a_q), round(float(qp), 2), round(float(qy), 2))
        for a_q, (qp, qy) in sorted(qcd_sched_map.items())
    )
    ret_common_ext_kwargs: Dict[str, Any] = {
        "local_tax_rate": round(ctx.work_profile.local_tax_rate, 6),
        "flat_state_tax_rate_override": ctx.work_profile.flat_state_tax_rate_override,
        "future_state": ctx.work_profile.future_state,
        "future_state_year": ctx.work_profile.future_state_year,
        "schedule_a": ctx.work_profile.schedule_a,
        "schedule_a_by_year": ctx.work_profile.schedule_a_by_year,
        "extend_salt_cap": ctx.work_profile.extend_salt_cap,
        "asset_location_mode": ctx.ret_asset_location_mode,
        "w_stock": round(ctx.ret_w_stock, 6),
        "w_bond": round(ctx.ret_w_bond, 6),
        "w_cash": round(ctx.ret_w_cash, 6),
        "r_bond": round(ctx.ret_r_bond, 6),
        "r_cash": round(ctx.ret_r_cash, 6),
        "y_bond": round(ctx.ret_y_bond, 6) if ctx.ret_y_bond is not None else None,
        "y_cash": round(ctx.ret_y_cash, 6) if ctx.ret_y_cash is not None else None,
        "y_stock_div": round(ctx.ret_y_stock_div, 6),
    }
    base_solve_kwargs: Dict[str, Any] = {
        "trad_bal": round(ret_start_trad, 2),
        "roth_bal": round(ret_start_roth, 2),
        "cash_bal": round(ret_start_cash, 2),
        "taxable_basis_pct": round(basis_pct, 10),
        "base_spend": round(max(0.0, ctx.retirement_base_spend), 2),
        "retirement_age": sim_ret_age,
        "final_age": sim_final_age,
        "real_return": round(float(real_return), 6),
        "ss_benefit": round(sim_ss_primary, 2),
        "ss_benefit_start_age": sim_ss_start_primary,
        "spouse_ss_benefit": round(sim_ss_spouse, 2),
        "spouse_ss_start_age": sim_ss_start_spouse,
        "household_size": ctx.household_size,
        "state": ctx.state_code,
        "filing_status": ctx.norm_fs,
        "per_person_market_premium": round(ctx.per_person_aca, 2),
        "spouse_age_diff": sim_spouse_diff,
        "younger_spouse_trad_share": round(sim_younger_trad_share, 10),
        "enable_sepp": ctx.enable_sepp,
        "state_tax_rate": round(ctx.state_tax_rate, 4),
        "current_year": ret_start_year,
        "do_conversions": bool(enable_roth_conversions),
        "prior_2yr_magi": round(ret_lookback, 2),
        "cash_percent_cash": round(ret_cash_pct, 4),
        "spend_items": tuple(sorted(spend_sched.items())),
        "nontax_items": tuple(sorted(nontax_sched.items())),
        "supp_items": tuple(sorted(supp_sched.items())),
        "prior_1yr_magi": round(ret_lookback_1yr, 2),
        "legacy_tax_rate": ctx.legacy_tax_rate,
        "birth_year": sim_birth_year,
        "spouse_birth_year": sim_spouse_birth_year,
        "extend_senior_bonus": ctx.extend_senior_bonus,
        "primary_end_age": sim_primary_end_age,
        "spouse_end_age": sim_spouse_end_age,
        "initial_primary_sepp": sim_init_prim_sepp,
        "initial_spouse_sepp": sim_init_sp_sepp,
        "initial_primary_rmd_base": (
            round(sim_init_prim_rmd_base, 2) if sim_init_prim_rmd_base is not None else None
        ),
        "initial_younger_rmd_base": (
            round(sim_init_yng_rmd_base, 2) if sim_init_yng_rmd_base is not None else None
        ),
        "initial_primary_emp_rmd_base": (
            round(sim_init_prim_emp_rmd_base, 2) if sim_init_prim_emp_rmd_base is not None else None
        ),
        "initial_younger_emp_rmd_base": (
            round(sim_init_yng_emp_rmd_base, 2) if sim_init_yng_emp_rmd_base is not None else None
        ),
        "inflation_rate": round(ctx.inflation_rate, 6),
        "taxable_interest_yield_rate": (
            round(ret_taxable_yield_rate, 6) if ret_taxable_yield_rate is not None else None
        ),
        "spending_policy": norm_spending_policy,
        "swr_adjustment": round(swr_adj_cfg, 4),
        "change_cap_upper": round(cap_upper_cfg, 4),
        "change_cap_lower": round(cap_lower_cfg, 4),
        "withdrawal_floor": round(floor_cfg, 4),
        "beneficiary_specs": ret_ben_specs,
        "initial_ben_balances": ret_ben_bals_naive,
        "initial_ben_rmd_bases": ret_ben_rmd_bases_arg,
        "optimization_goal": ctx.eff_optimization_goal,
        "ss_pia_1": round(sim_ss_pia_primary, 2),
        "ss_pia_2": round(sim_ss_pia_spouse, 2),
        "qcd_items": qcd_items_tuple,
        "primary_qcd_ineligible_share": round(sim_prim_qcd_inelig, 8),
        "younger_qcd_ineligible_share": round(sim_yng_qcd_inelig, 8),
        "initial_primary_qcd_ytd": round(sim_init_prim_qcd_ytd, 2),
        "initial_younger_qcd_ytd": round(sim_init_yng_qcd_ytd, 2),
        "initial_primary_rmd_ytd": round(sim_init_prim_rmd_ytd, 2),
        "initial_younger_rmd_ytd": round(sim_init_yng_rmd_ytd, 2),
        "initial_primary_emp_rmd_ytd": (
            round(sim_init_prim_emp_rmd_ytd, 2) if sim_init_prim_emp_rmd_ytd is not None else None
        ),
        "initial_younger_emp_rmd_ytd": (
            round(sim_init_yng_emp_rmd_ytd, 2) if sim_init_yng_emp_rmd_ytd is not None else None
        ),
        "initial_primary_roth_converted_ytd": round(sim_init_prim_roth_conv_ytd, 2),
        "initial_younger_roth_converted_ytd": round(sim_init_yng_roth_conv_ytd, 2),
        "initial_primary_sepp_ytd": round(sim_init_prim_sepp_ytd, 2),
        "initial_younger_sepp_ytd": round(sim_init_yng_sepp_ytd, 2),
        "primary_is_person_2": (not p1_is_older_primary),
        "initial_roth_contrib_basis": round(work_res.curr_state.roth_contrib_basis, 2),
        "initial_unseasoned_conversions": work_res.curr_state.unseasoned_conversions,
        "initial_hsa_bal": round(work_res.curr_state.hsa_bal, 2),
        **ret_common_ext_kwargs,
    }
    if work_ben_opt.used_working_ben_opt:
        opt_ret_state = work_ben_opt.opt_ret_state
        opt_ret_t1 = opt_ret_state.trad_primary_bal
        opt_ret_t2 = opt_ret_state.trad_younger_bal
        opt_ret_trad = opt_ret_state.trad_bal
        opt_ret_roth = opt_ret_state.roth_bal
        opt_ret_cash = opt_ret_state.taxable_bal
        opt_ret_basis = opt_ret_state.taxable_basis
        opt_basis_pct = (
            max(0.0, opt_ret_basis / opt_ret_cash) * 100.0
            if opt_ret_cash > 0.0
            else 100.0
        )
        opt_yng_sh = (
            ((opt_ret_t2 if p1_is_older_primary else opt_ret_t1) / opt_ret_trad)
            if (ctx.has_partner and opt_ret_trad > 0.0)
            else 0.0
        )
        opt_emp_1 = (
            float(opt_ret_state.trad_primary_emp_bal)
            if opt_ret_state.trad_primary_emp_bal is not None
            else (opt_ret_t1 * ctx.p1_qcd_inelig_sh)
        )
        opt_emp_2 = (
            float(opt_ret_state.trad_younger_emp_bal)
            if opt_ret_state.trad_younger_emp_bal is not None
            else (opt_ret_t2 * ctx.p2_qcd_inelig_sh if ctx.has_partner else 0.0)
        )
        opt_p1_inelig = min(1.0, max(0.0, opt_emp_1 / opt_ret_t1)) if opt_ret_t1 > 1e-9 else 0.0
        opt_p2_inelig = (
            min(1.0, max(0.0, opt_emp_2 / opt_ret_t2))
            if (ctx.has_partner and opt_ret_t2 > 1e-9)
            else 0.0
        )
        opt_prim_inelig = opt_p1_inelig if p1_is_older_primary else opt_p2_inelig
        opt_yng_inelig = (
            (opt_p2_inelig if ctx.has_partner else 0.0)
            if p1_is_older_primary
            else opt_p1_inelig
        )
        opt_ret_ben_bals = tuple((aid, round(bal, 2)) for aid, bal in opt_ret_state.beneficiary_balances)
        opt_solve_kwargs: Dict[str, Any] = {
            **base_solve_kwargs,
            "trad_bal": round(opt_ret_trad, 2),
            "roth_bal": round(opt_ret_roth, 2),
            "cash_bal": round(opt_ret_cash, 2),
            "taxable_basis_pct": round(opt_basis_pct, 10),
            "younger_spouse_trad_share": round(opt_yng_sh, 10),
            "prior_2yr_magi": round(work_ben_opt.opt_agi_history[ret_start_year - 2], 2),
            "prior_1yr_magi": round(work_ben_opt.opt_agi_history[ret_start_year - 1], 2),
            "initial_primary_sepp": (
                work_ben_opt.opt_work_sepp_1 if p1_is_older_primary else work_ben_opt.opt_work_sepp_2
            ),
            "initial_spouse_sepp": (
                (work_ben_opt.opt_work_sepp_2 if ctx.has_partner else None)
                if p1_is_older_primary
                else work_ben_opt.opt_work_sepp_1
            ),
            "initial_primary_rmd_base": None,
            "initial_younger_rmd_base": None,
            "initial_primary_emp_rmd_base": None,
            "initial_younger_emp_rmd_base": None,
            "initial_ben_balances": opt_ret_ben_bals,
            "initial_ben_rmd_bases": None,
            "primary_qcd_ineligible_share": round(opt_prim_inelig, 8),
            "younger_qcd_ineligible_share": round(opt_yng_inelig, 8),
            "initial_primary_qcd_ytd": 0.0,
            "initial_younger_qcd_ytd": 0.0,
            "initial_primary_rmd_ytd": 0.0,
            "initial_younger_rmd_ytd": 0.0,
            "initial_primary_emp_rmd_ytd": None,
            "initial_younger_emp_rmd_ytd": None,
            "initial_primary_roth_converted_ytd": 0.0,
            "initial_younger_roth_converted_ytd": 0.0,
            "initial_primary_sepp_ytd": 0.0,
            "initial_younger_sepp_ytd": 0.0,
            "initial_roth_contrib_basis": round(opt_ret_state.roth_contrib_basis, 2),
            "initial_unseasoned_conversions": opt_ret_state.unseasoned_conversions,
            "initial_hsa_bal": round(opt_ret_state.hsa_bal, 2),
        }
        eff_ret_tier, ret_can_refine = decumulation_cache.resolve_effective_retirement_dp_precision(
            requested_dp_precision=requested_dp_precision,
            **opt_solve_kwargs,
        )
        opt_raw, _ = decumulation_cache.cached_retirement_solve(
            **opt_solve_kwargs,
            dp_precision=(eff_ret_tier if ret_can_refine else DP_PRECISION_STANDARD),
        )
        _, naive_raw = decumulation_cache.cached_retirement_solve(
            **{**base_solve_kwargs, "do_conversions": False},
            dp_precision=DP_PRECISION_STANDARD,
        )
    else:
        eff_ret_tier, ret_can_refine = decumulation_cache.resolve_effective_retirement_dp_precision(
            requested_dp_precision=requested_dp_precision,
            **base_solve_kwargs,
        )
        opt_raw, naive_raw = decumulation_cache.cached_retirement_solve(
            **base_solve_kwargs,
            dp_precision=(eff_ret_tier if ret_can_refine else DP_PRECISION_STANDARD),
        )

    def _reorient_ret_row(r_in: AnnualTrajectoryRow, k_idx: int) -> AnnualTrajectoryRow:
        cal_yr = ret_start_year + k_idx
        cur_a1 = a1_ret_start + k_idx
        raw_a2 = (a2_ret_start + k_idx) if ctx.has_partner else None
        cur_a2 = raw_a2 if (raw_a2 is not None and raw_a2 <= ctx.end_age_2) else None
        c_net = capex_net_by_idx[k_idx] if k_idx < len(capex_net_by_idx) else 0.0
        ret_liab_end = ctx.liab_plan.real_liability_bal_for_year(cal_yr) if ctx.has_liabilities else 0.0
        if p1_is_older_primary:
            return replace(
                r_in,
                year=cal_yr,
                age=cur_a1,
                spouse_age=cur_a2,
                capex_net_flow=c_net,
                liability_bal=ret_liab_end,
            )
        return replace(
            r_in,
            year=cal_yr,
            age=cur_a1,
            spouse_age=cur_a2,
            start_trad_primary_bal=r_in.start_trad_younger_bal,
            start_trad_younger_bal=r_in.start_trad_primary_bal,
            trad_primary_bal=r_in.trad_younger_bal,
            trad_younger_bal=r_in.trad_primary_bal,
            w_primary_trad=r_in.w_younger_trad,
            w_younger_trad=r_in.w_primary_trad,
            qcd_primary=r_in.qcd_younger,
            qcd_younger=r_in.qcd_primary,
            capex_net_flow=c_net,
            liability_bal=ret_liab_end,
        )

    opt_ret_rows = [_reorient_ret_row(r, k) for k, r in enumerate(opt_raw)]
    naive_ret_rows = [_reorient_ret_row(r, k) for k, r in enumerate(naive_raw)]

    return _RetirementSolveMetadata(
        opt_ret_rows=opt_ret_rows,
        naive_ret_rows=naive_ret_rows,
        sim_ret_age=sim_ret_age,
        sim_final_age=sim_final_age,
        sim_spouse_diff=sim_spouse_diff,
        sim_birth_year=sim_birth_year,
        sim_spouse_birth_year=sim_spouse_birth_year,
        sim_ss_primary=sim_ss_primary,
        sim_ss_start_primary=sim_ss_start_primary,
        sim_ss_spouse=sim_ss_spouse,
        sim_ss_start_spouse=sim_ss_start_spouse,
        sim_ss_pia_primary=sim_ss_pia_primary,
        sim_ss_pia_spouse=sim_ss_pia_spouse,
        sim_younger_trad_share=sim_younger_trad_share,
        sim_primary_end_age=sim_primary_end_age,
        sim_spouse_end_age=sim_spouse_end_age,
        sim_init_prim_sepp=sim_init_prim_sepp,
        sim_init_sp_sepp=sim_init_sp_sepp,
        sim_init_prim_rmd_base=sim_init_prim_rmd_base,
        sim_init_yng_rmd_base=sim_init_yng_rmd_base,
        sim_init_prim_emp_rmd_base=sim_init_prim_emp_rmd_base,
        sim_init_yng_emp_rmd_base=sim_init_yng_emp_rmd_base,
        sim_prim_qcd_inelig=sim_prim_qcd_inelig,
        sim_yng_qcd_inelig=sim_yng_qcd_inelig,
        sim_init_prim_qcd_ytd=sim_init_prim_qcd_ytd,
        sim_init_yng_qcd_ytd=sim_init_yng_qcd_ytd,
        sim_init_prim_rmd_ytd=sim_init_prim_rmd_ytd,
        sim_init_yng_rmd_ytd=sim_init_yng_rmd_ytd,
        sim_init_prim_emp_rmd_ytd=sim_init_prim_emp_rmd_ytd,
        sim_init_yng_emp_rmd_ytd=sim_init_yng_emp_rmd_ytd,
        sim_init_prim_roth_conv_ytd=sim_init_prim_roth_conv_ytd,
        sim_init_yng_roth_conv_ytd=sim_init_yng_roth_conv_ytd,
        sim_init_prim_sepp_ytd=sim_init_prim_sepp_ytd,
        sim_init_yng_sepp_ytd=sim_init_yng_sepp_ytd,
        ret_ben_specs=ret_ben_specs,
        p1_is_older_primary=p1_is_older_primary,
        basis_pct=basis_pct,
        spend_sched=spend_sched,
        nontax_sched=nontax_sched,
        supp_sched=supp_sched,
        qcd_items_tuple=qcd_items_tuple,
        ret_cash_pct=ret_cash_pct,
        ret_taxable_yield_rate=ret_taxable_yield_rate,
        ret_lookback=ret_lookback,
        ret_lookback_1yr=ret_lookback_1yr,
        ret_ben_bals_naive=ret_ben_bals_naive,
        ret_ben_rmd_bases_arg=ret_ben_rmd_bases_arg,
        ret_dp_can_refine=ret_can_refine,
        ret_effective_dp_precision=eff_ret_tier,
    )


def _after_tax_terminal_for_rows(
    rows: List[AnnualTrajectoryRow],
    trad_rate: float,
    r_factor: float,
    *,
    is_mfj: bool = False,
    progressive_heir_tax: bool = True,
    include_estate_tax: Optional[bool] = None,
) -> float:
    if not rows:
        return 0.0
    last = rows[-1]
    return float(
        terminal_after_tax_value(
            last.trad_bal + last.ben_trad_bal,
            last.roth_bal + last.hsa_bal + last.ben_roth_bal,
            last.taxable_bal,
            trad_rate,
            r_factor,
            is_mfj=is_mfj,
            progressive_heir_tax=progressive_heir_tax,
            include_estate_tax=include_estate_tax,
        )
    )


def _select_and_verify_trajectories(
    ctx: PreparedLifecycleContext,
    work_res: WorkingPhaseResult,
    work_ben_opt: WorkingBeneficiaryOptResult,
    ret_meta: _RetirementSolveMetadata,
    real_return: float,
    ret_init_wealth: float,
    norm_spending_policy: str,
    swr_adj_cfg: float,
) -> Tuple[
    List[AnnualTrajectoryRow],
    List[AnnualTrajectoryRow],
    List[AnnualTrajectoryRow],
    List[AnnualTrajectoryRow],
    float,
    float,
    float,
]:
    n_ret_years = ctx.total_horizon - work_res.ret_offset
    naive_pre_ret_rows = list(work_res.pre_ret_rows)
    opt_pre_ret_rows = list(work_ben_opt.opt_pre_ret_rows)
    opt_ret_rows = ret_meta.opt_ret_rows
    naive_ret_rows = ret_meta.naive_ret_rows

    opt_rows = opt_pre_ret_rows + opt_ret_rows
    naive_rows = naive_pre_ret_rows + naive_ret_rows

    roth_heir_factor = float(
        roth_inheritance_value_factor(real_return, ctx.legacy_tax_rate, years=10)
    )

    # Evaluate the DP domination guard on the active optimization objective's terminal valuation
    # `(dom_trad_rate, dom_roth_factor)`, while reporting actual heir terminal wealth at
    # `(legacy_tax_rate, roth_heir_factor)`.
    is_self_goal = ctx.eff_optimization_goal == OPTIMIZATION_GOAL_SELF
    if is_self_goal:
        ref_dom_rows = naive_ret_rows if naive_ret_rows else naive_rows
        _, dom_trad_rate, dom_roth_factor = resolve_dp_terminal_valuation(
            real_return,
            ctx.legacy_tax_rate,
            optimization_goal=ctx.eff_optimization_goal,
            retiree_eff_tax_rate=compute_retiree_effective_tax_rate(ref_dom_rows),
        )
    else:
        dom_trad_rate, dom_roth_factor = ctx.dp_trad_tax_rate, ctx.dp_roth_factor
    naive_dp_terminal = _after_tax_terminal_for_rows(
        naive_rows, dom_trad_rate, dom_roth_factor, is_mfj=ctx.has_partner,
        progressive_heir_tax=(not is_self_goal),
        include_estate_tax=(False if is_self_goal else None),
    )
    opt_dp_terminal = _after_tax_terminal_for_rows(
        opt_rows, dom_trad_rate, dom_roth_factor, is_mfj=ctx.has_partner,
        progressive_heir_tax=(not is_self_goal),
        include_estate_tax=(False if is_self_goal else None),
    )
    use_dynamic_domination = bool(
        norm_spending_policy == DecumulationKeys.SPENDING_POLICY_DYNAMIC
        and swr_adj_cfg > 0.0
        and ret_init_wealth > 0.0
        and n_ret_years > 0
    )
    opt_dep_all = any(r.depleted for r in opt_rows)
    naive_dep_all = any(r.depleted for r in naive_rows)
    opt_dep_all_idx = next((i for i, r in enumerate(opt_rows) if r.depleted), len(opt_rows))
    naive_dep_all_idx = next((i for i, r in enumerate(naive_rows) if r.depleted), len(naive_rows))
    opt_cum_sf_all = sum(r.shortfall for r in opt_rows)
    naive_cum_sf_all = sum(r.shortfall for r in naive_rows)
    depletion_worse = bool(
        (opt_dep_all and not naive_dep_all)
        or (
            opt_dep_all
            and naive_dep_all
            and (
                opt_dep_all_idx < naive_dep_all_idx
                or (
                    opt_dep_all_idx == naive_dep_all_idx
                    and opt_cum_sf_all > naive_cum_sf_all + 1.0
                )
            )
        )
    )

    if use_dynamic_domination:
        opt_dep = any(r.depleted for r in opt_ret_rows)
        naive_dep = any(r.depleted for r in naive_ret_rows)
        opt_dep_idx = next((i for i, r in enumerate(opt_ret_rows) if r.depleted), n_ret_years)
        naive_dep_idx = next((i for i, r in enumerate(naive_ret_rows) if r.depleted), n_ret_years)
        opt_real_util = opt_dp_terminal + sum(
            max(0.0, r.target_spend - r.shortfall) for r in opt_ret_rows
        )
        naive_real_util = naive_dp_terminal + sum(
            max(0.0, r.target_spend - r.shortfall) for r in naive_ret_rows
        )
        g_ret = max(0.0, 1.0 + float(real_return))
        opt_comp_util = opt_dp_terminal + sum(
            max(0.0, r.target_spend - r.shortfall) * (g_ret ** (n_ret_years - 1 - k))
            for k, r in enumerate(opt_ret_rows)
        )
        naive_comp_util = naive_dp_terminal + sum(
            max(0.0, r.target_spend - r.shortfall) * (g_ret ** (n_ret_years - 1 - k))
            for k, r in enumerate(naive_ret_rows)
        )
        adopt_naive_lc = (
            depletion_worse
            or (opt_dep and not naive_dep)
            or (opt_dep and naive_dep and opt_dep_idx < naive_dep_idx)
            or (
                not opt_dep
                and not naive_dep
                and (
                    opt_real_util < naive_real_util - 1.0
                    or (
                        opt_comp_util < naive_comp_util - 1.0
                        and opt_dp_terminal < naive_dp_terminal - 1.0
                    )
                )
            )
        )
        if adopt_naive_lc:
            opt_rows = naive_rows
            opt_ret_rows = naive_ret_rows
    elif depletion_worse or opt_dp_terminal < naive_dp_terminal:
        opt_rows = naive_rows
        opt_ret_rows = naive_ret_rows

    naive_after_tax = _after_tax_terminal_for_rows(
        naive_rows, ctx.legacy_tax_rate, roth_heir_factor, is_mfj=ctx.has_partner
    )
    opt_after_tax = _after_tax_terminal_for_rows(
        opt_rows, ctx.legacy_tax_rate, roth_heir_factor, is_mfj=ctx.has_partner
    )

    # Verify full lifecycle invariant conservation across working -> retirement seam
    if opt_rows:
        verify_trajectory_invariants(opt_rows, ctx.work_profile)
    if naive_rows and naive_rows is not opt_rows:
        verify_trajectory_invariants(naive_rows, ctx.work_profile)

    return (
        opt_rows,
        naive_rows,
        opt_ret_rows,
        naive_ret_rows,
        naive_after_tax,
        opt_after_tax,
        roth_heir_factor,
    )


def _build_retirement_stochastic_cones(
    ctx: PreparedLifecycleContext,
    buckets: Dict[str, Any],
    work_res: WorkingPhaseResult,
    work_ben_opt: WorkingBeneficiaryOptResult,
    ret_meta: _RetirementSolveMetadata,
    opt_rows: List[AnnualTrajectoryRow],
    naive_rows: List[AnnualTrajectoryRow],
    opt_ret_rows: List[AnnualTrajectoryRow],
    real_return: float,
    volatility: float,
    mc_runs: int,
    retirement_allocation: Optional[Dict[str, float]],
    ret_init_wealth: float,
    norm_spending_policy: str,
    swr_adj_cfg: float,
    cap_upper_cfg: float,
    cap_lower_cfg: float,
    floor_cfg: float,
    enable_roth_conversions: bool = True,
) -> Tuple[StochasticDecumulationConeResult, StochasticDecumulationConeResult]:
    n_ret_years = ctx.total_horizon - work_res.ret_offset
    cone_start_yr = ctx.current_year + work_res.ret_offset
    if retirement_allocation is not None:
        cone_tot_pct = (
            max(0.0, float(retirement_allocation.get(DecumulationKeys.STOCK_PCT, 0.0)))
            + max(0.0, float(retirement_allocation.get(DecumulationKeys.BOND_PCT, 0.0)))
            + max(0.0, float(retirement_allocation.get(DecumulationKeys.CASH_PCT, 0.0)))
        )
        if ret_init_wealth > 0.0 and cone_tot_pct <= 0.0:
            raise ValueError(
                "Funded retirement simulation requires positive sleeve weights in retirement_allocation."
            )
    elif DecumulationKeys.OVERALL_ALLOCATION in buckets:
        oa_chk = buckets[DecumulationKeys.OVERALL_ALLOCATION]
        cone_tot_pct = (
            max(0.0, float(oa_chk.get(DecumulationKeys.STOCK_PCT, 0.0)))
            + max(0.0, float(oa_chk.get(DecumulationKeys.BOND_PCT, 0.0)))
            + max(0.0, float(oa_chk.get(DecumulationKeys.CASH_PCT, 0.0)))
        )
        if ret_init_wealth > 0.0 and cone_tot_pct <= 0.0:
            raise ValueError(
                "Funded retirement simulation requires positive sleeve weights in overall_allocation."
            )
    cone_alloc = {
        DecumulationKeys.STOCK_PCT: ctx.ret_w_stock * 100.0,
        DecumulationKeys.BOND_PCT: ctx.ret_w_bond * 100.0,
        DecumulationKeys.CASH_PCT: ctx.ret_w_cash * 100.0,
    }

    has_guaranteed_retirement_inflows = bool(
        ret_meta.sim_ss_primary > 0.0
        or ret_meta.sim_ss_spouse > 0.0
        or ret_meta.supp_sched
        or ret_meta.nontax_sched
    )
    if (
        n_ret_years > 0
        and (ret_init_wealth > 0.0 or has_guaranteed_retirement_inflows)
        and ret_meta.sim_ret_age is not None
        and ret_meta.sim_final_age is not None
    ):
        sim_ret_age = ret_meta.sim_ret_age
        sim_final_age = ret_meta.sim_final_age
        ret_start_year = ctx.current_year + work_res.ret_offset
        conv_pairs = tuple(
            (int(sim_ret_age + idx_s), math.floor(float(s.actual_conversion) * 100.0 + 1e-9) / 100.0)
            for idx_s, s in enumerate(opt_ret_rows)
            if math.floor(float(s.actual_conversion) * 100.0 + 1e-9) > 0.0
        )
        trad_w_pairs = tuple(
            (int(sim_ret_age + idx_s), round(float(s.w_trad + s.paid_trad), 2))
            for idx_s, s in enumerate(opt_ret_rows)
            if (
                not ctx.enable_sepp
                and (sim_ret_age + idx_s) < 60
                and ((sim_ret_age + idx_s + ret_meta.sim_spouse_diff) < 60 if ctx.has_partner else True)
                and s.actual_conversion <= 1e-6
                and (s.w_trad + s.paid_trad) > 0.0
            )
        )
        ben_vol_pairs = tuple(
            (int(sim_ret_age + idx_s), round(float(s.ben_voluntary_draw), 2))
            for idx_s, s in enumerate(opt_ret_rows)
            if s.ben_voluntary_draw > 0.0
        )
        det_ben_start_pairs = tuple(
            (int(sim_ret_age + idx_s), round(float(s.start_ben_trad_bal), 2))
            for idx_s, s in enumerate(opt_ret_rows)
            if s.start_ben_trad_bal > 0.0
        )
        use_opt_work_state = work_ben_opt.used_working_ben_opt and opt_rows is not naive_rows
        opt_cone_state = work_ben_opt.opt_ret_state if use_opt_work_state else work_res.curr_state
        opt_cone_cash = opt_cone_state.taxable_bal
        opt_cone_basis_pct = (
            max(0.0, opt_cone_state.taxable_basis / opt_cone_cash) * 100.0
            if opt_cone_cash > 0.0
            else 100.0
        )
        opt_cone_ben_bals = tuple((aid, round(bal, 2)) for aid, bal in opt_cone_state.beneficiary_balances)
        naive_cone_ben_bals = tuple((aid, round(bal, 2)) for aid, bal in work_res.curr_state.beneficiary_balances)
        cone_common_kwargs: Dict[str, Any] = {
            "trad_bal": round(work_res.curr_state.trad_bal, 2),
            "roth_bal": round(work_res.curr_state.roth_bal, 2),
            "cash_bal": round(work_res.curr_state.taxable_bal, 2),
            "taxable_basis_pct": round(ret_meta.basis_pct, 10),
            "base_spend": round(max(0.0, ctx.retirement_base_spend), 2),
            "retirement_age": sim_ret_age,
            "final_age": sim_final_age,
            "real_return": round(float(real_return), 6),
            "volatility": round(float(volatility), 6),
            "ss_benefit": round(ret_meta.sim_ss_primary, 2),
            "ss_benefit_start_age": ret_meta.sim_ss_start_primary,
            "spouse_ss_benefit": round(ret_meta.sim_ss_spouse, 2),
            "spouse_ss_start_age": ret_meta.sim_ss_start_spouse,
            "ss_pia_1": round(ret_meta.sim_ss_pia_primary, 2),
            "ss_pia_2": round(ret_meta.sim_ss_pia_spouse, 2),
            "household_size": ctx.household_size,
            "state": ctx.state_code,
            "filing_status": ctx.norm_fs,
            "per_person_market_premium": round(ctx.per_person_aca, 2),
            "spouse_age_diff": ret_meta.sim_spouse_diff,
            "younger_spouse_trad_share": round(ret_meta.sim_younger_trad_share, 10),
            "enable_sepp": ctx.enable_sepp,
            "state_tax_rate": round(ctx.state_tax_rate, 4),
            "spending_policy": norm_spending_policy,
            "stocks_share": round(float(cone_alloc.get(DecumulationKeys.STOCK_PCT, 0.0)) / 100.0, 6),
            "bonds_share": round(float(cone_alloc.get(DecumulationKeys.BOND_PCT, 0.0)) / 100.0, 6),
            "cash_share": round(float(cone_alloc.get(DecumulationKeys.CASH_PCT, 0.0)) / 100.0, 6),
            "spend_items": tuple(sorted(ret_meta.spend_sched.items())),
            "nontax_items": tuple(sorted(ret_meta.nontax_sched.items())),
            "supp_items": tuple(sorted(ret_meta.supp_sched.items())),
            "mc_runs": int(mc_runs),
            "cone_start_yr": cone_start_yr,
            "prior_2yr_magi": round(ret_meta.ret_lookback, 2),
            "prior_1yr_magi": round(ret_meta.ret_lookback_1yr, 2),
            "birth_year": ret_meta.sim_birth_year,
            "spouse_birth_year": ret_meta.sim_spouse_birth_year,
            "legacy_tax_rate": ctx.legacy_tax_rate,
            "extend_senior_bonus": ctx.extend_senior_bonus,
            "primary_end_age": ret_meta.sim_primary_end_age,
            "spouse_end_age": ret_meta.sim_spouse_end_age,
            "initial_primary_sepp": ret_meta.sim_init_prim_sepp,
            "initial_spouse_sepp": ret_meta.sim_init_sp_sepp,
            "initial_primary_rmd_base": (
                round(ret_meta.sim_init_prim_rmd_base, 2) if ret_meta.sim_init_prim_rmd_base is not None else None
            ),
            "initial_younger_rmd_base": (
                round(ret_meta.sim_init_yng_rmd_base, 2) if ret_meta.sim_init_yng_rmd_base is not None else None
            ),
            "initial_primary_emp_rmd_base": (
                round(ret_meta.sim_init_prim_emp_rmd_base, 2)
                if ret_meta.sim_init_prim_emp_rmd_base is not None
                else None
            ),
            "initial_younger_emp_rmd_base": (
                round(ret_meta.sim_init_yng_emp_rmd_base, 2)
                if ret_meta.sim_init_yng_emp_rmd_base is not None
                else None
            ),
            "inflation_rate": round(ctx.inflation_rate, 6),
            "swr_adjustment": round(swr_adj_cfg, 4),
            "change_cap_upper": round(cap_upper_cfg, 4),
            "change_cap_lower": round(cap_lower_cfg, 4),
            "withdrawal_floor": round(floor_cfg, 4),
            "bond_real_return": round(ctx.fi_assumptions.bond_real_return_dec, 6),
            "bond_volatility": round(ctx.fi_assumptions.bond_volatility_dec, 6),
            "cash_real_return": round(ctx.fi_assumptions.cash_real_return_dec, 6),
            "cash_volatility": round(ctx.fi_assumptions.cash_volatility_dec, 6),
            "taxable_interest_yield_rate": (
                round(ret_meta.ret_taxable_yield_rate, 6) if ret_meta.ret_taxable_yield_rate is not None else None
            ),
            "seed": DEFAULT_MC_SEED,
            "beneficiary_specs": ret_meta.ret_ben_specs,
            "initial_ben_rmd_bases": ret_meta.ret_ben_rmd_bases_arg,
            "qcd_items": ret_meta.qcd_items_tuple,
            "primary_qcd_ineligible_share": round(ret_meta.sim_prim_qcd_inelig, 8),
            "younger_qcd_ineligible_share": round(ret_meta.sim_yng_qcd_inelig, 8),
            "initial_primary_qcd_ytd": round(ret_meta.sim_init_prim_qcd_ytd, 2),
            "initial_younger_qcd_ytd": round(ret_meta.sim_init_yng_qcd_ytd, 2),
            "initial_primary_rmd_ytd": round(ret_meta.sim_init_prim_rmd_ytd, 2),
            "initial_younger_rmd_ytd": round(ret_meta.sim_init_yng_rmd_ytd, 2),
            "initial_primary_emp_rmd_ytd": (
                round(ret_meta.sim_init_prim_emp_rmd_ytd, 2)
                if ret_meta.sim_init_prim_emp_rmd_ytd is not None
                else None
            ),
            "initial_younger_emp_rmd_ytd": (
                round(ret_meta.sim_init_yng_emp_rmd_ytd, 2)
                if ret_meta.sim_init_yng_emp_rmd_ytd is not None
                else None
            ),
            "initial_primary_roth_converted_ytd": round(ret_meta.sim_init_prim_roth_conv_ytd, 2),
            "initial_younger_roth_converted_ytd": round(ret_meta.sim_init_yng_roth_conv_ytd, 2),
            "initial_primary_sepp_ytd": round(ret_meta.sim_init_prim_sepp_ytd, 2),
            "initial_younger_sepp_ytd": round(ret_meta.sim_init_yng_sepp_ytd, 2),
            "primary_is_person_2": (not ret_meta.p1_is_older_primary),
            "local_tax_rate": round(ctx.work_profile.local_tax_rate, 6),
            "flat_state_tax_rate_override": ctx.work_profile.flat_state_tax_rate_override,
            "future_state": ctx.work_profile.future_state,
            "future_state_year": ctx.work_profile.future_state_year,
            "schedule_a": ctx.work_profile.schedule_a,
            "schedule_a_by_year": ctx.work_profile.schedule_a_by_year,
            "extend_salt_cap": ctx.work_profile.extend_salt_cap,
            "asset_location_mode": ctx.ret_asset_location_mode,
            "bond_nominal_yield_rate": (
                round(ctx.ret_y_bond, 6) if ctx.ret_y_bond is not None else None
            ),
            "cash_nominal_yield_rate": (
                round(ctx.ret_y_cash, 6) if ctx.ret_y_cash is not None else None
            ),
            "equity_dividend_yield_rate": round(ctx.ret_y_stock_div, 6),
            "initial_roth_contrib_basis": round(work_res.curr_state.roth_contrib_basis, 2),
            "initial_unseasoned_conversions": work_res.curr_state.unseasoned_conversions,
            "initial_hsa_bal": round(work_res.curr_state.hsa_bal, 2),
        }
        opt_cone_yng_share = ret_meta.sim_younger_trad_share
        opt_cone_prim_inelig = ret_meta.sim_prim_qcd_inelig
        opt_cone_yng_inelig = ret_meta.sim_yng_qcd_inelig
        opt_cone_prim_sepp = ret_meta.sim_init_prim_sepp
        opt_cone_sp_sepp = ret_meta.sim_init_sp_sepp
        if use_opt_work_state:
            oc_t1 = opt_cone_state.trad_primary_bal
            oc_t2 = opt_cone_state.trad_younger_bal
            oc_tot_t = opt_cone_state.trad_bal
            opt_cone_yng_share = (
                ((oc_t2 if ret_meta.p1_is_older_primary else oc_t1) / oc_tot_t)
                if (ctx.has_partner and oc_tot_t > 0.0)
                else 0.0
            )
            oc_emp1 = (
                float(opt_cone_state.trad_primary_emp_bal)
                if opt_cone_state.trad_primary_emp_bal is not None
                else (oc_t1 * ctx.p1_qcd_inelig_sh)
            )
            oc_emp2 = (
                float(opt_cone_state.trad_younger_emp_bal)
                if opt_cone_state.trad_younger_emp_bal is not None
                else (oc_t2 * ctx.p2_qcd_inelig_sh if ctx.has_partner else 0.0)
            )
            oc_in1 = min(1.0, max(0.0, oc_emp1 / oc_t1)) if oc_t1 > 1e-9 else 0.0
            oc_in2 = (
                min(1.0, max(0.0, oc_emp2 / oc_t2))
                if (ctx.has_partner and oc_t2 > 1e-9)
                else 0.0
            )
            opt_cone_prim_inelig = oc_in1 if ret_meta.p1_is_older_primary else oc_in2
            opt_cone_yng_inelig = (
                (oc_in2 if ctx.has_partner else 0.0)
                if ret_meta.p1_is_older_primary
                else oc_in1
            )
            opt_cone_prim_sepp = (
                work_ben_opt.opt_work_sepp_1
                if ret_meta.p1_is_older_primary
                else work_ben_opt.opt_work_sepp_2
            )
            opt_cone_sp_sepp = (
                (work_ben_opt.opt_work_sepp_2 if ctx.has_partner else None)
                if ret_meta.p1_is_older_primary
                else work_ben_opt.opt_work_sepp_1
            )
        use_closed_loop = bool(
            opt_rows is not naive_rows
            and (
                (bool(enable_roth_conversions) and opt_cone_state.trad_bal > 0.0)
                or ctx.has_expiring_ben_trad
            )
        )
        ref_state_pairs = (
            tuple(
                (
                    int(sim_ret_age + idx_s),
                    round(float(s.start_trad_bal) * (1.0 + float(s.r_trad)), 2),
                    round(
                        (float(s.start_roth_bal) + float(s.start_hsa_bal))
                        * (1.0 + float(s.r_roth)),
                        2,
                    ),
                    round(float(s.start_taxable_bal) * (1.0 + float(s.r_taxable)), 2),
                    math.floor(float(s.actual_conversion) * 100.0 + 1e-9) / 100.0,
                    round(float(s.ben_voluntary_draw), 2),
                )
                for idx_s, s in enumerate(opt_ret_rows)
            )
            if use_closed_loop
            else ()
        )
        opt_cone_kwargs = {
            **cone_common_kwargs,
            "trad_bal": round(opt_cone_state.trad_bal, 2),
            "roth_bal": round(opt_cone_state.roth_bal, 2),
            "cash_bal": round(opt_cone_cash, 2),
            "taxable_basis_pct": round(opt_cone_basis_pct, 10),
            "younger_spouse_trad_share": round(opt_cone_yng_share, 10),
            "primary_qcd_ineligible_share": round(opt_cone_prim_inelig, 8),
            "younger_qcd_ineligible_share": round(opt_cone_yng_inelig, 8),
            "initial_primary_sepp": opt_cone_prim_sepp,
            "initial_spouse_sepp": opt_cone_sp_sepp,
            "initial_ben_balances": opt_cone_ben_bals,
            "initial_roth_contrib_basis": round(opt_cone_state.roth_contrib_basis, 2),
            "initial_unseasoned_conversions": opt_cone_state.unseasoned_conversions,
            "initial_hsa_bal": round(opt_cone_state.hsa_bal, 2),
            "prior_2yr_magi": round(
                (work_ben_opt.opt_agi_history[ret_start_year - 2] if use_opt_work_state else ret_meta.ret_lookback),
                2,
            ),
            "prior_1yr_magi": round(
                (work_ben_opt.opt_agi_history[ret_start_year - 1] if use_opt_work_state else ret_meta.ret_lookback_1yr),
                2,
            ),
        }
        retirement_cone = decumulation_cache.cached_stochastic_cone(
            conv_items=conv_pairs,
            trad_w_items=trad_w_pairs,
            ben_vol_items=ben_vol_pairs,
            det_ben_start_items=det_ben_start_pairs,
            closed_loop_conversions=use_closed_loop,
            do_conversions=bool(enable_roth_conversions),
            dp_precision=(
                ret_meta.ret_effective_dp_precision
                if ret_meta.ret_dp_can_refine
                else DP_PRECISION_STANDARD
            ),
            optimization_goal=ctx.eff_optimization_goal,
            cash_percent_cash=round(ret_meta.ret_cash_pct, 4),
            ref_state_items=ref_state_pairs,
            **opt_cone_kwargs,
        )
        if (
            not use_closed_loop
            and not conv_pairs
            and not trad_w_pairs
            and not ben_vol_pairs
            and not use_opt_work_state
        ):
            naive_retirement_cone = retirement_cone
        else:
            naive_retirement_cone = decumulation_cache.cached_stochastic_cone(
                conv_items=(),
                trad_w_items=(),
                ben_vol_items=(),
                det_ben_start_items=(),
                initial_ben_balances=naive_cone_ben_bals,
                **cone_common_kwargs,
            )
    else:
        cone_horizon = max(1, n_ret_years) if n_ret_years > 0 else max(5, ctx.total_horizon)
        cone_obj = simulate_decumulation_cone(
            cagr=max(-0.50, float(real_return)),
            volatility=max(0.0, float(volatility)),
            initial_balance=ret_init_wealth,
            annual_withdrawal=max(0.0, ctx.retirement_base_spend),
            horizon_years=cone_horizon,
            runs=max(20, int(mc_runs)),
            seed=DEFAULT_MC_SEED,
        )
        if n_ret_years > 0 and opt_ret_rows:
            fb_spend_years = [int(r.year) for r in opt_ret_rows]
            fb_spend_vals = [round(max(0.0, float(r.actual_spend)), 2) for r in opt_ret_rows]
            fb_port_vals = [round(float(r.portfolio_spending_funded), 2) for r in opt_ret_rows]
        else:
            fb_spend_years = [cone_start_yr + y for y in range(cone_horizon)]
            fb_spend_vals = [0.0] * cone_horizon
            fb_port_vals = [0.0] * cone_horizon
        fb_clean_base = max(0.0, ctx.retirement_base_spend)
        fb_floor_series: Optional[List[float]] = None
        if (
            norm_spending_policy == DecumulationKeys.SPENDING_POLICY_DYNAMIC
            and floor_cfg > 0.0
            and fb_clean_base > 0.0
        ):
            fb_floor_amt = fb_clean_base * (float(floor_cfg) / 100.0)
            if fb_floor_amt > 0.0:
                fb_base_age = (
                    int(opt_ret_rows[0].age)
                    if (n_ret_years > 0 and opt_ret_rows)
                    else int(ret_meta.sim_ret_age if ret_meta.sim_ret_age is not None else ctx.age_1)
                )
                fb_sched = ret_meta.spend_sched if ret_meta.spend_sched else None
                fb_floor_series = [
                    round(
                        float(
                            resolve_guardrail_year_spend(
                                fb_floor_amt,
                                fb_clean_base,
                                resolve_age_spend(fb_base_age + y, fb_clean_base, fb_sched),
                            )
                        ),
                        2,
                    )
                    for y in range(len(fb_spend_years))
                ]
        fb_p50 = [round(float(v), 2) for v in cone_obj.p50]
        retirement_cone = StochasticDecumulationConeResult(
            spending_policy=norm_spending_policy,
            years=[cone_start_yr + y for y in cone_obj.years],
            p10=[round(float(v), 2) for v in cone_obj.p10],
            p25=[round(float(v), 2) for v in cone_obj.p25],
            p50=fb_p50,
            p75=[round(float(v), 2) for v in cone_obj.p75],
            p90=[round(float(v), 2) for v in cone_obj.p90],
            after_tax_p50=list(fb_p50),
            spending_years=fb_spend_years,
            spending_min=list(fb_spend_vals),
            spending_p10=list(fb_spend_vals),
            spending_p25=list(fb_spend_vals),
            spending_p50=list(fb_spend_vals),
            spending_p75=list(fb_spend_vals),
            spending_p90=list(fb_spend_vals),
            spending_max=list(fb_spend_vals),
            portfolio_income_min=list(fb_port_vals),
            portfolio_income_p10=list(fb_port_vals),
            portfolio_income_p25=list(fb_port_vals),
            portfolio_income_p50=list(fb_port_vals),
            portfolio_income_p75=list(fb_port_vals),
            portfolio_income_p90=list(fb_port_vals),
            portfolio_income_max=list(fb_port_vals),
            spending_floor_series=fb_floor_series,
            survival_rate_pct=round(float(cone_obj.survival_rate), 1),
            depletion_probability_pct=round(float(cone_obj.depletion_probability), 1),
            median_terminal_wealth=round(float(cone_obj.median_terminal_wealth), 2),
            failure_count=int(cone_obj.failure_count),
            total_runs=int(cone_obj.total_runs),
            failure_min=list(cone_obj.failure_min) if cone_obj.failure_min is not None else None,
            failure_max=list(cone_obj.failure_max) if cone_obj.failure_max is not None else None,
            failure_paths=(
                [list(p) for p in cone_obj.failure_sample_paths]
                if cone_obj.failure_sample_paths is not None
                else None
            ),
        )
        naive_retirement_cone = retirement_cone

    return retirement_cone, naive_retirement_cone


def _assemble_lifecycle_result(
    ctx: PreparedLifecycleContext,
    profile: Dict[str, Any],
    buckets: Dict[str, Any],
    pre_ret_rows: List[AnnualTrajectoryRow],
    opt_rows: List[AnnualTrajectoryRow],
    naive_rows: List[AnnualTrajectoryRow],
    opt_ret_rows: List[AnnualTrajectoryRow],
    naive_ret_rows: List[AnnualTrajectoryRow],
    retirement_cone: StochasticDecumulationConeResult,
    naive_retirement_cone: StochasticDecumulationConeResult,
    opt_after_tax: float,
    naive_after_tax: float,
    dp_precision: str = DP_PRECISION_NOT_APPLICABLE,
    dp_can_refine: bool = False,
) -> LifecycleTrajectoryResult:
    first_ret_row = (
        opt_rows[len(pre_ret_rows)]
        if len(opt_rows) > len(pre_ret_rows)
        else (opt_rows[0] if opt_rows else None)
    )
    ret_start_year_out: Optional[int] = int(opt_ret_rows[0].year) if opt_ret_rows else None

    (
        opt_spend_min,
        opt_spend_med,
        opt_spend_max,
        opt_port_min,
        opt_port_med,
        opt_port_max,
    ) = summarize_retirement_spending_rows(opt_ret_rows)
    (
        naive_spend_min,
        naive_spend_med,
        naive_spend_max,
        naive_port_min,
        naive_port_med,
        naive_port_max,
    ) = summarize_retirement_spending_rows(naive_ret_rows)
    lifetime_spend_opt = sum_retirement_spending_rows(opt_ret_rows)
    lifetime_spend_naive = sum_retirement_spending_rows(naive_ret_rows)

    lifetime_tax_opt = sum(r.total_tax for r in opt_rows)
    lifetime_tax_naive = sum(r.total_tax for r in naive_rows)
    lifetime_irmaa_opt = sum(r.irmaa_cost for r in opt_rows)
    lifetime_aca_sub = sum(r.aca_subsidy for r in opt_rows)
    total_roth_conversions = sum(r.actual_conversion for r in opt_rows)
    term_opt_rounded = round(opt_after_tax, 2)
    term_naive_rounded = round(naive_after_tax, 2)
    raw_heir_alpha = round(term_opt_rounded - term_naive_rounded, 2)
    opt_alpha = (
        max(0.0, raw_heir_alpha)
        if ctx.eff_optimization_goal == OPTIMIZATION_GOAL_HEIRS
        else raw_heir_alpha
    )

    ref_rows = naive_ret_rows if naive_ret_rows else naive_rows
    retiree_eff_tax_rate = compute_retiree_effective_tax_rate(ref_rows)
    if opt_rows:
        last_opt_row = opt_rows[-1]
        ret_spend_opt = (
            (last_opt_row.trad_bal + last_opt_row.ben_trad_bal) * (1.0 - retiree_eff_tax_rate)
            + (last_opt_row.roth_bal + last_opt_row.hsa_bal + last_opt_row.ben_roth_bal)
            + last_opt_row.taxable_bal
        )
    else:
        ret_spend_opt = 0.0
    if naive_rows:
        last_naive_row = naive_rows[-1]
        ret_spend_naive = (
            (last_naive_row.trad_bal + last_naive_row.ben_trad_bal)
            * (1.0 - retiree_eff_tax_rate)
            + (last_naive_row.roth_bal + last_naive_row.hsa_bal + last_naive_row.ben_roth_bal)
            + last_naive_row.taxable_bal
        )
    else:
        ret_spend_naive = 0.0
    ret_spend_opt_rounded = round(ret_spend_opt, 2)
    ret_spend_naive_rounded = round(ret_spend_naive, 2)
    ret_spend_delta_rounded = round(ret_spend_opt_rounded - ret_spend_naive_rounded, 2)
    ret_eff_tax_rate_pct = round(retiree_eff_tax_rate * 100.0, 1)

    return LifecycleTrajectoryResult(
        trajectory_rows=opt_rows,
        naive_trajectory_rows=naive_rows,
        retirement_year_1_row=first_ret_row,
        retirement_wealth_cone=retirement_cone,
        two_person_context=TwoPersonPlanningContext(
            has_partner=ctx.has_partner,
            person_1_name=str(profile.get(DecumulationKeys.PERSON_1_NAME, "Person 1")),
            person_2_name=(
                str(profile.get(DecumulationKeys.PERSON_2_NAME, "Person 2"))
                if ctx.has_partner
                else None
            ),
            person_1_age=ctx.age_1,
            person_2_age=ctx.age_2 if ctx.has_partner else None,
            spouse_age_diff=(ctx.age_2 - ctx.age_1) if ctx.has_partner else 0,
            person_1_trad_bal=round(ctx.init_t1, 2),
            person_2_trad_bal=round(ctx.init_t2, 2),
            younger_spouse_trad_share=round(
                float(buckets.get(DecumulationKeys.YOUNGER_SPOUSE_TRAD_SHARE, 0.0))
                if ctx.has_partner
                else 0.0,
                4,
            ),
        ),
        summary=LifecycleTrajectorySummary(
            terminal_wealth_optimal=term_opt_rounded,
            terminal_wealth_naive=term_naive_rounded,
            optimization_alpha=opt_alpha,
            total_roth_conversions=round(total_roth_conversions, 2),
            lifetime_tax_optimal=round(lifetime_tax_opt, 2),
            lifetime_tax_naive=round(lifetime_tax_naive, 2),
            lifetime_tax_savings=round(lifetime_tax_naive - lifetime_tax_opt, 2),
            lifetime_irmaa_surcharges=round(lifetime_irmaa_opt, 2),
            lifetime_aca_subsidies=round(lifetime_aca_sub, 2),
            solvency_passed=not any(r.depleted for r in opt_rows),
            monte_carlo_survival_rate_pct=retirement_cone.survival_rate_pct,
            opt_annual_spend_min=opt_spend_min,
            opt_annual_spend_median=opt_spend_med,
            opt_annual_spend_max=opt_spend_max,
            naive_annual_spend_min=naive_spend_min,
            naive_annual_spend_median=naive_spend_med,
            naive_annual_spend_max=naive_spend_max,
            opt_portfolio_income_min=opt_port_min,
            opt_portfolio_income_median=opt_port_med,
            opt_portfolio_income_max=opt_port_max,
            naive_portfolio_income_min=naive_port_min,
            naive_portfolio_income_median=naive_port_med,
            naive_portfolio_income_max=naive_port_max,
            retiree_spendable_optimal=ret_spend_opt_rounded,
            retiree_spendable_naive=ret_spend_naive_rounded,
            retiree_spendable_delta=ret_spend_delta_rounded,
            retiree_eff_tax_rate_pct=ret_eff_tax_rate_pct,
            lifetime_spend_optimal=lifetime_spend_opt,
            lifetime_spend_naive=lifetime_spend_naive,
            lifetime_spend_delta=round(lifetime_spend_opt - lifetime_spend_naive, 2),
            optimization_goal=ctx.eff_optimization_goal,
        ),
        retirement_start_year=ret_start_year_out,
        naive_retirement_wealth_cone=naive_retirement_cone,
        liability_summary=ctx.liab_plan.to_summary_dict(),
        dp_precision=dp_precision,
        dp_can_refine=dp_can_refine,
    )


def _build_deterministic_zero_path_cone(
    ctx: PreparedLifecycleContext,
    work_res: WorkingPhaseResult,
    opt_ret_rows: List[AnnualTrajectoryRow],
    ret_init_wealth: float,
    norm_spending_policy: str,
) -> StochasticDecumulationConeResult:
    cone_start_yr = ctx.current_year + work_res.ret_offset
    if opt_ret_rows:
        years = [cone_start_yr, *[int(r.year) + 1 for r in opt_ret_rows]]
        vals = [round(ret_init_wealth, 2), *[round(max(0.0, float(r.total_bal)), 2) for r in opt_ret_rows]]
        spend_years = [int(r.year) for r in opt_ret_rows]
        spend_vals = [round(max(0.0, float(r.actual_spend)), 2) for r in opt_ret_rows]
        port_vals = [round(float(r.portfolio_spending_funded), 2) for r in opt_ret_rows]
        survived = not any(r.depleted for r in opt_ret_rows)
    else:
        years, vals, spend_years, spend_vals, port_vals, survived = [cone_start_yr], [round(ret_init_wealth, 2)], [], [], [], True
    surv_pct = 100.0 if survived else 0.0
    return StochasticDecumulationConeResult(
        spending_policy=norm_spending_policy, years=years,
        p10=list(vals), p25=list(vals), p50=list(vals), p75=list(vals), p90=list(vals), after_tax_p50=list(vals),
        spending_years=spend_years, spending_min=list(spend_vals), spending_p10=list(spend_vals),
        spending_p25=list(spend_vals), spending_p50=list(spend_vals), spending_p75=list(spend_vals),
        spending_p90=list(spend_vals), spending_max=list(spend_vals),
        portfolio_income_min=list(port_vals), portfolio_income_p10=list(port_vals),
        portfolio_income_p25=list(port_vals), portfolio_income_p50=list(port_vals),
        portfolio_income_p75=list(port_vals), portfolio_income_p90=list(port_vals),
        portfolio_income_max=list(port_vals), spending_floor_series=None,
        survival_rate_pct=surv_pct, depletion_probability_pct=round(100.0 - surv_pct, 1),
        median_terminal_wealth=vals[-1], failure_count=0 if survived else 1, total_runs=0,
    )


def simulate_lifecycle_trajectories(
    profile: Dict[str, Any],
    buckets: Dict[str, Any],
    base_annual_spend: float,
    capex_schedule: List[Dict[str, Any]],
    real_return: float = 0.055,
    volatility: float = 0.12,
    enable_roth_conversions: bool = True,
    mc_runs: int = DEFAULT_MC_RUNS,
    current_year: Optional[int] = None,
    working_real_return: Optional[float] = None,
    retirement_allocation: Optional[Dict[str, float]] = None,
    db_path: Optional[Union[str, Path]] = None,
    cash_flow: Optional[Dict[str, Any]] = None,
    working_equity_dividend_yield: Optional[float] = None,
    retirement_equity_dividend_yield: Optional[float] = None,
    working_allocation: Optional[Dict[str, float]] = None,
    fixed_income_assumptions: Optional[FixedIncomeSleeveAssumptions] = None,
    run_monte_carlo: bool = True,
) -> LifecycleTrajectoryResult:
    """
    Canonical full-lifecycle simulator spanning:
      1. Pre-retirement / staggered-retirement working years (`execute_pre_retirement_working_step`)
         using `working_real_return` (defaulting to `real_return` when omitted).
      2. Full-retirement optimal Bellman DP (`run_tube_solve_withdrawal`) and zero-conversion
         naive (`simulate_naive_bridge_withdrawal`) trajectories using `real_return`, oriented
         consistently to Person 1 (`age`) and Person 2 (`spouse_age`).
      3. Retirement stochastic Monte Carlo wealth cone (`simulate_stochastic_decumulation_cone`)
         using `real_return`, `volatility`, and `retirement_allocation` sleeve shares.
    """
    ctx = prepare_lifecycle_context(
        profile=profile,
        buckets=buckets,
        base_annual_spend=base_annual_spend,
        capex_schedule=capex_schedule,
        real_return=real_return,
        current_year=current_year,
        working_real_return=working_real_return,
        db_path=db_path,
        cash_flow=cash_flow,
        retirement_allocation=retirement_allocation,
        working_equity_dividend_yield=working_equity_dividend_yield,
        retirement_equity_dividend_yield=retirement_equity_dividend_yield,
        working_allocation=working_allocation,
        fixed_income_assumptions=fixed_income_assumptions,
    )
    work_res = _run_working_horizon_phase(ctx)

    ret_init_wealth = max(
        0.0,
        work_res.curr_state.trad_bal
        + work_res.curr_state.roth_bal
        + work_res.curr_state.hsa_bal
        + work_res.curr_state.taxable_bal
        + work_res.curr_state.ben_trad_bal
        + work_res.curr_state.ben_roth_bal,
    )
    raw_pol = str(
        profile.get(DecumulationKeys.SPENDING_POLICY, DecumulationKeys.SPENDING_POLICY_FIXED)
    )
    norm_spending_policy = normalize_spending_policy(raw_pol)
    swr_adj_cfg, cap_upper_cfg, cap_lower_cfg, floor_cfg = resolve_guardrail_params(profile)
    requested_dp_precision = normalize_dp_precision(
        profile.get(DecumulationKeys.DP_PRECISION), strict=False
    )

    pre_ret_cash_pct, pre_ret_yield = _resolve_retirement_cash_and_yield(
        ctx, profile, retirement_allocation
    )
    work_ben_opt = optimize_working_beneficiary_window(
        ctx=ctx,
        work_res=work_res,
        real_return=real_return,
        enable_roth_conversions=enable_roth_conversions,
        ret_init_wealth=ret_init_wealth,
        dp_precision=requested_dp_precision,
        ret_cash_pct=pre_ret_cash_pct,
        ret_taxable_yield_rate=pre_ret_yield,
        has_explicit_ret_yield=True,
        norm_spending_policy=norm_spending_policy,
        swr_adj_cfg=swr_adj_cfg,
        cap_upper_cfg=cap_upper_cfg,
        cap_lower_cfg=cap_lower_cfg,
        floor_cfg=floor_cfg,
    )
    ret_meta = _run_retirement_dp_and_naive_phase(
        ctx=ctx,
        profile=profile,
        work_res=work_res,
        work_ben_opt=work_ben_opt,
        real_return=real_return,
        enable_roth_conversions=enable_roth_conversions,
        retirement_allocation=retirement_allocation,
        norm_spending_policy=norm_spending_policy,
        swr_adj_cfg=swr_adj_cfg,
        cap_upper_cfg=cap_upper_cfg,
        cap_lower_cfg=cap_lower_cfg,
        floor_cfg=floor_cfg,
        requested_dp_precision=requested_dp_precision,
    )
    (
        opt_rows,
        naive_rows,
        opt_ret_rows,
        naive_ret_rows,
        naive_after_tax,
        opt_after_tax,
        _roth_heir_factor,
    ) = _select_and_verify_trajectories(
        ctx=ctx,
        work_res=work_res,
        work_ben_opt=work_ben_opt,
        ret_meta=ret_meta,
        real_return=real_return,
        ret_init_wealth=ret_init_wealth,
        norm_spending_policy=norm_spending_policy,
        swr_adj_cfg=swr_adj_cfg,
    )
    if run_monte_carlo:
        retirement_cone, naive_retirement_cone = _build_retirement_stochastic_cones(
            ctx=ctx,
            buckets=buckets,
            work_res=work_res,
            work_ben_opt=work_ben_opt,
            ret_meta=ret_meta,
            opt_rows=opt_rows,
            naive_rows=naive_rows,
            opt_ret_rows=opt_ret_rows,
            real_return=real_return,
            volatility=volatility,
            mc_runs=mc_runs,
            retirement_allocation=retirement_allocation,
            ret_init_wealth=ret_init_wealth,
            norm_spending_policy=norm_spending_policy,
            swr_adj_cfg=swr_adj_cfg,
            cap_upper_cfg=cap_upper_cfg,
            cap_lower_cfg=cap_lower_cfg,
            floor_cfg=floor_cfg,
            enable_roth_conversions=enable_roth_conversions,
        )
    else:
        det_cone = _build_deterministic_zero_path_cone(
            ctx=ctx,
            work_res=work_res,
            opt_ret_rows=opt_ret_rows,
            ret_init_wealth=ret_init_wealth,
            norm_spending_policy=norm_spending_policy,
        )
        retirement_cone, naive_retirement_cone = det_cone, det_cone
    dp_can_refine = bool(work_ben_opt.ran_4d_dp or ret_meta.ret_dp_can_refine)
    if not dp_can_refine:
        final_dp_precision = DP_PRECISION_NOT_APPLICABLE
    elif work_ben_opt.ran_4d_dp and ret_meta.ret_dp_can_refine:
        final_dp_precision = (
            DP_PRECISION_HIGH
            if (
                work_ben_opt.effective_dp_precision == DP_PRECISION_HIGH
                and ret_meta.ret_effective_dp_precision == DP_PRECISION_HIGH
            )
            else DP_PRECISION_STANDARD
        )
    elif ret_meta.ret_dp_can_refine:
        final_dp_precision = ret_meta.ret_effective_dp_precision
    else:
        final_dp_precision = work_ben_opt.effective_dp_precision

    return _assemble_lifecycle_result(
        ctx=ctx,
        profile=profile,
        buckets=buckets,
        pre_ret_rows=work_res.pre_ret_rows,
        opt_rows=opt_rows,
        naive_rows=naive_rows,
        opt_ret_rows=opt_ret_rows,
        naive_ret_rows=naive_ret_rows,
        retirement_cone=retirement_cone,
        naive_retirement_cone=naive_retirement_cone,
        opt_after_tax=opt_after_tax,
        naive_after_tax=naive_after_tax,
        dp_precision=final_dp_precision,
        dp_can_refine=dp_can_refine,
    )
