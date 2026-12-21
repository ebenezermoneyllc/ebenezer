"""
Life-Stage Detection & Accumulation / Retirement Calculator Adapter for Ebenezer Money.

Maps Ebenezer Money's SQLite profile, multi-account register buckets, and YTD cash-flow
metrics into 5 phase-based UI stage cards backed by `ebenezer.finance.*` engines.
"""

import functools
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

from ebenezer.capex_engine import build_lumpy_capex_schedule
from ebenezer.config import (
    ACCOUNT_OWNER_PERSON_1,
    ACCOUNT_OWNER_PERSON_2,
    CALC_DEFAULT_CHANGE_CAP_LOWER,
    CALC_DEFAULT_CHANGE_CAP_UPPER,
    CALC_DEFAULT_SWR_ADJUSTMENT,
    CALC_DEFAULT_WITHDRAWAL_FLOOR,
    DEFAULT_INFLATION_RATE,
    DEFAULT_MC_RUNS,
    DEFAULT_MC_SEED,
    DecumulationKeys,
    LIMIT_QCD_PER_PERSON_2026,
    QCD_ELIGIBLE_AGE,
    RETIREMENT_PLANNING_MODE_SOLVE_AGE,
    RETIREMENT_PLANNING_MODE_SOLVE_SPEND,
    RETIREMENT_SPEND_MODE_PLANNED_BUDGET,
)
from ebenezer.finance.beneficiary_sepp_engine import compute_personal_qcd_and_rmd_step
from ebenezer.finance.decumulation import (
    PlanningContext,
    build_planning_context,
    cached_accumulation_calculators,
    resolve_liability_savings_schedule,
    resolve_retirement_planning_mode,
    simulate_retirement_decumulation,
)
from ebenezer.finance.decumulation_cone_engine import calculate_portfolio_iso_survival_metrics
from ebenezer.finance.decumulation_models import (
    STAGE_METADATA,
    TaxPlanningProfile,
    detect_life_stage,
    evaluate_household_ss_and_pension_at_age,
    normalize_projection_dollars_mode,
    normalize_retirement_planning_mode,
    normalize_retirement_spend_mode,
)
from ebenezer.finance.plan_assumptions import resolve_fixed_income_assumptions_from_profile
from ebenezer.finance.swr_matrix_sweep import build_dual_policy_swr_matrix_payload
from ebenezer.finance.tax_engine import (
    FILING_STATUS_MARRIED_JOINT,
    FILING_STATUS_MARRIED_SEP,
    FILING_STATUS_SINGLE,
    fold_single_filer_owner_amounts,
    LIMIT_401K_MARRIED_JOINT,
    LIMIT_401K_SINGLE,
    LIMIT_HSA_FAMILY,
    LIMIT_HSA_SINGLE,
    LIMIT_IRA_MARRIED_JOINT,
    LIMIT_IRA_SINGLE,
    MEDICAID_FPL_EXPANSION,
    MEDICAID_FPL_NON_EXPANSION,
    MEDICAID_NON_EXPANSION_STATES,
    SENIOR_AGE,
    adjust_ss_benefit_for_claim_age,
    calculate_aca_subsidy,
    calculate_beneficiary_rmd_divisor,
    calculate_federal_tax,
    calculate_fpl,
    calculate_sepp_schedule,
    calculate_state_tax,
    calculate_taxable_ss,
    get_irmaa_tier_cost,
    get_next_irmaa_cliff_distance,
    get_rmd_factor,
    get_rmd_start_age,
    roth_inheritance_value_factor,
)
from ebenezer.finance.time_to_fi_engine import estimate_deterministic_years_to_fi


@functools.lru_cache(maxsize=32)
def _cached_early_retirement_swr_matrix(
    initial_balance: float,
    real_return: float,
    volatility: float,
    mc_runs: int = DEFAULT_MC_RUNS,
    spending_policy: str = "fixed",
    swr_adjustment: float = CALC_DEFAULT_SWR_ADJUSTMENT,
    change_cap_upper: float = CALC_DEFAULT_CHANGE_CAP_UPPER,
    change_cap_lower: float = CALC_DEFAULT_CHANGE_CAP_LOWER,
    withdrawal_floor: float = CALC_DEFAULT_WITHDRAWAL_FLOOR,
) -> Dict[str, Any]:
    """Memoizes Stage 3 early-retirement SWR matrix from `ebenezer.finance.swr_matrix_sweep`."""
    return build_dual_policy_swr_matrix_payload(
        basis_wealth=initial_balance,
        real_return=real_return,
        volatility=volatility,
        runs=max(20, int(mc_runs)),
        duration_min=25,
        duration_max=45,
        duration_step=5,
        spending_policy=spending_policy,
        swr_adjustment=swr_adjustment,
        change_cap_upper=change_cap_upper,
        change_cap_lower=change_cap_lower,
        withdrawal_floor=withdrawal_floor,
        seed=DEFAULT_MC_SEED,
        include_return_assumptions=False,
    )


def _build_scheduled_retirement_inflows(
    ctx: PlanningContext,
    profile: Dict[str, Any],
    start_age_p1: int,
    start_age_p2: Optional[int],
    horizon_years: int,
) -> List[float]:
    """
    Computes per-year scheduled real Social Security and pension inflows across
    `k = 0 .. horizon_years - 1`, including two-person survivor benefit transitions
    and active pension `[pen_start, pen_end)` windows while alive.
    """
    horizon = max(1, int(horizon_years))
    a1_start = int(start_age_p1)
    a2_start = int(start_age_p2) if (ctx.has_partner and start_age_p2 is not None) else None
    eff_spouse_end_age = int(ctx.spouse_plan_end_age or ctx.plan_end_age)

    ss1_fra = max(0.0, float(profile.get(DecumulationKeys.SS_ANNUAL_FRA) or 0.0))
    ss1_claim = min(70, max(62, int(profile.get(DecumulationKeys.SS_CLAIM_AGE) or 67)))
    ss1_adj = (
        adjust_ss_benefit_for_claim_age(ss1_fra / 12.0, claim_age=ss1_claim) * 12.0
        if ss1_fra > 0.0
        else 0.0
    )

    ss2_fra = (
        max(0.0, float(profile.get(DecumulationKeys.SPOUSE_SS_ANNUAL_FRA) or 0.0))
        if ctx.has_partner
        else 0.0
    )
    ss2_claim = (
        min(70, max(62, int(profile.get(DecumulationKeys.SPOUSE_SS_CLAIM_AGE) or 67)))
        if ctx.has_partner
        else 67
    )
    ss2_adj = (
        adjust_ss_benefit_for_claim_age(ss2_fra / 12.0, claim_age=ss2_claim) * 12.0
        if (ctx.has_partner and ss2_fra > 0.0)
        else 0.0
    )

    pen_1 = max(0.0, float(profile.get(DecumulationKeys.PENSION_ANNUAL) or 0.0))
    raw_pen_s1 = profile.get(DecumulationKeys.PENSION_START_AGE)
    pen_start_1 = int(ctx.retirement_age if raw_pen_s1 is None else raw_pen_s1)
    raw_pen_e1 = profile.get(DecumulationKeys.PENSION_END_AGE)
    pen_end_1 = int(120 if raw_pen_e1 is None else raw_pen_e1)
    pen_cola_1 = bool(profile.get(DecumulationKeys.PENSION_HAS_COLA, False))

    pen_2 = (
        max(0.0, float(profile.get(DecumulationKeys.SPOUSE_PENSION_ANNUAL) or 0.0))
        if ctx.has_partner
        else 0.0
    )
    raw_pen_s2 = profile.get(DecumulationKeys.SPOUSE_PENSION_START_AGE)
    pen_start_2 = (
        int(
            (ctx.spouse_retirement_age or ctx.retirement_age)
            if raw_pen_s2 is None
            else raw_pen_s2
        )
        if ctx.has_partner
        else 999
    )
    raw_pen_e2 = profile.get(DecumulationKeys.SPOUSE_PENSION_END_AGE)
    pen_end_2 = int(120 if raw_pen_e2 is None else raw_pen_e2) if ctx.has_partner else 0
    pen_cola_2 = (
        bool(profile.get(DecumulationKeys.SPOUSE_PENSION_HAS_COLA, False))
        if ctx.has_partner
        else False
    )
    raw_inf_in = profile.get(DecumulationKeys.INFLATION_RATE)
    eff_inf_in = max(
        0.0,
        float(DEFAULT_INFLATION_RATE if raw_inf_in is None else raw_inf_in),
    )

    if ss1_adj <= 0.0 and ss2_adj <= 0.0 and pen_1 <= 0.0 and pen_2 <= 0.0:
        return [0.0] * horizon

    eff_partner_in = bool(ctx.has_partner and a2_start is not None)
    eff_diff_in = (a2_start - a1_start) if a2_start is not None else 0

    inflows: List[float] = []
    for k in range(horizon):
        cur_a1 = a1_start + k
        yr_ss, yr_pen = evaluate_household_ss_and_pension_at_age(
            cur_a1,
            has_partner=eff_partner_in,
            spouse_age_diff=eff_diff_in,
            primary_end_age=ctx.plan_end_age,
            spouse_end_age=eff_spouse_end_age if eff_partner_in else None,
            ss_benefit=ss1_adj,
            ss_start_age=ss1_claim,
            spouse_ss_benefit=ss2_adj,
            spouse_ss_start_age=ss2_claim,
            ss_pia_1=ss1_fra,
            ss_pia_2=ss2_fra,
            pension_income=pen_1,
            pension_start_age=pen_start_1,
            pension_end_age=pen_end_1,
            pension_1_has_cola=pen_cola_1,
            pension_anchor_age=ctx.age,
            spouse_pension_income=pen_2,
            spouse_pension_start_age=pen_start_2,
            spouse_pension_end_age=pen_end_2,
            pension_2_has_cola=pen_cola_2,
            spouse_pension_anchor_age=ctx.spouse_age,
            inflation_rate=eff_inf_in,
        )
        inflows.append(round(max(0.0, yr_ss + yr_pen), 2))
    return inflows


def resolve_plan_stage_detection(
    profile: Dict[str, Any],
    buckets: Dict[str, Any],
    solved_retirement_plan: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Resolves the canonical 5-stage `stage_detection` dictionary from `profile` and `buckets`,
    suppressing `needs_retirement_age_update` when `solve_age` is actively solving the retirement age.
    """
    if not isinstance(profile, dict):
        raise ValueError("profile must be a dictionary.")
    if not isinstance(buckets, dict):
        raise ValueError("buckets must be a dictionary.")
    ctx = build_planning_context(profile=profile, buckets=buckets)
    stage_info = detect_life_stage(
        age=ctx.age,
        retirement_age=ctx.retirement_age,
        is_retired=ctx.is_retired,
        stage_override=profile.get("stage_override"),
        has_partner=ctx.has_partner,
        spouse_age=ctx.spouse_age,
        spouse_retirement_age=ctx.spouse_retirement_age,
        spouse_is_retired=ctx.spouse_is_retired,
        birth_year=ctx.birth_year,
        spouse_birth_year=ctx.spouse_birth_year,
        last_seen_auto_stage=profile.get("last_seen_auto_stage"),
        user_timezone=profile.get(DecumulationKeys.USER_TIMEZONE),
    )
    if (
        isinstance(solved_retirement_plan, dict)
        and solved_retirement_plan.get("active")
        and solved_retirement_plan.get("mode") == RETIREMENT_PLANNING_MODE_SOLVE_AGE
    ):
        stage_info["needs_retirement_age_update"] = False
    return stage_info


def compute_lifecycle_telemetry(
    profile: Dict[str, Any],
    buckets: Dict[str, Any],
    cash_flow: Dict[str, Any],
    real_return: float = 0.06,
    volatility: float = 0.14,
    decumulation: Optional[Dict[str, Any]] = None,
    retirement_real_return: Optional[float] = None,
    retirement_volatility: Optional[float] = None,
    retirement_basis_badge: Optional[Dict[str, Any]] = None,
    accumulation_basis_badge: Optional[Dict[str, Any]] = None,
    db_path: Optional[Union[str, Path]] = None,
    capex_schedule: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """
    Computes stage metrics across all 5 phases plus accumulation calculators.
    `real_return` and `volatility` represent the working-years Accumulation Basis,
    while `retirement_real_return` and `retirement_volatility` (defaulting to
    `real_return` / `volatility` when omitted) represent the post-retirement basis.
    """
    eff_accum_real = float(real_return)
    eff_accum_vol = float(volatility)
    eff_ret_real = float(real_return if retirement_real_return is None else retirement_real_return)
    eff_ret_vol = float(volatility if retirement_volatility is None else retirement_volatility)
    if profile.get("_retirement_planning_resolved"):
        solved_retirement_plan = dict(
            profile.get("_solved_retirement_plan")
            or {
                "mode": normalize_retirement_planning_mode(
                    profile.get(DecumulationKeys.RETIREMENT_PLANNING_MODE), strict=False
                ),
                "active": False,
            }
        )
    else:
        profile, solved_retirement_plan = resolve_retirement_planning_mode(
            profile=profile,
            buckets=buckets,
            cash_flow=cash_flow,
            accum_real_return=eff_accum_real,
            accum_volatility=eff_accum_vol,
            retirement_real_return=eff_ret_real,
            retirement_volatility=eff_ret_vol,
            db_path=db_path,
        )
    ctx = build_planning_context(profile=profile, buckets=buckets)
    current_year = ctx.current_year
    age = ctx.age
    ret_age = ctx.retirement_age
    plan_end_age = ctx.plan_end_age
    birth_year = ctx.birth_year
    is_retired = ctx.is_retired
    filing_status = ctx.filing_status
    is_mfj = ctx.is_mfj
    has_partner = ctx.has_partner
    spouse_age = ctx.spouse_age
    spouse_ret_age = ctx.spouse_retirement_age
    spouse_is_retired = ctx.spouse_is_retired
    spouse_birth_year = ctx.spouse_birth_year

    household_size = ctx.household_size
    state = ctx.state
    raw_swr = profile.get("swr_target_pct")
    swr_pct = float(raw_swr if raw_swr is not None else 4.0)
    swr_dec = swr_pct / 100.0

    total_nw = float(buckets["liquid_net_worth"])
    trad_bal = float(buckets[DecumulationKeys.TRAD_BAL])
    p1_trad_bal = ctx.person_1_trad_bal
    p2_trad_bal = ctx.person_2_trad_bal
    personal_trad_total = max(0.0, p1_trad_bal + p2_trad_bal)
    roth_bal = float(buckets[DecumulationKeys.ROTH_BAL])
    taxable_bal = float(buckets[DecumulationKeys.TAXABLE_BAL])
    cash_bal = float(buckets[DecumulationKeys.CASH_BAL])
    normalized_spend = float(cash_flow["true_normalized_annual_run_rate"])
    annual_savings = float(cash_flow["annual_savings"])
    savings_rate_pct = float(cash_flow["savings_rate_pct"])

    stage_info = resolve_plan_stage_detection(
        profile=profile,
        buckets=buckets,
        solved_retirement_plan=solved_retirement_plan,
    )

    inf_rate_prof = float(
        profile.get("inflation_rate") if profile.get("inflation_rate") is not None else 0.025
    )
    eff_inf_rate = max(0.0, inf_rate_prof)
    if retirement_basis_badge is not None:
        ret_provenance = {
            "assumed_basis_label": str(
                retirement_basis_badge.get("basis_label")
                or ("Target Portfolio Strategy" if ctx.effectively_retired else "Classic 60/40")
            ),
            "assumed_nominal_cagr_pct": round(
                float(
                    retirement_basis_badge.get(
                        "effective_projection_cagr_pct",
                        ((1.0 + eff_ret_real) * (1.0 + inf_rate_prof) - 1.0) * 100.0,
                    )
                ),
                2,
            ),
            "assumed_real_return_pct": round(eff_ret_real * 100.0, 2),
            "assumed_inflation_pct": round(eff_inf_rate * 100.0, 2),
            "assumed_volatility_pct": round(eff_ret_vol * 100.0, 2),
            "applied_return_haircut_label": str(
                retirement_basis_badge.get("applied_return_haircut_label")
                or profile.get("return_haircut")
                or "0%"
            ),
        }
    else:
        ret_provenance = {
            "assumed_basis_label": (
                "Target Portfolio Strategy" if ctx.effectively_retired else "Classic 60/40"
            ),
            "assumed_nominal_cagr_pct": round(
                ((1.0 + eff_ret_real) * (1.0 + inf_rate_prof) - 1.0) * 100.0,
                2,
            ),
            "assumed_real_return_pct": round(eff_ret_real * 100.0, 2),
            "assumed_inflation_pct": round(eff_inf_rate * 100.0, 2),
            "assumed_volatility_pct": round(eff_ret_vol * 100.0, 2),
            "applied_return_haircut_label": str(profile.get("return_haircut") or "0%"),
        }

    years_to_ret = max(1, int(stage_info["years_to_retirement"]) or max(1, ret_age - age))
    sav_sched_tuple, temp_int_fi, pre_liab_summary = resolve_liability_savings_schedule(
        buckets=buckets,
        cash_flow=cash_flow,
        current_year=current_year,
        eff_inf_rate=eff_inf_rate,
        normalized_spend=normalized_spend,
        years_to_ret=years_to_ret,
        is_retired_plan=bool(stage_info.get("is_retired_plan")),
        pre_liab_summary=(decumulation or {}).get("liability_summary"),
        db_path=db_path,
        filing_status=ctx.filing_status,
    )

    ret_spend_mode_lc = normalize_retirement_spend_mode(
        profile.get(DecumulationKeys.RETIREMENT_SPEND_MODE), strict=False
    )
    if profile.get("_solved_permanent_spend_override") is not None:
        fi_permanent_spend = max(0.0, float(profile["_solved_permanent_spend_override"]))
    elif ret_spend_mode_lc == RETIREMENT_SPEND_MODE_PLANNED_BUDGET:
        planned_ret_base_lc = max(
            0.0, float(profile.get(DecumulationKeys.PLANNED_RETIREMENT_SPEND, 0.0) or 0.0)
        )
        amort_capex_lc = max(
            0.0, float(cash_flow.get("amortized_capex_annual", 0.0) or 0.0)
        ) + float(cash_flow.get("active_ongoing_spend_delta", 0.0) or 0.0)
        fi_permanent_spend = max(0.0, planned_ret_base_lc + amort_capex_lc)
    else:
        fi_permanent_spend = max(0.0, normalized_spend - temp_int_fi)

    if (
        solved_retirement_plan.get("active")
        and solved_retirement_plan.get("mode") == RETIREMENT_PLANNING_MODE_SOLVE_SPEND
        and swr_dec > 0.0
    ):
        target_fi_number = max(
            0.0, float(solved_retirement_plan.get("projected_retirement_wealth_p50", 0.0))
        )
    else:
        target_fi_number = (
            fi_permanent_spend / swr_dec if swr_dec > 0 else fi_permanent_spend * 25.0
        )
    fi_progress_pct = min(200.0, (total_nw / target_fi_number) * 100.0) if target_fi_number > 0 else 0.0
    coast_fi_target_today = target_fi_number / math.pow(1.0 + max(-0.50, eff_accum_real), years_to_ret)
    coast_fi_achieved = target_fi_number > 0.0 and total_nw >= coast_fi_target_today
    deterministic_years_to_fi = estimate_deterministic_years_to_fi(
        total_nw,
        target_fi_number,
        annual_savings,
        eff_accum_real,
        annual_savings_schedule=sav_sched_tuple,
    )

    raw_mc_prof = profile.get(DecumulationKeys.MC_RUNS)
    eff_mc_runs = int(DEFAULT_MC_RUNS if raw_mc_prof is None else raw_mc_prof)

    raw_acc_calcs = cached_accumulation_calculators(
        initial_balance=round(total_nw, 2),
        annual_savings=round(annual_savings, 2),
        target_fi_number=round(target_fi_number, 2),
        years_to_ret=years_to_ret,
        real_return=round(eff_accum_real, 8),
        volatility=round(eff_accum_vol, 8),
        start_year=current_year,
        retirement_real_return=round(eff_ret_real, 8),
        retirement_volatility=round(eff_ret_vol, 8),
        inflation_rate=round(eff_inf_rate, 8),
        swr_target_pct=round(swr_pct, 4),
        annual_spending=round(fi_permanent_spend, 2),
        mc_runs=eff_mc_runs,
        spending_policy=ctx.spending_policy,
        swr_adjustment=round(ctx.swr_adjustment, 4),
        change_cap_upper=round(ctx.change_cap_upper, 4),
        change_cap_lower=round(ctx.change_cap_lower, 4),
        withdrawal_floor=round(ctx.withdrawal_floor, 4),
        annual_savings_schedule=sav_sched_tuple,
    )
    acc_calcs = {
        **raw_acc_calcs,
        "swr_readiness_matrix": {
            **raw_acc_calcs["swr_readiness_matrix"],
            **ret_provenance,
        },
    }

    max_tax_advantaged_space = (
        (LIMIT_401K_MARRIED_JOINT + LIMIT_IRA_MARRIED_JOINT + LIMIT_HSA_FAMILY)
        if is_mfj
        else (LIMIT_401K_SINGLE + LIMIT_IRA_SINGLE + LIMIT_HSA_SINGLE)
    )

    tfi_block = acc_calcs["time_to_fi"]
    stage_1_data = {
        "savings_rate_pct": round(savings_rate_pct, 2),
        "annual_savings_dollars": round(annual_savings, 2),
        "normalized_annual_spend": round(normalized_spend, 2),
        "target_fi_number": round(target_fi_number, 2),
        "fi_progress_pct": round(fi_progress_pct, 2),
        "years_to_fi": tfi_block["median_years_to_fi"],
        "already_fi": bool(tfi_block["already_fi"]),
        "deterministic_years_to_fi": deterministic_years_to_fi,
        "estimated_retirement_wealth": tfi_block["estimated_retirement_wealth"],
        "prob_fi_by_retirement_pct": tfi_block["prob_fi_by_retirement_pct"],
        "coast_fi_target_today": round(coast_fi_target_today, 2),
        "coast_fi_achieved": coast_fi_achieved,
        "statutory_tax_advantaged_capacity": round(max_tax_advantaged_space, 2),
        "bucket_mix_pct": {
            "traditional_pct": round((trad_bal / total_nw) * 100.0, 1) if total_nw > 0 else 0.0,
            "roth_hsa_pct": round((roth_bal / total_nw) * 100.0, 1) if total_nw > 0 else 0.0,
            "taxable_cash_pct": round(((taxable_bal + cash_bal) / total_nw) * 100.0, 1) if total_nw > 0 else 0.0,
        },
    }

    if DecumulationKeys.OVERALL_ALLOCATION in buckets:
        overall_alloc = buckets[DecumulationKeys.OVERALL_ALLOCATION]
    else:
        c_pct_fallback = (cash_bal / total_nw) * 100.0 if total_nw > 0.0 else 0.0
        s_pct_fallback = (100.0 - c_pct_fallback) if total_nw > 0.0 else 0.0
        overall_alloc = {
            DecumulationKeys.STOCK_PCT: s_pct_fallback,
            DecumulationKeys.BOND_PCT: 0.0,
            DecumulationKeys.CASH_PCT: c_pct_fallback,
        }
    defensive_share = (
        float(overall_alloc[DecumulationKeys.BOND_PCT])
        + float(overall_alloc[DecumulationKeys.CASH_PCT])
    ) / 100.0
    defensive_dollars = total_nw * defensive_share
    years_of_defensive_runway = defensive_dollars / fi_permanent_spend if fi_permanent_spend > 0 else 0.0
    taxable_bridge_years = (taxable_bal + cash_bal) / fi_permanent_spend if fi_permanent_spend > 0 else 0.0

    shock_nw = total_nw * (1.0 - 0.20 * (float(overall_alloc[DecumulationKeys.STOCK_PCT]) / 100.0))
    plus1_nw = max(0.0, total_nw * (1.0 + eff_accum_real) + annual_savings)
    plus2_nw = max(0.0, plus1_nw * (1.0 + eff_accum_real) + annual_savings)
    ret_horizon_p2 = (
        ((ctx.spouse_plan_end_age or plan_end_age) - spouse_ret_age)
        if (has_partner and spouse_ret_age is not None)
        else 0
    )
    horizon_ret = max(1, plan_end_age - ret_age, ret_horizon_p2)
    s2_eval_swr_dec = max(0.0, min(0.95, swr_dec))
    s2_inflows = _build_scheduled_retirement_inflows(
        ctx=ctx,
        profile=profile,
        start_age_p1=ret_age,
        start_age_p2=spouse_ret_age,
        horizon_years=horizon_ret,
    )
    s2_iso_unfunded = target_fi_number <= 0.0
    if s2_iso_unfunded:
        s2_iso = {
            "zero_vol_floor": 0.0,
            "required_hurdle": 0.0,
            "volatility_tax": 0.0,
            "survival_cushion": round(eff_ret_real * 100.0, 2),
        }
    else:
        s2_eval_init_bal = target_fi_number
        s2_eval_wd = s2_eval_init_bal * s2_eval_swr_dec
        s2_iso = calculate_portfolio_iso_survival_metrics(
            real_cagr=eff_ret_real * 100.0,
            real_vol=eff_ret_vol * 100.0,
            target_survival_rate=95.0,
            swr=s2_eval_swr_dec,
            horizon_years=horizon_ret,
            initial_balance=s2_eval_init_bal,
            annual_withdrawal=s2_eval_wd,
            guaranteed_inflows=s2_inflows,
            spending_policy=ctx.spending_policy,
            swr_adjustment=ctx.swr_adjustment,
            change_cap_upper=ctx.change_cap_upper,
            change_cap_lower=ctx.change_cap_lower,
            withdrawal_floor=ctx.withdrawal_floor,
        )

    stage_2_data = {
        "defensive_tent_dollars": round(defensive_dollars, 2),
        "defensive_runway_years": round(years_of_defensive_runway, 2),
        "taxable_bridge_runway_years": round(taxable_bridge_years, 2),
        "iso_is_unfunded": s2_iso_unfunded,
        "evaluated_initial_balance": round(target_fi_number, 2),
        "evaluated_basis_type": "target_fi",
        "zero_vol_breakeven_return_pct": s2_iso["zero_vol_floor"],
        "required_95_hurdle_pct": s2_iso["required_hurdle"],
        "volatility_surcharge_pct": s2_iso["volatility_tax"],
        "survival_cushion_pct": s2_iso["survival_cushion"],
        "evaluated_swr_pct": round(swr_pct, 2),
        "evaluated_horizon_years": int(horizon_ret),
        "evaluated_spending_policy": ctx.spending_policy,
        "evaluated_withdrawal_floor_pct": round(ctx.withdrawal_floor, 1),
        "scheduled_peak_inflow_annual": round(max(s2_inflows, default=0.0), 2),
        "retirement_date_stress_tests": [
            {
                "scenario": "Retire Today (Baseline)",
                "starting_wealth": round(total_nw, 2),
                "implied_swr_pct": round((fi_permanent_spend / total_nw) * 100.0, 2) if total_nw > 0 else 0.0,
            },
            {
                "scenario": "Immediate -20% Stock Market Drop",
                "starting_wealth": round(shock_nw, 2),
                "implied_swr_pct": round((fi_permanent_spend / shock_nw) * 100.0, 2) if shock_nw > 0 else 0.0,
            },
            {
                "scenario": "Delay Retirement +1 Year",
                "starting_wealth": round(plus1_nw, 2),
                "implied_swr_pct": round((fi_permanent_spend / plus1_nw) * 100.0, 2) if plus1_nw > 0 else 0.0,
            },
            {
                "scenario": "Delay Retirement +2 Years",
                "starting_wealth": round(plus2_nw, 2),
                "implied_swr_pct": round((fi_permanent_spend / plus2_nw) * 100.0, 2) if plus2_nw > 0 else 0.0,
            },
        ],
    }

    p1_eff_retired = bool(is_retired)
    p2_eff_retired = bool(spouse_is_retired) if has_partner else True
    if (
        DecumulationKeys.PERSON_1_ROTH_CONVERTED_YTD in cash_flow
        or DecumulationKeys.PERSON_2_ROTH_CONVERTED_YTD in cash_flow
    ):
        p1_roth_conv_ytd, p2_roth_conv_ytd = fold_single_filer_owner_amounts(
            has_partner,
            max(0.0, float(cash_flow.get(DecumulationKeys.PERSON_1_ROTH_CONVERTED_YTD, 0.0) or 0.0)),
            max(0.0, float(cash_flow.get(DecumulationKeys.PERSON_2_ROTH_CONVERTED_YTD, 0.0) or 0.0)),
        )
    elif (
        DecumulationKeys.PERSON_1_ROTH_CONVERTED_YTD in buckets
        or DecumulationKeys.PERSON_2_ROTH_CONVERTED_YTD in buckets
    ):
        p1_roth_conv_ytd, p2_roth_conv_ytd = fold_single_filer_owner_amounts(
            has_partner,
            max(0.0, float(buckets.get(DecumulationKeys.PERSON_1_ROTH_CONVERTED_YTD, 0.0) or 0.0)),
            max(0.0, float(buckets.get(DecumulationKeys.PERSON_2_ROTH_CONVERTED_YTD, 0.0) or 0.0)),
        )
    else:
        p1_roth_conv_ytd = max(
            0.0,
            float(
                cash_flow.get("roth_converted_ytd", buckets.get("roth_converted_ytd", 0.0)) or 0.0
            ),
        )
        p2_roth_conv_ytd = 0.0

    if (
        DecumulationKeys.PERSON_1_SEPP_WITHDRAWN_YTD in cash_flow
        or DecumulationKeys.PERSON_2_SEPP_WITHDRAWN_YTD in cash_flow
    ):
        p1_sepp_ytd, p2_sepp_ytd = fold_single_filer_owner_amounts(
            has_partner,
            max(0.0, float(cash_flow.get(DecumulationKeys.PERSON_1_SEPP_WITHDRAWN_YTD, 0.0) or 0.0)),
            max(0.0, float(cash_flow.get(DecumulationKeys.PERSON_2_SEPP_WITHDRAWN_YTD, 0.0) or 0.0)),
        )
    elif (
        DecumulationKeys.PERSON_1_SEPP_WITHDRAWN_YTD in buckets
        or DecumulationKeys.PERSON_2_SEPP_WITHDRAWN_YTD in buckets
    ):
        p1_sepp_ytd, p2_sepp_ytd = fold_single_filer_owner_amounts(
            has_partner,
            max(0.0, float(buckets.get(DecumulationKeys.PERSON_1_SEPP_WITHDRAWN_YTD, 0.0) or 0.0)),
            max(0.0, float(buckets.get(DecumulationKeys.PERSON_2_SEPP_WITHDRAWN_YTD, 0.0) or 0.0)),
        )
    else:
        p1_sepp_ytd = max(
            0.0,
            float(
                cash_flow.get("sepp_withdrawn_ytd", buckets.get("sepp_withdrawn_ytd", 0.0)) or 0.0
            ),
        )
        p2_sepp_ytd = 0.0

    p1_sepp_bal = max(
        0.0,
        p1_trad_bal
        + (p1_sepp_ytd if p1_eff_retired and age < 60 else 0.0)
        - (ctx.employer_plan_bal if not p1_eff_retired else 0.0),
    )
    p2_sepp_bal = max(
        0.0,
        p2_trad_bal
        + (
            p2_sepp_ytd
            if (has_partner and spouse_age is not None and p2_eff_retired and spouse_age < 60)
            else 0.0
        )
        - (ctx.spouse_employer_plan_bal if not p2_eff_retired else 0.0),
    )

    sepp_max_annual = 0.0
    sepp_amort_annual = 0.0
    sepp_annuit_annual = 0.0
    sepp_lock_years = 0.0
    sepp_target = max(0.0, fi_permanent_spend - (taxable_bal + cash_bal) * 0.10)
    for owner_age_sepp, owner_bal_sepp in (
        [(age, p1_sepp_bal)]
        + ([(spouse_age, p2_sepp_bal)] if (has_partner and spouse_age is not None) else [])
    ):
        if owner_age_sepp < 60 and owner_bal_sepp > 0.0:
            s_sched = calculate_sepp_schedule(
                balance=owner_bal_sepp,
                age=max(18, int(owner_age_sepp)),
                interest_rate=0.05,
                target_annual_distribution=sepp_target,
            )
            sepp_max_annual += float(s_sched["max_annual_payout"])
            sepp_amort_annual += float(s_sched["methods"]["fixed_amortization"]["annual_distribution"])
            sepp_annuit_annual += float(s_sched["methods"]["fixed_annuitization"]["annual_distribution"])
            sepp_lock_years = max(
                sepp_lock_years, float(s_sched["lock_in_requirements"]["required_duration_years"])
            )
    if sepp_lock_years == 0.0 and ((age < 60) or (spouse_age is not None and spouse_age < 60)):
        youngest_sub60 = min(
            [a for a in ([age] + ([spouse_age] if spouse_age is not None else [])) if a < 60]
        )
        sepp_lock_years = max(5.0, max(0.0, 59.5 - float(youngest_sub60)))
    sepp_max_annual = round(sepp_max_annual, 2)
    sepp_amort_annual = round(sepp_amort_annual, 2)
    sepp_annuit_annual = round(sepp_annuit_annual, 2)
    sepp_lock_years = round(sepp_lock_years, 1)

    fpl_100 = calculate_fpl(household_size, state)
    medicaid_floor_ratio = (
        MEDICAID_FPL_NON_EXPANSION if state in MEDICAID_NON_EXPANSION_STATES else MEDICAID_FPL_EXPANSION
    )
    medicaid_floor_dollars = fpl_100 * medicaid_floor_ratio
    aca_400_cliff_dollars = fpl_100 * 4.0

    decum_payload = decumulation
    if decum_payload is None:
        base_core_spend = float(cash_flow.get("core_annual_spend", normalized_spend))
        raw_do_conv = profile.get(DecumulationKeys.DO_CONVERSIONS)
        eff_do_conv = True if raw_do_conv is None else bool(raw_do_conv)
        decum_payload = simulate_retirement_decumulation(
            profile=profile,
            buckets=buckets,
            base_annual_spend=base_core_spend,
            capex_schedule=list(capex_schedule) if capex_schedule else [],
            real_return=eff_ret_real,
            volatility=eff_ret_vol,
            enable_roth_conversions=eff_do_conv,
            mc_runs=eff_mc_runs,
            working_real_return=eff_accum_real,
            working_volatility=eff_accum_vol,
            retirement_allocation=(retirement_basis_badge or {}).get("allocation"),
            working_allocation=(accumulation_basis_badge or {}).get("allocation"),
            db_path=db_path,
            cash_flow=cash_flow,
        )

    ret_yr1 = decum_payload.get(DecumulationKeys.RETIREMENT_YEAR_1) or (
        decum_payload[DecumulationKeys.TRAJECTORY][0]
        if decum_payload.get(DecumulationKeys.TRAJECTORY)
        else None
    )
    yr1_conv = round(float(ret_yr1[DecumulationKeys.ACTUAL_CONVERSION]), 2) if ret_yr1 else 0.0
    yr1_magi = round(float(ret_yr1[DecumulationKeys.MAGI]), 2) if ret_yr1 else 0.0
    # §36B ACA MAGI (100% of Social Security) is the cliff coordinate; `magi` flips to the
    # Medicare/IRMAA basis once the primary is 65+, which misstates headroom for mixed-age couples.
    yr1_aca_magi = round(float(ret_yr1[DecumulationKeys.ACA_MAGI]), 2) if ret_yr1 else 0.0
    yr1_marg_pct = round(float(ret_yr1[DecumulationKeys.MARGINAL_RATE]) * 100.0, 1) if ret_yr1 else 0.0
    yr1_year = int(ret_yr1[DecumulationKeys.YEAR]) if ret_yr1 else current_year

    if ret_yr1 is not None:
        yr1_age = int(ret_yr1.get(DecumulationKeys.AGE, age))
        yr1_spouse_age = ret_yr1.get(DecumulationKeys.SPOUSE_AGE, spouse_age)
        yr1_seniors = (1 if yr1_age >= SENIOR_AGE else 0) + (
            1 if (is_mfj and yr1_spouse_age is not None and int(yr1_spouse_age) >= SENIOR_AGE) else 0
        )
        num_aca_yr1 = max(0, household_size - yr1_seniors)
        aca_market_prem_yr1 = ctx.per_person_aca_premium * num_aca_yr1
        if DecumulationKeys.ACA_SUBSIDY in ret_yr1:
            aca_sub = max(0.0, float(ret_yr1[DecumulationKeys.ACA_SUBSIDY]))
            aca_oop = max(0.0, aca_market_prem_yr1 - aca_sub)
        elif filing_status == FILING_STATUS_MARRIED_SEP or num_aca_yr1 <= 0 or aca_market_prem_yr1 <= 0.0:
            aca_sub, aca_oop = 0.0, aca_market_prem_yr1
        else:
            aca_sub, aca_oop = calculate_aca_subsidy(
                magi=yr1_aca_magi,
                household_size=household_size,
                state=state,
                market_premium=aca_market_prem_yr1,
            )
    else:
        est_current_magi = ctx.prior_2yr_magi
        if filing_status == FILING_STATUS_MARRIED_SEP:
            aca_sub, aca_oop = 0.0, ctx.aca_benchmark_premium
        else:
            aca_sub, aca_oop = calculate_aca_subsidy(
                magi=est_current_magi,
                household_size=household_size,
                state=state,
                market_premium=ctx.aca_benchmark_premium,
            )
    yr1_conv_ytd = (
        round(p1_roth_conv_ytd + p2_roth_conv_ytd, 2) if yr1_year == current_year else 0.0
    )
    if personal_trad_total <= 0.0 and yr1_conv_ytd <= 0.0:
        corridor_reason = "No Traditional IRA/401(k) balance available to convert"
    elif yr1_conv > 0.0:
        corridor_reason = (
            f"Multi-year tax & healthcare plan ({yr1_year} MAGI ${yr1_magi:,.0f}, {yr1_marg_pct:.0f}% marginal rate)"
        )
    elif yr1_conv_ytd > 0.0:
        corridor_reason = (
            f"Multi-year tax & healthcare plan holds additional {yr1_year} conversion at $0 after ${yr1_conv_ytd:,.0f} YTD (MAGI ${yr1_magi:,.0f})"
        )
    else:
        corridor_reason = (
            f"Multi-year tax & healthcare plan holds {yr1_year} conversion at $0 (MAGI ${yr1_magi:,.0f})"
        )

    roth_window = {
        "recommended_annual_conversion": yr1_conv,
        "converted_ytd": yr1_conv_ytd,
        "total_annual_conversion_with_ytd": round(yr1_conv + yr1_conv_ytd, 2),
        "planned_year": yr1_year,
        "planned_magi": yr1_magi,
        "planned_aca_magi": yr1_aca_magi,
        "aca_cliff_headroom": round(aca_400_cliff_dollars - yr1_aca_magi, 2),
        "marginal_rate_pct": yr1_marg_pct,
        "aca_400_fpl_ceiling_magi": round(aca_400_cliff_dollars, 2),
        "limiting_corridor_reason": corridor_reason,
    }
    live_swr_pct = (fi_permanent_spend / total_nw) * 100.0 if total_nw > 0 else 0.0

    # Stage 3 Interactive Calculator: Rule 72(t) SEPP Matrix (IRS Notice 2022-6, strictly per-owner) + Early-Retirement SWR Matrix
    p1_name_sepp = str(profile.get(DecumulationKeys.PERSON_1_NAME) or "Person 1").strip() or "Person 1"
    p2_name_sepp = (
        (str(profile.get(DecumulationKeys.PERSON_2_NAME) or "Person 2").strip() or "Person 2")
        if has_partner
        else "Person 2"
    )
    sub60_owners: List[Tuple[str, str, int, float]] = [
        (ow_k, ow_n, max(18, int(oa)), float(ob))
        for ow_k, ow_n, oa, ob in (
            [(ACCOUNT_OWNER_PERSON_1, p1_name_sepp, age, p1_sepp_bal)]
            + (
                [(ACCOUNT_OWNER_PERSON_2, p2_name_sepp, spouse_age, p2_sepp_bal)]
                if (has_partner and spouse_age is not None)
                else []
            )
        )
        if oa < 60 and ob > 0.0
    ]
    if sub60_owners:
        sepp_eval_age = min(oa for _, _, oa, _ in sub60_owners)
        sepp_eval_bal = sum(ob for _, _, _, ob in sub60_owners)
        sepp_is_preview = False
    else:
        sepp_eval_age = age if age < 60 else 55
        sepp_is_preview = age >= 60 and (spouse_age is None or spouse_age >= 60)
        sepp_eval_bal = personal_trad_total

    def _serialize_single_sepp_entry(
        sched: Dict[str, Any],
        s_table: str,
        s_rate: float,
    ) -> Dict[str, Any]:
        m_rmd = sched["methods"]["rmd"]
        m_amort = sched["methods"]["fixed_amortization"]
        m_annuit = sched["methods"]["fixed_annuitization"]
        split_m = (sched.get("ira_split_sizing") or {}).get("by_method") or {}
        return {
            "table_name": s_table,
            "table_label": sched["table_label"],
            "interest_rate_pct": round(s_rate * 100.0, 1),
            "life_expectancy_factor": round(float(sched["life_expectancy_factor"]), 2),
            "lock_in_years": round(float(sched["lock_in_requirements"]["required_duration_years"]), 1),
            "lock_in_end_age": round(float(sched["lock_in_requirements"]["lock_in_end_age"]), 1),
            "max_annual_payout": round(float(sched["max_annual_payout"]), 2),
            "methods": [
                {
                    "id": "rmd",
                    "name": "RMD Method (Recalculating)",
                    "annual_payout": round(float(m_rmd["annual_distribution"]), 2),
                    "monthly_payout": round(float(m_rmd["monthly_distribution"]), 2),
                    "required_split_balance": round(
                        float((split_m.get("rmd") or {}).get("required_split_balance", 0.0)), 2
                    ),
                    "is_highest": bool(m_rmd["is_highest"]),
                },
                {
                    "id": "fixed_amortization",
                    "name": "Fixed Amortization",
                    "annual_payout": round(float(m_amort["annual_distribution"]), 2),
                    "monthly_payout": round(float(m_amort["monthly_distribution"]), 2),
                    "required_split_balance": round(
                        float((split_m.get("fixed_amortization") or {}).get("required_split_balance", 0.0)), 2
                    ),
                    "is_highest": bool(m_amort["is_highest"]),
                },
                {
                    "id": "fixed_annuitization",
                    "name": "Fixed Annuitization",
                    "annual_payout": round(float(m_annuit["annual_distribution"]), 2),
                    "monthly_payout": round(float(m_annuit["monthly_distribution"]), 2),
                    "required_split_balance": round(
                        float((split_m.get("fixed_annuitization") or {}).get("required_split_balance", 0.0)), 2
                    ),
                    "is_highest": bool(m_annuit["is_highest"]),
                },
            ],
        }

    sepp_is_unfunded = sepp_eval_bal <= 0.0
    sepp_matrix_by_key: Dict[str, Dict[str, Any]] = {}
    sepp_by_owner: List[Dict[str, Any]] = []
    sepp_rates = (0.02, 0.03, 0.04, 0.05)
    sepp_tables = ("single_life", "uniform_lifetime")
    if not sepp_is_unfunded:
        if sub60_owners:
            owner_scheds: List[Tuple[str, str, int, float, Dict[str, Dict[str, Any]]]] = []
            for ow_k, ow_n, oa, ob in sub60_owners:
                ow_entries: Dict[str, Dict[str, Any]] = {}
                for s_table in sepp_tables:
                    for s_rate in sepp_rates:
                        rate_key = f"{int(round(s_rate * 100))}pct"
                        k_str = f"{s_table}:{rate_key}"
                        sched = calculate_sepp_schedule(
                            balance=ob,
                            age=oa,
                            interest_rate=s_rate,
                            table_name=s_table,
                            target_annual_distribution=sepp_target if sepp_target > 0.0 else None,
                        )
                        ow_entries[k_str] = _serialize_single_sepp_entry(sched, s_table, s_rate)
                owner_scheds.append((ow_k, ow_n, oa, ob, ow_entries))
                sepp_by_owner.append(
                    {
                        "owner": ow_k,
                        "name": ow_n,
                        "age": int(oa),
                        "balance": round(ob, 2),
                        "by_key": ow_entries,
                    }
                )

            method_defs = (
                ("rmd", "RMD Method (Recalculating)"),
                ("fixed_amortization", "Fixed Amortization"),
                ("fixed_annuitization", "Fixed Annuitization"),
            )
            youngest_entries = min(owner_scheds, key=lambda item: item[2])[4]
            for s_table in sepp_tables:
                for s_rate in sepp_rates:
                    rate_key = f"{int(round(s_rate * 100))}pct"
                    k_str = f"{s_table}:{rate_key}"
                    if len(owner_scheds) == 1:
                        sepp_matrix_by_key[k_str] = dict(owner_scheds[0][4][k_str])
                        continue
                    method_sums: Dict[str, Tuple[float, float]] = {}
                    for m_id, _ in method_defs:
                        ann_sum = sum(
                            next(
                                float(m["annual_payout"])
                                for m in ow_e[k_str]["methods"]
                                if m["id"] == m_id
                            )
                            for _, _, _, _, ow_e in owner_scheds
                        )
                        mon_sum = sum(
                            next(
                                float(m["monthly_payout"])
                                for m in ow_e[k_str]["methods"]
                                if m["id"] == m_id
                            )
                            for _, _, _, _, ow_e in owner_scheds
                        )
                        method_sums[m_id] = (ann_sum, mon_sum)
                    max_ann_sum = max(v[0] for v in method_sums.values())
                    methods_combined: List[Dict[str, Any]] = []
                    for m_id, m_label in method_defs:
                        ann_sum, mon_sum = method_sums[m_id]
                        eff_rate = (ann_sum / sepp_eval_bal) if sepp_eval_bal > 0.0 else 0.0
                        req_split = (
                            min(sepp_eval_bal, sepp_target / eff_rate)
                            if (sepp_target > 0.0 and eff_rate > 0.0)
                            else 0.0
                        )
                        methods_combined.append(
                            {
                                "id": m_id,
                                "name": m_label,
                                "annual_payout": round(ann_sum, 2),
                                "monthly_payout": round(mon_sum, 2),
                                "required_split_balance": round(req_split, 2),
                                "is_highest": ann_sum >= (max_ann_sum - 1e-9),
                            }
                        )
                    ref_entry = youngest_entries[k_str]
                    sepp_matrix_by_key[k_str] = {
                        "table_name": s_table,
                        "table_label": ref_entry["table_label"],
                        "interest_rate_pct": round(s_rate * 100.0, 1),
                        "life_expectancy_factor": ref_entry["life_expectancy_factor"],
                        "lock_in_years": max(
                            float(ow_e[k_str]["lock_in_years"]) for _, _, _, _, ow_e in owner_scheds
                        ),
                        "lock_in_end_age": max(
                            float(ow_e[k_str]["lock_in_end_age"]) for _, _, _, _, ow_e in owner_scheds
                        ),
                        "max_annual_payout": round(
                            sum(float(ow_e[k_str]["max_annual_payout"]) for _, _, _, _, ow_e in owner_scheds),
                            2,
                        ),
                        "methods": methods_combined,
                    }
        else:
            for s_table in sepp_tables:
                for s_rate in sepp_rates:
                    sched = calculate_sepp_schedule(
                        balance=sepp_eval_bal,
                        age=sepp_eval_age,
                        interest_rate=s_rate,
                        table_name=s_table,
                        target_annual_distribution=sepp_target if sepp_target > 0.0 else None,
                    )
                    rate_key = f"{int(round(s_rate * 100))}pct"
                    sepp_matrix_by_key[f"{s_table}:{rate_key}"] = _serialize_single_sepp_entry(
                        sched, s_table, s_rate
                    )

    raw_early_ret_swr = _cached_early_retirement_swr_matrix(
        initial_balance=round(max(0.0, total_nw), 2),
        real_return=round(eff_ret_real, 8),
        volatility=round(eff_ret_vol, 8),
        mc_runs=eff_mc_runs,
        spending_policy=ctx.spending_policy,
        swr_adjustment=round(ctx.swr_adjustment, 4),
        change_cap_upper=round(ctx.change_cap_upper, 4),
        change_cap_lower=round(ctx.change_cap_lower, 4),
        withdrawal_floor=round(ctx.withdrawal_floor, 4),
    )
    early_ret_swr_matrix = {
        **raw_early_ret_swr,
        **ret_provenance,
    }

    rem_p2 = (
        ((ctx.spouse_plan_end_age or plan_end_age) - spouse_age)
        if (has_partner and spouse_age is not None)
        else 0
    )
    horizon_rem = max(1, plan_end_age - age, rem_p2)
    ret_eval_swr_pct = live_swr_pct if total_nw > 0.0 else swr_pct
    ret_eval_swr_dec = max(0.0, min(0.95, ret_eval_swr_pct / 100.0))
    ret_inflows = _build_scheduled_retirement_inflows(
        ctx=ctx,
        profile=profile,
        start_age_p1=age,
        start_age_p2=spouse_age,
        horizon_years=horizon_rem,
    )
    ret_iso_unfunded = total_nw <= 0.0
    if ret_iso_unfunded:
        ret_iso = {
            "zero_vol_floor": 0.0,
            "required_hurdle": 0.0,
            "volatility_tax": 0.0,
            "survival_cushion": 0.0,
        }
    else:
        ret_eval_init_bal = total_nw
        ret_eval_wd = ret_eval_init_bal * ret_eval_swr_dec
        ret_iso = calculate_portfolio_iso_survival_metrics(
            real_cagr=eff_ret_real * 100.0,
            real_vol=eff_ret_vol * 100.0,
            target_survival_rate=95.0,
            swr=ret_eval_swr_dec,
            horizon_years=horizon_rem,
            initial_balance=ret_eval_init_bal,
            annual_withdrawal=ret_eval_wd,
            guaranteed_inflows=ret_inflows,
            spending_policy=ctx.spending_policy,
            swr_adjustment=ctx.swr_adjustment,
            change_cap_upper=ctx.change_cap_upper,
            change_cap_lower=ctx.change_cap_lower,
            withdrawal_floor=ctx.withdrawal_floor,
        )
    ret_iso_fields = {
        "iso_is_unfunded": ret_iso_unfunded,
        "evaluated_initial_balance": round(total_nw, 2),
        "evaluated_basis_type": "current_liquid",
        "zero_vol_breakeven_return_pct": ret_iso["zero_vol_floor"],
        "required_95_hurdle_pct": ret_iso["required_hurdle"],
        "volatility_surcharge_pct": ret_iso["volatility_tax"],
        "survival_cushion_pct": ret_iso["survival_cushion"],
        "evaluated_swr_pct": round(ret_eval_swr_dec * 100.0, 2),
        "evaluated_horizon_years": int(horizon_rem),
        "evaluated_spending_policy": ctx.spending_policy,
        "evaluated_withdrawal_floor_pct": round(ctx.withdrawal_floor, 1),
        "scheduled_peak_inflow_annual": round(max(ret_inflows, default=0.0), 2),
    }

    stage_3_data = {
        "under_59_half": (age < 60) or (spouse_age is not None and spouse_age < 60),
        "sepp_max_annual_penalty_free": sepp_max_annual,
        "sepp_fixed_amortization_annual": sepp_amort_annual,
        "sepp_fixed_annuitization_annual": sepp_annuit_annual,
        "sepp_lock_in_years": sepp_lock_years,
        "sepp_matrix": {
            "is_unfunded": sepp_is_unfunded,
            "eval_age": sepp_eval_age,
            "eval_balance": round(sepp_eval_bal, 2),
            "target_annual_distribution": round(sepp_target, 2),
            "is_preview_age": sepp_is_preview,
            "by_owner": sepp_by_owner,
            "by_key": sepp_matrix_by_key,
        },
        "early_retirement_swr_matrix": early_ret_swr_matrix,
        "aca_medicaid_floor_magi": round(medicaid_floor_dollars, 2),
        "aca_400_fpl_cliff_magi": round(aca_400_cliff_dollars, 2),
        "aca_estimated_annual_subsidy": round(aca_sub, 2),
        "aca_estimated_net_premium": round(aca_oop, 2),
        "bellman_roth_conversion_window": roth_window,
        "live_swr_pct": round(live_swr_pct, 2),
        "guardrail_upper_spend": round(
            total_nw * (swr_dec * (1.0 + (ctx.change_cap_upper / 100.0))), 2
        ),
        "guardrail_lower_spend": round(
            total_nw * (swr_dec * (1.0 - (ctx.change_cap_lower / 100.0))), 2
        ),
        **ret_iso_fields,
    }

    lookback_magi = ctx.prior_2yr_magi
    num_seniors = (1 if age >= 65 else 0) + (
        1 if (has_partner and spouse_age is not None and spouse_age >= 65) else 0
    )
    if num_seniors == 0:
        spouse_age_at_p1_65 = (65 + (spouse_age - age)) if (has_partner and spouse_age is not None) else 0
        eff_seniors = 1 + (
            1 if (has_partner and spouse_age is not None and spouse_age_at_p1_65 >= 65) else 0
        )
    else:
        eff_seniors = num_seniors
    irmaa_surcharge, irmaa_tier = get_irmaa_tier_cost(lookback_magi, filing_status, eff_seniors)
    irmaa_cliff_info = get_next_irmaa_cliff_distance(lookback_magi, filing_status)
    rmd_start_age = get_rmd_start_age(birth_year)
    years_until_rmd = max(0, rmd_start_age - age)
    if has_partner and spouse_age is not None and spouse_birth_year is not None:
        years_until_rmd = min(
            years_until_rmd,
            max(0, get_rmd_start_age(spouse_birth_year) - spouse_age),
        )

    ss_1_fra_raw = max(0.0, float(profile[DecumulationKeys.SS_ANNUAL_FRA]))
    ss_2_fra_raw = (
        max(0.0, float(profile[DecumulationKeys.SPOUSE_SS_ANNUAL_FRA])) if has_partner else 0.0
    )
    ss_fra = ss_1_fra_raw + ss_2_fra_raw

    # Stage 4 Interactive Calculator: Two-Person Social Security Claiming Age Table (Ages 62-70 with §202 Spousal Top-Up, COLA & Tax Impacts)
    ss_is_unconfigured = ss_fra <= 0.0
    eval_pia_1 = 0.0 if ss_is_unconfigured else ss_1_fra_raw
    eval_pia_2 = 0.0 if ss_is_unconfigured else ss_2_fra_raw
    configured_ss_claim_age = int(profile.get(DecumulationKeys.SS_CLAIM_AGE) or 67)
    configured_sp_ss_claim_age = (
        min(70, max(62, int(profile.get(DecumulationKeys.SPOUSE_SS_CLAIM_AGE) or 67)))
        if (has_partner and spouse_age is not None)
        else 67
    )
    inf_rate_ss = eff_inf_rate

    def _household_ss_at_primary_row_age(c_age: int) -> float:
        if ss_is_unconfigured:
            return 0.0
        own_1 = adjust_ss_benefit_for_claim_age(eval_pia_1 / 12.0, claim_age=c_age) * 12.0
        has_sp_ss = bool(has_partner and spouse_age is not None)
        own_2 = (
            adjust_ss_benefit_for_claim_age(eval_pia_2 / 12.0, claim_age=configured_sp_ss_claim_age)
            * 12.0
            if has_sp_ss
            else 0.0
        )
        eval_age_1 = max(c_age, configured_sp_ss_claim_age - (spouse_age - age)) if has_sp_ss else c_age
        ss_tot, _ = evaluate_household_ss_and_pension_at_age(
            eval_age_1,
            has_partner=has_sp_ss,
            spouse_age_diff=(spouse_age - age) if has_sp_ss else 0,
            ss_benefit=own_1,
            ss_start_age=c_age,
            spouse_ss_benefit=own_2,
            spouse_ss_start_age=configured_sp_ss_claim_age,
            ss_pia_1=eval_pia_1,
            ss_pia_2=eval_pia_2,
        )
        return ss_tot

    ss_at_62 = 0.0 if ss_is_unconfigured else _household_ss_at_primary_row_age(62)
    ss_at_67 = 0.0 if ss_is_unconfigured else _household_ss_at_primary_row_age(67)
    ss_at_70 = 0.0 if ss_is_unconfigured else _household_ss_at_primary_row_age(70)
    ss_eval_fra = ss_at_67
    fi_ss, _ = resolve_fixed_income_assumptions_from_profile(
        {**profile, DecumulationKeys.INFLATION_RATE: inf_rate_ss},
        db_path=db_path,
    )
    x_ss_bal = max(0.0, taxable_bal) + max(0.0, cash_bal)
    if x_ss_bal > 0.0:
        if DecumulationKeys.BUCKET_ALLOCATIONS in buckets:
            tax_alloc_ss = buckets[DecumulationKeys.BUCKET_ALLOCATIONS].get(
                DecumulationKeys.TAXABLE, {}
            )
            b_sh_ss = min(
                1.0, max(0.0, float(tax_alloc_ss.get(DecumulationKeys.BOND_PCT, 0.0)) / 100.0)
            )
            c_sh_ss = min(
                1.0, max(0.0, float(tax_alloc_ss.get(DecumulationKeys.CASH_PCT, 0.0)) / 100.0)
            )
            eff_b_sh_ss = min(1.0, max(0.0, (max(0.0, taxable_bal) * b_sh_ss) / x_ss_bal))
            eff_c_sh_ss = min(
                1.0,
                max(0.0, (max(0.0, taxable_bal) * c_sh_ss + max(0.0, cash_bal)) / x_ss_bal),
            )
        else:
            eff_b_sh_ss = min(
                1.0, max(0.0, float(overall_alloc.get(DecumulationKeys.BOND_PCT, 0.0)) / 100.0)
            )
            eff_c_sh_ss = min(
                1.0, max(0.0, float(overall_alloc.get(DecumulationKeys.CASH_PCT, 0.0)) / 100.0)
            )
        fi_interest_ss = x_ss_bal * fi_ss.taxable_interest_yield_rate(eff_b_sh_ss, eff_c_sh_ss)
    else:
        fi_interest_ss = 0.0

    pen_1_ss = max(0.0, float(profile.get(DecumulationKeys.PENSION_ANNUAL) or 0.0))
    raw_pen_start_1 = profile.get(DecumulationKeys.PENSION_START_AGE)
    pen_start_1_ss = int(ret_age if raw_pen_start_1 is None else raw_pen_start_1)
    raw_pen_end_1 = profile.get(DecumulationKeys.PENSION_END_AGE)
    pen_end_1_ss = int(120 if raw_pen_end_1 is None else raw_pen_end_1)
    pen_cola_1_ss = bool(profile.get(DecumulationKeys.PENSION_HAS_COLA, False))

    pen_2_ss = (
        max(0.0, float(profile.get(DecumulationKeys.SPOUSE_PENSION_ANNUAL) or 0.0))
        if has_partner
        else 0.0
    )
    raw_pen_start_2 = profile.get(DecumulationKeys.SPOUSE_PENSION_START_AGE)
    pen_start_2_ss = (
        int((spouse_ret_age or ret_age) if raw_pen_start_2 is None else raw_pen_start_2)
        if has_partner
        else 999
    )
    raw_pen_end_2 = profile.get(DecumulationKeys.SPOUSE_PENSION_END_AGE)
    pen_end_2_ss = int(120 if raw_pen_end_2 is None else raw_pen_end_2) if has_partner else 0
    pen_cola_2_ss = (
        bool(profile.get(DecumulationKeys.SPOUSE_PENSION_HAS_COLA, False))
        if has_partner
        else False
    )
    rmd_start_2_ss = (
        get_rmd_start_age(spouse_birth_year)
        if (has_partner and spouse_birth_year is not None)
        else 999
    )

    def _ss_non_ss_ordinary_at_claim_age(c_age: int, sp_claim_age: int) -> float:
        has_sp_pen = bool(has_partner and spouse_age is not None)
        _, pen_c = evaluate_household_ss_and_pension_at_age(
            c_age,
            has_partner=has_sp_pen,
            spouse_age_diff=(sp_claim_age - c_age) if has_sp_pen else 0,
            pension_income=pen_1_ss,
            pension_start_age=pen_start_1_ss,
            pension_end_age=pen_end_1_ss,
            pension_1_has_cola=pen_cola_1_ss,
            pension_anchor_age=age,
            spouse_pension_income=pen_2_ss,
            spouse_pension_start_age=pen_start_2_ss,
            spouse_pension_end_age=pen_end_2_ss,
            pension_2_has_cola=pen_cola_2_ss,
            spouse_pension_anchor_age=spouse_age,
            inflation_rate=inf_rate_ss,
        )
        # Intentional simplification (<1% impact): Stage 4 Social Security claiming comparison
        # estimates an already-73+ spouse's baseline RMD from static current Traditional balance
        # ($0 when both <= 72; < 0.5% marginal SS tax approximation otherwise).
        rmd_c = 0.0
        if c_age >= rmd_start_age and p1_trad_bal > 0.0:
            f1_c = get_rmd_factor(min(120, max(72, c_age)))
            if f1_c > 0.0:
                rmd_c += max(0.0, p1_trad_bal) / f1_c
        if (
            has_partner
            and spouse_age is not None
            and spouse_birth_year is not None
            and sp_claim_age >= rmd_start_2_ss
            and p2_trad_bal > 0.0
        ):
            f2_c = get_rmd_factor(min(120, max(72, sp_claim_age)))
            if f2_c > 0.0:
                rmd_c += max(0.0, p2_trad_bal) / f2_c
        return pen_c + rmd_c

    cfg_claim_clamped = min(70, max(62, configured_ss_claim_age))
    cfg_sp_claim_age = (
        cfg_claim_clamped + (spouse_age - age)
        if (has_partner and spouse_age is not None)
        else 0
    )
    other_ord_income = (
        _ss_non_ss_ordinary_at_claim_age(cfg_claim_clamped, cfg_sp_claim_age) + fi_interest_ss
    )

    def _build_ss_claim_rows(cola_rate: float) -> List[Dict[str, Any]]:
        age_rows: List[Dict[str, Any]] = []
        for c_age in range(62, 71):
            spouse_age_at_claim = (
                c_age + (spouse_age - age)
                if (has_partner and spouse_age is not None)
                else 0
            )
            num_seniors_c = (1 if c_age >= SENIOR_AGE else 0) + (
                1
                if (
                    is_mfj
                    and has_partner
                    and spouse_age is not None
                    and spouse_age_at_claim >= SENIOR_AGE
                )
                else 0
            )
            yrs_until_claim = max(0, c_age - age)
            claim_scale = math.pow(1.0 + cola_rate, yrs_until_claim)
            claim_tax_year = current_year + yrs_until_claim
            ord_inc_c = _ss_non_ss_ordinary_at_claim_age(c_age, spouse_age_at_claim)
            other_inc_c = ord_inc_c + fi_interest_ss
            real_annual = _household_ss_at_primary_row_age(c_age)
            pct_of_fra = (real_annual / ss_eval_fra) * 100.0 if ss_eval_fra > 0.0 else 0.0
            starting_annual = real_annual * claim_scale
            yrs_to_75 = max(0, 75 - age)
            benefit_at_75 = real_annual * math.pow(1.0 + cola_rate, yrs_to_75)
            yrs_to_85 = max(0, 85 - c_age + 1)
            cum_by_85 = sum(
                starting_annual * math.pow(1.0 + cola_rate, y_off) for y_off in range(yrs_to_85)
            )
            taxable_ss_amt = calculate_taxable_ss(
                other_income=other_inc_c,
                ss_benefit=real_annual,
                filing_status=filing_status,
                tax_year=claim_tax_year,
                inflation_rate=inf_rate_ss,
            )
            taxable_ss_pct = (taxable_ss_amt / real_annual) * 100.0 if real_annual > 0.0 else 0.0
            base_fed_c, _ = calculate_federal_tax(
                ordinary_income=ord_inc_c,
                taxable_interest=fi_interest_ss,
                ss_benefit=0.0,
                filing_status=filing_status,
                num_seniors=num_seniors_c,
                tax_year=claim_tax_year,
                inflation_rate=inf_rate_ss,
            )
            max_owner_c = max(c_age, spouse_age_at_claim) if (has_partner and spouse_age is not None) else c_age
            base_state_c = calculate_state_tax(
                ordinary_income=ord_inc_c,
                taxable_interest=fi_interest_ss,
                state_tax_rate=ctx.state_tax_rate,
                state=state,
                ss_benefit=0.0,
                filing_status=filing_status,
                num_seniors=num_seniors_c,
                age=c_age,
                tax_year=claim_tax_year,
                inflation_rate=inf_rate_ss,
                exempt_retirement_ordinary_income=ord_inc_c,
                max_owner_age=max_owner_c,
                local_tax_rate=ctx.local_tax_rate,
                future_state=ctx.future_state,
                future_state_year=ctx.future_state_year,
            )
            fed_with_ss, _ = calculate_federal_tax(
                ordinary_income=ord_inc_c,
                taxable_interest=fi_interest_ss,
                ss_benefit=real_annual,
                filing_status=filing_status,
                num_seniors=num_seniors_c,
                tax_year=claim_tax_year,
                inflation_rate=inf_rate_ss,
            )
            state_with_ss = calculate_state_tax(
                ordinary_income=ord_inc_c,
                taxable_interest=fi_interest_ss,
                state_tax_rate=ctx.state_tax_rate,
                state=state,
                ss_benefit=real_annual,
                filing_status=filing_status,
                num_seniors=num_seniors_c,
                age=c_age,
                tax_year=claim_tax_year,
                inflation_rate=inf_rate_ss,
                exempt_retirement_ordinary_income=ord_inc_c,
                max_owner_age=max_owner_c,
                local_tax_rate=ctx.local_tax_rate,
                future_state=ctx.future_state,
                future_state_year=ctx.future_state_year,
            )
            added_tax_real = max(0.0, (fed_with_ss - base_fed_c) + (state_with_ss - base_state_c))
            added_tax = added_tax_real * claim_scale
            net_after_tax = max(0.0, starting_annual - added_tax)
            age_rows.append(
                {
                    "claim_age": c_age,
                    "spouse_age": spouse_age_at_claim if (has_partner and spouse_age is not None) else None,
                    "pct_of_fra": round(pct_of_fra, 1),
                    "starting_annual_benefit": round(starting_annual, 2),
                    "monthly_benefit": round(starting_annual / 12.0, 2),
                    "benefit_at_75_with_cola": round(benefit_at_75, 2),
                    "cumulative_gross_by_85": round(cum_by_85, 2),
                    "taxable_ss_pct": round(taxable_ss_pct, 1),
                    "estimated_annual_tax": round(added_tax, 2),
                    "net_after_tax_annual": round(net_after_tax, 2),
                    "is_configured": c_age == configured_ss_claim_age,
                    "is_fra": c_age == 67,
                }
            )
        return age_rows

    ss_real_rows = _build_ss_claim_rows(0.0)
    ss_nominal_rows = (
        [dict(r) for r in ss_real_rows] if inf_rate_ss == 0.0 else _build_ss_claim_rows(inf_rate_ss)
    )

    ss_at_configured = (
        0.0 if ss_is_unconfigured else _household_ss_at_primary_row_age(cfg_claim_clamped)
    )
    nom_scale_62 = math.pow(1.0 + inf_rate_ss, max(0, 62 - age))
    nom_scale_67 = math.pow(1.0 + inf_rate_ss, max(0, 67 - age))
    nom_scale_70 = math.pow(1.0 + inf_rate_ss, max(0, 70 - age))
    nom_scale_cfg = math.pow(1.0 + inf_rate_ss, max(0, cfg_claim_clamped - age))

    stage_4_data = {
        "lookback_2yr_magi": round(lookback_magi, 2),
        "current_irmaa_tier": irmaa_tier,
        "annual_irmaa_surcharge": round(irmaa_surcharge, 2),
        "next_irmaa_cliff": irmaa_cliff_info,
        "rmd_start_age": rmd_start_age,
        "pre_rmd_conversion_runway_years": years_until_rmd,
        "recommended_pre_rmd_conversion": roth_window["recommended_annual_conversion"],
        "social_security_claim_comparison": {
            "age_62_annual": round(ss_at_62, 2),
            "fra_67_annual": round(ss_at_67, 2),
            "age_70_max_drc_annual": round(ss_at_70, 2),
            "delay_67_to_70_bridge_total": round(ss_at_67 * 3.0, 2),
            "permanent_annual_gain_at_70_vs_62": round(ss_at_70 - ss_at_62, 2),
            "combined_annual_at_configured_ages": round(ss_at_configured, 2),
            "nominal_age_62_annual": round(ss_at_62 * nom_scale_62, 2),
            "nominal_fra_67_annual": round(ss_at_67 * nom_scale_67, 2),
            "nominal_age_70_max_drc_annual": round(ss_at_70 * nom_scale_70, 2),
            "nominal_combined_annual_at_configured_ages": round(ss_at_configured * nom_scale_cfg, 2),
        },
        "ss_claim_matrix": {
            "configured_claim_age": configured_ss_claim_age,
            "configured_spouse_claim_age": (
                configured_sp_ss_claim_age if (has_partner and spouse_age is not None) else None
            ),
            "summary_by_mode": {
                "real": {
                    "eval_fra_annual": round(ss_eval_fra, 2),
                    "other_income_assumed": round(other_ord_income, 2),
                    "combined_annual_at_configured_ages": round(ss_at_configured, 2),
                    "age_62_annual": round(ss_at_62, 2),
                    "fra_67_annual": round(ss_at_67, 2),
                    "age_70_max_drc_annual": round(ss_at_70, 2),
                },
                "nominal": {
                    "eval_fra_annual": round(ss_eval_fra * nom_scale_67, 2),
                    "other_income_assumed": round(other_ord_income * nom_scale_cfg, 2),
                    "combined_annual_at_configured_ages": round(ss_at_configured * nom_scale_cfg, 2),
                    "age_62_annual": round(ss_at_62 * nom_scale_62, 2),
                    "fra_67_annual": round(ss_at_67 * nom_scale_67, 2),
                    "age_70_max_drc_annual": round(ss_at_70 * nom_scale_70, 2),
                },
            },
            "is_unconfigured": ss_is_unconfigured,
            "unconfigured_message": (
                "Enter your estimated Social Security at age 67 in Settings to model claiming ages"
                if ss_is_unconfigured
                else ""
            ),
            "nominal_cola_pct": round(inf_rate_ss * 100.0, 2),
            "by_mode": {
                "real": [dict(r) for r in ss_real_rows],
                "nominal": [dict(r) for r in ss_nominal_rows],
            },
        },
        "live_swr_pct": round(live_swr_pct, 2),
        **ret_iso_fields,
    }

    if has_partner:
        prior_p1_trad = (
            max(0.0, float(buckets[DecumulationKeys.PRIOR_YEAR_END_PERSON_1_TRAD_BAL]))
            if DecumulationKeys.PRIOR_YEAR_END_PERSON_1_TRAD_BAL in buckets
            else p1_trad_bal
        )
        prior_p2_trad = (
            max(0.0, float(buckets[DecumulationKeys.PRIOR_YEAR_END_PERSON_2_TRAD_BAL]))
            if DecumulationKeys.PRIOR_YEAR_END_PERSON_2_TRAD_BAL in buckets
            else p2_trad_bal
        )
    else:
        if DecumulationKeys.PRIOR_YEAR_END_TRAD_BAL in buckets:
            prior_p1_trad = max(0.0, float(buckets[DecumulationKeys.PRIOR_YEAR_END_TRAD_BAL]))
        elif (
            DecumulationKeys.PRIOR_YEAR_END_PERSON_1_TRAD_BAL in buckets
            or DecumulationKeys.PRIOR_YEAR_END_PERSON_2_TRAD_BAL in buckets
        ):
            prior_p1_trad = max(
                0.0,
                float(buckets.get(DecumulationKeys.PRIOR_YEAR_END_PERSON_1_TRAD_BAL, 0.0) or 0.0),
            ) + max(
                0.0,
                float(buckets.get(DecumulationKeys.PRIOR_YEAR_END_PERSON_2_TRAD_BAL, 0.0) or 0.0),
            )
        else:
            prior_p1_trad = p1_trad_bal
        prior_p2_trad = 0.0

    raw_prior_emp_1 = max(
        0.0,
        float(
            buckets.get("prior_year_end_p1_employer_plan_bal", ctx.employer_plan_bal)
            if buckets.get("prior_year_end_p1_employer_plan_bal") is not None
            else ctx.employer_plan_bal
        ),
    )
    raw_prior_emp_2 = max(
        0.0,
        float(
            buckets.get("prior_year_end_p2_employer_plan_bal", ctx.spouse_employer_plan_bal)
            if buckets.get("prior_year_end_p2_employer_plan_bal") is not None
            else (
                ctx.spouse_employer_plan_bal
                if has_partner
                else float(buckets.get("derived_p2_employer_plan_bal", 0.0) or 0.0)
            )
        ),
    )
    yr0_emp_1 = raw_prior_emp_1 + (0.0 if has_partner else raw_prior_emp_2)
    yr0_emp_2 = raw_prior_emp_2 if has_partner else 0.0
    rmd_base_1 = max(0.0, prior_p1_trad - (yr0_emp_1 if not p1_eff_retired else 0.0))
    rmd_base_2 = max(0.0, prior_p2_trad - (yr0_emp_2 if not p2_eff_retired else 0.0))
    emp_rmd_base_1 = min(rmd_base_1, yr0_emp_1) if p1_eff_retired else 0.0
    emp_rmd_base_2 = min(rmd_base_2, yr0_emp_2) if p2_eff_retired else 0.0

    eval_rmd_age_1 = max(rmd_start_age, age)
    rmd_factor_1 = get_rmd_factor(eval_rmd_age_1)
    spouse_rmd_applicable = bool(
        has_partner
        and spouse_age is not None
        and spouse_birth_year is not None
        and spouse_age >= get_rmd_start_age(spouse_birth_year)
    )
    yr0_rmd_prof = TaxPlanningProfile(
        filing_status=(
            FILING_STATUS_MARRIED_JOINT
            if (has_partner and spouse_age is not None)
            else FILING_STATUS_SINGLE
        ),
        household_size=max(2 if (has_partner and spouse_age is not None) else 1, household_size),
        state=state,
        state_tax_rate=min(100.0, max(0.0, ctx.state_tax_rate)),
        spouse_age_diff=(spouse_age - age) if (has_partner and spouse_age is not None) else 0,
        birth_year=birth_year,
        spouse_birth_year=spouse_birth_year if (has_partner and spouse_age is not None) else None,
        primary_end_age=max(120, age),
        spouse_end_age=(
            max(120, spouse_age) if (has_partner and spouse_age is not None) else None
        ),
    )
    _, _, _, req_rmd_1, req_rmd_2, _, _ = compute_personal_qcd_and_rmd_step(
        age=age,
        spouse_age=spouse_age,
        profile=yr0_rmd_prof,
        t_primary_grown=p1_trad_bal,
        t_younger_grown=p2_trad_bal,
        eff_start_prim=prior_p1_trad,
        eff_start_yng=prior_p2_trad,
        planned_qcd_primary=0.0,
        planned_qcd_younger=0.0,
        primary_rmd_base_override=rmd_base_1,
        younger_rmd_base_override=rmd_base_2,
        primary_emp_rmd_base_override=emp_rmd_base_1,
        younger_emp_rmd_base_override=emp_rmd_base_2,
        clamp_to_balance=False,
    )

    # Per-account Beneficiary (Inherited) IRA current-year RMD & optimal draw summary (Stages 1-5)
    ben_schedules_real = decum_payload.get(DecumulationKeys.BENEFICIARY_ACCOUNT_SCHEDULES) or []
    ben_sched_by_aid = {int(s["account_id"]): s for s in ben_schedules_real if isinstance(s, dict)}
    ben_summary_accounts: List[Dict[str, Any]] = []
    ben_rmd_current_year = 0.0
    ben_opt_draw_current_year = 0.0
    ben_ytd_withdrawn_total = 0.0
    ben_ytd_qcd_total = 0.0
    ben_ytd_satisfied_total = 0.0
    ben_total_bal_current = 0.0
    for b_acct in ctx.beneficiary_accounts:
        aid = int(b_acct["account_id"])
        b_owner = str(b_acct.get("owner") or "person_1").strip().lower()
        b_by = (
            int(spouse_birth_year)
            if (b_owner == ACCOUNT_OWNER_PERSON_2 and spouse_birth_year is not None)
            else int(birth_year)
        )
        b_owner_age = current_year - b_by
        b_rule = str(b_acct.get("inherited_rule") or "")
        b_fy = b_acct.get("inherited_final_year")
        b_dy = b_acct.get("inherited_death_year")
        b_recalc = bool(b_acct.get("inherited_recalc_spouse", False))
        b_init_div = b_acct.get("inherited_initial_divisor")
        b_bal = max(0.0, float(b_acct.get("balance", 0.0)))
        b_prior = max(0.0, float(b_acct.get("prior_year_end_bal", b_bal)))
        b_ytd = max(0.0, float(b_acct.get("ytd_rmd_withdrawn", 0.0)))
        b_tax_type = str(b_acct.get("tax_type") or "traditional").strip().lower()
        b_raw_qcd = max(0.0, float(b_acct.get("ytd_qcd_distributed", 0.0)))
        b_elig_qcd = max(
            0.0,
            float(
                b_acct.get(
                    "eligible_ytd_qcd_distributed",
                    b_raw_qcd if (b_tax_type == "traditional" and b_owner_age >= QCD_ELIGIBLE_AGE) else 0.0,
                )
            ),
        )
        b_satisfied = b_ytd + b_elig_qcd
        b_div = calculate_beneficiary_rmd_divisor(
            rule=b_rule,
            tax_year=current_year,
            beneficiary_birth_year=b_by,
            death_year=int(b_dy) if b_dy is not None else None,
            final_year=int(b_fy) if b_fy is not None else None,
            recalc_spouse=b_recalc,
            initial_divisor_override=float(b_init_div) if b_init_div is not None else None,
        )
        is_final_now = bool(b_fy is not None and current_year >= int(b_fy))
        if b_bal <= 1e-9 or b_div is None:
            b_mand_now = 0.0
        elif is_final_now or b_div <= 1.0 + 1e-9:
            b_mand_now = b_bal
        else:
            b_mand_now = min(b_bal, b_prior / b_div)
        sched_match = ben_sched_by_aid.get(aid)
        b_opt_now = (
            float(sched_match.get("current_year_optimal_draw", b_mand_now))
            if sched_match is not None
            else b_mand_now
        )
        b_rem_now = max(0.0, b_mand_now - b_satisfied)
        ben_total_bal_current += b_bal
        ben_rmd_current_year += b_mand_now
        ben_opt_draw_current_year += b_opt_now
        ben_ytd_withdrawn_total += b_ytd
        ben_ytd_qcd_total += b_elig_qcd
        ben_ytd_satisfied_total += b_satisfied
        ben_summary_accounts.append(
            {
                "account_id": aid,
                "name": str(b_acct["name"]),
                "owner": b_owner,
                "tax_type": b_tax_type,
                "rule": b_rule,
                "final_year": int(b_fy) if b_fy is not None else None,
                "death_year": int(b_dy) if b_dy is not None else None,
                "divisor": round(float(b_div), 1) if b_div is not None else None,
                "balance": round(b_bal, 2),
                "prior_year_end_bal": round(b_prior, 2),
                "mandatory_rmd": round(b_mand_now, 2),
                "optimal_draw": round(b_opt_now, 2),
                "ytd_rmd_withdrawn": round(b_ytd, 2),
                "ytd_qcd_distributed": round(b_raw_qcd, 2),
                "eligible_ytd_qcd_distributed": round(b_elig_qcd, 2),
                "ytd_satisfied_total": round(b_satisfied, 2),
                "remaining_rmd": round(b_rem_now, 2),
                "is_final_year": is_final_now,
            }
        )

    beneficiary_rmd_summary = {
        "has_beneficiary_accounts": len(ben_summary_accounts) > 0,
        "accounts": ben_summary_accounts,
        "total_balance": round(ben_total_bal_current, 2),
        "total_mandatory_rmd": round(ben_rmd_current_year, 2),
        "total_optimal_draw": round(ben_opt_draw_current_year, 2),
        "total_ytd_withdrawn": round(ben_ytd_withdrawn_total, 2),
        "total_ytd_qcd_distributed": round(ben_ytd_qcd_total, 2),
        "total_ytd_satisfied": round(ben_ytd_satisfied_total, 2),
        "total_remaining_rmd": round(
            sum(float(a["remaining_rmd"]) for a in ben_summary_accounts), 2
        ),
    }

    personal_rmd_current_year = req_rmd_1 + req_rmd_2
    required_rmd_current_year = personal_rmd_current_year + ben_rmd_current_year
    has_per_owner_ytd_keys = (
        "person_1_rmd_withdrawn_ytd" in cash_flow
        or "person_2_rmd_withdrawn_ytd" in cash_flow
        or "beneficiary_rmd_withdrawn_ytd" in cash_flow
    )
    has_bucket_ytd_keys = (
        "person_1_rmd_withdrawn_ytd" in buckets
        or "person_2_rmd_withdrawn_ytd" in buckets
        or "beneficiary_rmd_withdrawn_ytd" in buckets
    )
    if has_per_owner_ytd_keys:
        raw_p1_rmd_ytd = max(0.0, float(cash_flow.get("person_1_rmd_withdrawn_ytd", 0.0)))
        raw_p2_rmd_ytd = max(0.0, float(cash_flow.get("person_2_rmd_withdrawn_ytd", 0.0)))
        p1_rmd_ytd, p2_rmd_ytd = fold_single_filer_owner_amounts(
            has_partner, raw_p1_rmd_ytd, raw_p2_rmd_ytd
        )
        ben_rmd_ytd = max(
            0.0,
            float(cash_flow.get("beneficiary_rmd_withdrawn_ytd", ben_ytd_withdrawn_total)),
        )
    elif has_bucket_ytd_keys:
        raw_p1_rmd_ytd = max(0.0, float(buckets.get("person_1_rmd_withdrawn_ytd", 0.0)))
        raw_p2_rmd_ytd = max(0.0, float(buckets.get("person_2_rmd_withdrawn_ytd", 0.0)))
        p1_rmd_ytd, p2_rmd_ytd = fold_single_filer_owner_amounts(
            has_partner, raw_p1_rmd_ytd, raw_p2_rmd_ytd
        )
        ben_rmd_ytd = max(
            0.0,
            float(buckets.get("beneficiary_rmd_withdrawn_ytd", ben_ytd_withdrawn_total)),
        )
    else:
        raw_legacy_ytd = max(
            0.0, float(cash_flow.get("rmd_withdrawn_ytd", buckets.get("rmd_withdrawn_ytd", 0.0)))
        )
        ben_rmd_ytd = ben_ytd_withdrawn_total
        p1_rmd_ytd = max(0.0, raw_legacy_ytd - ben_rmd_ytd)
        p2_rmd_ytd = 0.0

    raw_p1_qcd_ytd = max(
        0.0,
        float(
            cash_flow.get(
                DecumulationKeys.PERSON_1_QCD_YTD,
                buckets.get(DecumulationKeys.PERSON_1_QCD_YTD, 0.0),
            )
            or 0.0
        ),
    )
    raw_p2_qcd_ytd = max(
        0.0,
        float(
            cash_flow.get(
                DecumulationKeys.PERSON_2_QCD_YTD,
                buckets.get(DecumulationKeys.PERSON_2_QCD_YTD, 0.0),
            )
            or 0.0
        ),
    )
    p1_qcd_ytd, p2_qcd_ytd = fold_single_filer_owner_amounts(
        has_partner, raw_p1_qcd_ytd, raw_p2_qcd_ytd
    )
    ben_qcd_ytd = max(
        0.0,
        float(
            cash_flow.get(
                DecumulationKeys.BENEFICIARY_QCD_YTD,
                buckets.get(DecumulationKeys.BENEFICIARY_QCD_YTD, ben_ytd_qcd_total),
            )
            or 0.0
        ),
    )
    inelig_emp_qcd_ytd = max(
        0.0, float(cash_flow.get("ineligible_employer_plan_qcd_ytd", 0.0) or 0.0)
    )
    under_age_qcd_ytd = max(0.0, float(cash_flow.get("under_age_qcd_ytd", 0.0) or 0.0))

    has_emp_rmd_ytd_keys = (
        "person_1_emp_rmd_withdrawn_ytd" in cash_flow
        or "person_2_emp_rmd_withdrawn_ytd" in cash_flow
        or "person_1_emp_rmd_withdrawn_ytd" in buckets
        or "person_2_emp_rmd_withdrawn_ytd" in buckets
    )
    if has_emp_rmd_ytd_keys:
        raw_p1_emp_rmd_ytd = max(
            0.0,
            float(
                cash_flow.get(
                    "person_1_emp_rmd_withdrawn_ytd",
                    buckets.get("person_1_emp_rmd_withdrawn_ytd", 0.0),
                )
                or 0.0
            ),
        )
        raw_p2_emp_rmd_ytd = max(
            0.0,
            float(
                cash_flow.get(
                    "person_2_emp_rmd_withdrawn_ytd",
                    buckets.get("person_2_emp_rmd_withdrawn_ytd", 0.0),
                )
                or 0.0
            ),
        )
        p1_emp_rmd_ytd: Optional[float]
        p2_emp_rmd_ytd: Optional[float]
        p1_emp_rmd_ytd, p2_emp_rmd_ytd = fold_single_filer_owner_amounts(
            has_partner, raw_p1_emp_rmd_ytd, raw_p2_emp_rmd_ytd
        )
    else:
        p1_emp_rmd_ytd = None
        p2_emp_rmd_ytd = None

    _, _, _, person_1_rmd_remaining, person_2_rmd_remaining, _, _ = compute_personal_qcd_and_rmd_step(
        age=age,
        spouse_age=spouse_age,
        profile=yr0_rmd_prof,
        t_primary_grown=p1_trad_bal,
        t_younger_grown=p2_trad_bal,
        eff_start_prim=prior_p1_trad,
        eff_start_yng=prior_p2_trad,
        planned_qcd_primary=0.0,
        planned_qcd_younger=0.0,
        primary_qcd_ytd=p1_qcd_ytd,
        younger_qcd_ytd=p2_qcd_ytd,
        primary_rmd_ytd=p1_rmd_ytd,
        younger_rmd_ytd=p2_rmd_ytd,
        primary_emp_rmd_ytd=p1_emp_rmd_ytd,
        younger_emp_rmd_ytd=p2_emp_rmd_ytd,
        primary_rmd_base_override=rmd_base_1,
        younger_rmd_base_override=rmd_base_2,
        primary_emp_rmd_base_override=emp_rmd_base_1,
        younger_emp_rmd_base_override=emp_rmd_base_2,
        apply_ytd_offsets=True,
        clamp_to_balance=False,
    )
    ira_req_rmd_1 = (
        (max(0.0, rmd_base_1 - emp_rmd_base_1) / rmd_factor_1)
        if (age >= rmd_start_age and rmd_factor_1 > 0.0)
        else 0.0
    )
    ira_req_rmd_2 = (
        (max(0.0, rmd_base_2 - emp_rmd_base_2) / get_rmd_factor(spouse_age))
        if (spouse_rmd_applicable and spouse_age is not None and get_rmd_factor(spouse_age) > 0.0)
        else 0.0
    )
    eff_p1_qcd_rmd_sat = (
        min(p1_qcd_ytd, ira_req_rmd_1) if (emp_rmd_base_1 > 0.0 and req_rmd_1 > 0.0) else p1_qcd_ytd
    )
    eff_p2_qcd_rmd_sat = (
        min(p2_qcd_ytd, ira_req_rmd_2) if (emp_rmd_base_2 > 0.0 and req_rmd_2 > 0.0) else p2_qcd_ytd
    )
    p1_rmd_satisfied_ytd = p1_rmd_ytd + eff_p1_qcd_rmd_sat
    p2_rmd_satisfied_ytd = p2_rmd_ytd + eff_p2_qcd_rmd_sat
    beneficiary_rmd_remaining = float(beneficiary_rmd_summary["total_remaining_rmd"])
    rmd_withdrawn_ytd = p1_rmd_ytd + p2_rmd_ytd + ben_rmd_ytd
    rmd_satisfied_ytd_total = p1_rmd_satisfied_ytd + p2_rmd_satisfied_ytd + ben_rmd_ytd + ben_qcd_ytd
    rmd_remaining_to_satisfy = (
        person_1_rmd_remaining + person_2_rmd_remaining + beneficiary_rmd_remaining
    )
    roth_heir_mult = roth_inheritance_value_factor(eff_ret_real, ctx.legacy_tax_rate, years=10)

    active_rmd_factor = (
        rmd_factor_1
        if age >= rmd_start_age
        else (
            get_rmd_factor(spouse_age)
            if (spouse_rmd_applicable and spouse_age is not None)
            else get_rmd_factor(rmd_start_age)
        )
    )

    # Stage 5 Interactive Calculator: SECURE 2.0 RMD Schedule Table (Strictly Optimal vs. No-Conversion Trajectory)
    def _build_trajectory_rmd_rows(traj_rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        out_rows: List[Dict[str, Any]] = []
        for tr in traj_rows:
            a1 = int(tr.get(DecumulationKeys.AGE, age))
            a2 = tr.get(DecumulationKeys.SPOUSE_AGE)
            rmd_amt = float(
                tr.get(
                    DecumulationKeys.PERSONAL_FORCED_RMD,
                    tr.get(DecumulationKeys.FORCED_RMD, 0.0),
                )
            )
            p2_rmd_active = bool(
                has_partner and a2 is not None and spouse_birth_year is not None
                and int(a2) >= get_rmd_start_age(spouse_birth_year)
            )
            if a1 < rmd_start_age and not p2_rmd_active:
                continue
            factor_age = a1 if a1 >= rmd_start_age else (int(a2) if (a2 is not None and p2_rmd_active) else rmd_start_age)
            factor_val = get_rmd_factor(min(120, max(72, factor_age)))
            pct_of_ira = (100.0 / factor_val) if factor_val > 0.0 else 0.0
            end_trad = float(tr.get(DecumulationKeys.TRAD_BAL, 0.0))
            out_rows.append(
                {
                    "year": int(tr.get(DecumulationKeys.YEAR, current_year)),
                    "age": a1,
                    "spouse_age": int(a2) if a2 is not None else None,
                    "irs_factor": round(factor_val, 1),
                    "rmd_pct": round(pct_of_ira, 2),
                    "projected_trad_balance": round(end_trad, 2),
                    "required_rmd": round(rmd_amt, 2),
                    "estimated_total_tax": round(float(tr.get(DecumulationKeys.TOTAL_TAX, 0.0)), 2),
                }
            )
            if len(out_rows) >= 20:
                break
        return out_rows

    raw_opt_traj = decum_payload.get(DecumulationKeys.TRAJECTORY) or []
    raw_naive_traj = decum_payload.get(DecumulationKeys.NAIVE_TRAJECTORY) or []
    rmd_base_year = (
        int(raw_opt_traj[0][DecumulationKeys.YEAR])
        if raw_opt_traj and DecumulationKeys.YEAR in raw_opt_traj[0]
        else int(current_year)
    )
    opt_rmd_rows = _build_trajectory_rmd_rows(raw_opt_traj)
    naive_rmd_rows = _build_trajectory_rmd_rows(raw_naive_traj)
    rmd_schedule_scenarios = {
        "optimal": opt_rmd_rows,
        "no_conversions": naive_rmd_rows,
    }

    def _scale_rmd_rows_to_nominal(
        rows: List[Dict[str, Any]],
        base_yr: int,
        inf_rate: float,
    ) -> List[Dict[str, Any]]:
        scaled: List[Dict[str, Any]] = []
        for row in rows:
            factor = math.pow(1.0 + inf_rate, max(0, int(row["year"]) - base_yr))
            scaled.append(
                {
                    **row,
                    "projected_trad_balance": round(float(row["projected_trad_balance"]) * factor, 2),
                    "required_rmd": round(float(row["required_rmd"]) * factor, 2),
                    "estimated_total_tax": round(float(row["estimated_total_tax"]) * factor, 2),
                }
            )
        return scaled

    nominal_rmd_schedule_scenarios = {
        scen_key: _scale_rmd_rows_to_nominal(scen_rows, rmd_base_year, eff_inf_rate)
        for scen_key, scen_rows in rmd_schedule_scenarios.items()
    }
    dollars_mode = normalize_projection_dollars_mode(
        profile.get(DecumulationKeys.PROJECTION_DOLLARS_MODE), strict=False
    )
    active_rmd_scenarios = (
        nominal_rmd_schedule_scenarios if dollars_mode == "nominal" else rmd_schedule_scenarios
    )
    opt_first_rmd_rows = active_rmd_scenarios.get("optimal") or []
    naive_first_rmd_rows = active_rmd_scenarios.get("no_conversions") or []
    projected_rmd_at_start = (
        float(opt_first_rmd_rows[0]["required_rmd"]) if opt_first_rmd_rows else 0.0
    )
    projected_rmd_no_conv_at_start = (
        float(naive_first_rmd_rows[0]["required_rmd"]) if naive_first_rmd_rows else 0.0
    )

    non_trad_buckets = max(0.0, roth_bal) + max(0.0, taxable_bal) + max(0.0, cash_bal)
    ben_trad_s5 = sum(
        max(0.0, float(b.get("balance", 0.0)))
        for b in ctx.beneficiary_accounts
        if str(b.get("tax_type") or "traditional").strip().lower() == "traditional"
    )
    if DecumulationKeys.BENEFICIARY_TRAD_BAL in buckets:
        personal_trad_s5 = max(
            0.0,
            trad_bal - max(0.0, float(buckets.get(DecumulationKeys.BENEFICIARY_TRAD_BAL, 0.0) or 0.0)),
        )
        pre_tax_trad_total = personal_trad_s5 + ben_trad_s5
    elif ben_trad_s5 > 0.0 and abs((max(0.0, trad_bal) + non_trad_buckets) - total_nw) <= 1.0:
        pre_tax_trad_total = max(0.0, trad_bal)
    else:
        pre_tax_trad_total = max(0.0, trad_bal) + ben_trad_s5
    non_trad_net_wealth = max(0.0, total_nw - pre_tax_trad_total)
    eval_s5_age = max(age, rmd_start_age)
    eval_s5_sp_age = (spouse_age + max(0, eval_s5_age - age)) if (has_partner and spouse_age is not None) else 0
    num_seniors_s5 = (1 if eval_s5_age >= SENIOR_AGE else 0) + (
        1 if (is_mfj and has_partner and spouse_age is not None and eval_s5_sp_age >= SENIOR_AGE) else 0
    )
    s5_tax_year = current_year + max(0, eval_s5_age - age)
    has_sp_s5 = bool(has_partner and spouse_age is not None)
    own_cfg_1_s5 = (
        adjust_ss_benefit_for_claim_age(eval_pia_1 / 12.0, claim_age=cfg_claim_clamped) * 12.0
        if not ss_is_unconfigured
        else 0.0
    )
    own_cfg_2_s5 = (
        adjust_ss_benefit_for_claim_age(eval_pia_2 / 12.0, claim_age=configured_sp_ss_claim_age)
        * 12.0
        if (not ss_is_unconfigured and has_sp_s5)
        else 0.0
    )
    s5_ss_inc, s5_base_ord = evaluate_household_ss_and_pension_at_age(
        eval_s5_age,
        has_partner=has_sp_s5,
        spouse_age_diff=(eval_s5_sp_age - eval_s5_age) if has_sp_s5 else 0,
        ss_benefit=own_cfg_1_s5,
        ss_start_age=cfg_claim_clamped,
        spouse_ss_benefit=own_cfg_2_s5,
        spouse_ss_start_age=configured_sp_ss_claim_age,
        ss_pia_1=eval_pia_1,
        ss_pia_2=eval_pia_2,
        pension_income=pen_1_ss,
        pension_start_age=pen_start_1_ss,
        pension_end_age=pen_end_1_ss,
        pension_1_has_cola=pen_cola_1_ss,
        pension_anchor_age=age,
        spouse_pension_income=pen_2_ss,
        spouse_pension_start_age=pen_start_2_ss,
        spouse_pension_end_age=pen_end_2_ss,
        pension_2_has_cola=pen_cola_2_ss,
        spouse_pension_anchor_age=spouse_age,
        inflation_rate=eff_inf_rate,
    )
    gross_trad_ceiling_draw = (
        max(required_rmd_current_year, pre_tax_trad_total * swr_dec)
        if required_rmd_current_year > 0.0
        else max(pre_tax_trad_total / max(10.0, active_rmd_factor), pre_tax_trad_total * swr_dec)
    )
    if gross_trad_ceiling_draw > 0.0:
        max_owner_s5 = max(eval_s5_age, eval_s5_sp_age) if (has_partner and spouse_age is not None) else eval_s5_age
        base_fed_s5, _ = calculate_federal_tax(
            ordinary_income=s5_base_ord,
            taxable_interest=fi_interest_ss,
            ss_benefit=s5_ss_inc,
            filing_status=filing_status,
            num_seniors=num_seniors_s5,
            tax_year=s5_tax_year,
            inflation_rate=eff_inf_rate,
        )
        base_st_s5 = calculate_state_tax(
            ordinary_income=s5_base_ord,
            taxable_interest=fi_interest_ss,
            state_tax_rate=ctx.state_tax_rate,
            state=state,
            ss_benefit=s5_ss_inc,
            filing_status=filing_status,
            num_seniors=num_seniors_s5,
            age=eval_s5_age,
            tax_year=s5_tax_year,
            inflation_rate=eff_inf_rate,
            exempt_retirement_ordinary_income=s5_base_ord,
            max_owner_age=max_owner_s5,
            local_tax_rate=ctx.local_tax_rate,
            future_state=ctx.future_state,
            future_state_year=ctx.future_state_year,
        )
        with_rmd_fed_s5, _ = calculate_federal_tax(
            ordinary_income=s5_base_ord + gross_trad_ceiling_draw,
            taxable_interest=fi_interest_ss,
            ss_benefit=s5_ss_inc,
            filing_status=filing_status,
            num_seniors=num_seniors_s5,
            tax_year=s5_tax_year,
            inflation_rate=eff_inf_rate,
        )
        with_rmd_st_s5 = calculate_state_tax(
            ordinary_income=s5_base_ord + gross_trad_ceiling_draw,
            taxable_interest=fi_interest_ss,
            state_tax_rate=ctx.state_tax_rate,
            state=state,
            ss_benefit=s5_ss_inc,
            filing_status=filing_status,
            num_seniors=num_seniors_s5,
            age=eval_s5_age,
            tax_year=s5_tax_year,
            inflation_rate=eff_inf_rate,
            exempt_retirement_ordinary_income=s5_base_ord + gross_trad_ceiling_draw,
            max_owner_age=max_owner_s5,
            local_tax_rate=ctx.local_tax_rate,
            future_state=ctx.future_state,
            future_state_year=ctx.future_state_year,
        )
        est_trad_rmd_tax = max(
            0.0, (with_rmd_fed_s5 - base_fed_s5) + (with_rmd_st_s5 - base_st_s5)
        )
    else:
        est_trad_rmd_tax = 0.0
    net_after_tax_trad_ceiling = max(0.0, gross_trad_ceiling_draw - est_trad_rmd_tax)
    safe_spending_ceiling_val = round(
        net_after_tax_trad_ceiling + non_trad_net_wealth * swr_dec, 2
    )

    stage_5_data = {
        "rmd_applicable_now": (age >= rmd_start_age) or spouse_rmd_applicable or (ben_rmd_current_year > 0.0),
        "rmd_start_age": rmd_start_age,
        "uniform_lifetime_factor": active_rmd_factor,
        "required_rmd_dollars": round(required_rmd_current_year, 2),
        "person_1_rmd_dollars": round(req_rmd_1, 2),
        "person_2_rmd_dollars": round(req_rmd_2, 2),
        "beneficiary_rmd_dollars": round(ben_rmd_current_year, 2),
        "projected_first_rmd_dollars": round(projected_rmd_at_start, 2),
        "projected_first_rmd_no_conversions_dollars": round(projected_rmd_no_conv_at_start, 2),
        "register_rmd_withdrawn_ytd": round(rmd_withdrawn_ytd, 2),
        "register_rmd_satisfied_ytd": round(rmd_satisfied_ytd_total, 2),
        "rmd_remaining_to_withdraw": round(rmd_remaining_to_satisfy, 2),
        "person_1_rmd_withdrawn_ytd": round(p1_rmd_ytd, 2),
        "person_1_qcd_ytd": round(p1_qcd_ytd, 2),
        "person_1_rmd_satisfied_ytd": round(p1_rmd_satisfied_ytd, 2),
        "person_1_rmd_remaining": round(person_1_rmd_remaining, 2),
        "person_2_rmd_withdrawn_ytd": round(p2_rmd_ytd, 2),
        "person_2_qcd_ytd": round(p2_qcd_ytd, 2),
        "person_2_rmd_satisfied_ytd": round(p2_rmd_satisfied_ytd, 2),
        "person_2_rmd_remaining": round(person_2_rmd_remaining, 2),
        "beneficiary_rmd_withdrawn_ytd": round(ben_rmd_ytd, 2),
        "beneficiary_qcd_ytd": round(ben_qcd_ytd, 2),
        "beneficiary_rmd_remaining": round(beneficiary_rmd_remaining, 2),
        "rmd_satisfied": rmd_remaining_to_satisfy <= 1.0,
        "irmaa_bracket_distance": irmaa_cliff_info,
        "tax_efficient_withdrawal_order": [
            "1. Take required IRA/401k minimum distributions first",
            "2. Fund remaining spending from Taxable Brokerage accounts (0% / 15% capital gains rates)",
            "3. Keep Roth IRA and HSA balances invested last for tax-free growth",
        ],
        "safe_spending_ceiling": safe_spending_ceiling_val,
        "roth_10yr_inheritance_multiplier": round(roth_heir_mult, 3),
        "optimization_goal": ctx.optimization_goal,
        "rmd_schedule_scenarios": rmd_schedule_scenarios,
        "nominal_rmd_schedule_scenarios": nominal_rmd_schedule_scenarios,
        **ret_iso_fields,
    }

    stages_map = {
        "1": stage_1_data,
        "2": stage_2_data,
        "3": stage_3_data,
        "4": stage_4_data,
        "5": stage_5_data,
    }

    final_liab_summary = decum_payload.get("liability_summary") or pre_liab_summary or {
        "has_liabilities": False,
        "liability_bal": 0.0,
        "loan_bal": 0.0,
        "revolving_bal": 0.0,
        "debt_free_years": 0.0,
        "debt_free_calendar_year": current_year,
        "has_unscheduled_debt": False,
        "has_payment_below_interest": False,
        "per_account_payoff": [],
        "accounting_prompts": [],
        "real_investable_savings_by_year": [],
    }

    # Unified Conditional Per-Owner Current-Year Tax & Distribution Tracker (Stages 1-5)
    p1_display_name = str(profile.get(DecumulationKeys.PERSON_1_NAME) or "Person 1").strip() or "Person 1"
    p2_display_name = (
        (str(profile.get(DecumulationKeys.PERSON_2_NAME) or "Person 2").strip() or "Person 2")
        if has_partner
        else "Person 2"
    )
    planned_qcd_yr0_p1 = 0.0
    planned_qcd_yr0_p2 = 0.0
    eff_yr0_capex_schedule = capex_schedule
    if not eff_yr0_capex_schedule:
        raw_cb_items = [
            cb_item
            for cb_item in (cash_flow.get("capex_breakdown") or [])
            if isinstance(cb_item, dict)
        ]
        if raw_cb_items:
            eff_yr0_capex_schedule = build_lumpy_capex_schedule(
                raw_cb_items,
                start_year=current_year,
                horizon_years=1,
                current_age=age,
            )
    for cs_row in eff_yr0_capex_schedule or ():
        if isinstance(cs_row, dict) and int(cs_row.get("year") or -1) == current_year:
            planned_qcd_yr0_p1, planned_qcd_yr0_p2 = fold_single_filer_owner_amounts(
                has_partner,
                max(0.0, float(cs_row.get("qcd_outflow_p1", 0.0) or 0.0)),
                max(0.0, float(cs_row.get("qcd_outflow_p2", 0.0) or 0.0)),
            )
            break

    yr0_opt_row = (
        raw_opt_traj[0]
        if (raw_opt_traj and int(raw_opt_traj[0].get(DecumulationKeys.YEAR, -1)) == current_year)
        else None
    )
    yr0_modeled_conv_total = (
        max(0.0, float(yr0_opt_row.get(DecumulationKeys.ACTUAL_CONVERSION, 0.0)))
        if yr0_opt_row is not None
        else 0.0
    )
    p1_conv_elig = age >= 60 and p1_trad_bal > 0.0
    p2_conv_elig = bool(has_partner and spouse_age is not None and spouse_age >= 60 and p2_trad_bal > 0.0)
    if p1_conv_elig and p2_conv_elig and (p1_trad_bal + p2_trad_bal) > 0.0:
        yr0_conv_p1 = yr0_modeled_conv_total * (p1_trad_bal / (p1_trad_bal + p2_trad_bal))
        yr0_conv_p2 = max(0.0, yr0_modeled_conv_total - yr0_conv_p1)
    elif p2_conv_elig and not p1_conv_elig:
        yr0_conv_p1 = 0.0
        yr0_conv_p2 = yr0_modeled_conv_total
    elif has_partner and (p1_trad_bal + p2_trad_bal) > 0.0 and not p1_conv_elig and not p2_conv_elig:
        yr0_conv_p1 = yr0_modeled_conv_total * (p1_trad_bal / (p1_trad_bal + p2_trad_bal))
        yr0_conv_p2 = max(0.0, yr0_modeled_conv_total - yr0_conv_p1)
    else:
        yr0_conv_p1 = yr0_modeled_conv_total
        yr0_conv_p2 = 0.0

    p1_sepp_req_yr0 = 0.0
    p2_sepp_req_yr0 = 0.0
    if ctx.enable_sepp:
        if p1_eff_retired and age < 60 and p1_sepp_bal > 0.0:
            p1_sepp_req_yr0 = float(
                calculate_sepp_schedule(
                    balance=p1_sepp_bal,
                    age=max(18, int(age)),
                    interest_rate=0.05,
                    target_annual_distribution=sepp_target,
                )["methods"]["fixed_amortization"]["annual_distribution"]
            )
        if has_partner and spouse_age is not None and p2_eff_retired and spouse_age < 60 and p2_sepp_bal > 0.0:
            p2_sepp_req_yr0 = float(
                calculate_sepp_schedule(
                    balance=p2_sepp_bal,
                    age=max(18, int(spouse_age)),
                    interest_rate=0.05,
                    target_annual_distribution=sepp_target,
                )["methods"]["fixed_amortization"]["annual_distribution"]
            )

    tracker_items: List[Dict[str, Any]] = []
    owner_rmd_specs = [
        ("person_1", p1_display_name, req_rmd_1, p1_rmd_ytd, p1_qcd_ytd, p1_rmd_satisfied_ytd, person_1_rmd_remaining),
        *(
            [("person_2", p2_display_name, req_rmd_2, p2_rmd_ytd, p2_qcd_ytd, p2_rmd_satisfied_ytd, person_2_rmd_remaining)]
            if has_partner
            else []
        ),
    ]
    for ow_key, ow_name, req_amt, cash_ytd, q_ytd, sat_ytd, rem_amt in owner_rmd_specs:
        if req_amt <= 0.005 and sat_ytd <= 0.005:
            continue
        prog_pct = round(min(100.0, (sat_ytd / req_amt) * 100.0), 1) if req_amt > 0.005 else 100.0
        if q_ytd > 0.005 and cash_ytd > 0.005:
            detail_str = (
                f"${sat_ytd:,.0f} withdrawn YTD of ${req_amt:,.0f} required "
                f"(${cash_ytd:,.0f} cash RMD + ${q_ytd:,.0f} direct QCD) — "
                + ("Satisfied" if rem_amt <= 1.0 else f"${rem_amt:,.0f} remaining")
            )
        elif q_ytd > 0.005:
            detail_str = (
                f"${sat_ytd:,.0f} withdrawn YTD of ${req_amt:,.0f} required via direct QCD — "
                + ("Satisfied" if rem_amt <= 1.0 else f"${rem_amt:,.0f} remaining")
            )
        else:
            detail_str = (
                f"${sat_ytd:,.0f} withdrawn YTD of ${req_amt:,.0f} required — "
                + ("Satisfied" if rem_amt <= 1.0 else f"${rem_amt:,.0f} remaining")
            )
        tracker_items.append(
            {
                "id": f"rmd_{ow_key}",
                "action_type": "rmd",
                "owner": ow_key,
                "owner_name": ow_name,
                "title": f"{ow_name} — Required Minimum Distribution",
                "target_amount": round(req_amt, 2),
                "ytd_amount": round(sat_ytd, 2),
                "cash_rmd_ytd": round(cash_ytd, 2),
                "eligible_qcd_ytd": round(q_ytd, 2),
                "remaining_amount": round(rem_amt, 2),
                "progress_pct": prog_pct,
                "is_complete": rem_amt <= 1.0,
                "summary_text": detail_str,
                "note": "",
                "drill_filter": (
                    "cat:qcd"
                    if (cash_ytd <= 0.005 and q_ytd > 0.005)
                    else ("cat:rmd,qcd" if q_ytd > 0.005 else "cat:rmd")
                ),
            }
        )

    for b_acc in ben_summary_accounts:
        b_aid = int(b_acc["account_id"])
        b_mand = float(b_acc["mandatory_rmd"])
        b_opt = float(b_acc["optimal_draw"])
        b_sat = float(b_acc["ytd_satisfied_total"])
        b_is_fin = bool(b_acc["is_final_year"])
        b_target = max(b_mand, b_opt)
        if b_target <= 0.005 and b_sat <= 0.005 and not b_is_fin:
            continue
        b_ow = str(b_acc["owner"])
        b_ow_name = p2_display_name if (has_partner and b_ow == ACCOUNT_OWNER_PERSON_2) else p1_display_name
        b_rem_t = max(0.0, b_target - b_sat)
        b_prog = round(min(100.0, (b_sat / b_target) * 100.0), 1) if b_target > 0.005 else 100.0
        b_fy_val = b_acc.get("final_year")
        fin_note = (
            f"Year-10 full liquidation deadline ({b_fy_val})."
            if b_is_fin
            else (f"10-year deadline: {b_fy_val}." if b_fy_val is not None else "")
        )
        tracker_items.append(
            {
                "id": f"ben_ira_{b_aid}",
                "action_type": "beneficiary_rmd",
                "account_id": b_aid,
                "owner": b_ow,
                "owner_name": b_ow_name,
                "title": f"{b_acc['name']} ({b_ow_name}) — Inherited IRA Distribution",
                "target_amount": round(b_target, 2),
                "mandatory_rmd": round(b_mand, 2),
                "optimal_draw": round(b_opt, 2),
                "ytd_amount": round(b_sat, 2),
                "remaining_amount": round(b_rem_t, 2),
                "progress_pct": b_prog,
                "is_complete": b_rem_t <= 1.0 and not (b_is_fin and float(b_acc["balance"]) > 1.0),
                "is_final_year": b_is_fin,
                "final_year": b_fy_val,
                "summary_text": (
                    f"${b_sat:,.0f} withdrawn YTD of ${b_target:,.0f} target "
                    f"(${b_mand:,.0f} minimum required) — "
                    + ("Satisfied" if b_rem_t <= 1.0 else f"${b_rem_t:,.0f} remaining")
                ),
                "note": fin_note,
                "drill_filter": f"acct:{b_aid}",
            }
        )

    if (
        "person_1_ira_qcd_eligible_bal" in buckets
        or "person_2_ira_qcd_eligible_bal" in buckets
    ):
        p1_ira_qcd_bal, p2_ira_qcd_bal = fold_single_filer_owner_amounts(
            has_partner,
            max(0.0, float(buckets.get("person_1_ira_qcd_eligible_bal", 0.0) or 0.0)),
            max(0.0, float(buckets.get("person_2_ira_qcd_eligible_bal", 0.0) or 0.0)),
        )
    else:
        p1_ira_qcd_bal = max(0.0, p1_trad_bal - ctx.employer_plan_bal)
        p2_ira_qcd_bal = (
            max(0.0, p2_trad_bal - ctx.spouse_employer_plan_bal) if has_partner else 0.0
        )
    p1_ben_trad_qcd_bal = sum(
        max(0.0, float(b.get("balance", 0.0)))
        for b in ctx.beneficiary_accounts
        if str(b.get("tax_type") or "traditional").strip().lower() == "traditional"
        and (
            not has_partner
            or str(b.get("owner") or "person_1").strip().lower() != ACCOUNT_OWNER_PERSON_2
        )
    )
    p2_ben_trad_qcd_bal = (
        sum(
            max(0.0, float(b.get("balance", 0.0)))
            for b in ctx.beneficiary_accounts
            if str(b.get("tax_type") or "traditional").strip().lower() == "traditional"
            and str(b.get("owner") or "").strip().lower() == ACCOUNT_OWNER_PERSON_2
        )
        if has_partner
        else 0.0
    )

    owner_qcd_specs = [
        (
            "person_1",
            p1_display_name,
            int(age),
            int(birth_year),
            planned_qcd_yr0_p1,
            p1_qcd_ytd,
            p1_ira_qcd_bal + p1_ben_trad_qcd_bal,
        ),
        *(
            [
                (
                    "person_2",
                    p2_display_name,
                    int(spouse_age if spouse_age is not None else age),
                    int(spouse_birth_year if spouse_birth_year is not None else birth_year),
                    planned_qcd_yr0_p2,
                    p2_qcd_ytd,
                    p2_ira_qcd_bal + p2_ben_trad_qcd_bal,
                )
            ]
            if has_partner
            else []
        ),
    ]
    for ow_key, ow_name, ow_age, ow_by, plan_q, ytd_q, ow_elig_ira_bal in owner_qcd_specs:
        if ow_age < QCD_ELIGIBLE_AGE and ytd_q <= 0.005:
            continue
        if plan_q <= 0.005 and ytd_q <= 0.005:
            continue
        avail_q_cap = min(LIMIT_QCD_PER_PERSON_2026, max(0.0, ow_elig_ira_bal) + ytd_q)
        eff_q_target = (
            min(avail_q_cap, plan_q)
            if (ow_age >= QCD_ELIGIBLE_AGE and plan_q > 0.005)
            else min(LIMIT_QCD_PER_PERSON_2026, ytd_q)
        )
        if eff_q_target <= 0.005 and ytd_q <= 0.005:
            continue
        rem_q = max(0.0, eff_q_target - ytd_q)
        cap_rem_q = max(0.0, LIMIT_QCD_PER_PERSON_2026 - ytd_q)
        q_prog = round(min(100.0, (ytd_q / eff_q_target) * 100.0), 1) if eff_q_target > 0.005 else 100.0
        bday_note = (
            f"{ow_name} reaches age 70 in {current_year} — direct IRA charitable transfers qualify only on or after the exact date you turn age 70½."
            if (ow_age == QCD_ELIGIBLE_AGE or (current_year - ow_by) == QCD_ELIGIBLE_AGE)
            else ""
        )
        q_summary = (
            f"${ytd_q:,.0f} distributed YTD of ${eff_q_target:,.0f} planned "
            f"(${cap_rem_q:,.0f} left under ${LIMIT_QCD_PER_PERSON_2026:,.0f} annual per-person limit)"
            if (ow_age >= QCD_ELIGIBLE_AGE and plan_q > 0.005 and eff_q_target > 0.005)
            else f"${ytd_q:,.0f} distributed YTD (${cap_rem_q:,.0f} left under ${LIMIT_QCD_PER_PERSON_2026:,.0f} annual per-person limit)"
        )
        tracker_items.append(
            {
                "id": f"qcd_{ow_key}",
                "action_type": "qcd",
                "owner": ow_key,
                "owner_name": ow_name,
                "title": f"{ow_name} — Qualified Charitable Distribution (QCD)",
                "target_amount": round(eff_q_target, 2),
                "planned_amount": round(plan_q, 2),
                "ytd_amount": round(ytd_q, 2),
                "remaining_amount": round(rem_q, 2),
                "annual_limit": round(LIMIT_QCD_PER_PERSON_2026, 2),
                "limit_remaining": round(cap_rem_q, 2),
                "progress_pct": q_prog,
                "is_complete": rem_q <= 1.0,
                "summary_text": q_summary,
                "note": bday_note,
                "drill_filter": "cat:qcd",
            }
        )

    owner_conv_specs = [
        ("person_1", p1_display_name, yr0_conv_p1, p1_roth_conv_ytd),
        *([("person_2", p2_display_name, yr0_conv_p2, p2_roth_conv_ytd)] if has_partner else []),
    ]
    for ow_key, ow_name, rem_mod_conv, ytd_conv in owner_conv_specs:
        if rem_mod_conv <= 0.005 and ytd_conv <= 0.005:
            continue
        full_mod_conv = ytd_conv + rem_mod_conv
        eff_c_target = full_mod_conv
        rem_c = max(0.0, rem_mod_conv)
        c_prog = round(min(100.0, (ytd_conv / eff_c_target) * 100.0), 1) if eff_c_target > 0.005 else 100.0
        if rem_mod_conv > 0.005 or (ytd_conv > 0.005 and yr0_opt_row is not None):
            c_summary = (
                f"${ytd_conv:,.0f} converted YTD of ${full_mod_conv:,.0f} modeled {current_year} conversion — "
                + ("Complete" if rem_c <= 1.0 else f"${rem_c:,.0f} remaining")
            )
        else:
            c_summary = f"${ytd_conv:,.0f} converted YTD (${0:,.0f} modeled for {current_year})"
        tracker_items.append(
            {
                "id": f"roth_conv_{ow_key}",
                "action_type": "roth_conversion",
                "owner": ow_key,
                "owner_name": ow_name,
                "title": f"{ow_name} — Roth IRA Conversion",
                "target_amount": round(eff_c_target, 2),
                "modeled_amount": round(full_mod_conv, 2),
                "remaining_modeled_amount": round(rem_c, 2),
                "ytd_amount": round(ytd_conv, 2),
                "remaining_amount": round(rem_c, 2),
                "progress_pct": c_prog,
                "is_complete": rem_c <= 1.0,
                "summary_text": c_summary,
                "note": "",
                "drill_filter": "cat:roth_conversion",
            }
        )

    owner_sepp_specs = [
        ("person_1", p1_display_name, p1_sepp_req_yr0, p1_sepp_ytd),
        *([("person_2", p2_display_name, p2_sepp_req_yr0, p2_sepp_ytd)] if has_partner else []),
    ]
    for ow_key, ow_name, req_s, ytd_s in owner_sepp_specs:
        if req_s <= 0.005 and ytd_s <= 0.005:
            continue
        eff_s_target = req_s if req_s > 0.005 else ytd_s
        rem_s = max(0.0, req_s - ytd_s)
        s_prog = round(min(100.0, (ytd_s / eff_s_target) * 100.0), 1) if eff_s_target > 0.005 else 100.0
        s_summary = (
            f"${ytd_s:,.0f} withdrawn YTD of ${req_s:,.0f} annual Rule 72(t) schedule — "
            + ("Satisfied" if rem_s <= 1.0 else f"${rem_s:,.0f} remaining")
            if req_s > 0.005
            else f"${ytd_s:,.0f} Rule 72(t) distribution recorded YTD"
        )
        tracker_items.append(
            {
                "id": f"sepp_{ow_key}",
                "action_type": "sepp_distribution",
                "owner": ow_key,
                "owner_name": ow_name,
                "title": f"{ow_name} — Rule 72(t) Periodic Distribution",
                "target_amount": round(eff_s_target, 2),
                "ytd_amount": round(ytd_s, 2),
                "remaining_amount": round(rem_s, 2),
                "progress_pct": s_prog,
                "is_complete": rem_s <= 1.0,
                "summary_text": s_summary,
                "note": "",
                "drill_filter": "cat:sepp_distribution",
            }
        )

    tracker_warnings: List[str] = []
    if inelig_emp_qcd_ytd > 0.005:
        tracker_warnings.append(
            f"${inelig_emp_qcd_ytd:,.0f} categorized as QCD was recorded in an employer workplace plan; "
            "direct QCD transfers require an IRA or Inherited IRA and were excluded from RMD credit."
        )
    if under_age_qcd_ytd > 0.005:
        tracker_warnings.append(
            f"${under_age_qcd_ytd:,.0f} categorized as QCD was recorded for an account owner under age 70½ "
            "and was excluded from tax-free QCD credit."
        )

    ytd_tax_action_tracker = {
        "year": int(current_year),
        "visible": bool(
            any(
                float(it["target_amount"]) > 0.005 or float(it["ytd_amount"]) > 0.005
                for it in tracker_items
            )
            or len(tracker_warnings) > 0
        ),
        "items": tracker_items,
        "warnings": tracker_warnings,
    }

    return {
        "stage_detection": stage_info,
        "active_stage_telemetry": stages_map[str(stage_info["active_stage"])],
        "beneficiary_rmd_summary": beneficiary_rmd_summary,
        "ytd_tax_action_tracker": ytd_tax_action_tracker,
        "accumulation_calculators": acc_calcs,
        "retirement_provenance": ret_provenance,
        "liability_summary": final_liab_summary,
        "solved_retirement_plan": solved_retirement_plan,
        "all_stages": stages_map,
        "stage_catalog": list(STAGE_METADATA.values()),
    }
