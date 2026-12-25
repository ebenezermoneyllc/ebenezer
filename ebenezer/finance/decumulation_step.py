"""
Canonical Annual Multi-Account Decumulation Step & Lifecycle Trajectory Engine.

Provides the single authoritative yearly transition (`execute_annual_decumulation_step`)
shared across Naive bridge simulation, Bellman backward-induction DP, pre-retirement
working-year simulation, and Monte Carlo stochastic retirement simulation.

Author: Paul Dunn
"""

from dataclasses import replace
from typing import Any, Dict, Optional, Tuple


from ebenezer.config import ACCOUNT_TYPE_ROTH, ACCOUNT_TYPE_TRADITIONAL
from ebenezer.finance.asset_location import allocate_household_sleeves_across_buckets
from ebenezer.finance.beneficiary_sepp_engine import (
    allocate_two_owner_trad_flows,
    compute_personal_qcd_and_rmd_step,
    compute_zero_tax_taxable_harvest_cap,
    draw_beneficiary_extra,
    execute_step4_spending_drawdown,
    finalize_beneficiary_step,
    step_beneficiary_accounts,
)
from ebenezer.finance.decumulation_models import (
    AccountState,
    AnnualTrajectoryRow,
    TaxPlanningProfile,
    YearCashFlowInputs,
    evaluate_form_8606_roth_step,
)
from ebenezer.finance.state_tax_tables import resolve_active_state_for_year
from ebenezer.finance.tax_engine import (
    FILING_STATUS_MARRIED_SEP,
    FrictionState,
    MEDICAID_NON_EXPANSION_STATES,
    ROTH_PENALTY_FREE_AGE,
    SENIOR_AGE,
    ScheduleADeductionInputs,
    calculate_medicaid_magi_threshold,
    evaluate_annual_friction_state,
)

__all__ = [
    "execute_annual_decumulation_step",
    "execute_annual_decumulation_step_once",
    "execute_depleted_year_step",
    "solve_cliff_safe_smallest_draw",
]


def execute_depleted_year_step(
    year_inputs: YearCashFlowInputs,
    profile: TaxPlanningProfile,
) -> Tuple[AccountState, AnnualTrajectoryRow]:
    """
    Evaluates a post-depletion simulation year where starting portfolio balances are $0.00
    and living expenses can only be funded from net guaranteed inflows (Social Security,
    pensions, supplemental ordinary income, and non-taxable windfalls) after statutory taxes
    and healthcare costs.
    """
    age = year_inputs.age
    eff_fs, eff_hh_size, stat_age, _stat_by, prim_alive, sp_alive = profile.survivor_status_at(age)
    spouse_age = (
        year_inputs.spouse_age
        if year_inputs.spouse_age is not None
        else profile.spouse_age_at(age)
    )
    num_seniors = (
        year_inputs.num_seniors_override
        if year_inputs.num_seniors_override is not None
        else profile.num_seniors_at_age(age)
    )
    eff_other = year_inputs.pension_income + year_inputs.supplemental_income

    fric = evaluate_annual_friction_state(
        age=stat_age, gross_ordinary_income=eff_other + year_inputs.realized_ordinary_income_ytd,
        realized_ltcg=0.0, total_trad_withdrawal=0.0, state=profile.state, taxable_interest=0.0,
        ss_income=year_inputs.ss_income, filing_status=eff_fs, household_size=eff_hh_size,
        state_tax_rate=profile.state_tax_rate, market_premium=profile.per_person_aca_premium,
        lookback_magi=year_inputs.lookback_magi, avoid_medicaid=profile.avoid_medicaid,
        num_seniors=num_seniors, enable_sepp=False, sepp_limit=0.0,
        spouse_age_diff=(profile.eff_spouse_age_diff if (profile.is_mfj and prim_alive and sp_alive) else 0),
        younger_spouse_trad_share=0.0, tax_year=year_inputs.year,
        extend_senior_bonus=profile.extend_senior_bonus, inflation_rate=profile.inflation_rate,
        non_retirement_ordinary_income=year_inputs.non_retirement_ordinary_income,
        local_tax_rate=profile.local_tax_rate, flat_state_tax_rate_override=profile.flat_state_tax_rate_override,
        future_state=profile.future_state, future_state_year=profile.future_state_year,
        schedule_a=profile.schedule_a_for_year(year_inputs.year, override=year_inputs.schedule_a_override),
        extend_salt_cap=profile.extend_salt_cap,
    )

    gross_cash = year_inputs.ss_income + eff_other + year_inputs.nontaxable_inflow
    net_guaranteed = max(0.0, gross_cash - fric.total_bill)
    eff_dep_target_spend = year_inputs.target_spend + year_inputs.planned_qcd_primary + year_inputs.planned_qcd_younger
    shortfall = max(0.0, eff_dep_target_spend - net_guaranteed)
    actual_spend = max(0.0, eff_dep_target_spend - shortfall)

    zero_state = AccountState.zero(profile.beneficiary_specs)
    row = AnnualTrajectoryRow.depleted_from_inflows(
        year=year_inputs.year, age=age, spouse_age=spouse_age, r_trad=year_inputs.r_trad,
        r_roth=year_inputs.r_roth, r_taxable=year_inputs.r_taxable, target_spend=eff_dep_target_spend,
        actual_spend=actual_spend, shortfall=shortfall, ss_income=year_inputs.ss_income,
        pension_income=year_inputs.pension_income, supplemental_income=year_inputs.supplemental_income,
        nontaxable_inflow=year_inputs.nontaxable_inflow, magi=fric.magi, aca_magi=fric.aca_magi,
        agi=fric.agi, taxable_ss=fric.taxable_ss, fed_tax=fric.fed_tax, state_tax=fric.state_tax,
        penalty=fric.penalty, total_tax=fric.total_tax, health_cost=fric.health_cost,
        aca_subsidy=fric.aca_subsidy, irmaa_cost=fric.irmaa_cost, irmaa_tier=fric.irmaa_tier,
        total_friction=fric.total_bill, marginal_rate=fric.marginal_rate,
        corridor_label=year_inputs.corridor_label or "Insolvent / Plan Depleted",
        capex_net_flow=year_inputs.capex_net_flow, beneficiary_specs=profile.beneficiary_specs,
    )
    return zero_state, row


def solve_cliff_safe_smallest_draw(
    max_draw: float,
    prior_paid: float,
    medicaid_split_draw: Optional[float],
    eval_friction_fn: Any,
    medicaid_magi_slope: float = 1.0,
    f_at_zero: Optional[FrictionState] = None,
) -> Tuple[float, FrictionState, bool]:
    """
    Finds the smallest draw `d` in `[0.0, max_draw]` satisfying
    `prior_paid + d >= eval_friction_fn(d).total_bill` across statutory step discontinuities.

    Statutory `total_bill(d)` is monotone non-decreasing on `[0, medicaid_split_draw)` and on
    `[medicaid_split_draw, max_draw]`. On any interval where `total_bill` is non-decreasing,
    Kleene fixed-point ascent `d_{k+1} = total_bill(d_k) - prior_paid` starting from `d_lo <= d*`
    satisfies `d_lo <= d_1 <= ... <= d_k <= d*` for every valid root `d* >= d_lo`, guaranteeing
    that lower roots below upward cliffs (e.g., 400% FPL ACA cliff, IRMAA, SEPP recapture) are
    never skipped.
    """

    def _bisect_monotone_bracket(
        lo: float,
        hi: float,
        best_d: float,
        best_f: FrictionState,
        iters: int = 26,
    ) -> Tuple[float, FrictionState]:
        for _ in range(iters):
            if (hi - lo) <= 1e-6:
                break
            mid = 0.5 * (lo + hi)
            f_mid = eval_friction_fn(mid)
            def_mid = f_mid.total_bill - (prior_paid + mid)
            if def_mid <= 0.0:
                best_d = mid
                best_f = f_mid
                hi = mid
                if def_mid >= -1e-6:
                    break
            else:
                lo = mid
        return best_d, best_f

    last_hi_eval: List[Optional[Tuple[float, FrictionState]]] = [None]

    def _solve_monotone_bill_segment(
        d_lo: float,
        d_hi: float,
        f_init: Optional[FrictionState] = None,
    ) -> Optional[Tuple[float, FrictionState]]:
        f_curr = f_init if f_init is not None else eval_friction_fn(d_lo)
        def_curr = f_curr.total_bill - (prior_paid + d_lo)
        if def_curr <= 1e-5:
            if def_curr > 0.0 and d_lo < d_hi:
                d_nudge = min(d_hi, d_lo + max(4.0 * def_curr, 2e-5))
                f_nudge = eval_friction_fn(d_nudge)
                if f_nudge.total_bill - (prior_paid + d_nudge) <= 0.0:
                    return d_nudge, f_nudge
            return d_lo, f_curr

        d_curr = d_lo
        for step_idx in range(512):
            d_next_raw = d_curr + def_curr
            if d_next_raw > d_hi + 1e-5:
                f_hi = eval_friction_fn(d_hi)
                last_hi_eval[0] = (d_hi, f_hi)
                if f_hi.total_bill - (prior_paid + d_hi) <= 1e-4:
                    return d_hi, f_hi
                return None

            d_next = min(d_hi, d_next_raw)
            f_next = eval_friction_fn(d_next)
            def_next = f_next.total_bill - (prior_paid + d_next)
            if def_next <= 1e-5:
                if def_next < -1e-4:
                    return _bisect_monotone_bracket(d_curr, d_next, d_next, f_next)
                if def_next > 0.0 and d_next < d_hi:
                    d_nudge = min(d_hi, d_next + max(4.0 * def_next, 2e-5))
                    f_nudge = eval_friction_fn(d_nudge)
                    if f_nudge.total_bill - (prior_paid + d_nudge) <= 0.0:
                        return d_nudge, f_nudge
                return d_next, f_next

            if step_idx >= 1 and 0.0 < def_next < 0.999 * def_curr and (d_next - d_curr) > 1e-7:
                m_local = (f_next.total_bill - f_curr.total_bill) / (d_next - d_curr)
                if 0.0 <= m_local < 0.995:
                    d_sec = d_next + def_next / (1.0 - m_local)
                    if d_next < d_sec <= d_hi:
                        f_sec = eval_friction_fn(d_sec)
                        def_sec = f_sec.total_bill - (prior_paid + d_sec)
                        no_aca_cliff = not (f_next.aca_subsidy > 0.0 and f_sec.aca_subsidy == 0.0) and not (
                            f_next.health_cost == 0.0 and f_sec.health_cost > 0.0
                        )
                        no_irmaa_cliff = f_sec.irmaa_tier <= f_next.irmaa_tier
                        no_pen_cliff = (f_sec.penalty - f_next.penalty) <= (0.10 * (d_sec - d_next) + 0.50)
                        no_slope_jump = (f_sec.total_bill - f_next.total_bill) <= 0.999 * (d_sec - d_next)
                        if no_aca_cliff and no_irmaa_cliff and no_pen_cliff and no_slope_jump:
                            if def_sec <= 0.0:
                                return (d_sec, f_sec) if def_sec >= -1e-5 else _bisect_monotone_bracket(d_next, d_sec, d_sec, f_sec)
                            if def_sec < 0.90 * def_next:
                                d_mid_s = 0.5 * (d_next + d_sec)
                                f_mid_s = eval_friction_fn(d_mid_s)
                                def_mid_s = f_mid_s.total_bill - (prior_paid + d_mid_s)
                                mid_ok = (
                                    def_mid_s > 0.0
                                    and (f_mid_s.total_bill - f_next.total_bill)
                                    <= 0.995 * (d_mid_s - d_next)
                                    and (f_sec.total_bill - f_mid_s.total_bill)
                                    <= 0.995 * (d_sec - d_mid_s)
                                )
                                if mid_ok:
                                    d_next, f_next, def_next = d_sec, f_sec, def_sec
            elif step_idx >= 16 and def_next >= 0.998 * def_curr and d_next < d_hi:
                # Continuous >= 100% marginal friction band (e.g., VT/MN SS phase-out + SS torpedo + ACA + 72t):
                # verify smooth `slope >= 0.998` (and `<= 1.50`, ruling out discrete cliffs) across 4 sub-steps
                # so `deficit > 0` holds across the entire sub-interval.
                span_j = min(d_hi - d_next, min(250.0, max(1.0, 4.0 * def_next)))
                if span_j > def_next:
                    prev_d_j = d_next
                    prev_b_j = f_next.total_bill
                    all_steep = True
                    last_f_j = f_next
                    for q_idx in (1, 2, 3, 4):
                        q_d = d_next + (span_j * q_idx) / 4.0
                        q_f = eval_friction_fn(q_d)
                        dq = q_d - prev_d_j
                        db = q_f.total_bill - prev_b_j
                        if not (0.998 * dq <= db <= 1.50 * dq) or (
                            q_f.total_bill - (prior_paid + q_d) <= 0.0
                        ):
                            all_steep = False
                            break
                        prev_d_j = q_d
                        prev_b_j = q_f.total_bill
                        last_f_j = q_f
                    if all_steep:
                        d_jump = d_next + span_j
                        d_next = d_jump
                        f_next = last_f_j
                        def_next = last_f_j.total_bill - (prior_paid + d_jump)

            d_curr, f_curr, def_curr = d_next, f_next, def_next

        f_hi = eval_friction_fn(d_hi)
        if f_hi.total_bill - (prior_paid + d_hi) <= 1e-4:
            return _bisect_monotone_bracket(d_curr, d_hi, d_hi, f_hi, iters=36)
        return None

    if medicaid_split_draw is not None and 0.0 < medicaid_split_draw < max_draw:
        eff_slope = max(1e-9, float(medicaid_magi_slope))
        pre_eps = max(1e-8 / eff_slope, abs(medicaid_split_draw) * 1e-12)
        post_eps = max(1e-3 / eff_slope, abs(medicaid_split_draw) * 1e-10)
        d_pre_med = max(0.0, medicaid_split_draw - pre_eps)
        if d_pre_med > 0.0:
            res_pre = _solve_monotone_bill_segment(0.0, d_pre_med, f_init=f_at_zero)
            if res_pre is not None:
                return res_pre[0], res_pre[1], True

        d_post_med = min(max_draw, medicaid_split_draw + post_eps)
        f_post = eval_friction_fn(d_post_med)
        if f_post.total_bill - (prior_paid + d_post_med) <= 1e-5:
            best_m, best_f = _bisect_monotone_bracket(
                d_pre_med, d_post_med, d_post_med, f_post, iters=32
            )
            return best_m, best_f, True

        res_post = _solve_monotone_bill_segment(d_post_med, max_draw, f_init=f_post)
        if res_post is not None:
            return res_post[0], res_post[1], True

        cached_hi = last_hi_eval[0]
        f_max = cached_hi[1] if (cached_hi is not None and cached_hi[0] == max_draw) else eval_friction_fn(max_draw)
        return max_draw, f_max, (f_max.total_bill - (prior_paid + max_draw) <= 1e-4)

    res_single = _solve_monotone_bill_segment(0.0, max_draw, f_init=f_at_zero)
    if res_single is not None:
        return res_single[0], res_single[1], True

    cached_hi = last_hi_eval[0]
    f_max = cached_hi[1] if (cached_hi is not None and cached_hi[0] == max_draw) else eval_friction_fn(max_draw)
    return max_draw, f_max, (f_max.total_bill - (prior_paid + max_draw) <= 1e-4)


def execute_annual_decumulation_step_once(
    state: AccountState,
    year_inputs: YearCashFlowInputs,
    profile: TaxPlanningProfile,
) -> Tuple[AccountState, AnnualTrajectoryRow]:
    """Single-pass annual statutory decumulation evaluator prior to voluntary-conversion affordability clamping."""
    if year_inputs.age < 0:
        raise ValueError(f"year_inputs.age must be non-negative, got {year_inputs.age}.")
    age = year_inputs.age
    is_mfj_struct = profile.is_mfj
    eff_fs, eff_hh_size, stat_age, stat_birth_year, prim_alive, sp_alive = profile.survivor_status_at(age)
    is_survivor_single = bool(is_mfj_struct and (prim_alive != sp_alive))
    eff_spouse_diff = (
        profile.eff_spouse_age_diff if (is_mfj_struct and not is_survivor_single) else 0
    )
    spouse_age = (
        year_inputs.spouse_age
        if year_inputs.spouse_age is not None
        else profile.spouse_age_at(age)
    )
    num_seniors = (
        year_inputs.num_seniors_override
        if year_inputs.num_seniors_override is not None
        else profile.num_seniors_at_age(age)
    )

    start_trad_bal = state.trad_bal
    start_trad_primary = state.trad_primary_bal
    start_trad_younger = state.trad_younger_bal
    start_roth_bal = state.roth_bal
    start_hsa_bal = state.hsa_bal
    start_taxable_bal = state.taxable_bal
    start_taxable_basis = state.taxable_basis
    start_ben_trad_bal = state.ben_trad_bal
    start_ben_roth_bal = state.ben_roth_bal

    active_state_yr, _ = resolve_active_state_for_year(
        base_state=profile.state,
        future_state=profile.future_state,
        future_state_year=profile.future_state_year,
        tax_year=year_inputs.year,
    )
    base_sched_a = profile.schedule_a_for_year(
        year_inputs.year, override=year_inputs.schedule_a_override
    )

    uniform_input_returns = (
        abs(year_inputs.r_trad - year_inputs.r_roth) <= 1e-12
        and abs(year_inputs.r_trad - year_inputs.r_taxable) <= 1e-12
    )
    if profile.uses_sleeve_asset_location and uniform_input_returns:
        loc_res = allocate_household_sleeves_across_buckets(
            trad_bal=start_trad_bal, roth_bal=start_roth_bal + start_hsa_bal, taxable_bal=start_taxable_bal,
            r_portfolio=year_inputs.r_trad, w_stock=profile.w_stock, w_bond=profile.w_bond, w_cash=profile.w_cash,
            r_bond=profile.r_bond, r_cash=profile.r_cash,
            y_bond=(profile.y_bond if profile.y_bond is not None else 0.0),
            y_cash=(profile.y_cash if profile.y_cash is not None else 0.0),
            y_stock_div=profile.y_stock_div, mode=profile.asset_location_mode,
        )
        eff_r_trad, eff_r_roth, eff_r_taxable = float(loc_res.r_trad_eff), float(loc_res.r_roth_eff), float(loc_res.r_taxable_eff)
        eff_r_hsa = eff_r_roth
        eff_interest = (
            year_inputs.taxable_interest if year_inputs.taxable_interest is not None
            else (float(loc_res.taxable_ordinary_interest) if (profile.y_bond is not None or profile.y_cash is not None) else profile.compute_taxable_interest(start_taxable_bal, eff_r_taxable))
        )
        eff_qual_div = year_inputs.taxable_qualified_dividends if year_inputs.taxable_qualified_dividends is not None else float(loc_res.taxable_qualified_dividends)
    else:
        eff_r_trad, eff_r_roth, eff_r_hsa, eff_r_taxable = year_inputs.r_trad, year_inputs.r_roth, year_inputs.r_roth, year_inputs.r_taxable
        eff_interest = year_inputs.taxable_interest if year_inputs.taxable_interest is not None else profile.compute_taxable_interest(start_taxable_bal, eff_r_taxable)
        eff_qual_div = (
            year_inputs.taxable_qualified_dividends if year_inputs.taxable_qualified_dividends is not None
            else (start_taxable_bal * profile.w_stock * profile.y_stock_div if profile.y_stock_div > 0.0 else 0.0)
        )

    eff_pension = year_inputs.pension_income
    eff_supp = year_inputs.supplemental_income
    eff_other_income = eff_pension + eff_supp
    eff_nontaxable_inflow = year_inputs.nontaxable_inflow
    ss_income = year_inputs.ss_income
    target_spend = year_inputs.target_spend
    year_med_outflow = max(0.0, float(year_inputs.medical_outflow))

    # 1. Account-level investment returns & standardized interest basis step-up
    eff_start_prim = start_trad_primary if is_mfj_struct else start_trad_bal
    eff_start_yng = start_trad_younger if is_mfj_struct else 0.0
    if is_mfj_struct:
        eff_start_emp_prim = (
            min(eff_start_prim, max(0.0, float(state.trad_primary_emp_bal)))
            if state.trad_primary_emp_bal is not None
            else min(
                eff_start_prim,
                max(
                    year_inputs.primary_rmd_exempt_bal,
                    eff_start_prim * profile.primary_qcd_ineligible_share,
                ),
            )
        )
        eff_start_emp_yng = (
            min(eff_start_yng, max(0.0, float(state.trad_younger_emp_bal)))
            if state.trad_younger_emp_bal is not None
            else min(
                eff_start_yng,
                max(
                    year_inputs.younger_rmd_exempt_bal,
                    eff_start_yng * profile.younger_qcd_ineligible_share,
                ),
            )
        )
    else:
        raw_emp_single = (
            float(state.trad_primary_emp_bal or 0.0) + float(state.trad_younger_emp_bal or 0.0)
            if (state.trad_primary_emp_bal is not None or state.trad_younger_emp_bal is not None)
            else max(
                year_inputs.primary_rmd_exempt_bal,
                eff_start_prim * profile.primary_qcd_ineligible_share,
            )
        )
        eff_start_emp_prim = min(eff_start_prim, max(0.0, raw_emp_single))
        eff_start_emp_yng = 0.0
    t_primary_grown = max(0.0, eff_start_prim * (1.0 + eff_r_trad))
    t_younger_grown = max(0.0, eff_start_yng * (1.0 + eff_r_trad))
    emp_primary_grown = min(t_primary_grown, max(0.0, eff_start_emp_prim * (1.0 + eff_r_trad)))
    emp_younger_grown = min(t_younger_grown, max(0.0, eff_start_emp_yng * (1.0 + eff_r_trad)))
    curr_trad = t_primary_grown + t_younger_grown
    curr_roth = max(0.0, start_roth_bal * (1.0 + eff_r_roth))
    grown_roth_8606 = curr_roth
    curr_hsa = max(0.0, start_hsa_bal * (1.0 + eff_r_hsa))
    curr_taxable = max(0.0, start_taxable_bal * (1.0 + eff_r_taxable))
    curr_basis = (
        0.0
        if (curr_taxable <= 1e-9 and eff_nontaxable_inflow <= 0.0)
        else (max(0.0, start_taxable_basis) + eff_interest + eff_qual_div)
    )

    if eff_nontaxable_inflow > 0.0:
        curr_taxable += eff_nontaxable_inflow
        curr_basis += eff_nontaxable_inflow
    if curr_taxable <= 1e-9:
        curr_basis = 0.0

    # 2 & 3. Resolve per-owner ages, IRC §408(d)(8) QCDs, and SECURE 2.0 RMDs
    owner_age_prim = stat_age if is_survivor_single else age
    owner_age_yng = (
        stat_age
        if is_survivor_single
        else (spouse_age if spouse_age is not None else age)
    )
    # IRC §72(t)(2)(A)(ii): death distributions from a deceased IRA owner's account are exempt
    # from the 10% early withdrawal tax regardless of surviving beneficiary age.
    pen_age_prim = ROTH_PENALTY_FREE_AGE if not prim_alive else owner_age_prim
    pen_age_yng = ROTH_PENALTY_FREE_AGE if (is_mfj_struct and not sp_alive) else owner_age_yng

    (
        actual_qcd_prim,
        actual_qcd_yng,
        qcd_fallback_spend,
        forced_rmd_primary,
        forced_rmd_younger,
        t_primary_after_rmd,
        t_younger_after_rmd,
        emp_primary_after_rmd,
        emp_younger_after_rmd,
    ) = compute_personal_qcd_and_rmd_step(
        t_primary_grown=t_primary_grown,
        t_younger_grown=t_younger_grown,
        eff_start_prim=eff_start_prim,
        eff_start_yng=eff_start_yng,
        age=age,
        spouse_age=spouse_age,
        profile=profile,
        planned_qcd_primary=year_inputs.planned_qcd_primary,
        planned_qcd_younger=year_inputs.planned_qcd_younger,
        primary_qcd_ytd=year_inputs.primary_qcd_ytd,
        younger_qcd_ytd=year_inputs.younger_qcd_ytd,
        primary_rmd_ytd=year_inputs.primary_rmd_ytd,
        younger_rmd_ytd=year_inputs.younger_rmd_ytd,
        primary_emp_rmd_ytd=year_inputs.primary_emp_rmd_ytd,
        younger_emp_rmd_ytd=year_inputs.younger_emp_rmd_ytd,
        primary_roth_converted_ytd=year_inputs.primary_roth_converted_ytd,
        younger_roth_converted_ytd=year_inputs.younger_roth_converted_ytd,
        primary_sepp_ytd=year_inputs.primary_sepp_ytd,
        younger_sepp_ytd=year_inputs.younger_sepp_ytd,
        primary_rmd_exempt_bal=year_inputs.primary_rmd_exempt_bal,
        younger_rmd_exempt_bal=year_inputs.younger_rmd_exempt_bal,
        primary_rmd_base_override=year_inputs.primary_rmd_base_override,
        younger_rmd_base_override=year_inputs.younger_rmd_base_override,
        primary_emp_rmd_base_override=year_inputs.primary_emp_rmd_base_override,
        younger_emp_rmd_base_override=year_inputs.younger_emp_rmd_base_override,
        emp_primary_grown=emp_primary_grown,
        emp_younger_grown=emp_younger_grown,
        eff_start_emp_prim=eff_start_emp_prim,
        eff_start_emp_yng=eff_start_emp_yng,
        apply_ytd_offsets=year_inputs.apply_ytd_offsets,
        return_employer_split=True,
    )
    actual_qcd = actual_qcd_prim + actual_qcd_yng
    living_target_spend = target_spend + qcd_fallback_spend
    full_target_spend = living_target_spend + actual_qcd

    guaranteed_inflow = ss_income + eff_other_income
    excess_inflow = 0.0
    if guaranteed_inflow >= living_target_spend:
        excess_inflow = guaranteed_inflow - living_target_spend
        cash_needed = 0.0
    else:
        cash_needed = living_target_spend - guaranteed_inflow

    personal_forced_rmd = forced_rmd_primary + forced_rmd_younger
    curr_trad = t_primary_after_rmd + t_younger_after_rmd

    excess_rmd = 0.0
    if personal_forced_rmd >= cash_needed:
        excess_rmd = personal_forced_rmd - cash_needed
        cash_needed = 0.0
    else:
        cash_needed -= personal_forced_rmd

    # 3a. Beneficiary (Inherited) IRA per-account growth, Table I / Year-10 mandatory RMDs,
    #     and Earliest-Deadline-First voluntary Beneficiary Traditional draw (0% early penalty)
    ben_yr_off = (
        0
        if (year_inputs.apply_ytd_offsets or year_inputs.ben_rmd_base_overrides is not None)
        else 1
    )
    (
        ben_records,
        ben_mand_rmd,
        ben_vol_draw,
        ben_roth_mand,
        curr_ben_trad,
        curr_ben_roth,
    ) = step_beneficiary_accounts(
        state=state,
        profile=profile,
        tax_year=year_inputs.year,
        r_trad=eff_r_trad,
        r_roth=eff_r_roth,
        planned_ben_trad_withdrawal=year_inputs.planned_ben_trad_withdrawal,
        ben_rmd_base_overrides=year_inputs.ben_rmd_base_overrides,
        year_offset=ben_yr_off,
    )
    forced_rmd = personal_forced_rmd + ben_mand_rmd
    ben_cash_release = ben_mand_rmd + ben_vol_draw + ben_roth_mand
    ben_for_spend = min(ben_cash_release, cash_needed)
    cash_needed -= ben_for_spend
    excess_ben_cash = max(0.0, ben_cash_release - ben_for_spend)

    # 3b. Mandatory per-owner Rule 72(t) SEPP distributions + proactive DP Bridge Traditional draw
    eff_prim_sepp = (
        year_inputs.primary_sepp_schedule if (profile.enable_sepp and prim_alive) else None
    )
    eff_yng_sepp = (
        year_inputs.spouse_sepp_schedule
        if (profile.enable_sepp and is_mfj_struct and sp_alive)
        else None
    )
    req_sepp_prim = (
        eff_prim_sepp.required_distribution(
            owner_age_prim, t_primary_after_rmd, ytd_withdrawn=year_inputs.primary_sepp_ytd
        )
        if eff_prim_sepp is not None
        else 0.0
    )
    req_sepp_yng = (
        eff_yng_sepp.required_distribution(
            owner_age_yng, t_younger_after_rmd, ytd_withdrawn=year_inputs.younger_sepp_ytd
        )
        if eff_yng_sepp is not None
        else 0.0
    )
    mandatory_sepp_total = req_sepp_prim + req_sepp_yng

    desired_proactive_trad = max(
        mandatory_sepp_total, max(0.0, year_inputs.planned_trad_withdrawal - personal_forced_rmd)
    )
    proactive_trad = min(curr_trad, desired_proactive_trad)
    curr_trad = max(0.0, curr_trad - proactive_trad)
    proactive_for_spend = min(proactive_trad, cash_needed)
    cash_needed -= proactive_for_spend
    excess_proactive_trad = max(0.0, proactive_trad - proactive_for_spend)

    min_roth_pen_age = (
        min(pen_age_prim, pen_age_yng) if (is_mfj_struct and not is_survivor_single) else pen_age_prim
    )
    max_roth_pen_age = (
        max(pen_age_prim, pen_age_yng) if (is_mfj_struct and not is_survivor_single) else pen_age_prim
    )
    any_owner_alive = bool(prim_alive or (is_mfj_struct and sp_alive))
    max_hsa_age = (
        (max(age, spouse_age if spouse_age is not None else age) if (is_mfj_struct and not is_survivor_single) else stat_age)
        if any_owner_alive
        else SENIOR_AGE
    )
    hsa_under_65 = max_hsa_age < SENIOR_AGE
    has_tracked_roth_basis = state.roth_contrib_basis is not None or bool(state.unseasoned_conversions)
    avail_seasoned_roth_0 = (
        (
            max(0.0, float(state.roth_contrib_basis or 0.0))
            + sum(
                float(c_amt)
                for c_yr, c_amt in state.unseasoned_conversions
                if (year_inputs.year - int(c_yr)) >= 5
            )
        )
        if has_tracked_roth_basis
        else grown_roth_8606
    )

    preserve_stepup = year_inputs.preserve_taxable_for_stepup
    cap4_zero_tax = 0.0
    pf_roth_cap_4 = 0.0
    if preserve_stepup and cash_needed > 0.0:
        est_conv_4 = min(curr_trad, max(0.0, year_inputs.planned_conversion))
        cap4_zero_tax = compute_zero_tax_taxable_harvest_cap(
            curr_taxable=curr_taxable, curr_basis=curr_basis,
            base_gross_ord=(
                forced_rmd + ben_vol_draw + proactive_for_spend + excess_proactive_trad
                + est_conv_4 + eff_other_income + eff_interest
                + year_inputs.realized_ordinary_income_ytd + year_inputs.non_retirement_ordinary_income
            ),
            taxable_interest=eff_interest, existing_ltcg=eff_qual_div, ss_income=ss_income,
            eff_fs=eff_fs, eff_hh_size=eff_hh_size, num_seniors=num_seniors,
            active_state=active_state_yr, cal_year=year_inputs.year, profile=profile,
            r_roth=eff_r_roth, base_sched_a=base_sched_a,
        )
        pf_roth_cap_4 = (
            curr_roth
            if (min_roth_pen_age >= ROTH_PENALTY_FREE_AGE or not has_tracked_roth_basis)
            else min(curr_roth, avail_seasoned_roth_0)
        )

    # 4. Spending Drawdown Waterfall (delegated to `execute_step4_spending_drawdown`)
    # Intentional simplification (<1% impact): Taxable sales realize account-wide proportional
    # Average Cost basis (1 - curr_basis / curr_taxable) to preserve pure-register parsimony
    # without SpecID/HIFO tax-lot ledgers.
    (
        cash_needed, curr_hsa, curr_taxable, curr_basis, curr_roth, curr_ben_roth,
        curr_ben_trad, curr_trad, ben_vol_draw, w_taxable, w_roth, w_hsa_med,
        w_hsa_nonmed, draw_trad_spend, realized_ltcg, rem_med_outflow,
    ) = execute_step4_spending_drawdown(
        cash_needed=cash_needed, curr_hsa=curr_hsa, year_med_outflow=year_med_outflow,
        curr_taxable=curr_taxable, curr_basis=curr_basis, curr_roth=curr_roth,
        curr_ben_roth=curr_ben_roth, curr_ben_trad=curr_ben_trad, curr_trad=curr_trad,
        ben_records=ben_records, ben_vol_draw=ben_vol_draw,
        preserve_taxable_for_stepup=preserve_stepup, zero_tax_taxable_cap=cap4_zero_tax,
        penalty_free_roth_cap=pf_roth_cap_4,
    )
    w_hsa = w_hsa_med + w_hsa_nonmed
    w_trad = proactive_for_spend + excess_proactive_trad + draw_trad_spend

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
    older_partner_after_rmd = t_younger_after_rmd if older_is_spouse else t_primary_after_rmd
    eff_younger_share_grown = (
        (t_younger_after_rmd / (t_primary_after_rmd + t_younger_after_rmd))
        if (is_mfj_struct and not is_survivor_single and (t_primary_after_rmd + t_younger_after_rmd) > 0.0)
        else 0.0
    )
    use_legacy_scalar_sepp = bool(
        profile.enable_sepp
        and year_inputs.sepp_limit > 0.0
        and year_inputs.primary_sepp_schedule is None
        and year_inputs.spouse_sepp_schedule is None
    )

    def _eval_step_friction(
        gross_ordinary_income: float,
        realized_ltcg: float,
        total_trad_withdrawal: float,
        conv_amount: float,
        total_roth_draw: float = 0.0,
        hsa_nonmed_draw: float = 0.0,
        hsa_oop_med_used: float = 0.0,
    ) -> FrictionState:
        r8606 = evaluate_form_8606_roth_step(
            cal_year=year_inputs.year,
            start_roth_contrib_basis=state.roth_contrib_basis,
            start_unseasoned_conversions=state.unseasoned_conversions,
            grown_roth_bal=grown_roth_8606,
            start_roth_bal=start_roth_bal,
            total_roth_draw=total_roth_draw,
            owner_under_60=(max_roth_pen_age < ROTH_PENALTY_FREE_AGE),
            unseasoned_under_60=(min_roth_pen_age < ROTH_PENALTY_FREE_AGE),
            older_owner_age=max_roth_pen_age,
        )
        extra_non_ret_ord = r8606.taxable_roth_earnings + max(0.0, hsa_nonmed_draw)
        extra_pen = (
            r8606.recapture_penalty
            + r8606.earnings_penalty
            + (0.20 * max(0.0, hsa_nonmed_draw) if hsa_under_65 else 0.0)
        )
        eff_sched_a = (
            ScheduleADeductionInputs(
                property_tax=base_sched_a.property_tax,
                mortgage_interest=base_sched_a.mortgage_interest,
                charitable=base_sched_a.charitable,
                medical=max(0.0, base_sched_a.medical - max(0.0, hsa_oop_med_used)),
            )
            if (base_sched_a is not None and base_sched_a.medical > 0.0 and hsa_oop_med_used > 0.0)
            else base_sched_a
        )
        common_kw: Dict[str, Any] = {
            "gross_ordinary_income": gross_ordinary_income + extra_non_ret_ord,
            "realized_ltcg": realized_ltcg + eff_qual_div,
            "total_trad_withdrawal": total_trad_withdrawal,
            "state": profile.state,
            "taxable_interest": eff_interest,
            "ss_income": ss_income,
            "filing_status": eff_fs,
            "household_size": eff_hh_size,
            "state_tax_rate": profile.state_tax_rate,
            "market_premium": profile.per_person_aca_premium,
            "lookback_magi": year_inputs.lookback_magi,
            "avoid_medicaid": profile.avoid_medicaid,
            "num_seniors": num_seniors,
            "enable_sepp": profile.enable_sepp,
            "spouse_age_diff": eff_spouse_diff,
            "younger_spouse_trad_share": eff_younger_share_grown,
            "primary_trad_available": older_partner_after_rmd,
            "tax_year": year_inputs.year,
            "extend_senior_bonus": profile.extend_senior_bonus,
            "inflation_rate": profile.inflation_rate,
            "non_retirement_ordinary_income": year_inputs.non_retirement_ordinary_income + extra_non_ret_ord,
            "local_tax_rate": profile.local_tax_rate,
            "flat_state_tax_rate_override": profile.flat_state_tax_rate_override,
            "future_state": profile.future_state,
            "future_state_year": profile.future_state_year,
            "schedule_a": eff_sched_a,
            "extend_salt_cap": profile.extend_salt_cap,
        }
        if use_legacy_scalar_sepp:
            base_f = evaluate_annual_friction_state(
                age=stat_age,
                sepp_limit=year_inputs.sepp_limit,
                **common_kw,
            )
        else:
            v_p, v_y, c_p, c_y = allocate_two_owner_trad_flows(
                vol_non_conv=total_trad_withdrawal,
                actual_c=conv_amount,
                t_primary_after_rmd=t_primary_after_rmd,
                t_younger_after_rmd=t_younger_after_rmd,
                owner_age_prim=pen_age_prim,
                owner_age_yng=pen_age_yng,
                prim_sepp=eff_prim_sepp,
                yng_sepp=eff_yng_sepp,
                prefer_spouse_when_tied=older_is_spouse,
                primary_sepp_ytd=year_inputs.primary_sepp_ytd,
                younger_sepp_ytd=year_inputs.younger_sepp_ytd,
                max_conv_prim=year_inputs.max_primary_conversion,
                max_conv_yng=year_inputs.max_younger_conversion,
            )
            base_f = evaluate_annual_friction_state(
                age=stat_age if is_survivor_single else age,
                sepp_limit=0.0,
                primary_sepp_schedule=eff_prim_sepp,
                spouse_sepp_schedule=eff_yng_sepp,
                w_primary_voluntary=v_p,
                w_younger_voluntary=v_y,
                c_primary=c_p,
                c_younger=c_y,
                primary_avail_after_rmd=t_primary_after_rmd,
                younger_avail_after_rmd=t_younger_after_rmd,
                younger_owner_age=pen_age_yng,
                primary_owner_age=pen_age_prim,
                primary_sepp_ytd=year_inputs.primary_sepp_ytd,
                younger_sepp_ytd=year_inputs.younger_sepp_ytd,
                primary_qcd_outflow=actual_qcd_prim,
                younger_qcd_outflow=actual_qcd_yng,
                **common_kw,
            )
        if extra_pen <= 0.0:
            return base_f
        return FrictionState(
            magi=base_f.magi,
            aca_magi=base_f.aca_magi,
            agi=base_f.agi,
            taxable_ss=base_f.taxable_ss,
            fed_tax=base_f.fed_tax,
            state_tax=base_f.state_tax,
            penalty=base_f.penalty + extra_pen,
            total_tax=base_f.total_tax + extra_pen,
            health_cost=base_f.health_cost,
            aca_subsidy=base_f.aca_subsidy,
            irmaa_cost=base_f.irmaa_cost,
            irmaa_tier=base_f.irmaa_tier,
            total_bill=base_f.total_bill + extra_pen,
            marginal_rate=base_f.marginal_rate,
        )

    # Early insolvency check: unable to fund target spending even after exhausting all accounts
    if cash_needed > 0.01:
        vol_prim, vol_yng, _c_p, _c_y = allocate_two_owner_trad_flows(
            vol_non_conv=w_trad,
            actual_c=0.0,
            t_primary_after_rmd=t_primary_after_rmd,
            t_younger_after_rmd=t_younger_after_rmd,
            owner_age_prim=pen_age_prim,
            owner_age_yng=pen_age_yng,
            prim_sepp=eff_prim_sepp,
            yng_sepp=eff_yng_sepp,
            prefer_spouse_when_tied=older_is_spouse,
            primary_sepp_ytd=year_inputs.primary_sepp_ytd,
            younger_sepp_ytd=year_inputs.younger_sepp_ytd,
        )
        w_prim = forced_rmd_primary + vol_prim
        w_yng = forced_rmd_younger + vol_yng
        (
            _dep_ben_bals,
            _dep_ben_rids,
            dep_ben_flows,
            _dep_end_bt,
            _dep_end_br,
            dep_ben_mand,
            dep_ben_vol,
            dep_ben_roth_draw,
        ) = finalize_beneficiary_step(ben_records, depleted=True)
        dep_forced_rmd = personal_forced_rmd + dep_ben_mand

        dep_8606 = evaluate_form_8606_roth_step(
            cal_year=year_inputs.year,
            start_roth_contrib_basis=state.roth_contrib_basis,
            start_unseasoned_conversions=state.unseasoned_conversions,
            grown_roth_bal=grown_roth_8606,
            total_roth_draw=w_roth,
            owner_under_60=(max_roth_pen_age < ROTH_PENALTY_FREE_AGE),
            unseasoned_under_60=(min_roth_pen_age < ROTH_PENALTY_FREE_AGE),
            older_owner_age=max_roth_pen_age,
        )
        fric = _eval_step_friction(
            gross_ordinary_income=(
                dep_forced_rmd
                + dep_ben_vol
                + w_trad
                + eff_other_income
                + eff_interest
                + year_inputs.realized_ordinary_income_ytd
            ),
            realized_ltcg=realized_ltcg,
            total_trad_withdrawal=w_trad,
            conv_amount=0.0,
            total_roth_draw=w_roth,
            hsa_nonmed_draw=w_hsa_nonmed,
            hsa_oop_med_used=w_hsa_med,
        )
        # Note: `w_taxable` already includes `eff_nontaxable_inflow` added to `curr_taxable` in Step 1.
        total_inflows = (
            w_taxable
            + w_roth
            + w_hsa
            + w_trad
            + dep_forced_rmd
            + dep_ben_vol
            + dep_ben_roth_draw
            + eff_other_income
            + ss_income
        )
        avail_spend = max(0.0, total_inflows - fric.total_bill)
        depleted_shortfall = max(0.0, living_target_spend - avail_spend)
        living_actual_spend = max(0.0, living_target_spend - depleted_shortfall)

        zero_state = AccountState.zero(profile.beneficiary_specs)
        return zero_state, AnnualTrajectoryRow(
            year=year_inputs.year, age=age, spouse_age=spouse_age,
            start_trad_bal=start_trad_bal, start_trad_primary_bal=start_trad_primary, start_trad_younger_bal=start_trad_younger,
            start_roth_bal=start_roth_bal, start_taxable_bal=start_taxable_bal, start_taxable_basis=start_taxable_basis,
            r_trad=eff_r_trad, r_roth=eff_r_roth, r_taxable=eff_r_taxable,
            trad_bal=0.0, trad_primary_bal=0.0, trad_younger_bal=0.0, roth_bal=0.0, taxable_bal=0.0, taxable_basis=0.0, total_bal=0.0,
            depleted=True, target_spend=full_target_spend, actual_spend=living_actual_spend + actual_qcd, shortfall=depleted_shortfall,
            ss_income=ss_income, pension_income=eff_pension, supplemental_income=eff_supp,
            nontaxable_inflow=eff_nontaxable_inflow, taxable_interest=eff_interest,
            forced_rmd=dep_forced_rmd, actual_conversion=0.0,
            w_trad=w_trad, w_primary_trad=w_prim, w_younger_trad=w_yng, w_roth=w_roth, w_taxable=w_taxable,
            paid_trad=0.0, paid_roth=0.0, paid_taxable=0.0, taxable_overshoot_redeposit=0.0,
            surplus_deposited_taxable=eff_nontaxable_inflow, pre_tax_contrib=0.0, roth_contrib=0.0, realized_ltcg=realized_ltcg,
            magi=fric.magi, aca_magi=fric.aca_magi, agi=fric.agi, taxable_ss=fric.taxable_ss,
            fed_tax=fric.fed_tax, state_tax=fric.state_tax, penalty=fric.penalty, total_tax=fric.total_tax,
            health_cost=fric.health_cost, aca_subsidy=fric.aca_subsidy, irmaa_cost=fric.irmaa_cost, irmaa_tier=fric.irmaa_tier,
            total_friction=fric.total_bill, marginal_rate=fric.marginal_rate,
            corridor_label=year_inputs.corridor_label or "Insolvent / Plan Depleted",
            capex_net_flow=year_inputs.capex_net_flow,
            start_ben_trad_bal=start_ben_trad_bal, start_ben_roth_bal=start_ben_roth_bal,
            ben_trad_bal=0.0, ben_roth_bal=0.0, ben_mandatory_rmd=dep_ben_mand, ben_voluntary_draw=dep_ben_vol,
            ben_roth_draw=dep_ben_roth_draw, beneficiary_flows=dep_ben_flows,
            qcd_distribution=actual_qcd, qcd_primary=actual_qcd_prim, qcd_younger=actual_qcd_yng,
            start_hsa_bal=start_hsa_bal, hsa_bal=0.0, r_hsa=eff_r_hsa, w_hsa=w_hsa, paid_hsa=0.0,
            hsa_nonmedical_draw=w_hsa_nonmed, taxable_qualified_dividends=eff_qual_div,
            roth_contrib_basis=0.0, roth_recapture_penalty=dep_8606.recapture_penalty,
        )

    # 5a. Voluntary Roth conversion (clamped to remaining Traditional after RMD & spend draw;
    #     credited to Roth AFTER Step 7c so current-year converted principal does not fund tax bills).
    has_conv_cap = year_inputs.max_primary_conversion is not None or year_inputs.max_younger_conversion is not None
    conv_pool = curr_trad
    if has_conv_cap:
        _, _, cp_5a, cy_5a = allocate_two_owner_trad_flows(
            w_trad, curr_trad, t_primary_after_rmd, t_younger_after_rmd, pen_age_prim, pen_age_yng,
            eff_prim_sepp, eff_yng_sepp, older_is_spouse, year_inputs.primary_sepp_ytd,
            year_inputs.younger_sepp_ytd, year_inputs.max_primary_conversion, year_inputs.max_younger_conversion,
        )
        conv_pool = min(curr_trad, cp_5a + cy_5a)
    actual_c = min(conv_pool, max(0.0, year_inputs.planned_conversion))
    curr_trad = max(0.0, curr_trad - actual_c)

    # 5b. Post-waterfall Medicaid floor top-up (when avoid_medicaid is active for pre-65 ACA members)
    #     Never over-draws an owner's active Rule 72(t) SEPP schedule (`non_locked_rem`).
    draw_extra = 0.0
    num_aca = max(0, eff_hh_size - num_seniors)
    household_market_premium = profile.per_person_aca_premium * num_aca
    if (
        profile.avoid_medicaid
        and num_aca > 0
        and household_market_premium > 0.0
        and eff_fs != FILING_STATUS_MARRIED_SEP
        and curr_trad > 0.0
    ):
        prim_locked_5b = bool(eff_prim_sepp is not None and eff_prim_sepp.is_in_lock_in(owner_age_prim))
        yng_locked_5b = bool(eff_yng_sepp is not None and eff_yng_sepp.is_in_lock_in(owner_age_yng))
        non_locked_cap = (
            (0.0 if prim_locked_5b else t_primary_after_rmd)
            + (0.0 if yng_locked_5b else t_younger_after_rmd)
        )
        cap_5b = max(0.0, conv_pool - actual_c) if (has_conv_cap and actual_c > 0.0) else curr_trad
        avail_for_topup = min(curr_trad, cap_5b, max(0.0, non_locked_cap - (w_trad - mandatory_sepp_total) - actual_c))
        if avail_for_topup > 0.0:
            medicaid_threshold = calculate_medicaid_magi_threshold(eff_hh_size, active_state_yr)
            pre5b_8606 = evaluate_form_8606_roth_step(
                cal_year=year_inputs.year,
                start_roth_contrib_basis=state.roth_contrib_basis,
                start_unseasoned_conversions=state.unseasoned_conversions,
                grown_roth_bal=grown_roth_8606,
                total_roth_draw=w_roth,
                owner_under_60=(max_roth_pen_age < ROTH_PENALTY_FREE_AGE),
                unseasoned_under_60=(min_roth_pen_age < ROTH_PENALTY_FREE_AGE),
                older_owner_age=max_roth_pen_age,
            )
            proj_magi = (
                forced_rmd
                + ben_vol_draw
                + actual_c
                + w_trad
                + eff_other_income
                + eff_interest
                + year_inputs.realized_ordinary_income_ytd
                + pre5b_8606.taxable_roth_earnings
                + w_hsa_nonmed
                + ss_income
                + realized_ltcg
                + eff_qual_div
            )
            if proj_magi < medicaid_threshold:
                rem_shortfall = max(0.0, (medicaid_threshold + profile.medicaid_margin) - proj_magi)
                draw_extra = min(avail_for_topup, rem_shortfall)
                w_trad += draw_extra
                curr_trad = max(0.0, curr_trad - draw_extra)

    # 6 & 7. Statutory Tax / Healthcare Evaluation & Iterative Friction Settlement
    curr_gross_ord = (
        forced_rmd
        + ben_vol_draw
        + actual_c
        + w_trad
        + eff_other_income
        + eff_interest
        + year_inputs.realized_ordinary_income_ytd
    )
    curr_total_ltcg = realized_ltcg
    curr_trad_w = w_trad
    paid_from_inflow = 0.0
    paid_hsa_med = 0.0
    paid_hsa_nonmed = 0.0
    paid_taxable = 0.0
    paid_roth = 0.0
    paid_trad = 0.0
    paid_ben_extra = 0.0
    taxable_overshoot_redeposit = 0.0
    overshoot_7c = 0.0
    overshoot_7c2 = 0.0
    overshoot_7d = 0.0
    overshoot_7e = 0.0
    inflow_cash_buffer = excess_inflow + excess_rmd + excess_ben_cash
    trad_cash_buffer = excess_proactive_trad + draw_extra

    def _calc_fric(
        g_ord: float,
        ltcg_v: float,
        trad_w_v: float,
        roth_draw_v: Optional[float] = None,
        hsa_nonmed_v: Optional[float] = None,
        hsa_oop_med_v: Optional[float] = None,
    ) -> FrictionState:
        return _eval_step_friction(
            gross_ordinary_income=g_ord,
            realized_ltcg=ltcg_v,
            total_trad_withdrawal=trad_w_v,
            conv_amount=actual_c,
            total_roth_draw=(w_roth + paid_roth) if roth_draw_v is None else roth_draw_v,
            hsa_nonmed_draw=(w_hsa_nonmed + paid_hsa_nonmed) if hsa_nonmed_v is None else hsa_nonmed_v,
            hsa_oop_med_used=(w_hsa_med + min(rem_med_outflow, paid_hsa_med)) if hsa_oop_med_v is None else hsa_oop_med_v,
        )

    fric = _calc_fric(curr_gross_ord, curr_total_ltcg, curr_trad_w)

    # 7a-0. Settle first from unspent current-year cash inflows (`excess_inflow + excess_rmd`),
    #       then from cash already withdrawn from Traditional (`proactive_trad` / Medicaid floor top-up),
    #       then tax-free from `HSA` up to qualified medical outlays (`fric.health_cost + rem_med_outflow`).
    if fric.total_bill > 1e-4 and inflow_cash_buffer > 0.0:
        draw_inflow = min(inflow_cash_buffer, fric.total_bill)
        paid_from_inflow += draw_inflow
        inflow_cash_buffer -= draw_inflow

    unpaid_7a0 = fric.total_bill - paid_from_inflow
    if unpaid_7a0 > 1e-4 and trad_cash_buffer > 0.0:
        draw_buf = min(trad_cash_buffer, unpaid_7a0)
        paid_trad += draw_buf
        w_trad = max(0.0, w_trad - draw_buf)
        trad_cash_buffer -= draw_buf

    unpaid_hsa0 = fric.total_bill - (paid_from_inflow + paid_trad)
    if unpaid_hsa0 > 1e-4 and curr_hsa > 0.0:
        elig_med_0 = max(0.0, fric.health_cost + rem_med_outflow)
        if elig_med_0 > 0.0:
            draw_hsa0 = min(curr_hsa, unpaid_hsa0, elig_med_0)
            curr_hsa = max(0.0, curr_hsa - draw_hsa0)
            paid_hsa_med += draw_hsa0
            if base_sched_a is not None and base_sched_a.medical > 0.0 and rem_med_outflow > 0.0:
                fric = _calc_fric(curr_gross_ord, curr_total_ltcg, curr_trad_w)

    # 7a. Settle from Taxable brokerage via cliff-safe smallest-valid-root solver
    has_aca_cliff_exposure = (
        num_aca > 0
        and household_market_premium > 0.0
        and eff_fs != FILING_STATUS_MARRIED_SEP
    )
    medicaid_thresh_step7: Optional[float] = None
    has_downward_medicaid_cliff = has_aca_cliff_exposure and (
        profile.avoid_medicaid or active_state_yr in MEDICAID_NON_EXPANSION_STATES
    )
    if has_downward_medicaid_cliff:
        medicaid_thresh_step7 = calculate_medicaid_magi_threshold(eff_hh_size, active_state_yr)

    def _refund_step7_overshoot(rem_over: float) -> None:
        nonlocal paid_roth, curr_roth, paid_hsa_med, curr_hsa, paid_trad, w_trad, trad_cash_buffer
        nonlocal paid_taxable, taxable_overshoot_redeposit, curr_taxable, curr_basis, paid_from_inflow, inflow_cash_buffer
        if rem_over <= 0.0:
            return
        if paid_hsa_med > 0.0:
            ref_h = min(paid_hsa_med, rem_over)
            paid_hsa_med -= ref_h
            curr_hsa += ref_h
            rem_over -= ref_h
        if (
            rem_over > 0.0
            and paid_roth > 0.0
            and (
                not has_tracked_roth_basis
                or min_roth_pen_age >= ROTH_PENALTY_FREE_AGE
                or (w_roth + paid_roth) <= avail_seasoned_roth_0 + 1e-9
            )
        ):
            ref_r = min(paid_roth, rem_over)
            paid_roth -= ref_r
            curr_roth += ref_r
            rem_over -= ref_r
        if rem_over > 0.0 and paid_trad > 0.0:
            ref_t = min(paid_trad, rem_over)
            paid_trad -= ref_t
            w_trad += ref_t
            trad_cash_buffer += ref_t
            rem_over -= ref_t
        if rem_over > 0.0 and paid_taxable > 0.0:
            ref_x = min(paid_taxable, rem_over)
            paid_taxable -= ref_x
            taxable_overshoot_redeposit += ref_x
            curr_taxable += ref_x
            curr_basis += ref_x
            rem_over -= ref_x
        if rem_over > 0.0 and paid_from_inflow > 0.0:
            ref_in = min(paid_from_inflow, rem_over)
            paid_from_inflow -= ref_in
            inflow_cash_buffer += ref_in
            rem_over -= ref_in
        if rem_over > 0.0:
            inflow_cash_buffer += rem_over

    def _solve_step7_with_hsa_cap(
        max_draw: float,
        other_paid: float,
        medicaid_split_draw: Optional[float],
        eval_friction_fn: Any,
        *,
        iters: int = 10,
        medicaid_magi_slope: float = 1.0,
        f_at_zero: Optional[FrictionState] = None,
    ) -> Tuple[float, FrictionState, bool]:
        nonlocal paid_hsa_med, curr_hsa
        if curr_hsa <= 1e-6 and paid_hsa_med <= 1e-6:
            return solve_cliff_safe_smallest_draw(
                max_draw=max_draw, prior_paid=other_paid,
                medicaid_split_draw=medicaid_split_draw, eval_friction_fn=eval_friction_fn,
                medicaid_magi_slope=medicaid_magi_slope, f_at_zero=f_at_zero,
            )
        for iter_idx in range(iters):
            b_draw, b_fric, settled = solve_cliff_safe_smallest_draw(
                max_draw=max_draw, prior_paid=other_paid + paid_hsa_med,
                medicaid_split_draw=medicaid_split_draw, eval_friction_fn=eval_friction_fn,
                medicaid_magi_slope=medicaid_magi_slope,
                f_at_zero=(f_at_zero if iter_idx == 0 else None),
            )
            elig_cap = min(
                b_fric.health_cost + rem_med_outflow,
                max(0.0, b_fric.total_bill - other_paid),
            )
            delta_hsa = min(curr_hsa, max(-paid_hsa_med, elig_cap - paid_hsa_med))
            if abs(delta_hsa) <= 1e-4:
                return b_draw, b_fric, settled
            paid_hsa_med += delta_hsa
            curr_hsa = max(0.0, curr_hsa - delta_hsa)
        return solve_cliff_safe_smallest_draw(
            max_draw=max_draw,
            prior_paid=other_paid + paid_hsa_med,
            medicaid_split_draw=medicaid_split_draw,
            eval_friction_fn=eval_friction_fn,
            medicaid_magi_slope=medicaid_magi_slope,
        )

    def _settle_taxable_slice_7a(max_taxable_slice: float) -> None:
        nonlocal curr_taxable, curr_basis, curr_total_ltcg, paid_taxable, taxable_overshoot_redeposit, fric
        pre_t = curr_taxable
        if max_taxable_slice <= 1e-6 or pre_t <= 1e-6:
            return
        cap_t = min(pre_t, max_taxable_slice)
        pre_b = curr_basis
        pre_ltcg = curr_total_ltcg
        lot_ratio = max(0.0, pre_b / pre_t)
        b_frac = min(1.0, lot_ratio)
        g_frac = max(0.0, 1.0 - b_frac)
        other_p = paid_from_inflow + paid_taxable + paid_roth + paid_trad + paid_ben_extra
        unp_init = fric.total_bill - (other_p + paid_hsa_med)
        if unp_init <= 1e-4:
            return
        if g_frac <= 1e-9:
            d_flat = min(cap_t, unp_init)
            b_flat = min(pre_b, d_flat * lot_ratio)
            curr_taxable = max(0.0, pre_t - d_flat)
            curr_basis = 0.0 if curr_taxable <= 1e-9 else max(0.0, pre_b - b_flat)
            paid_taxable += d_flat
            return
        aca_pre = fric.aca_magi
        med_split = (
            ((medicaid_thresh_step7 - aca_pre) / g_frac)
            if (medicaid_thresh_step7 is not None and aca_pre < medicaid_thresh_step7)
            else None
        )
        best_d, best_f, settled = _solve_step7_with_hsa_cap(
            max_draw=cap_t,
            other_paid=other_p,
            medicaid_split_draw=med_split,
            eval_friction_fn=lambda d_v: _calc_fric(
                curr_gross_ord,
                pre_ltcg + (0.0 if d_v * g_frac < 1e-9 else max(0.0, d_v * g_frac)),
                curr_trad_w,
            ),
            iters=12,
            medicaid_magi_slope=g_frac,
            f_at_zero=fric,
        )
        prior_p = other_p + paid_hsa_med
        d_eff = best_d if settled else cap_t
        b_drawn = d_eff * b_frac
        sec_cg = max(0.0, d_eff - b_drawn)
        curr_total_ltcg = pre_ltcg + (0.0 if sec_cg < 1e-9 else sec_cg)
        fric = best_f
        if settled:
            tot_over = max(0.0, (prior_p + best_d) - best_f.total_bill)
            if tot_over <= 0.01:
                tot_over = 0.0
            over_tax = min(best_d, tot_over)
            _refund_step7_overshoot(max(0.0, tot_over - over_tax))
            curr_taxable = max(0.0, pre_t - best_d) + over_tax
            curr_basis = (
                0.0
                if curr_taxable <= 1e-9
                else max(0.0, pre_b - min(pre_b, best_d * lot_ratio)) + over_tax
            )
            paid_taxable += max(0.0, best_d - over_tax)
            taxable_overshoot_redeposit += over_tax
        else:
            rem_t = max(0.0, pre_t - cap_t)
            curr_taxable = rem_t
            curr_basis = 0.0 if rem_t <= 1e-9 else max(0.0, pre_b - min(pre_b, cap_t * lot_ratio))
            paid_taxable += cap_t

    if preserve_stepup:
        unpaid_pf = fric.total_bill - (
            paid_from_inflow + paid_hsa_med + paid_taxable + paid_roth + paid_trad + paid_ben_extra
        )
        if unpaid_pf > 1e-4 and curr_taxable > 1e-6:
            cap7_zero = compute_zero_tax_taxable_harvest_cap(
                curr_taxable=curr_taxable,
                curr_basis=curr_basis,
                base_gross_ord=curr_gross_ord + year_inputs.non_retirement_ordinary_income,
                taxable_interest=eff_interest,
                existing_ltcg=curr_total_ltcg + eff_qual_div,
                ss_income=ss_income,
                eff_fs=eff_fs,
                eff_hh_size=eff_hh_size,
                num_seniors=num_seniors,
                active_state=active_state_yr,
                cal_year=year_inputs.year,
                profile=profile,
                r_roth=eff_r_roth,
                base_sched_a=base_sched_a,
            )
            if cap7_zero > 1e-6:
                _settle_taxable_slice_7a(cap7_zero)
        unpaid_pf = fric.total_bill - (
            paid_from_inflow + paid_hsa_med + paid_taxable + paid_roth + paid_trad + paid_ben_extra
        )
        if unpaid_pf > 1e-4 and curr_roth > 0.0:
            pf_rem_7 = (
                curr_roth
                if (not has_tracked_roth_basis or min_roth_pen_age >= ROTH_PENALTY_FREE_AGE)
                else min(curr_roth, max(0.0, avail_seasoned_roth_0 - (w_roth + paid_roth)))
            )
            if pf_rem_7 > 0.0:
                d_r7_pf = min(pf_rem_7, unpaid_pf)
                curr_roth = max(0.0, curr_roth - d_r7_pf)
                paid_roth += d_r7_pf
                unpaid_pf -= d_r7_pf
        if unpaid_pf > 1e-4 and curr_ben_roth > 0.0:
            d_br7 = draw_beneficiary_extra(ben_records, ACCOUNT_TYPE_ROTH, unpaid_pf)
            curr_ben_roth = max(0.0, curr_ben_roth - d_br7)
            paid_ben_extra += d_br7

    _settle_taxable_slice_7a(curr_taxable)

    # 7b. Settle any newly created friction from remaining inflow / Traditional cash buffers or newly eligible HSA medical
    unpaid = fric.total_bill - (
        paid_from_inflow + paid_hsa_med + paid_taxable + paid_roth + paid_trad + paid_ben_extra
    )
    if unpaid > 1e-4 and curr_hsa > 0.0:
        add_elig_med = max(0.0, (fric.health_cost + rem_med_outflow) - paid_hsa_med)
        if add_elig_med > 0.0:
            draw_7b_hsa = min(curr_hsa, unpaid, add_elig_med)
            curr_hsa = max(0.0, curr_hsa - draw_7b_hsa)
            paid_hsa_med += draw_7b_hsa
            unpaid = fric.total_bill - (
                paid_from_inflow + paid_hsa_med + paid_taxable + paid_roth + paid_trad + paid_ben_extra
            )
    if unpaid > 1e-4 and inflow_cash_buffer > 0.0:
        draw_7b_in = min(inflow_cash_buffer, unpaid)
        paid_from_inflow += draw_7b_in
        inflow_cash_buffer -= draw_7b_in
        unpaid = fric.total_bill - (
            paid_from_inflow + paid_hsa_med + paid_taxable + paid_roth + paid_trad + paid_ben_extra
        )
    if unpaid > 1e-4 and trad_cash_buffer > 0.0:
        draw_7b = min(trad_cash_buffer, unpaid)
        paid_trad += draw_7b
        w_trad = max(0.0, w_trad - draw_7b)
        trad_cash_buffer -= draw_7b

    # 7c. Settle from pre-conversion Roth balance (with Form 8606 fixed-point when pre-60 exceeds seasoned basis), then Beneficiary Roth
    prior_paid_7c = paid_from_inflow + paid_hsa_med + paid_taxable + paid_trad + paid_ben_extra
    unpaid = fric.total_bill - (prior_paid_7c + paid_roth)
    if unpaid > 1e-4 and curr_roth > 0.0:
        if (
            not has_tracked_roth_basis
            or min_roth_pen_age >= ROTH_PENALTY_FREE_AGE
            or (w_roth + paid_roth + min(curr_roth, unpaid)) <= avail_seasoned_roth_0 + 1e-9
        ):
            draw_7c = min(curr_roth, unpaid)
            curr_roth = max(0.0, curr_roth - draw_7c)
            paid_roth += draw_7c
        else:
            base_roth_7c = paid_roth
            other_paid_7c = paid_from_inflow + paid_taxable + paid_trad + paid_ben_extra + base_roth_7c
            aca_magi_pre_7c = fric.aca_magi
            unseasoned_cushion_7c = max(0.0, avail_seasoned_roth_0 - (w_roth + base_roth_7c))
            med_split_7c = (
                (unseasoned_cushion_7c + (medicaid_thresh_step7 - aca_magi_pre_7c))
                if (medicaid_thresh_step7 is not None and aca_magi_pre_7c < medicaid_thresh_step7)
                else None
            )
            best_d_7c, best_f_7c, settled_7c = _solve_step7_with_hsa_cap(
                max_draw=curr_roth, other_paid=other_paid_7c, medicaid_split_draw=med_split_7c,
                eval_friction_fn=lambda d_val: _calc_fric(
                    curr_gross_ord, curr_total_ltcg, curr_trad_w, roth_draw_v=w_roth + base_roth_7c + d_val
                ),
                f_at_zero=fric,
            )
            draw_7c = curr_roth if not settled_7c else best_d_7c
            curr_roth = max(0.0, curr_roth - draw_7c)
            fric = best_f_7c
            if settled_7c:
                over_7c = max(0.0, (other_paid_7c + paid_hsa_med + draw_7c) - fric.total_bill)
                if over_7c > 0.01:
                    overshoot_7c = min(draw_7c, over_7c)
                    curr_taxable += overshoot_7c
                    curr_basis += overshoot_7c
                    w_roth += overshoot_7c
                    paid_roth += max(0.0, draw_7c - overshoot_7c)
                    _refund_step7_overshoot(max(0.0, over_7c - overshoot_7c))
                else:
                    paid_roth += draw_7c
            else:
                paid_roth += draw_7c

    unpaid = fric.total_bill - (paid_from_inflow + paid_hsa_med + paid_taxable + paid_roth + paid_trad + paid_ben_extra)
    if unpaid > 1e-4 and curr_ben_roth > 0.0:
        draw_7c_ben_roth = draw_beneficiary_extra(ben_records, ACCOUNT_TYPE_ROTH, unpaid)
        curr_ben_roth = max(0.0, curr_ben_roth - draw_7c_ben_roth)
        paid_ben_extra += draw_7c_ben_roth

    # 7c-2. Settle from Beneficiary Traditional via cliff-safe smallest-valid-root solver
    prior_paid_7c2 = paid_from_inflow + paid_hsa_med + paid_taxable + paid_roth + paid_trad + paid_ben_extra
    unpaid = fric.total_bill - prior_paid_7c2
    if unpaid > 1e-4 and curr_ben_trad > 1e-6:
        init_gross_ord_7c2 = curr_gross_ord
        max_draw_7c2 = curr_ben_trad
        aca_magi_pre_7c2 = fric.aca_magi
        med_split_7c2 = (
            (medicaid_thresh_step7 - aca_magi_pre_7c2)
            if (medicaid_thresh_step7 is not None and aca_magi_pre_7c2 < medicaid_thresh_step7)
            else None
        )
        other_paid_7c2 = paid_from_inflow + paid_taxable + paid_roth + paid_trad + paid_ben_extra
        best_draw_bt, best_fric_bt, settled_7c2 = _solve_step7_with_hsa_cap(
            max_draw=max_draw_7c2, other_paid=other_paid_7c2, medicaid_split_draw=med_split_7c2,
            eval_friction_fn=lambda d_val: _calc_fric(init_gross_ord_7c2 + d_val, curr_total_ltcg, curr_trad_w),
            f_at_zero=fric,
        )
        prior_paid_7c2 = other_paid_7c2 + paid_hsa_med
        draw_7c2 = max_draw_7c2 if not settled_7c2 else best_draw_bt
        actual_bt_drawn = draw_beneficiary_extra(ben_records, ACCOUNT_TYPE_TRADITIONAL, draw_7c2)
        curr_ben_trad = max(0.0, curr_ben_trad - actual_bt_drawn)
        ben_vol_draw += actual_bt_drawn
        curr_gross_ord += actual_bt_drawn
        fric = best_fric_bt
        if settled_7c2:
            overshoot_raw_7c2 = max(0.0, (prior_paid_7c2 + actual_bt_drawn) - fric.total_bill)
            if overshoot_raw_7c2 > 0.01:
                overshoot_7c2 = min(actual_bt_drawn, overshoot_raw_7c2)
                curr_taxable += overshoot_7c2
                curr_basis += overshoot_7c2
                paid_ben_extra += max(0.0, actual_bt_drawn - overshoot_7c2)
                _refund_step7_overshoot(max(0.0, overshoot_raw_7c2 - overshoot_7c2))
            else:
                paid_ben_extra += actual_bt_drawn
        else:
            paid_ben_extra += actual_bt_drawn

    # 7d. Settle from Traditional via cliff-safe smallest-valid-root solver
    prior_paid_7d = paid_from_inflow + paid_hsa_med + paid_taxable + paid_roth + paid_trad + paid_ben_extra
    unpaid = fric.total_bill - prior_paid_7d
    if unpaid > 1e-4 and curr_trad > 1e-6:
        init_gross_ord = curr_gross_ord
        init_trad_w = curr_trad_w
        max_draw = min(curr_trad, max(0.0, conv_pool - actual_c - draw_extra)) if (has_conv_cap and actual_c > 0.0) else curr_trad
        aca_magi_pre_7d = fric.aca_magi
        med_split_7d = (
            (medicaid_thresh_step7 - aca_magi_pre_7d)
            if (medicaid_thresh_step7 is not None and aca_magi_pre_7d < medicaid_thresh_step7)
            else None
        )
        other_paid_7d = paid_from_inflow + paid_taxable + paid_roth + paid_trad + paid_ben_extra
        best_draw, best_fric, settled_7d = _solve_step7_with_hsa_cap(
            max_draw=max_draw, other_paid=other_paid_7d, medicaid_split_draw=med_split_7d,
            eval_friction_fn=lambda d_val: _calc_fric(init_gross_ord + d_val, curr_total_ltcg, init_trad_w + d_val),
            f_at_zero=fric,
        )
        prior_paid_7d = other_paid_7d + paid_hsa_med
        if not settled_7d:
            draw_7d = max_draw
            curr_trad = max(0.0, curr_trad - draw_7d)
            paid_trad += draw_7d
            curr_trad_w += draw_7d
            curr_gross_ord += draw_7d
            fric = best_fric
        else:
            draw_7d = best_draw
            curr_trad = max(0.0, curr_trad - draw_7d)
            curr_trad_w += draw_7d
            curr_gross_ord += draw_7d
            fric = best_fric
            overshoot_raw = max(0.0, (prior_paid_7d + draw_7d) - fric.total_bill)
            if overshoot_raw > 0.01:
                overshoot_7d = min(draw_7d, overshoot_raw)
                curr_taxable += overshoot_7d
                curr_basis += overshoot_7d
                w_trad += overshoot_7d
                paid_trad += max(0.0, draw_7d - overshoot_7d)
                _refund_step7_overshoot(max(0.0, overshoot_raw - overshoot_7d))
            else:
                paid_trad += draw_7d

    # 7e. Non-HSA buckets exhausted: enforce IRC §223(f) medical-expense ceiling on `paid_hsa_med`,
    #     reclaim any 100%-basis Step 7 overshoot cash before penalty-bearing HSA draws,
    #     top up any newly eligible medical HSA, then settle residual bill from non-medical HSA (IRC §223(f)(2))
    max_elig_med_7e = max(0.0, fric.health_cost + rem_med_outflow)
    if paid_hsa_med > max_elig_med_7e + 1e-6:
        ex_med_7e = paid_hsa_med - max_elig_med_7e
        paid_hsa_med = max_elig_med_7e
        curr_hsa += ex_med_7e
        if base_sched_a is not None and base_sched_a.medical > 0.0 and rem_med_outflow > 0.0:
            fric = _calc_fric(curr_gross_ord, curr_total_ltcg, curr_trad_w)
            max_elig_med_7e = max(0.0, fric.health_cost + rem_med_outflow)

    other_paid_7e = paid_from_inflow + paid_taxable + paid_roth + paid_trad + paid_ben_extra
    unpaid = fric.total_bill - (other_paid_7e + paid_hsa_med)
    if unpaid > 1e-4 and (overshoot_7c > 0.0 or overshoot_7c2 > 0.0 or overshoot_7d > 0.0):
        for tag, ov_amt in (("7c", overshoot_7c), ("7c2", overshoot_7c2), ("7d", overshoot_7d)):
            rec = min(unpaid, ov_amt, curr_taxable) if unpaid > 1e-4 and ov_amt > 0.0 else 0.0
            if rec <= 0.0:
                continue
            curr_taxable, curr_basis = max(0.0, curr_taxable - rec), max(0.0, curr_basis - rec)
            if tag == "7c":
                overshoot_7c, w_roth, paid_roth = overshoot_7c - rec, max(0.0, w_roth - rec), paid_roth + rec
            elif tag == "7c2":
                overshoot_7c2, paid_ben_extra = overshoot_7c2 - rec, paid_ben_extra + rec
            else:
                overshoot_7d, w_trad, paid_trad = overshoot_7d - rec, max(0.0, w_trad - rec), paid_trad + rec
            other_paid_7e += rec
            unpaid = fric.total_bill - (other_paid_7e + paid_hsa_med)
    if unpaid > 1e-4 and curr_hsa > 0.0:
        add_med_7e = max(0.0, max_elig_med_7e - paid_hsa_med)
        if add_med_7e > 0.0:
            d_hsa_m7e = min(curr_hsa, unpaid, add_med_7e)
            curr_hsa = max(0.0, curr_hsa - d_hsa_m7e)
            paid_hsa_med += d_hsa_m7e
            if base_sched_a is not None and base_sched_a.medical > 0.0 and rem_med_outflow > 0.0:
                fric = _calc_fric(curr_gross_ord, curr_total_ltcg, curr_trad_w)
            unpaid = fric.total_bill - (other_paid_7e + paid_hsa_med)

    prior_paid_7e = other_paid_7e + paid_hsa_med
    unpaid = fric.total_bill - prior_paid_7e
    if unpaid > 1e-4 and curr_hsa > 1e-6:
        pool_hsa_7e = curr_hsa + paid_hsa_med
        aca_magi_pre_7e = fric.aca_magi
        med_split_7e = (
            (medicaid_thresh_step7 - aca_magi_pre_7e)
            if (medicaid_thresh_step7 is not None and aca_magi_pre_7e < medicaid_thresh_step7)
            else None
        )
        max_hsa_7e = max(0.0, pool_hsa_7e - paid_hsa_med)
        for _ in range(12):
            max_hsa_7e = max(0.0, pool_hsa_7e - paid_hsa_med)
            best_d_7e, best_f_7e, settled_7e = solve_cliff_safe_smallest_draw(
                max_draw=max_hsa_7e,
                prior_paid=prior_paid_7e,
                medicaid_split_draw=med_split_7e,
                eval_friction_fn=lambda d_val: _calc_fric(
                    curr_gross_ord, curr_total_ltcg, curr_trad_w, hsa_nonmed_v=w_hsa_nonmed + d_val
                ),
            )
            d_eff_7e = max_hsa_7e if not settled_7e else best_d_7e
            elig_cap_7e = min(
                max(0.0, pool_hsa_7e - d_eff_7e),
                best_f_7e.health_cost + rem_med_outflow,
                max(0.0, best_f_7e.total_bill - other_paid_7e),
            )
            if abs(elig_cap_7e - paid_hsa_med) <= 1e-4:
                break
            paid_hsa_med = elig_cap_7e
            prior_paid_7e = other_paid_7e + paid_hsa_med
        else:
            max_hsa_7e = max(0.0, pool_hsa_7e - paid_hsa_med)
            best_d_7e, best_f_7e, settled_7e = solve_cliff_safe_smallest_draw(
                max_draw=max_hsa_7e,
                prior_paid=prior_paid_7e,
                medicaid_split_draw=med_split_7e,
                eval_friction_fn=lambda d_val: _calc_fric(
                    curr_gross_ord, curr_total_ltcg, curr_trad_w, hsa_nonmed_v=w_hsa_nonmed + d_val
                ),
            )
        draw_7e = max_hsa_7e if not settled_7e else best_d_7e
        curr_hsa = max(0.0, pool_hsa_7e - paid_hsa_med - draw_7e)
        paid_hsa_nonmed = draw_7e
        fric = best_f_7e
        if settled_7e:
            over_7e = max(0.0, (prior_paid_7e + draw_7e) - fric.total_bill)
            if over_7e > 0.01:
                overshoot_7e = min(draw_7e, over_7e)
                curr_taxable += overshoot_7e
                curr_basis += overshoot_7e
                w_hsa += overshoot_7e
                w_hsa_nonmed += overshoot_7e
                paid_hsa_nonmed = max(0.0, draw_7e - overshoot_7e)
                _refund_step7_overshoot(max(0.0, over_7e - overshoot_7e))

    paid_hsa = paid_hsa_med + paid_hsa_nonmed
    total_hsa_nonmed = w_hsa_nonmed + paid_hsa_nonmed

    # Credit voluntary Roth conversion to Roth after pre-conversion settlement
    curr_roth += actual_c

    bill_remaining = max(
        0.0, fric.total_bill - (paid_from_inflow + paid_hsa + paid_taxable + paid_roth + paid_trad + paid_ben_extra)
    )
    depleted = bill_remaining > 0.01

    surplus_deposited_taxable = eff_nontaxable_inflow
    if not depleted:
        unspent_cash_buffers = inflow_cash_buffer + trad_cash_buffer
        if unspent_cash_buffers > 0.0:
            curr_taxable += unspent_cash_buffers
            curr_basis += unspent_cash_buffers
        surplus_deposited_taxable = (
            eff_nontaxable_inflow
            + unspent_cash_buffers
            + overshoot_7c
            + overshoot_7c2
            + overshoot_7d
            + overshoot_7e
        )
    else:
        curr_trad = 0.0
        curr_roth = 0.0
        curr_hsa = 0.0
        curr_taxable = 0.0
        curr_basis = 0.0

    (
        next_ben_bals,
        next_ben_rids,
        ben_flows_out,
        end_ben_trad,
        end_ben_roth,
        fin_ben_mand,
        fin_ben_vol,
        fin_ben_roth_draw,
    ) = finalize_beneficiary_step(ben_records, depleted=depleted)
    final_forced_rmd = personal_forced_rmd + fin_ben_mand

    # Standardized real-dollar cost-basis deflation at end of year (preserving IRC §1012 basis on underwater accounts)
    if depleted or curr_taxable <= 1e-9:
        curr_basis = 0.0
    elif profile.inflation_rate > 0.0:
        curr_basis = max(0.0, curr_basis / (1.0 + profile.inflation_rate))
    else:
        curr_basis = max(0.0, curr_basis)

    # Two-account Traditional withdrawal & conversion allocation:
    # Each partner's mandatory RMD and fixed SEPP distribution is deducted strictly from their own
    # Traditional balance; voluntary non-SEPP draws and conversions follow statutory cost priority.
    vol_non_conv = w_trad + paid_trad
    vol_prim, vol_yng, conv_prim, conv_yng = allocate_two_owner_trad_flows(
        vol_non_conv=vol_non_conv,
        actual_c=actual_c,
        t_primary_after_rmd=t_primary_after_rmd,
        t_younger_after_rmd=t_younger_after_rmd,
        owner_age_prim=pen_age_prim,
        owner_age_yng=pen_age_yng,
        prim_sepp=eff_prim_sepp,
        yng_sepp=eff_yng_sepp,
        prefer_spouse_when_tied=older_is_spouse,
        primary_sepp_ytd=year_inputs.primary_sepp_ytd,
        younger_sepp_ytd=year_inputs.younger_sepp_ytd,
        max_conv_prim=year_inputs.max_primary_conversion,
        max_conv_yng=year_inputs.max_younger_conversion,
    )
    rem_prim = max(0.0, t_primary_after_rmd - vol_prim)
    rem_yng = max(0.0, t_younger_after_rmd - vol_yng)
    w_prim = forced_rmd_primary + vol_prim
    w_yng = forced_rmd_younger + vol_yng

    def _evolve_emp_bal(
        t_after_rmd_slot: float, emp_after_rmd_slot: float, vol_slot: float,
        conv_slot: float, req_sepp_slot: float, rmd_exempt_slot: float, has_slot_cap: bool,
    ) -> float:
        ira_after_rmd_slot = max(0.0, t_after_rmd_slot - emp_after_rmd_slot)
        sepp_ira_draw = min(ira_after_rmd_slot, min(vol_slot, req_sepp_slot))
        rem_ira_slot = max(0.0, ira_after_rmd_slot - sepp_ira_draw)
        rem_out_slot = max(0.0, vol_slot + conv_slot - sepp_ira_draw)
        if rmd_exempt_slot > 0.0 or has_slot_cap:
            ira_extra = min(rem_ira_slot, rem_out_slot)
            emp_draw = max(0.0, rem_out_slot - ira_extra)
        else:
            emp_draw = min(emp_after_rmd_slot, rem_out_slot)
        return max(0.0, emp_after_rmd_slot - emp_draw)

    if depleted:
        t_primary_bal = t_younger_bal = next_emp_prim = next_emp_yng = 0.0
        living_actual_spend = max(0.0, living_target_spend - bill_remaining)
        shortfall = max(0.0, living_target_spend - living_actual_spend)
        actual_spend = living_actual_spend + actual_qcd
    else:
        t_primary_bal = max(0.0, rem_prim - conv_prim)
        t_younger_bal = max(0.0, rem_yng - conv_yng)
        next_emp_prim = min(
            t_primary_bal,
            _evolve_emp_bal(
                t_primary_after_rmd, emp_primary_after_rmd, vol_prim, conv_prim,
                req_sepp_prim, year_inputs.primary_rmd_exempt_bal, year_inputs.max_primary_conversion is not None,
            ),
        )
        next_emp_yng = min(
            t_younger_bal,
            _evolve_emp_bal(
                t_younger_after_rmd, emp_younger_after_rmd, vol_yng, conv_yng,
                req_sepp_yng, year_inputs.younger_rmd_exempt_bal, year_inputs.max_younger_conversion is not None,
            ),
        )
        shortfall = 0.0
        actual_spend = full_target_spend

    c_under_60 = (
        (conv_prim if pen_age_prim < ROTH_PENALTY_FREE_AGE else 0.0)
        + (conv_yng if (is_mfj_struct and not is_survivor_single and pen_age_yng < ROTH_PENALTY_FREE_AGE) else 0.0)
    )
    c_60_plus = max(0.0, actual_c - c_under_60)
    final_8606 = evaluate_form_8606_roth_step(
        cal_year=year_inputs.year,
        start_roth_contrib_basis=state.roth_contrib_basis,
        start_unseasoned_conversions=state.unseasoned_conversions,
        grown_roth_bal=grown_roth_8606,
        start_roth_bal=start_roth_bal,
        total_roth_draw=(w_roth + paid_roth),
        owner_under_60=(max_roth_pen_age < ROTH_PENALTY_FREE_AGE),
        unseasoned_under_60=(min_roth_pen_age < ROTH_PENALTY_FREE_AGE),
        older_owner_age=max_roth_pen_age,
        new_under60_conversion=(0.0 if depleted else c_under_60),
        new_60plus_conversion=(0.0 if depleted else c_60_plus),
    )

    total_bal = curr_trad + curr_roth + curr_hsa + curr_taxable + end_ben_trad + end_ben_roth
    next_state = AccountState(
        trad_primary_bal=t_primary_bal,
        trad_younger_bal=t_younger_bal,
        roth_bal=curr_roth,
        taxable_bal=curr_taxable,
        taxable_basis=curr_basis,
        beneficiary_balances=next_ben_bals,
        beneficiary_roth_ids=next_ben_rids,
        trad_primary_emp_bal=next_emp_prim,
        trad_younger_emp_bal=next_emp_yng,
        hsa_bal=curr_hsa,
        roth_contrib_basis=(0.0 if depleted else final_8606.next_roth_contrib_basis),
        unseasoned_conversions=(() if depleted else final_8606.next_unseasoned_conversions),
    )

    label = year_inputs.corridor_label or (
        "Insolvent / Plan Depleted" if depleted else f"MAGI ${fric.magi:,.0f}"
    )

    row = AnnualTrajectoryRow(
        year=year_inputs.year, age=age, spouse_age=spouse_age,
        start_trad_bal=start_trad_bal, start_trad_primary_bal=start_trad_primary, start_trad_younger_bal=start_trad_younger,
        start_roth_bal=start_roth_bal, start_taxable_bal=start_taxable_bal, start_taxable_basis=start_taxable_basis,
        r_trad=eff_r_trad, r_roth=eff_r_roth, r_taxable=eff_r_taxable,
        trad_bal=curr_trad, trad_primary_bal=t_primary_bal, trad_younger_bal=t_younger_bal,
        roth_bal=curr_roth, taxable_bal=curr_taxable, taxable_basis=curr_basis, total_bal=total_bal,
        depleted=depleted, target_spend=full_target_spend, actual_spend=actual_spend, shortfall=shortfall,
        ss_income=ss_income, pension_income=eff_pension, supplemental_income=eff_supp,
        nontaxable_inflow=eff_nontaxable_inflow, taxable_interest=eff_interest,
        forced_rmd=final_forced_rmd, actual_conversion=actual_c,
        w_trad=w_trad, w_primary_trad=w_prim, w_younger_trad=w_yng, w_roth=w_roth, w_taxable=w_taxable,
        paid_trad=paid_trad, paid_roth=paid_roth, paid_taxable=paid_taxable,
        taxable_overshoot_redeposit=taxable_overshoot_redeposit, surplus_deposited_taxable=surplus_deposited_taxable,
        pre_tax_contrib=0.0, roth_contrib=0.0, realized_ltcg=curr_total_ltcg,
        magi=fric.magi, aca_magi=fric.aca_magi, agi=fric.agi, taxable_ss=fric.taxable_ss,
        fed_tax=fric.fed_tax, state_tax=fric.state_tax, penalty=fric.penalty, total_tax=fric.total_tax,
        health_cost=fric.health_cost, aca_subsidy=fric.aca_subsidy, irmaa_cost=fric.irmaa_cost, irmaa_tier=fric.irmaa_tier,
        total_friction=fric.total_bill, marginal_rate=fric.marginal_rate, corridor_label=label,
        capex_net_flow=year_inputs.capex_net_flow,
        start_ben_trad_bal=start_ben_trad_bal, start_ben_roth_bal=start_ben_roth_bal,
        ben_trad_bal=end_ben_trad, ben_roth_bal=end_ben_roth,
        ben_mandatory_rmd=fin_ben_mand, ben_voluntary_draw=fin_ben_vol, ben_roth_draw=fin_ben_roth_draw,
        beneficiary_flows=ben_flows_out, qcd_distribution=actual_qcd, qcd_primary=actual_qcd_prim, qcd_younger=actual_qcd_yng,
        start_hsa_bal=start_hsa_bal, hsa_bal=curr_hsa, r_hsa=eff_r_hsa, w_hsa=w_hsa, paid_hsa=paid_hsa,
        hsa_nonmedical_draw=total_hsa_nonmed, taxable_qualified_dividends=eff_qual_div,
        roth_contrib_basis=float(
            0.0 if depleted else (final_8606.next_roth_contrib_basis if final_8606.next_roth_contrib_basis is not None else curr_roth)
        ),
        roth_recapture_penalty=final_8606.recapture_penalty,
        preserve_taxable_for_stepup=preserve_stepup,
    )
    return next_state, row


def execute_annual_decumulation_step(
    state: AccountState,
    year_inputs: YearCashFlowInputs,
    profile: TaxPlanningProfile,
) -> Tuple[AccountState, AnnualTrajectoryRow]:
    """
    Executes a single annual statutory decumulation transition across Traditional,
    Roth, and Taxable accounts:
      1. Account-level investment growth (`r_trad`, `r_roth`, `r_taxable`), standardized
         reinvested taxable interest cost-basis step-up (`step_up_interest_basis=True`),
         and non-taxable principal inflows.
      2. Guaranteed inflows (`ss_income`, `pension_income`, `supplemental_income`) offset
         `target_spend`; excess inflows buffer Step 7 friction before depositing at 100% basis.
      3. SECURE 2.0 Required Minimum Distributions (Table III) on start-of-year pre-growth
         Traditional balance.
      4. Spending drawdown waterfall (`Taxable -> pre-conversion Roth -> Traditional`).
      5. Voluntary Roth conversion (`planned_conversion` clamped to remaining Traditional and
         capped at maximum tax-affordable conversion so voluntary conversions never induce
         insolvency or forfeit principal) plus post-waterfall Medicaid floor top-up.
      6. Statutory tax & healthcare evaluation (`evaluate_annual_friction_state`).
      7. Iterative friction settlement (`inflow buffer -> Taxable with LTCG bisection ->
         pre-conversion Roth -> Traditional with gross-up bisection`), followed by crediting
         converted dollars to `Roth` and deflating real taxable basis by `1 + profile.inflation_rate`.
    """
    next_state, row = execute_annual_decumulation_step_once(state, year_inputs, profile)
    if not row.depleted:
        return next_state, row

    if row.actual_conversion > 0.0:
        zero_inputs = replace(year_inputs, planned_conversion=0.0)
        zero_state, zero_row = execute_annual_decumulation_step_once(state, zero_inputs, profile)
        if not zero_row.depleted:
            lo_c = 0.0
            hi_c = row.actual_conversion
            best_state = zero_state
            best_row = zero_row
            for _ in range(32):
                if (hi_c - lo_c) <= 1e-4:
                    break
                mid_c = 0.5 * (lo_c + hi_c)
                cand_state, cand_row = execute_annual_decumulation_step_once(
                    state, replace(year_inputs, planned_conversion=mid_c), profile
                )
                if cand_row.depleted:
                    hi_c = mid_c
                else:
                    best_state = cand_state
                    best_row = cand_row
                    lo_c = mid_c
            return best_state, best_row
    else:
        zero_inputs = year_inputs
        zero_state = next_state
        zero_row = row

    if zero_row.qcd_distribution > 0.0:
        orig_qp = zero_inputs.planned_qcd_primary
        orig_qy = zero_inputs.planned_qcd_younger
        orig_tot_q = orig_qp + orig_qy
        no_qcd_inputs = replace(
            zero_inputs,
            target_spend=zero_inputs.target_spend + orig_tot_q,
            planned_qcd_primary=0.0,
            planned_qcd_younger=0.0,
        )
        no_qcd_state, no_qcd_row = execute_annual_decumulation_step_once(
            state, no_qcd_inputs, profile
        )
        if no_qcd_row.depleted:
            return no_qcd_state, no_qcd_row
        lo_s = 0.0
        hi_s = 1.0
        best_q_state = no_qcd_state
        best_q_row = no_qcd_row
        for _ in range(28):
            if (hi_s - lo_s) <= 1e-5:
                break
            mid_s = 0.5 * (lo_s + hi_s)
            rem_q_spend = orig_tot_q * (1.0 - mid_s)
            cand_q_inputs = replace(
                zero_inputs,
                target_spend=zero_inputs.target_spend + rem_q_spend,
                planned_qcd_primary=orig_qp * mid_s,
                planned_qcd_younger=orig_qy * mid_s,
            )
            cq_state, cq_row = execute_annual_decumulation_step_once(
                state, cand_q_inputs, profile
            )
            if cq_row.depleted:
                hi_s = mid_s
            else:
                best_q_state = cq_state
                best_q_row = cq_row
                lo_s = mid_s
        return best_q_state, best_q_row

    return zero_state, zero_row

