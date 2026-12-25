"""
Working-Horizon & Early-Retirement 4D Beneficiary IRA Optimization & Lifecycle Context Models.
"""

from dataclasses import dataclass, replace
from typing import Any, Dict, List, Optional, Sequence, Tuple

from ebenezer.config import ACCOUNT_TYPE_ROTH, DecumulationKeys, OPTIMIZATION_GOAL_SELF
from ebenezer.finance.asset_location import ASSET_LOCATION_MODE_UNIFORM
from ebenezer.finance.decumulation_cache import (
    resolve_cached_ben4d_window, resolve_cached_stage1_surface,
    resolve_cached_working_seam_anchor, resolve_stage1_retiree_eff_tax_rate,
)
from ebenezer.finance.decumulation_models import (
    AccountState, AnnualTrajectoryRow, BeneficiaryAccountSpec, RetirementSchedules,
    TaxPlanningProfile, evaluate_household_ss_and_pension_at_age, strip_beneficiary_ytd_offsets,
)
from ebenezer.finance.dp_beneficiary_window import WindowYearSpec
from ebenezer.finance.dp_common import (
    DP_PRECISION_NOT_APPLICABLE, DP_PRECISION_STANDARD, compute_retiree_effective_tax_rate,
    compute_tight_dp_grid_envelopes, normalize_dp_precision, resolve_dp_precision_config,
    resolve_dp_terminal_valuation,
)
from ebenezer.finance.liability_engine import LiabilityPayoffPlan
from ebenezer.finance.plan_assumptions import FixedIncomeSleeveAssumptions
from ebenezer.finance.dp_stage1_tensor import (
    deduct_deferred_irmaa_pv_scalar, trilinear_interpolate_3d,
)
from ebenezer.finance.tax_engine import (
    OwnerSeppSchedule, calculate_beneficiary_rmd_divisor, fold_single_filer_owner_amounts,
    get_irmaa_tier_cost, terminal_after_tax_value,
)
from ebenezer.finance.working_accumulation_step import (
    extract_capex_outflow_and_windfall, extract_capex_qcd_by_owner,
    replay_working_beneficiary_4d_window, solve_working_conversion_3d_window,
)

__all__ = [
    "CapexLookup", "PreparedLifecycleContext", "WorkingBeneficiaryOptResult",
    "WorkingPhaseResult", "build_capex_lookup", "optimize_working_beneficiary_window",
]


@dataclass
class CapexLookup:
    current_year: int
    age_1: int
    by_offset: Dict[int, Dict[str, Any]]
    by_p1_age: Dict[int, Dict[str, Any]]
    by_year: Dict[int, Dict[str, Any]]

    def for_offset(self, yr_off: int) -> Dict[str, Any]:
        cal_y = self.current_year + yr_off
        if cal_y in self.by_year:
            return self.by_year[cal_y]
        p1_a = self.age_1 + yr_off
        if p1_a in self.by_p1_age:
            return self.by_p1_age[p1_a]
        return self.by_offset.get(yr_off, {})

    def for_year(self, cal_year: int) -> Dict[str, Any]:
        return self.for_offset(int(cal_year) - self.current_year)


@dataclass
class PreparedLifecycleContext:
    eff_working_real_return: float
    current_year: int
    norm_fs: str
    has_partner: bool
    age_1: int
    age_2: int
    ret_age_1: int
    ret_age_2: int
    end_age_1: int
    end_age_2: int
    birth_year_1: int
    birth_year_2: Optional[int]
    is_retired_1: bool
    is_retired_2: bool
    ss_fra_1: float
    ss_fra_2: float
    ss_claim_1: int
    ss_claim_2: int
    adj_ss_1: float
    adj_ss_2: float
    pen_1: float
    pen_2: float
    pen_start_1: int
    pen_start_2: int
    pen_end_1: int
    pen_end_2: int
    pen_cola_1: bool
    pen_cola_2: bool
    inc_1: float
    inc_2: float
    p1_trad_c_base: float
    p2_trad_c_base: float
    p1_roth_c_base: float
    p2_roth_c_base: float
    household_size: int
    state_code: str
    state_tax_rate: float
    per_person_aca: float
    prior_2yr_magi: float
    prior_1yr_magi: float
    legacy_tax_rate: float
    eff_optimization_goal: str
    dp_trad_tax_rate: float
    dp_roth_factor: float
    enable_sepp: bool
    extend_senior_bonus: bool
    inflation_rate: float
    raw_emp_1: float
    raw_emp_2: float
    raw_yr0_emp_1: float
    raw_yr0_emp_2: float
    ben_specs: Tuple[BeneficiaryAccountSpec, ...]
    init_ben_bals: Tuple[Tuple[int, float], ...]
    init_ben_rmd_bases: Tuple[Tuple[int, float], ...]
    ben_bal_map_init: Dict[int, float]
    expiring_ben_trad_specs: Tuple[BeneficiaryAccountSpec, ...]
    expiring_ben_trad_ids: frozenset[int]
    has_expiring_ben_trad: bool
    init_t1: float
    init_t2: float
    prior_t1_yr0: Optional[float]
    prior_t2_yr0: Optional[float]
    r_bal: float
    x_bal: float
    x_basis: float
    cash_in_buckets: float
    fi_assumptions: FixedIncomeSleeveAssumptions
    eff_cash_pct: float
    work_taxable_yield_rate: Optional[float]
    capex_lookup: CapexLookup
    emp_bal_1: float
    emp_bal_2: float
    p1_qcd_inelig_sh: float
    p2_qcd_inelig_sh: float
    yr0_p1_qcd_ytd: float
    yr0_p2_qcd_ytd: float
    yr0_p1_rmd_ytd: float
    yr0_p2_rmd_ytd: float
    yr0_p1_roth_conv_ytd: float
    yr0_p2_roth_conv_ytd: float
    yr0_p1_sepp_ytd: float
    yr0_p2_sepp_ytd: float
    yr0_realized_ord_ytd: float
    has_yr0_ytd: bool
    work_profile: TaxPlanningProfile
    init_work_state: AccountState
    total_horizon: int
    liab_plan: LiabilityPayoffPlan
    has_liabilities: bool
    working_permanent_spend: float
    retirement_base_spend: float
    yr0_p1_emp_rmd_ytd: Optional[float] = None
    yr0_p2_emp_rmd_ytd: Optional[float] = None
    ret_asset_location_mode: str = ASSET_LOCATION_MODE_UNIFORM
    ret_w_stock: float = 1.0
    ret_w_bond: float = 0.0
    ret_w_cash: float = 0.0
    ret_r_bond: float = 0.0
    ret_r_cash: float = 0.0
    ret_y_bond: Optional[float] = None
    ret_y_cash: Optional[float] = None
    ret_y_stock_div: float = 0.0
    has_explicit_working_return: bool = False
    work_w_stock: float = 1.0
    work_w_bond: float = 0.0
    work_w_cash: float = 0.0
    work_y_stock_div: float = 0.0


@dataclass
class WorkingPhaseResult:
    pre_ret_rows: List[AnnualTrajectoryRow]
    work_year_context: List[Dict[str, Any]]
    curr_state: AccountState
    agi_history: Dict[int, float]
    ret_offset: int
    work_sepp_1: Optional[OwnerSeppSchedule]
    work_sepp_2: Optional[OwnerSeppSchedule]
    adj_ss_1: float
    adj_ss_2: float
    unpaid_cc_shortfall_real: float = 0.0


@dataclass
class WorkingBeneficiaryOptResult:
    opt_pre_ret_rows: List[AnnualTrajectoryRow]
    opt_ret_state: AccountState
    opt_agi_history: Dict[int, float]
    opt_work_sepp_1: Optional[OwnerSeppSchedule]
    opt_work_sepp_2: Optional[OwnerSeppSchedule]
    used_working_ben_opt: bool
    ran_4d_dp: bool = False
    effective_dp_precision: str = DP_PRECISION_NOT_APPLICABLE


def build_capex_lookup(
    capex_schedule: Optional[Sequence[Dict[str, Any]]],
    current_year: int,
    age_1: int,
) -> CapexLookup:
    capex_by_offset: Dict[int, Dict[str, Any]] = {}
    capex_by_p1_age: Dict[int, Dict[str, Any]] = {}
    capex_by_year: Dict[int, Dict[str, Any]] = {}
    for idx_c, item_c in enumerate(capex_schedule or ()):
        if not isinstance(item_c, dict):
            continue
        has_explicit_key = False
        if DecumulationKeys.AGE in item_c and item_c[DecumulationKeys.AGE] is not None:
            capex_by_p1_age[int(item_c[DecumulationKeys.AGE])] = item_c
            has_explicit_key = True
        if DecumulationKeys.YEAR in item_c and item_c[DecumulationKeys.YEAR] is not None:
            capex_by_year[int(item_c[DecumulationKeys.YEAR])] = item_c
            has_explicit_key = True
        if not has_explicit_key:
            capex_by_offset[idx_c] = item_c
    return CapexLookup(
        current_year=int(current_year),
        age_1=int(age_1),
        by_offset=capex_by_offset,
        by_p1_age=capex_by_p1_age,
        by_year=capex_by_year,
    )

def _resolve_retirement_anchor_surface(
    *,
    ctx: PreparedLifecycleContext,
    work_res: WorkingPhaseResult,
    real_return: float,
    enable_roth_conversions: bool,
    req_tier: str,
    ret_cash_pct: float,
    ret_taxable_yield_rate: Optional[float],
    norm_spending_policy: str,
    swr_adj_cfg: float,
    cap_upper_cfg: float,
    cap_lower_cfg: float,
    floor_cfg: float,
    ben4d_probe_kwargs: Optional[Dict[str, Any]] = None,
    w_stock_ovr: Optional[float] = None,
    w_bond_ovr: Optional[float] = None,
    w_cash_ovr: Optional[float] = None,
    y_stock_div_ovr: Optional[float] = None,
    use_working_seam_cache: bool = False,
) -> Tuple[Dict[str, Any], str, int, Dict[int, float], float]:
    """
    Resolves the cached Stage-1 3D retirement value surface at `ret_offset` using the exact
    quantized `Stage1Key` inputs of `_run_retirement_dp_and_naive_phase` so `s1_anchor` and
    `cached_retirement_solve` share one Stage-1 cache entry (`0` duplicate Stage-1 solves).
    Returns `(s1_anchor, active_tier, sim_ret_age, net_spend_by_year_ret, anchor_ret_eff_rate)`.
    """
    ret_offset = work_res.ret_offset
    n_ret_years = ctx.total_horizon - ret_offset
    ret_t1 = work_res.curr_state.trad_primary_bal
    ret_t2 = work_res.curr_state.trad_younger_bal
    ret_start_trad = round(work_res.curr_state.trad_bal, 2)
    ret_start_roth_only = round(work_res.curr_state.roth_bal, 2)
    ret_start_hsa = round(work_res.curr_state.hsa_bal, 2)
    ret_start_roth_plus_hsa = ret_start_roth_only + ret_start_hsa
    ret_start_cash = round(work_res.curr_state.taxable_bal, 2)
    ret_start_basis = work_res.curr_state.taxable_basis

    a1_rs = ctx.age_1 + ret_offset
    a2_rs = ctx.age_2 + ret_offset
    r_sy = ctx.current_year + ret_offset
    p1_old = not (ctx.has_partner and a2_rs > a1_rs)
    s_ra = a1_rs if p1_old else a2_rs
    s_sd = (
        (a2_rs - a1_rs)
        if (ctx.has_partner and p1_old)
        else ((a1_rs - a2_rs) if ctx.has_partner else 0)
    )
    s_fa = s_ra + n_ret_years
    s_by = ctx.birth_year_1 if p1_old else (ctx.birth_year_2 or (r_sy - a2_rs))
    s_sby = (ctx.birth_year_2 if ctx.has_partner else None) if p1_old else ctx.birth_year_1
    raw_tot_t = work_res.curr_state.trad_bal
    s_ysh = (
        round(((ret_t2 if p1_old else ret_t1) / raw_tot_t), 10)
        if (ctx.has_partner and raw_tot_t > 0.0)
        else 0.0
    )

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
    dyn_p1_in = min(1.0, max(0.0, ret_emp_1 / ret_t1)) if ret_t1 > 1e-9 else 0.0
    dyn_p2_in = (
        min(1.0, max(0.0, ret_emp_2 / ret_t2))
        if (ctx.has_partner and ret_t2 > 1e-9)
        else 0.0
    )
    p_qcd_in = round(dyn_p1_in if p1_old else dyn_p2_in, 8)
    y_qcd_in = round((dyn_p2_in if ctx.has_partner else 0.0) if p1_old else dyn_p1_in, 8)

    sp_sched: Dict[int, float] = {}
    nt_sched: Dict[int, float] = {}
    su_sched: Dict[int, float] = {}
    qcd_sched: Dict[int, Tuple[float, float]] = {}
    net_spend_by_year_ret: Dict[int, float] = {}
    clean_ret_base = round(max(0.0, ctx.retirement_base_spend), 2)

    for k_t in range(n_ret_years):
        sa_t = s_ra + k_t
        cal_t = r_sy + k_t
        ce_t = ctx.capex_lookup.for_offset(ret_offset + k_t)
        co_t, cw_t, cg_t = extract_capex_outflow_and_windfall(ce_t)
        q1_t, q2_t = fold_single_filer_owner_amounts(
            ctx.has_partner, *extract_capex_qcd_by_owner(ce_t)
        )
        if q1_t > 1e-3 or q2_t > 1e-3:
            qcd_sched[sa_t] = (
                (round(q1_t, 2), round(q2_t, 2))
                if p1_old
                else (round(q2_t, 2), round(q1_t, 2))
            )
        debt_t = (
            (
                ctx.liab_plan.real_loan_outflow_for_year(cal_t)
                + ctx.liab_plan.real_cc_retirement_settle_for_year(cal_t)
                + (work_res.unpaid_cc_shortfall_real if k_t == 0 else 0.0)
            )
            if ctx.has_liabilities
            else 0.0
        )
        ys_t = max(0.0, ctx.retirement_base_spend + cg_t + co_t + debt_t)
        if abs(ys_t - ctx.retirement_base_spend) > 1e-3:
            sp_sched[sa_t] = round(ys_t, 2)
        if cw_t > 1e-3:
            nt_sched[sa_t] = round(cw_t, 2)
        ca1_t = a1_rs + k_t
        yss_t, yp_t = evaluate_household_ss_and_pension_at_age(
            age=ca1_t,
            has_partner=ctx.has_partner,
            spouse_age_diff=(ctx.age_2 - ctx.age_1) if ctx.has_partner else 0,
            primary_end_age=ctx.end_age_1,
            spouse_end_age=ctx.end_age_2 if ctx.has_partner else None,
            ss_benefit=work_res.adj_ss_1,
            ss_start_age=ctx.ss_claim_1,
            spouse_ss_benefit=work_res.adj_ss_2 if ctx.has_partner else 0.0,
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
        )
        if yp_t > 1e-3:
            su_sched[sa_t] = round(yp_t, 2)
        net_spend_by_year_ret[cal_t] = max(0.0, ys_t - (yss_t + yp_t + cw_t))

    do_conv = bool(enable_roth_conversions)
    p_end = ctx.end_age_1 if p1_old else ctx.end_age_2
    s_end = (ctx.end_age_2 if ctx.has_partner else None) if p1_old else ctx.end_age_1
    ss_b = round(work_res.adj_ss_1 if p1_old else work_res.adj_ss_2, 2)
    ss_s = ctx.ss_claim_1 if p1_old else ctx.ss_claim_2
    sp_ss_b = round(
        (work_res.adj_ss_2 if ctx.has_partner else 0.0) if p1_old else work_res.adj_ss_1, 2
    )
    sp_ss_s = (ctx.ss_claim_2 if ctx.has_partner else 67) if p1_old else ctx.ss_claim_1
    pia1 = round(ctx.ss_fra_1 if p1_old else ctx.ss_fra_2, 2)
    pia2 = round(
        (ctx.ss_fra_2 if ctx.has_partner else 0.0) if p1_old else ctx.ss_fra_1, 2
    )
    ret_basis_pct = round(
        (
            max(0.0, ret_start_basis / work_res.curr_state.taxable_bal) * 100.0
            if work_res.curr_state.taxable_bal > 0.0
            else 100.0
        ),
        10,
    )
    init_p_sepp = work_res.work_sepp_1 if p1_old else work_res.work_sepp_2
    init_s_sepp = (
        (work_res.work_sepp_2 if ctx.has_partner else None)
        if p1_old
        else work_res.work_sepp_1
    )
    ret_ben_specs = strip_beneficiary_ytd_offsets(ctx.ben_specs)
    ret_ben_bal_map = {aid: round(bal, 2) for aid, bal in work_res.curr_state.beneficiary_balances}
    clean_cash_pct = round(ret_cash_pct, 4)
    clean_yield = round(ret_taxable_yield_rate, 6) if ret_taxable_yield_rate is not None else None
    clean_r_ret = round(float(real_return), 6)
    clean_inf = round(ctx.inflation_rate, 6)
    eff_ws_a = round(ctx.ret_w_stock if w_stock_ovr is None else float(w_stock_ovr), 6)
    eff_wb_a = round(ctx.ret_w_bond if w_bond_ovr is None else float(w_bond_ovr), 6)
    eff_wc_a = round(ctx.ret_w_cash if w_cash_ovr is None else float(w_cash_ovr), 6)
    eff_yd_a = round(ctx.ret_y_stock_div if y_stock_div_ovr is None else float(y_stock_div_ovr), 6)
    init_rb_val = (
        round(work_res.curr_state.roth_contrib_basis, 2)
        if work_res.curr_state.roth_contrib_basis is not None
        else None
    )
    anchor_ret_eff_rate = resolve_stage1_retiree_eff_tax_rate(
        optimization_goal=ctx.eff_optimization_goal, real_return=clean_r_ret,
        legacy_tax_rate=ctx.legacy_tax_rate,
        naive_kwargs={
            "trad_bal": ret_start_trad, "roth_bal": ret_start_roth_only,
            "cash_bal": ret_start_cash, "target_spend": clean_ret_base,
            "retirement_age": s_ra, "final_age": s_fa, "real_return": clean_r_ret,
            "filing_status": ctx.norm_fs, "state": ctx.state_code,
            "household_size": ctx.household_size, "market_premium": round(ctx.per_person_aca, 2),
            "cash_percent_cash": clean_cash_pct,
            "avoid_medicaid": (round(ctx.per_person_aca, 2) > 0.0),
            "spouse_age_diff": s_sd, "younger_spouse_trad_share": s_ysh,
            "ss_benefit": ss_b, "ss_benefit_start_age": ss_s,
            "spouse_ss_benefit": sp_ss_b, "spouse_ss_start_age": sp_ss_s,
            "ss_pia_1": pia1, "ss_pia_2": pia2,
            "state_tax_rate": round(ctx.state_tax_rate, 4), "current_year": r_sy,
            "enable_sepp": ctx.enable_sepp, "taxable_basis_pct": ret_basis_pct,
            "inflation_rate": clean_inf, "age_spend_schedule": sp_sched or None,
            "age_nontaxable_inflow_schedule": nt_sched or None,
            "age_supplemental_income_schedule": su_sched or None,
            "prior_2yr_magi": round(work_res.agi_history[r_sy - 2], 2),
            "prior_1yr_magi": round(work_res.agi_history[r_sy - 1], 2),
            "birth_year": s_by, "spouse_birth_year": s_sby,
            "extend_senior_bonus": ctx.extend_senior_bonus,
            "primary_end_age": p_end, "spouse_end_age": s_end,
            "initial_primary_sepp": init_p_sepp, "initial_spouse_sepp": init_s_sepp,
            "taxable_interest_yield_rate": clean_yield,
            "spending_policy": norm_spending_policy, "swr_adjustment": round(swr_adj_cfg, 4),
            "change_cap_upper": round(cap_upper_cfg, 4), "change_cap_lower": round(cap_lower_cfg, 4),
            "withdrawal_floor": round(floor_cfg, 4), "beneficiary_specs": ret_ben_specs,
            "initial_ben_balances": tuple(sorted(ret_ben_bal_map.items())),
            "age_qcd_schedule": qcd_sched or None,
            "primary_qcd_ineligible_share": p_qcd_in, "younger_qcd_ineligible_share": y_qcd_in,
            "primary_is_person_2": (not p1_old),
            "local_tax_rate": round(ctx.work_profile.local_tax_rate, 6),
            "flat_state_tax_rate_override": ctx.work_profile.flat_state_tax_rate_override,
            "future_state": ctx.work_profile.future_state,
            "future_state_year": ctx.work_profile.future_state_year,
            "schedule_a": ctx.work_profile.schedule_a,
            "schedule_a_by_year": ctx.work_profile.schedule_a_by_year,
            "extend_salt_cap": ctx.work_profile.extend_salt_cap,
            "asset_location_mode": ctx.ret_asset_location_mode,
            "w_stock": eff_ws_a, "w_bond": eff_wb_a, "w_cash": eff_wc_a,
            "r_bond": round(ctx.ret_r_bond, 6), "r_cash": round(ctx.ret_r_cash, 6),
            "y_bond": round(ctx.ret_y_bond, 6) if ctx.ret_y_bond is not None else None,
            "y_cash": round(ctx.ret_y_cash, 6) if ctx.ret_y_cash is not None else None,
            "y_stock_div": eff_yd_a, "initial_roth_contrib_basis": init_rb_val,
            "initial_unseasoned_conversions": work_res.curr_state.unseasoned_conversions,
            "initial_hsa_bal": ret_start_hsa,
        },
    )
    _, anchor_dp_trad_rate, anchor_dp_roth_factor = resolve_dp_terminal_valuation(
        clean_r_ret, ctx.legacy_tax_rate, ctx.eff_optimization_goal,
        retiree_eff_tax_rate=anchor_ret_eff_rate,
    )

    anchor_profile = TaxPlanningProfile(
        filing_status=ctx.norm_fs, household_size=ctx.household_size, state=ctx.state_code,
        state_tax_rate=round(ctx.state_tax_rate, 4),
        per_person_aca_premium=round(ctx.per_person_aca, 2),
        avoid_medicaid=(round(ctx.per_person_aca, 2) > 0.0), spouse_age_diff=s_sd,
        younger_spouse_trad_share=s_ysh, birth_year=s_by, spouse_birth_year=s_sby,
        cash_percent_cash=clean_cash_pct, enable_sepp=ctx.enable_sepp, inflation_rate=clean_inf,
        optimization_goal=ctx.eff_optimization_goal, legacy_tax_rate=anchor_dp_trad_rate,
        medicaid_margin=1.0, extend_senior_bonus=ctx.extend_senior_bonus,
        primary_end_age=p_end, spouse_end_age=s_end, taxable_interest_yield_rate=clean_yield,
        beneficiary_specs=ret_ben_specs, primary_qcd_ineligible_share=p_qcd_in,
        younger_qcd_ineligible_share=y_qcd_in, primary_is_person_2=(not p1_old),
        local_tax_rate=round(ctx.work_profile.local_tax_rate, 6),
        flat_state_tax_rate_override=ctx.work_profile.flat_state_tax_rate_override,
        future_state=ctx.work_profile.future_state,
        future_state_year=ctx.work_profile.future_state_year,
        schedule_a=ctx.work_profile.schedule_a,
        schedule_a_by_year=ctx.work_profile.schedule_a_by_year,
        extend_salt_cap=ctx.work_profile.extend_salt_cap,
        asset_location_mode=ctx.ret_asset_location_mode,
        w_stock=eff_ws_a, w_bond=eff_wb_a, w_cash=eff_wc_a,
        r_bond=round(ctx.ret_r_bond, 6), r_cash=round(ctx.ret_r_cash, 6),
        y_bond=round(ctx.ret_y_bond, 6) if ctx.ret_y_bond is not None else None,
        y_cash=round(ctx.ret_y_cash, 6) if ctx.ret_y_cash is not None else None,
        y_stock_div=eff_yd_a,
    )
    anchor_schedules = RetirementSchedules(
        base_spend=clean_ret_base, ss_benefit=ss_b, ss_start_age=ss_s,
        spouse_ss_benefit=sp_ss_b, spouse_ss_start_age=sp_ss_s, ss_pia_1=pia1, ss_pia_2=pia2,
        age_spend_schedule=sp_sched or None, age_nontaxable_inflow_schedule=nt_sched or None,
        age_supplemental_income_schedule=su_sched or None, age_qcd_schedule=qcd_sched or None,
    )
    anchor_tight_env = compute_tight_dp_grid_envelopes(
        trad_bal=ret_start_trad, roth_bal=ret_start_roth_plus_hsa, cash_bal=ret_start_cash,
        retirement_age=s_ra, final_age=s_fa, current_year=r_sy, real_return=clean_r_ret,
        profile=anchor_profile, schedules=anchor_schedules, do_conversions=do_conv,
        spending_policy=norm_spending_policy, swr_adjustment=round(swr_adj_cfg, 4),
        withdrawal_floor=round(floor_cfg, 4), initial_ben_balances=ret_ben_bal_map,
        initial_ben_rmd_bases={}, initial_primary_sepp=init_p_sepp, initial_spouse_sepp=init_s_sepp,
    )
    tier_cfg = resolve_dp_precision_config(req_tier)
    st_t = tier_cfg.resolve_trad_step(anchor_tight_env.max_trad, do_conversions=do_conv)
    st_r = tier_cfg.resolve_roth_step(
        anchor_tight_env.max_roth, do_conversions=do_conv,
        is_short_pre65_bridge=anchor_tight_env.is_short_pre65_bridge,
    )
    st_c = tier_cfg.resolve_cash_step(anchor_tight_env.max_cash, do_conversions=do_conv)
    has_meaningful_r = bool(ret_start_roth_plus_hsa >= 10_000.0)
    rk, rfs = tier_cfg.resolve_fine_roth_knee(
        cur_max_roth=anchor_tight_env.max_roth, cur_step_roth=st_r, cur_step_trad=st_t,
        has_aca_bridge=anchor_tight_env.has_aca_bridge, has_meaningful_roth=has_meaningful_r,
    )
    eff_s1_rb = (
        min(max(0.0, ret_start_roth_only), max(0.0, float(init_rb_val or 0.0)))
        if (init_rb_val is not None or bool(work_res.curr_state.unseasoned_conversions))
        else max(0.0, ret_start_roth_only)
    )
    init_tot_bal = (
        ret_start_trad + ret_start_roth_plus_hsa + ret_start_cash + sum(ret_ben_bal_map.values())
    )

    anchor_stage1_kwargs: Dict[str, Any] = {
        "retirement_age": s_ra, "final_age": s_fa, "target_spend": clean_ret_base,
        "real_return": clean_r_ret, "ss_benefit": ss_b, "ss_start_age": ss_s,
        "spouse_ss_benefit": sp_ss_b, "spouse_ss_start_age": sp_ss_s,
        "ss_pia_1": pia1, "ss_pia_2": pia2, "younger_spouse_trad_share": s_ysh,
        "household_size": ctx.household_size, "state": ctx.state_code,
        "filing_status": ctx.norm_fs, "market_premium": round(ctx.per_person_aca, 2),
        "spouse_age_diff": s_sd, "cash_percent_cash": clean_cash_pct,
        "taxable_interest_yield_rate": clean_yield,
        "avoid_medicaid": (round(ctx.per_person_aca, 2) > 0.0),
        "legacy_tax_rate": ctx.legacy_tax_rate, "optimization_goal": ctx.eff_optimization_goal,
        "retiree_eff_tax_rate": anchor_ret_eff_rate,
        "roth_heir_factor": anchor_dp_roth_factor,
        "grid_max_trad": anchor_tight_env.max_trad, "grid_max_roth": anchor_tight_env.max_roth,
        "grid_max_cash": anchor_tight_env.max_cash,
        "grid_step_trad": st_t, "grid_step_roth": st_r, "grid_step_cash": st_c,
        "roth_fine_knee": rk, "roth_fine_step": rfs,
        "supplemental_income": 0.0, "supplemental_income_start_age": 0,
        "supplemental_income_end_age": 95, "enable_sepp": ctx.enable_sepp,
        "initial_trad_for_sepp": ret_start_trad, "do_conversions": do_conv,
        "current_year": r_sy, "state_tax_rate": round(ctx.state_tax_rate, 4),
        "taxable_basis_pct": ret_basis_pct, "inflation_rate": clean_inf,
        "age_spend_schedule": sp_sched or None,
        "age_nontaxable_inflow_schedule": nt_sched or None,
        "age_supplemental_income_schedule": su_sched or None,
        "birth_year": s_by, "spouse_birth_year": s_sby,
        "extend_senior_bonus": ctx.extend_senior_bonus,
        "primary_end_age": p_end, "spouse_end_age": s_end,
        "initial_primary_sepp": init_p_sepp, "initial_spouse_sepp": init_s_sepp,
        "initial_primary_rmd_base": None, "initial_younger_rmd_base": None,
        "initial_primary_emp_rmd_base": None, "initial_younger_emp_rmd_base": None,
        "prior_2yr_magi": round(work_res.agi_history[r_sy - 2], 2),
        "prior_1yr_magi": round(work_res.agi_history[r_sy - 1], 2),
        "spending_policy": norm_spending_policy, "swr_adjustment": round(swr_adj_cfg, 4),
        "change_cap_upper": round(cap_upper_cfg, 4), "change_cap_lower": round(cap_lower_cfg, 4),
        "withdrawal_floor": round(floor_cfg, 4), "initial_total_balance": init_tot_bal,
        "age_qcd_schedule": qcd_sched or None,
        "primary_qcd_ineligible_share": p_qcd_in, "younger_qcd_ineligible_share": y_qcd_in,
        "initial_realized_ordinary_income_ytd": 0.0,
        "local_tax_rate": round(ctx.work_profile.local_tax_rate, 6),
        "flat_state_tax_rate_override": ctx.work_profile.flat_state_tax_rate_override,
        "future_state": ctx.work_profile.future_state,
        "future_state_year": ctx.work_profile.future_state_year,
        "schedule_a": ctx.work_profile.schedule_a,
        "schedule_a_by_year": ctx.work_profile.schedule_a_by_year,
        "extend_salt_cap": ctx.work_profile.extend_salt_cap,
        "asset_location_mode": ctx.ret_asset_location_mode,
        "w_stock": eff_ws_a, "w_bond": eff_wb_a, "w_cash": eff_wc_a,
        "r_bond": round(ctx.ret_r_bond, 6), "r_cash": round(ctx.ret_r_cash, 6),
        "y_bond": round(ctx.ret_y_bond, 6) if ctx.ret_y_bond is not None else None,
        "y_cash": round(ctx.ret_y_cash, 6) if ctx.ret_y_cash is not None else None,
        "y_stock_div": eff_yd_a, "initial_roth_contrib_basis": eff_s1_rb,
    }
    if use_working_seam_cache:
        s1_anchor = resolve_cached_working_seam_anchor(
            has_aca_bridge=anchor_tight_env.has_aca_bridge,
            is_short_pre65_bridge=anchor_tight_env.is_short_pre65_bridge,
            has_meaningful_roth=has_meaningful_r,
            stage1_kwargs=anchor_stage1_kwargs,
        )
        return s1_anchor, req_tier, s_ra, net_spend_by_year_ret, anchor_ret_eff_rate
    probe_kw = None
    if ben4d_probe_kwargs is not None:
        probe_kw = {
            **ben4d_probe_kwargs,
            "profile": (
                replace(ben4d_probe_kwargs["profile"], legacy_tax_rate=anchor_dp_trad_rate)
                if ctx.eff_optimization_goal == OPTIMIZATION_GOAL_SELF
                else ben4d_probe_kwargs["profile"]
            ),
            "retiree_eff_tax_rate": anchor_ret_eff_rate,
            "grid_t_3d_max": anchor_tight_env.max_trad,
            "grid_r_3d_max": anchor_tight_env.max_roth,
            "grid_c_3d_max": anchor_tight_env.max_cash,
        }
    s1_anchor, active_tier = resolve_cached_stage1_surface(
        dp_precision=req_tier,
        has_aca_bridge=anchor_tight_env.has_aca_bridge,
        is_short_pre65_bridge=anchor_tight_env.is_short_pre65_bridge,
        has_meaningful_roth=has_meaningful_r,
        stage1_kwargs=anchor_stage1_kwargs,
        ben4d_probe_kwargs=probe_kw,
    )
    return s1_anchor, active_tier, s_ra, net_spend_by_year_ret, anchor_ret_eff_rate


def optimize_working_beneficiary_window(
    ctx: PreparedLifecycleContext,
    work_res: WorkingPhaseResult,
    real_return: float,
    enable_roth_conversions: bool,
    ret_init_wealth: float,
    dp_precision: str = DP_PRECISION_STANDARD,
    *,
    ret_cash_pct: Optional[float] = None,
    ret_taxable_yield_rate: Optional[float] = None,
    has_explicit_ret_yield: bool = False,
    norm_spending_policy: str = DecumulationKeys.SPENDING_POLICY_FIXED,
    swr_adj_cfg: float = 0.0,
    cap_upper_cfg: float = 0.0,
    cap_lower_cfg: float = 0.0,
    floor_cfg: float = 0.0,
) -> WorkingBeneficiaryOptResult:
    """
    Working-Year + Early-Retirement 4D Beneficiary IRA & 3D Working/Staggered-Spouse Conversion
    Optimization:
      1. 4D Branch (`ctx.has_expiring_ben_trad and ret_offset > 0`): jointly optimizes voluntary
         Beneficiary Traditional draws and personal Roth conversions across working + early
         retirement years.
      2. 3D Branch (`not ctx.has_expiring_ben_trad and ret_offset > 0 and enable_roth_conversions`):
         evaluates pre-retirement / sabbatical / staggered-spouse personal IRA & retired-spouse
         Roth conversions while protecting active workplace `401(k)`s from in-service conversion.
    """
    _ = ret_init_wealth
    req_tier = normalize_dp_precision(dp_precision, strict=False)
    eff_ret_cash_pct = ctx.eff_cash_pct if ret_cash_pct is None else float(ret_cash_pct)
    eff_ret_yield = (
        ret_taxable_yield_rate if has_explicit_ret_yield else ctx.work_taxable_yield_rate
    )
    opt_pre_ret_rows = list(work_res.pre_ret_rows)
    opt_ret_state = work_res.curr_state
    opt_agi_history = dict(work_res.agi_history)
    opt_work_sepp_1 = work_res.work_sepp_1
    opt_work_sepp_2 = work_res.work_sepp_2
    used_working_ben_opt = False
    ran_4d_dp = False
    effective_dp_precision = DP_PRECISION_NOT_APPLICABLE

    ret_offset = work_res.ret_offset
    n_ret_years = ctx.total_horizon - ret_offset
    init_work_roth_plus_hsa = ctx.init_work_state.roth_bal + ctx.init_work_state.hsa_bal
    net_spend_map_w: Dict[int, float] = {
        int(wc_n["cal_yr"]): max(
            0.0,
            float(wc_n["working_spend"])
            + float(wc_n["c_out"])
            + float(wc_n.get("cc_paydown", 0.0))
            - (
                float(wc_n["earned_1_yr"])
                + float(wc_n["earned_2_yr"])
                + float(wc_n["ss_this_yr"])
                + float(wc_n["pen_this_yr"])
                + float(wc_n["c_win"])
            ),
        )
        for wc_n in work_res.work_year_context
    }

    if ctx.has_expiring_ben_trad and ret_offset > 0 and work_res.work_year_context:
        max_ben_fy_lc = max(
            int(s.final_year) for s in ctx.expiring_ben_trad_specs if s.final_year is not None
        )
        last_plan_yr_lc = ctx.current_year + ctx.total_horizon - 1
        win_end_yr_lc = min(max_ben_fy_lc, last_plan_yr_lc)
        if win_end_yr_lc >= ctx.current_year:
            n_win_lc = win_end_yr_lc - ctx.current_year + 1
            post_ben_offset = n_win_lc
            lc_win_specs: List[WindowYearSpec] = []
            net_spend_4d: Dict[int, float] = dict(net_spend_map_w)
            sim_aux_lc = {
                s.account_id: float(ctx.ben_bal_map_init.get(s.account_id, 0.0))
                for s in ctx.ben_specs
                if s.account_id not in ctx.expiring_ben_trad_ids
            }
            rmd_base_map_lc = dict(ctx.init_ben_rmd_bases)
            for w_off in range(n_win_lc):
                w_cal = ctx.current_year + w_off
                w_a1 = ctx.age_1 + w_off
                w_a2 = (ctx.age_2 + w_off) if ctx.has_partner else None
                is_w_yr = w_off < ret_offset
                w_r = ctx.eff_working_real_return if is_w_yr else float(real_return)
                w_r1 = ctx.eff_working_real_return if (w_off + 1) < ret_offset else float(real_return)
                w_r2 = ctx.eff_working_real_return if (w_off + 2) < ret_offset else float(real_return)
                w_fs, w_hh, w_stat_a, _w_by, w_pa, w_sa = ctx.work_profile.survivor_status_at(w_a1)
                w_nsen = ctx.work_profile.num_seniors_at_age(w_a1)
                if (w_off + 2) < ctx.total_horizon:
                    w_lbfs2 = ctx.work_profile.survivor_status_at(w_a1 + 2)[0]
                    w_lbsen2 = ctx.work_profile.num_seniors_at_age(w_a1 + 2)
                else:
                    w_lbfs2 = w_fs
                    w_lbsen2 = 0

                if is_w_yr and w_off < len(work_res.work_year_context):
                    wctx = work_res.work_year_context[w_off]
                    w_earned = float(wctx["earned_1_yr"]) + float(wctx["earned_2_yr"])
                    w_ss = float(wctx["ss_this_yr"])
                    w_pen = float(wctx["pen_this_yr"])
                    w_spend = (
                        float(wctx["working_spend"])
                        + float(wctx["c_out"])
                        + float(wctx.get("cc_paydown", 0.0))
                    )
                    w_nontax = float(wctx["c_win"])
                    w_prem = 0.0 if w_earned > 0.0 else ctx.per_person_aca
                    w_emp1 = float(wctx["emp_bal_1"])
                    w_emp2 = float(wctx["emp_bal_2"])
                    w_auto_trad = float(wctx["auto_trad_yr"])
                    w_auto_roth = float(wctx["auto_roth_yr"])
                    ref_w_row = work_res.pre_ret_rows[w_off]
                    has_w_conv_cap = (not ref_w_row.depleted) and (
                        (ref_w_row.start_trad_bal - w_emp1 - w_emp2) > 1e-2
                        or (bool(wctx["p1_ret"]) and ref_w_row.start_trad_primary_bal > 1e-2)
                        or (
                            ctx.has_partner
                            and bool(wctx["p2_ret"])
                            and ref_w_row.start_trad_younger_bal > 1e-2
                        )
                    )
                    w_allow_conv = bool(enable_roth_conversions and has_w_conv_cap)
                    w_qcd1 = float(wctx.get("qcd_1", 0.0))
                    w_qcd2 = float(wctx.get("qcd_2", 0.0))
                else:
                    ce_w = ctx.capex_lookup.for_offset(w_off)
                    co_w, cw_w, cg_w = extract_capex_outflow_and_windfall(ce_w)
                    w_qcd1, w_qcd2 = fold_single_filer_owner_amounts(
                        ctx.has_partner, *extract_capex_qcd_by_owner(ce_w)
                    )
                    w_earned = 0.0
                    w_ss, w_pen = evaluate_household_ss_and_pension_at_age(
                        age=w_a1,
                        has_partner=ctx.has_partner,
                        spouse_age_diff=(ctx.age_2 - ctx.age_1) if ctx.has_partner else 0,
                        primary_end_age=ctx.end_age_1,
                        spouse_end_age=ctx.end_age_2 if ctx.has_partner else None,
                        ss_benefit=work_res.adj_ss_1,
                        ss_start_age=ctx.ss_claim_1,
                        spouse_ss_benefit=work_res.adj_ss_2 if ctx.has_partner else 0.0,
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
                    )
                    debt_w = (
                        (
                            ctx.liab_plan.real_loan_outflow_for_year(w_cal)
                            + ctx.liab_plan.real_cc_retirement_settle_for_year(w_cal)
                            + (work_res.unpaid_cc_shortfall_real if w_off == work_res.ret_offset else 0.0)
                        )
                        if ctx.has_liabilities
                        else 0.0
                    )
                    w_spend = max(0.0, ctx.retirement_base_spend + cg_w + co_w + debt_w)
                    w_nontax = cw_w
                    w_prem = ctx.per_person_aca
                    w_emp1 = 0.0
                    w_emp2 = 0.0
                    w_auto_trad = 0.0
                    w_auto_roth = 0.0
                    w_p1_locked = bool(
                        ctx.enable_sepp
                        and w_pa
                        and work_res.work_sepp_1 is not None
                        and work_res.work_sepp_1.is_in_lock_in(w_a1)
                    )
                    w_p2_locked = bool(
                        ctx.enable_sepp
                        and ctx.has_partner
                        and w_sa
                        and w_a2 is not None
                        and work_res.work_sepp_2 is not None
                        and work_res.work_sepp_2.is_in_lock_in(w_a2)
                    )
                    w_allow_conv = bool(
                        enable_roth_conversions
                        and (
                            (w_pa and not w_p1_locked)
                            or (ctx.has_partner and w_sa and not w_p2_locked)
                        )
                    )
                    net_spend_4d[w_cal] = max(0.0, w_spend - (w_ss + w_pen + w_nontax))

                br_pay_w = 0.0
                st_rmd_w = 0.0
                for s in ctx.ben_specs:
                    if s.account_id in ctx.expiring_ben_trad_ids:
                        continue
                    sb_a = sim_aux_lc.get(s.account_id, 0.0)
                    gb_a = max(0.0, sb_a * (1.0 + w_r))
                    div_a = calculate_beneficiary_rmd_divisor(
                        rule=s.rule,
                        tax_year=w_cal,
                        beneficiary_birth_year=ctx.work_profile.beneficiary_birth_year_for(
                            s.owner, s.beneficiary_birth_year
                        ),
                        death_year=s.death_year,
                        final_year=s.final_year,
                        recalc_spouse=s.recalc_spouse,
                        initial_divisor_override=s.initial_divisor_override,
                    )
                    is_f_a = bool(s.final_year is not None and w_cal >= s.final_year)
                    if gb_a <= 1e-9 or div_a is None:
                        m_a = 0.0
                    elif is_f_a or div_a <= 1.0 + 1e-9:
                        m_a = gb_a
                    else:
                        ytd_lc_off = (
                            (s.ytd_rmd_withdrawn + s.eligible_ytd_qcd_distributed)
                            if w_off == 0
                            else 0.0
                        )
                        rb_a = (
                            rmd_base_map_lc.get(s.account_id, sb_a + ytd_lc_off)
                            if w_off == 0
                            else sb_a
                        )
                        m_a = min(gb_a, max(0.0, (max(0.0, rb_a) / div_a) - ytd_lc_off))
                    sim_aux_lc[s.account_id] = max(0.0, gb_a - m_a)
                    if s.tax_type == ACCOUNT_TYPE_ROTH:
                        br_pay_w += m_a
                    else:
                        st_rmd_w += m_a

                lc_win_specs.append(
                    WindowYearSpec(
                        cal_year=w_cal,
                        age=w_a1,
                        spouse_age=w_a2,
                        is_working=is_w_yr,
                        earned_income=w_earned,
                        pension_income=w_pen,
                        ss_income=w_ss,
                        supplemental_income=0.0,
                        nontaxable_inflow=w_nontax,
                        target_spend=w_spend,
                        r_ret=w_r,
                        market_premium=w_prem,
                        allow_roth_conversion=w_allow_conv,
                        filing_status=w_fs,
                        household_size=w_hh,
                        num_seniors=w_nsen,
                        lookback_seniors_t2=w_lbsen2,
                        lookback_fs_t2=w_lbfs2,
                        irmaa_disc_2=max(1e-6, (1.0 + w_r1) * (1.0 + w_r2)),
                        ben_roth_mandatory_payout=br_pay_w,
                        stretch_ben_trad_rmd=st_rmd_w,
                        stat_age=w_stat_a,
                        primary_rmd_exempt_bal=w_emp1,
                        younger_rmd_exempt_bal=w_emp2,
                        auto_trad_contrib=w_auto_trad,
                        auto_roth_hsa_contrib=w_auto_roth,
                        planned_qcd_primary=w_qcd1,
                        planned_qcd_younger=w_qcd2,
                        primary_qcd_ytd=(ctx.yr0_p1_qcd_ytd if w_off == 0 else 0.0),
                        younger_qcd_ytd=(ctx.yr0_p2_qcd_ytd if w_off == 0 else 0.0),
                        primary_rmd_ytd=(ctx.yr0_p1_rmd_ytd if w_off == 0 else 0.0),
                        younger_rmd_ytd=(ctx.yr0_p2_rmd_ytd if w_off == 0 else 0.0),
                        primary_roth_converted_ytd=(ctx.yr0_p1_roth_conv_ytd if w_off == 0 else 0.0),
                        younger_roth_converted_ytd=(ctx.yr0_p2_roth_conv_ytd if w_off == 0 else 0.0),
                        primary_sepp_ytd=(ctx.yr0_p1_sepp_ytd if w_off == 0 else 0.0),
                        younger_sepp_ytd=(ctx.yr0_p2_sepp_ytd if w_off == 0 else 0.0),
                        primary_rmd_base_override=(ctx.prior_t1_yr0 if w_off == 0 else None),
                        younger_rmd_base_override=(ctx.prior_t2_yr0 if w_off == 0 else None),
                        primary_emp_rmd_base_override=(ctx.raw_yr0_emp_1 if w_off == 0 else None),
                        younger_emp_rmd_base_override=(
                            ctx.raw_yr0_emp_2 if (ctx.has_partner and w_off == 0) else None
                        ),
                        primary_emp_rmd_ytd=(ctx.yr0_p1_emp_rmd_ytd if w_off == 0 else None),
                        younger_emp_rmd_ytd=(
                            ctx.yr0_p2_emp_rmd_ytd if (ctx.has_partner and w_off == 0) else None
                        ),
                        realized_ordinary_income_ytd=(ctx.yr0_realized_ord_ytd if w_off == 0 else 0.0),
                        partner_active=bool(ctx.has_partner and w_pa and w_sa),
                        survivor_is_p2=bool(ctx.has_partner and w_sa and not w_pa),
                    )
                )

            lc_taxable_basis_pct = (
                max(0.0, ctx.x_basis / ctx.x_bal) * 100.0 if ctx.x_bal > 0.0 else 100.0
            )
            v3d_anchor: Optional[Any] = None
            v3d_ret_start: Optional[Any] = None
            gt_3d: Optional[Any] = None
            gr_3d: Optional[Any] = None
            gc_3d: Optional[Any] = None
            post_age_anchor: Optional[int] = None
            anchor_s1_key: Optional[Tuple[Any, ...]] = None
            active_tier_lc = req_tier

            is_self_lc = ctx.eff_optimization_goal == OPTIMIZATION_GOAL_SELF
            ret_eff_lc = (
                compute_retiree_effective_tax_rate(work_res.pre_ret_rows)
                if (is_self_lc and n_ret_years <= 0)
                else 0.0
            )
            if n_ret_years > 0 and (
                (post_ben_offset >= ret_offset and post_ben_offset < ctx.total_horizon)
                or post_ben_offset < ret_offset
            ):
                a1_rs_chk = ctx.age_1 + ret_offset
                a2_rs_chk = ctx.age_2 + ret_offset
                p1_old_chk = not (ctx.has_partner and a2_rs_chk > a1_rs_chk)
                s_ra_chk = a1_rs_chk if p1_old_chk else a2_rs_chk
                s_fa_chk = s_ra_chk + n_ret_years
                post_age_probe = (
                    min(s_fa_chk, s_ra_chk + (post_ben_offset - ret_offset))
                    if post_ben_offset >= ret_offset
                    else s_ra_chk
                )
                s1_anchor, active_tier_lc, s_ra_tmp, _ns_ret, ret_eff_lc = _resolve_retirement_anchor_surface(
                    ctx=ctx, work_res=work_res, real_return=real_return,
                    enable_roth_conversions=enable_roth_conversions, req_tier=req_tier,
                    ret_cash_pct=eff_ret_cash_pct, ret_taxable_yield_rate=eff_ret_yield,
                    norm_spending_policy=norm_spending_policy, swr_adj_cfg=swr_adj_cfg,
                    cap_upper_cfg=cap_upper_cfg, cap_lower_cfg=cap_lower_cfg, floor_cfg=floor_cfg,
                    ben4d_probe_kwargs=(
                        {
                            "year_specs": lc_win_specs, "profile": ctx.work_profile,
                            "expiring_trad_specs": ctx.expiring_ben_trad_specs,
                            "init_trad_bal": ctx.init_work_state.trad_bal,
                            "init_roth_bal": init_work_roth_plus_hsa,
                            "init_cash_bal": ctx.init_work_state.taxable_bal,
                            "init_ben_balances": ctx.ben_bal_map_init,
                            "init_rmd_bases": rmd_base_map_lc, "post_ben_age": post_age_probe,
                            "legacy_tax_rate": ctx.legacy_tax_rate,
                            "roth_heir_factor": ctx.dp_roth_factor,
                            "optimization_goal": ctx.eff_optimization_goal,
                            "taxable_basis_pct": lc_taxable_basis_pct,
                            "initial_roth_contrib_basis": ctx.init_work_state.roth_contrib_basis,
                            "net_spend_by_year": net_spend_4d,
                        }
                        if (post_ben_offset >= ret_offset and post_ben_offset < ctx.total_horizon)
                        else None
                    ),
                )
                net_spend_4d = {**_ns_ret, **net_spend_4d}
                gt_3d = s1_anchor["grid_trad"]
                gr_3d = s1_anchor["grid_roth"]
                gc_3d = s1_anchor["grid_cash"]
                v3d_ret_start = s1_anchor["value_tables"].get(s_ra_tmp)
                if post_ben_offset >= ret_offset and post_ben_offset < ctx.total_horizon:
                    post_age_anchor = post_age_probe
                    v3d_anchor = s1_anchor["value_tables"].get(post_age_anchor)
                    anchor_s1_key = s1_anchor.get("stage1_cache_key")

            _, eff_dp_tr_4d, eff_dp_rf_4d = resolve_dp_terminal_valuation(
                float(real_return), ctx.legacy_tax_rate, ctx.eff_optimization_goal,
                retiree_eff_tax_rate=ret_eff_lc,
            )
            eff_work_prof_4d = (
                replace(ctx.work_profile, legacy_tax_rate=eff_dp_tr_4d)
                if is_self_lc
                else ctx.work_profile
            )
            win_4d_lc, active_tier_lc = resolve_cached_ben4d_window(
                dp_precision=active_tier_lc, year_specs=lc_win_specs, profile=eff_work_prof_4d,
                expiring_trad_specs=ctx.expiring_ben_trad_specs,
                init_trad_bal=ctx.init_work_state.trad_bal,
                init_roth_bal=init_work_roth_plus_hsa,
                init_cash_bal=ctx.init_work_state.taxable_bal,
                init_ben_balances=ctx.ben_bal_map_init, init_rmd_bases=rmd_base_map_lc,
                v_3d_post=v3d_anchor, grid_t_3d=gt_3d, grid_r_3d=gr_3d, grid_c_3d=gc_3d,
                post_ben_age=post_age_anchor, stage1_cache_key=anchor_s1_key,
                legacy_tax_rate=ctx.legacy_tax_rate, roth_heir_factor=eff_dp_rf_4d,
                optimization_goal=ctx.eff_optimization_goal, retiree_eff_tax_rate=ret_eff_lc,
                taxable_basis_pct=lc_taxable_basis_pct,
                initial_roth_contrib_basis=ctx.init_work_state.roth_contrib_basis,
                net_spend_by_year=net_spend_4d,
                allow_sticky_promotion=(anchor_s1_key is None),
            )
            ran_4d_dp = True
            effective_dp_precision = active_tier_lc

            (
                opt_w_rows, opt_w_state, opt_w_agi, opt_ws1, opt_ws2, any_work_act,
            ) = replay_working_beneficiary_4d_window(
                init_work_state=ctx.init_work_state,
                work_year_context=work_res.work_year_context, work_profile=eff_work_prof_4d,
                win_4d=win_4d_lc, expiring_ben_trad_ids=ctx.expiring_ben_trad_ids,
                has_partner=ctx.has_partner, enable_sepp=ctx.enable_sepp,
                enable_roth_conversions=bool(enable_roth_conversions),
                end_age_1=ctx.end_age_1, end_age_2=ctx.end_age_2,
                current_year=ctx.current_year, total_horizon=ctx.total_horizon,
                ret_offset=ret_offset, eff_working_real_return=ctx.eff_working_real_return,
                retirement_real_return=float(real_return), dp_trad_tax_rate=eff_dp_tr_4d,
                dp_roth_factor=eff_dp_rf_4d, prior_2yr_magi=ctx.prior_2yr_magi,
                prior_1yr_magi=ctx.prior_1yr_magi, base_agi_history=work_res.agi_history,
                net_spend_by_year=net_spend_4d, v3d_anchor=v3d_anchor,
                v3d_ret_start=v3d_ret_start, gt_3d=gt_3d, gr_3d=gr_3d, gc_3d=gc_3d,
                prior_t1_yr0=ctx.prior_t1_yr0, prior_t2_yr0=ctx.prior_t2_yr0,
                raw_yr0_emp_1=ctx.raw_yr0_emp_1, raw_yr0_emp_2=ctx.raw_yr0_emp_2,
                init_ben_rmd_bases=ctx.init_ben_rmd_bases,
                yr0_p1_qcd_ytd=ctx.yr0_p1_qcd_ytd, yr0_p2_qcd_ytd=ctx.yr0_p2_qcd_ytd,
                yr0_p1_rmd_ytd=ctx.yr0_p1_rmd_ytd, yr0_p2_rmd_ytd=ctx.yr0_p2_rmd_ytd,
                yr0_p1_emp_rmd_ytd=ctx.yr0_p1_emp_rmd_ytd,
                yr0_p2_emp_rmd_ytd=ctx.yr0_p2_emp_rmd_ytd,
                yr0_p1_roth_conv_ytd=ctx.yr0_p1_roth_conv_ytd,
                yr0_p2_roth_conv_ytd=ctx.yr0_p2_roth_conv_ytd,
                yr0_p1_sepp_ytd=ctx.yr0_p1_sepp_ytd, yr0_p2_sepp_ytd=ctx.yr0_p2_sepp_ytd,
                yr0_realized_ord_ytd=ctx.yr0_realized_ord_ytd, has_yr0_ytd=ctx.has_yr0_ytd,
            )
            if any_work_act:
                opt_pre_ret_rows = opt_w_rows
                opt_ret_state = opt_w_state
                opt_agi_history = opt_w_agi
                opt_work_sepp_1 = opt_ws1
                opt_work_sepp_2 = opt_ws2
                used_working_ben_opt = True

    elif not ctx.has_expiring_ben_trad and ret_offset > 0 and enable_roth_conversions and work_res.work_year_context:
        has_any_convertible_work_yr = any(
            (not work_res.pre_ret_rows[i_w].depleted)
            and (
                (
                    work_res.pre_ret_rows[i_w].start_trad_bal
                    - float(wc["emp_bal_1"])
                    - float(wc["emp_bal_2"])
                )
                > 1e-2
                or (bool(wc["p1_ret"]) and work_res.pre_ret_rows[i_w].start_trad_primary_bal > 1e-2)
                or (
                    ctx.has_partner
                    and bool(wc["p2_ret"])
                    and work_res.pre_ret_rows[i_w].start_trad_younger_bal > 1e-2
                )
            )
            for i_w, wc in enumerate(work_res.work_year_context)
            if i_w < len(work_res.pre_ret_rows)
        )
        if has_any_convertible_work_yr:
            is_self_w3 = ctx.eff_optimization_goal == OPTIMIZATION_GOAL_SELF
            if ctx.has_explicit_working_return:
                w_anchor_r = ctx.eff_working_real_return
                w_anchor_cash_pct = ctx.eff_cash_pct
                w_anchor_yield = ctx.work_taxable_yield_rate
                w_ovr_kw: Dict[str, Any] = {
                    "w_stock_ovr": ctx.work_w_stock, "w_bond_ovr": ctx.work_w_bond,
                    "w_cash_ovr": ctx.work_w_cash, "y_stock_div_ovr": ctx.work_y_stock_div,
                }
            else:
                w_anchor_r = float(real_return)
                w_anchor_cash_pct = eff_ret_cash_pct
                w_anchor_yield = eff_ret_yield
                w_ovr_kw = {}

            def _seam_r0_val(st_0: AccountState, trad_r0: float) -> float:
                return float(
                    terminal_after_tax_value(
                        st_0.trad_bal + st_0.ben_trad_bal,
                        st_0.roth_bal + st_0.hsa_bal + st_0.ben_roth_bal,
                        st_0.taxable_bal,
                        trad_r0,
                        1.0,
                        is_mfj=ctx.has_partner and ctx.work_profile.is_mfj,
                        progressive_heir_tax=False,
                        include_estate_tax=False,
                    )
                )

            seam_precheck_ok = True
            if ctx.has_explicit_working_return and n_ret_years > 0 and not is_self_w3:
                _, pre_tr_w, _ = resolve_dp_terminal_valuation(
                    w_anchor_r, ctx.legacy_tax_rate, ctx.eff_optimization_goal,
                )
                pre_prof_w = replace(
                    ctx.work_profile,
                    optimization_goal=OPTIMIZATION_GOAL_SELF,
                    legacy_tax_rate=pre_tr_w,
                )
                pre_rows_w, pre_st_w, _, _, _, pre_any_w = solve_working_conversion_3d_window(
                    init_work_state=ctx.init_work_state,
                    work_year_context=work_res.work_year_context, work_profile=pre_prof_w,
                    has_partner=ctx.has_partner, enable_sepp=ctx.enable_sepp,
                    end_age_1=ctx.end_age_1, end_age_2=ctx.end_age_2,
                    current_year=ctx.current_year, total_horizon=ctx.total_horizon,
                    ret_offset=ret_offset, eff_working_real_return=ctx.eff_working_real_return,
                    retirement_real_return=w_anchor_r, dp_trad_tax_rate=pre_tr_w,
                    dp_roth_factor=1.0, prior_2yr_magi=ctx.prior_2yr_magi,
                    prior_1yr_magi=ctx.prior_1yr_magi, base_agi_history=work_res.agi_history,
                    net_spend_by_year=net_spend_map_w, dp_precision=req_tier,
                    prior_t1_yr0=ctx.prior_t1_yr0, prior_t2_yr0=ctx.prior_t2_yr0,
                    raw_yr0_emp_1=ctx.raw_yr0_emp_1, raw_yr0_emp_2=ctx.raw_yr0_emp_2,
                    init_ben_rmd_bases=ctx.init_ben_rmd_bases,
                    yr0_p1_qcd_ytd=ctx.yr0_p1_qcd_ytd, yr0_p2_qcd_ytd=ctx.yr0_p2_qcd_ytd,
                    yr0_p1_rmd_ytd=ctx.yr0_p1_rmd_ytd, yr0_p2_rmd_ytd=ctx.yr0_p2_rmd_ytd,
                    yr0_p1_emp_rmd_ytd=ctx.yr0_p1_emp_rmd_ytd,
                    yr0_p2_emp_rmd_ytd=ctx.yr0_p2_emp_rmd_ytd,
                    yr0_p1_roth_conv_ytd=ctx.yr0_p1_roth_conv_ytd,
                    yr0_p2_roth_conv_ytd=ctx.yr0_p2_roth_conv_ytd,
                    yr0_p1_sepp_ytd=ctx.yr0_p1_sepp_ytd, yr0_p2_sepp_ytd=ctx.yr0_p2_sepp_ytd,
                    yr0_realized_ord_ytd=ctx.yr0_realized_ord_ytd, has_yr0_ytd=ctx.has_yr0_ytd,
                )
                seam_precheck_ok = bool(
                    pre_any_w
                    and not any(r_p.depleted for r_p in pre_rows_w)
                    and _seam_r0_val(pre_st_w, pre_tr_w) > _seam_r0_val(work_res.curr_state, pre_tr_w) + 0.5
                )

            if seam_precheck_ok:
                v3d_post_w: Optional[Any] = None
                gt_3d_w: Optional[Any] = None
                gr_3d_w: Optional[Any] = None
                gc_3d_w: Optional[Any] = None
                active_tier_w = req_tier
                full_ns_w = dict(net_spend_map_w)
                w_ret_eff = (
                    compute_retiree_effective_tax_rate(work_res.pre_ret_rows)
                    if (is_self_w3 and n_ret_years <= 0)
                    else 0.0
                )
                if n_ret_years > 0:
                    s1_w, active_tier_w, s_ra_w, ns_ret_w, w_ret_eff = _resolve_retirement_anchor_surface(
                        ctx=ctx, work_res=work_res, real_return=w_anchor_r,
                        enable_roth_conversions=enable_roth_conversions, req_tier=req_tier,
                        ret_cash_pct=w_anchor_cash_pct, ret_taxable_yield_rate=w_anchor_yield,
                        norm_spending_policy=norm_spending_policy, swr_adj_cfg=swr_adj_cfg,
                        cap_upper_cfg=cap_upper_cfg, cap_lower_cfg=cap_lower_cfg, floor_cfg=floor_cfg,
                        use_working_seam_cache=bool(ctx.has_explicit_working_return), **w_ovr_kw,
                    )
                    v3d_post_w = s1_w["value_tables"].get(s_ra_w)
                    gt_3d_w = s1_w["grid_trad"]
                    gr_3d_w = s1_w["grid_roth"]
                    gc_3d_w = s1_w["grid_cash"]
                    full_ns_w = {**ns_ret_w, **net_spend_map_w}
                _, w_dp_trad_rate, w_dp_roth_factor = resolve_dp_terminal_valuation(
                    w_anchor_r, ctx.legacy_tax_rate, ctx.eff_optimization_goal,
                    retiree_eff_tax_rate=w_ret_eff,
                )
                eff_work_prof_3d = (
                    replace(ctx.work_profile, legacy_tax_rate=w_dp_trad_rate)
                    if is_self_w3
                    else ctx.work_profile
                )

                (
                    w3d_rows, w3d_state, w3d_agi, w3d_s1, w3d_s2, any_w3d_conv,
                ) = solve_working_conversion_3d_window(
                    init_work_state=ctx.init_work_state,
                    work_year_context=work_res.work_year_context, work_profile=eff_work_prof_3d,
                    has_partner=ctx.has_partner, enable_sepp=ctx.enable_sepp,
                    end_age_1=ctx.end_age_1, end_age_2=ctx.end_age_2,
                    current_year=ctx.current_year, total_horizon=ctx.total_horizon,
                    ret_offset=ret_offset, eff_working_real_return=ctx.eff_working_real_return,
                    retirement_real_return=w_anchor_r, dp_trad_tax_rate=w_dp_trad_rate,
                    dp_roth_factor=w_dp_roth_factor, prior_2yr_magi=ctx.prior_2yr_magi,
                    prior_1yr_magi=ctx.prior_1yr_magi, base_agi_history=work_res.agi_history,
                    net_spend_by_year=full_ns_w, dp_precision=active_tier_w,
                    v_3d_post=v3d_post_w, grid_t_3d=gt_3d_w, grid_r_3d=gr_3d_w, grid_c_3d=gc_3d_w,
                    prior_t1_yr0=ctx.prior_t1_yr0, prior_t2_yr0=ctx.prior_t2_yr0,
                    raw_yr0_emp_1=ctx.raw_yr0_emp_1, raw_yr0_emp_2=ctx.raw_yr0_emp_2,
                    init_ben_rmd_bases=ctx.init_ben_rmd_bases,
                    yr0_p1_qcd_ytd=ctx.yr0_p1_qcd_ytd, yr0_p2_qcd_ytd=ctx.yr0_p2_qcd_ytd,
                    yr0_p1_rmd_ytd=ctx.yr0_p1_rmd_ytd, yr0_p2_rmd_ytd=ctx.yr0_p2_rmd_ytd,
                    yr0_p1_emp_rmd_ytd=ctx.yr0_p1_emp_rmd_ytd,
                    yr0_p2_emp_rmd_ytd=ctx.yr0_p2_emp_rmd_ytd,
                    yr0_p1_roth_conv_ytd=ctx.yr0_p1_roth_conv_ytd,
                    yr0_p2_roth_conv_ytd=ctx.yr0_p2_roth_conv_ytd,
                    yr0_p1_sepp_ytd=ctx.yr0_p1_sepp_ytd, yr0_p2_sepp_ytd=ctx.yr0_p2_sepp_ytd,
                    yr0_realized_ord_ytd=ctx.yr0_realized_ord_ytd, has_yr0_ytd=ctx.has_yr0_ytd,
                )
                if any_w3d_conv and not any(r_w.depleted for r_w in w3d_rows):
                    def _score_seam_state(st_s: AccountState, agi_s: Dict[int, float]) -> float:
                        ret_sy = ctx.current_year + ret_offset
                        pv_seam = 0.0
                        for k_ir in (0, 1):
                            if k_ir >= n_ret_years:
                                continue
                            a1_ir = ctx.age_1 + ret_offset + k_ir
                            n_sen_ir = ctx.work_profile.num_seniors_at_age(a1_ir)
                            if n_sen_ir <= 0:
                                continue
                            fs_ir = ctx.work_profile.survivor_status_at(a1_ir)[0]
                            lb_yr = ret_sy + k_ir - 2
                            ic_opt, _ = get_irmaa_tier_cost(float(agi_s.get(lb_yr, 0.0)), fs_ir, n_sen_ir)
                            ic_ref, _ = get_irmaa_tier_cost(float(work_res.agi_history.get(lb_yr, 0.0)), fs_ir, n_sen_ir)
                            disc_ir = max(1e-6, (1.0 + w_anchor_r) ** k_ir)
                            pv_seam += (ic_opt - ic_ref) / disc_ir
                        if pv_seam >= 0.0:
                            et_s, er_s, ec_s, iunf_s = deduct_deferred_irmaa_pv_scalar(
                                st_s.trad_bal, st_s.roth_bal + st_s.hsa_bal, st_s.taxable_bal, pv_seam, w_dp_trad_rate
                            )
                        else:
                            et_s, er_s, ec_s, iunf_s = (
                                st_s.trad_bal, st_s.roth_bal + st_s.hsa_bal, st_s.taxable_bal - pv_seam, 0.0
                            )
                        if v3d_post_w is not None and gt_3d_w is not None and gr_3d_w is not None and gc_3d_w is not None:
                            return (
                                trilinear_interpolate_3d(
                                    gt_3d_w, gr_3d_w, gc_3d_w, v3d_post_w, et_s, er_s, ec_s
                                )
                                - 2.0 * iunf_s
                            )
                        return float(
                            terminal_after_tax_value(
                                et_s + st_s.ben_trad_bal, er_s + st_s.ben_roth_bal, ec_s,
                                w_dp_trad_rate, w_dp_roth_factor,
                                is_mfj=ctx.has_partner and ctx.work_profile.is_mfj,
                                progressive_heir_tax=(not is_self_w3),
                                include_estate_tax=(False if is_self_w3 else None),
                            )
                        ) - 2.0 * iunf_s

                    seam_r0_ok = (
                        not (ctx.has_explicit_working_return and n_ret_years > 0)
                        or _seam_r0_val(w3d_state, w_dp_trad_rate) > _seam_r0_val(work_res.curr_state, w_dp_trad_rate) + 1.0
                    )
                    if seam_r0_ok and _score_seam_state(w3d_state, w3d_agi) > _score_seam_state(work_res.curr_state, work_res.agi_history) + 1.0:
                        opt_pre_ret_rows = w3d_rows
                        opt_ret_state = w3d_state
                        opt_agi_history = w3d_agi
                        opt_work_sepp_1 = w3d_s1
                        opt_work_sepp_2 = w3d_s2
                        used_working_ben_opt = True
                if n_ret_years <= 0:
                    ran_4d_dp = True
                    effective_dp_precision = active_tier_w

    return WorkingBeneficiaryOptResult(
        opt_pre_ret_rows=opt_pre_ret_rows,
        opt_ret_state=opt_ret_state,
        opt_agi_history=opt_agi_history,
        opt_work_sepp_1=opt_work_sepp_1,
        opt_work_sepp_2=opt_work_sepp_2,
        used_working_ben_opt=used_working_ben_opt,
        ran_4d_dp=ran_4d_dp,
        effective_dp_precision=effective_dp_precision,
    )
