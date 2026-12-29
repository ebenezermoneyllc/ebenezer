"""
Two-Person Retirement Projection & UI Payload Adapter for Ebenezer Money.

Maps Ebenezer Money's SQLite user profile, two-person account buckets, and per-year CapEx
register schedule into `ebenezer.finance.lifecycle_orchestrator.simulate_lifecycle_trajectories`
and formats the returned strongly typed `LifecycleTrajectoryResult` into Ebenezer Money's UI payload.
"""

from dataclasses import dataclass
import functools
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union
import numpy as np

from ebenezer.db.accounts_and_portfolios import list_accounts
from ebenezer.finance.date_utils import user_today

from ebenezer.config import (
    CALC_DEFAULT_CHANGE_CAP_LOWER, CALC_DEFAULT_CHANGE_CAP_UPPER, CALC_DEFAULT_INFLATION_RATE,
    CALC_DEFAULT_SWR_ADJUSTMENT, CALC_DEFAULT_WITHDRAWAL_FLOOR, DEFAULT_ASSET_LOCATION_MODE,
    DEFAULT_DO_CONVERSIONS, DEFAULT_EXTEND_SALT_CAP, DEFAULT_FUTURE_STATE, DEFAULT_INFLATION_RATE,
    DEFAULT_ITEMIZED_DEDUCTION_MODE, DEFAULT_LOCAL_TAX_RATE_PCT, DEFAULT_MC_RUNS, DEFAULT_MC_SEED,
    DEFAULT_OPTIMIZATION_GOAL, DEFAULT_SWR_TARGET_PCT, DecumulationKeys, OPTIMIZATION_GOAL_HEIRS,
    PROFILE_MIN_RETIREMENT_AGE, RETIREMENT_PLANNING_MODE_FIXED_BOTH,
    RETIREMENT_PLANNING_MODE_SOLVE_AGE, RETIREMENT_PLANNING_MODE_SOLVE_SPEND,
    RETIREMENT_SPEND_MODE_PLANNED_BUDGET, SURVIVAL_FLOOR_DOLLARS,
)
from ebenezer.finance.asset_location import normalize_asset_location_mode
from ebenezer.finance.decumulation_models import (
    AnnualTrajectoryRow, evaluate_household_ss_and_pension_at_age, normalize_optimization_goal,
    normalize_retirement_planning_mode, normalize_retirement_spend_mode, resolve_guardrail_params,
    resolve_partner_work_horizon, sum_retirement_spending_rows, summarize_retirement_spending_rows,
    validate_guardrail_params,
)
from ebenezer.finance.liability_engine import resolve_household_liability_payoff_plan
from ebenezer.finance.lifecycle_orchestrator import simulate_lifecycle_trajectories
from ebenezer.finance.time_to_fi_engine import MAX_SIM_YEARS, evaluate_accumulation_readiness
from ebenezer.finance.working_accumulation_step import (
    extract_capex_outflow_and_windfall, require_profile_or_bucket_input, resolve_legacy_tax_rate,
)
from ebenezer.finance.working_beneficiary_opt import build_capex_lookup
from ebenezer.finance.dp_common import (
    compute_guardrail_target_spend, compute_next_guardrail_swr, normalize_spending_policy,
)
from ebenezer.finance.sor_engine import simulate_monte_carlo_paths
from ebenezer.finance.tax_engine import (
    DEFAULT_LEGACY_TAX_RATE, FILING_STATUS_MARRIED_JOINT, adjust_ss_benefit_for_claim_age,
    calculate_terminal_deferred_trad_tax, fold_single_filer_owner_amounts,
    normalize_filing_status, resolve_effective_has_partner, roth_inheritance_value_factor,
    terminal_after_tax_value,
)


@dataclass(frozen=True)
class PlanningContext:
    """Normalized two-person planning context shared across projection and lifecycle bridges."""

    current_year: int
    filing_status: str
    is_mfj: bool
    has_partner: bool
    age: int
    retirement_age: int
    plan_end_age: int
    birth_year: int
    is_retired: bool
    spouse_age: Optional[int]
    spouse_retirement_age: Optional[int]
    spouse_plan_end_age: Optional[int]
    spouse_is_retired: bool
    spouse_birth_year: Optional[int]
    spouse_age_diff: int
    effectively_retired: bool
    household_size: int
    state: str
    state_tax_rate: float
    aca_benchmark_premium: float
    per_person_aca_premium: float
    prior_2yr_magi: float
    prior_1yr_magi: float
    legacy_tax_rate: float
    employer_plan_bal: float
    spouse_employer_plan_bal: float
    enable_sepp: bool
    spending_policy: str
    swr_adjustment: float
    change_cap_upper: float
    change_cap_lower: float
    withdrawal_floor: float
    trad_bal: float
    person_1_trad_bal: float
    person_2_trad_bal: float
    younger_spouse_trad_share: float
    roth_bal: float
    taxable_bal: float
    cash_bal: float
    taxable_basis_total: float
    beneficiary_trad_bal: float = 0.0
    beneficiary_roth_bal: float = 0.0
    beneficiary_accounts: Tuple[Dict[str, Any], ...] = ()
    optimization_goal: str = DEFAULT_OPTIMIZATION_GOAL
    local_tax_rate: float = DEFAULT_LOCAL_TAX_RATE_PCT
    future_state: str = DEFAULT_FUTURE_STATE
    future_state_year: Optional[int] = None
    extend_salt_cap: bool = DEFAULT_EXTEND_SALT_CAP
    asset_location_mode: str = DEFAULT_ASSET_LOCATION_MODE
    itemized_deduction_mode: str = DEFAULT_ITEMIZED_DEDUCTION_MODE


def build_planning_context(
    profile: Dict[str, Any],
    buckets: Optional[Dict[str, Any]] = None,
    current_year: Optional[int] = None,
) -> PlanningContext:
    """
    Resolves canonical two-person ages, filing status, retirement flags, healthcare parameters,
    and account bucket splits from `profile` and `buckets` using `DecumulationKeys`.
    """
    resolved_year = (
        int(current_year)
        if current_year is not None
        else (
            int(str(buckets["as_of_date"])[:4])
            if (buckets and str(buckets.get("as_of_date") or "")[:4].isdigit())
            else user_today(profile.get(DecumulationKeys.USER_TIMEZONE)).year
        )
    )
    norm_fs = normalize_filing_status(
        profile.get(DecumulationKeys.FILING_STATUS, FILING_STATUS_MARRIED_JOINT)
    )
    is_mfj = norm_fs == FILING_STATUS_MARRIED_JOINT
    has_partner = resolve_effective_has_partner(
        norm_fs, profile.get(DecumulationKeys.HAS_PARTNER, is_mfj)
    )

    age = int(profile[DecumulationKeys.AGE])
    raw_ret_age = int(profile[DecumulationKeys.RETIREMENT_AGE])
    plan_end_age = max(age, int(profile.get(DecumulationKeys.PLAN_END_AGE, 95)))
    birth_year = int(profile.get(DecumulationKeys.BIRTH_YEAR, resolved_year - age))
    is_retired = bool(profile.get(DecumulationKeys.IS_RETIRED, False))
    p1_horizon = resolve_partner_work_horizon(
        max(18, min(120, age)),
        max(18, min(120, raw_ret_age)),
        is_retired,
    )
    p1_eff_retired = bool(p1_horizon["effectively_retired"])
    ret_age = raw_ret_age if p1_eff_retired else int(p1_horizon["effective_retirement_age"])

    if has_partner:
        spouse_age = int(profile.get(DecumulationKeys.SPOUSE_AGE) or age)
        raw_spouse_ret_age = int(profile.get(DecumulationKeys.SPOUSE_RETIREMENT_AGE) or raw_ret_age)
        raw_sp_end = profile.get(
            DecumulationKeys.SPOUSE_PLAN_END_AGE,
            profile.get(DecumulationKeys.PLAN_END_AGE, 95),
        )
        spouse_plan_end_age: Optional[int] = max(spouse_age, int(raw_sp_end))
        spouse_is_retired = bool(profile.get(DecumulationKeys.SPOUSE_IS_RETIRED, False))
        p2_horizon = resolve_partner_work_horizon(
            max(18, min(120, spouse_age)),
            max(18, min(120, raw_spouse_ret_age)),
            spouse_is_retired,
        )
        p2_eff_retired = bool(p2_horizon["effectively_retired"])
        spouse_ret_age: Optional[int] = (
            raw_spouse_ret_age if p2_eff_retired else int(p2_horizon["effective_retirement_age"])
        )
        spouse_birth_year = int(
            profile.get(DecumulationKeys.SPOUSE_BIRTH_YEAR) or (resolved_year - spouse_age)
        )
        spouse_age_diff = spouse_age - age
    else:
        spouse_age = None
        spouse_ret_age = None
        spouse_plan_end_age = None
        spouse_is_retired = True
        p2_eff_retired = True
        spouse_birth_year = None
        spouse_age_diff = 0

    effectively_retired = p1_eff_retired and p2_eff_retired

    household_size = max(
        2 if has_partner else 1,
        int(profile.get(DecumulationKeys.HOUSEHOLD_SIZE, 2 if has_partner else 1)),
    )
    state = str(require_profile_or_bucket_input(profile, DecumulationKeys.STATE, "profile")).strip().upper()
    if not state:
        raise ValueError("profile['state'] is required and cannot be empty.")
    state_tax_rate = max(
        0.0, float(require_profile_or_bucket_input(profile, DecumulationKeys.STATE_TAX_RATE, "profile"))
    )
    local_tax_rate = max(
        0.0, float(profile.get(DecumulationKeys.LOCAL_TAX_RATE, DEFAULT_LOCAL_TAX_RATE_PCT) or 0.0)
    )
    future_state = str(profile.get(DecumulationKeys.FUTURE_STATE, DEFAULT_FUTURE_STATE) or "").strip().upper()
    raw_fut_yr = profile.get(DecumulationKeys.FUTURE_STATE_YEAR)
    future_state_year: Optional[int] = (
        int(raw_fut_yr) if (future_state and raw_fut_yr is not None) else None
    )
    extend_salt_cap = bool(profile.get(DecumulationKeys.EXTEND_SALT_CAP, DEFAULT_EXTEND_SALT_CAP))
    asset_location_mode = normalize_asset_location_mode(
        profile.get(DecumulationKeys.ASSET_LOCATION_MODE, DEFAULT_ASSET_LOCATION_MODE),
        strict=False,
    )
    raw_item_mode = str(
        profile.get(DecumulationKeys.ITEMIZED_DEDUCTION_MODE, DEFAULT_ITEMIZED_DEDUCTION_MODE)
        or DEFAULT_ITEMIZED_DEDUCTION_MODE
    ).strip().lower()
    itemized_deduction_mode = (
        raw_item_mode
        if raw_item_mode in ("from_register", "custom_override")
        else DEFAULT_ITEMIZED_DEDUCTION_MODE
    )
    aca_benchmark_premium = max(
        0.0, float(require_profile_or_bucket_input(profile, DecumulationKeys.ACA_BENCHMARK_PREMIUM, "profile"))
    )
    per_person_aca_premium = aca_benchmark_premium / max(1, household_size)
    prior_2yr_magi = max(
        0.0, float(require_profile_or_bucket_input(profile, DecumulationKeys.PRIOR_2YR_MAGI, "profile"))
    )
    prior_1yr_magi = max(
        0.0, float(require_profile_or_bucket_input(profile, DecumulationKeys.PRIOR_1YR_MAGI, "profile"))
    )
    legacy_tax_rate = resolve_legacy_tax_rate(profile)
    optimization_goal = normalize_optimization_goal(
        profile.get(DecumulationKeys.OPTIMIZATION_GOAL), strict=False
    )
    b_map = buckets if buckets is not None else {}
    employer_plan_bal, spouse_employer_plan_bal = fold_single_filer_owner_amounts(
        has_partner,
        max(0.0, float(b_map.get("derived_p1_employer_plan_bal", 0.0) or 0.0)),
        max(0.0, float(b_map.get("derived_p2_employer_plan_bal", 0.0) or 0.0)),
    )
    enable_sepp = bool(profile.get(DecumulationKeys.ENABLE_SEPP, False))
    raw_pol = str(
        profile.get(DecumulationKeys.SPENDING_POLICY, DecumulationKeys.SPENDING_POLICY_FIXED)
    )
    spending_policy = normalize_spending_policy(raw_pol)
    swr_adjustment, change_cap_upper, change_cap_lower, withdrawal_floor = resolve_guardrail_params(
        profile
    )

    raw_ben_accts = b_map.get(DecumulationKeys.BENEFICIARY_ACCOUNTS) or []
    ben_accts_tuple = tuple(dict(a) for a in raw_ben_accts if isinstance(a, dict))
    ben_trad_bal = max(0.0, float(b_map.get(DecumulationKeys.BENEFICIARY_TRAD_BAL, 0.0) or 0.0))
    ben_roth_bal = max(0.0, float(b_map.get(DecumulationKeys.BENEFICIARY_ROTH_BAL, 0.0) or 0.0))
    trad_bal = max(0.0, float(b_map.get(DecumulationKeys.TRAD_BAL, 0.0)))
    personal_trad_bal = max(0.0, trad_bal - ben_trad_bal)
    if has_partner:
        p1_raw = float(require_profile_or_bucket_input(b_map, DecumulationKeys.PERSON_1_TRAD_BAL, "buckets"))
        p2_raw = float(require_profile_or_bucket_input(b_map, DecumulationKeys.PERSON_2_TRAD_BAL, "buckets"))
    else:
        p1_raw = personal_trad_bal
        p2_raw = 0.0
    if has_partner and (p1_raw + p2_raw) > 0.0:
        scale_t = personal_trad_bal / (p1_raw + p2_raw)
        p1_trad = p1_raw * scale_t
        p2_trad = p2_raw * scale_t
    else:
        p1_trad = personal_trad_bal
        p2_trad = 0.0
    younger_share = (
        float(b_map.get(DecumulationKeys.YOUNGER_SPOUSE_TRAD_SHARE, 0.0)) if has_partner else 0.0
    )
    roth_bal = max(0.0, float(b_map.get(DecumulationKeys.ROTH_BAL, 0.0)))
    taxable_bal = max(0.0, float(b_map.get(DecumulationKeys.TAXABLE_BAL, 0.0)))
    cash_bal = max(0.0, float(b_map.get(DecumulationKeys.CASH_BAL, 0.0)))
    taxable_basis_total = max(
        0.0, float(require_profile_or_bucket_input(b_map, DecumulationKeys.TAXABLE_BASIS_TOTAL, "buckets"))
    )

    return PlanningContext(
        current_year=resolved_year,
        filing_status=norm_fs,
        is_mfj=is_mfj,
        has_partner=has_partner,
        age=age,
        retirement_age=ret_age,
        plan_end_age=plan_end_age,
        birth_year=birth_year,
        is_retired=is_retired,
        spouse_age=spouse_age,
        spouse_retirement_age=spouse_ret_age,
        spouse_plan_end_age=spouse_plan_end_age,
        spouse_is_retired=spouse_is_retired,
        spouse_birth_year=spouse_birth_year,
        spouse_age_diff=spouse_age_diff,
        effectively_retired=effectively_retired,
        household_size=household_size,
        state=state,
        state_tax_rate=state_tax_rate,
        aca_benchmark_premium=aca_benchmark_premium,
        per_person_aca_premium=per_person_aca_premium,
        prior_2yr_magi=prior_2yr_magi,
        prior_1yr_magi=prior_1yr_magi,
        legacy_tax_rate=legacy_tax_rate,
        employer_plan_bal=employer_plan_bal,
        spouse_employer_plan_bal=spouse_employer_plan_bal,
        enable_sepp=enable_sepp,
        spending_policy=spending_policy,
        swr_adjustment=swr_adjustment,
        change_cap_upper=change_cap_upper,
        change_cap_lower=change_cap_lower,
        withdrawal_floor=withdrawal_floor,
        trad_bal=trad_bal,
        person_1_trad_bal=p1_trad,
        person_2_trad_bal=p2_trad,
        younger_spouse_trad_share=younger_share,
        roth_bal=roth_bal,
        taxable_bal=taxable_bal,
        cash_bal=cash_bal,
        taxable_basis_total=taxable_basis_total,
        beneficiary_trad_bal=ben_trad_bal,
        beneficiary_roth_bal=ben_roth_bal,
        beneficiary_accounts=ben_accts_tuple,
        optimization_goal=optimization_goal,
        local_tax_rate=local_tax_rate,
        future_state=future_state,
        future_state_year=future_state_year,
        extend_salt_cap=extend_salt_cap,
        asset_location_mode=asset_location_mode,
        itemized_deduction_mode=itemized_deduction_mode,
    )


def format_trajectory_row_for_ui(
    row: AnnualTrajectoryRow,
    legacy_tax_rate: float = DEFAULT_LEGACY_TAX_RATE,
    roth_heir_factor: float = 1.0,
    *,
    is_mfj: bool = False,
) -> Dict[str, Any]:
    """Serializes a Person-1-oriented `AnnualTrajectoryRow` into Ebenezer Money's UI payload dictionary."""
    after_tax_bal = max(
        0.0,
        float(
            terminal_after_tax_value(
                row.trad_bal + row.ben_trad_bal,
                row.roth_bal + row.hsa_bal + row.ben_roth_bal,
                row.taxable_bal,
                float(legacy_tax_rate),
                float(roth_heir_factor),
                is_mfj=is_mfj,
            )
        ),
    )
    ben_flows_ui = [
        {
            "account_id": int(bf.account_id),
            "name": str(bf.name),
            "owner": str(bf.owner),
            "tax_type": str(bf.tax_type),
            "rule": str(bf.rule),
            "divisor": round(float(bf.divisor), 1) if bf.divisor is not None else None,
            "start_bal": round(float(bf.start_bal), 2),
            "mandatory_rmd": round(float(bf.mandatory_rmd), 2),
            "voluntary_draw": round(float(bf.voluntary_draw), 2),
            "total_draw": round(float(bf.total_draw), 2),
            "end_bal": round(float(bf.end_bal), 2),
            "is_final_year": bool(bf.is_final_year),
        }
        for bf in row.beneficiary_flows
    ]
    return {
        DecumulationKeys.YEAR: int(row.year),
        DecumulationKeys.AGE: int(row.age),
        DecumulationKeys.SPOUSE_AGE: int(row.spouse_age) if row.spouse_age is not None else None,
        DecumulationKeys.TRAD_BAL: round(row.trad_bal, 2),
        DecumulationKeys.PERSON_1_TRAD_BAL: round(row.trad_primary_bal, 2),
        DecumulationKeys.PERSON_2_TRAD_BAL: round(row.trad_younger_bal, 2),
        DecumulationKeys.ROTH_BAL: round(row.roth_bal + row.hsa_bal, 2),
        "roth_only_bal": round(row.roth_bal, 2),
        DecumulationKeys.HSA_BAL: round(row.hsa_bal, 2),
        DecumulationKeys.TAXABLE_BAL: round(row.taxable_bal, 2),
        "ben_trad_bal": round(row.ben_trad_bal, 2),
        "ben_roth_bal": round(row.ben_roth_bal, 2),
        DecumulationKeys.TOTAL_BAL: round(row.total_bal, 2),
        DecumulationKeys.LIABILITY_BAL: round(row.liability_bal, 2),
        DecumulationKeys.DEBT_PAYMENTS: round(row.debt_payments, 2),
        "after_tax_bal": round(after_tax_bal, 2),
        DecumulationKeys.DEPLETED: bool(row.depleted),
        DecumulationKeys.TARGET_SPEND: round(row.target_spend, 2),
        DecumulationKeys.ACTUAL_SPEND: round(max(0.0, row.actual_spend), 2),
        DecumulationKeys.PORTFOLIO_SPENDING_FUNDED: round(row.portfolio_spending_funded, 2),
        DecumulationKeys.CAPEX_NET_FLOW: round(row.capex_net_flow, 2),
        DecumulationKeys.NONTAXABLE_INFLOW: round(row.nontaxable_inflow, 2),
        DecumulationKeys.SS_INCOME: round(row.ss_income, 2),
        DecumulationKeys.PENSION_INCOME: round(row.pension_income + row.supplemental_income, 2),
        DecumulationKeys.FORCED_RMD: round(row.forced_rmd, 2),
        DecumulationKeys.PERSONAL_FORCED_RMD: round(row.personal_forced_rmd, 2),
        DecumulationKeys.QCD_DISTRIBUTION: round(row.qcd_distribution, 2),
        DecumulationKeys.BENEFICIARY_MANDATORY_RMD: round(row.ben_mandatory_rmd, 2),
        DecumulationKeys.BENEFICIARY_VOLUNTARY_DRAW: round(row.ben_voluntary_draw, 2),
        DecumulationKeys.BENEFICIARY_TOTAL_DRAW: round(row.ben_total_draw, 2),
        DecumulationKeys.BENEFICIARY_ROTH_DRAW: round(row.ben_roth_draw, 2),
        "beneficiary_flows": ben_flows_ui,
        DecumulationKeys.ACTUAL_CONVERSION: round(row.actual_conversion, 2),
        DecumulationKeys.W_TAXABLE: round(row.total_taxable_withdrawal, 2),
        DecumulationKeys.W_TRAD: round(row.total_trad_withdrawal, 2),
        DecumulationKeys.W_ROTH: round(row.total_roth_withdrawal, 2),
        "w_hsa": round(row.total_hsa_withdrawal, 2),
        DecumulationKeys.REALIZED_LTCG: round(row.realized_ltcg, 2),
        "taxable_qualified_dividends": round(row.taxable_qualified_dividends, 2),
        "roth_contrib_basis": round(row.roth_contrib_basis, 2),
        "roth_recapture_penalty": round(row.roth_recapture_penalty, 2),
        DecumulationKeys.MAGI: round(row.magi, 2),
        DecumulationKeys.ACA_MAGI: round(row.aca_magi, 2),
        DecumulationKeys.AGI: round(row.agi, 2),
        DecumulationKeys.FED_TAX: round(row.fed_tax, 2),
        DecumulationKeys.STATE_TAX: round(row.state_tax, 2),
        DecumulationKeys.PENALTY: round(row.penalty, 2),
        DecumulationKeys.HEALTH_COST: round(row.health_cost, 2),
        DecumulationKeys.ACA_SUBSIDY: round(row.aca_subsidy, 2),
        DecumulationKeys.IRMAA_COST: round(row.irmaa_cost, 2),
        DecumulationKeys.IRMAA_TIER: int(row.irmaa_tier),
        DecumulationKeys.TOTAL_TAX: round(row.total_tax, 2),
        DecumulationKeys.TOTAL_FRICTION: round(row.total_friction, 2),
        DecumulationKeys.MARGINAL_RATE: round(row.marginal_rate, 4),
        DecumulationKeys.SHORTFALL: round(row.shortfall, 2),
    }


SORR_SHOCK_SCENARIOS: Tuple[Dict[str, Any], ...] = (
    {
        "id": "none",
        "label": "Baseline (No Extra Early Shock)",
        "short_label": "Baseline",
        "description": "Normal market volatility from retirement start",
        "shock_returns": [],
    },
    {
        "id": "early_bear_2yr",
        "label": "Early Bear Market (-20% Yr 1, -15% Yr 2)",
        "short_label": "Early Bear (-20%/-15%)",
        "description": "Two consecutive negative return years immediately at retirement",
        "shock_returns": [-0.20, -0.15],
    },
    {
        "id": "severe_crash_3yr",
        "label": "Severe 3-Year Crash (-30% Yr 1, -15% Yr 2, -5% Yr 3)",
        "short_label": "Severe Crash (-30%/-15%/-5%)",
        "description": "Deep multi-year bear market at retirement onset before recovery",
        "shock_returns": [-0.30, -0.15, -0.05],
    },
    {
        "id": "lost_decade_5yr",
        "label": "5-Year Stagnation (-15% Yr 1, -10% Yr 2, 0% Yr 3–5)",
        "short_label": "5-Year Stagnation",
        "description": "Prolonged low-return stretch in early retirement",
        "shock_returns": [-0.15, -0.10, 0.0, 0.0, 0.0],
    },
)


def evaluate_early_retirement_sorr_scenarios(
    initial_wealth: float,
    annual_spend: float,
    retirement_age: int,
    start_year: int,
    horizon_years: int,
    real_return: float,
    volatility: float,
    ss_benefit: float = 0.0,
    ss_start_age: int = 67,
    pension_amount: float = 0.0,
    pension_start_age: int = 0,
    pension_end_age: int = 95,
    spending_policy: str = "fixed",
    mc_runs: int = DEFAULT_MC_RUNS,
    swr_adjustment: float = CALC_DEFAULT_SWR_ADJUSTMENT,
    change_cap_upper: float = CALC_DEFAULT_CHANGE_CAP_UPPER,
    change_cap_lower: float = CALC_DEFAULT_CHANGE_CAP_LOWER,
    withdrawal_floor: float = CALC_DEFAULT_WITHDRAWAL_FLOOR,
    pension_has_cola: bool = False,
    inflation_rate: float = 0.0,
    pension_anchor_age: Optional[int] = None,
    spouse_pension_amount: float = 0.0,
    spouse_pension_start_age: int = 0,
    spouse_pension_end_age: int = 95,
    spouse_pension_has_cola: bool = False,
    spouse_pension_anchor_age: Optional[int] = None,
    spouse_age_diff: int = 0,
    ss_by_year: Optional[Sequence[float]] = None,
    spouse_ss_benefit: float = 0.0,
    spouse_ss_start_age: int = 67,
    ss_pia_1: Optional[float] = None,
    ss_pia_2: Optional[float] = None,
    plan_end_age: Optional[int] = None,
    spouse_plan_end_age: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Evaluates early-retirement Sequence-of-Returns Risk (SORR) shock scenarios by wiring
    `ebenezer.finance.sor_engine.simulate_monte_carlo_paths` over both baseline and post-shock
    retirement horizons.
    """
    val_swr_adj, val_cap_up, val_cap_down, val_floor = validate_guardrail_params(
        swr_adjustment,
        change_cap_upper,
        change_cap_lower,
        withdrawal_floor,
    )
    init_w = max(0.0, float(initial_wealth))
    spend_w = max(0.0, float(annual_spend))
    horizon = max(1, int(horizon_years))
    runs_n = max(20, int(mc_runs))
    ret_age = int(retirement_age)
    yr_0 = int(start_year)
    years_axis = [yr_0 + i for i in range(horizon + 1)]

    real_ret_pct = float(real_return) * 100.0
    vol_pct = max(0.0, float(volatility) * 100.0)
    is_dynamic = normalize_spending_policy(spending_policy) == DecumulationKeys.SPENDING_POLICY_DYNAMIC
    swr_adj_pct = val_swr_adj if is_dynamic else 0.0
    floor_dec = val_floor / 100.0
    floor_dollars = float(SURVIVAL_FLOOR_DOLLARS)

    eff_anchor = int(ret_age if pension_anchor_age is None else pension_anchor_age)
    eff_sp_anchor = int(
        (ret_age + int(spouse_age_diff))
        if spouse_pension_anchor_age is None
        else spouse_pension_anchor_age
    )

    ss_vec: Optional[List[float]] = None
    if ss_by_year is not None:
        ss_vec = [
            max(0.0, float(ss_by_year[y]))
            if y < len(ss_by_year)
            else (max(0.0, float(ss_by_year[-1])) if len(ss_by_year) > 0 else 0.0)
            for y in range(horizon)
        ]
    elif (
        float(spouse_ss_benefit) > 0.0
        or (ss_pia_2 is not None and float(ss_pia_2) > 0.0)
        or plan_end_age is not None
        or spouse_plan_end_age is not None
    ):
        has_p2_ss = (
            float(spouse_ss_benefit) > 0.0
            or (ss_pia_2 is not None and float(ss_pia_2) > 0.0)
            or spouse_plan_end_age is not None
        )
        eff_pia_1 = float(ss_benefit if ss_pia_1 is None else ss_pia_1)
        eff_pia_2 = float(spouse_ss_benefit if ss_pia_2 is None else ss_pia_2)
        built_ss: List[float] = []
        for y in range(horizon):
            yr_ss, _ = evaluate_household_ss_and_pension_at_age(
                ret_age + y,
                has_partner=has_p2_ss,
                spouse_age_diff=int(spouse_age_diff),
                primary_end_age=int(plan_end_age) if plan_end_age is not None else None,
                spouse_end_age=int(spouse_plan_end_age) if spouse_plan_end_age is not None else None,
                ss_benefit=float(ss_benefit),
                ss_start_age=int(ss_start_age),
                spouse_ss_benefit=float(spouse_ss_benefit),
                spouse_ss_start_age=int(spouse_ss_start_age),
                ss_pia_1=eff_pia_1,
                ss_pia_2=eff_pia_2,
            )
            built_ss.append(yr_ss)
        ss_vec = built_ss

    has_sp_pen_sorr = (
        float(spouse_pension_amount) > 0.0 or spouse_plan_end_age is not None
    )

    def _guaranteed_at_year(y_idx: int) -> float:
        curr_age = ret_age + y_idx
        ss_inc = (
            ss_vec[y_idx]
            if ss_vec is not None
            else (float(ss_benefit) if curr_age >= int(ss_start_age) else 0.0)
        )
        _, pen_inc = evaluate_household_ss_and_pension_at_age(
            curr_age,
            has_partner=has_sp_pen_sorr,
            spouse_age_diff=int(spouse_age_diff),
            pension_income=float(pension_amount),
            pension_start_age=int(pension_start_age),
            pension_end_age=int(pension_end_age),
            pension_1_has_cola=bool(pension_has_cola),
            pension_anchor_age=eff_anchor,
            spouse_pension_income=float(spouse_pension_amount),
            spouse_pension_start_age=int(spouse_pension_start_age),
            spouse_pension_end_age=int(spouse_pension_end_age),
            pension_2_has_cola=bool(spouse_pension_has_cola),
            spouse_pension_anchor_age=eff_sp_anchor,
            inflation_rate=float(inflation_rate),
        )
        return ss_inc + pen_inc

    yr0_guaranteed = _guaranteed_at_year(0)
    if init_w <= floor_dollars and spend_w > 1e-6 and (init_w + yr0_guaranteed) < spend_w - 1e-6:
        empty_scenarios = []
        for spec in SORR_SHOCK_SCENARIOS:
            zeros = [round(init_w, 2)] + [0.0] * horizon
            empty_scenarios.append(
                {
                    "id": spec["id"],
                    "label": spec["label"],
                    "short_label": spec["short_label"],
                    "description": spec["description"],
                    "shock_returns_pct": [round(r * 100.0, 1) for r in spec["shock_returns"]],
                    "years": years_axis,
                    "p10": zeros,
                    "p25": zeros,
                    "p50": zeros,
                    "p75": zeros,
                    "p90": zeros,
                    "survival_rate_pct": 0.0,
                    "depletion_probability_pct": 100.0,
                    "p10_terminal_wealth": 0.0,
                    "median_terminal_wealth": 0.0,
                    "p90_terminal_wealth": 0.0,
                }
            )
        return {
            "start_year": yr_0,
            "retirement_age": ret_age,
            "horizon_years": horizon,
            "initial_retirement_wealth": round(init_w, 2),
            "annual_spend_target": round(spend_w, 2),
            "scenarios": empty_scenarios,
        }

    scenarios_out: List[Dict[str, Any]] = []
    for spec in SORR_SHOCK_SCENARIOS:
        spec_seed = 0
        shocks = list(spec["shock_returns"])[:horizon]
        k = len(shocks)

        if k == 0:
            base_swr_pct = (spend_w / init_w) * 100.0 if init_w > 0.0 else 0.0
            hist_df, _ = simulate_monte_carlo_paths(
                initial_balance=init_w,
                real_return=real_ret_pct,
                stdev=vol_pct,
                duration=horizon,
                runs=runs_n,
                mode="Retirement",
                swr=base_swr_pct,
                retirement_age=ret_age,
                ss_benefit=float(ss_benefit),
                ss_start_age=int(ss_start_age),
                pension_amount=float(pension_amount),
                pension_start_age=int(pension_start_age),
                pension_end_age=int(pension_end_age),
                swr_adjustment=swr_adj_pct,
                change_cap_upper=val_cap_up,
                change_cap_lower=val_cap_down,
                withdrawal_floor=val_floor,
                seed=spec_seed,
                pension_has_cola=bool(pension_has_cola),
                inflation_rate=float(inflation_rate),
                pension_anchor_age=eff_anchor,
                spouse_pension_amount=float(spouse_pension_amount),
                spouse_pension_start_age=int(spouse_pension_start_age),
                spouse_pension_end_age=int(spouse_pension_end_age),
                spouse_pension_has_cola=bool(spouse_pension_has_cola),
                spouse_pension_anchor_age=eff_sp_anchor,
                spouse_age_diff=int(spouse_age_diff),
                ss_by_year=ss_vec,
                annual_withdrawal=spend_w if init_w <= 0.0 else None,
            )
            mat = hist_df.to_numpy(dtype=float).T
            dep_arr = hist_df.attrs.get("depleted")
            survived = ~dep_arr if isinstance(dep_arr, np.ndarray) else (mat[:, -1] > floor_dollars)
        else:
            bal = init_w
            curr_withdrawal = spend_w
            withdrawal_floor_amt = spend_w * floor_dec
            curr_swr = (spend_w / init_w) if init_w > 0.0 else 0.0
            prefix_bals = [bal]
            prefix_depleted = False
            for y_idx, shock_r in enumerate(shocks):
                if prefix_depleted:
                    prefix_bals.append(0.0)
                    continue
                bal = bal * (1.0 + float(shock_r))
                guaranteed_inc = _guaranteed_at_year(y_idx)
                if guaranteed_inc >= curr_withdrawal - 1e-6:
                    bal += max(0.0, guaranteed_inc - curr_withdrawal)
                    portfolio_draw = 0.0
                else:
                    portfolio_draw = curr_withdrawal - guaranteed_inc
                    bal = max(0.0, bal - portfolio_draw)
                if bal <= floor_dollars and portfolio_draw > 1e-6:
                    bal = 0.0
                    prefix_depleted = True
                elif swr_adj_pct > 0.0 and bal > floor_dollars:
                    curr_swr = compute_next_guardrail_swr(
                        current_swr=curr_swr,
                        portfolio_return=float(shock_r),
                        swr_adjustment=swr_adj_pct,
                        change_cap_upper=val_cap_up,
                        change_cap_lower=val_cap_down,
                    )
                    curr_withdrawal = float(
                        compute_guardrail_target_spend(bal, curr_swr, withdrawal_floor_amt)
                    )
                prefix_bals.append(bal)

            rem_years = horizon - k
            prefix_mat = np.tile(np.asarray(prefix_bals[:-1], dtype=float), (runs_n, 1))
            if rem_years <= 0:
                mat = np.tile(np.asarray(prefix_bals, dtype=float), (runs_n, 1))
                survived = np.full(runs_n, not prefix_depleted, dtype=bool)
            elif prefix_depleted:
                tail_zeros = np.zeros((runs_n, rem_years + 1), dtype=float)
                tail_zeros[:, 0] = bal
                mat = np.hstack([prefix_mat, tail_zeros])
                survived = np.zeros(runs_n, dtype=bool)
            else:
                rem_swr_pct = (curr_withdrawal / bal) * 100.0 if bal > 0.0 else 0.0
                tail_floor_pct = (
                    min(100.0, (withdrawal_floor_amt / curr_withdrawal) * 100.0)
                    if (curr_withdrawal > 0.0 and withdrawal_floor_amt > 0.0)
                    else 0.0
                )
                hist_df, _ = simulate_monte_carlo_paths(
                    initial_balance=bal,
                    real_return=real_ret_pct,
                    stdev=vol_pct,
                    duration=rem_years,
                    runs=runs_n,
                    mode="Retirement",
                    swr=rem_swr_pct,
                    retirement_age=ret_age + k,
                    ss_benefit=float(ss_benefit),
                    ss_start_age=int(ss_start_age),
                    pension_amount=float(pension_amount),
                    pension_start_age=int(pension_start_age),
                    pension_end_age=int(pension_end_age),
                    swr_adjustment=swr_adj_pct,
                    change_cap_upper=val_cap_up,
                    change_cap_lower=val_cap_down,
                    withdrawal_floor=tail_floor_pct,
                    seed=spec_seed,
                    pension_has_cola=bool(pension_has_cola),
                    inflation_rate=float(inflation_rate),
                    pension_anchor_age=eff_anchor,
                    spouse_pension_amount=float(spouse_pension_amount),
                    spouse_pension_start_age=int(spouse_pension_start_age),
                    spouse_pension_end_age=int(spouse_pension_end_age),
                    spouse_pension_has_cola=bool(spouse_pension_has_cola),
                    spouse_pension_anchor_age=eff_sp_anchor,
                    spouse_age_diff=int(spouse_age_diff),
                    ss_by_year=ss_vec[k:] if ss_vec is not None else None,
                    annual_withdrawal=curr_withdrawal,
                    baseline_swr_override=curr_swr,
                    withdrawal_floor_dollars=withdrawal_floor_amt,
                )
                tail_mat = hist_df.to_numpy(dtype=float).T
                mat = np.hstack([prefix_mat, tail_mat])
                dep_arr = hist_df.attrs.get("depleted")
                survived = ~dep_arr if isinstance(dep_arr, np.ndarray) else (mat[:, -1] > floor_dollars)

        p10 = [round(float(v), 2) for v in np.percentile(mat, 10, axis=0)]
        p25 = [round(float(v), 2) for v in np.percentile(mat, 25, axis=0)]
        p50 = [round(float(v), 2) for v in np.percentile(mat, 50, axis=0)]
        p75 = [round(float(v), 2) for v in np.percentile(mat, 75, axis=0)]
        p90 = [round(float(v), 2) for v in np.percentile(mat, 90, axis=0)]
        surv_pct = round(float(np.mean(survived)) * 100.0, 1)

        scenarios_out.append(
            {
                "id": spec["id"],
                "label": spec["label"],
                "short_label": spec["short_label"],
                "description": spec["description"],
                "shock_returns_pct": [round(r * 100.0, 1) for r in shocks],
                "years": years_axis,
                "p10": p10,
                "p25": p25,
                "p50": p50,
                "p75": p75,
                "p90": p90,
                "survival_rate_pct": surv_pct,
                "depletion_probability_pct": round(100.0 - surv_pct, 1),
                "p10_terminal_wealth": p10[-1],
                "median_terminal_wealth": p50[-1],
                "p90_terminal_wealth": p90[-1],
            }
        )

    return {
        "start_year": yr_0,
        "retirement_age": ret_age,
        "horizon_years": horizon,
        "initial_retirement_wealth": round(init_w, 2),
        "annual_spend_target": round(spend_w, 2),
        "scenarios": scenarios_out,
    }


_NON_DOLLAR_TRAJECTORY_KEYS = frozenset(
    {
        DecumulationKeys.YEAR,
        DecumulationKeys.AGE,
        DecumulationKeys.SPOUSE_AGE,
        DecumulationKeys.DEPLETED,
        DecumulationKeys.IRMAA_TIER,
        DecumulationKeys.MARGINAL_RATE,
        "capex_events",
        "beneficiary_flows",
    }
)


def _format_capex_fields_for_row(
    capex_entry: Optional[Dict[str, Any]],
    factor: float = 1.0,
) -> Tuple[float, float, float, List[str]]:
    """
    Computes `(capex_outflow, windfall_inflow, qcd_outflow, capex_events)` for a single calendar year
    in 64-bit Python, scaled by `factor` (`1.0` for Real $, `(1 + π)^offset` for Nominal $).
    """
    if not capex_entry:
        return 0.0, 0.0, 0.0, []

    purchase_out, windfall_in, _ = extract_capex_outflow_and_windfall(capex_entry)
    qcd_out = max(0.0, float(capex_entry.get(DecumulationKeys.QCD_OUTFLOW, 0.0) or 0.0))

    scaled_out = round(purchase_out * factor, 2)
    scaled_in = round(windfall_in * factor, 2)
    scaled_qcd = round(qcd_out * factor, 2)

    labels: List[str] = []
    event_items = capex_entry.get("event_items")
    if isinstance(event_items, list) and event_items:
        for ev_it in event_items:
            if not isinstance(ev_it, dict):
                continue
            ev_name = str(ev_it.get("name") or "Big Purchase").strip()
            ev_cost = float(ev_it.get("cost") or 0.0)
            ev_fs = str(ev_it.get("funding_source") or "standard").strip().lower()
            if ev_fs == "qcd" and abs(ev_cost) > 0.0:
                labels.append(f"{ev_name} (QCD ${round(abs(ev_cost) * factor):,.0f})")
            elif ev_cost < 0.0:
                labels.append(f"{ev_name} (${round(abs(ev_cost) * factor):,.0f})")
            elif ev_cost > 0.0:
                labels.append(f"{ev_name} (+${round(ev_cost * factor):,.0f} inflow)")
    else:
        raw_events = capex_entry.get("events")
        if isinstance(raw_events, list) and raw_events and abs(factor - 1.0) <= 1e-9:
            for ev in raw_events:
                if isinstance(ev, str) and ev.strip():
                    labels.append(ev.strip())
        if not labels:
            if scaled_out > 0.0:
                labels.append(f"Scheduled purchase (${round(scaled_out):,.0f})")
            if scaled_qcd > 0.0:
                labels.append(f"Planned QCD (${round(scaled_qcd):,.0f})")
            if scaled_in > 0.0:
                labels.append(f"Scheduled inflow (+${round(scaled_in):,.0f} inflow)")

    return scaled_out, scaled_in, scaled_qcd, labels


def _resolve_inflation_rate(profile: Dict[str, Any]) -> float:
    raw = profile.get(DecumulationKeys.INFLATION_RATE)
    val = float(CALC_DEFAULT_INFLATION_RATE if raw is None else raw)
    return max(0.0, val)


def _inflation_factor(year: int, base_year: int, inflation_rate: float) -> float:
    return (1.0 + float(inflation_rate)) ** max(0, int(year) - int(base_year))


def _scale_trajectory_to_nominal(
    rows: List[Dict[str, Any]],
    base_year: int,
    inflation_rate: float,
) -> List[Dict[str, Any]]:
    scaled_rows: List[Dict[str, Any]] = []
    for row in rows:
        factor = _inflation_factor(int(row[DecumulationKeys.YEAR]), base_year, inflation_rate)
        out_row: Dict[str, Any] = {}
        for k, v in row.items():
            if k == "beneficiary_flows" and isinstance(v, list):
                out_row[k] = [
                    {
                        **bf,
                        "start_bal": round(float(bf["start_bal"]) * factor, 2),
                        "mandatory_rmd": round(float(bf["mandatory_rmd"]) * factor, 2),
                        "voluntary_draw": round(float(bf["voluntary_draw"]) * factor, 2),
                        "total_draw": round(float(bf["total_draw"]) * factor, 2),
                        "end_bal": round(float(bf["end_bal"]) * factor, 2),
                    }
                    for bf in v
                ]
            elif k in _NON_DOLLAR_TRAJECTORY_KEYS or v is None or isinstance(v, bool):
                out_row[k] = v
            elif isinstance(v, (int, float)):
                out_row[k] = round(float(v) * factor, 2)
            else:
                out_row[k] = v
        scaled_rows.append(out_row)
    return scaled_rows


def _scale_cone_to_nominal(
    cone_dict: Dict[str, Any],
    base_year: int,
    inflation_rate: float,
) -> Dict[str, Any]:
    years = [int(y) for y in cone_dict.get(DecumulationKeys.YEARS, [])]
    factors = [_inflation_factor(yr, base_year, inflation_rate) for yr in years]
    raw_spend_years = cone_dict.get(DecumulationKeys.SPENDING_YEARS)
    if raw_spend_years is not None:
        spending_years = [int(y) for y in raw_spend_years]
    else:
        spending_years = years[:-1] if len(years) > 1 else list(years)
    spend_factors = [_inflation_factor(yr, base_year, inflation_rate) for yr in spending_years]
    spend_base_yr = spending_years[0] if spending_years else base_year

    out: Dict[str, Any] = {
        DecumulationKeys.SPENDING_POLICY: cone_dict.get(DecumulationKeys.SPENDING_POLICY),
        DecumulationKeys.YEARS: list(years),
        DecumulationKeys.SURVIVAL_RATE_PCT: cone_dict.get(DecumulationKeys.SURVIVAL_RATE_PCT),
        DecumulationKeys.DEPLETION_PROBABILITY_PCT: cone_dict.get(DecumulationKeys.DEPLETION_PROBABILITY_PCT),
        DecumulationKeys.FAILURE_COUNT: int(cone_dict.get(DecumulationKeys.FAILURE_COUNT, 0) or 0),
        DecumulationKeys.TOTAL_RUNS: int(cone_dict.get(DecumulationKeys.TOTAL_RUNS, 0) or 0),
    }
    if raw_spend_years is not None:
        out[DecumulationKeys.SPENDING_YEARS] = list(spending_years)

    for band_key in (
        DecumulationKeys.P10,
        DecumulationKeys.P25,
        DecumulationKeys.P50,
        DecumulationKeys.P75,
        DecumulationKeys.P90,
    ):
        vals = cone_dict.get(band_key, [])
        out[band_key] = [
            round(
                float(v)
                * (
                    factors[idx]
                    if idx < len(factors)
                    else _inflation_factor(base_year + idx, base_year, inflation_rate)
                ),
                2,
            )
            for idx, v in enumerate(vals)
        ]

    for opt_yr_key in (
        DecumulationKeys.AFTER_TAX_P50,
        DecumulationKeys.FAILURE_MIN,
        DecumulationKeys.FAILURE_MAX,
    ):
        if opt_yr_key in cone_dict and cone_dict[opt_yr_key] is not None:
            opt_vals = cone_dict[opt_yr_key]
            out[opt_yr_key] = [
                round(
                    float(v)
                    * (
                        factors[idx]
                        if idx < len(factors)
                        else _inflation_factor(base_year + idx, base_year, inflation_rate)
                    ),
                    2,
                )
                for idx, v in enumerate(opt_vals)
            ]

    if (
        DecumulationKeys.FAILURE_PATHS in cone_dict
        and cone_dict[DecumulationKeys.FAILURE_PATHS] is not None
    ):
        out[DecumulationKeys.FAILURE_PATHS] = [
            [
                round(
                    float(v)
                    * (
                        factors[idx]
                        if idx < len(factors)
                        else _inflation_factor(base_year + idx, base_year, inflation_rate)
                    ),
                    2,
                )
                for idx, v in enumerate(path_row)
            ]
            for path_row in cone_dict[DecumulationKeys.FAILURE_PATHS]
        ]

    for spend_key in (
        DecumulationKeys.SPENDING_MIN,
        DecumulationKeys.SPENDING_P10,
        DecumulationKeys.SPENDING_P25,
        DecumulationKeys.SPENDING_P50,
        DecumulationKeys.SPENDING_P75,
        DecumulationKeys.SPENDING_P90,
        DecumulationKeys.SPENDING_MAX,
        DecumulationKeys.PORTFOLIO_INCOME_MIN,
        DecumulationKeys.PORTFOLIO_INCOME_P10,
        DecumulationKeys.PORTFOLIO_INCOME_P25,
        DecumulationKeys.PORTFOLIO_INCOME_P50,
        DecumulationKeys.PORTFOLIO_INCOME_P75,
        DecumulationKeys.PORTFOLIO_INCOME_P90,
        DecumulationKeys.PORTFOLIO_INCOME_MAX,
        DecumulationKeys.SPENDING_FLOOR_SERIES,
    ):
        if spend_key in cone_dict and cone_dict[spend_key] is not None:
            svals = cone_dict[spend_key]
            out[spend_key] = [
                round(
                    float(v)
                    * (
                        spend_factors[idx]
                        if idx < len(spend_factors)
                        else _inflation_factor(spend_base_yr + idx, base_year, inflation_rate)
                    ),
                    2,
                )
                for idx, v in enumerate(svals)
            ]

    nom_p50 = out.get(DecumulationKeys.P50, [])
    if nom_p50:
        out[DecumulationKeys.MEDIAN_TERMINAL_WEALTH] = round(float(nom_p50[-1]), 2)
    else:
        last_factor = factors[-1] if factors else 1.0
        out[DecumulationKeys.MEDIAN_TERMINAL_WEALTH] = round(
            float(cone_dict.get(DecumulationKeys.MEDIAN_TERMINAL_WEALTH, 0.0)) * last_factor, 2
        )
    return out


def _scale_summary_to_nominal(
    summary_dict: Dict[str, Any],
    real_opt_steps: List[Dict[str, Any]],
    nom_opt_steps: List[Dict[str, Any]],
    nom_naive_steps: List[Dict[str, Any]],
    base_year: int,
    inflation_rate: float,
    ret_start_year: Optional[int] = None,
    has_retirement_years: Optional[bool] = None,
    nominal_cone_median_terminal_wealth: float = 0.0,
    legacy_tax_rate: float = DEFAULT_LEGACY_TAX_RATE,
    *,
    is_mfj: bool = False,
) -> Dict[str, Any]:
    last_opt_yr = int(real_opt_steps[-1][DecumulationKeys.YEAR]) if real_opt_steps else base_year
    term_factor = _inflation_factor(last_opt_yr, base_year, inflation_rate)
    term_opt = round(float(summary_dict.get(DecumulationKeys.TERMINAL_WEALTH_OPTIMAL, 0.0)) * term_factor, 2)
    term_naive = round(float(summary_dict.get(DecumulationKeys.TERMINAL_WEALTH_NAIVE, 0.0)) * term_factor, 2)
    ret_spend_opt = round(
        float(summary_dict.get(DecumulationKeys.RETIREE_SPENDABLE_OPTIMAL, 0.0)) * term_factor, 2
    )
    ret_spend_naive = round(
        float(summary_dict.get(DecumulationKeys.RETIREE_SPENDABLE_NAIVE, 0.0)) * term_factor, 2
    )
    opt_goal_val = str(
        summary_dict.get(DecumulationKeys.OPTIMIZATION_GOAL, DEFAULT_OPTIMIZATION_GOAL)
    )
    raw_nom_alpha = round(term_opt - term_naive, 2)
    nom_alpha = (
        max(0.0, raw_nom_alpha)
        if opt_goal_val == OPTIMIZATION_GOAL_HEIRS
        else raw_nom_alpha
    )
    total_conv = round(sum(float(r.get(DecumulationKeys.ACTUAL_CONVERSION, 0.0)) for r in nom_opt_steps), 2)
    tax_opt = round(sum(float(r.get(DecumulationKeys.TOTAL_TAX, 0.0)) for r in nom_opt_steps), 2)
    tax_naive = round(sum(float(r.get(DecumulationKeys.TOTAL_TAX, 0.0)) for r in nom_naive_steps), 2)
    irmaa_sum = round(sum(float(r.get(DecumulationKeys.IRMAA_COST, 0.0)) for r in nom_opt_steps), 2)
    aca_sum = round(sum(float(r.get(DecumulationKeys.ACA_SUBSIDY, 0.0)) for r in nom_opt_steps), 2)

    opt_gross_end = (
        round(float(nom_opt_steps[-1][DecumulationKeys.TOTAL_BAL]), 2)
        if nom_opt_steps
        else round(float(nominal_cone_median_terminal_wealth), 2)
    )
    naive_gross_end = (
        round(float(nom_naive_steps[-1][DecumulationKeys.TOTAL_BAL]), 2)
        if nom_naive_steps
        else 0.0
    )
    if "optimal_ending_deferred_tax" in summary_dict:
        opt_def_tax = round(
            max(0.0, float(summary_dict["optimal_ending_deferred_tax"]) * term_factor), 2
        )
    elif nom_opt_steps:
        nom_opt_t = (
            float(nom_opt_steps[-1][DecumulationKeys.TRAD_BAL])
            + float(nom_opt_steps[-1].get("ben_trad_bal", 0.0))
        )
        nom_opt_tot = float(nom_opt_steps[-1][DecumulationKeys.TOTAL_BAL])
        inv_tf = 1.0 / max(1e-9, term_factor)
        opt_def_tax = round(
            calculate_terminal_deferred_trad_tax(
                nom_opt_t * inv_tf,
                nom_opt_tot * inv_tf,
                float(legacy_tax_rate),
                is_mfj=is_mfj,
            )
            * term_factor,
            2,
        )
    else:
        opt_def_tax = 0.0

    if "naive_ending_deferred_tax" in summary_dict:
        naive_def_tax = round(
            max(0.0, float(summary_dict["naive_ending_deferred_tax"]) * term_factor), 2
        )
    elif nom_naive_steps:
        nom_naive_t = (
            float(nom_naive_steps[-1][DecumulationKeys.TRAD_BAL])
            + float(nom_naive_steps[-1].get("ben_trad_bal", 0.0))
        )
        nom_naive_tot = float(nom_naive_steps[-1][DecumulationKeys.TOTAL_BAL])
        inv_tf = 1.0 / max(1e-9, term_factor)
        naive_def_tax = round(
            calculate_terminal_deferred_trad_tax(
                nom_naive_t * inv_tf,
                nom_naive_tot * inv_tf,
                float(legacy_tax_rate),
                is_mfj=is_mfj,
            )
            * term_factor,
            2,
        )
    else:
        naive_def_tax = 0.0
    health_opt = round(sum(float(r.get(DecumulationKeys.HEALTH_COST, 0.0)) for r in nom_opt_steps), 2)
    health_naive = round(sum(float(r.get(DecumulationKeys.HEALTH_COST, 0.0)) for r in nom_naive_steps), 2)
    fric_opt = round(sum(float(r.get(DecumulationKeys.TOTAL_FRICTION, 0.0)) for r in nom_opt_steps), 2)
    fric_naive = round(sum(float(r.get(DecumulationKeys.TOTAL_FRICTION, 0.0)) for r in nom_naive_steps), 2)
    rmd_opt = round(sum(float(r.get(DecumulationKeys.FORCED_RMD, 0.0)) for r in nom_opt_steps), 2)
    rmd_naive = round(sum(float(r.get(DecumulationKeys.FORCED_RMD, 0.0)) for r in nom_naive_steps), 2)

    if has_retirement_years is False:
        nom_opt_ret: List[Dict[str, Any]] = []
        nom_naive_ret: List[Dict[str, Any]] = []
    elif ret_start_year is not None:
        eff_ret_yr = int(ret_start_year)
        nom_opt_ret = [r for r in nom_opt_steps if int(r[DecumulationKeys.YEAR]) >= eff_ret_yr]
        nom_naive_ret = [r for r in nom_naive_steps if int(r[DecumulationKeys.YEAR]) >= eff_ret_yr]
    else:
        nom_opt_ret = list(nom_opt_steps)
        nom_naive_ret = list(nom_naive_steps)

    (
        opt_spend_min,
        opt_spend_med,
        opt_spend_max,
        opt_port_min,
        opt_port_med,
        opt_port_max,
    ) = summarize_retirement_spending_rows(nom_opt_ret)
    (
        naive_spend_min,
        naive_spend_med,
        naive_spend_max,
        naive_port_min,
        naive_port_med,
        naive_port_max,
    ) = summarize_retirement_spending_rows(nom_naive_ret)
    nom_life_spend_opt = sum_retirement_spending_rows(nom_opt_ret)
    nom_life_spend_naive = sum_retirement_spending_rows(nom_naive_ret)

    return {
        DecumulationKeys.TERMINAL_WEALTH_OPTIMAL: term_opt,
        DecumulationKeys.TERMINAL_WEALTH_NAIVE: term_naive,
        DecumulationKeys.OPTIMIZATION_ALPHA: nom_alpha,
        DecumulationKeys.RETIREE_SPENDABLE_OPTIMAL: ret_spend_opt,
        DecumulationKeys.RETIREE_SPENDABLE_NAIVE: ret_spend_naive,
        DecumulationKeys.RETIREE_SPENDABLE_DELTA: round(ret_spend_opt - ret_spend_naive, 2),
        DecumulationKeys.RETIREE_EFF_TAX_RATE_PCT: float(
            summary_dict.get(DecumulationKeys.RETIREE_EFF_TAX_RATE_PCT, 0.0)
        ),
        DecumulationKeys.LIFETIME_SPEND_OPTIMAL: nom_life_spend_opt,
        DecumulationKeys.LIFETIME_SPEND_NAIVE: nom_life_spend_naive,
        DecumulationKeys.LIFETIME_SPEND_DELTA: round(nom_life_spend_opt - nom_life_spend_naive, 2),
        DecumulationKeys.OPTIMIZATION_GOAL: opt_goal_val,
        DecumulationKeys.TOTAL_ROTH_CONVERSIONS: total_conv,
        DecumulationKeys.LIFETIME_TAX_OPTIMAL: tax_opt,
        DecumulationKeys.LIFETIME_TAX_NAIVE: tax_naive,
        DecumulationKeys.LIFETIME_TAX_SAVINGS: round(tax_naive - tax_opt, 2),
        DecumulationKeys.LIFETIME_IRMAA_SURCHARGES: irmaa_sum,
        DecumulationKeys.LIFETIME_ACA_SUBSIDIES: aca_sum,
        DecumulationKeys.SOLVENCY_PASSED: summary_dict.get(DecumulationKeys.SOLVENCY_PASSED),
        DecumulationKeys.MONTE_CARLO_SURVIVAL_RATE_PCT: summary_dict.get(
            DecumulationKeys.MONTE_CARLO_SURVIVAL_RATE_PCT
        ),
        DecumulationKeys.OPT_ANNUAL_SPEND_MIN: opt_spend_min,
        DecumulationKeys.OPT_ANNUAL_SPEND_MEDIAN: opt_spend_med,
        DecumulationKeys.OPT_ANNUAL_SPEND_MAX: opt_spend_max,
        DecumulationKeys.NAIVE_ANNUAL_SPEND_MIN: naive_spend_min,
        DecumulationKeys.NAIVE_ANNUAL_SPEND_MEDIAN: naive_spend_med,
        DecumulationKeys.NAIVE_ANNUAL_SPEND_MAX: naive_spend_max,
        "annual_spend_median_delta": round(opt_spend_med - naive_spend_med, 2),
        DecumulationKeys.OPT_PORTFOLIO_INCOME_MIN: opt_port_min,
        DecumulationKeys.OPT_PORTFOLIO_INCOME_MEDIAN: opt_port_med,
        DecumulationKeys.OPT_PORTFOLIO_INCOME_MAX: opt_port_max,
        DecumulationKeys.NAIVE_PORTFOLIO_INCOME_MIN: naive_port_min,
        DecumulationKeys.NAIVE_PORTFOLIO_INCOME_MEDIAN: naive_port_med,
        DecumulationKeys.NAIVE_PORTFOLIO_INCOME_MAX: naive_port_max,
        "portfolio_income_median_delta": round(opt_port_med - naive_port_med, 2),
        "optimal_ending_gross_wealth": opt_gross_end,
        "naive_ending_gross_wealth": naive_gross_end,
        "ending_gross_wealth_delta": round(opt_gross_end - naive_gross_end, 2),
        "optimal_ending_deferred_tax": opt_def_tax,
        "naive_ending_deferred_tax": naive_def_tax,
        "deferred_tax_savings": round(naive_def_tax - opt_def_tax, 2),
        "lifetime_health_optimal": health_opt,
        "lifetime_health_naive": health_naive,
        "lifetime_health_savings": round(health_naive - health_opt, 2),
        "lifetime_friction_optimal": fric_opt,
        "lifetime_friction_naive": fric_naive,
        "lifetime_friction_savings": round(fric_naive - fric_opt, 2),
        "lifetime_rmd_optimal": rmd_opt,
        "lifetime_rmd_naive": rmd_naive,
        "lifetime_rmd_reduction": round(rmd_naive - rmd_opt, 2),
    }


def _scale_sorr_to_nominal(
    sorr_dict: Dict[str, Any],
    base_year: int,
    inflation_rate: float,
) -> Dict[str, Any]:
    start_year = int(sorr_dict.get("start_year", base_year))
    start_factor = _inflation_factor(start_year, base_year, inflation_rate)
    nom_scenarios: List[Dict[str, Any]] = []
    for sc in sorr_dict.get("scenarios", []):
        sc_years = [int(y) for y in sc.get("years", [])]
        sc_factors = [_inflation_factor(yr, base_year, inflation_rate) for yr in sc_years]
        nom_sc: Dict[str, Any] = {
            "id": sc["id"],
            "label": sc["label"],
            "short_label": sc["short_label"],
            "description": sc["description"],
            "shock_returns_pct": list(sc.get("shock_returns_pct", [])),
            "years": list(sc_years),
            "survival_rate_pct": sc["survival_rate_pct"],
            "depletion_probability_pct": sc["depletion_probability_pct"],
        }
        for band_key in ("p10", "p25", "p50", "p75", "p90"):
            nom_sc[band_key] = [
                round(
                    float(v)
                    * (
                        sc_factors[idx]
                        if idx < len(sc_factors)
                        else _inflation_factor(start_year + idx, base_year, inflation_rate)
                    ),
                    2,
                )
                for idx, v in enumerate(sc.get(band_key, []))
            ]
        nom_sc["p10_terminal_wealth"] = nom_sc["p10"][-1] if nom_sc["p10"] else 0.0
        nom_sc["median_terminal_wealth"] = nom_sc["p50"][-1] if nom_sc["p50"] else 0.0
        nom_sc["p90_terminal_wealth"] = nom_sc["p90"][-1] if nom_sc["p90"] else 0.0
        nom_scenarios.append(nom_sc)

    return {
        "start_year": start_year,
        "retirement_age": sorr_dict.get("retirement_age"),
        "horizon_years": sorr_dict.get("horizon_years"),
        "initial_retirement_wealth": round(
            float(sorr_dict.get("initial_retirement_wealth", 0.0)) * start_factor, 2
        ),
        "annual_spend_target": round(
            float(sorr_dict.get("annual_spend_target", 0.0)) * start_factor, 2
        ),
        "scenarios": nom_scenarios,
    }


@functools.lru_cache(maxsize=64)
def cached_accumulation_calculators(
    initial_balance: float,
    annual_savings: float,
    target_fi_number: float,
    years_to_ret: int,
    real_return: float,
    volatility: float,
    start_year: int,
    retirement_real_return: float,
    retirement_volatility: float,
    inflation_rate: float = DEFAULT_INFLATION_RATE,
    swr_target_pct: Optional[float] = None,
    annual_spending: Optional[float] = None,
    mc_runs: int = DEFAULT_MC_RUNS,
    spending_policy: str = "fixed",
    swr_adjustment: float = CALC_DEFAULT_SWR_ADJUSTMENT,
    change_cap_upper: float = CALC_DEFAULT_CHANGE_CAP_UPPER,
    change_cap_lower: float = CALC_DEFAULT_CHANGE_CAP_LOWER,
    withdrawal_floor: float = CALC_DEFAULT_WITHDRAWAL_FLOOR,
    annual_savings_schedule: Optional[Tuple[float, ...]] = None,
) -> Dict[str, Any]:
    """Memoizes headless accumulation readiness calculations from `ebenezer.finance.time_to_fi_engine`."""
    return evaluate_accumulation_readiness(
        initial_balance=initial_balance,
        annual_savings=annual_savings,
        target_fi_number=target_fi_number,
        years_to_ret=years_to_ret,
        real_return=real_return,
        volatility=volatility,
        start_year=start_year,
        mc_runs=mc_runs,
        swr_runs=mc_runs,
        seed=DEFAULT_MC_SEED,
        retirement_real_return=retirement_real_return,
        retirement_volatility=retirement_volatility,
        inflation_rate=inflation_rate,
        swr_target_pct=swr_target_pct,
        annual_spending=annual_spending,
        spending_policy=spending_policy,
        swr_adjustment=swr_adjustment,
        change_cap_upper=change_cap_upper,
        change_cap_lower=change_cap_lower,
        withdrawal_floor=withdrawal_floor,
        annual_savings_schedule=annual_savings_schedule,
    )


def resolve_liability_savings_schedule(
    *,
    buckets: Dict[str, Any],
    cash_flow: Dict[str, Any],
    current_year: int,
    eff_inf_rate: float,
    normalized_spend: float,
    years_to_ret: int,
    is_retired_plan: bool,
    pre_liab_summary: Optional[Dict[str, Any]] = None,
    db_path: Optional[Union[str, Path]] = None,
    filing_status: str = FILING_STATUS_MARRIED_JOINT,
) -> Tuple[Optional[Tuple[float, ...]], float, Optional[Dict[str, Any]]]:
    """Resolves pre-retirement liability payoff savings schedule and temporary debt interest."""
    ds_lc = (
        cash_flow.get("debt_service_12m")
        if isinstance(cash_flow.get("debt_service_12m"), dict)
        else {}
    )
    resolved_summary = pre_liab_summary
    if resolved_summary is None and (
        float(buckets.get("liability_bal", 0.0) or 0.0) < -0.005
        or ds_lc.get("missing_loan_account_prompt") is not None
    ):
        raw_accts = buckets.get("accounts_snapshot") or buckets.get("accounts")
        if (
            raw_accts is None
            and db_path is not None
            and float(buckets.get("liability_bal", 0.0) or 0.0) < -0.005
        ):
            raw_accts = list_accounts(db_path=db_path)
        plan_lc, _, _ = resolve_household_liability_payoff_plan(
            accounts=list(raw_accts) if isinstance(raw_accts, (list, tuple)) else [],
            cash_flow=cash_flow,
            start_year=current_year,
            horizon_years=45,
            inflation_rate=eff_inf_rate,
            base_core_spend=float(cash_flow.get("core_annual_spend", normalized_spend)),
            retirement_year_offset=(0 if is_retired_plan else max(1, years_to_ret)),
            subtract_temp_interest_when_starting_estimates=True,
            filing_status=filing_status,
        )
        resolved_summary = plan_lc.to_summary_dict()

    has_liab = bool((resolved_summary or {}).get("has_liabilities", False))
    if has_liab:
        temp_int = max(0.0, float(ds_lc.get("temporary_debt_interest_12m", 0.0) or 0.0))
        raw_sav_vec = (resolved_summary or {}).get("real_investable_savings_by_year") or []
        sav_sched: Optional[Tuple[float, ...]] = (
            tuple(round(float(x), 2) for x in raw_sav_vec[:45]) if raw_sav_vec else None
        )
    else:
        temp_int = 0.0
        sav_sched = None
    return sav_sched, temp_int, resolved_summary


def resolve_retirement_planning_mode(
    profile: Dict[str, Any],
    buckets: Dict[str, Any],
    cash_flow: Dict[str, Any],
    *,
    accum_real_return: float,
    accum_volatility: float,
    retirement_real_return: Optional[float] = None,
    retirement_volatility: Optional[float] = None,
    mc_runs: Optional[int] = None,
    db_path: Optional[Union[str, Path]] = None,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """
    Single-owner 3-mode retirement planning solver (`fixed_both` | `solve_age` | `solve_spend`).
    Returns `(resolved_profile, solved_retirement_plan)` so `simulate_retirement_decumulation`,
    `compute_lifecycle_telemetry`, and `build_complete_dashboard_payload` share 100% parity.
    """
    ctx = build_planning_context(profile=profile, buckets=buckets)
    mode = normalize_retirement_planning_mode(
        profile.get(DecumulationKeys.RETIREMENT_PLANNING_MODE), strict=False
    )
    if ctx.effectively_retired:
        if mode != RETIREMENT_PLANNING_MODE_SOLVE_SPEND:
            return dict(profile), {
                "mode": RETIREMENT_PLANNING_MODE_FIXED_BOTH,
                "active": False,
                "effectively_retired": True,
            }
    elif mode == RETIREMENT_PLANNING_MODE_FIXED_BOTH:
        return dict(profile), {
            "mode": mode,
            "active": False,
            "effectively_retired": False,
        }

    eff_accum_real = float(accum_real_return)
    eff_accum_vol = float(accum_volatility)
    eff_ret_real = float(
        accum_real_return if retirement_real_return is None else retirement_real_return
    )
    eff_ret_vol = float(
        accum_volatility if retirement_volatility is None else retirement_volatility
    )
    raw_inf_prof = profile.get(DecumulationKeys.INFLATION_RATE)
    inf_rate_prof = float(DEFAULT_INFLATION_RATE if raw_inf_prof is None else raw_inf_prof)
    eff_inf_rate = max(0.0, inf_rate_prof)
    raw_swr = profile.get(DecumulationKeys.SWR_TARGET_PCT)
    swr_pct = float(DEFAULT_SWR_TARGET_PCT if raw_swr is None else raw_swr)
    swr_dec = swr_pct / 100.0
    raw_mc_prof = profile.get(DecumulationKeys.MC_RUNS)
    eff_mc_runs = int(
        mc_runs
        if mc_runs is not None
        else (DEFAULT_MC_RUNS if raw_mc_prof is None else raw_mc_prof)
    )

    total_nw = float(buckets["liquid_net_worth"])
    normalized_spend = float(cash_flow.get("true_normalized_annual_run_rate", 0.0) or 0.0)
    annual_savings = float(cash_flow.get("annual_savings", 0.0) or 0.0)
    amort_capex_lc = max(
        0.0, float(cash_flow.get("amortized_capex_annual", 0.0) or 0.0)
    ) + float(cash_flow.get("active_ongoing_spend_delta", 0.0) or 0.0)

    sav_sched_tuple: Optional[Tuple[float, ...]] = None
    temp_int_fi = 0.0
    if ctx.effectively_retired:
        years_to_ret = 0
    else:
        p1_off = 0 if ctx.is_retired else max(0, ctx.retirement_age - ctx.age)
        p2_off = (
            0
            if (not ctx.has_partner or ctx.spouse_is_retired or ctx.spouse_age is None)
            else max(
                0,
                (
                    ctx.spouse_retirement_age
                    if ctx.spouse_retirement_age is not None
                    else ctx.retirement_age
                )
                - ctx.spouse_age,
            )
        )
        years_to_ret = max(p1_off, p2_off)
        if (
            (not ctx.is_retired and ctx.retirement_age > ctx.age)
            or (
                ctx.has_partner
                and not ctx.spouse_is_retired
                and ctx.spouse_age is not None
                and (ctx.spouse_retirement_age or ctx.retirement_age) > ctx.spouse_age
            )
        ):
            years_to_ret = max(1, years_to_ret)

        sav_sched_tuple, temp_int_fi, _ = resolve_liability_savings_schedule(
            buckets=buckets,
            cash_flow=cash_flow,
            current_year=ctx.current_year,
            eff_inf_rate=eff_inf_rate,
            normalized_spend=normalized_spend,
            years_to_ret=max(1, years_to_ret),
            is_retired_plan=False,
            db_path=db_path,
            filing_status=ctx.filing_status,
        )

    if mode == RETIREMENT_PLANNING_MODE_SOLVE_AGE:
        ret_spend_mode = normalize_retirement_spend_mode(
            profile.get(DecumulationKeys.RETIREMENT_SPEND_MODE), strict=False
        )
        if ret_spend_mode == RETIREMENT_SPEND_MODE_PLANNED_BUDGET:
            planned_ret_base = max(
                0.0, float(profile.get(DecumulationKeys.PLANNED_RETIREMENT_SPEND, 0.0) or 0.0)
            )
            fi_permanent_spend = max(0.0, planned_ret_base + amort_capex_lc)
        else:
            fi_permanent_spend = max(0.0, normalized_spend - temp_int_fi)

        target_fi_number = (
            fi_permanent_spend / swr_dec if swr_dec > 0.0 else fi_permanent_spend * 25.0
        )
        raw_acc = cached_accumulation_calculators(
            initial_balance=round(total_nw, 2),
            annual_savings=round(annual_savings, 2),
            target_fi_number=round(target_fi_number, 2),
            years_to_ret=max(1, years_to_ret),
            real_return=round(eff_accum_real, 8),
            volatility=round(eff_accum_vol, 8),
            start_year=ctx.current_year,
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
        tfi = raw_acc["time_to_fi"]
        already_fi = bool(tfi["already_fi"] or (target_fi_number <= 0.0 and total_nw > 0.0))
        if already_fi:
            solved_years = 0
            fi_reachable_within_45y = True
        elif tfi["median_years_to_fi"] is not None:
            solved_years = max(1, int(math.ceil(float(tfi["median_years_to_fi"]))))
            fi_reachable_within_45y = True
        else:
            solved_years = min(MAX_SIM_YEARS, max(1, ctx.plan_end_age - ctx.age - 1))
            fi_reachable_within_45y = False

        if not ctx.is_retired:
            max_ret_p1 = max(ctx.age, ctx.plan_end_age - 1)
            solved_ret_age_p1 = min(
                max_ret_p1, max(PROFILE_MIN_RETIREMENT_AGE, ctx.age + solved_years)
            )
            eff_p1_yrs = max(0, solved_ret_age_p1 - ctx.age)
        else:
            solved_ret_age_p1 = int(
                profile.get(DecumulationKeys.RETIREMENT_AGE, ctx.retirement_age)
            )
            eff_p1_yrs = 0

        solved_ret_age_p2: Optional[int]
        if ctx.has_partner and not ctx.spouse_is_retired and ctx.spouse_age is not None:
            eff_sp_end = int(ctx.spouse_plan_end_age or ctx.plan_end_age)
            max_ret_p2 = max(ctx.spouse_age, eff_sp_end - 1)
            solved_ret_age_p2 = min(
                max_ret_p2, max(PROFILE_MIN_RETIREMENT_AGE, ctx.spouse_age + solved_years)
            )
            eff_p2_yrs = max(0, solved_ret_age_p2 - ctx.spouse_age)
        elif ctx.has_partner:
            solved_ret_age_p2 = ctx.spouse_retirement_age
            eff_p2_yrs = 0
        else:
            solved_ret_age_p2 = None
            eff_p2_yrs = 0

        eff_solved_years = max(eff_p1_yrs, eff_p2_yrs) if solved_years > 0 else 0
        if already_fi:
            p90_ret_age: Optional[int] = (
                solved_ret_age_p1 if not ctx.is_retired else solved_ret_age_p2
            )
        elif tfi["p90_years_to_fi"] is not None:
            p90_yrs = max(1, int(math.ceil(float(tfi["p90_years_to_fi"]))))
            if not ctx.is_retired:
                p90_ret_age = min(
                    max(ctx.age, ctx.plan_end_age - 1),
                    max(PROFILE_MIN_RETIREMENT_AGE, ctx.age + p90_yrs),
                )
            elif ctx.has_partner and not ctx.spouse_is_retired and ctx.spouse_age is not None:
                eff_sp_end_90 = int(ctx.spouse_plan_end_age or ctx.plan_end_age)
                p90_ret_age = min(
                    max(ctx.spouse_age, eff_sp_end_90 - 1),
                    max(PROFILE_MIN_RETIREMENT_AGE, ctx.spouse_age + p90_yrs),
                )
            else:
                p90_ret_age = None
        else:
            p90_ret_age = None

        nom_factor_age = (1.0 + eff_inf_rate) ** eff_solved_years
        solved_retirement_plan: Dict[str, Any] = {
            "mode": RETIREMENT_PLANNING_MODE_SOLVE_AGE,
            "active": True,
            "effectively_retired": False,
            "already_fi": already_fi,
            "fi_reachable_within_45y": fi_reachable_within_45y,
            "solved_years_to_retirement": int(eff_solved_years),
            "median_years_to_fi": 0.0 if already_fi else tfi["median_years_to_fi"],
            "p10_years_to_fi": 0.0 if already_fi else tfi["p10_years_to_fi"],
            "p25_years_to_fi": 0.0 if already_fi else tfi["p25_years_to_fi"],
            "p75_years_to_fi": 0.0 if already_fi else tfi["p75_years_to_fi"],
            "p90_years_to_fi": 0.0 if already_fi else tfi["p90_years_to_fi"],
            "solved_retirement_age": int(solved_ret_age_p1),
            "solved_spouse_retirement_age": (
                int(solved_ret_age_p2) if solved_ret_age_p2 is not None else None
            ),
            "solved_retirement_year": int(ctx.current_year + eff_solved_years),
            "p90_retirement_age": p90_ret_age,
            "target_annual_spending": round(fi_permanent_spend, 2),
            "target_fi_number": round(target_fi_number, 2),
            "nominal_target_annual_spending": round(fi_permanent_spend * nom_factor_age, 2),
            "nominal_target_fi_number": round(target_fi_number * nom_factor_age, 2),
            "swr_target_pct": round(swr_pct, 4),
        }
        resolved_profile: Dict[str, Any] = {
            **profile,
            DecumulationKeys.RETIREMENT_AGE: solved_ret_age_p1,
            "_retirement_planning_resolved": True,
            "_solved_retirement_plan": solved_retirement_plan,
        }
        if ctx.has_partner and solved_ret_age_p2 is not None:
            resolved_profile[DecumulationKeys.SPOUSE_RETIREMENT_AGE] = solved_ret_age_p2
        return resolved_profile, solved_retirement_plan

    # mode == "solve_spend" (working or already-retired)
    if ctx.effectively_retired or years_to_ret <= 0:
        w_now = round(max(0.0, total_nw), 2)
        w_pcts: Dict[str, float] = {q: w_now for q in ("p10", "p25", "p50", "p75", "p90")}
        nom_w_pcts: Dict[str, float] = dict(w_pcts)
    else:
        raw_acc_sp = cached_accumulation_calculators(
            initial_balance=round(total_nw, 2),
            annual_savings=round(annual_savings, 2),
            target_fi_number=0.0,
            years_to_ret=max(1, years_to_ret),
            real_return=round(eff_accum_real, 8),
            volatility=round(eff_accum_vol, 8),
            start_year=ctx.current_year,
            retirement_real_return=round(eff_ret_real, 8),
            retirement_volatility=round(eff_ret_vol, 8),
            inflation_rate=round(eff_inf_rate, 8),
            swr_target_pct=round(swr_pct, 4),
            annual_spending=None,
            mc_runs=eff_mc_runs,
            spending_policy=ctx.spending_policy,
            swr_adjustment=round(ctx.swr_adjustment, 4),
            change_cap_upper=round(ctx.change_cap_upper, 4),
            change_cap_lower=round(ctx.change_cap_lower, 4),
            withdrawal_floor=round(ctx.withdrawal_floor, 4),
            annual_savings_schedule=sav_sched_tuple,
        )
        tfi_sp = raw_acc_sp["time_to_fi"]
        w_pcts = tfi_sp["retirement_horizon_wealth_percentiles"]
        nom_w_pcts = tfi_sp["nominal_retirement_horizon_wealth_percentiles"]

    real_spend = {
        q: round(max(0.0, float(w_pcts[q]) * swr_dec), 2)
        for q in ("p10", "p25", "p50", "p75", "p90")
    }
    nom_spend = {
        q: round(max(0.0, float(nom_w_pcts[q]) * swr_dec), 2)
        for q in ("p10", "p25", "p50", "p75", "p90")
    }
    solved_p50_spend = real_spend["p50"]
    solved_base_budget = round(max(0.0, solved_p50_spend - amort_capex_lc), 2)
    w_p50_clean = round(max(0.0, float(w_pcts["p50"])), 2)
    nom_w_p50_clean = round(max(0.0, float(nom_w_pcts["p50"])), 2)

    solved_retirement_plan = {
        "mode": RETIREMENT_PLANNING_MODE_SOLVE_SPEND,
        "active": True,
        "effectively_retired": bool(ctx.effectively_retired),
        "years_to_retirement": int(years_to_ret),
        "retirement_year": int(ctx.current_year + years_to_ret),
        "retirement_age": int(ctx.retirement_age),
        "spouse_retirement_age": (
            int(ctx.spouse_retirement_age) if ctx.spouse_retirement_age is not None else None
        ),
        "swr_target_pct": round(swr_pct, 4),
        "projected_retirement_wealth_p50": w_p50_clean,
        "nominal_projected_retirement_wealth_p50": nom_w_p50_clean,
        "solved_annual_spending": solved_p50_spend,
        "solved_base_budget": solved_base_budget,
        "amortized_big_purchases_annual": round(amort_capex_lc, 2),
        "p10_annual_spending": real_spend["p10"],
        "p25_annual_spending": real_spend["p25"],
        "p75_annual_spending": real_spend["p75"],
        "p90_annual_spending": real_spend["p90"],
        "nominal_solved_annual_spending": nom_spend["p50"],
        "nominal_p10_annual_spending": nom_spend["p10"],
        "nominal_p25_annual_spending": nom_spend["p25"],
        "nominal_p75_annual_spending": nom_spend["p75"],
        "nominal_p90_annual_spending": nom_spend["p90"],
    }
    resolved_profile = {
        **profile,
        DecumulationKeys.RETIREMENT_SPEND_MODE: RETIREMENT_SPEND_MODE_PLANNED_BUDGET,
        DecumulationKeys.PLANNED_RETIREMENT_SPEND: solved_base_budget,
        "_solved_permanent_spend_override": solved_p50_spend,
        "_retirement_planning_resolved": True,
        "_solved_retirement_plan": solved_retirement_plan,
    }
    return resolved_profile, solved_retirement_plan


def build_real_and_nominal_trajectory_summaries(
    lifecycle_res: Any,
    *,
    capex_schedule: List[Dict[str, Any]],
    current_year: int,
    age_1: int,
    real_return: float,
    inflation_rate: float,
    legacy_tax_rate: float,
    is_mfj: bool,
    nominal_cone_median_terminal_wealth: Optional[float] = None,
) -> Dict[str, Any]:
    """
    Canonical single-source serializer computing Today's `$` (`real`) and Future Nominal `$`
    (`nominal`) trajectory rows and summary KPIs from `LifecycleTrajectoryResult`.
    """
    roth_heir_factor = float(roth_inheritance_value_factor(real_return, legacy_tax_rate, years=10))
    capex_lookup = build_capex_lookup(
        capex_schedule=capex_schedule,
        current_year=current_year,
        age_1=age_1,
    )

    def _attach_real_capex_fields(ui_row: Dict[str, Any]) -> Dict[str, Any]:
        yr_int = int(ui_row[DecumulationKeys.YEAR])
        c_out, w_in, q_out, c_events = _format_capex_fields_for_row(
            capex_lookup.for_year(yr_int),
            factor=1.0,
        )
        ui_row[DecumulationKeys.CAPEX_OUTFLOW] = c_out
        ui_row[DecumulationKeys.WINDFALL_INFLOW] = w_in
        ui_row[DecumulationKeys.QCD_OUTFLOW] = q_out
        ui_row["capex_events"] = c_events
        return ui_row

    opt_steps = [
        _attach_real_capex_fields(
            format_trajectory_row_for_ui(
                r, legacy_tax_rate=legacy_tax_rate, roth_heir_factor=roth_heir_factor, is_mfj=is_mfj
            )
        )
        for r in lifecycle_res.trajectory_rows
    ]
    naive_steps = [
        _attach_real_capex_fields(
            format_trajectory_row_for_ui(
                r, legacy_tax_rate=legacy_tax_rate, roth_heir_factor=roth_heir_factor, is_mfj=is_mfj
            )
        )
        for r in lifecycle_res.naive_trajectory_rows
    ]
    first_ret_step = (
        _attach_real_capex_fields(
            format_trajectory_row_for_ui(
                lifecycle_res.retirement_year_1_row,
                legacy_tax_rate=legacy_tax_rate,
                roth_heir_factor=roth_heir_factor,
                is_mfj=is_mfj,
            )
        )
        if lifecycle_res.retirement_year_1_row is not None
        else None
    )

    real_summary_dict = lifecycle_res.summary.to_dict()
    raw_opt_rows = lifecycle_res.trajectory_rows
    raw_naive_rows = lifecycle_res.naive_trajectory_rows
    ret_cone = lifecycle_res.retirement_wealth_cone
    real_opt_gross = (
        round(float(raw_opt_rows[-1].total_bal), 2)
        if raw_opt_rows
        else round(float(ret_cone.median_terminal_wealth), 2)
    )
    real_naive_gross = round(float(raw_naive_rows[-1].total_bal), 2) if raw_naive_rows else 0.0
    real_opt_def_tax = (
        round(calculate_terminal_deferred_trad_tax(float(raw_opt_rows[-1].trad_bal) + float(raw_opt_rows[-1].ben_trad_bal), float(raw_opt_rows[-1].total_bal), float(legacy_tax_rate), is_mfj=is_mfj), 2)
        if raw_opt_rows else 0.0
    )
    real_naive_def_tax = (
        round(calculate_terminal_deferred_trad_tax(float(raw_naive_rows[-1].trad_bal) + float(raw_naive_rows[-1].ben_trad_bal), float(raw_naive_rows[-1].total_bal), float(legacy_tax_rate), is_mfj=is_mfj), 2)
        if raw_naive_rows else 0.0
    )
    real_health_opt = round(sum(float(r.health_cost) for r in raw_opt_rows), 2)
    real_health_naive = round(sum(float(r.health_cost) for r in raw_naive_rows), 2)
    real_fric_opt = round(sum(float(r.total_friction) for r in raw_opt_rows), 2)
    real_fric_naive = round(sum(float(r.total_friction) for r in raw_naive_rows), 2)
    real_rmd_opt = round(sum(float(r.forced_rmd) for r in raw_opt_rows), 2)
    real_rmd_naive = round(sum(float(r.forced_rmd) for r in raw_naive_rows), 2)
    real_summary_dict.update(
        {
            "annual_spend_median_delta": round(
                float(real_summary_dict.get(DecumulationKeys.OPT_ANNUAL_SPEND_MEDIAN, 0.0))
                - float(real_summary_dict.get(DecumulationKeys.NAIVE_ANNUAL_SPEND_MEDIAN, 0.0)),
                2,
            ),
            "portfolio_income_median_delta": round(
                float(real_summary_dict.get(DecumulationKeys.OPT_PORTFOLIO_INCOME_MEDIAN, 0.0))
                - float(real_summary_dict.get(DecumulationKeys.NAIVE_PORTFOLIO_INCOME_MEDIAN, 0.0)),
                2,
            ),
            "optimal_ending_gross_wealth": real_opt_gross,
            "naive_ending_gross_wealth": real_naive_gross,
            "ending_gross_wealth_delta": round(real_opt_gross - real_naive_gross, 2),
            "optimal_ending_deferred_tax": real_opt_def_tax,
            "naive_ending_deferred_tax": real_naive_def_tax,
            "deferred_tax_savings": round(real_naive_def_tax - real_opt_def_tax, 2),
            "lifetime_health_optimal": real_health_opt,
            "lifetime_health_naive": real_health_naive,
            "lifetime_health_savings": round(real_health_naive - real_health_opt, 2),
            "lifetime_friction_optimal": real_fric_opt,
            "lifetime_friction_naive": real_fric_naive,
            "lifetime_friction_savings": round(real_fric_naive - real_fric_opt, 2),
            "lifetime_rmd_optimal": real_rmd_opt,
            "lifetime_rmd_naive": real_rmd_naive,
            "lifetime_rmd_reduction": round(real_rmd_naive - real_rmd_opt, 2),
        }
    )

    base_year = int(opt_steps[0][DecumulationKeys.YEAR]) if opt_steps else int(current_year)
    nominal_opt_steps = _scale_trajectory_to_nominal(opt_steps, base_year, inflation_rate)
    nominal_naive_steps = _scale_trajectory_to_nominal(naive_steps, base_year, inflation_rate)
    for nom_list in (nominal_opt_steps, nominal_naive_steps):
        for nom_r in nom_list:
            yr_int = int(nom_r[DecumulationKeys.YEAR])
            nom_factor = _inflation_factor(yr_int, base_year, inflation_rate)
            _, _, _, nom_events = _format_capex_fields_for_row(
                capex_lookup.for_year(yr_int),
                factor=nom_factor,
            )
            nom_r["capex_events"] = nom_events

    eff_nom_cone_med = (
        float(nominal_cone_median_terminal_wealth)
        if nominal_cone_median_terminal_wealth is not None
        else (float(nominal_opt_steps[-1][DecumulationKeys.TOTAL_BAL]) if nominal_opt_steps else 0.0)
    )
    nominal_summary_dict = _scale_summary_to_nominal(
        real_summary_dict,
        opt_steps,
        nominal_opt_steps,
        nominal_naive_steps,
        base_year,
        inflation_rate,
        ret_start_year=lifecycle_res.retirement_start_year,
        has_retirement_years=(lifecycle_res.retirement_start_year is not None),
        nominal_cone_median_terminal_wealth=eff_nom_cone_med,
        legacy_tax_rate=legacy_tax_rate,
        is_mfj=is_mfj,
    )
    return {
        "base_year": base_year,
        "opt_steps": opt_steps,
        "naive_steps": naive_steps,
        "first_ret_step": first_ret_step,
        "real_summary": real_summary_dict,
        "nominal_opt_steps": nominal_opt_steps,
        "nominal_naive_steps": nominal_naive_steps,
        "nominal_summary": nominal_summary_dict,
    }


def simulate_retirement_decumulation(
    profile: Dict[str, Any],
    buckets: Dict[str, Any],
    base_annual_spend: float,
    capex_schedule: List[Dict[str, Any]],
    real_return: float = 0.055,
    volatility: float = 0.12,
    enable_roth_conversions: Optional[bool] = None,
    mc_runs: Optional[int] = None,
    working_real_return: Optional[float] = None,
    retirement_allocation: Optional[Dict[str, float]] = None,
    db_path: Optional[Union[str, Path]] = None,
    cash_flow: Optional[Dict[str, Any]] = None,
    working_volatility: Optional[float] = None,
    working_equity_dividend_yield: Optional[float] = None,
    retirement_equity_dividend_yield: Optional[float] = None,
    working_allocation: Optional[Dict[str, float]] = None,
) -> Dict[str, Any]:
    """
    Delegates full-lifecycle working + two-person retirement simulation directly to
    `ebenezer.finance.decumulation_step.simulate_lifecycle_trajectories` and
    serializes the typed `LifecycleTrajectoryResult` into Ebenezer Money's UI payload schema.

    `base_annual_spend` MUST be the un-amortized everyday spending (`core_annual_spend`),
    because `capex_schedule` supplies exact per-age big purchase outlays, ongoing cost deltas,
    and one-time downsizing/windfall proceeds directly into Bellman backward induction.
    """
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
        eff_cf_solve: Dict[str, Any] = (
            dict(cash_flow)
            if isinstance(cash_flow, dict)
            else {
                "true_normalized_annual_run_rate": float(base_annual_spend),
                "core_annual_spend": float(base_annual_spend),
                "annual_savings": 0.0,
                "savings_rate_pct": 0.0,
                "amortized_capex_annual": 0.0,
                "active_ongoing_spend_delta": 0.0,
            }
        )
        profile, solved_retirement_plan = resolve_retirement_planning_mode(
            profile=profile,
            buckets=buckets,
            cash_flow=eff_cf_solve,
            accum_real_return=float(
                real_return if working_real_return is None else working_real_return
            ),
            accum_volatility=float(
                volatility if working_volatility is None else working_volatility
            ),
            retirement_real_return=float(real_return),
            retirement_volatility=float(volatility),
            mc_runs=mc_runs,
            db_path=db_path,
        )
    ctx = build_planning_context(profile=profile, buckets=buckets)
    inflation_rate = _resolve_inflation_rate(profile)
    raw_do_conv = profile.get(DecumulationKeys.DO_CONVERSIONS)
    eff_do_conversions = (
        (DEFAULT_DO_CONVERSIONS if raw_do_conv is None else bool(raw_do_conv))
        if enable_roth_conversions is None
        else bool(enable_roth_conversions)
    )
    raw_mc_runs = profile.get(DecumulationKeys.MC_RUNS)
    eff_mc_runs = (
        int(DEFAULT_MC_RUNS if raw_mc_runs is None else raw_mc_runs)
        if mc_runs is None
        else int(mc_runs)
    )
    sim_profile = {
        **profile,
        DecumulationKeys.INFLATION_RATE: inflation_rate,
        DecumulationKeys.DO_CONVERSIONS: eff_do_conversions,
    }
    lifecycle_res = simulate_lifecycle_trajectories(
        profile=sim_profile,
        buckets=buckets,
        base_annual_spend=base_annual_spend,
        capex_schedule=capex_schedule,
        real_return=real_return,
        volatility=volatility,
        enable_roth_conversions=eff_do_conversions,
        mc_runs=eff_mc_runs,
        working_real_return=working_real_return,
        retirement_allocation=retirement_allocation,
        db_path=db_path,
        cash_flow=cash_flow,
        working_equity_dividend_yield=working_equity_dividend_yield,
        retirement_equity_dividend_yield=retirement_equity_dividend_yield,
        working_allocation=working_allocation,
    )

    leg_rate = ctx.legacy_tax_rate
    ret_cone = lifecycle_res.retirement_wealth_cone
    real_cone_dict = ret_cone.to_dict()
    real_naive_cone_dict = (lifecycle_res.naive_retirement_wealth_cone or ret_cone).to_dict()
    base_year_cone = (
        int(lifecycle_res.trajectory_rows[0].year)
        if lifecycle_res.trajectory_rows
        else int(ctx.current_year)
    )
    nominal_cone_dict = _scale_cone_to_nominal(real_cone_dict, base_year_cone, inflation_rate)
    nominal_naive_cone_dict = _scale_cone_to_nominal(
        real_naive_cone_dict, base_year_cone, inflation_rate
    )
    traj_summaries = build_real_and_nominal_trajectory_summaries(
        lifecycle_res,
        capex_schedule=capex_schedule,
        current_year=ctx.current_year,
        age_1=ctx.age,
        real_return=real_return,
        inflation_rate=inflation_rate,
        legacy_tax_rate=leg_rate,
        is_mfj=ctx.has_partner,
        nominal_cone_median_terminal_wealth=float(
            nominal_cone_dict.get(DecumulationKeys.MEDIAN_TERMINAL_WEALTH, 0.0)
        ),
    )
    base_year = traj_summaries["base_year"]
    opt_steps = traj_summaries["opt_steps"]
    naive_steps = traj_summaries["naive_steps"]
    first_ret_step = traj_summaries["first_ret_step"]
    real_summary_dict = traj_summaries["real_summary"]
    nominal_opt_steps = traj_summaries["nominal_opt_steps"]
    nominal_naive_steps = traj_summaries["nominal_naive_steps"]
    nominal_summary_dict = traj_summaries["nominal_summary"]

    cone_years = ret_cone.years or []
    sorr_start_yr = int(cone_years[0]) if cone_years else ctx.current_year
    sorr_init_wealth = (
        float(ret_cone.p50[0])
        if ret_cone.p50
        else float(ctx.trad_bal + ctx.roth_bal + ctx.taxable_bal)
    )
    sorr_horizon = max(1, (len(cone_years) - 1) if len(cone_years) > 1 else max(10, ctx.plan_end_age - ctx.age))
    ret_yr1_row = lifecycle_res.retirement_year_1_row
    sorr_ret_age = int(ret_yr1_row.age) if ret_yr1_row is not None else max(ctx.age, ctx.retirement_age)

    ss1_fra = float(profile.get(DecumulationKeys.SS_ANNUAL_FRA) or 0.0)
    ss1_claim = int(profile.get(DecumulationKeys.SS_CLAIM_AGE) or 67)
    ss1_adj = adjust_ss_benefit_for_claim_age(ss1_fra / 12.0, claim_age=ss1_claim) * 12.0
    ss2_fra = float(profile.get(DecumulationKeys.SPOUSE_SS_ANNUAL_FRA) or 0.0) if ctx.has_partner else 0.0
    ss2_claim = int(profile.get(DecumulationKeys.SPOUSE_SS_CLAIM_AGE) or 67) if ctx.has_partner else 67
    ss2_adj = adjust_ss_benefit_for_claim_age(ss2_fra / 12.0, claim_age=ss2_claim) * 12.0 if ctx.has_partner else 0.0
    sorr_ss_by_year: List[float] = []
    for y_off in range(sorr_horizon):
        yr_ss_sorr, _ = evaluate_household_ss_and_pension_at_age(
            sorr_ret_age + y_off,
            has_partner=ctx.has_partner,
            spouse_age_diff=ctx.spouse_age_diff,
            primary_end_age=int(ctx.plan_end_age),
            spouse_end_age=(
                int(ctx.spouse_plan_end_age) if ctx.spouse_plan_end_age is not None else None
            ),
            ss_benefit=ss1_adj,
            ss_start_age=ss1_claim,
            spouse_ss_benefit=ss2_adj,
            spouse_ss_start_age=ss2_claim,
            ss_pia_1=ss1_fra,
            ss_pia_2=ss2_fra,
        )
        sorr_ss_by_year.append(yr_ss_sorr)
    eff_ss_start = ss1_claim if ss1_adj > 0.0 else ss2_claim

    pen1 = max(0.0, float(profile.get(DecumulationKeys.PENSION_ANNUAL) or 0.0))
    raw_pen1_start = profile.get(DecumulationKeys.PENSION_START_AGE)
    pen1_start = int(sorr_ret_age if raw_pen1_start is None else raw_pen1_start)
    raw_pen1_end = profile.get(DecumulationKeys.PENSION_END_AGE)
    raw_pen1_end_i = int(120 if raw_pen1_end is None else raw_pen1_end)
    pen1_end = min(raw_pen1_end_i, int(ctx.plan_end_age) + 1)
    pen1_cola = bool(profile.get(DecumulationKeys.PENSION_HAS_COLA, False))

    if ctx.has_partner:
        pen2 = max(0.0, float(profile.get(DecumulationKeys.SPOUSE_PENSION_ANNUAL) or 0.0))
        raw_pen2_start = profile.get(DecumulationKeys.SPOUSE_PENSION_START_AGE)
        default_sp_ret = (
            ctx.spouse_retirement_age
            if ctx.spouse_retirement_age is not None
            else (sorr_ret_age + ctx.spouse_age_diff)
        )
        pen2_start = int(default_sp_ret if raw_pen2_start is None else raw_pen2_start)
        raw_pen2_end = profile.get(DecumulationKeys.SPOUSE_PENSION_END_AGE)
        raw_pen2_end_i = int(120 if raw_pen2_end is None else raw_pen2_end)
        sp_death_cap = (int(ctx.spouse_plan_end_age) + 1) if ctx.spouse_plan_end_age is not None else 120
        pen2_end = min(raw_pen2_end_i, sp_death_cap)
        pen2_cola = bool(profile.get(DecumulationKeys.SPOUSE_PENSION_HAS_COLA, False))
        pen2_anchor = ctx.spouse_age if ctx.spouse_age is not None else (ctx.age + ctx.spouse_age_diff)
    else:
        pen2 = 0.0
        pen2_start = 0
        pen2_end = 0
        pen2_cola = False
        pen2_anchor = None

    ret_spend_mode_sorr = normalize_retirement_spend_mode(
        profile.get(DecumulationKeys.RETIREMENT_SPEND_MODE), strict=False
    )
    if ret_spend_mode_sorr == RETIREMENT_SPEND_MODE_PLANNED_BUDGET:
        sorr_annual_spend = max(
            0.0, float(profile.get(DecumulationKeys.PLANNED_RETIREMENT_SPEND, 0.0) or 0.0)
        )
    else:
        ds_sorr = (
            (cash_flow or {}).get("debt_service_12m")
            if isinstance((cash_flow or {}).get("debt_service_12m"), dict)
            else {}
        )
        has_liab_sorr = bool((lifecycle_res.liability_summary or {}).get("has_liabilities", False))
        temp_int_sorr = (
            max(0.0, float(ds_sorr.get("temporary_debt_interest_12m", 0.0) or 0.0))
            if has_liab_sorr
            else 0.0
        )
        sorr_annual_spend = max(0.0, float(base_annual_spend) - temp_int_sorr)

    sorr_scenarios = evaluate_early_retirement_sorr_scenarios(
        initial_wealth=sorr_init_wealth,
        annual_spend=sorr_annual_spend,
        retirement_age=sorr_ret_age,
        start_year=sorr_start_yr,
        horizon_years=sorr_horizon,
        real_return=real_return,
        volatility=volatility,
        ss_benefit=ss1_adj,
        ss_start_age=eff_ss_start,
        pension_amount=pen1,
        pension_start_age=pen1_start,
        pension_end_age=pen1_end,
        spending_policy=ctx.spending_policy,
        mc_runs=max(20, int(eff_mc_runs)),
        swr_adjustment=ctx.swr_adjustment,
        change_cap_upper=ctx.change_cap_upper,
        change_cap_lower=ctx.change_cap_lower,
        withdrawal_floor=ctx.withdrawal_floor,
        pension_has_cola=pen1_cola,
        inflation_rate=inflation_rate,
        pension_anchor_age=ctx.age,
        spouse_pension_amount=pen2,
        spouse_pension_start_age=pen2_start,
        spouse_pension_end_age=pen2_end,
        spouse_pension_has_cola=pen2_cola,
        spouse_pension_anchor_age=pen2_anchor,
        spouse_age_diff=ctx.spouse_age_diff,
        ss_by_year=sorr_ss_by_year,
    )
    nominal_sorr_dict = _scale_sorr_to_nominal(sorr_scenarios, base_year, inflation_rate)

    def _build_beneficiary_schedules(
        opt_traj: List[Dict[str, Any]],
        naive_traj: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        if not ctx.beneficiary_accounts:
            return []
        naive_by_yr_aid: Dict[Tuple[int, int], Dict[str, Any]] = {}
        for nr in naive_traj:
            ny = int(nr[DecumulationKeys.YEAR])
            for bf in nr.get("beneficiary_flows") or []:
                naive_by_yr_aid[(ny, int(bf["account_id"]))] = bf

        schedules_out: List[Dict[str, Any]] = []
        for acct in ctx.beneficiary_accounts:
            aid = int(acct["account_id"])
            fy = acct.get("inherited_final_year")
            acct_rows: List[Dict[str, Any]] = []
            cur_yr_mand = 0.0
            cur_yr_opt = 0.0
            cur_yr_rem_opt = 0.0
            acct_bal_yr0 = max(0.0, float(acct.get("balance", 0.0) or 0.0))
            prior_bal_yr0 = max(0.0, float(acct.get("prior_year_end_bal", acct_bal_yr0) or 0.0))
            ytd_sat_acct = (
                max(0.0, float(acct.get("ytd_rmd_withdrawn", 0.0)))
                + max(0.0, float(acct.get("eligible_ytd_qcd_distributed", 0.0)))
                if base_year == int(ctx.current_year)
                else 0.0
            )
            for tr in opt_traj:
                yr = int(tr[DecumulationKeys.YEAR])
                bf_match = next(
                    (b for b in (tr.get("beneficiary_flows") or []) if int(b["account_id"]) == aid),
                    None,
                )
                if bf_match is None:
                    continue
                if (
                    float(bf_match["start_bal"]) <= 0.01
                    and float(bf_match["total_draw"]) <= 0.01
                    and (yr != base_year or ytd_sat_acct <= 0.01)
                    and (fy is None or yr > int(fy))
                ):
                    continue
                if yr == base_year:
                    cur_yr_rem_opt = float(bf_match["total_draw"])
                    div_yr0 = bf_match.get("divisor")
                    if bool(bf_match.get("is_final_year", False)):
                        cur_yr_mand = float(bf_match["mandatory_rmd"]) + ytd_sat_acct
                    elif div_yr0 is not None and float(div_yr0) > 0.0:
                        rmd_base_yr0 = (
                            prior_bal_yr0
                            if base_year == int(ctx.current_year)
                            else float(bf_match["start_bal"])
                        )
                        full_table_rmd = max(0.0, rmd_base_yr0) / float(div_yr0)
                        cur_yr_mand = float(bf_match["mandatory_rmd"]) + min(
                            ytd_sat_acct, full_table_rmd
                        )
                    else:
                        cur_yr_mand = 0.0
                    cur_yr_opt = cur_yr_rem_opt + ytd_sat_acct
                nb = naive_by_yr_aid.get((yr, aid))
                acct_rows.append(
                    {
                        "year": yr,
                        "age": int(tr[DecumulationKeys.AGE]),
                        "spouse_age": tr.get(DecumulationKeys.SPOUSE_AGE),
                        "divisor": bf_match.get("divisor"),
                        "start_bal": round(float(bf_match["start_bal"]), 2),
                        "mandatory_rmd": round(float(bf_match["mandatory_rmd"]), 2),
                        "voluntary_draw": round(float(bf_match["voluntary_draw"]), 2),
                        "optimal_draw": round(float(bf_match["total_draw"]), 2),
                        "naive_draw": round(float(nb["total_draw"]), 2) if nb is not None else round(float(bf_match["mandatory_rmd"]), 2),
                        "aca_subsidy": round(float(tr.get(DecumulationKeys.ACA_SUBSIDY, 0.0)), 2),
                        "total_tax": round(float(tr.get(DecumulationKeys.TOTAL_TAX, 0.0)), 2),
                        "end_bal": round(float(bf_match["end_bal"]), 2),
                        "is_final_year": bool(bf_match.get("is_final_year", False)),
                    }
                )
            schedules_out.append(
                {
                    "account_id": aid,
                    "name": str(acct["name"]),
                    "owner": str(acct["owner"]),
                    "tax_type": str(acct["tax_type"]),
                    "rule": str(acct.get("inherited_rule") or ""),
                    "final_year": int(fy) if fy is not None else None,
                    "death_year": (
                        int(acct["inherited_death_year"])
                        if acct.get("inherited_death_year") is not None
                        else None
                    ),
                    "recalc_spouse": bool(acct.get("inherited_recalc_spouse", False)),
                    "initial_divisor": acct.get("inherited_initial_divisor"),
                    "current_balance": round(float(acct.get("balance", 0.0)), 2),
                    "prior_year_end_bal": round(float(acct.get("prior_year_end_bal", 0.0)), 2),
                    "ytd_rmd_withdrawn": round(float(acct.get("ytd_rmd_withdrawn", 0.0)), 2),
                    "eligible_ytd_qcd_distributed": round(
                        max(0.0, float(acct.get("eligible_ytd_qcd_distributed", 0.0))), 2
                    ),
                    "current_year_mandatory_rmd": round(cur_yr_mand, 2),
                    "current_year_optimal_draw": round(cur_yr_opt, 2),
                    "current_year_remaining_optimal_draw": round(cur_yr_rem_opt, 2),
                    "rows": acct_rows,
                }
            )
        return schedules_out

    real_ben_schedules = _build_beneficiary_schedules(opt_steps, naive_steps)
    nominal_ben_schedules = _build_beneficiary_schedules(
        nominal_opt_steps, nominal_naive_steps
    )

    return {
        DecumulationKeys.TRAJECTORY: opt_steps,
        DecumulationKeys.NAIVE_TRAJECTORY: naive_steps,
        DecumulationKeys.RETIREMENT_YEAR_1: first_ret_step,
        DecumulationKeys.RETIREMENT_WEALTH_CONE: real_cone_dict,
        DecumulationKeys.NAIVE_RETIREMENT_WEALTH_CONE: real_naive_cone_dict,
        DecumulationKeys.TWO_PERSON_CONTEXT: lifecycle_res.two_person_context.to_dict(),
        DecumulationKeys.SUMMARY: real_summary_dict,
        DecumulationKeys.BENEFICIARY_ACCOUNT_SCHEDULES: real_ben_schedules,
        "nominal_beneficiary_account_schedules": nominal_ben_schedules,
        "sorr_scenarios": sorr_scenarios,
        DecumulationKeys.INFLATION_RATE: inflation_rate,
        "nominal_trajectory": nominal_opt_steps,
        "nominal_naive_trajectory": nominal_naive_steps,
        "nominal_retirement_wealth_cone": nominal_cone_dict,
        "nominal_naive_retirement_wealth_cone": nominal_naive_cone_dict,
        "nominal_summary": nominal_summary_dict,
        "nominal_sorr_scenarios": nominal_sorr_dict,
        "liability_summary": lifecycle_res.liability_summary,
        "solved_retirement_plan": solved_retirement_plan,
        DecumulationKeys.DP_PRECISION: lifecycle_res.dp_precision,
        DecumulationKeys.DP_CAN_REFINE: bool(lifecycle_res.dp_can_refine),
    }
