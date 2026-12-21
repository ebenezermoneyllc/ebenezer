"""
Correlated Multi-Sleeve Stochastic Monte Carlo & Multi-Account Decumulation Engine (Tax Year 2026).

Simulates correlated multivariate Gaussian market paths across `Stocks`, `Bonds`, and `Cash`
sleeves via `simulate_single_path_decumulation` and `simulate_stochastic_decumulation_cone`,
delegating every annual transition to `execute_annual_decumulation_step` (and
`execute_depleted_year_step` post-depletion) and auditing every path with
`verify_trajectory_invariants`.

Author: Paul Dunn
"""

from dataclasses import dataclass
import logging
import math
from typing import Dict, List, Optional, Tuple

import numpy as np

from ebenezer.finance.date_utils import user_today

from ebenezer.config import (
    CALC_DEFAULT_CHANGE_CAP_LOWER,
    CALC_DEFAULT_CHANGE_CAP_UPPER,
    CALC_DEFAULT_INFLATION_RATE,
    CALC_DEFAULT_SWR_ADJUSTMENT,
    CALC_DEFAULT_TAXABLE_BASIS_PCT,
    CALC_DEFAULT_WITHDRAWAL_FLOOR,
    CALC_MAX_REAL_RETURN,
    CALC_MAX_VOLATILITY,
    CALC_MIN_REAL_RETURN,
    CALC_MIN_VOLATILITY,
    DEFAULT_BOND_REAL_RETURN_PCT,
    DEFAULT_BOND_VOLATILITY_PCT,
    DEFAULT_CASH_REAL_RETURN_PCT,
    DEFAULT_CASH_VOLATILITY_PCT,
    DEFAULT_MC_RUNS,
    DEFAULT_MC_SEED,
    DecumulationKeys,
    InvalidInputError,
)
from ebenezer.finance.asset_location import (
    ASSET_LOCATION_MODE_TAX_EFFICIENT,
    ASSET_LOCATION_MODE_UNIFORM,
    allocate_household_sleeves_across_buckets,
    normalize_asset_location_mode,
)
from ebenezer.finance.core import extract_cone_failure_overlay
from ebenezer.finance.decumulation_models import (
    AccountState,
    AnnualTrajectoryRow,
    BeneficiaryAccountSpec,
    TaxPlanningProfile,
    RetirementSchedules,
    SinglePathDecumulationResult,
    StochasticDecumulationConeResult,
    normalize_age_schedule,
    resolve_age_spend,
    resolve_nominal_fixed_income_sleeve_yields,
    resolve_taxable_interest_yield_rate,
    validate_guardrail_params,
)
from ebenezer.finance.beneficiary_sepp_engine import (
    advance_owner_sepp_schedules,
    compute_year0_ytd_step_context,
)
from ebenezer.finance.decumulation_cone_engine import (
    Stage1PolicySurface,
    resolve_closed_loop_policy_action,
)
from ebenezer.finance.decumulation_step import (
    execute_annual_decumulation_step,
    execute_depleted_year_step,
)
from ebenezer.finance.decumulation_verifier import verify_trajectory_invariants
from ebenezer.finance.dp_common import (
    compute_guardrail_target_spend,
    compute_next_guardrail_swr,
    normalize_spending_policy,
    resolve_guardrail_year_spend,
)
from ebenezer.finance.tax_engine import (
    DEFAULT_LEGACY_TAX_RATE,
    FILING_STATUS_MARRIED_JOINT,
    FILING_STATUS_SINGLE,
    OwnerSeppSchedule,
    ScheduleADeductionInputs,
    build_owner_sepp_schedules,
    normalize_filing_status,
    roth_inheritance_value_factor,
    terminal_after_tax_value,
)

logger = logging.getLogger(__name__)

__all__ = [
    "AccountAllocation",
    "DEFAULT_CORRELATION_MATRIX",
    "generate_correlated_sleeve_returns",
    "simulate_single_path_decumulation",
    "simulate_stochastic_decumulation_cone",
]

# Sleeve Correlation Matrix (Stocks, Bonds, Cash)
DEFAULT_CORRELATION_MATRIX = np.array(
    [
        [1.00, 0.10, 0.00],  # Stocks
        [0.10, 1.00, 0.15],  # Bonds
        [0.00, 0.15, 1.00],  # Cash
    ]
)


@dataclass
class AccountAllocation:
    """Asset sleeve weights for an account. Must sum to a positive weight."""

    stocks: float = 0.60
    bonds: float = 0.40
    cash: float = 0.00

    def normalized(self) -> "AccountAllocation":
        total = self.stocks + self.bonds + self.cash
        if total <= 0:
            raise InvalidInputError("Asset sleeve allocations must sum to a positive percentage.")
        return AccountAllocation(
            stocks=self.stocks / total,
            bonds=self.bonds / total,
            cash=self.cash / total,
        )


def generate_correlated_sleeve_returns(
    n_runs: int,
    n_years: int,
    stocks_cagr: float,
    stocks_vol: float,
    bonds_cagr: float,
    bonds_vol: float,
    cash_cagr: float,
    cash_vol: float,
    seed: Optional[int] = 42,
    portfolio_weights: Optional[Tuple[float, float, float]] = None,
    target_portfolio_cagr: Optional[float] = None,
) -> np.ndarray:
    """
    Generates correlated lognormal annual real return series of shape `(n_runs, n_years, 3)`
    using antithetic variates and optional rebalanced portfolio geometric-growth calibration.
    Sleeves: `0 = Stocks`, `1 = Bonds`, `2 = Cash`.
    """
    cagrs = np.array([stocks_cagr, bonds_cagr, cash_cagr], dtype=float)
    vols = np.array([stocks_vol, bonds_vol, cash_vol], dtype=float)

    try:
        chol_corr = np.linalg.cholesky(DEFAULT_CORRELATION_MATRIX)
    except np.linalg.LinAlgError:
        eigvals, eigvecs = np.linalg.eigh(DEFAULT_CORRELATION_MATRIX)
        eigvals = np.maximum(eigvals, 1e-12)
        chol_corr = eigvecs @ np.diag(np.sqrt(eigvals))

    chol_l = np.diag(vols) @ chol_corr

    rng = np.random.default_rng(seed)
    if seed is not None and n_runs >= 2:
        half = n_runs // 2
        z_half = rng.standard_normal((half, n_years, 3))
        if n_runs % 2 == 1:
            z = np.concatenate(
                [z_half, -z_half, np.zeros((1, n_years, 3), dtype=float)],
                axis=0,
            )
        else:
            z = np.concatenate([z_half, -z_half], axis=0)
    else:
        z = rng.standard_normal((n_runs, n_years, 3))

    log_means = np.log(np.maximum(1e-6, 1.0 + cagrs))
    log_draws = np.clip(log_means + np.einsum("ryj,kj->ryk", z, chol_l), -50.0, 50.0)
    returns = np.exp(log_draws) - 1.0

    if (
        portfolio_weights is not None
        and target_portfolio_cagr is not None
        and np.any(vols > 1e-9)
    ):
        w_arr = np.asarray(portfolio_weights, dtype=float)
        w_sum = float(np.sum(w_arr))
        if w_sum > 0.0:
            w_norm = w_arr / w_sum
            port_gross = np.maximum(1e-6, 1.0 + np.einsum("ryk,k->ry", returns, w_norm))
            achieved_mu_log = float(np.mean(np.log(port_gross)))
            target_mu_log = float(np.log(max(1e-6, 1.0 + float(target_portfolio_cagr))))
            gross_scale = math.exp(target_mu_log - achieved_mu_log)
            returns = (1.0 + returns) * gross_scale - 1.0

    return np.maximum(returns, -1.0)


def simulate_single_path_decumulation(
    trad_bal_0: float,
    roth_bal_0: float,
    taxable_bal_0: float,
    trad_alloc: AccountAllocation,
    roth_alloc: AccountAllocation,
    taxable_alloc: AccountAllocation,
    sleeve_returns: np.ndarray,
    planned_conversions: Dict[int, float],
    target_spend: float,
    retirement_age: int,
    final_age: int,
    ss_benefit: float,
    ss_start_age: int,
    pension_income: float,
    pension_start_age: int,
    pension_end_age: int,
    filing_status: str,
    state: str,
    state_tax_rate: float,
    market_premium: float,
    avoid_medicaid: bool,
    bond_yield_rate: float,
    cash_yield_rate: float,
    initial_taxable_basis_pct: float = CALC_DEFAULT_TAXABLE_BASIS_PCT / 100.0,
    household_size: Optional[int] = None,
    inflation_rate: float = CALC_DEFAULT_INFLATION_RATE,
    enable_sepp: bool = False,
    spouse_age_diff: int = 0,
    younger_spouse_trad_share: float = 0.0,
    spouse_ss_benefit: float = 0.0,
    spouse_ss_start_age: int = 67,
    swr_adjustment: float = 0.0,
    change_cap_upper: float = CALC_DEFAULT_CHANGE_CAP_UPPER,
    change_cap_lower: float = CALC_DEFAULT_CHANGE_CAP_LOWER,
    withdrawal_floor: float = CALC_DEFAULT_WITHDRAWAL_FLOOR,
    age_spend_schedule: Optional[Dict[int, float]] = None,
    age_nontaxable_inflow_schedule: Optional[Dict[int, float]] = None,
    age_supplemental_income_schedule: Optional[Dict[int, float]] = None,
    supplemental_income: float = 0.0,
    supplemental_income_start_age: int = 0,
    supplemental_income_end_age: int = 95,
    current_year: Optional[int] = None,
    prior_2yr_magi: Optional[float] = None,
    prior_1yr_magi: Optional[float] = None,
    birth_year: Optional[int] = None,
    spouse_birth_year: Optional[int] = None,
    planned_trad_withdrawals: Optional[Dict[int, float]] = None,
    legacy_tax_rate: float = DEFAULT_LEGACY_TAX_RATE,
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
    beneficiary_specs: Tuple[BeneficiaryAccountSpec, ...] = (),
    initial_ben_balances: Optional[Tuple[Tuple[int, float], ...]] = None,
    initial_ben_rmd_bases: Optional[Tuple[Tuple[int, float], ...]] = None,
    planned_ben_trad_withdrawals: Optional[Dict[int, float]] = None,
    det_ben_trad_start_bals: Optional[Dict[int, float]] = None,
    ss_pia_1: float = 0.0,
    ss_pia_2: float = 0.0,
    pension_1_has_cola: bool = False,
    pension_2_has_cola: bool = False,
    pension_anchor_age: Optional[int] = None,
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
    bond_nominal_yield_rate: Optional[float] = None,
    cash_nominal_yield_rate: Optional[float] = None,
    equity_dividend_yield_rate: float = 0.0,
    initial_roth_contrib_basis: Optional[float] = None,
    initial_unseasoned_conversions: Tuple[Tuple[int, float], ...] = (),
    initial_hsa_bal: float = 0.0,
    age_medical_spend_schedule: Optional[Dict[int, float]] = None,
    user_timezone: Optional[str] = None,
    policy_surface: Optional[Stage1PolicySurface] = None,
    do_conversions: bool = True,
) -> SinglePathDecumulationResult:
    """
    Executes a single stochastic decumulation path forward from `retirement_age` to `final_age`
    by delegating every annual step to `execute_annual_decumulation_step` (and
    `execute_depleted_year_step` post-depletion), then auditing the resulting typed trajectory
    with `verify_trajectory_invariants`.
    """
    if not state or not isinstance(state, str) or not state.strip():
        raise ValueError("state parameter is required and cannot be empty or None.")

    norm_fs = normalize_filing_status(filing_status)
    is_mfj = norm_fs == FILING_STATUS_MARRIED_JOINT
    hh_size = household_size if household_size is not None else (2 if is_mfj else 1)
    eff_spouse_diff = spouse_age_diff if is_mfj else 0
    eff_younger_trad_share = max(0.0, min(1.0, younger_spouse_trad_share)) if is_mfj else 0.0

    t_alloc_norm = trad_alloc.normalized()
    r_alloc_norm = roth_alloc.normalized()
    tax_alloc_norm = taxable_alloc.normalized()

    eff_current_year = (
        current_year if current_year is not None else user_today(user_timezone).year
    )
    actual_birth_year = (
        int(birth_year)
        if birth_year is not None
        else (eff_current_year - int(retirement_age))
    )
    eff_spouse_birth_year: Optional[int] = (
        int(spouse_birth_year) if (is_mfj and spouse_birth_year is not None) else None
    )

    norm_loc_mode = normalize_asset_location_mode(asset_location_mode)
    eff_y_bond_mc, eff_y_cash_mc = resolve_nominal_fixed_income_sleeve_yields(
        bond_real_return=bond_yield_rate,
        cash_real_return=cash_yield_rate,
        inflation_rate=inflation_rate,
        bond_nominal_yield_rate=bond_nominal_yield_rate,
        cash_nominal_yield_rate=cash_nominal_yield_rate,
    )
    eff_y_div_mc = max(0.0, float(equity_dividend_yield_rate))
    shared_alloc_mc = bool(
        abs(t_alloc_norm.stocks - r_alloc_norm.stocks) <= 1e-9
        and abs(t_alloc_norm.bonds - r_alloc_norm.bonds) <= 1e-9
        and abs(t_alloc_norm.stocks - tax_alloc_norm.stocks) <= 1e-9
        and abs(t_alloc_norm.bonds - tax_alloc_norm.bonds) <= 1e-9
    )
    use_household_sleeve_loc_mc = bool(
        norm_loc_mode == ASSET_LOCATION_MODE_TAX_EFFICIENT
        or (
            shared_alloc_mc
            and (
                eff_y_div_mc > 0.0
                or bond_nominal_yield_rate is not None
                or cash_nominal_yield_rate is not None
            )
        )
    )
    taxable_yield_rate = resolve_taxable_interest_yield_rate(
        inflation_rate=inflation_rate,
        taxable_interest_yield_rate=taxable_interest_yield_rate,
        bonds_share=tax_alloc_norm.bonds,
        cash_share=tax_alloc_norm.cash,
        bond_nominal_yield_rate=eff_y_bond_mc,
        cash_nominal_yield_rate=eff_y_cash_mc,
    )

    profile = TaxPlanningProfile(
        filing_status=norm_fs,
        household_size=hh_size,
        state=state,
        state_tax_rate=state_tax_rate,
        per_person_aca_premium=market_premium,
        avoid_medicaid=avoid_medicaid,
        spouse_age_diff=eff_spouse_diff,
        younger_spouse_trad_share=eff_younger_trad_share,
        birth_year=actual_birth_year,
        spouse_birth_year=eff_spouse_birth_year,
        cash_percent_cash=min(1.0, max(0.0, float(tax_alloc_norm.bonds + tax_alloc_norm.cash))),
        enable_sepp=enable_sepp,
        inflation_rate=inflation_rate,
        legacy_tax_rate=legacy_tax_rate,
        medicaid_margin=1.0,
        extend_senior_bonus=extend_senior_bonus,
        primary_end_age=primary_end_age,
        spouse_end_age=spouse_end_age,
        taxable_interest_yield_rate=taxable_yield_rate,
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
    )
    schedules = RetirementSchedules(
        base_spend=target_spend,
        ss_benefit=ss_benefit,
        ss_start_age=ss_start_age,
        spouse_ss_benefit=spouse_ss_benefit,
        spouse_ss_start_age=spouse_ss_start_age,
        ss_pia_1=ss_pia_1,
        ss_pia_2=(ss_pia_2 if is_mfj else 0.0),
        pension_income=pension_income,
        pension_start_age=pension_start_age,
        pension_end_age=pension_end_age,
        pension_1_has_cola=pension_1_has_cola,
        pension_anchor_age=(
            int(retirement_age if pension_anchor_age is None else pension_anchor_age)
            if int(pension_start_age) > 0
            else None
        ),
        pension_2_has_cola=pension_2_has_cola,
        supplemental_income=supplemental_income,
        supplemental_start_age=supplemental_income_start_age,
        supplemental_end_age=supplemental_income_end_age,
        age_spend_schedule=age_spend_schedule,
        age_nontaxable_inflow_schedule=age_nontaxable_inflow_schedule,
        age_supplemental_income_schedule=age_supplemental_income_schedule,
        planned_conversions=planned_conversions,
        planned_trad_withdrawals=planned_trad_withdrawals,
        planned_ben_trad_withdrawals=planned_ben_trad_withdrawals,
        age_qcd_schedule=age_qcd_schedule,
        age_medical_spend_schedule=age_medical_spend_schedule,
    )
    basis_pct_100 = max(0.0, float(initial_taxable_basis_pct) * 100.0)
    acct_state = AccountState.from_balances(
        trad_bal=trad_bal_0,
        roth_bal=roth_bal_0,
        taxable_bal=taxable_bal_0,
        taxable_basis_pct=basis_pct_100,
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

    n_years = final_age - retirement_age
    ages = list(range(retirement_age, final_age + 1))

    trad_bals = [acct_state.trad_bal]
    roth_bals = [acct_state.roth_bal + acct_state.hsa_bal]
    taxable_bals = [acct_state.taxable_bal]
    total_bals = [acct_state.total_bal]

    actual_conversions: List[float] = []
    forced_rmds: List[float] = []
    taxes_paid: List[float] = []
    health_costs: List[float] = []
    annual_spendings: List[float] = []
    portfolio_incomes: List[float] = []
    gross_incomes: List[float] = []
    trajectory_rows: List[AnnualTrajectoryRow] = []

    depleted = False
    depletion_age: Optional[int] = None

    # Dynamic Guardrails parameter setup
    initial_total_balance = acct_state.total_bal
    adj_factor = max(0.0, swr_adjustment / 100.0)
    floor_pct = withdrawal_floor / 100.0
    base_withdrawal = target_spend
    base_swr = (base_withdrawal / initial_total_balance) if initial_total_balance > 0 else 0.0
    current_swr = base_swr
    withdrawal_floor_dollars = base_withdrawal * floor_pct if floor_pct > 0 else 0.0
    year_target_spend = target_spend

    eff_prior_2yr = max(0.0, float(prior_2yr_magi)) if prior_2yr_magi is not None else 0.0
    eff_prior_1yr = (
        max(0.0, float(prior_1yr_magi))
        if prior_1yr_magi is not None
        else eff_prior_2yr
    )
    magi_history: Dict[int, float] = {
        retirement_age - 2: eff_prior_2yr,
        retirement_age - 1: eff_prior_1yr,
    }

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
    built_prim_sepp, built_sp_sepp = build_owner_sepp_schedules(
        trad_primary_bal=acct_state.trad_primary_bal + p_sepp_ytd_0,
        primary_age=retirement_age,
        trad_younger_bal=acct_state.trad_younger_bal + y_sepp_ytd_0,
        spouse_age=profile.spouse_age_at(retirement_age),
        enable_sepp=enable_sepp,
    )
    prim_sepp = initial_primary_sepp if initial_primary_sepp is not None else built_prim_sepp
    sp_sepp = initial_spouse_sepp if initial_spouse_sepp is not None else built_sp_sepp
    sepp_limit = (prim_sepp.annual_amount if prim_sepp is not None else 0.0) + (
        sp_sepp.annual_amount if sp_sepp is not None else 0.0
    )

    for y in range(n_years):
        age = retirement_age + y
        cal_year = eff_current_year + y
        s_ret = sleeve_returns[y]

        r_trad = float(
            t_alloc_norm.stocks * s_ret[0]
            + t_alloc_norm.bonds * s_ret[1]
            + t_alloc_norm.cash * s_ret[2]
        )
        r_roth = float(
            r_alloc_norm.stocks * s_ret[0]
            + r_alloc_norm.bonds * s_ret[1]
            + r_alloc_norm.cash * s_ret[2]
        )
        r_taxable = float(
            tax_alloc_norm.stocks * s_ret[0]
            + tax_alloc_norm.bonds * s_ret[1]
            + tax_alloc_norm.cash * s_ret[2]
        )
        lb_magi = magi_history.get(age - 2, 0.0)

        sched_spend = schedules.spend_at_age(age)
        current_year_spend = float(
            resolve_guardrail_year_spend(year_target_spend, target_spend, sched_spend)
        )

        if depleted:
            dep_inputs = schedules.build_year_inputs(
                year=cal_year,
                age=age,
                profile=profile,
                r_trad=r_trad,
                r_roth=r_roth,
                r_taxable=r_taxable,
                lookback_magi=lb_magi,
                sepp_limit=0.0,
                planned_conversion=0.0,
                target_spend_override=current_year_spend,
                taxable_interest=0.0,
            )
            acct_state, dep_row = execute_depleted_year_step(dep_inputs, profile)
            magi_history[age] = dep_row.agi
            trajectory_rows.append(dep_row)

            trad_bals.append(0.0)
            roth_bals.append(0.0)
            taxable_bals.append(0.0)
            total_bals.append(0.0)
            actual_conversions.append(0.0)
            forced_rmds.append(0.0)
            taxes_paid.append(dep_row.total_tax)
            health_costs.append(dep_row.health_cost)
            annual_spendings.append(dep_row.actual_spend)
            portfolio_incomes.append(dep_row.portfolio_spending_funded)
            gross_incomes.append(
                dep_row.ss_income + dep_row.pension_income + dep_row.supplemental_income
            )
            continue

        pre_trad = acct_state.trad_bal
        pre_roth = acct_state.roth_bal
        pre_hsa = acct_state.hsa_bal
        pre_taxable = acct_state.taxable_bal
        pre_ben_trad = acct_state.ben_trad_bal
        pre_ben_roth = acct_state.ben_roth_bal
        curr_pre_spend_total = (
            pre_trad + pre_roth + pre_hsa + pre_taxable + pre_ben_trad + pre_ben_roth
        )
        if use_household_sleeve_loc_mc:
            loc_mc = allocate_household_sleeves_across_buckets(
                trad_bal=pre_trad,
                roth_bal=pre_roth + pre_hsa,
                taxable_bal=pre_taxable,
                r_portfolio=0.0,
                w_stock=tax_alloc_norm.stocks,
                w_bond=tax_alloc_norm.bonds,
                w_cash=tax_alloc_norm.cash,
                r_bond=float(s_ret[1]),
                r_cash=float(s_ret[2]),
                y_bond=eff_y_bond_mc,
                y_cash=eff_y_cash_mc,
                y_stock_div=eff_y_div_mc,
                mode=norm_loc_mode,
                r_stock_override=float(s_ret[0]),
            )
            r_trad = float(loc_mc.r_trad_eff)
            r_roth = float(loc_mc.r_roth_eff)
            r_taxable = float(loc_mc.r_taxable_eff)
            if (
                norm_loc_mode == ASSET_LOCATION_MODE_UNIFORM
                and taxable_interest_yield_rate is not None
                and bond_nominal_yield_rate is None
                and cash_nominal_yield_rate is None
            ):
                annual_bond_cash_income = pre_taxable * taxable_yield_rate
            else:
                annual_bond_cash_income = max(0.0, float(loc_mc.taxable_ordinary_interest))
            annual_qual_div_income = max(0.0, float(loc_mc.taxable_qualified_dividends))
        else:
            annual_bond_cash_income = pre_taxable * taxable_yield_rate
            annual_qual_div_income = (
                pre_taxable * tax_alloc_norm.stocks * eff_y_div_mc
            )

        p_rmd_ovr = initial_primary_rmd_base if y == 0 else None
        y_rmd_ovr = initial_younger_rmd_base if y == 0 else None
        ben_rmd_ovr = initial_ben_rmd_bases if y == 0 else None
        cl_conv: Optional[float] = None
        if policy_surface is not None:
            if y == 0 and (
                has_yr0_ytd
                or p_rmd_ovr is not None
                or y_rmd_ovr is not None
                or ben_rmd_ovr is not None
                or initial_primary_emp_rmd_base is not None
                or initial_younger_emp_rmd_base is not None
            ):
                cl_conv, eff_ben_vol = resolve_closed_loop_policy_action(
                    surface=policy_surface,
                    acct_state=acct_state,
                    age=age,
                    cal_year=cal_year,
                    final_age=final_age,
                    profile=profile,
                    schedules=schedules,
                    r_trad=r_trad,
                    r_roth=r_roth,
                    r_taxable=r_taxable,
                    lookback_magi=lb_magi,
                    current_year_spend=current_year_spend,
                    annual_bond_cash_income=annual_bond_cash_income,
                    annual_qual_div_income=annual_qual_div_income,
                    prim_sepp=prim_sepp,
                    sp_sepp=sp_sepp,
                    do_conversions=bool(do_conversions),
                    det_ben_trad_start_bals=det_ben_trad_start_bals,
                    is_year0=True,
                    yr0_ytd_overrides={
                        "primary_rmd_base_override": p_rmd_ovr,
                        "younger_rmd_base_override": y_rmd_ovr,
                        "primary_emp_rmd_base_override": initial_primary_emp_rmd_base,
                        "younger_emp_rmd_base_override": initial_younger_emp_rmd_base,
                        "ben_rmd_base_overrides": ben_rmd_ovr,
                        "primary_qcd_ytd": initial_primary_qcd_ytd,
                        "younger_qcd_ytd": initial_younger_qcd_ytd,
                        "primary_rmd_ytd": initial_primary_rmd_ytd,
                        "younger_rmd_ytd": initial_younger_rmd_ytd,
                        "primary_emp_rmd_ytd": initial_primary_emp_rmd_ytd,
                        "younger_emp_rmd_ytd": initial_younger_emp_rmd_ytd,
                        "primary_roth_converted_ytd": initial_primary_roth_converted_ytd,
                        "younger_roth_converted_ytd": initial_younger_roth_converted_ytd,
                        "primary_sepp_ytd": p_sepp_ytd_0,
                        "younger_sepp_ytd": y_sepp_ytd_0,
                        "realized_ordinary_income_ytd": yr0_realized_ord_ytd,
                        "apply_ytd_offsets": has_yr0_ytd,
                    },
                )
            else:
                cl_conv, eff_ben_vol = resolve_closed_loop_policy_action(
                    policy_surface,
                    acct_state,
                    age,
                    cal_year,
                    final_age,
                    profile,
                    schedules,
                    r_trad,
                    r_roth,
                    r_taxable,
                    lb_magi,
                    current_year_spend,
                    annual_bond_cash_income,
                    annual_qual_div_income,
                    prim_sepp,
                    sp_sepp,
                    bool(do_conversions),
                    det_ben_trad_start_bals,
                    y == 0,
                )
        else:
            raw_ben_vol = schedules.ben_trad_withdrawal_at_age(age)
            if (
                raw_ben_vol > 0.0
                and det_ben_trad_start_bals is not None
                and age in det_ben_trad_start_bals
                and det_ben_trad_start_bals[age] > 1e-6
            ):
                eff_ben_vol = max(
                    0.0, raw_ben_vol * (pre_ben_trad / det_ben_trad_start_bals[age])
                )
            else:
                eff_ben_vol = raw_ben_vol
        year_inputs = schedules.build_year_inputs(
            year=cal_year,
            age=age,
            profile=profile,
            r_trad=r_trad,
            r_roth=r_roth,
            r_taxable=r_taxable,
            lookback_magi=lb_magi,
            sepp_limit=sepp_limit,
            planned_conversion=cl_conv,
            planned_ben_trad_withdrawal=eff_ben_vol,
            target_spend_override=current_year_spend,
            taxable_interest=annual_bond_cash_income,
            taxable_qualified_dividends=annual_qual_div_income,
            primary_sepp_schedule=prim_sepp,
            spouse_sepp_schedule=sp_sepp,
            primary_rmd_base_override=p_rmd_ovr,
            younger_rmd_base_override=y_rmd_ovr,
            primary_emp_rmd_base_override=(initial_primary_emp_rmd_base if y == 0 else None),
            younger_emp_rmd_base_override=(initial_younger_emp_rmd_base if y == 0 else None),
            ben_rmd_base_overrides=ben_rmd_ovr,
            primary_qcd_ytd=(initial_primary_qcd_ytd if y == 0 else 0.0),
            younger_qcd_ytd=(initial_younger_qcd_ytd if y == 0 else 0.0),
            primary_rmd_ytd=(initial_primary_rmd_ytd if y == 0 else 0.0),
            younger_rmd_ytd=(initial_younger_rmd_ytd if y == 0 else 0.0),
            primary_emp_rmd_ytd=(initial_primary_emp_rmd_ytd if y == 0 else None),
            younger_emp_rmd_ytd=(initial_younger_emp_rmd_ytd if y == 0 else None),
            primary_roth_converted_ytd=(initial_primary_roth_converted_ytd if y == 0 else 0.0),
            younger_roth_converted_ytd=(initial_younger_roth_converted_ytd if y == 0 else 0.0),
            primary_sepp_ytd=(p_sepp_ytd_0 if y == 0 else 0.0),
            younger_sepp_ytd=(y_sepp_ytd_0 if y == 0 else 0.0),
            realized_ordinary_income_ytd=(yr0_realized_ord_ytd if y == 0 else 0.0),
            apply_ytd_offsets=(y == 0 and has_yr0_ytd),
        )
        acct_state, step_row = execute_annual_decumulation_step(acct_state, year_inputs, profile)
        prim_sepp, sp_sepp = advance_owner_sepp_schedules(
            prim_sepp,
            sp_sepp,
            step_row,
            profile,
            primary_rmd_base_override=p_rmd_ovr,
            younger_rmd_base_override=y_rmd_ovr,
            primary_qcd_ytd=(initial_primary_qcd_ytd if y == 0 else 0.0),
            younger_qcd_ytd=(initial_younger_qcd_ytd if y == 0 else 0.0),
            primary_rmd_ytd=(initial_primary_rmd_ytd if y == 0 else 0.0),
            younger_rmd_ytd=(initial_younger_rmd_ytd if y == 0 else 0.0),
            primary_roth_converted_ytd=(initial_primary_roth_converted_ytd if y == 0 else 0.0),
            younger_roth_converted_ytd=(initial_younger_roth_converted_ytd if y == 0 else 0.0),
            primary_sepp_ytd=(p_sepp_ytd_0 if y == 0 else 0.0),
            younger_sepp_ytd=(y_sepp_ytd_0 if y == 0 else 0.0),
            apply_ytd_offsets=(y == 0 and has_yr0_ytd),
        )
        trajectory_rows.append(step_row)
        magi_history[age] = step_row.agi

        end_total = acct_state.total_bal
        if adj_factor > 0.0 and initial_total_balance > 0.0:
            if curr_pre_spend_total > 0.0 and end_total > 0.0:
                weighted_portfolio_return = (
                    (pre_trad + pre_ben_trad) * r_trad
                    + (pre_roth + pre_hsa + pre_ben_roth) * r_roth
                    + pre_taxable * r_taxable
                ) / curr_pre_spend_total
                current_swr = compute_next_guardrail_swr(
                    current_swr=current_swr,
                    portfolio_return=weighted_portfolio_return,
                    swr_adjustment=swr_adjustment,
                    change_cap_upper=change_cap_upper,
                    change_cap_lower=change_cap_lower,
                )
                year_target_spend = float(
                    compute_guardrail_target_spend(
                        end_total, current_swr, withdrawal_floor_dollars
                    )
                )
            else:
                year_target_spend = withdrawal_floor_dollars

        actual_conversions.append(step_row.actual_conversion)
        forced_rmds.append(step_row.forced_rmd)
        taxes_paid.append(step_row.total_tax)
        health_costs.append(step_row.health_cost)
        year_gross_income = (
            step_row.w_primary_trad
            + step_row.w_younger_trad
            + step_row.ben_mandatory_rmd
            + step_row.ben_voluntary_draw
            + step_row.actual_conversion
            + step_row.ss_income
            + step_row.pension_income
            + step_row.supplemental_income
            + step_row.taxable_interest
            + step_row.taxable_qualified_dividends
            + step_row.realized_ltcg
        )
        gross_incomes.append(year_gross_income)

        if step_row.depleted:
            depleted = True
            depletion_age = age
            trad_bals.append(0.0)
            roth_bals.append(0.0)
            taxable_bals.append(0.0)
            total_bals.append(0.0)
            annual_spendings.append(step_row.actual_spend)
            portfolio_incomes.append(step_row.portfolio_spending_funded)
            continue

        annual_spendings.append(step_row.actual_spend)
        portfolio_incomes.append(step_row.portfolio_spending_funded)
        trad_bals.append(acct_state.trad_bal)
        roth_bals.append(acct_state.roth_bal + acct_state.hsa_bal)
        taxable_bals.append(acct_state.taxable_bal)
        total_bals.append(acct_state.total_bal)

    verify_trajectory_invariants(trajectory_rows, profile)

    return SinglePathDecumulationResult(
        success=not depleted,
        depletion_age=depletion_age,
        ages=ages,
        trajectory=trajectory_rows,
        trad_bals=np.array(trad_bals, dtype=float),
        roth_bals=np.array(roth_bals, dtype=float),
        taxable_bals=np.array(taxable_bals, dtype=float),
        total_bals=np.array(total_bals, dtype=float),
        actual_conversions=np.array(actual_conversions, dtype=float),
        forced_rmds=np.array(forced_rmds, dtype=float),
        taxes_paid=np.array(taxes_paid, dtype=float),
        health_costs=np.array(health_costs, dtype=float),
        annual_spendings=np.array(annual_spendings, dtype=float),
        total_lifetime_taxes=float(np.sum(taxes_paid)),
        total_lifetime_health=float(np.sum(health_costs)),
        total_lifetime_rmd=float(np.sum(forced_rmds)),
        total_lifetime_income=float(np.sum(gross_incomes)),
        terminal_wealth=float(total_bals[-1]),
        portfolio_incomes=np.array(portfolio_incomes, dtype=float),
    )


def simulate_stochastic_decumulation_cone(
    trad_bal: float,
    roth_bal: float,
    cash_bal: float,
    taxable_basis_pct: float,
    base_spend: float,
    retirement_age: int,
    final_age: int,
    real_return: float,
    volatility: float,
    ss_benefit: float = 0.0,
    ss_benefit_start_age: int = 67,
    spouse_ss_benefit: float = 0.0,
    spouse_ss_start_age: int = 67,
    household_size: int = 1,
    state: str = "CO",
    filing_status: str = FILING_STATUS_SINGLE,
    per_person_market_premium: float = 0.0,
    spouse_age_diff: int = 0,
    younger_spouse_trad_share: float = 0.0,
    enable_sepp: bool = False,
    state_tax_rate: float = 0.0,
    spending_policy: str = "fixed",
    stocks_share: float = 0.60,
    bonds_share: float = 0.30,
    cash_share: float = 0.10,
    planned_conversions: Optional[Dict[int, float]] = None,
    planned_trad_withdrawals: Optional[Dict[int, float]] = None,
    age_spend_schedule: Optional[Dict[int, float]] = None,
    age_nontaxable_inflow_schedule: Optional[Dict[int, float]] = None,
    age_supplemental_income_schedule: Optional[Dict[int, float]] = None,
    runs: int = DEFAULT_MC_RUNS,
    start_year: int = 2026,
    prior_2yr_magi: Optional[float] = None,
    prior_1yr_magi: Optional[float] = None,
    birth_year: Optional[int] = None,
    spouse_birth_year: Optional[int] = None,
    legacy_tax_rate: float = DEFAULT_LEGACY_TAX_RATE,
    extend_senior_bonus: bool = False,
    primary_end_age: Optional[int] = None,
    spouse_end_age: Optional[int] = None,
    initial_primary_sepp: Optional[OwnerSeppSchedule] = None,
    initial_spouse_sepp: Optional[OwnerSeppSchedule] = None,
    initial_primary_rmd_base: Optional[float] = None,
    initial_younger_rmd_base: Optional[float] = None,
    initial_primary_emp_rmd_base: Optional[float] = None,
    initial_younger_emp_rmd_base: Optional[float] = None,
    inflation_rate: float = CALC_DEFAULT_INFLATION_RATE,
    seed: Optional[int] = DEFAULT_MC_SEED,
    swr_adjustment: float = CALC_DEFAULT_SWR_ADJUSTMENT,
    change_cap_upper: float = CALC_DEFAULT_CHANGE_CAP_UPPER,
    change_cap_lower: float = CALC_DEFAULT_CHANGE_CAP_LOWER,
    withdrawal_floor: float = CALC_DEFAULT_WITHDRAWAL_FLOOR,
    bond_real_return: float = DEFAULT_BOND_REAL_RETURN_PCT / 100.0,
    bond_volatility: float = DEFAULT_BOND_VOLATILITY_PCT / 100.0,
    cash_real_return: float = DEFAULT_CASH_REAL_RETURN_PCT / 100.0,
    cash_volatility: float = DEFAULT_CASH_VOLATILITY_PCT / 100.0,
    pension_income: float = 0.0,
    pension_start_age: Optional[int] = None,
    pension_end_age: Optional[int] = None,
    taxable_interest_yield_rate: Optional[float] = None,
    bond_nominal_yield_rate: Optional[float] = None,
    cash_nominal_yield_rate: Optional[float] = None,
    beneficiary_specs: Tuple[BeneficiaryAccountSpec, ...] = (),
    initial_ben_balances: Optional[Tuple[Tuple[int, float], ...]] = None,
    initial_ben_rmd_bases: Optional[Tuple[Tuple[int, float], ...]] = None,
    planned_ben_trad_withdrawals: Optional[Dict[int, float]] = None,
    det_ben_trad_start_bals: Optional[Dict[int, float]] = None,
    ss_pia_1: float = 0.0,
    ss_pia_2: float = 0.0,
    pension_1_has_cola: bool = False,
    pension_2_has_cola: bool = False,
    pension_anchor_age: Optional[int] = None,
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
    equity_dividend_yield_rate: float = 0.0,
    initial_roth_contrib_basis: Optional[float] = None,
    initial_unseasoned_conversions: Tuple[Tuple[int, float], ...] = (),
    initial_hsa_bal: float = 0.0,
    age_medical_spend_schedule: Optional[Dict[int, float]] = None,
    policy_surface: Optional[Stage1PolicySurface] = None,
    do_conversions: bool = True,
) -> StochasticDecumulationConeResult:
    """
    Executes headless Stage-2 correlated multi-account Monte Carlo decumulation with planned
    Roth conversions, statutory taxes/IRMAA/ACA, and Fixed vs. Dynamic Guardrails spending policies,
    returning structured percentile trajectories without generating static PNG charts.
    """
    val_swr_adj, val_cap_up, val_cap_down, val_floor = validate_guardrail_params(
        swr_adjustment,
        change_cap_upper,
        change_cap_lower,
        withdrawal_floor,
    )
    n_years = max(1, int(final_age) - int(retirement_age))
    n_runs = max(10, int(runs))
    norm_fs = normalize_filing_status(filing_status)

    s_w = max(0.0, float(stocks_share))
    b_w = max(0.0, float(bonds_share))
    c_w = max(0.0, float(cash_share))
    tot_w = s_w + b_w + c_w
    ben_init_sum = (
        sum(max(0.0, float(b)) for _, b in initial_ben_balances)
        if initial_ben_balances
        else sum(max(0.0, float(s.prior_year_end_bal)) for s in beneficiary_specs)
    )
    total_start_wealth = (
        max(0.0, float(trad_bal))
        + max(0.0, float(roth_bal))
        + max(0.0, float(initial_hsa_bal))
        + max(0.0, float(cash_bal))
        + ben_init_sum
    )
    if tot_w <= 0.0:
        if total_start_wealth > 0.0:
            raise InvalidInputError(
                "Funded stochastic decumulation requires positive sleeve weights (stocks_share + bonds_share + cash_share > 0)."
            )
        s_w, b_w, c_w = 0.0, 0.0, 1.0
    else:
        s_w, b_w, c_w = s_w / tot_w, b_w / tot_w, c_w / tot_w
    alloc = AccountAllocation(stocks=s_w, bonds=b_w, cash=c_w).normalized()

    min_r_dec = CALC_MIN_REAL_RETURN / 100.0
    max_r_dec = CALC_MAX_REAL_RETURN / 100.0
    min_v_dec = CALC_MIN_VOLATILITY / 100.0
    max_v_dec = CALC_MAX_VOLATILITY / 100.0

    bonds_cagr_cfg = max(min_r_dec, min(max_r_dec, float(bond_real_return)))
    bonds_vol_cfg = max(min_v_dec, min(max_v_dec, float(bond_volatility)))
    cash_cagr_cfg = max(min_r_dec, min(max_r_dec, float(cash_real_return)))
    cash_vol_cfg = max(min_v_dec, min(max_v_dec, float(cash_volatility)))

    rho_sb = float(DEFAULT_CORRELATION_MATRIX[0, 1])
    rho_sc = float(DEFAULT_CORRELATION_MATRIX[0, 2])
    rho_bc = float(DEFAULT_CORRELATION_MATRIX[1, 2])
    target_vol = max(0.0, float(volatility))
    fixed_var = (
        (b_w * bonds_vol_cfg) ** 2
        + (c_w * cash_vol_cfg) ** 2
        + 2.0 * b_w * c_w * rho_bc * bonds_vol_cfg * cash_vol_cfg
    )

    if s_w > 1e-6:
        bonds_cagr_eff = bonds_cagr_cfg
        cash_cagr_eff = cash_cagr_cfg
        stocks_cagr = max(
            -0.95,
            (float(real_return) - b_w * bonds_cagr_eff - c_w * cash_cagr_eff) / s_w,
        )
        if target_vol * target_vol > fixed_var:
            bonds_vol_eff = bonds_vol_cfg
            cash_vol_eff = cash_vol_cfg
            quad_a = s_w * s_w
            quad_b = 2.0 * s_w * (b_w * rho_sb * bonds_vol_eff + c_w * rho_sc * cash_vol_eff)
            quad_c = fixed_var - target_vol * target_vol
            disc = max(0.0, quad_b * quad_b - 4.0 * quad_a * quad_c)
            stocks_vol = max(0.0, (-quad_b + math.sqrt(disc)) / (2.0 * quad_a))
        else:
            stocks_vol = 0.0
            vol_scale = (target_vol / math.sqrt(fixed_var)) if fixed_var > 1e-12 else 0.0
            bonds_vol_eff = bonds_vol_cfg * vol_scale
            cash_vol_eff = cash_vol_cfg * vol_scale
    else:
        return_shift = float(real_return) - (b_w * bonds_cagr_cfg + c_w * cash_cagr_cfg)
        bonds_cagr_eff = max(-0.95, bonds_cagr_cfg + return_shift)
        cash_cagr_eff = max(-0.95, cash_cagr_cfg + return_shift)
        stocks_cagr = float(real_return)
        stocks_vol = 0.0
        if fixed_var > 1e-12:
            vol_scale = target_vol / math.sqrt(fixed_var)
            bonds_vol_eff = bonds_vol_cfg * vol_scale
            cash_vol_eff = cash_vol_cfg * vol_scale
        else:
            denom_bc = math.sqrt(b_w * b_w + c_w * c_w + 2.0 * b_w * c_w * rho_bc)
            unit_vol = (target_vol / denom_bc) if denom_bc > 1e-12 else target_vol
            bonds_vol_eff = unit_vol
            cash_vol_eff = unit_vol
    sleeve_rets = generate_correlated_sleeve_returns(
        n_runs=n_runs,
        n_years=n_years,
        stocks_cagr=stocks_cagr,
        stocks_vol=stocks_vol,
        bonds_cagr=bonds_cagr_eff,
        bonds_vol=bonds_vol_eff,
        cash_cagr=cash_cagr_eff,
        cash_vol=cash_vol_eff,
        seed=seed,
        portfolio_weights=(s_w, b_w, c_w),
        target_portfolio_cagr=float(real_return),
    )

    norm_policy = normalize_spending_policy(spending_policy)
    swr_adj = val_swr_adj if norm_policy == DecumulationKeys.SPENDING_POLICY_DYNAMIC else 0.0
    conv_map = (
        {int(a): float(v) for a, v in planned_conversions.items() if float(v) > 0.0}
        if planned_conversions
        else {}
    )
    trad_w_map = (
        {int(a): float(v) for a, v in planned_trad_withdrawals.items() if float(v) > 0.0}
        if planned_trad_withdrawals
        else None
    )
    eff_pen_start = int(retirement_age if pension_start_age is None else pension_start_age)
    eff_pen_end = int(final_age if pension_end_age is None else pension_end_age)
    roth_heir_factor = float(
        roth_inheritance_value_factor(float(real_return), float(legacy_tax_rate), years=10)
    )

    total_mat = np.zeros((n_runs, n_years + 1), dtype=float)
    after_tax_mat = np.zeros((n_runs, n_years + 1), dtype=float)
    spend_mat = np.zeros((n_runs, n_years), dtype=float)
    port_inc_mat = np.zeros((n_runs, n_years), dtype=float)
    success_flags: List[bool] = []

    eff_taxable_interest_yield_rate: Optional[float] = (
        resolve_taxable_interest_yield_rate(
            inflation_rate=inflation_rate,
            taxable_interest_yield_rate=taxable_interest_yield_rate,
            bonds_share=alloc.bonds,
            cash_share=alloc.cash,
            bond_real_return=bonds_cagr_cfg,
            cash_real_return=cash_cagr_cfg,
            bond_nominal_yield_rate=bond_nominal_yield_rate,
            cash_nominal_yield_rate=cash_nominal_yield_rate,
        )
        if (
            taxable_interest_yield_rate is not None
            or bond_nominal_yield_rate is not None
            or cash_nominal_yield_rate is not None
        )
        else None
    )

    for r_i in range(n_runs):
        path_res = simulate_single_path_decumulation(
            trad_bal_0=float(trad_bal),
            roth_bal_0=float(roth_bal),
            taxable_bal_0=float(cash_bal),
            trad_alloc=alloc,
            roth_alloc=alloc,
            taxable_alloc=alloc,
            sleeve_returns=sleeve_rets[r_i],
            planned_conversions=conv_map,
            planned_trad_withdrawals=trad_w_map,
            target_spend=max(0.0, float(base_spend)),
            retirement_age=int(retirement_age),
            final_age=int(final_age),
            ss_benefit=float(ss_benefit),
            ss_start_age=int(ss_benefit_start_age),
            pension_income=max(0.0, float(pension_income)),
            pension_start_age=eff_pen_start,
            pension_end_age=eff_pen_end,
            filing_status=norm_fs,
            state=str(state),
            state_tax_rate=float(state_tax_rate),
            market_premium=float(per_person_market_premium),
            avoid_medicaid=(float(per_person_market_premium) > 0.0),
            bond_yield_rate=bonds_cagr_cfg,
            cash_yield_rate=cash_cagr_cfg,
            initial_taxable_basis_pct=max(0.0, float(taxable_basis_pct) / 100.0),
            household_size=int(household_size),
            inflation_rate=float(inflation_rate),
            enable_sepp=bool(enable_sepp),
            spouse_age_diff=int(spouse_age_diff),
            younger_spouse_trad_share=float(younger_spouse_trad_share),
            spouse_ss_benefit=float(spouse_ss_benefit),
            spouse_ss_start_age=int(spouse_ss_start_age),
            swr_adjustment=swr_adj,
            change_cap_upper=val_cap_up,
            change_cap_lower=val_cap_down,
            withdrawal_floor=val_floor,
            age_spend_schedule=age_spend_schedule,
            age_nontaxable_inflow_schedule=age_nontaxable_inflow_schedule,
            age_supplemental_income_schedule=age_supplemental_income_schedule,
            current_year=int(start_year),
            prior_2yr_magi=prior_2yr_magi,
            prior_1yr_magi=prior_1yr_magi,
            birth_year=birth_year,
            spouse_birth_year=spouse_birth_year,
            legacy_tax_rate=legacy_tax_rate,
            extend_senior_bonus=extend_senior_bonus,
            primary_end_age=primary_end_age,
            spouse_end_age=spouse_end_age,
            initial_primary_sepp=initial_primary_sepp,
            initial_spouse_sepp=initial_spouse_sepp,
            initial_primary_rmd_base=initial_primary_rmd_base,
            initial_younger_rmd_base=initial_younger_rmd_base,
            initial_primary_emp_rmd_base=initial_primary_emp_rmd_base,
            initial_younger_emp_rmd_base=initial_younger_emp_rmd_base,
            taxable_interest_yield_rate=eff_taxable_interest_yield_rate,
            beneficiary_specs=beneficiary_specs,
            initial_ben_balances=initial_ben_balances,
            initial_ben_rmd_bases=initial_ben_rmd_bases,
            planned_ben_trad_withdrawals=planned_ben_trad_withdrawals,
            det_ben_trad_start_bals=det_ben_trad_start_bals,
            ss_pia_1=float(ss_pia_1),
            ss_pia_2=float(ss_pia_2),
            pension_1_has_cola=bool(pension_1_has_cola),
            pension_2_has_cola=bool(pension_2_has_cola),
            pension_anchor_age=(int(retirement_age) if pension_anchor_age is None else int(pension_anchor_age)),
            age_qcd_schedule=age_qcd_schedule,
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
            primary_is_person_2=primary_is_person_2,
            local_tax_rate=local_tax_rate,
            flat_state_tax_rate_override=flat_state_tax_rate_override,
            future_state=future_state,
            future_state_year=future_state_year,
            schedule_a=schedule_a,
            schedule_a_by_year=schedule_a_by_year,
            extend_salt_cap=extend_salt_cap,
            asset_location_mode=asset_location_mode,
            bond_nominal_yield_rate=bond_nominal_yield_rate,
            cash_nominal_yield_rate=cash_nominal_yield_rate,
            equity_dividend_yield_rate=equity_dividend_yield_rate,
            initial_roth_contrib_basis=initial_roth_contrib_basis,
            initial_unseasoned_conversions=initial_unseasoned_conversions,
            initial_hsa_bal=initial_hsa_bal,
            age_medical_spend_schedule=age_medical_spend_schedule,
            policy_surface=policy_surface,
            do_conversions=do_conversions,
        )
        total_mat[r_i, :] = np.maximum(path_res.total_bals, 0.0)
        ben_t_series = np.array(
            [
                (path_res.trajectory[0].start_ben_trad_bal if path_res.trajectory else 0.0),
                *[row.ben_trad_bal for row in path_res.trajectory],
            ],
            dtype=float,
        )
        ben_r_series = np.array(
            [
                (path_res.trajectory[0].start_ben_roth_bal if path_res.trajectory else 0.0),
                *[row.ben_roth_bal for row in path_res.trajectory],
            ],
            dtype=float,
        )
        after_tax_mat[r_i, :] = np.maximum(
            terminal_after_tax_value(
                np.asarray(path_res.trad_bals, dtype=float) + ben_t_series,
                np.asarray(path_res.roth_bals, dtype=float) + ben_r_series,
                np.asarray(path_res.taxable_bals, dtype=float),
                float(legacy_tax_rate),
                roth_heir_factor,
                filing_status=filing_status,
            ),
            0.0,
        )
        spend_row = np.maximum(path_res.annual_spendings, 0.0)
        spend_mat[r_i, :] = spend_row
        if path_res.portfolio_incomes is not None:
            raw_port_inc = path_res.portfolio_incomes
        else:
            raw_port_inc = np.array(
                [row.portfolio_spending_funded for row in path_res.trajectory],
                dtype=float,
            )
        if np.any(raw_port_inc < -1e-9) or np.any(raw_port_inc > spend_row + 1e-6):
            raise RuntimeError(
                "Portfolio-funded spending invariant violated: expected 0.0 <= portfolio_income <= actual_spend."
            )
        port_inc_mat[r_i, :] = np.minimum(spend_row, np.maximum(raw_port_inc, 0.0))
        success_flags.append(bool(path_res.success))

    def _round_nonneg_list(arr: np.ndarray) -> List[float]:
        out_list: List[float] = []
        for raw_v in arr:
            rv = round(max(0.0, float(raw_v)), 2)
            out_list.append(0.0 if rv == 0.0 else rv)
        return out_list

    spending_years = [int(start_year) + y for y in range(n_years)]
    clean_base_spend = max(0.0, float(base_spend))
    norm_spend_sched = normalize_age_schedule(age_spend_schedule, "Age spending schedule")
    spending_floor_series: Optional[List[float]] = None
    if norm_policy == DecumulationKeys.SPENDING_POLICY_DYNAMIC and val_floor > 0.0 and clean_base_spend > 0.0:
        floor_dollars = clean_base_spend * (float(val_floor) / 100.0)
        if floor_dollars > 0.0:
            spending_floor_series = [
                round(
                    float(
                        resolve_guardrail_year_spend(
                            floor_dollars,
                            clean_base_spend,
                            resolve_age_spend(int(retirement_age) + y, clean_base_spend, norm_spend_sched),
                        )
                    ),
                    2,
                )
                for y in range(n_years)
            ]

    surv_pct = round(float(np.mean(success_flags)) * 100.0, 1)
    fail_cnt, tot_runs, fail_min, fail_max, fail_paths = extract_cone_failure_overlay(
        total_mat,
        ~np.asarray(success_flags, dtype=bool),
    )
    return StochasticDecumulationConeResult(
        spending_policy=norm_policy,
        years=[int(start_year) + y for y in range(n_years + 1)],
        p10=_round_nonneg_list(np.percentile(total_mat, 10, axis=0)),
        p25=_round_nonneg_list(np.percentile(total_mat, 25, axis=0)),
        p50=_round_nonneg_list(np.percentile(total_mat, 50, axis=0)),
        p75=_round_nonneg_list(np.percentile(total_mat, 75, axis=0)),
        p90=_round_nonneg_list(np.percentile(total_mat, 90, axis=0)),
        after_tax_p50=_round_nonneg_list(np.percentile(after_tax_mat, 50, axis=0)),
        spending_years=spending_years,
        spending_min=_round_nonneg_list(np.min(spend_mat, axis=0)),
        spending_p10=_round_nonneg_list(np.percentile(spend_mat, 10, axis=0)),
        spending_p25=_round_nonneg_list(np.percentile(spend_mat, 25, axis=0)),
        spending_p50=_round_nonneg_list(np.percentile(spend_mat, 50, axis=0)),
        spending_p75=_round_nonneg_list(np.percentile(spend_mat, 75, axis=0)),
        spending_p90=_round_nonneg_list(np.percentile(spend_mat, 90, axis=0)),
        spending_max=_round_nonneg_list(np.max(spend_mat, axis=0)),
        portfolio_income_min=_round_nonneg_list(np.min(port_inc_mat, axis=0)),
        portfolio_income_p10=_round_nonneg_list(np.percentile(port_inc_mat, 10, axis=0)),
        portfolio_income_p25=_round_nonneg_list(np.percentile(port_inc_mat, 25, axis=0)),
        portfolio_income_p50=_round_nonneg_list(np.percentile(port_inc_mat, 50, axis=0)),
        portfolio_income_p75=_round_nonneg_list(np.percentile(port_inc_mat, 75, axis=0)),
        portfolio_income_p90=_round_nonneg_list(np.percentile(port_inc_mat, 90, axis=0)),
        portfolio_income_max=_round_nonneg_list(np.max(port_inc_mat, axis=0)),
        spending_floor_series=spending_floor_series,
        survival_rate_pct=surv_pct,
        depletion_probability_pct=round(100.0 - surv_pct, 1),
        median_terminal_wealth=round(max(0.0, float(np.percentile(total_mat[:, -1], 50))), 2),
        failure_count=fail_cnt,
        total_runs=tot_runs,
        failure_min=fail_min,
        failure_max=fail_max,
        failure_paths=fail_paths,
    )
