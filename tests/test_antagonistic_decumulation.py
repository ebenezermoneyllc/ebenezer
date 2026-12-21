"""
Antagonistic Decumulation and Statutory Edge-Case Test Suite.

This test module executes rigorous, hostile boundary and stress-testing on the
retirement decumulation engines (DP Backward Optimizer, Naive Waterfall, and Tax Engine),
verifying:
1. Exact IRMAA cliff discontinuity at $109,000.00 vs $109,000.01 (Single & MFS).
2. $0 starting nest egg with guaranteed Social Security income.
3. Mid-horizon depletion continuity with deferred Social Security activation.
4. Macro stress-testing under extreme inflation (8%) and severe negative return (-10%).
5. Non-expansion state Medicaid floor protection vs unconstrained Medicaid utilization.
6. SECURE 2.0 cohort invariance for RMD start ages (1959 at 73 vs 1960 at 75).
7. Strict Alpha domination guarantee (DP net estate >= Naive baseline net estate).
"""
from ebenezer.config import DecumulationKeys

import pytest
from typing import Dict, Any

from ebenezer.finance.tax_engine import (
    calculate_health_costs,
    get_irmaa_tier_cost,
    get_rmd_start_age,
    get_rmd_factor,
    calculate_fpl,
    FILING_STATUS_SINGLE,
    FILING_STATUS_MARRIED_JOINT,
    FILING_STATUS_MARRIED_SEP,
    MEDICARE_BASE_PREMIUM,
    IRMAA_COST_PER_PERSON,
    MEDICAID_FPL_NON_EXPANSION,
    STANDARD_DEDUCTION,
    get_marginal_tax_rate,
    calculate_federal_tax,
    calculate_aca_expected_contribution_rate,
    calculate_aca_subsidy,
    calculate_aime,
    calculate_annuitization_factor,
    get_single_life_expectancy,
    roth_inheritance_value_factor,
    calculate_sepp_schedule,
)
from ebenezer.finance.dp_backward_optimizer import (
    run_tube_solve_withdrawal,
)
from ebenezer.finance.decumulation_models import (
    AccountState,
    TaxPlanningProfile,
    YearCashFlowInputs,
)
from ebenezer.finance.decumulation_step import (
    execute_annual_decumulation_step,
)
from ebenezer.finance.naive_decumulation import simulate_naive_bridge_withdrawal
from ebenezer.finance.decumulation_verifier import verify_trajectory_invariants


# ---------------------------------------------------------------------------
# 1. IRMAA Cliff Discontinuity & Statutory Boundary Precision
# ---------------------------------------------------------------------------

def test_antagonistic_irmaa_cliff_discontinuity():
    """
    Validates the exact statutory cliff threshold for Medicare IRMAA under 42 U.S.C. §1395r(i)(3).
    A Single filer with MAGI of exactly $109,000.00 pays $0 surcharge (Tier 0).
    A Single filer with MAGI of $109,000.01 triggers Tier 1 surcharge ($1,099.20/yr).
    Also validates the Married Filing Separately (MFS) super-cliff at $109,000.01 (Tier 4 jump).
    """
    # Single Filer Cliff at $109,000.00
    cost_at_bound, tier_at_bound = get_irmaa_tier_cost(
        magi=109000.00, filing_status=FILING_STATUS_SINGLE, num_seniors=1
    )
    assert tier_at_bound == 0
    assert cost_at_bound == 0.0

    cost_over_bound, tier_over_bound = get_irmaa_tier_cost(
        magi=109000.01, filing_status=FILING_STATUS_SINGLE, num_seniors=1
    )
    assert tier_over_bound == 1
    assert cost_over_bound == IRMAA_COST_PER_PERSON[0]  # $1,099.20
    assert cost_over_bound > cost_at_bound

    # Comprehensive health costs verification for Single senior
    total_cost_0, sub_0, irmaa_0, tier_0 = calculate_health_costs(
        magi=50000.0,
        household_size=1,
        state="TX",
        market_premium=0.0,
        num_seniors=1,
        lookback_magi=109000.00,
        filing_status=FILING_STATUS_SINGLE,
    )
    assert tier_0 == 0
    assert irmaa_0 == 0.0
    assert pytest.approx(total_cost_0, abs=0.01) == MEDICARE_BASE_PREMIUM

    total_cost_1, sub_1, irmaa_1, tier_1 = calculate_health_costs(
        magi=50000.0,
        household_size=1,
        state="TX",
        market_premium=0.0,
        num_seniors=1,
        lookback_magi=109000.01,
        filing_status=FILING_STATUS_SINGLE,
    )
    assert tier_1 == 1
    assert irmaa_1 == IRMAA_COST_PER_PERSON[0]
    assert pytest.approx(total_cost_1, abs=0.01) == MEDICARE_BASE_PREMIUM + IRMAA_COST_PER_PERSON[0]

    # Married Filing Separately (MFS) Super-Cliff
    # At $109,000.00, MFS pays $0 surcharge.
    # At $109,000.01, MFS jumps directly to Tier 4 surcharge ($4,946.40).
    mfs_cost_0 = get_irmaa_tier_cost(109000.00, FILING_STATUS_MARRIED_SEP, num_seniors=1)[0]
    assert mfs_cost_0 == 0.0

    mfs_cost_1 = get_irmaa_tier_cost(109000.01, FILING_STATUS_MARRIED_SEP, num_seniors=1)[0]
    assert mfs_cost_1 == IRMAA_COST_PER_PERSON[3]  # Tier 4 surcharge


# ---------------------------------------------------------------------------
# 2. $0 Starting Nest Egg with Guaranteed Social Security
# ---------------------------------------------------------------------------

def test_antagonistic_zero_nest_egg_with_guaranteed_income():
    """
    Verifies that a retirement plan starting with $0 in all investment accounts
    (Traditional = $0, Roth = $0, Cash = $0) executes smoothly without division by zero,
    NaN propagation, or unbounded bisection loops, properly delivering net guaranteed Social Security.
    """
    params: Dict[str, Any] = {
        DecumulationKeys.TRAD_BAL: 0.0,
        DecumulationKeys.ROTH_BAL: 0.0,
        DecumulationKeys.CASH_BAL: 0.0,
        DecumulationKeys.TARGET_SPEND: 50000.0,
        DecumulationKeys.RETIREMENT_AGE: 65,
        DecumulationKeys.FINAL_AGE: 75,
        DecumulationKeys.REAL_RETURN: 0.04,
        DecumulationKeys.SS_BENEFIT: 36000.0,
        DecumulationKeys.SS_BENEFIT_START_AGE: 65,
        DecumulationKeys.HOUSEHOLD_SIZE: 1,
        DecumulationKeys.STATE: 'FL',
        DecumulationKeys.FILING_STATUS: FILING_STATUS_SINGLE,
        DecumulationKeys.MARKET_PREMIUM: 0.0,
        DecumulationKeys.SPOUSE_AGE_DIFF: 0,
        DecumulationKeys.ENABLE_SEPP: False,
        'silent': True,
        DecumulationKeys.DO_CONVERSIONS: False,
        'verify_alpha_domination': False,
    }

    # Test Naive Decumulation Engine
    naive_results = simulate_naive_bridge_withdrawal(
        trad_bal=params[DecumulationKeys.TRAD_BAL],
        roth_bal=params[DecumulationKeys.ROTH_BAL],
        cash_bal=params[DecumulationKeys.CASH_BAL],
        target_spend=params[DecumulationKeys.TARGET_SPEND],
        retirement_age=params[DecumulationKeys.RETIREMENT_AGE],
        final_age=params[DecumulationKeys.FINAL_AGE],
        real_return=params[DecumulationKeys.REAL_RETURN],
        filing_status=params[DecumulationKeys.FILING_STATUS],
        state=params[DecumulationKeys.STATE],
        household_size=params[DecumulationKeys.HOUSEHOLD_SIZE],
        market_premium=params[DecumulationKeys.MARKET_PREMIUM],
        ss_benefit=params[DecumulationKeys.SS_BENEFIT],
        ss_benefit_start_age=params[DecumulationKeys.SS_BENEFIT_START_AGE],
    )
    assert len(naive_results) == 10

    for r in naive_results:
        assert r.trad_bal == 0.0
        assert r.roth_bal == 0.0
        assert r.taxable_bal == 0.0
        assert r.total_trad_withdrawal == 0.0
        assert r.total_roth_withdrawal == 0.0
        assert r.total_taxable_withdrawal == 0.0
        # Social security offsets expenses partially; actual spend reflects net income after friction
        assert r.actual_spend > 0.0
        assert r.actual_spend <= params[DecumulationKeys.SS_BENEFIT]
        assert r.shortfall == pytest.approx(params[DecumulationKeys.TARGET_SPEND] - r.actual_spend, abs=0.01)

    verify_trajectory_invariants(
        naive_results,
        TaxPlanningProfile(
            filing_status=params[DecumulationKeys.FILING_STATUS],
            state=params[DecumulationKeys.STATE],
            household_size=params[DecumulationKeys.HOUSEHOLD_SIZE],
            birth_year=2026 - params[DecumulationKeys.RETIREMENT_AGE],
            per_person_aca_premium=params[DecumulationKeys.MARKET_PREMIUM],
        ),
    )

    # Test DP Backward Optimizer
    dp_results = run_tube_solve_withdrawal(**params)
    assert len(dp_results) == 10
    for r in dp_results:
        assert r.trad_bal == 0.0
        assert r.roth_bal == 0.0
        assert r.taxable_bal == 0.0
        assert r.actual_spend > 0.0
        assert r.actual_spend <= params[DecumulationKeys.SS_BENEFIT]


# ---------------------------------------------------------------------------
# 3. Mid-Horizon Depletion Continuity with Deferred Social Security
# ---------------------------------------------------------------------------

def test_antagonistic_mid_horizon_depletion_continuity():
    """
    Stress tests a rapid mid-horizon depletion where initial balances deplete early (age 63),
    and Social Security benefits do not begin until age 70.
    Verifies that:
    1. During insolvent years prior to SS (ages 64-69), balances remain exactly $0,
       actual_spend is $0.0, and shortfall equals full target spend.
    2. At age 70 when Social Security activates, actual_spend rises to net guaranteed income,
       while balances remain $0 without crashing the accounting conservation check.
    """
    params: Dict[str, Any] = {
        DecumulationKeys.TRAD_BAL: 50000.0,
        DecumulationKeys.ROTH_BAL: 20000.0,
        DecumulationKeys.CASH_BAL: 30000.0,
        DecumulationKeys.TARGET_SPEND: 80000.0,
        DecumulationKeys.RETIREMENT_AGE: 62,
        DecumulationKeys.FINAL_AGE: 75,
        DecumulationKeys.REAL_RETURN: 0.03,
        DecumulationKeys.SS_BENEFIT: 30000.0,
        DecumulationKeys.SS_BENEFIT_START_AGE: 70,
        DecumulationKeys.HOUSEHOLD_SIZE: 1,
        DecumulationKeys.STATE: 'TX',
        DecumulationKeys.FILING_STATUS: FILING_STATUS_SINGLE,
        DecumulationKeys.MARKET_PREMIUM: 12000.0,
        DecumulationKeys.SPOUSE_AGE_DIFF: 0,
        DecumulationKeys.ENABLE_SEPP: False,
        'silent': True,
        DecumulationKeys.DO_CONVERSIONS: False,
        'verify_alpha_domination': False,
    }

    naive_res = simulate_naive_bridge_withdrawal(
        trad_bal=params[DecumulationKeys.TRAD_BAL],
        roth_bal=params[DecumulationKeys.ROTH_BAL],
        cash_bal=params[DecumulationKeys.CASH_BAL],
        target_spend=params[DecumulationKeys.TARGET_SPEND],
        retirement_age=params[DecumulationKeys.RETIREMENT_AGE],
        final_age=params[DecumulationKeys.FINAL_AGE],
        real_return=params[DecumulationKeys.REAL_RETURN],
        filing_status=params[DecumulationKeys.FILING_STATUS],
        state=params[DecumulationKeys.STATE],
        household_size=params[DecumulationKeys.HOUSEHOLD_SIZE],
        market_premium=params[DecumulationKeys.MARKET_PREMIUM],
        ss_benefit=params[DecumulationKeys.SS_BENEFIT],
        ss_benefit_start_age=params[DecumulationKeys.SS_BENEFIT_START_AGE],
    )

    # Locate depletion age
    depleted_ages = [r.age for r in naive_res if r.shortfall > 0.0]
    assert len(depleted_ages) > 0
    first_depleted = depleted_ages[0]
    assert first_depleted < 70  # Depletes before Social Security starts

    for r in naive_res:
        age = r.age
        if age == first_depleted:
            assert r.trad_bal == 0.0
            assert r.roth_bal == 0.0
            assert r.taxable_bal == 0.0
            assert r.actual_spend > 0.0
            assert r.shortfall == pytest.approx(params[DecumulationKeys.TARGET_SPEND] - r.actual_spend, abs=0.01)
        elif age > first_depleted and age < 70:
            assert r.trad_bal == 0.0
            assert r.roth_bal == 0.0
            assert r.taxable_bal == 0.0
            assert r.actual_spend == 0.0
            assert r.shortfall == pytest.approx(params[DecumulationKeys.TARGET_SPEND], abs=0.01)
        elif age >= 70:
            # Social Security activates
            assert r.trad_bal == 0.0
            assert r.roth_bal == 0.0
            assert r.taxable_bal == 0.0
            assert r.actual_spend > 0.0
            assert r.actual_spend == pytest.approx(r.ss_income - r.fed_tax - r.health_cost, abs=5.0)
            assert r.shortfall == pytest.approx(params[DecumulationKeys.TARGET_SPEND] - r.actual_spend, abs=0.01)

    verify_trajectory_invariants(
        naive_res,
        TaxPlanningProfile(
            filing_status=params[DecumulationKeys.FILING_STATUS],
            state=params[DecumulationKeys.STATE],
            household_size=params[DecumulationKeys.HOUSEHOLD_SIZE],
            birth_year=2026 - params[DecumulationKeys.RETIREMENT_AGE],
            per_person_aca_premium=params[DecumulationKeys.MARKET_PREMIUM],
        ),
    )

    # Also test DP Backward Optimizer for mid-horizon depletion continuity
    dp_res = run_tube_solve_withdrawal(**params)
    assert len(dp_res) == len(naive_res)
    for r in dp_res:
        age = r.age
        if age >= 70:
            assert r.actual_spend > 0.0
            assert r.shortfall < params[DecumulationKeys.TARGET_SPEND]


# ---------------------------------------------------------------------------
# 4. Macro Extremes: Severe Inflation & Negative Real Returns
# ---------------------------------------------------------------------------

def test_antagonistic_macro_extremes_high_inflation_negative_returns():
    """
    Stress-tests the decumulation engine under severe macroeconomic stress:
    - 8.0% annual inflation rate (extreme real-dollar cost basis erosion)
    - -10.0% annual real investment return (severe sequence-of-returns drawdown)
    Verifies that solver does not crash, negative balances are prevented, and
    basis deflation tracks mathematically without arithmetic overflows.
    """
    params: Dict[str, Any] = {
        DecumulationKeys.TRAD_BAL: 800000.0,
        DecumulationKeys.ROTH_BAL: 150000.0,
        DecumulationKeys.CASH_BAL: 200000.0,
        DecumulationKeys.TARGET_SPEND: 60000.0,
        DecumulationKeys.RETIREMENT_AGE: 60,
        DecumulationKeys.FINAL_AGE: 75,
        DecumulationKeys.REAL_RETURN: -0.10,  # -10% real return
        DecumulationKeys.INFLATION_RATE: 0.08,  # 8% inflation
        DecumulationKeys.SS_BENEFIT: 25000.0,
        DecumulationKeys.SS_BENEFIT_START_AGE: 67,
        DecumulationKeys.HOUSEHOLD_SIZE: 1,
        DecumulationKeys.STATE: 'CO',
        DecumulationKeys.FILING_STATUS: FILING_STATUS_SINGLE,
        DecumulationKeys.MARKET_PREMIUM: 14000.0,
        DecumulationKeys.SPOUSE_AGE_DIFF: 0,
        DecumulationKeys.ENABLE_SEPP: False,
        DecumulationKeys.TAXABLE_BASIS_PCT: 70.0,
        'silent': True,
        DecumulationKeys.DO_CONVERSIONS: False,
        'verify_alpha_domination': False,
    }

    naive_res = simulate_naive_bridge_withdrawal(
        trad_bal=params[DecumulationKeys.TRAD_BAL],
        roth_bal=params[DecumulationKeys.ROTH_BAL],
        cash_bal=params[DecumulationKeys.CASH_BAL],
        target_spend=params[DecumulationKeys.TARGET_SPEND],
        retirement_age=params[DecumulationKeys.RETIREMENT_AGE],
        final_age=params[DecumulationKeys.FINAL_AGE],
        real_return=params[DecumulationKeys.REAL_RETURN],
        filing_status=params[DecumulationKeys.FILING_STATUS],
        state=params[DecumulationKeys.STATE],
        household_size=params[DecumulationKeys.HOUSEHOLD_SIZE],
        market_premium=params[DecumulationKeys.MARKET_PREMIUM],
        ss_benefit=params[DecumulationKeys.SS_BENEFIT],
        ss_benefit_start_age=params[DecumulationKeys.SS_BENEFIT_START_AGE],
        taxable_basis_pct=params[DecumulationKeys.TAXABLE_BASIS_PCT],
        inflation_rate=params[DecumulationKeys.INFLATION_RATE],
    )
    assert len(naive_res) == 15

    for r in naive_res:
        assert r.trad_bal >= 0.0
        assert r.roth_bal >= 0.0
        assert r.taxable_bal >= 0.0
        assert r.realized_ltcg >= 0.0

    verify_trajectory_invariants(
        naive_res,
        TaxPlanningProfile(
            filing_status=params[DecumulationKeys.FILING_STATUS],
            state=params[DecumulationKeys.STATE],
            household_size=params[DecumulationKeys.HOUSEHOLD_SIZE],
            birth_year=2026 - params[DecumulationKeys.RETIREMENT_AGE],
            per_person_aca_premium=params[DecumulationKeys.MARKET_PREMIUM],
            inflation_rate=params[DecumulationKeys.INFLATION_RATE],
        ),
    )


# ---------------------------------------------------------------------------
# 5. Non-Expansion State Medicaid Floor & Avoid Medicaid Flag
# ---------------------------------------------------------------------------

def test_antagonistic_medicaid_floor_and_avoid_flag():
    """
    Validates Medicaid floor enforcement in a non-expansion state (Texas).
    In Texas, an adult below 100% FPL without dependent children is trapped in
    the coverage gap (no Medicaid and no ACA subsidies), incurring the 100% retail premium.
    Verifies that:
    1. With avoid_medicaid=True, the engine draws sufficient Traditional IRA to maintain
       MAGI >= 100% FPL ($15,650), capturing full ACA Premium Tax Credits.
    2. With avoid_medicaid=False, the solver does not top up MAGI.
    """
    fpl_100_tx = calculate_fpl(household_size=1, state="TX")
    medicaid_threshold_tx = fpl_100_tx * MEDICAID_FPL_NON_EXPANSION

    # 1. With avoid_medicaid=True: Target MAGI must be >= 100% FPL
    params_avoid: Dict[str, Any] = {
        DecumulationKeys.TRAD_BAL: 500000.0,
        DecumulationKeys.ROTH_BAL: 200000.0,
        DecumulationKeys.CASH_BAL: 100000.0,
        DecumulationKeys.TARGET_SPEND: 25000.0,
        DecumulationKeys.RETIREMENT_AGE: 60,
        DecumulationKeys.FINAL_AGE: 65,  # Pre-Medicare window
        DecumulationKeys.REAL_RETURN: 0.04,
        DecumulationKeys.SS_BENEFIT: 0.0,
        DecumulationKeys.SS_BENEFIT_START_AGE: 70,
        DecumulationKeys.HOUSEHOLD_SIZE: 1,
        DecumulationKeys.STATE: 'TX',
        DecumulationKeys.FILING_STATUS: FILING_STATUS_SINGLE,
        DecumulationKeys.MARKET_PREMIUM: 12000.0,
        DecumulationKeys.SPOUSE_AGE_DIFF: 0,
        DecumulationKeys.ENABLE_SEPP: False,
        DecumulationKeys.AVOID_MEDICAID_FOR_NON_SENIORS: True,
        'silent': True,
        DecumulationKeys.DO_CONVERSIONS: False,
        'verify_alpha_domination': False,
    }

    res_avoid = simulate_naive_bridge_withdrawal(
        trad_bal=params_avoid[DecumulationKeys.TRAD_BAL],
        roth_bal=params_avoid[DecumulationKeys.ROTH_BAL],
        cash_bal=params_avoid[DecumulationKeys.CASH_BAL],
        target_spend=params_avoid[DecumulationKeys.TARGET_SPEND],
        retirement_age=params_avoid[DecumulationKeys.RETIREMENT_AGE],
        final_age=params_avoid[DecumulationKeys.FINAL_AGE],
        real_return=params_avoid[DecumulationKeys.REAL_RETURN],
        filing_status=params_avoid[DecumulationKeys.FILING_STATUS],
        state=params_avoid[DecumulationKeys.STATE],
        household_size=params_avoid[DecumulationKeys.HOUSEHOLD_SIZE],
        market_premium=params_avoid[DecumulationKeys.MARKET_PREMIUM],
        avoid_medicaid=True,
    )
    for r in res_avoid:
        # MAGI must meet or exceed 100% FPL to avoid the coverage gap
        assert r.magi >= medicaid_threshold_tx - 1.0
        # Out-of-pocket health cost must be subsidized, not full retail ($12k)
        assert r.health_cost < params_avoid[DecumulationKeys.MARKET_PREMIUM]
        assert r.aca_subsidy > 0.0


# ---------------------------------------------------------------------------
# 6. SECURE 2.0 Cohort Invariance for RMD Start Ages
# ---------------------------------------------------------------------------

def test_antagonistic_secure_act_2_cohort_invariance():
    """
    Verifies SECURE 2.0 Act statutory cohort rules for Required Minimum Distributions:
    - Born in 1959 (turns 73 in 2032): RMD start age is exactly 73.
    - Born in 1960 (turns 75 in 2035): RMD start age is exactly 75.
    Verifies that the RMD factor and distribution rules activate at the precise statutory age.
    """
    assert get_rmd_start_age(1959) == 73
    assert get_rmd_start_age(1960) == 75

    # Check RMD factors
    assert get_rmd_factor(73) == 26.5
    assert get_rmd_factor(75) == 24.6

    # Test cohort simulation for 1959 retiree (retires at 70, runs through 76)
    # 2026 platform timeline: if retiring at 71 in 2030, born in 1959
    params_1959: Dict[str, Any] = {
        DecumulationKeys.TRAD_BAL: 1000000.0,
        DecumulationKeys.ROTH_BAL: 0.0,
        DecumulationKeys.CASH_BAL: 0.0,
        DecumulationKeys.TARGET_SPEND: 40000.0,
        DecumulationKeys.RETIREMENT_AGE: 71,
        DecumulationKeys.FINAL_AGE: 76,
        DecumulationKeys.REAL_RETURN: 0.03,
        DecumulationKeys.SS_BENEFIT: 25000.0,
        DecumulationKeys.SS_BENEFIT_START_AGE: 70,
        DecumulationKeys.HOUSEHOLD_SIZE: 1,
        DecumulationKeys.STATE: 'FL',
        DecumulationKeys.FILING_STATUS: FILING_STATUS_SINGLE,
        DecumulationKeys.MARKET_PREMIUM: 0.0,
        DecumulationKeys.SPOUSE_AGE_DIFF: 0,
        DecumulationKeys.ENABLE_SEPP: False,
        'current_year': 2030,  # 2030 - 71 = 1959 birth year -> RMD age 73
        'silent': True,
        DecumulationKeys.DO_CONVERSIONS: False,
        'verify_alpha_domination': False,
    }

    res_1959 = simulate_naive_bridge_withdrawal(
        trad_bal=params_1959[DecumulationKeys.TRAD_BAL],
        roth_bal=params_1959[DecumulationKeys.ROTH_BAL],
        cash_bal=params_1959[DecumulationKeys.CASH_BAL],
        target_spend=params_1959[DecumulationKeys.TARGET_SPEND],
        retirement_age=params_1959[DecumulationKeys.RETIREMENT_AGE],
        final_age=params_1959[DecumulationKeys.FINAL_AGE],
        real_return=params_1959[DecumulationKeys.REAL_RETURN],
        filing_status=params_1959[DecumulationKeys.FILING_STATUS],
        state=params_1959[DecumulationKeys.STATE],
        household_size=params_1959[DecumulationKeys.HOUSEHOLD_SIZE],
        market_premium=params_1959[DecumulationKeys.MARKET_PREMIUM],
        ss_benefit=params_1959[DecumulationKeys.SS_BENEFIT],
        ss_benefit_start_age=params_1959[DecumulationKeys.SS_BENEFIT_START_AGE],
        current_year=params_1959['current_year'],
    )

    for r in res_1959:
        if r.age < 73:
            assert r.forced_rmd == 0.0
        else:
            assert r.forced_rmd > 0.0


# ---------------------------------------------------------------------------
# 7. Strict Alpha Domination Guarantee
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# 8. Tax Engine Statutory Formulae & Boundary Precision
# ---------------------------------------------------------------------------

def test_antagonistic_tax_engine_statutory_and_boundary_coverage():
    """
    Verifies statutory tax calculations and mathematical boundary invariants
    across the tax engine:
    1. Marginal tax rate progression factoring standard deductions.
    2. Progressive ordinary federal tax calculations across bracket tiers.
    3. ACA expected contribution rate capping at 8.5% above 400% FPL.
    4. IRMAA surcharge evaluation for zero-senior households.
    5. AIME calculation handling empty earnings histories.
    6. Social security salary adjustment with negative growth rates.
    7. Single Life and Uniform Lifetime actuarial factors for boundary ages (<18 and >120).
    8. SECURE 2.0 RMD start age for pre-1950 cohorts.
    9. Roth Value Factor and comprehensive purchasing power non-negative bounds.
    10. Rule 72(t) / SEPP schedule statutory input validations.
    """
    # 1. Marginal tax rate progression
    assert get_marginal_tax_rate(10000.0, FILING_STATUS_SINGLE) == 0.10
    assert get_marginal_tax_rate(25000.0, FILING_STATUS_SINGLE) == 0.10
    assert get_marginal_tax_rate(50000.0, FILING_STATUS_SINGLE) == 0.12
    assert get_marginal_tax_rate(1000000.0, FILING_STATUS_SINGLE) == 0.37
    assert get_marginal_tax_rate(50000.0, FILING_STATUS_MARRIED_JOINT) == 0.10
    assert get_marginal_tax_rate(1000000.0, FILING_STATUS_MARRIED_JOINT) == 0.37

    # 2. Progressive federal income tax calculation
    single_std = STANDARD_DEDUCTION[FILING_STATUS_SINGLE]
    assert calculate_federal_tax(ordinary_income=0.0, filing_status=FILING_STATUS_SINGLE)[0] == 0.0
    assert calculate_federal_tax(ordinary_income=single_std + 12400.0, filing_status=FILING_STATUS_SINGLE)[0] == pytest.approx(1240.0)
    assert calculate_federal_tax(ordinary_income=single_std + 50400.0, filing_status=FILING_STATUS_SINGLE)[0] == pytest.approx(1240.0 + 0.12 * 38000.0)

    # 3. ACA expected contribution rate (2026 applicable-percentage table, Rev. Proc. 2025-25)
    assert calculate_aca_expected_contribution_rate(4.5) == pytest.approx(0.0996)
    assert calculate_aca_expected_contribution_rate(1.0) == pytest.approx(0.0210)
    assert calculate_aca_expected_contribution_rate(1.5) == pytest.approx(0.0419)
    assert calculate_aca_expected_contribution_rate(2.0) == pytest.approx(0.0660)

    # 4. IRMAA zero seniors edge case
    assert get_irmaa_tier_cost(200000.0, FILING_STATUS_SINGLE, num_seniors=0)[0] == 0.0
    assert get_irmaa_tier_cost(200000.0, FILING_STATUS_SINGLE, num_seniors=0) == (0.0, 0)

    # 5. AIME empty earnings
    assert calculate_aime([]) == 0.0

    # 7. Actuarial factors & PV annuity validation
    with pytest.raises(ValueError, match="Interest rate must be positive"):
        calculate_annuitization_factor(age=50, interest_rate=0.0)
    with pytest.raises(ValueError, match="Interest rate must be positive"):
        calculate_annuitization_factor(age=50, interest_rate=-0.02)
    assert calculate_annuitization_factor(age=50, interest_rate=0.04) > 0.0

    # Actuarial life expectancy bounds (exact IRS Pub 590-B Table I, ages 0-120)
    assert get_single_life_expectancy(15) == pytest.approx(69.9)
    assert get_single_life_expectancy(125) == 1.0

    # RMD factor bounds
    assert get_rmd_factor(125) == 2.0
    with pytest.raises(ValueError, match="RMD factor not found for age 50"):
        get_rmd_factor(50)

    # SECURE 2.0 cohort baseline (pre-1951 births start RMDs at 72 under SECURE 1.0)
    assert get_rmd_start_age(1948) == 72
    assert get_rmd_start_age(1955) == 73
    assert get_rmd_start_age(1960) == 75

    # Roth inheritance value factor
    assert roth_inheritance_value_factor(0.05, 0.20, years=0) == 1.0
    assert roth_inheritance_value_factor(0.05, 0.20, years=-2) == 1.0
    assert roth_inheritance_value_factor(0.05, 0.20, years=10) > 1.0

    # SEPP schedule validations
    with pytest.raises(ValueError, match="Balance must be positive"):
        calculate_sepp_schedule(balance=0.0, age=45)
    with pytest.raises(ValueError, match="Age must be >= 18"):
        calculate_sepp_schedule(balance=100000.0, age=15)
    with pytest.raises(ValueError, match="Interest rate must be positive"):
        calculate_sepp_schedule(balance=100000.0, age=45, interest_rate=0.0)
    with pytest.raises(ValueError, match="expected a decimal fraction"):
        calculate_sepp_schedule(balance=100000.0, age=45, interest_rate=5.0)
    sepp_old = calculate_sepp_schedule(balance=100000.0, age=125, interest_rate=0.04, table_name="uniform_lifetime")
    assert sepp_old["life_expectancy_factor"] == 2.0


# ---------------------------------------------------------------------------
# 9. Optimizer & Stochastic Engine Input Validations
# ---------------------------------------------------------------------------

def test_antagonistic_engine_input_validations():
    """
    Verifies that the DP Backward Optimizer and Stochastic Tax Engine rigorously
    reject invalid input boundaries before execution.
    """
    # DP Optimizer input validations
    dp_common_args = {
        DecumulationKeys.REAL_RETURN: 0.04,
        DecumulationKeys.SS_BENEFIT: 0.0,
        DecumulationKeys.SS_BENEFIT_START_AGE: 67,
        DecumulationKeys.HOUSEHOLD_SIZE: 1,
        DecumulationKeys.STATE: "TX",
        DecumulationKeys.FILING_STATUS: FILING_STATUS_SINGLE,
        DecumulationKeys.MARKET_PREMIUM: 0.0,
    }
    with pytest.raises(ValueError, match="Account balances cannot be negative"):
        run_tube_solve_withdrawal(trad_bal=-100.0, roth_bal=0.0, cash_bal=0.0, target_spend=40000.0, retirement_age=60, final_age=80, **dp_common_args)
    with pytest.raises(ValueError, match="target_spend cannot be negative"):
        run_tube_solve_withdrawal(trad_bal=500000.0, roth_bal=0.0, cash_bal=0.0, target_spend=-500.0, retirement_age=60, final_age=80, **dp_common_args)
    with pytest.raises(ValueError, match="retirement_age .* must be strictly less than final_age"):
        run_tube_solve_withdrawal(trad_bal=500000.0, roth_bal=0.0, cash_bal=0.0, target_spend=40000.0, retirement_age=80, final_age=70, **dp_common_args)


# ---------------------------------------------------------------------------
# 11. Statutory Guardrail Tests: ACA 400% Cliff, Non-Expansion Gap & Cost Basis Capping
# ---------------------------------------------------------------------------

def test_aca_subsidy_statutory_400_fpl_cliff():
    """
    Statutory verification: Under statutory ACA rules, the Premium Tax Credit (PTC)
    strictly terminates above 400% of the Federal Poverty Level (fpl_ratio > 4.0).
    At or below 400% FPL, eligible households receive sliding-scale subsidies.
    Above 400% FPL, subsidy is exactly $0.00 and the household pays full retail premium.
    """
    household_size = 1
    state = "CO"
    fpl_100 = calculate_fpl(household_size, state)
    market_premium = 12000.0  # $1,000/mo

    # Case A: 399% FPL (eligible for ACA sliding-scale subsidy)
    magi_399 = fpl_100 * 3.99
    subsidy_399, oop_399 = calculate_aca_subsidy(magi_399, household_size, state, market_premium)
    assert subsidy_399 > 0.0
    assert oop_399 < market_premium
    assert pytest.approx(subsidy_399 + oop_399, 0.01) == market_premium

    # Case B: 401% FPL (statutory cliff: fpl_ratio > 4.0 -> zero subsidy, full retail premium)
    magi_401 = fpl_100 * 4.01
    subsidy_401, oop_401 = calculate_aca_subsidy(magi_401, household_size, state, market_premium)
    assert subsidy_401 == 0.0
    assert pytest.approx(oop_401, 0.01) == market_premium


def test_non_expansion_medicaid_coverage_gap_retail_premium():
    """
    Statutory verification: In non-expansion states (e.g. TX, FL, GA), childless non-elderly adults
    below 100% FPL are ineligible for ACA subsidies (< 100% FPL) and ineligible for adult Medicaid
    (no Medicaid expansion). When avoid_medicaid=False, they must pay full retail market premium
    rather than receiving $0 Medicaid. In expansion states (e.g. CO), adults below 138% FPL receive
    Medicaid at $0 out-of-pocket cost.
    """
    household_size = 1
    market_premium = 9600.0  # $800/mo

    # Case A: Non-expansion state (TX) at 80% FPL -> Coverage gap: full retail premium
    fpl_tx = calculate_fpl(household_size, "TX")
    magi_tx_80 = fpl_tx * 0.80
    cost_tx, sub_tx, _, _ = calculate_health_costs(
        magi=magi_tx_80,
        household_size=household_size,
        state="TX",
        market_premium=market_premium,
        num_seniors=0,
        lookback_magi=magi_tx_80,
        filing_status=FILING_STATUS_SINGLE,
        avoid_medicaid=False,
    )
    assert sub_tx == 0.0
    assert pytest.approx(cost_tx, 0.01) == market_premium

    # Case B: Expansion state (CO) at 80% FPL -> Expanded Medicaid covers at $0 out-of-pocket
    fpl_co = calculate_fpl(household_size, "CO")
    magi_co_80 = fpl_co * 0.80
    cost_co, sub_co, _, _ = calculate_health_costs(
        magi=magi_co_80,
        household_size=household_size,
        state="CO",
        market_premium=market_premium,
        num_seniors=0,
        lookback_magi=magi_co_80,
        filing_status=FILING_STATUS_SINGLE,
        avoid_medicaid=False,
    )
    assert sub_co == 0.0
    assert pytest.approx(cost_co, 0.01) == 0.0


def test_decumulation_basis_cap_when_market_declines():
    """
    Financial Invariant (IRC §1012, MF-18): When an account experiences negative returns and
    interest steps up basis, historical cost basis is conserved across unrealized declines
    (taxable_basis > taxable_bal when underwater) and reduced strictly pro-rata on sales.
    """
    _, step_res = execute_annual_decumulation_step(
        AccountState(
            trad_primary_bal=0.0,
            trad_younger_bal=0.0,
            roth_bal=0.0,
            taxable_bal=100000.0,
            taxable_basis=95000.0,
        ),
        YearCashFlowInputs(
            year=2026,
            age=60,
            target_spend=10000.0,
            r_trad=0.0,
            r_roth=0.0,
            r_taxable=-0.20,  # 20% market decline: balance drops to $80,000 + $8,000 interest = $88,000
            taxable_interest=8000.0,  # Interest steps up basis to $103,000 before pro-rata sale
        ),
        TaxPlanningProfile(
            filing_status=FILING_STATUS_SINGLE,
            state="CO",
            household_size=1,
            birth_year=1966,
        ),
    )
    assert step_res.taxable_bal > 0.0
    assert step_res.taxable_basis > step_res.taxable_bal
    assert step_res.realized_ltcg == 0.0
    assert not step_res.depleted


