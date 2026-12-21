"""
test_retirement_tax_scenarios.py

Authoritative functional verification suite for multi-year dynamic retirement
tax calculations, IRMAA lag modeling, MAGI threshold generation, SEPP 72(t)
schedules, and multi-scenario solvency matrices.
"""
from ebenezer.config import DecumulationKeys

import pytest
from ebenezer.finance.dp_stage1_tensor import (
    generate_backward_magi_candidates,
)
from ebenezer.finance.tax_engine import (
    FILING_STATUS_MARRIED_FILING_JOINTLY,
    MEDICARE_BASE_PREMIUM,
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
from ebenezer.finance.dp_backward_optimizer import (
    map_target_magi_to_planned_conversion,
    run_tube_solve_withdrawal,
)


def test_magi_candidate_generation_logic():
    """
    Verifies that the live MAGI candidate generator emits expected ACA and Federal bracket thresholds.
    """
    magis = generate_backward_magi_candidates(
        age=60,
        trad_grown=1_000_000.0,
        cash_growth=5_000.0,
        ss_this_year=0.0,
        supplemental_income=0.0,
        forced_rmd=0.0,
        target_spend=20_000.0,
        filing_status=FILING_STATUS_MARRIED_FILING_JOINTLY,
        household_size=2,
        state="TX",
        avoid_medicaid=True,
        spouse_age_diff=0,
        market_premium=12_000.0,
    )

    # 1. Check for ACA Cliff vicinity (~86k)
    assert any(80000 < m < 95000 for m in magis), "No candidate found near ACA cliff"

    # 2. Check for Tax Brackets vicinity (10% bracket top ~$57k MFJ)
    assert any(50000 < m < 70000 for m in magis), "No candidate found near 10%/12% bracket transition"

    # 3. Should NOT include IRMAA Tier 1 (~218k) at age 60 (age + 2 = 62 < 65)
    assert not any(217_900 < m < 218_005 for m in magis)


def test_execute_annual_decumulation_step_basic_functionality():
    """
    Verifies that map_target_magi_to_planned_conversion + execute_annual_decumulation_step
    finds feasible next balances and calculates friction.
    """
    profile = TaxPlanningProfile(
        filing_status=FILING_STATUS_MARRIED_FILING_JOINTLY,
        state="TX",
        household_size=2,
        birth_year=1966,
        per_person_aca_premium=24000.0,
        cash_percent_cash=0.5,
        avoid_medicaid=True,
        spouse_age_diff=0,
    )
    state = AccountState.from_balances(
        trad_bal=1000000.0,
        roth_bal=200000.0,
        taxable_bal=300000.0,
        taxable_basis_pct=50.0,
        is_mfj=True,
    )
    base_inputs = YearCashFlowInputs(
        year=2026,
        age=60,
        spouse_age=60,
        target_spend=80000.0,
        ss_income=0.0,
        supplemental_income=0.0,
        r_trad=0.05,
        r_roth=0.05,
        r_taxable=0.05,
        lookback_magi=80000.0,
        sepp_limit=0.0,
    )
    planned_conv = map_target_magi_to_planned_conversion(
        state=state,
        base_inputs=base_inputs,
        profile=profile,
        target_magi=80000.0,
    )
    assert planned_conv is not None
    next_state, row = execute_annual_decumulation_step(
        state,
        YearCashFlowInputs(
            year=2026,
            age=60,
            spouse_age=60,
            target_spend=80000.0,
            ss_income=0.0,
            supplemental_income=0.0,
            planned_conversion=planned_conv,
            r_trad=0.05,
            r_roth=0.05,
            r_taxable=0.05,
            lookback_magi=80000.0,
            sepp_limit=0.0,
        ),
        profile,
    )
    assert next_state.trad_bal < 1000000.0 * 1.05
    assert row.fed_tax > 0


def test_irmaa_lag_verification():
    """
    Verifies that a high MAGI in Year 1 triggers an IRMAA surcharge in Year 3 balance,
    but NOT in Year 1 when starting lookback MAGI is low.
    """
    params = {
        DecumulationKeys.TRAD_BAL: 2000000.0,
        DecumulationKeys.ROTH_BAL: 0.0,
        DecumulationKeys.CASH_BAL: 100000.0,
        DecumulationKeys.TARGET_SPEND: 50000.0,
        DecumulationKeys.RETIREMENT_AGE: 65,
        DecumulationKeys.FINAL_AGE: 68,
        DecumulationKeys.REAL_RETURN: 0.0,
        DecumulationKeys.SS_BENEFIT: 40000.0,
        DecumulationKeys.SS_BENEFIT_START_AGE: 65,
        DecumulationKeys.HOUSEHOLD_SIZE: 1,
        DecumulationKeys.STATE: "TX",
        DecumulationKeys.FILING_STATUS: "single",
        DecumulationKeys.MARKET_PREMIUM: 0.0,
        DecumulationKeys.SPOUSE_AGE_DIFF: 0,
        DecumulationKeys.DO_CONVERSIONS: True,
        DecumulationKeys.CASH_PERCENT_CASH: 1.0,
        "silent": True,
    }

    path = run_tube_solve_withdrawal(**params)

    # Year 1 (Age 65): IRMAA for Single at 50k is 0
    assert path[0].irmaa_tier == 0
    assert path[0].health_cost == MEDICARE_BASE_PREMIUM
    assert path[0].magi > 0.0

    # High Year 1 spend with $0 starting lookback MAGI:
    # - Year 1 (Age 65): starting lookback MAGI is $0 (never fabricated from target_spend) -> Tier 0
    # - Year 3 (Age 67): 2-year lookback to Age 65 MAGI (~$200k+) triggers IRMAA -> Tier > 0
    params[DecumulationKeys.TARGET_SPEND] = 200000.0
    path_high = run_tube_solve_withdrawal(**params)
    assert path_high[0].irmaa_tier == 0
    assert path_high[2].irmaa_tier > 0

    # When explicit prior_2yr_magi = $200,000 is supplied, Year 1 (Age 65) immediately incurs IRMAA
    path_with_prior = run_tube_solve_withdrawal(**{**params, "prior_2yr_magi": 200000.0})
    assert path_with_prior[0].irmaa_tier > 0


def test_simulation_debug_print():
    """
    Verifies that the local debug printing logic executes without exceptions.
    """
    import io
    import sys

    params = {
        DecumulationKeys.TRAD_BAL: 500000.0,
        DecumulationKeys.ROTH_BAL: 100000.0,
        DecumulationKeys.CASH_BAL: 200000.0,
        DecumulationKeys.TARGET_SPEND: 40000.0,
        DecumulationKeys.RETIREMENT_AGE: 60,
        DecumulationKeys.FINAL_AGE: 65,
        DecumulationKeys.REAL_RETURN: 0.05,
        DecumulationKeys.SS_BENEFIT: 20000.0,
        DecumulationKeys.SS_BENEFIT_START_AGE: 62,
        DecumulationKeys.HOUSEHOLD_SIZE: 1,
        DecumulationKeys.STATE: "TX",
        DecumulationKeys.FILING_STATUS: "single",
        DecumulationKeys.MARKET_PREMIUM: 12000.0,
        DecumulationKeys.SPOUSE_AGE_DIFF: 0,
        DecumulationKeys.DO_CONVERSIONS: True,
        DecumulationKeys.CASH_PERCENT_CASH: 0.5,
        DecumulationKeys.AVOID_MEDICAID_FOR_NON_SENIORS: True,
        "silent": False,
    }

    old_stdout = sys.stdout
    new_stdout = io.StringIO()
    sys.stdout = new_stdout

    try:
        run_tube_solve_withdrawal(**params)
        output = new_stdout.getvalue()
    finally:
        sys.stdout = old_stdout

    assert "Age  | Trad (EOY)" in output
    assert "Friction" in output
    assert "Tax Rate" in output


def test_avoid_medicaid_pre65_strict_enforcement():
    """
    Verifies that early retirees with avoid_medicaid=True maintain MAGI >= medicaid_floor
    across 100% of pre-65 years, capturing full ACA subsidies without falling onto Medicaid.
    """
    from ebenezer.finance.tax_engine import (
        calculate_fpl,
        calculate_medicaid_magi_threshold,
    )

    household_size = 2
    state = "CO"
    medicaid_floor = calculate_medicaid_magi_threshold(household_size, state) + 1.0

    results = run_tube_solve_withdrawal(
        trad_bal=140_000.0,
        roth_bal=800_000.0,
        cash_bal=0.0,
        target_spend=100_000.0,
        retirement_age=60,
        final_age=95,
        real_return=0.04,
        ss_benefit=80_000.0,
        ss_benefit_start_age=67,
        household_size=household_size,
        state=state,
        filing_status="married_filing_jointly",
        market_premium=14_000.0,
        avoid_medicaid_for_non_seniors=True,
        do_conversions=False,
        silent=True,
    )

    assert len(results) == 35
    pre65_rows = [r for r in results if r.age < 65]
    assert len(pre65_rows) == 5

    for r in pre65_rows:
        assert r.magi >= medicaid_floor - 1.0, (
            f"Age {r.age} MAGI ${r.magi:,.0f} breached Medicaid floor ${medicaid_floor:,.0f}"
        )
        fpl_ratio = r.magi / calculate_fpl(household_size, state)
        assert 1.33 <= fpl_ratio <= 1.50
        rate = 0.0314 + (fpl_ratio - 1.33) / (1.50 - 1.33) * (0.0419 - 0.0314)
        expected_contribution = r.magi * rate
        assert r.aca_subsidy == pytest.approx(28_000.0 - expected_contribution, abs=100.0), (
            f"Age {r.age} ACA subsidy was ${r.aca_subsidy:,.0f}"
        )
        assert r.health_cost == pytest.approx(expected_contribution, abs=100.0), (
            f"Age {r.age} Health cost was ${r.health_cost:,.0f}"
        )


def test_conversion_surplus_routes_to_roth_not_taxable_cash():
    """
    Verifies that when an upfront Roth conversion is executed, surplus withdrawal
    strictly flows into roth_bal rather than bleeding into taxable_bal.
    """
    results = run_tube_solve_withdrawal(
        trad_bal=1_150_000.0,
        roth_bal=0.0,
        cash_bal=0.0,
        target_spend=100_000.0,
        retirement_age=60,
        final_age=95,
        real_return=0.04,
        ss_benefit=80_000.0,
        ss_benefit_start_age=67,
        household_size=2,
        state="CO",
        filing_status="married_filing_jointly",
        market_premium=14_000.0,
        avoid_medicaid_for_non_seniors=True,
        do_conversions=True,
        silent=True,
    )

    assert len(results) == 35
    age60_row = results[0]

    assert age60_row.actual_conversion > 25_000.0, (
        f"Age 60 conversion was ${age60_row.actual_conversion:,.0f}, expected >$25k"
    )
    assert age60_row.roth_bal > 25_000.0, (
        f"Age 60 Roth balance was ${age60_row.roth_bal:,.0f}, expected >$25k"
    )
    assert age60_row.taxable_bal < 20_000.0, (
        f"Age 60 Cash balance was ${age60_row.taxable_bal:,.0f}, expected <$20k"
    )

    total_subsidies_pre65 = sum(r.aca_subsidy for r in results[1:5])
    assert total_subsidies_pre65 > 40_000.0, (
        f"Total pre-65 subsidies were ${total_subsidies_pre65:,.0f}, expected >$40k"
    )
    assert any(r.total_roth_withdrawal > 0.0 for r in results[1:5]), (
        "Expected Roth withdrawals to fund pre-65 living expenses"
    )


def test_low_trad_balance_grid_precision():
    """
    Verifies that low starting Traditional balances with do_conversions=False
    maintain fine grid resolution, monotonic decrement, and exact balance conservation.
    """
    for trad_start in [50_000.0, 100_000.0, 140_000.0]:
        results = run_tube_solve_withdrawal(
            trad_bal=trad_start,
            roth_bal=800_000.0,
            cash_bal=50_000.0,
            target_spend=80_000.0,
            retirement_age=60,
            final_age=75,
            real_return=0.04,
            ss_benefit=40_000.0,
            ss_benefit_start_age=67,
            household_size=2,
            state="CO",
            filing_status="married_filing_jointly",
            market_premium=14_000.0,
            avoid_medicaid_for_non_seniors=True,
            do_conversions=False,
            silent=True,
        )

        assert len(results) == 15
        for r in results:
            assert r.trad_bal >= 0.0
            assert r.roth_bal >= 0.0
            assert r.taxable_bal >= 0.0
            grown = (r.start_trad_bal + r.start_roth_bal + r.start_taxable_bal) * (1.0 + r.r_trad)
            net_spend = r.actual_spend - r.ss_income - r.pension_income - r.supplemental_income
            expected_next = grown - net_spend - r.total_friction
            actual_next = r.total_bal
            assert actual_next == pytest.approx(expected_next, abs=50.0), (
                f"Age {r.age} conservation mismatch: expected {expected_next}, got {actual_next}"
            )


def test_aca_dynamic_optimization_beats_naive_baseline():
    """
    Directly compares run_tube_solve_withdrawal against simulate_naive_bridge_withdrawal
    on the $1.15M Traditional IRA Case 3 scenario, mathematically asserting that dynamic
    optimization produces significantly higher terminal estate wealth and lower friction.
    """
    common = {
        DecumulationKeys.TRAD_BAL: 1_150_000.0,
        DecumulationKeys.ROTH_BAL: 0.0,
        DecumulationKeys.CASH_BAL: 0.0,
        DecumulationKeys.TARGET_SPEND: 100_000.0,
        DecumulationKeys.RETIREMENT_AGE: 60,
        DecumulationKeys.FINAL_AGE: 95,
        DecumulationKeys.REAL_RETURN: 0.04,
        DecumulationKeys.SS_BENEFIT: 80_000.0,
        DecumulationKeys.SS_BENEFIT_START_AGE: 67,
        DecumulationKeys.HOUSEHOLD_SIZE: 2,
        DecumulationKeys.STATE: "NV",
        DecumulationKeys.FILING_STATUS: "married_filing_jointly",
        DecumulationKeys.MARKET_PREMIUM: 14_000.0,
        DecumulationKeys.SPOUSE_AGE_DIFF: 0,
        DecumulationKeys.CASH_PERCENT_CASH: 0.5,
        DecumulationKeys.INFLATION_RATE: 0.0,
    }

    res_naive = simulate_naive_bridge_withdrawal(**common, avoid_medicaid=True)
    terminal_naive = res_naive[-1].total_bal
    friction_naive = sum(r.total_friction for r in res_naive)

    res_opt = run_tube_solve_withdrawal(
        **common, avoid_medicaid_for_non_seniors=True, do_conversions=True, silent=True
    )
    terminal_opt = res_opt[-1].total_bal
    friction_opt = sum(r.total_friction for r in res_opt)

    assert terminal_opt > 1.8 * terminal_naive, (
        f"Optimized terminal ${terminal_opt:,.0f} is not 1.8x naive ${terminal_naive:,.0f}"
    )
    assert terminal_opt >= 200_000.0, f"Optimized terminal ${terminal_opt:,.0f} fell below $200k baseline"
    assert terminal_naive <= 150_000.0, f"Naive terminal ${terminal_naive:,.0f} exceeded $150k baseline"
    assert friction_opt < friction_naive, (
        f"Optimized friction ${friction_opt:,.0f} was not lower than naive ${friction_naive:,.0f}"
    )


def test_gross_spending_target_feasibility_post65():
    """
    Verifies that for a senior retiree (Age 65+) with $0 Roth assets and zero Social Security,
    the candidate generator and solver construct feasible MAGI points that cover gross spend + Medicare + taxes.
    """
    results = run_tube_solve_withdrawal(
        trad_bal=1_500_000.0,
        roth_bal=0.0,
        cash_bal=0.0,
        target_spend=100_000.0,
        retirement_age=65,
        final_age=70,
        real_return=0.03,
        ss_benefit=0.0,
        ss_benefit_start_age=70,
        household_size=2,
        state="TX",
        filing_status="married_filing_jointly",
        market_premium=0.0,
        avoid_medicaid_for_non_seniors=False,
        do_conversions=False,
        silent=True,
    )

    assert len(results) == 5
    for r in results:
        assert not r.depleted
        assert r.total_trad_withdrawal > 100_000.0
        assert r.trad_bal > 0.0
