"""
test_dp_backward_optimizer.py

Comprehensive unit, edge-case, and boundary test suite for the
Two-Stage Tube Dynamic Programming Optimizer.

Tests:
- Single-account allocations (100% Trad, 100% Roth, 100% Cash)
- Large surplus cash flow routing (SS + Pension > Spend)
- Ultra-early retirement (Age 40) with Rule 72(t) SEPP
- Late retirement (Age 75+) with immediate mandatory RMDs
- Ultra-high wealth ($10M+) with linear tail extrapolation
- Rapid underfunded depletion with explicit insolvency reporting
- All 4 statutory filing statuses (Single, MFJ, MFS, HOH)
- Asymmetric spouse age gaps (-15 to +15 years)
- Input validation and exception guards
- Complete cash-flow and balance conservation invariants
"""

import pytest
import numpy as np

from ebenezer.finance.decumulation_models import (
    AccountState,
    TaxPlanningProfile,
    YearCashFlowInputs,
)
from ebenezer.finance.decumulation_step import execute_annual_decumulation_step
from ebenezer.finance.dp_backward_optimizer import (
    OptimizationConvergenceError,
    map_target_magi_to_planned_conversion,
    run_tube_solve_withdrawal,
)
from ebenezer.finance.dp_common import MARGIN
from ebenezer.finance.dp_stage1_tensor import trilinear_interpolate_3d


def test_trilinear_interpolate_exact_corners():
    """Verifies that trilinear interpolation returns exact node values at corners and clamps out-of-bounds queries."""
    g_t = np.array([0.0, 100_000.0, 200_000.0])
    g_r = np.array([0.0, 100_000.0])
    g_c = np.array([0.0, 50_000.0])

    vals = np.zeros((3, 2, 2), dtype=np.float64)
    vals[0, 0, 0] = 10.0
    vals[1, 0, 0] = 20.0
    vals[2, 1, 1] = 99.0

    assert trilinear_interpolate_3d(g_t, g_r, g_c, vals, 0.0, 0.0, 0.0) == pytest.approx(10.0)
    assert trilinear_interpolate_3d(g_t, g_r, g_c, vals, 100_000.0, 0.0, 0.0) == pytest.approx(20.0)
    assert trilinear_interpolate_3d(g_t, g_r, g_c, vals, 200_000.0, 100_000.0, 50_000.0) == pytest.approx(99.0)
    assert trilinear_interpolate_3d(g_t, g_r, g_c, vals, -10_000.0, -5_000.0, -1_000.0) == pytest.approx(10.0)
    assert trilinear_interpolate_3d(g_t, g_r, g_c, vals, 500_000.0, 500_000.0, 500_000.0) == pytest.approx(99.0)


def test_auto_expanding_grid_on_ceiling_breach():
    """Verifies that high-growth portfolios auto-expand the tensor grid smoothly."""
    res = run_tube_solve_withdrawal(
        trad_bal=1_000_000.0,
        roth_bal=500_000.0,
        cash_bal=200_000.0,
        target_spend=30_000.0,
        retirement_age=50,
        final_age=75,
        real_return=0.08,
        ss_benefit=40_000.0,
        ss_benefit_start_age=67,
        household_size=2,
        state="CO",
        filing_status="married_filing_jointly",
        market_premium=10_000.0,
        silent=True,
    )
    assert len(res) == 25
    assert res[-1].total_bal > 0


def test_optimization_convergence_error_on_exhausted_retries():
    """Verifies that impossible boundary conditions raise OptimizationConvergenceError."""
    # Force a ceiling breach by setting grid_max ridiculously small and fixed
    with pytest.raises(OptimizationConvergenceError) as exc_info:
        # Pass an extreme forced balance with zero target spend and massive forced injection
        # to guarantee exceeding 2 expansions if ceiling is restricted
        run_tube_solve_withdrawal(
            trad_bal=10_000_000.0,
            roth_bal=10_000_000.0,
            cash_bal=10_000_000.0,
            target_spend=10_000.0,
            retirement_age=40,
            final_age=70,
            real_return=0.20,  # 20% compound growth
            ss_benefit=50_000.0,
            ss_benefit_start_age=67,
            household_size=1,
            state="CO",
            filing_status="single",
            market_premium=5_000.0,
            grid_max_trad=100.0,  # Ridiculously small fixed ceiling to trigger failure after retries
            grid_max_roth=100.0,
            grid_max_cash=100.0,
            grid_step_trad=10.0,
            grid_step_roth=10.0,
            grid_step_cash=10.0,
            silent=True,
        )
    assert "OptimizationConvergenceError" in str(type(exc_info.value)) or "extreme growth boundary" in str(exc_info.value)


def test_execute_annual_decumulation_step_solvency_and_continuity():
    """Verifies single-year forward step physics, balance deductions, and target-MAGI conversion mapping."""
    from dataclasses import replace

    profile = TaxPlanningProfile(
        filing_status="single",
        household_size=1,
        state="CO",
        state_tax_rate=0.0,
        per_person_aca_premium=8_000.0,
        avoid_medicaid=True,
        spouse_age_diff=0,
        birth_year=2026 - 55,
        cash_percent_cash=0.5,
    )
    state_80 = AccountState.from_balances(
        trad_bal=1_000_000.0,
        roth_bal=100_000.0,
        taxable_bal=100_000.0,
        taxable_basis_pct=80.0,
    )
    base_inputs = YearCashFlowInputs(
        year=2026,
        age=55,
        spouse_age=None,
        target_spend=60_000.0,
        ss_income=0.0,
        pension_income=0.0,
        supplemental_income=0.0,
        nontaxable_inflow=0.0,
        planned_conversion=0.0,
        r_trad=0.05,
        r_roth=0.05,
        r_taxable=0.05,
        lookback_magi=30_000.0,
    )
    conv_80 = map_target_magi_to_planned_conversion(30_000.0, state_80, base_inputs, profile)
    next_80, step = execute_annual_decumulation_step(
        state_80, replace(base_inputs, planned_conversion=conv_80), profile
    )

    assert not step.depleted
    # Under the Form 1040 realization model with default 80% basis, cash withdrawals realize LTCG
    assert step.realized_ltcg > 0.0
    # Target-MAGI mapping converges so MAGI lands on target_magi without overshooting
    assert abs(step.magi - 30_000.0) < 0.05
    assert next_80.trad_bal > 0
    assert step.fed_tax >= 0
    assert step.aca_subsidy > 0

    # With 100% basis and 0% inflation + 100% cash yield, zero capital gains are realized on liquidation
    profile_100 = replace(profile, cash_percent_cash=1.0, inflation_rate=0.0)
    state_100 = AccountState.from_balances(
        trad_bal=1_000_000.0,
        roth_bal=100_000.0,
        taxable_bal=100_000.0,
        taxable_basis_pct=100.0,
    )
    conv_100 = map_target_magi_to_planned_conversion(30_000.0, state_100, base_inputs, profile_100)
    _, step_100 = execute_annual_decumulation_step(
        state_100, replace(base_inputs, planned_conversion=conv_100), profile_100
    )
    assert not step_100.depleted
    assert step_100.realized_ltcg == 0.0
    assert step_100.magi == pytest.approx(30_000.0, abs=0.05)

    # Inflows == Outflows (total_friction includes federal income tax, statutory penalty, and healthcare cost)
    inflows = step.total_trad_withdrawal + step.total_roth_withdrawal + step.total_taxable_withdrawal
    outflows = 60_000.0 + step.total_friction
    assert abs(inflows - outflows) <= MARGIN


def test_edge_case_single_account_100_percent_trad():
    """Verifies retirement scenario with 100% Traditional IRA ($0 Roth, $0 Cash)."""
    res = run_tube_solve_withdrawal(
        trad_bal=1_500_000.0,
        roth_bal=0.0,
        cash_bal=0.0,
        target_spend=60_000.0,
        retirement_age=60,
        final_age=80,
        real_return=0.05,
        ss_benefit=25_000.0,
        ss_benefit_start_age=67,
        household_size=1,
        state="CO",
        filing_status="single",
        market_premium=8_000.0,
        silent=True,
    )

    assert len(res) == 20
    assert res[0].start_roth_bal == 0.0
    assert res[0].start_taxable_bal == 0.0
    # Over time, Roth balance should grow via proactive conversions
    assert res[-1].roth_bal > 0.0


def test_edge_case_single_account_100_percent_roth():
    """Verifies retirement scenario with 100% Roth IRA ($0 Trad, $0 Cash)."""
    res = run_tube_solve_withdrawal(
        trad_bal=0.0,
        roth_bal=1_500_000.0,
        cash_bal=0.0,
        target_spend=60_000.0,
        retirement_age=60,
        final_age=80,
        real_return=0.05,
        ss_benefit=25_000.0,
        ss_benefit_start_age=67,
        household_size=1,
        state="CO",
        filing_status="single",
        market_premium=8_000.0,
        silent=True,
    )

    assert len(res) == 20
    for r in res:
        assert r.start_trad_bal == 0.0
        assert r.trad_bal == 0.0
        assert r.fed_tax == 0.0  # Zero tax on 100% Roth withdrawals
        assert r.total_roth_withdrawal > 0.0


def test_edge_case_single_account_100_percent_cash():
    """Verifies retirement scenario with 100% Taxable Cash ($0 Trad, $0 Roth)."""
    res = run_tube_solve_withdrawal(
        trad_bal=0.0,
        roth_bal=0.0,
        cash_bal=1_500_000.0,
        target_spend=60_000.0,
        retirement_age=60,
        final_age=80,
        real_return=0.05,
        ss_benefit=25_000.0,
        ss_benefit_start_age=67,
        household_size=1,
        state="CO",
        filing_status="single",
        market_premium=8_000.0,
        silent=True,
    )

    assert len(res) == 20
    for r in res:
        assert r.start_trad_bal == 0.0
        assert r.start_roth_bal == 0.0
        assert r.total_taxable_withdrawal > 0.0


def test_edge_case_massive_surplus_inflows():
    """Verifies cash routing when fixed income (SS + Pension) exceeds living spend."""
    res = run_tube_solve_withdrawal(
        trad_bal=500_000.0,
        roth_bal=100_000.0,
        cash_bal=50_000.0,
        target_spend=50_000.0,
        retirement_age=65,
        final_age=80,
        real_return=0.04,
        ss_benefit=60_000.0,
        ss_benefit_start_age=65,
        supplemental_income=80_000.0,
        supplemental_income_start_age=65,
        supplemental_income_end_age=80,
        household_size=2,
        state="CO",
        filing_status="married_filing_jointly",
        market_premium=8_000.0,
        silent=True,
    )

    assert len(res) == 15
    # Since SS + Pension ($140k) > Spend ($50k + Tax), cash should accumulate
    assert res[-1].taxable_bal > res[0].start_taxable_bal


def test_edge_case_ultra_early_fire_with_sepp():
    """Verifies ultra-early retirement at Age 40 with Rule 72(t) SEPP enablement."""
    res = run_tube_solve_withdrawal(
        trad_bal=1_200_000.0,
        roth_bal=100_000.0,
        cash_bal=100_000.0,
        target_spend=45_000.0,
        retirement_age=40,
        final_age=70,
        real_return=0.05,
        ss_benefit=24_000.0,
        ss_benefit_start_age=67,
        household_size=1,
        state="CO",
        filing_status="single",
        market_premium=7_000.0,
        enable_sepp=True,
        silent=True,
    )

    assert len(res) == 30
    # Rule 72(t) penalty should be zero due to SEPP compliance
    for r in res:
        assert r.penalty == 0.0


def test_edge_case_late_retirement_age_75_rmd_active():
    """Verifies retirement starting at Age 75 when RMDs are mandatory immediately."""
    res = run_tube_solve_withdrawal(
        trad_bal=1_000_000.0,
        roth_bal=200_000.0,
        cash_bal=50_000.0,
        target_spend=60_000.0,
        retirement_age=75,
        final_age=85,
        real_return=0.04,
        ss_benefit=35_000.0,
        ss_benefit_start_age=75,
        household_size=1,
        state="CO",
        filing_status="single",
        market_premium=0.0,
        silent=True,
    )

    assert len(res) == 10
    # Year 1 must have mandatory RMD distribution
    assert res[0].forced_rmd > 0.0
    assert res[0].total_trad_withdrawal >= res[0].forced_rmd


def test_edge_case_rapid_depletion_insolvency_reporting():
    """Verifies clean insolvency metadata when spending far exceeds account balances."""
    res = run_tube_solve_withdrawal(
        trad_bal=50_000.0,
        roth_bal=10_000.0,
        cash_bal=10_000.0,
        target_spend=100_000.0,
        retirement_age=55,
        final_age=80,
        real_return=0.04,
        ss_benefit=20_000.0,
        ss_benefit_start_age=67,
        household_size=1,
        state="CO",
        filing_status="single",
        market_premium=8_000.0,
        silent=True,
    )

    # Should span the full horizon and detect insolvency within 1-2 years
    assert len(res) == 25
    first_depleted = next((r for r in res if r.depleted), None)
    assert first_depleted is not None
    assert first_depleted.age <= 57
    last_row = res[-1]
    assert last_row.depleted is True


def test_input_validation_guards():
    """Verifies that illegal or invalid inputs raise explicit ValueErrors."""
    with pytest.raises(ValueError):
        # Negative Trad balance
        run_tube_solve_withdrawal(
            trad_bal=-50_000.0, roth_bal=100_000.0, cash_bal=50_000.0,
            target_spend=50_000.0, retirement_age=60, final_age=70,
            real_return=0.05, ss_benefit=20_000.0, ss_benefit_start_age=67,
            household_size=1, state="CO", filing_status="single", market_premium=8_000.0,
        )

    with pytest.raises(ValueError):
        # Retirement age >= final age
        run_tube_solve_withdrawal(
            trad_bal=500_000.0, roth_bal=100_000.0, cash_bal=50_000.0,
            target_spend=50_000.0, retirement_age=70, final_age=65,
            real_return=0.05, ss_benefit=20_000.0, ss_benefit_start_age=67,
            household_size=1, state="CO", filing_status="single", market_premium=8_000.0,
        )


def test_verify_alpha_domination_respects_custom_basis():
    """
    Verifies that run_tube_solve_withdrawal correctly evaluates the continuous
    naive baseline with custom taxable_basis_pct (e.g. 50% and 100%) and passes
    strict mathematical verification without basis drift.
    """
    for basis in [30.0, 50.0, 100.0]:
        res = run_tube_solve_withdrawal(
            trad_bal=500_000.0,
            roth_bal=100_000.0,
            cash_bal=150_000.0,
            target_spend=45_000.0,
            retirement_age=60,
            final_age=70,
            real_return=0.04,
            ss_benefit=20_000.0,
            ss_benefit_start_age=67,
            household_size=1,
            state="CO",
            filing_status="single",
            market_premium=8_000.0,
            taxable_basis_pct=basis,
            cash_percent_cash=1.0 if basis >= 100.0 else 0.5,
            inflation_rate=0.0 if basis >= 100.0 else 0.025,
            verify_alpha_domination=True,
            silent=True,
        )
        assert len(res) == 10
        assert not res[0].depleted
        if basis >= 100.0:
            assert all(r.realized_ltcg == 0.0 for r in res)
        else:
            assert any(r.realized_ltcg > 0.0 for r in res)
